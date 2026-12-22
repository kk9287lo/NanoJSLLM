//! Native CPU SIMD (runtime-dispatched AVX2+FMA+F16C / NEON / scalar) and persistent spin-pool
//! multi-threaded quantized GEMV kernels supporting F32, F16, Q4_0, Q8_0, Q4_K, and Q6_K
//! directly in pure Rust with zero external dependencies.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct CpuCaps {
    pub arch: &'static str,
    pub isa: &'static str,
    pub threads: usize,
    pub avx2_fma: bool,
    pub f16c: bool,
    pub avx512_vnni: bool,
    pub neon_dotprod: bool,
}

static CPU_CAPS: OnceLock<CpuCaps> = OnceLock::new();
static F16_LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();

pub fn detect_cpu() -> CpuCaps {
    CPU_CAPS
        .get_or_init(|| {
            let threads = thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                let avx2 = std::is_x86_feature_detected!("avx2");
                let fma = std::is_x86_feature_detected!("fma");
                let f16c = std::is_x86_feature_detected!("f16c");
                let avx512 = std::is_x86_feature_detected!("avx512f");
                let avx512_vnni = avx512
                    && avx2
                    && fma
                    && std::is_x86_feature_detected!("avx512bw")
                    && std::is_x86_feature_detected!("avx512vl")
                    && std::is_x86_feature_detected!("avx512vnni")
                    && f16c;
                let isa = if avx512_vnni {
                    "AVX-512-VNNI+FMA+F16C"
                } else if avx512 {
                    "AVX-512+AVX2+FMA"
                } else if avx2 && fma && f16c {
                    "AVX2+FMA+F16C"
                } else if avx2 && fma {
                    "AVX2+FMA"
                } else if avx2 {
                    "AVX2"
                } else {
                    "SSE2"
                };
                return CpuCaps {
                    arch: std::env::consts::ARCH,
                    isa,
                    threads,
                    avx2_fma: avx2 && fma,
                    f16c: avx2 && fma && f16c,
                    avx512_vnni,
                    neon_dotprod: false,
                };
            }
            #[cfg(target_arch = "aarch64")]
            {
                let dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
                return CpuCaps {
                    arch: "aarch64",
                    isa: if dotprod { "NEON+DotProd" } else { "NEON" },
                    threads,
                    avx2_fma: false,
                    f16c: false,
                    avx512_vnni: false,
                    neon_dotprod: dotprod,
                };
            }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
            {
                CpuCaps {
                    arch: std::env::consts::ARCH,
                    isa: "Scalar",
                    threads,
                    avx2_fma: false,
                    f16c: false,
                    avx512_vnni: false,
                    neon_dotprod: false,
                }
            }
        })
        .clone()
}

#[inline(always)]
pub fn cpu_caps() -> &'static CpuCaps {
    if let Some(c) = CPU_CAPS.get() {
        c
    } else {
        let _ = detect_cpu();
        CPU_CAPS.get().unwrap()
    }
}

#[inline(always)]
fn cpu_caps_ref() -> &'static CpuCaps {
    cpu_caps()
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

#[inline(always)]
fn f16_lut() -> &'static [f32; 65536] {
    F16_LUT.get_or_init(|| {
        let mut tbl = vec![0.0f32; 65536].into_boxed_slice();
        for i in 0..65536usize {
            tbl[i] = f16_to_f32(i as u16);
        }
        tbl.try_into().unwrap()
    })
}

#[inline(always)]
pub fn f16_fast(bits: u16) -> f32 {
    unsafe { *f16_lut().get_unchecked(bits as usize) }
}

/// IEEE 754 binary32 -> binary16 conversion with round-to-nearest-even (zero external deps).
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        // Inf or NaN
        return sign | 0x7c00 | if mant != 0 { ((mant >> 13) as u16).max(1) } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00; // overflow -> Inf
    }
    if unbiased < -25 {
        return sign; // underflow -> signed zero
    }
    if unbiased == -25 {
        // Strictly above halfway 2^-25 rounds to smallest subnormal 0x0001 (IEEE-754 RNE)
        return sign | if mant > 0 { 1 } else { 0 };
    }
    if unbiased < -14 {
        // Subnormal f16
        let sig = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half = 1u32 << (shift - 1);
        let mut sub = sig >> shift;
        let rem = sig & ((1u32 << shift) - 1);
        if rem > half || (rem == half && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }
    // Normal f16 with round-to-nearest-even
    let f16_exp = ((unbiased + 15) as u32) << 10;
    let round_bit = 0x0000_1000u32;
    let rem = mant & 0x0000_1fff;
    let mut f16_mant = mant >> 13;
    if rem > round_bit || (rem == round_bit && (f16_mant & 1) != 0) {
        f16_mant += 1;
        if f16_mant == 0x0400 {
            let e2 = (unbiased + 16) as u32;
            if e2 >= 31 {
                return sign | 0x7c00;
            }
            return sign | ((e2 << 10) as u16);
        }
    }
    sign | (f16_exp as u16) | (f16_mant as u16)
}

// ============================================================================
// Persistent Zero-Dependency Spin + Condvar Thread Pool (Zero per-call thread spawn)
// ============================================================================

struct JobDesc {
    func: fn(*const (), usize, usize),
    ctx: usize,
    total_rows: usize,
    active_threads: usize,
    min_chunk: usize,
    use_gss: bool,
}

#[repr(align(64))]
struct CachePadded<T>(T);

struct PoolShared {
    epoch: CachePadded<AtomicU64>,
    done: CachePadded<AtomicUsize>,
    sleeping: CachePadded<AtomicUsize>,
    next_row: CachePadded<AtomicUsize>,
    wait_lock: Mutex<u64>,
    wait_cv: Condvar,
    job: std::cell::UnsafeCell<JobDesc>,
}

/// Guided Self-Scheduling (GSS) tile claimer: fast P-cores pull more tiles while slow E-cores
/// never stall the barrier. Aligns tile sizes to even row counts for 2-row SIMD microkernels.
#[inline]
fn run_gss_worker(sh: &PoolShared, func: fn(*const (), usize, usize), ctx: usize, total_rows: usize, active: usize, min_chunk: usize) {
    let denom = (active * 2).max(2);
    loop {
        let cur = sh.next_row.0.load(Ordering::Relaxed);
        if cur >= total_rows {
            break;
        }
        let rem = total_rows - cur;
        let mut step = (rem / denom).max(min_chunk);
        if min_chunk >= 2 && step > 1 {
            step = (step + 1) & !1;
        }
        let r0 = sh.next_row.0.fetch_add(step, Ordering::Relaxed);
        if r0 >= total_rows {
            break;
        }
        let r1 = (r0 + step).min(total_rows);
        func(ctx as *const (), r0, r1);
    }
}

unsafe impl Sync for PoolShared {}

struct RustPool {
    n_threads: usize,
    dispatch_lock: Mutex<()>,
    shared: std::sync::Arc<PoolShared>,
}

static RUST_POOL: OnceLock<RustPool> = OnceLock::new();

fn get_pool() -> &'static RustPool {
    RUST_POOL.get_or_init(|| {
        let n_threads = cpu_caps_ref().threads.clamp(1, 64);
        let shared = std::sync::Arc::new(PoolShared {
            epoch: CachePadded(AtomicU64::new(0)),
            done: CachePadded(AtomicUsize::new(0)),
            sleeping: CachePadded(AtomicUsize::new(0)),
            next_row: CachePadded(AtomicUsize::new(0)),
            wait_lock: Mutex::new(0),
            wait_cv: Condvar::new(),
            job: std::cell::UnsafeCell::new(JobDesc {
                func: |_, _, _| {},
                ctx: 0,
                total_rows: 0,
                active_threads: 1,
                min_chunk: 16,
                use_gss: false,
            }),
        });
        let mut spawned = 1usize;
        for _ in 1..n_threads {
            let tid = spawned;
            let sh = std::sync::Arc::clone(&shared);
            let res = thread::Builder::new()
                .name(format!("nano-simd-{}", tid))
                .spawn(move || {
                    let mut seen = 0u64;
                    loop {
                        let mut cur = sh.epoch.0.load(Ordering::Acquire);
                        if cur == seen {
                            for _ in 0..8000 {
                                std::hint::spin_loop();
                                cur = sh.epoch.0.load(Ordering::Acquire);
                                if cur != seen {
                                    break;
                                }
                            }
                        }
                        if cur == seen {
                            let mut guard = sh.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
                            sh.sleeping.0.fetch_add(1, Ordering::SeqCst);
                            while sh.epoch.0.load(Ordering::SeqCst) == seen {
                                guard = sh.wait_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                            }
                            sh.sleeping.0.fetch_sub(1, Ordering::SeqCst);
                            cur = sh.epoch.0.load(Ordering::Acquire);
                        }
                        seen = cur;
                        let (func, ctx, total_rows, active, min_chunk, use_gss) = unsafe {
                            let j = &*sh.job.get();
                            (j.func, j.ctx, j.total_rows, j.active_threads, j.min_chunk, j.use_gss)
                        };
                        if tid < active {
                            if use_gss {
                                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                    || run_gss_worker(&sh, func, ctx, total_rows, active, min_chunk),
                                ));
                            } else {
                                let chunk = (total_rows + active - 1) / active;
                                let r0 = tid * chunk;
                                let r1 = (r0 + chunk).min(total_rows);
                                if r0 < r1 {
                                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                        || func(ctx as *const (), r0, r1),
                                    ));
                                }
                            }
                        }
                        // Every worker MUST acknowledge the epoch so sh.job is never overwritten while any worker reads it
                        sh.done.0.fetch_add(1, Ordering::Release);
                    }
                });
            if res.is_ok() {
                spawned += 1;
            }
        }
        RustPool {
            n_threads: spawned,
            dispatch_lock: Mutex::new(()),
            shared,
        }
    })
}

/// Execute `f(r0, r1)` in parallel across disjoint row ranges `[0..total_rows)` using the persistent spin pool.
#[inline]
pub fn parallel_rows<F>(total_rows: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    let pool = get_pool();
    let active = pool.n_threads.min(total_rows);
    if active <= 1 {
        if total_rows > 0 {
            f(0, total_rows);
        }
        return;
    }

    fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), r0: usize, r1: usize) {
        let f_ref = unsafe { &*(ctx as *const F) };
        f_ref(r0, r1);
    }

    let _guard = pool.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
    let sh = &pool.shared;
    let use_gss = total_rows >= active * 8;
    let min_chunk = if total_rows >= 4096 { 32 } else if total_rows >= 512 { 16 } else { 8 };
    sh.done.0.store(0, Ordering::Relaxed);
    sh.next_row.0.store(0, Ordering::Relaxed);
    unsafe {
        *sh.job.get() = JobDesc {
            func: trampoline::<F>,
            ctx: (&f as *const F) as usize,
            total_rows,
            active_threads: active,
            min_chunk,
            use_gss,
        };
    }
    let next_epoch = sh.epoch.0.load(Ordering::Relaxed).wrapping_add(1);
    sh.epoch.0.store(next_epoch, Ordering::SeqCst);
    if sh.sleeping.0.load(Ordering::SeqCst) > 0 {
        let mut wl = sh.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
        *wl = next_epoch;
        sh.wait_cv.notify_all();
    }

    struct BarrierGuard<'a> {
        sh: &'a PoolShared,
        need: usize,
    }
    impl<'a> Drop for BarrierGuard<'a> {
        fn drop(&mut self) {
            let mut spins = 0u32;
            while self.sh.done.0.load(Ordering::Acquire) < self.need {
                if spins < 2048 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    thread::yield_now();
                }
            }
        }
    }
    let _barrier = BarrierGuard {
        sh,
        need: pool.n_threads - 1,
    };

    // Calling thread participates immediately (via GSS work-stealing or static shard 0)
    if use_gss {
        run_gss_worker(sh, trampoline::<F>, (&f as *const F) as usize, total_rows, active, min_chunk);
    } else {
        let chunk = (total_rows + active - 1) / active;
        let r1 = chunk.min(total_rows);
        if r1 > 0 {
            f(0, r1);
        }
    }
}

// ============================================================================
// AVX2 + FMA + F16C Micro-Kernels
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let s128 = _mm_add_ps(_mm256_castps256_ps128(v), hi);
    let shuf = _mm_movehdup_ps(s128);
    let s2 = _mm_add_ps(s128, shuf);
    let s3 = _mm_add_ss(s2, _mm_movehl_ps(shuf, s2));
    _mm_cvtss_f32(s3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i + 16 <= n {
        let va0 = _mm256_loadu_ps(ap.add(i));
        let vb0 = _mm256_loadu_ps(bp.add(i));
        let va1 = _mm256_loadu_ps(ap.add(i + 8));
        let vb1 = _mm256_loadu_ps(bp.add(i + 8));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let va = _mm256_loadu_ps(ap.add(i));
        let vb = _mm256_loadu_ps(bp.add(i));
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }
    let mut sum = hsum256_ps(acc0);
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_bytes_2row_avx2(row0: &[u8], row1: &[u8], x: &[f32], cols: usize) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mut a00 = _mm256_setzero_ps();
    let mut a01 = _mm256_setzero_ps();
    let mut a10 = _mm256_setzero_ps();
    let mut a11 = _mm256_setzero_ps();
    let mut i = 0usize;
    let r0p = row0.as_ptr() as *const f32;
    let r1p = row1.as_ptr() as *const f32;
    let xp = x.as_ptr();
    while i + 16 <= cols {
        let vx0 = _mm256_loadu_ps(xp.add(i));
        let vx1 = _mm256_loadu_ps(xp.add(i + 8));
        a00 = _mm256_fmadd_ps(_mm256_loadu_ps(r0p.add(i)), vx0, a00);
        a10 = _mm256_fmadd_ps(_mm256_loadu_ps(r1p.add(i)), vx0, a10);
        a01 = _mm256_fmadd_ps(_mm256_loadu_ps(r0p.add(i + 8)), vx1, a01);
        a11 = _mm256_fmadd_ps(_mm256_loadu_ps(r1p.add(i + 8)), vx1, a11);
        i += 16;
    }
    a00 = _mm256_add_ps(a00, a01);
    a10 = _mm256_add_ps(a10, a11);
    while i + 8 <= cols {
        let vx = _mm256_loadu_ps(xp.add(i));
        a00 = _mm256_fmadd_ps(_mm256_loadu_ps(r0p.add(i)), vx, a00);
        a10 = _mm256_fmadd_ps(_mm256_loadu_ps(r1p.add(i)), vx, a10);
        i += 8;
    }
    let mut s0 = hsum256_ps(a00);
    let mut s1 = hsum256_ps(a10);
    while i < cols {
        let xv = *xp.add(i);
        s0 += std::ptr::read_unaligned(r0p.add(i)) * xv;
        s1 += std::ptr::read_unaligned(r1p.add(i)) * xv;
        i += 1;
    }
    (s0, s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_bytes_avx2(row: &[u8], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let rp = row.as_ptr() as *const f32;
    let xp = x.as_ptr();
    while i + 16 <= cols {
        let va0 = _mm256_loadu_ps(rp.add(i));
        let vb0 = _mm256_loadu_ps(xp.add(i));
        let va1 = _mm256_loadu_ps(rp.add(i + 8));
        let vb1 = _mm256_loadu_ps(xp.add(i + 8));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= cols {
        let va = _mm256_loadu_ps(rp.add(i));
        let vb = _mm256_loadu_ps(xp.add(i));
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }
    let mut sum = hsum256_ps(acc0);
    while i < cols {
        let p = i * 4;
        let wv = f32::from_le_bytes([
            *row.get_unchecked(p),
            *row.get_unchecked(p + 1),
            *row.get_unchecked(p + 2),
            *row.get_unchecked(p + 3),
        ]);
        sum += wv * *xp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_row_f16c(row: &[u8], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let rp = row.as_ptr();
    let xp = x.as_ptr();
    while i + 16 <= cols {
        let h0 = _mm_loadu_si128(rp.add(i * 2) as *const __m128i);
        let h1 = _mm_loadu_si128(rp.add((i + 8) * 2) as *const __m128i);
        let w0 = _mm256_cvtph_ps(h0);
        let w1 = _mm256_cvtph_ps(h1);
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(i + 8)), acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= cols {
        let h0 = _mm_loadu_si128(rp.add(i * 2) as *const __m128i);
        let w0 = _mm256_cvtph_ps(h0);
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), acc0);
        i += 8;
    }
    let mut sum = hsum256_ps(acc0);
    while i < cols {
        let p = i * 2;
        let bits = u16::from_le_bytes([*row.get_unchecked(p), *row.get_unchecked(p + 1)]);
        sum += f16_fast(bits) * *xp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], w: f32) {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let vw = _mm256_set1_ps(w);
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        let d0 = _mm256_loadu_ps(dp.add(i));
        let s0 = _mm256_loadu_ps(sp.add(i));
        let d1 = _mm256_loadu_ps(dp.add(i + 8));
        let s1 = _mm256_loadu_ps(sp.add(i + 8));
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(vw, s0, d0));
        _mm256_storeu_ps(dp.add(i + 8), _mm256_fmadd_ps(vw, s1, d1));
        i += 16;
    }
    while i + 8 <= n {
        let d0 = _mm256_loadu_ps(dp.add(i));
        let s0 = _mm256_loadu_ps(sp.add(i));
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(vw, s0, d0));
        i += 8;
    }
    while i < n {
        *dp.add(i) += w * *sp.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn axpy_f32_neon(dst: &mut [f32], src: &[f32], w: f32) {
    use std::arch::aarch64::*;
    let n = dst.len().min(src.len());
    let vw = vdupq_n_f32(w);
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let d0 = vld1q_f32(dp.add(i));
        let s0 = vld1q_f32(sp.add(i));
        let d1 = vld1q_f32(dp.add(i + 4));
        let s1 = vld1q_f32(sp.add(i + 4));
        vst1q_f32(dp.add(i), vfmaq_f32(d0, s0, vw));
        vst1q_f32(dp.add(i + 4), vfmaq_f32(d1, s1, vw));
        i += 8;
    }
    while i < n {
        *dp.add(i) += w * *sp.add(i);
        i += 1;
    }
}

#[inline]
pub fn axpy_f32(dst: &mut [f32], src: &[f32], w: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if cpu_caps_ref().avx2_fma && dst.len() >= 8 {
            unsafe { axpy_f32_avx2(dst, src, w) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if dst.len() >= 8 {
            unsafe { axpy_f32_neon(dst, src, w) };
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += w * s;
    }
}

// ============================================================================
// High-Throughput AVX2+FMA Elementwise & Quantized KV-Cache Primitives
// ============================================================================

/// Fast 8-wide AVX2+FMA `exp(x)` (Cody-Waite range reduction + 6th-order minimax polynomial, < 2e-7 rel err).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let lo = _mm256_set1_ps(-88.376_262_664_794_9);
    let hi = _mm256_set1_ps(88.376_262_664_794_9);
    let xc = _mm256_max_ps(_mm256_min_ps(x, hi), lo);
    let log2e = _mm256_set1_ps(1.442_695_040_888_963_4);
    let ln2_hi = _mm256_set1_ps(0.693_359_375);
    let ln2_lo = _mm256_set1_ps(-2.121_944_40e-4);

    let fx = _mm256_round_ps(_mm256_mul_ps(xc, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, xc));

    // Degree-6 Taylor/minimax polynomial on [-ln(2)/2, ln(2)/2]
    let c6 = _mm256_set1_ps(1.388_888_9e-3);
    let c5 = _mm256_set1_ps(8.333_334e-3);
    let c4 = _mm256_set1_ps(4.166_666_8e-2);
    let c3 = _mm256_set1_ps(1.666_666_7e-1);
    let c2 = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);

    let mut p = _mm256_fmadd_ps(c6, r, c5);
    p = _mm256_fmadd_ps(p, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, one);
    p = _mm256_fmadd_ps(p, r, one);

    let emm0 = _mm256_cvtps_epi32(fx);
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(emm0, _mm256_set1_epi32(127)), 23));
    _mm256_mul_ps(p, pow2n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_inplace_avx2(x: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_mut_ptr();
    // Pass 1: find max (loaded value as 1st arg prevents x86 VMAXPS NaN poisoning!)
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        vmax = _mm256_max_ps(_mm256_loadu_ps(xp.add(i)), vmax);
        i += 8;
    }
    let m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
    let mut max_v = _mm_cvtss_f32(m32);
    while i < n {
        let v = *xp.add(i);
        if v > max_v {
            max_v = v;
        }
        i += 1;
    }
    // Pass 2: exp(x - max) & sum
    let vmax_b = _mm256_set1_ps(max_v);
    let mut vsum = _mm256_setzero_ps();
    i = 0;
    while i + 8 <= n {
        let e = exp_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), vmax_b));
        _mm256_storeu_ps(xp.add(i), e);
        vsum = _mm256_add_ps(vsum, e);
        i += 8;
    }
    let mut sum = hsum256_ps(vsum);
    while i < n {
        let e = (*xp.add(i) - max_v).exp();
        *xp.add(i) = e;
        sum += e;
        i += 1;
    }
    // Pass 3: normalize
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    let vinv = _mm256_set1_ps(inv);
    i = 0;
    while i + 8 <= n {
        _mm256_storeu_ps(xp.add(i), _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vinv));
        i += 8;
    }
    while i < n {
        *xp.add(i) *= inv;
        i += 1;
    }
}

/// In-place numerically stable Softmax with AVX2+FMA fast `exp_ps`.
#[inline]
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if cpu_caps_ref().avx2_fma && x.len() >= 16 {
        unsafe { softmax_inplace_avx2(x) };
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_sub_max_sum_inplace_avx2(x: &mut [f32], max_v: f32) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_mut_ptr();
    let vmax = _mm256_set1_ps(max_v);
    let mut vsum = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let e = exp_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), vmax));
        _mm256_storeu_ps(xp.add(i), e);
        vsum = _mm256_add_ps(vsum, e);
        i += 8;
    }
    let mut sum = hsum256_ps(vsum);
    while i < n {
        let e = (*xp.add(i) - max_v).exp();
        *xp.add(i) = e;
        sum += e;
        i += 1;
    }
    sum
}

/// AVX2+FMA fused `x[i] = exp(x[i] - max_v)` returning `sum(x)` for FlashAttention-2 online softmax tiles.
#[inline]
pub fn exp_sub_max_sum_inplace(x: &mut [f32], max_v: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if cpu_caps_ref().avx2_fma && x.len() >= 8 {
        return unsafe { exp_sub_max_sum_inplace_avx2(x, max_v) };
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scale_add_inplace_f32_avx2(dst: &mut [f32], scale: f32, bias: f32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let vs = _mm256_set1_ps(scale);
    let vb = _mm256_set1_ps(bias);
    let mut i = 0usize;
    if bias == 0.0 {
        while i + 16 <= n {
            _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(_mm256_loadu_ps(dp.add(i)), vs));
            _mm256_storeu_ps(dp.add(i + 8), _mm256_mul_ps(_mm256_loadu_ps(dp.add(i + 8)), vs));
            i += 16;
        }
        while i + 8 <= n {
            _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(_mm256_loadu_ps(dp.add(i)), vs));
            i += 8;
        }
        while i < n {
            *dp.add(i) *= scale;
            i += 1;
        }
    } else {
        while i + 16 <= n {
            _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(_mm256_loadu_ps(dp.add(i)), vs, vb));
            _mm256_storeu_ps(dp.add(i + 8), _mm256_fmadd_ps(_mm256_loadu_ps(dp.add(i + 8)), vs, vb));
            i += 16;
        }
        while i + 8 <= n {
            _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(_mm256_loadu_ps(dp.add(i)), vs, vb));
            i += 8;
        }
        while i < n {
            *dp.add(i) = *dp.add(i) * scale + bias;
            i += 1;
        }
    }
}

/// AVX2+FMA `dst[i] = dst[i] * scale + bias` for FlashAttention-2 online rescaling & K8V4 finalization.
#[inline]
pub fn scale_add_inplace_f32(dst: &mut [f32], scale: f32, bias: f32) {
    #[cfg(target_arch = "x86_64")]
    if cpu_caps_ref().avx2_fma && dst.len() >= 8 {
        unsafe { scale_add_inplace_f32_avx2(dst, scale, bias) };
        return;
    }
    if bias == 0.0 {
        for v in dst.iter_mut() {
            *v *= scale;
        }
    } else {
        for v in dst.iter_mut() {
            *v = *v * scale + bias;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_mul_inplace_avx2(gate: &mut [f32], up: &[f32]) {
    use std::arch::x86_64::*;
    let n = gate.len().min(up.len());
    let gp = gate.as_mut_ptr();
    let up_p = up.as_ptr();
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let g = _mm256_loadu_ps(gp.add(i));
        let u = _mm256_loadu_ps(up_p.add(i));
        let neg_g = _mm256_sub_ps(zero, g);
        let denom = _mm256_add_ps(one, exp_ps_avx2(neg_g));
        let res = _mm256_mul_ps(_mm256_div_ps(g, denom), u);
        _mm256_storeu_ps(gp.add(i), res);
        i += 8;
    }
    while i < n {
        let g = *gp.add(i);
        *gp.add(i) = (g / (1.0 + (-g).exp())) * *up_p.add(i);
        i += 1;
    }
}

/// Fused SwiGLU activation: `gate[i] = SiLU(gate[i]) * up[i]` via AVX2+FMA `exp_ps`.
#[inline]
pub fn silu_mul_inplace(gate: &mut [f32], up: &[f32]) {
    let n = gate.len().min(up.len());
    #[cfg(target_arch = "x86_64")]
    if cpu_caps_ref().avx2_fma && n >= 8 {
        unsafe { silu_mul_inplace_avx2(&mut gate[..n], &up[..n]) };
        return;
    }
    for i in 0..n {
        let g = gate[i];
        gate[i] = (g / (1.0 + (-g).exp())) * up[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_mul_inplace_avx2(gate: &mut [f32], up: &[f32]) {
    use std::arch::x86_64::*;
    let n = gate.len().min(up.len());
    let gp = gate.as_mut_ptr();
    let up_p = up.as_ptr();
    // GELU(x) = x / (1 + exp(-2 * sqrt(2/pi) * (x + 0.044715 * x^3)))
    let c_cube = _mm256_set1_ps(0.044715f32);
    let c_neg2k = _mm256_set1_ps(-1.5957691216f32);
    let one = _mm256_set1_ps(1.0f32);
    let mut i = 0usize;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(gp.add(i));
        let u = _mm256_loadu_ps(up_p.add(i));
        let x3 = _mm256_mul_ps(_mm256_mul_ps(x, x), x);
        let arg = _mm256_mul_ps(_mm256_fmadd_ps(c_cube, x3, x), c_neg2k);
        let e = exp_ps_avx2(arg);
        let gelu = _mm256_div_ps(x, _mm256_add_ps(one, e));
        _mm256_storeu_ps(gp.add(i), _mm256_mul_ps(gelu, u));
        i += 8;
    }
    while i < n {
        let g = *gp.add(i);
        let t = (0.7978845608f32 * (g + 0.044715f32 * g * g * g)).tanh();
        *gp.add(i) = 0.5f32 * g * (1.0f32 + t) * *up_p.add(i);
        i += 1;
    }
}

/// Fused GeGLU activation (Gemma 2/3/4): `gate[i] = GELU_tanh(gate[i]) * up[i]`.
#[inline]
pub fn gelu_mul_inplace(gate: &mut [f32], up: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if cpu_caps_ref().avx2_fma && gate.len().min(up.len()) >= 8 {
            unsafe {
                gelu_mul_inplace_avx2(gate, up);
            }
            return;
        }
    }
    let n = gate.len().min(up.len());
    for i in 0..n {
        let g = gate[i];
        let g3 = g * g * g;
        let t = (0.7978845608f32 * (g + 0.044715f32 * g3)).tanh();
        gate[i] = 0.5f32 * g * (1.0f32 + t) * up[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn relu2_inplace_avx2(x: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_mut_ptr();
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let v0 = _mm256_max_ps(_mm256_loadu_ps(xp.add(i)), zero);
        let v1 = _mm256_max_ps(_mm256_loadu_ps(xp.add(i + 8)), zero);
        _mm256_storeu_ps(xp.add(i), _mm256_mul_ps(v0, v0));
        _mm256_storeu_ps(xp.add(i + 8), _mm256_mul_ps(v1, v1));
        i += 16;
    }
    while i + 8 <= n {
        let v0 = _mm256_max_ps(_mm256_loadu_ps(xp.add(i)), zero);
        _mm256_storeu_ps(xp.add(i), _mm256_mul_ps(v0, v0));
        i += 8;
    }
    while i < n {
        let v = *xp.add(i);
        *xp.add(i) = if v > 0.0 { v * v } else { 0.0 };
        i += 1;
    }
}

/// Non-gated `ReLU^2` activation (Nemotron-H / Nemotron-3.5): `x[i] = max(0, x[i])^2` (AVX2).
#[inline]
pub fn relu2_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if cpu_caps_ref().avx2_fma && x.len() >= 8 {
        unsafe { relu2_inplace_avx2(x) };
        return;
    }
    for v in x.iter_mut() {
        *v = if *v > 0.0 { *v * *v } else { 0.0 };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sigmoid_mul_inplace_avx2(dst: &mut [f32], gate: &[f32]) {
    use std::arch::x86_64::*;
    let n = dst.len().min(gate.len());
    let dp = dst.as_mut_ptr();
    let gp = gate.as_ptr();
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let d = _mm256_loadu_ps(dp.add(i));
        let g = _mm256_loadu_ps(gp.add(i));
        let sig = _mm256_div_ps(one, _mm256_add_ps(one, exp_ps_avx2(_mm256_sub_ps(zero, g))));
        _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(d, sig));
        i += 8;
    }
    while i < n {
        let g = *gp.add(i);
        *dp.add(i) *= 1.0 / (1.0 + (-g).exp());
        i += 1;
    }
}

/// Sigmoid-gated multiply (MiniCPM5 `attn_gate`): `dst[i] *= sigmoid(gate[i])` (AVX2).
#[inline]
pub fn sigmoid_mul_inplace(dst: &mut [f32], gate: &[f32]) {
    let n = dst.len().min(gate.len());
    #[cfg(target_arch = "x86_64")]
    if cpu_caps_ref().avx2_fma && n >= 8 {
        unsafe { sigmoid_mul_inplace_avx2(&mut dst[..n], &gate[..n]) };
        return;
    }
    for i in 0..n {
        dst[i] *= 1.0 / (1.0 + (-gate[i]).exp());
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rms_norm_inplace_f32_avx2(x: &mut [f32], w: &[f32], eps: f32) {
    use std::arch::x86_64::*;
    let n = x.len().min(w.len());
    let xp = x.as_mut_ptr();
    let wp = w.as_ptr();
    let mut ss0 = _mm256_setzero_ps();
    let mut ss1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let v0 = _mm256_loadu_ps(xp.add(i));
        let v1 = _mm256_loadu_ps(xp.add(i + 8));
        ss0 = _mm256_fmadd_ps(v0, v0, ss0);
        ss1 = _mm256_fmadd_ps(v1, v1, ss1);
        i += 16;
    }
    ss0 = _mm256_add_ps(ss0, ss1);
    while i + 8 <= n {
        let v0 = _mm256_loadu_ps(xp.add(i));
        ss0 = _mm256_fmadd_ps(v0, v0, ss0);
        i += 8;
    }
    let mut ss = hsum256_ps(ss0);
    while i < n {
        let v = *xp.add(i);
        ss += v * v;
        i += 1;
    }
    let inv = 1.0f32 / ((ss / (n as f32)) + eps).sqrt();
    let vinv = _mm256_set1_ps(inv);
    i = 0;
    while i + 16 <= n {
        let v0 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vinv);
        let v1 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 8)), vinv);
        _mm256_storeu_ps(xp.add(i), _mm256_mul_ps(v0, _mm256_loadu_ps(wp.add(i))));
        _mm256_storeu_ps(xp.add(i + 8), _mm256_mul_ps(v1, _mm256_loadu_ps(wp.add(i + 8))));
        i += 16;
    }
    while i + 8 <= n {
        let v0 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vinv);
        _mm256_storeu_ps(xp.add(i), _mm256_mul_ps(v0, _mm256_loadu_ps(wp.add(i))));
        i += 8;
    }
    while i < n {
        *xp.add(i) = *xp.add(i) * inv * *wp.add(i);
        i += 1;
    }
}

/// Zero-copy in-place AVX2+FMA RMSNorm (eliminates temporary buffer allocation & copy pass).
#[inline]
pub fn rms_norm_inplace_f32(x: &mut [f32], w: &[f32], eps: f32) {
    let n = x.len().min(w.len());
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if cpu_caps_ref().avx2_fma && n >= 8 {
        unsafe { rms_norm_inplace_f32_avx2(&mut x[..n], &w[..n], eps) };
        return;
    }
    let ss = dot_f32(&x[..n], &x[..n]);
    let inv = 1.0f32 / ((ss / (n as f32)) + eps).sqrt();
    for i in 0..n {
        x[i] = x[i] * inv * w[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rms_norm_f32_avx2(dst: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    use std::arch::x86_64::*;
    let n = dst.len().min(x.len()).min(w.len());
    let xp = x.as_ptr();
    let wp = w.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut ss0 = _mm256_setzero_ps();
    let mut ss1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let v0 = _mm256_loadu_ps(xp.add(i));
        let v1 = _mm256_loadu_ps(xp.add(i + 8));
        ss0 = _mm256_fmadd_ps(v0, v0, ss0);
        ss1 = _mm256_fmadd_ps(v1, v1, ss1);
        i += 16;
    }
    ss0 = _mm256_add_ps(ss0, ss1);
    while i + 8 <= n {
        let v0 = _mm256_loadu_ps(xp.add(i));
        ss0 = _mm256_fmadd_ps(v0, v0, ss0);
        i += 8;
    }
    let mut ss = hsum256_ps(ss0);
    while i < n {
        let v = *xp.add(i);
        ss += v * v;
        i += 1;
    }
    let inv = 1.0f32 / ((ss / n as f32) + eps).sqrt();
    let vinv = _mm256_set1_ps(inv);
    i = 0;
    while i + 16 <= n {
        let r0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vinv), _mm256_loadu_ps(wp.add(i)));
        let r1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 8)), vinv), _mm256_loadu_ps(wp.add(i + 8)));
        _mm256_storeu_ps(dp.add(i), r0);
        _mm256_storeu_ps(dp.add(i + 8), r1);
        i += 16;
    }
    while i + 8 <= n {
        let r0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vinv), _mm256_loadu_ps(wp.add(i)));
        _mm256_storeu_ps(dp.add(i), r0);
        i += 8;
    }
    while i < n {
        *dp.add(i) = *xp.add(i) * inv * *wp.add(i);
        i += 1;
    }
}

/// AVX2+FMA RMSNorm: `dst[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i]`.
#[inline]
pub fn rms_norm_f32(dst: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let n = dst.len().min(x.len()).min(w.len());
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if cpu_caps_ref().avx2_fma && n >= 8 {
        unsafe { rms_norm_f32_avx2(&mut dst[..n], &x[..n], &w[..n], eps) };
        return;
    }
    let mut ss = 0.0f32;
    for &v in &x[..n] {
        ss += v * v;
    }
    let inv = 1.0f32 / ((ss / n as f32) + eps).sqrt();
    for i in 0..n {
        dst[i] = x[i] * inv * w[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_inplace_f32_avx2(dst: &mut [f32], src: &[f32]) {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        _mm256_storeu_ps(dp.add(i), _mm256_add_ps(_mm256_loadu_ps(dp.add(i)), _mm256_loadu_ps(sp.add(i))));
        _mm256_storeu_ps(dp.add(i + 8), _mm256_add_ps(_mm256_loadu_ps(dp.add(i + 8)), _mm256_loadu_ps(sp.add(i + 8))));
        i += 16;
    }
    while i + 8 <= n {
        _mm256_storeu_ps(dp.add(i), _mm256_add_ps(_mm256_loadu_ps(dp.add(i)), _mm256_loadu_ps(sp.add(i))));
        i += 8;
    }
    while i < n {
        *dp.add(i) += *sp.add(i);
        i += 1;
    }
}

/// Vector residual add: `dst[i] += src[i]`.
#[inline]
pub fn add_inplace_f32(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    #[cfg(target_arch = "x86_64")]
    if cpu_caps_ref().avx2_fma && n >= 8 {
        unsafe { add_inplace_f32_avx2(&mut dst[..n], &src[..n]) };
        return;
    }
    for i in 0..n {
        dst[i] += src[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_i8_avx2(a: &[f32], b: &[i8]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let q16 = _mm_loadu_si128(bp.add(i) as *const __m128i);
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q16));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q16, 8)));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), f0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), f1, acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let q8 = _mm_loadl_epi64(bp.add(i) as *const __m128i);
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), f0, acc0);
        i += 8;
    }
    let mut sum = hsum256_ps(acc0);
    while i < n {
        sum += *ap.add(i) * (*bp.add(i) as f32);
        i += 1;
    }
    sum
}

/// AVX2+FMA `f32 . i8` dot product for `K8` / `K8V4` KV-cache attention scores.
#[inline]
pub fn dot_f32_i8(a: &[f32], b: &[i8]) -> f32 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    if cpu_caps_ref().avx2_fma && n >= 8 {
        return unsafe { dot_f32_i8_avx2(&a[..n], &b[..n]) };
    }
    let mut sum = 0.0f32;
    for i in 0..n {
        sum += a[i] * (b[i] as f32);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_i8_avx2(dst: &mut [f32], src: &[i8], scale: f32) {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vs = _mm256_set1_ps(scale);
    let mut i = 0usize;
    while i + 16 <= n {
        let q16 = _mm_loadu_si128(sp.add(i) as *const __m128i);
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q16));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q16, 8)));
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(vs, f0, _mm256_loadu_ps(dp.add(i))));
        _mm256_storeu_ps(dp.add(i + 8), _mm256_fmadd_ps(vs, f1, _mm256_loadu_ps(dp.add(i + 8))));
        i += 16;
    }
    while i + 8 <= n {
        let q8 = _mm_loadl_epi64(sp.add(i) as *const __m128i);
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(vs, f0, _mm256_loadu_ps(dp.add(i))));
        i += 8;
    }
    while i < n {
        *dp.add(i) += scale * (*sp.add(i) as f32);
        i += 1;
    }
}

/// AVX2+FMA `dst[i] += scale * (src[i] as f32)` for `K8` V-cache accumulation.
#[inline]
pub fn axpy_f32_i8(dst: &mut [f32], src: &[i8], scale: f32) {
    let n = dst.len().min(src.len());
    #[cfg(target_arch = "x86_64")]
    if cpu_caps_ref().avx2_fma && n >= 8 {
        unsafe { axpy_f32_i8_avx2(&mut dst[..n], &src[..n], scale) };
        return;
    }
    for i in 0..n {
        dst[i] += scale * (src[i] as f32);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_u4_avx2(dst: &mut [f32], packed: &[u8], scale: f32) {
    use std::arch::x86_64::*;
    let n = dst.len().min(packed.len() * 2);
    let dp = dst.as_mut_ptr();
    let pp = packed.as_ptr();
    let vs = _mm256_set1_ps(scale);
    let mask0f = _mm_set1_epi8(0x0f);
    let mut i = 0usize;
    // Each 8 packed bytes = 16 interleaved nibbles (lo0, hi0, lo1, hi1, ..., lo7, hi7)
    while i + 16 <= n {
        let p8 = _mm_loadl_epi64(pp.add(i / 2) as *const __m128i);
        let lo = _mm_and_si128(p8, mask0f);
        let hi = _mm_and_si128(_mm_srli_epi16(p8, 4), mask0f);
        let inter = _mm_unpacklo_epi8(lo, hi); // [lo0, hi0, lo1, hi1, ..., lo7, hi7]
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(inter));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(inter, 8)));
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(vs, f0, _mm256_loadu_ps(dp.add(i))));
        _mm256_storeu_ps(dp.add(i + 8), _mm256_fmadd_ps(vs, f1, _mm256_loadu_ps(dp.add(i + 8))));
        i += 16;
    }
    while i + 1 < n {
        let b = *pp.add(i / 2);
        *dp.add(i) += scale * ((b & 0x0f) as f32);
        *dp.add(i + 1) += scale * ((b >> 4) as f32);
        i += 2;
    }
    if i < n {
        *dp.add(i) += scale * ((*pp.add(i / 2) & 0x0f) as f32);
    }
}

/// AVX2+FMA `dst[2j] += scale * (packed[j] & 0xf)`, `dst[2j+1] += scale * (packed[j] >> 4)` for `K8V4` V-cache.
#[inline]
pub fn axpy_f32_u4(dst: &mut [f32], packed: &[u8], scale: f32) {
    let n = dst.len().min(packed.len() * 2);
    #[cfg(target_arch = "x86_64")]
    if cpu_caps_ref().avx2_fma && n >= 16 {
        unsafe { axpy_f32_u4_avx2(&mut dst[..n], packed, scale) };
        return;
    }
    for j in 0..(n / 2) {
        let b = packed[j];
        dst[j * 2] += scale * ((b & 0x0f) as f32);
        dst[j * 2 + 1] += scale * ((b >> 4) as f32);
    }
    if (n & 1) != 0 {
        dst[n - 1] += scale * ((packed[n / 2] & 0x0f) as f32);
    }
}

/// Single-Pass NaN-Safe AVX2 Argmax (tracks winning `(vmax, vidx)` per lane; ZERO second pass over 786 KB!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn argmax_f32_avx2(x: &[f32]) -> usize {
    use std::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_ptr();
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut vidx = _mm256_setzero_si256();
    let mut cur_idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let step8 = _mm256_set1_epi32(8);
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(xp.add(i));
        // Ordered strictly-greater: false whenever `v` is NaN -> zero NaN poisoning & preserves first index on ties!
        let gt = _mm256_cmp_ps(v, vmax, _CMP_GT_OQ);
        vmax = _mm256_blendv_ps(vmax, v, gt);
        vidx = _mm256_blendv_epi8(vidx, cur_idx, _mm256_castps_si256(gt));
        cur_idx = _mm256_add_epi32(cur_idx, step8);
        i += 8;
    }
    let mut vals = [f32::NEG_INFINITY; 8];
    let mut idxs = [0i32; 8];
    _mm256_storeu_ps(vals.as_mut_ptr(), vmax);
    _mm256_storeu_si256(idxs.as_mut_ptr() as *mut __m256i, vidx);
    let mut best_v = f32::NEG_INFINITY;
    let mut best_i = 0usize;
    for lane in 0..8 {
        let v = vals[lane];
        let idx = idxs[lane] as usize;
        if v > best_v || (v == best_v && idx < best_i) {
            best_v = v;
            best_i = idx;
        }
    }
    while i < n {
        let v = *xp.add(i);
        if v > best_v {
            best_v = v;
            best_i = i;
        }
        i += 1;
    }
    best_i
}

/// Fast AVX2 `argmax` over slice `x` (returns `0` for empty slice).
#[inline]
pub fn argmax_f32(x: &[f32]) -> usize {
    if x.is_empty() {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    if cpu_caps_ref().avx2_fma && x.len() >= 16 {
        return unsafe { argmax_f32_avx2(x) };
    }
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in x.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if cpu_caps_ref().avx2_fma {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    let mut sum = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_0_row_avx2(row: &[u8], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = cols / 32;
    let mask_lo = _mm_set1_epi8(0x0f);
    let bias8 = _mm_set1_epi8(8);
    let lut = f16_lut();
    let mut total = _mm256_setzero_ps();
    for b in 0..nb {
        let bo = b * 18;
        let bits = u16::from_le_bytes([*row.get_unchecked(bo), *row.get_unchecked(bo + 1)]);
        let vsc = _mm256_set1_ps(*lut.get_unchecked(bits as usize));
        let qv = _mm_loadu_si128(row.as_ptr().add(bo + 2) as *const __m128i);
        let lo16 = _mm_sub_epi8(_mm_and_si128(qv, mask_lo), bias8);
        let hi16 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qv, 4), mask_lo), bias8);

        let xp = x.as_ptr().add(b * 32);
        let mut acc = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16)),
            _mm256_loadu_ps(xp),
        );
        acc = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8))),
            _mm256_loadu_ps(xp.add(8)),
            acc,
        );
        acc = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16)),
            _mm256_loadu_ps(xp.add(16)),
            acc,
        );
        acc = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8))),
            _mm256_loadu_ps(xp.add(24)),
            acc,
        );
        total = _mm256_fmadd_ps(acc, vsc, total);
    }
    hsum256_ps(total)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_0_row_avx2(row: &[u8], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = cols / 32;
    let lut = f16_lut();
    let mut total = _mm256_setzero_ps();
    for b in 0..nb {
        let bo = b * 34;
        let bits = u16::from_le_bytes([*row.get_unchecked(bo), *row.get_unchecked(bo + 1)]);
        let vsc = _mm256_set1_ps(*lut.get_unchecked(bits as usize));
        let qp = row.as_ptr().add(bo + 2);
        let xp = x.as_ptr().add(b * 32);
        let q0 = _mm_loadu_si128(qp as *const __m128i);
        let q1 = _mm_loadu_si128(qp.add(16) as *const __m128i);
        let mut acc = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)),
            _mm256_loadu_ps(xp),
        );
        acc = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))),
            _mm256_loadu_ps(xp.add(8)),
            acc,
        );
        acc = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)),
            _mm256_loadu_ps(xp.add(16)),
            acc,
        );
        acc = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))),
            _mm256_loadu_ps(xp.add(24)),
            acc,
        );
        total = _mm256_fmadd_ps(acc, vsc, total);
    }
    hsum256_ps(total)
}

#[inline]
pub fn dot_q4_0_row(row: &[u8], x: &[f32], cols: usize) -> f32 {
    let nb = cols / 32;
    if cols % 32 != 0 || x.len() < cols || row.len() < nb.saturating_mul(18) {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if cpu_caps_ref().avx2_fma && cols >= 32 {
            return unsafe { dot_q4_0_row_avx2(row, x, cols) };
        }
    }
    let mut sum = 0.0f32;
    for b in 0..nb {
        let bo = b * 18;
        let sc = f16_fast(u16::from_le_bytes([row[bo], row[bo + 1]]));
        let qs = &row[bo + 2..bo + 18];
        let xb = &x[b * 32..b * 32 + 32];
        let mut acc = 0.0f32;
        for j in 0..16 {
            let byte = qs[j];
            let lo = ((byte & 0x0f) as i32 - 8) as f32;
            let hi = (((byte >> 4) & 0x0f) as i32 - 8) as f32;
            acc += lo * xb[j] + hi * xb[j + 16];
        }
        sum += acc * sc;
    }
    sum
}

#[inline]
pub fn dot_q8_0_row(row: &[u8], x: &[f32], cols: usize) -> f32 {
    let nb = cols / 32;
    if cols % 32 != 0 || x.len() < cols || row.len() < nb.saturating_mul(34) {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if cpu_caps_ref().avx2_fma && cols >= 32 {
            return unsafe { dot_q8_0_row_avx2(row, x, cols) };
        }
    }
    let mut sum = 0.0f32;
    for b in 0..nb {
        let bo = b * 34;
        let sc = f16_fast(u16::from_le_bytes([row[bo], row[bo + 1]]));
        let qs = &row[bo + 2..bo + 34];
        let xb = &x[b * 32..b * 32 + 32];
        let mut acc = 0.0f32;
        for k in 0..32 {
            acc += (qs[k] as i8 as f32) * xb[k];
        }
        sum += acc * sc;
    }
    sum
}

#[inline(always)]
fn decode_q4k_scale_min(j: usize, sc: &[u8]) -> (u8, u8) {
    if j < 4 {
        (sc[j] & 63, sc[j + 4] & 63)
    } else {
        (
            (sc[j + 4] & 0x0f) | ((sc[j - 4] >> 6) << 4),
            (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_k_row_avx2(row: &[u8], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = cols / 256;
    let mask_lo = _mm_set1_epi8(0x0f);
    let lut = f16_lut();
    let mut total = _mm256_setzero_ps();
    let rp = row.as_ptr();
    let xp_base = x.as_ptr();

    for b in 0..nb {
        let bo = b * 144;
        let d_bits = u16::from_le_bytes([*rp.add(bo), *rp.add(bo + 1)]);
        let m_bits = u16::from_le_bytes([*rp.add(bo + 2), *rp.add(bo + 3)]);
        let d = *lut.get_unchecked(d_bits as usize);
        let dmin = *lut.get_unchecked(m_bits as usize);
        let scales = std::slice::from_raw_parts(rp.add(bo + 4), 12);
        let qs_ptr = rp.add(bo + 16);
        let xb_ptr = xp_base.add(b * 256);

        for chunk in 0..4usize {
            let is = chunk * 2;
            let (sc1, m1) = decode_q4k_scale_min(is, scales);
            let (sc2, m2) = decode_q4k_scale_min(is + 1, scales);
            let vd1 = _mm256_set1_ps(d * (sc1 as f32));
            let vn1 = _mm256_set1_ps(-dmin * (m1 as f32));
            let vd2 = _mm256_set1_ps(d * (sc2 as f32));
            let vn2 = _mm256_set1_ps(-dmin * (m2 as f32));

            let qp = qs_ptr.add(chunk * 32);
            let q0 = _mm_loadu_si128(qp as *const __m128i);
            let q1 = _mm_loadu_si128(qp.add(16) as *const __m128i);
            let lo0 = _mm_and_si128(q0, mask_lo);
            let lo1 = _mm_and_si128(q1, mask_lo);
            let hi0 = _mm_and_si128(_mm_srli_epi16(q0, 4), mask_lo);
            let hi1 = _mm_and_si128(_mm_srli_epi16(q1, 4), mask_lo);

            let xp1 = xb_ptr.add(chunk * 64);
            let x0 = _mm256_loadu_ps(xp1);
            let x1 = _mm256_loadu_ps(xp1.add(8));
            let x2 = _mm256_loadu_ps(xp1.add(16));
            let x3 = _mm256_loadu_ps(xp1.add(24));
            let sumx1 = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            let mut s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0)), x0);
            s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8))), x1, s1);
            s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1)), x2, s1);
            s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8))), x3, s1);

            let xp2 = xp1.add(32);
            let y0 = _mm256_loadu_ps(xp2);
            let y1 = _mm256_loadu_ps(xp2.add(8));
            let y2 = _mm256_loadu_ps(xp2.add(16));
            let y3 = _mm256_loadu_ps(xp2.add(24));
            let sumx2 = _mm256_add_ps(_mm256_add_ps(y0, y1), _mm256_add_ps(y2, y3));
            let mut s2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0)), y0);
            s2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8))), y1, s2);
            s2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1)), y2, s2);
            s2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8))), y3, s2);

            total = _mm256_fmadd_ps(vd1, s1, total);
            total = _mm256_fmadd_ps(vn1, sumx1, total);
            total = _mm256_fmadd_ps(vd2, s2, total);
            total = _mm256_fmadd_ps(vn2, sumx2, total);
        }
    }
    hsum256_ps(total)
}

#[inline]
pub fn dot_q4_k_row(row: &[u8], x: &[f32], cols: usize) -> f32 {
    let nb = cols / 256;
    if cols % 256 != 0 || x.len() < cols || row.len() < nb.saturating_mul(144) {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if cpu_caps_ref().avx2_fma && cols >= 256 {
            return unsafe { dot_q4_k_row_avx2(row, x, cols) };
        }
    }
    let mut sum = 0.0f32;
    for b in 0..nb {
        let bo = b * 144;
        let d = f16_fast(u16::from_le_bytes([row[bo], row[bo + 1]]));
        let dmin = f16_fast(u16::from_le_bytes([row[bo + 2], row[bo + 3]]));
        let scales = &row[bo + 4..bo + 16];
        let qs = &row[bo + 16..bo + 144];
        let xb = &x[b * 256..b * 256 + 256];
        let mut is = 0usize;
        let mut qoff = 0usize;
        for chunk in 0..4 {
            let (sc1, m1) = decode_q4k_scale_min(is, scales);
            let (sc2, m2) = decode_q4k_scale_min(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let xbase = chunk * 64;
            let mut s1 = 0.0f32;
            let mut sumx1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut sumx2 = 0.0f32;
            for l in 0..32 {
                let q = qs[qoff + l];
                let xv1 = xb[xbase + l];
                let xv2 = xb[xbase + 32 + l];
                s1 += ((q & 0x0f) as f32) * xv1;
                sumx1 += xv1;
                s2 += ((q >> 4) as f32) * xv2;
                sumx2 += xv2;
            }
            sum += d1 * s1 - min1 * sumx1 + d2 * s2 - min2 * sumx2;
            qoff += 32;
            is += 2;
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q6_k_row_avx2(row: &[u8], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = cols / 256;
    let mask_lo = _mm_set1_epi8(0x0f);
    let mask_hi = _mm_set1_epi8(0x30);
    let bias32 = _mm_set1_epi8(32);
    let lut = f16_lut();
    let mut total = _mm256_setzero_ps();
    let rp = row.as_ptr();
    let xp_base = x.as_ptr();

    for b in 0..nb {
        let bo = b * 210;
        let ql_ptr = rp.add(bo);
        let qh_ptr = rp.add(bo + 128);
        let sc_ptr = rp.add(bo + 192);
        let d_bits = u16::from_le_bytes([*rp.add(bo + 208), *rp.add(bo + 209)]);
        let d = *lut.get_unchecked(d_bits as usize);
        let xb_ptr = xp_base.add(b * 256);

        for n in 0..2usize {
            let ql_b = n * 64;
            let qh_b = n * 32;
            let sc_b = n * 8;
            let xb_b = n * 128;

            for is in 0..2usize {
                let l0 = is * 16;
                let qh_v = _mm_loadu_si128(qh_ptr.add(qh_b + l0) as *const __m128i);
                let ql0_v = _mm_loadu_si128(ql_ptr.add(ql_b + l0) as *const __m128i);
                let ql1_v = _mm_loadu_si128(ql_ptr.add(ql_b + l0 + 32) as *const __m128i);

                let q1 = _mm_sub_epi8(
                    _mm_or_si128(
                        _mm_and_si128(ql0_v, mask_lo),
                        _mm_and_si128(_mm_slli_epi16(qh_v, 4), mask_hi),
                    ),
                    bias32,
                );
                let q2 = _mm_sub_epi8(
                    _mm_or_si128(
                        _mm_and_si128(ql1_v, mask_lo),
                        _mm_and_si128(_mm_slli_epi16(qh_v, 2), mask_hi),
                    ),
                    bias32,
                );
                let q3 = _mm_sub_epi8(
                    _mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16(ql0_v, 4), mask_lo),
                        _mm_and_si128(qh_v, mask_hi),
                    ),
                    bias32,
                );
                let q4 = _mm_sub_epi8(
                    _mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16(ql1_v, 4), mask_lo),
                        _mm_and_si128(_mm_srli_epi16(qh_v, 2), mask_hi),
                    ),
                    bias32,
                );

                let xp = xb_ptr.add(xb_b + l0);
                let s1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))),
                    _mm256_loadu_ps(xp.add(8)),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), _mm256_loadu_ps(xp)),
                );
                let s2 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q2, 8))),
                    _mm256_loadu_ps(xp.add(40)),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2)), _mm256_loadu_ps(xp.add(32))),
                );
                let s3 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q3, 8))),
                    _mm256_loadu_ps(xp.add(72)),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3)), _mm256_loadu_ps(xp.add(64))),
                );
                let s4 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q4, 8))),
                    _mm256_loadu_ps(xp.add(104)),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q4)), _mm256_loadu_ps(xp.add(96))),
                );

                let sc1 = _mm256_set1_ps(d * (*sc_ptr.add(sc_b + is) as i8 as f32));
                let sc2 = _mm256_set1_ps(d * (*sc_ptr.add(sc_b + is + 2) as i8 as f32));
                let sc3 = _mm256_set1_ps(d * (*sc_ptr.add(sc_b + is + 4) as i8 as f32));
                let sc4 = _mm256_set1_ps(d * (*sc_ptr.add(sc_b + is + 6) as i8 as f32));

                total = _mm256_fmadd_ps(sc1, s1, total);
                total = _mm256_fmadd_ps(sc2, s2, total);
                total = _mm256_fmadd_ps(sc3, s3, total);
                total = _mm256_fmadd_ps(sc4, s4, total);
            }
        }
    }
    hsum256_ps(total)
}

#[inline]
pub fn dot_q6_k_row(row: &[u8], x: &[f32], cols: usize) -> f32 {
    let nb = cols / 256;
    if cols % 256 != 0 || x.len() < cols || row.len() < nb.saturating_mul(210) {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if cpu_caps_ref().avx2_fma && cols >= 256 {
            return unsafe { dot_q6_k_row_avx2(row, x, cols) };
        }
    }
    let mut sum = 0.0f32;
    for b in 0..nb {
        let bo = b * 210;
        let ql = &row[bo..bo + 128];
        let qh = &row[bo + 128..bo + 192];
        let sc = &row[bo + 192..bo + 208];
        let d = f16_fast(u16::from_le_bytes([row[bo + 208], row[bo + 209]]));
        let xb = &x[b * 256..b * 256 + 256];
        for n in 0..2 {
            let ql_b = n * 64;
            let qh_b = n * 32;
            let sc_b = n * 8;
            let xb_b = n * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[ql_b + l] & 0x0f) | (((qh[qh_b + l] >> 0) & 3) << 4)) as i32 - 32) as f32;
                let q2 = (((ql[ql_b + l + 32] & 0x0f) | (((qh[qh_b + l] >> 2) & 3) << 4)) as i32 - 32) as f32;
                let q3 = (((ql[ql_b + l] >> 4) | (((qh[qh_b + l] >> 4) & 3) << 4)) as i32 - 32) as f32;
                let q4 = (((ql[ql_b + l + 32] >> 4) | (((qh[qh_b + l] >> 6) & 3) << 4)) as i32 - 32) as f32;
                sum += d * (sc[sc_b + is] as i8 as f32) * q1 * xb[xb_b + l];
                sum += d * (sc[sc_b + is + 2] as i8 as f32) * q2 * xb[xb_b + l + 32];
                sum += d * (sc[sc_b + is + 4] as i8 as f32) * q3 * xb[xb_b + l + 64];
                sum += d * (sc[sc_b + is + 6] as i8 as f32) * q4 * xb[xb_b + l + 96];
            }
        }
    }
    sum
}

#[inline]
pub fn dot_f16_row(row: &[u8], x: &[f32], cols: usize) -> f32 {
    if x.len() < cols || cols.checked_mul(2).map_or(true, |b| row.len() < b) {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if cpu_caps_ref().f16c && cols >= 8 {
            return unsafe { dot_f16_row_f16c(row, x, cols) };
        }
    }
    let lut = f16_lut();
    let mut sum = 0.0f32;
    for c in 0..cols {
        let p = c * 2;
        let bits = u16::from_le_bytes([row[p], row[p + 1]]);
        sum += unsafe { *lut.get_unchecked(bits as usize) } * x[c];
    }
    sum
}

#[inline]
pub fn dot_f32_bytes_2row(row0: &[u8], row1: &[u8], x: &[f32], cols: usize) -> (f32, f32) {
    if x.len() < cols || cols.checked_mul(4).map_or(true, |b| row0.len() < b || row1.len() < b) {
        return (0.0, 0.0);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if cpu_caps_ref().avx2_fma && cols >= 8 {
            return unsafe { dot_f32_bytes_2row_avx2(row0, row1, x, cols) };
        }
    }
    (dot_f32_bytes_row(row0, x, cols), dot_f32_bytes_row(row1, x, cols))
}

#[inline]
pub fn dot_f32_bytes_row(row: &[u8], x: &[f32], cols: usize) -> f32 {
    if x.len() < cols || cols.checked_mul(4).map_or(true, |b| row.len() < b) {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if cpu_caps_ref().avx2_fma && cols >= 8 {
            return unsafe { dot_f32_bytes_avx2(row, x, cols) };
        }
    }
    let mut sum = 0.0f32;
    for c in 0..cols {
        let p = c * 4;
        let wv = f32::from_le_bytes([row[p], row[p + 1], row[p + 2], row[p + 3]]);
        sum += wv * x[c];
    }
    sum
}

/// Multi-threaded F32 GEMV (`y = W @ x`, W is `[rows, cols]`) using persistent spin-pool.
pub fn matvec_f32_mt(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    if x.len() < cols || rows.checked_mul(cols).map_or(true, |n| w.len() < n) {
        return out;
    }
    if rows.saturating_mul(cols) < 16384 || cpu_caps_ref().threads <= 1 {
        for r in 0..rows {
            out[r] = dot_f32(&w[r * cols..(r + 1) * cols], x);
        }
        return out;
    }
    let out_ptr = out.as_mut_ptr() as usize;
    parallel_rows(rows, |r0, r1| {
        let dst = out_ptr as *mut f32;
        for r in r0..r1 {
            unsafe {
                *dst.add(r) = dot_f32(&w[r * cols..(r + 1) * cols], x);
            }
        }
    });
    out
}

/// Multi-threaded GGML Q8_0 GEMV (34 bytes per 32-element block: f16 scale + 32 x i8).
pub fn matvec_q8_0_mt(raw: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    if cols % 32 != 0 {
        return out;
    }
    let Some(row_bytes) = (cols / 32).checked_mul(34) else {
        return out;
    };
    if rows.checked_mul(row_bytes).map_or(true, |n| raw.len() < n) || x.len() < cols {
        return out;
    }
    if rows.saturating_mul(cols) < 32768 || cpu_caps_ref().threads <= 1 {
        for r in 0..rows {
            out[r] = dot_q8_0_row(&raw[r * row_bytes..(r + 1) * row_bytes], x, cols);
        }
        return out;
    }
    let out_ptr = out.as_mut_ptr() as usize;
    parallel_rows(rows, |r0, r1| {
        let dst = out_ptr as *mut f32;
        for r in r0..r1 {
            unsafe {
                *dst.add(r) = dot_q8_0_row(&raw[r * row_bytes..(r + 1) * row_bytes], x, cols);
            }
        }
    });
    out
}

fn simd_row_bytes(dtype: u32, cols: usize) -> Option<usize> {
    match dtype {
        0 => cols.checked_mul(4),
        1 => cols.checked_mul(2),
        2 if cols % 32 == 0 => (cols / 32).checked_mul(18),
        8 if cols % 32 == 0 => (cols / 32).checked_mul(34),
        12 if cols % 256 == 0 => (cols / 256).checked_mul(144),
        14 if cols % 256 == 0 => (cols / 256).checked_mul(210),
        _ => None,
    }
}

/// Multi-threaded quantized GEMV writing directly into `out[0..rows]` (supports dtype 0=F32, 1=F16, 2=Q4_0, 8=Q8_0, 12=Q4_K, 14=Q6_K).
pub fn matvec_quant_into(dtype: u32, raw: &[u8], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    let Some(row_bytes) = simd_row_bytes(dtype, cols) else {
        return;
    };
    if rows.checked_mul(row_bytes).map_or(true, |n| raw.len() < n) || x.len() < cols || out.len() < rows {
        return;
    }
    let eval_row = |r: usize| -> f32 {
        let row = &raw[r * row_bytes..(r + 1) * row_bytes];
        match dtype {
            0 => dot_f32_bytes_row(row, x, cols),
            1 => dot_f16_row(row, x, cols),
            2 => dot_q4_0_row(row, x, cols),
            8 => dot_q8_0_row(row, x, cols),
            12 => dot_q4_k_row(row, x, cols),
            14 => dot_q6_k_row(row, x, cols),
            _ => 0.0,
        }
    };
    if rows.saturating_mul(cols) < 600_000 || cpu_caps_ref().threads <= 1 {
        for r in 0..rows {
            out[r] = eval_row(r);
        }
        return;
    }
    let out_ptr = out.as_mut_ptr() as usize;
    parallel_rows(rows, |r0, r1| {
        let dst = out_ptr as *mut f32;
        for r in r0..r1 {
            unsafe {
                *dst.add(r) = eval_row(r);
            }
        }
    });
}

/// Dequantize a single embedding row `row_idx` into `dst[0..cols]`.
pub fn dequant_row_f32(dtype: u32, raw: &[u8], row_idx: usize, cols: usize, dst: &mut [f32]) {
    let Some(row_bytes) = simd_row_bytes(dtype, cols) else {
        return;
    };
    let Some(start) = row_idx.checked_mul(row_bytes) else {
        return;
    };
    let Some(end) = start.checked_add(row_bytes) else {
        return;
    };
    if end > raw.len() || dst.len() < cols {
        return;
    }
    let row = &raw[start..end];
    match dtype {
        0 => {
            for c in 0..cols {
                let p = c * 4;
                dst[c] = f32::from_le_bytes([row[p], row[p + 1], row[p + 2], row[p + 3]]);
            }
        }
        1 => {
            for c in 0..cols {
                let p = c * 2;
                dst[c] = f16_fast(u16::from_le_bytes([row[p], row[p + 1]]));
            }
        }
        2 => {
            let nb = cols / 32;
            for b in 0..nb {
                let bo = b * 18;
                let sc = f16_fast(u16::from_le_bytes([row[bo], row[bo + 1]]));
                let qs = &row[bo + 2..bo + 18];
                for j in 0..16 {
                    let byte = qs[j];
                    dst[b * 32 + j] = (((byte & 0x0f) as i32 - 8) as f32) * sc;
                    dst[b * 32 + j + 16] = ((((byte >> 4) & 0x0f) as i32 - 8) as f32) * sc;
                }
            }
        }
        8 => {
            let nb = cols / 32;
            for b in 0..nb {
                let bo = b * 34;
                let sc = f16_fast(u16::from_le_bytes([row[bo], row[bo + 1]]));
                for k in 0..32 {
                    dst[b * 32 + k] = (row[bo + 2 + k] as i8 as f32) * sc;
                }
            }
        }
        12 => {
            let nb = cols / 256;
            for b in 0..nb {
                let bo = b * 144;
                let d = f16_fast(u16::from_le_bytes([row[bo], row[bo + 1]]));
                let dmin = f16_fast(u16::from_le_bytes([row[bo + 2], row[bo + 3]]));
                let scales = &row[bo + 4..bo + 16];
                let qs = &row[bo + 16..bo + 144];
                for chunk in 0..4 {
                    let (sc1, m1) = decode_q4k_scale_min(chunk * 2, scales);
                    let (sc2, m2) = decode_q4k_scale_min(chunk * 2 + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    for l in 0..32 {
                        let q = qs[chunk * 32 + l];
                        dst[b * 256 + chunk * 64 + l] = d1 * ((q & 0x0f) as f32) - min1;
                        dst[b * 256 + chunk * 64 + 32 + l] = d2 * ((q >> 4) as f32) - min2;
                    }
                }
            }
        }
        14 => {
            let nb = cols / 256;
            for b in 0..nb {
                let bo = b * 210;
                let ql = &row[bo..bo + 128];
                let qh = &row[bo + 128..bo + 192];
                let sc = &row[bo + 192..bo + 208];
                let d = f16_fast(u16::from_le_bytes([row[bo + 208], row[bo + 209]]));
                for n in 0..2 {
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[n * 64 + l] & 0x0f) | (((qh[n * 32 + l] >> 0) & 3) << 4)) as i32 - 32) as f32;
                        let q2 = (((ql[n * 64 + l + 32] & 0x0f) | (((qh[n * 32 + l] >> 2) & 3) << 4)) as i32 - 32) as f32;
                        let q3 = (((ql[n * 64 + l] >> 4) | (((qh[n * 32 + l] >> 4) & 3) << 4)) as i32 - 32) as f32;
                        let q4 = (((ql[n * 64 + l + 32] >> 4) | (((qh[n * 32 + l] >> 6) & 3) << 4)) as i32 - 32) as f32;
                        dst[b * 256 + n * 128 + l] = d * (sc[n * 8 + is] as i8 as f32) * q1;
                        dst[b * 256 + n * 128 + l + 32] = d * (sc[n * 8 + is + 2] as i8 as f32) * q2;
                        dst[b * 256 + n * 128 + l + 64] = d * (sc[n * 8 + is + 4] as i8 as f32) * q3;
                        dst[b * 256 + n * 128 + l + 96] = d * (sc[n * 8 + is + 6] as i8 as f32) * q4;
                    }
                }
            }
        }
        _ => {}
    }
}

pub struct BenchResult {
    pub isa: &'static str,
    pub threads: usize,
    pub rows: usize,
    pub cols: usize,
    pub iters: usize,
    pub ms: f64,
    pub gflops: f64,
    pub gbps: f64,
    pub checksum: f32,
}

pub fn run_micro_bench(rows: usize, cols: usize, iters: usize) -> BenchResult {
    let caps = detect_cpu();
    let r = rows.clamp(64, 8192);
    let c = cols.clamp(64, 8192);
    let it = iters.clamp(1, 64);
    let mut w = vec![0.0f32; r * c];
    let mut x = vec![0.0f32; c];
    for (i, v) in w.iter_mut().enumerate() {
        *v = (((i * 2654435761) & 255) as f32 - 128.0) * 0.004;
    }
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((i & 31) as f32 - 16.0) * 0.02;
    }
    let _warm = matvec_f32_mt(&w, &x, r, c);
    let t0 = Instant::now();
    let mut chk = 0.0f32;
    for _ in 0..it {
        let y = matvec_f32_mt(&w, &x, r, c);
        chk += y[0] + y[r - 1];
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let flops = (2.0 * (r as f64) * (c as f64)) * (it as f64);
    let bytes = ((r * c * 4 + c * 4) as f64) * (it as f64);
    let sec = (ms / 1000.0).max(1e-6);
    BenchResult {
        isa: caps.isa,
        threads: caps.threads,
        rows: r,
        cols: c,
        iters: it,
        ms,
        gflops: flops / sec / 1e9,
        gbps: bytes / sec / 1e9,
        checksum: chk,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_dot_matches_scalar() {
        let a: Vec<f32> = (0..1031).map(|i| (i as f32 * 0.013).sin()).collect();
        let b: Vec<f32> = (0..1031).map(|i| (i as f32 * 0.029).cos()).collect();
        let fast = dot_f32(&a, &b);
        let slow: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        assert!((fast - slow).abs() < 1e-3, "fast={fast} slow={slow}");
    }

    #[test]
    fn mt_matvec_matches_direct() {
        let rows = 128;
        let cols = 256;
        let w: Vec<f32> = (0..rows * cols).map(|i| ((i % 97) as f32 - 48.0) * 0.01).collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i % 29) as f32 - 14.0) * 0.03).collect();
        let y = matvec_f32_mt(&w, &x, rows, cols);
        for r in 0..rows {
            let ref_v: f32 = (0..cols).map(|c| w[r * cols + c] * x[c]).sum();
            assert!((y[r] - ref_v).abs() < 1e-3);
        }
    }

    #[test]
    fn q8_0_and_q4_0_accuracy() {
        let mut raw8 = vec![0u8; 2 * 34];
        for r in 0..2 {
            raw8[r * 34] = 0x00;
            raw8[r * 34 + 1] = 0x3c;
            for k in 0..32 {
                raw8[r * 34 + 2 + k] = if r == 0 { 2u8 } else { (-3i8) as u8 };
            }
        }
        let x = vec![1.5f32; 32];
        let y8 = matvec_q8_0_mt(&raw8, &x, 2, 32);
        assert!((y8[0] - 96.0).abs() < 1e-3);
        assert!((y8[1] + 144.0).abs() < 1e-3);

        // Q4_0: scale=1.0, nibbles = 10 -> (10-8)=2 -> dot with x=1.5 is 32*2*1.5 = 96.0
        let mut raw4 = vec![0u8; 18];
        raw4[0] = 0x00;
        raw4[1] = 0x3c;
        for j in 0..16 {
            raw4[2 + j] = (10u8) | (10u8 << 4);
        }
        let mut y4 = vec![0.0f32; 1];
        matvec_quant_into(2, &raw4, &x, 1, 32, &mut y4);
        assert!((y4[0] - 96.0).abs() < 1e-3);
    }

    #[test]
    fn q4_k_and_q6_k_and_f16_avx2_match_dequant_ref() {
        let cols = 512usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.037).sin() * 0.5).collect();

        // Q4_K (2 superblocks = 288 bytes)
        let mut q4k = vec![0u8; 2 * 144];
        for b in 0..2 {
            let bo = b * 144;
            q4k[bo] = 0x00;
            q4k[bo + 1] = 0x34; // ~0.25
            q4k[bo + 2] = 0x00;
            q4k[bo + 3] = 0x30; // ~0.125
            for j in 0..12 {
                q4k[bo + 4 + j] = ((b * 17 + j * 13 + 7) & 0xff) as u8;
            }
            for j in 0..128 {
                q4k[bo + 16 + j] = ((b * 31 + j * 29 + 5) & 0xff) as u8;
            }
        }
        let mut ref_w = vec![0.0f32; cols];
        dequant_row_f32(12, &q4k, 0, cols, &mut ref_w);
        let ref_dot4k: f32 = ref_w.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let fast_dot4k = dot_q4_k_row(&q4k, &x, cols);
        assert!(
            (fast_dot4k - ref_dot4k).abs() < 1e-3,
            "Q4_K mismatch: fast={fast_dot4k} ref={ref_dot4k}"
        );

        // Q6_K (2 superblocks = 420 bytes)
        let mut q6k = vec![0u8; 2 * 210];
        for b in 0..2 {
            let bo = b * 210;
            for j in 0..192 {
                q6k[bo + j] = ((b * 43 + j * 19 + 11) & 0xff) as u8;
            }
            for j in 0..16 {
                q6k[bo + 192 + j] = (((j as i32) - 8) as i8) as u8;
            }
            q6k[bo + 208] = 0x00;
            q6k[bo + 209] = 0x30;
        }
        dequant_row_f32(14, &q6k, 0, cols, &mut ref_w);
        let ref_dot6k: f32 = ref_w.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let fast_dot6k = dot_q6_k_row(&q6k, &x, cols);
        assert!(
            (fast_dot6k - ref_dot6k).abs() < 1e-3,
            "Q6_K mismatch: fast={fast_dot6k} ref={ref_dot6k}"
        );

        // F16
        let mut f16_raw = vec![0u8; cols * 2];
        for c in 0..cols {
            let bits: u16 = if (c & 1) == 0 { 0x3c00 } else { 0xbc00 }; // +1.0 / -1.0
            f16_raw[c * 2] = (bits & 0xff) as u8;
            f16_raw[c * 2 + 1] = (bits >> 8) as u8;
        }
        dequant_row_f32(1, &f16_raw, 0, cols, &mut ref_w);
        let ref_dot16: f32 = ref_w.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let fast_dot16 = dot_f16_row(&f16_raw, &x, cols);
        assert!(
            (fast_dot16 - ref_dot16).abs() < 1e-3,
            "F16 mismatch: fast={fast_dot16} ref={ref_dot16}"
        );

        // axpy_f32
        let mut dst = vec![1.0f32; cols];
        axpy_f32(&mut dst, &x, 0.75);
        for i in 0..cols {
            assert!((dst[i] - (1.0 + 0.75 * x[i])).abs() < 1e-5);
        }
    }

    #[test]
    fn parallel_rows_alternating_active_stress() {
        for iter in 0..100usize {
            let mut small = vec![0usize; 2];
            let sp = small.as_mut_ptr() as usize;
            parallel_rows(2, |r0, r1| {
                let dst = sp as *mut usize;
                for r in r0..r1 {
                    unsafe {
                        *dst.add(r) = iter + r + 1;
                    }
                }
            });
            assert_eq!(small, vec![iter + 1, iter + 2]);

            let mut big = vec![0usize; 256];
            let bp = big.as_mut_ptr() as usize;
            parallel_rows(256, |r0, r1| {
                let dst = bp as *mut usize;
                for r in r0..r1 {
                    unsafe {
                        *dst.add(r) = iter + r;
                    }
                }
            });
            assert_eq!(big[0], iter);
            assert_eq!(big[255], iter + 255);
        }
    }

    #[test]
    fn avx2_elementwise_and_kv_primitives_match_scalar() {
        let n = 137usize;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 4.0 - 0.5).collect();
        let w: Vec<f32> = (0..n).map(|i| 0.8 + ((i as f32) * 0.07).cos() * 0.3).collect();

        // softmax_inplace
        let mut sm = x.clone();
        softmax_inplace(&mut sm);
        let mx = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sm_ref: Vec<f32> = x.iter().map(|&v| (v - mx).exp()).collect();
        let ssum: f32 = sm_ref.iter().sum();
        for v in &mut sm_ref {
            *v /= ssum;
        }
        for i in 0..n {
            assert!((sm[i] - sm_ref[i]).abs() < 1e-5, "softmax[{i}]: {} vs {}", sm[i], sm_ref[i]);
        }

        // silu_mul_inplace
        let mut g = x.clone();
        silu_mul_inplace(&mut g, &w);
        for i in 0..n {
            let gref = (x[i] / (1.0 + (-x[i]).exp())) * w[i];
            assert!((g[i] - gref).abs() < 1e-4, "silu[{i}]: {} vs {}", g[i], gref);
        }

        // rms_norm_f32
        let mut rn = vec![0.0f32; n];
        rms_norm_f32(&mut rn, &x, &w, 1e-5);
        let ss: f32 = x.iter().map(|v| v * v).sum();
        let inv = 1.0 / ((ss / n as f32) + 1e-5).sqrt();
        for i in 0..n {
            let rref = x[i] * inv * w[i];
            assert!((rn[i] - rref).abs() < 1e-5, "rms[{i}]: {} vs {}", rn[i], rref);
        }

        // dot_f32_i8 & axpy_f32_i8
        let qi: Vec<i8> = (0..n).map(|i| (((i * 29) % 251) as i32 - 125) as i8).collect();
        let d_fast = dot_f32_i8(&x, &qi);
        let d_ref: f32 = x.iter().zip(qi.iter()).map(|(&a, &b)| a * (b as f32)).sum();
        assert!((d_fast - d_ref).abs() < 1e-3, "dot_i8: {d_fast} vs {d_ref}");

        let mut acc = vec![0.5f32; n];
        axpy_f32_i8(&mut acc, &qi, 0.125);
        for i in 0..n {
            assert!((acc[i] - (0.5 + 0.125 * (qi[i] as f32))).abs() < 1e-5);
        }

        // axpy_f32_u4
        let packed: Vec<u8> = (0..(n + 1) / 2).map(|i| ((i * 37 + 11) & 0xff) as u8).collect();
        let mut acc4 = vec![0.25f32; n];
        axpy_f32_u4(&mut acc4, &packed, 0.2);
        for i in 0..n {
            let b = packed[i / 2];
            let nib = if (i & 1) == 0 { b & 0x0f } else { b >> 4 };
            let rref = 0.25 + 0.2 * (nib as f32);
            assert!((acc4[i] - rref).abs() < 1e-5, "u4[{i}]: {} vs {}", acc4[i], rref);
        }

        // argmax_f32
        let mut arr = vec![-1.0f32; 259];
        arr[173] = 9.5;
        arr[201] = 9.5; // tie must pick first index 173
        assert_eq!(argmax_f32(&arr), 173);
    }
}
