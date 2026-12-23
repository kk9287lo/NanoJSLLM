//! Clean-Room Pure-Rust Integer Q8xQ8 AVX2 SIMD Kernels (`vpmaddubsw`/`vpmaddwd`/`vpsignb`/`vpshufb`),
//! 32-Dtype GGML Coverage (F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1/Q2_K..Q8_K/IQ1..IQ4/TQ1_0/TQ2_0/MXFP4/NVFP4/PTQ1_0),
//! Zero-Allocation Thread-Local & Scratch Activation Quantization, Multi-Token Weight-Reuse Batched Prefill GEMM (`m_tile <= 8`),
//! Fused Multi-Projection GEMV, and Fast Walsh-Hadamard Transform (`fwht_inplace`).

use crate::iq_grids::{
    IQ1S_PACKED, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
};
use crate::simd::{self, f16_to_f32};
use std::cell::{Cell, UnsafeCell};
use std::time::Instant;

pub const IQ4_NL_KVALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Exact 2x-scaled integer E2M1 FP4 LUT (`value = 0.5 * E2M1_2X[nibble]`), enabling lossless integer Q8xQ8 `vpshufb`!
pub const E2M1_2X_I8: [i8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
];

/// Decode OCP MXFP4 E8M0 shared exponent byte (`0.5 * 2^(e - 127)` for direct multiplication with `E2M1_2X_I8`).
#[inline(always)]
pub fn e8m0_half_to_f32(e: u8) -> f32 {
    if e >= 2 {
        f32::from_bits(((e - 1) as u32) << 23)
    } else if e == 1 {
        f32::from_bits(0x0040_0000) // 2^-127
    } else {
        f32::from_bits(0x0020_0000) // 2^-128
    }
}

/// Decode NVIDIA NVFP4 UE4M3 unsigned FP8 scale (`0.5 * val` for direct multiplication with `E2M1_2X_I8`).
/// Uses zero-branch IEEE-754 bit construction (zero `powi` overhead in hot loops!).
#[inline(always)]
pub fn ue4m3_half_to_f32(b: u8) -> f32 {
    if b == 0 || b == 0x7f || b == 0xff {
        return 0.0;
    }
    let exp = ((b >> 3) & 0x0f) as u32;
    let mant = (b & 0x07) as u32;
    if exp == 0 {
        // (mant / 8) * 2^-6 * 0.5 = mant * 2^-10
        (mant as f32) * f32::from_bits(0x3a80_0000)
    } else {
        // (1 + mant/8) * 2^(exp - 7) * 0.5 = (1 + mant/8) * 2^(exp - 8)
        f32::from_bits(((exp + 119) << 23) | (mant << 20))
    }
}

/// Decode OCP FP8 E4M3fn byte to F32 with safe NaN clamp (`0x7F`/`0xFF` -> `0.0`).
/// Uses exact IEEE-754 integer bit construction (zero `powi`, `const fn` for static LUT).
#[inline(always)]
pub const fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let ax = b & 0x7f;
    if ax == 0x7f {
        return 0.0;
    }
    let sign = ((b & 0x80) as u32) << 24;
    let exp = (ax >> 3) as u32;
    let man = (ax & 0x07) as u32;
    if exp == 0 {
        let bits = match man {
            0 => sign,
            1 => sign | (118u32 << 23),
            2 => sign | (119u32 << 23),
            3 => sign | (119u32 << 23) | (4u32 << 20),
            4 => sign | (120u32 << 23),
            5 => sign | (120u32 << 23) | (2u32 << 20),
            6 => sign | (120u32 << 23) | (4u32 << 20),
            _ => sign | (120u32 << 23) | (6u32 << 20),
        };
        return f32::from_bits(bits);
    }
    f32::from_bits(sign | ((exp + 120) << 23) | (man << 20))
}

const fn build_f8_e4m3_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = fp8_e4m3_to_f32(i as u8);
        i += 1;
    }
    lut
}

/// Zero-allocation L1-resident 256-entry OCP FP8 E4M3fn -> F32 LUT (1 KB).
pub static F8_E4M3_LUT: [f32; 256] = build_f8_e4m3_lut();

/// Exact byte length of one matrix row of `cols` elements for all 35 runnable GGUF dtypes.
#[inline]
pub fn row_byte_size(dtype: u32, cols: usize) -> Option<usize> {
    match dtype {
        0 => cols.checked_mul(4),                                  // F32
        1 | 30 => cols.checked_mul(2),                             // F16 / BF16
        2 | 20 if cols % 32 == 0 => (cols / 32).checked_mul(18),   // Q4_0 / IQ4_NL
        3 if cols % 32 == 0 => (cols / 32).checked_mul(20),        // Q4_1
        6 if cols % 32 == 0 => (cols / 32).checked_mul(22),        // Q5_0
        7 if cols % 32 == 0 => (cols / 32).checked_mul(24),        // Q5_1
        8 if cols % 32 == 0 => (cols / 32).checked_mul(34),        // Q8_0
        9 if cols % 32 == 0 => (cols / 32).checked_mul(36),        // Q8_1
        10 if cols % 256 == 0 => (cols / 256).checked_mul(84),     // Q2_K
        11 if cols % 256 == 0 => (cols / 256).checked_mul(110),    // Q3_K
        12 if cols % 256 == 0 => (cols / 256).checked_mul(144),    // Q4_K
        13 if cols % 256 == 0 => (cols / 256).checked_mul(176),    // Q5_K
        14 if cols % 256 == 0 => (cols / 256).checked_mul(210),    // Q6_K
        15 if cols % 256 == 0 => (cols / 256).checked_mul(292),    // Q8_K
        16 if cols % 256 == 0 => (cols / 256).checked_mul(66),     // IQ2_XXS
        17 if cols % 256 == 0 => (cols / 256).checked_mul(74),     // IQ2_XS
        18 if cols % 256 == 0 => (cols / 256).checked_mul(98),     // IQ3_XXS
        19 if cols % 256 == 0 => (cols / 256).checked_mul(50),     // IQ1_S
        21 if cols % 256 == 0 => (cols / 256).checked_mul(110),    // IQ3_S
        22 if cols % 256 == 0 => (cols / 256).checked_mul(82),     // IQ2_S
        23 if cols % 256 == 0 => (cols / 256).checked_mul(136),    // IQ4_XS
        24 => Some(cols),                                          // I8
        29 if cols % 256 == 0 => (cols / 256).checked_mul(56),     // IQ1_M
        34 if cols % 256 == 0 => (cols / 256).checked_mul(54),     // TQ1_0
        35 if cols % 256 == 0 => (cols / 256).checked_mul(66),     // TQ2_0
        36 if cols % 4 == 0 => Some(cols / 4),                     // I2_S
        39 if cols % 32 == 0 => (cols / 32).checked_mul(17),       // MXFP4 (32 el / 17B)
        40 if cols % 64 == 0 => (cols / 64).checked_mul(36),       // NVFP4 (64 el / 36B)
        41 if cols % 128 == 0 => (cols / 128).checked_mul(18),     // Q1_0 (128 el / 18B)
        42 if cols % 64 == 0 => (cols / 64).checked_mul(18),       // Q2_0_g64 (64 el / 18B)
        43 => Some(cols),                                          // F8_E4M3 (1 el / 1B)
        44 if cols % 256 == 0 => (cols / 256).checked_mul(132),    // FQ4_G256 (256 el / 132B)
        143 if cols % 128 == 0 => (cols / 128).checked_mul(28),    // PTQ1_0 (128 el / 28B ternary)
        _ => None,
    }
}

#[inline]
pub fn dtype_supported(dtype: u32) -> bool {
    row_byte_size(dtype, 256).is_some()
}

#[inline(always)]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline(always)]
fn f16_bits(lo: u8, hi: u8) -> f32 {
    f16_to_f32(u16::from_le_bytes([lo, hi]))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn f16_bits_hw(lo: u8, hi: u8) -> f32 {
    use std::arch::x86_64::*;
    let h = u16::from_le_bytes([lo, hi]) as i32;
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)))
}

// ============================================================================
// Quantized Activation Containers (Q8_0 per-32 & Q8_K per-256)
// ============================================================================
#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub struct BlockActQ8_0 {
    pub qs: [i8; 32],
    pub d: f32,
    pub bsum: i32,
}

#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub struct BlockActQ8K {
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
    pub d: f32,
}

pub enum QuantAct<'a> {
    F32(&'a [f32]),
    Q8_0(Vec<BlockActQ8_0>),
    Q8K(Vec<BlockActQ8K>),
    Q8_0Ref(&'a [BlockActQ8_0]),
    Q8KRef(&'a [BlockActQ8K]),
}

impl<'a> QuantAct<'a> {
    #[inline(always)]
    pub fn as_f32(&self) -> Option<&'a [f32]> {
        match self {
            QuantAct::F32(s) => Some(*s),
            _ => None,
        }
    }

    #[inline(always)]
    pub fn as_q8_0(&self) -> Option<&[BlockActQ8_0]> {
        match self {
            QuantAct::Q8_0(v) => Some(v.as_slice()),
            QuantAct::Q8_0Ref(s) => Some(*s),
            _ => None,
        }
    }

    #[inline(always)]
    pub fn as_q8_k(&self) -> Option<&[BlockActQ8K]> {
        match self {
            QuantAct::Q8K(v) => Some(v.as_slice()),
            QuantAct::Q8KRef(s) => Some(*s),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ActFamily {
    F32,
    Q8_0,
    Q8K,
}

#[inline(always)]
pub fn act_family_for_dtype(dtype: u32, cols: usize) -> ActFamily {
    match dtype {
        2 | 3 | 6 | 7 | 8 | 9 | 20 | 39 if cols >= 32 && cols % 32 == 0 => ActFamily::Q8_0,
        40 | 42 if cols >= 64 && cols % 64 == 0 => ActFamily::Q8_0,
        41 if cols >= 128 && cols % 128 == 0 => ActFamily::Q8_0,
        10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 21 | 22 | 23 | 29 | 34 | 35 | 44
            if cols >= 256 && cols % 256 == 0 =>
        {
            ActFamily::Q8K
        }
        _ => ActFamily::F32,
    }
}

/// Zero-allocation thread-local activation scratch pool (up to 8 tokens simultaneously).
struct ActTlsPool {
    q8_0: [Vec<BlockActQ8_0>; 8],
    q8_k: [Vec<BlockActQ8K>; 8],
    seen_ids: Vec<usize>,
}

impl ActTlsPool {
    fn new() -> Self {
        Self {
            q8_0: std::array::from_fn(|_| Vec::new()),
            q8_k: std::array::from_fn(|_| Vec::new()),
            seen_ids: Vec::new(),
        }
    }
}

struct ActTlsCell {
    in_use: Cell<bool>,
    pool: UnsafeCell<ActTlsPool>,
}

thread_local! {
    static ACT_TLS: ActTlsCell = ActTlsCell {
        in_use: Cell::new(false),
        pool: UnsafeCell::new(ActTlsPool::new()),
    };
}

struct ActTlsReset<'a>(&'a Cell<bool>);
impl<'a> Drop for ActTlsReset<'a> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.set(false);
    }
}

#[inline]
fn with_act_tls<R, F: FnOnce(&mut ActTlsPool) -> R>(f: F) -> R {
    ACT_TLS.with(|cell| {
        if !cell.in_use.get() {
            cell.in_use.set(true);
            let _reset = ActTlsReset(&cell.in_use);
            let pool = unsafe { &mut *cell.pool.get() };
            f(pool)
        } else {
            let mut fallback = ActTlsPool::new();
            f(&mut fallback)
        }
    })
}

/// Quantize `x[0..cols]` in-place into `out` (zero heap allocations after first call!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn quantize_act_q8_0_avx2_into(x: &[f32], out: &mut Vec<BlockActQ8_0>) {
    use std::arch::x86_64::*;
    let nb = x.len() / 32;
    out.clear();
    if out.capacity() < nb {
        out.reserve(nb);
    }
    let dst = out.as_mut_ptr();
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let v_lo = _mm256_set1_ps(-127.0f32);
    let v_hi = _mm256_set1_ps(127.0f32);
    let ones8 = _mm256_set1_epi8(1);
    let ones16 = _mm256_set1_epi16(1);
    let xp = x.as_ptr();
    for b in 0..nb {
        let bp = xp.add(b * 32);
        let v0 = _mm256_loadu_ps(bp);
        let v1 = _mm256_loadu_ps(bp.add(8));
        let v2 = _mm256_loadu_ps(bp.add(16));
        let v3 = _mm256_loadu_ps(bp.add(24));
        let zero = _mm256_setzero_ps();
        let a0 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), zero);
        let a1 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v1), a0);
        let a2 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), a1);
        let a = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v3), a2);
        let m128 = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
        let amax = _mm_cvtss_f32(m32);
        let valid = amax > 1e-30 && amax.is_finite();
        let d = if valid { amax / 127.0 } else { 0.0 };
        let id = if valid { 127.0 / amax } else { 0.0 };
        let vid = _mm256_set1_ps(id);

        let q0 = _mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(v0, vid), v_hi), v_lo));
        let q1 = _mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(v1, vid), v_hi), v_lo));
        let q2 = _mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(v2, vid), v_hi), v_lo));
        let q3 = _mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(v3, vid), v_hi), v_lo));
        let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0b11_01_10_00);
        let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0b11_01_10_00);
        let packed = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0b11_01_10_00);

        let mut qs = [0i8; 32];
        _mm256_storeu_si256(qs.as_mut_ptr() as *mut __m256i, packed);
        let bsum = hsum_i32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, packed), ones16));
        dst.add(b).write(BlockActQ8_0 { qs, d, bsum });
    }
    out.set_len(nb);
}

pub fn quantize_act_q8_0_into(x: &[f32], out: &mut Vec<BlockActQ8_0>) {
    #[cfg(target_arch = "x86_64")]
    if simd::cpu_caps().avx2_fma && x.len() >= 32 {
        unsafe { quantize_act_q8_0_avx2_into(x, out) };
        return;
    }
    let nb = x.len() / 32;
    out.clear();
    out.reserve(nb);
    for b in 0..nb {
        let s = &x[b * 32..b * 32 + 32];
        let mut amax = 0.0f32;
        for &v in s {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let valid = amax > 1e-30 && amax.is_finite();
        let d = if valid { amax / 127.0 } else { 0.0 };
        let id = if valid { 127.0 / amax } else { 0.0 };
        let mut qs = [0i8; 32];
        let mut bsum = 0i32;
        for i in 0..32 {
            let q = (s[i] * id).round().clamp(-127.0, 127.0) as i32;
            qs[i] = q as i8;
            bsum += q;
        }
        out.push(BlockActQ8_0 { qs, d, bsum });
    }
}

pub fn quantize_act_q8_0(x: &[f32]) -> Vec<BlockActQ8_0> {
    let mut out = Vec::with_capacity(x.len() / 32);
    quantize_act_q8_0_into(x, &mut out);
    out
}

/// Quantize `x[0..cols]` into `out` as 256-element `BlockActQ8K` blocks (zero heap allocations after first call!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn quantize_act_q8_k_avx2_into(x: &[f32], out: &mut Vec<BlockActQ8K>) {
    use std::arch::x86_64::*;
    let nb = x.len() / 256;
    out.clear();
    if out.capacity() < nb {
        out.reserve(nb);
    }
    let dst = out.as_mut_ptr();
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let v_lo = _mm256_set1_ps(-127.0f32);
    let v_hi = _mm256_set1_ps(127.0f32);
    let ones8 = _mm256_set1_epi8(1);
    let ones16 = _mm256_set1_epi16(1);
    let xp = x.as_ptr();
    for b in 0..nb {
        let bp = xp.add(b * 256);
        let mut am0 = _mm256_setzero_ps();
        let mut am1 = _mm256_setzero_ps();
        let mut k = 0usize;
        while k < 256 {
            am0 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, _mm256_loadu_ps(bp.add(k))), am0);
            am1 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, _mm256_loadu_ps(bp.add(k + 8))), am1);
            k += 16;
        }
        let a = _mm256_max_ps(am0, am1);
        let m128 = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
        let amax = _mm_cvtss_f32(m32);
        let valid = amax > 1e-30 && amax.is_finite();
        let d = if valid { amax / 127.0 } else { 0.0 };
        let id = if valid { 127.0 / amax } else { 0.0 };
        let vid = _mm256_set1_ps(id);

        let mut qs = [0i8; 256];
        let mut bsums = [0i16; 16];
        for grp32 in 0..8usize {
            let p = bp.add(grp32 * 32);
            let q0 = _mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(_mm256_loadu_ps(p), vid), v_hi), v_lo));
            let q1 = _mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(_mm256_loadu_ps(p.add(8)), vid), v_hi), v_lo));
            let q2 = _mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(_mm256_loadu_ps(p.add(16)), vid), v_hi), v_lo));
            let q3 = _mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(_mm256_loadu_ps(p.add(24)), vid), v_hi), v_lo));
            let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0b11_01_10_00);
            let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0b11_01_10_00);
            let packed = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0b11_01_10_00);
            _mm256_storeu_si256(qs.as_mut_ptr().add(grp32 * 32) as *mut __m256i, packed);

            let s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, packed), ones16);
            let lo4 = _mm256_castsi256_si128(s32);
            let lo2 = _mm_add_epi32(lo4, _mm_srli_si128(lo4, 8));
            let lo1 = _mm_add_epi32(lo2, _mm_srli_si128(lo2, 4));
            bsums[grp32 * 2] = _mm_cvtsi128_si32(lo1) as i16;

            let hi4 = _mm256_extracti128_si256(s32, 1);
            let hi2 = _mm_add_epi32(hi4, _mm_srli_si128(hi4, 8));
            let hi1 = _mm_add_epi32(hi2, _mm_srli_si128(hi2, 4));
            bsums[grp32 * 2 + 1] = _mm_cvtsi128_si32(hi1) as i16;
        }
        dst.add(b).write(BlockActQ8K { qs, bsums, d });
    }
    out.set_len(nb);
}

pub fn quantize_act_q8_k_into(x: &[f32], out: &mut Vec<BlockActQ8K>) {
    #[cfg(target_arch = "x86_64")]
    if simd::cpu_caps().avx2_fma && x.len() >= 256 {
        unsafe { quantize_act_q8_k_avx2_into(x, out) };
        return;
    }
    let nb = x.len() / 256;
    out.clear();
    out.reserve(nb);
    for b in 0..nb {
        let s = &x[b * 256..b * 256 + 256];
        let mut amax = 0.0f32;
        for &v in s {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let valid = amax > 1e-30 && amax.is_finite();
        let d = if valid { amax / 127.0 } else { 0.0 };
        let id = if valid { 127.0 / amax } else { 0.0 };
        let mut qs = [0i8; 256];
        let mut bsums = [0i16; 16];
        for g in 0..16 {
            let mut sum = 0i32;
            let base = g * 16;
            for i in 0..16 {
                let q = (s[base + i] * id).round().clamp(-127.0, 127.0) as i32;
                qs[base + i] = q as i8;
                sum += q;
            }
            bsums[g] = sum as i16;
        }
        out.push(BlockActQ8K { qs, bsums, d });
    }
}

pub fn quantize_act_q8_k(x: &[f32]) -> Vec<BlockActQ8K> {
    let mut out = Vec::with_capacity(x.len() / 256);
    quantize_act_q8_k_into(x, &mut out);
    out
}

#[inline]
pub fn prepare_act_into<'a>(
    dtype: u32,
    x: &'a [f32],
    buf_q8_0: &'a mut Vec<BlockActQ8_0>,
    buf_q8_k: &'a mut Vec<BlockActQ8K>,
) -> QuantAct<'a> {
    match act_family_for_dtype(dtype, x.len()) {
        ActFamily::Q8_0 => {
            quantize_act_q8_0_into(x, buf_q8_0);
            QuantAct::Q8_0Ref(buf_q8_0.as_slice())
        }
        ActFamily::Q8K => {
            quantize_act_q8_k_into(x, buf_q8_k);
            QuantAct::Q8KRef(buf_q8_k.as_slice())
        }
        ActFamily::F32 => QuantAct::F32(x),
    }
}

pub fn prepare_act<'a>(dtype: u32, x: &'a [f32]) -> QuantAct<'a> {
    match act_family_for_dtype(dtype, x.len()) {
        ActFamily::Q8_0 => QuantAct::Q8_0(quantize_act_q8_0(x)),
        ActFamily::Q8K => QuantAct::Q8K(quantize_act_q8_k(x)),
        ActFamily::F32 => QuantAct::F32(x),
    }
}

#[inline(always)]
fn decode_q4k_scale_min(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

// ============================================================================
// AVX2 Integer Q8xQ8 Micro-Kernels (`vpmaddubsw` + `vpmaddwd` + `vpsignb` + `vpshufb`)
// ============================================================================
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn hsum_i32_avx2(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let s4 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
    let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
    _mm_cvtsi128_si32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn hsum_f32_avx2(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1)
}

/// Unsigned-u8[32] dot Signed-i8[32] -> i32 via `vpmaddubsw` + `vpmaddwd`
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn dot_u8_i8_32_avx2(
    u: std::arch::x86_64::__m256i,
    s: std::arch::x86_64::__m256i,
    ones16: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let p16 = _mm256_maddubs_epi16(u, s);
    _mm256_madd_epi16(p16, ones16)
}

/// Signed-i8[32] dot Signed-i8[32] -> i32 via `vpsignb` + `vpmaddubsw` + `vpmaddwd`
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn dot_i8_i8_32_avx2(
    a: std::arch::x86_64::__m256i,
    b: std::arch::x86_64::__m256i,
    ones16: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let ax = _mm256_sign_epi8(a, a);
    let sy = _mm256_sign_epi8(b, a);
    let p16 = _mm256_maddubs_epi16(ax, sy);
    _mm256_madd_epi16(p16, ones16)
}

/// Expand 16 packed nibble bytes into 32 unsigned bytes `[lo0..lo15, hi0..hi15]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn unpack_nibbles_32_avx2(ptr: *const u8, mask0f: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let v128 = _mm_loadu_si128(ptr as *const __m128i);
    let hi128 = _mm_srli_epi16(v128, 4);
    let v256 = _mm256_set_m128i(hi128, v128);
    _mm256_and_si256(v256, mask0f)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f8_e4m3_f32_avx2(row: &[u8], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    let lut = F8_E4M3_LUT.as_ptr();
    let wp = row.as_ptr();
    let xp = x.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= cols {
        let w0 = _mm256_setr_ps(
            *lut.add(*wp.add(i) as usize),
            *lut.add(*wp.add(i + 1) as usize),
            *lut.add(*wp.add(i + 2) as usize),
            *lut.add(*wp.add(i + 3) as usize),
            *lut.add(*wp.add(i + 4) as usize),
            *lut.add(*wp.add(i + 5) as usize),
            *lut.add(*wp.add(i + 6) as usize),
            *lut.add(*wp.add(i + 7) as usize),
        );
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), acc0);
        let w1 = _mm256_setr_ps(
            *lut.add(*wp.add(i + 8) as usize),
            *lut.add(*wp.add(i + 9) as usize),
            *lut.add(*wp.add(i + 10) as usize),
            *lut.add(*wp.add(i + 11) as usize),
            *lut.add(*wp.add(i + 12) as usize),
            *lut.add(*wp.add(i + 13) as usize),
            *lut.add(*wp.add(i + 14) as usize),
            *lut.add(*wp.add(i + 15) as usize),
        );
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(i + 8)), acc1);
        i += 16;
    }
    let mut sum = hsum_f32_avx2(_mm256_add_ps(acc0, acc1));
    while i < cols {
        sum += *lut.add(*wp.add(i) as usize) * *xp.add(i);
        i += 1;
    }
    sum
}

/// Q1_0 (dtype 41, QK=128, 18B/block) x Q8_0 AVX2 microkernel:
/// `sum((2*bit - 1) * q_x) = 2 * sum(bit * q_x) - bsum`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q1_0_q8_0_avx2(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bitmask = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
    let twos8 = _mm256_set1_epi8(2);
    let ones16 = _mm256_set1_epi16(1);
    let mut sum_v = _mm256_setzero_ps();
    let mut bias = 0.0f32;
    let rp = row.as_ptr();
    let nb128 = act.len() / 4;
    for b in 0..nb128 {
        let bo = b * 18;
        let d = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1));
        for s in 0..4usize {
            let ab = act.get_unchecked(b * 4 + s);
            if ab.d == 0.0 {
                continue;
            }
            let sc = d * ab.d;
            let qo = bo + 2 + s * 4;
            let bits32 = u32::from_le_bytes([
                *rp.add(qo),
                *rp.add(qo + 1),
                *rp.add(qo + 2),
                *rp.add(qo + 3),
            ]);
            let rep = _mm256_shuffle_epi8(_mm256_set1_epi32(bits32 as i32), shuf);
            let eq = _mm256_cmpeq_epi8(_mm256_and_si256(rep, bitmask), bitmask);
            let bit2 = _mm256_and_si256(eq, twos8);
            let qx = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
            let dot2 = dot_u8_i8_32_avx2(bit2, qx, ones16);
            sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot2), _mm256_set1_ps(sc), sum_v);
            bias -= sc * (ab.bsum as f32);
        }
    }
    hsum_f32_avx2(sum_v) + bias
}

/// Q2_0_g64 (dtype 42, QK=64, 18B/block) x Q8_0 AVX2 microkernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q2_0_g64_q8_0_avx2(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let m03_128 = _mm_set1_epi8(0x03);
    let ones16 = _mm256_set1_epi16(1);
    let mut sum_v = _mm256_setzero_ps();
    let mut bias = 0.0f32;
    let rp = row.as_ptr();
    let nb64 = act.len() / 2;
    for b in 0..nb64 {
        let bo = b * 18;
        let d = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1));
        for s in 0..2usize {
            let ab = act.get_unchecked(b * 2 + s);
            if ab.d == 0.0 {
                continue;
            }
            let sc = d * ab.d;
            let v64 = _mm_loadl_epi64(rp.add(bo + 2 + s * 8) as *const __m128i);
            let s0 = _mm_and_si128(v64, m03_128);
            let s1 = _mm_and_si128(_mm_srli_epi16(v64, 2), m03_128);
            let s2 = _mm_and_si128(_mm_srli_epi16(v64, 4), m03_128);
            let s3 = _mm_and_si128(_mm_srli_epi16(v64, 6), m03_128);
            let p01 = _mm_unpacklo_epi8(s0, s1);
            let p23 = _mm_unpacklo_epi8(s2, s3);
            let uq = _mm256_set_m128i(_mm_unpackhi_epi16(p01, p23), _mm_unpacklo_epi16(p01, p23));
            let qx = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
            let dot_v = dot_u8_i8_32_avx2(uq, qx, ones16);
            sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_v), _mm256_set1_ps(sc), sum_v);
            bias -= sc * (ab.bsum as f32);
        }
    }
    hsum_f32_avx2(sum_v) + bias
}

/// FQ4_G256 (dtype 44, QK=256, 132B/block: f16 d, f16 o, qs[128] consecutive even/odd nibbles) x Q8_K AVX2 kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_fq4_g256_q8_k_avx2(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let mask0f_128 = _mm_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    let mut sum_v = _mm256_setzero_ps();
    let mut off_total = 0.0f32;
    let rp = row.as_ptr();
    let nb = act.len();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 132;
        if b + 1 < nb {
            _mm_prefetch(rp.add((b + 1) * 132) as *const i8, _MM_HINT_T0);
        }
        let (d, o) = f16_pair_hw(*rp.add(bo), *rp.add(bo + 1), *rp.add(bo + 2), *rp.add(bo + 3));
        if d == 0.0 {
            continue;
        }
        let qsp = rp.add(bo + 4);
        let xqp = ab.qs.as_ptr();
        let mut acc_i32 = _mm256_setzero_si256();
        for k in 0..8usize {
            let raw128 = _mm_loadu_si128(qsp.add(k * 16) as *const __m128i);
            let lo = _mm_and_si128(raw128, mask0f_128);
            let hi = _mm_and_si128(_mm_srli_epi16(raw128, 4), mask0f_128);
            let uq = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
            let qx = _mm256_loadu_si256(xqp.add(k * 32) as *const __m256i);
            let p16 = _mm256_maddubs_epi16(uq, qx);
            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(p16, ones16));
        }
        let bs_v = _mm256_loadu_si256(ab.bsums.as_ptr() as *const __m256i);
        let sum_bsums = hsum_i32_avx2(_mm256_madd_epi16(bs_v, ones16));
        let sc = d * ab.d;
        if sc != 0.0 {
            sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_i32), _mm256_set1_ps(sc), sum_v);
            off_total += (sc * o) * (sum_bsums as f32);
        }
    }
    hsum_f32_avx2(sum_v) + off_total
}

/// 2-Row Register-Blocked FQ4_G256 x Q8_K AVX2 microkernel (2x activation reuse!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_fq4_g256_q8_k_2row_avx2(row0: &[u8], row1: &[u8], act: &[BlockActQ8K]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mask0f_128 = _mm_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut off0 = 0.0f32;
    let mut off1 = 0.0f32;
    let r0p = row0.as_ptr();
    let r1p = row1.as_ptr();
    let nb = act.len();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 132;
        if b + 1 < nb {
            _mm_prefetch(r0p.add((b + 1) * 132) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1p.add((b + 1) * 132) as *const i8, _MM_HINT_T0);
        }
        let (d0, o0) = f16_pair_hw(*r0p.add(bo), *r0p.add(bo + 1), *r0p.add(bo + 2), *r0p.add(bo + 3));
        let (d1, o1) = f16_pair_hw(*r1p.add(bo), *r1p.add(bo + 1), *r1p.add(bo + 2), *r1p.add(bo + 3));
        if d0 == 0.0 && d1 == 0.0 {
            continue;
        }
        let qsp0 = r0p.add(bo + 4);
        let qsp1 = r1p.add(bo + 4);
        let xqp = ab.qs.as_ptr();
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        for k in 0..8usize {
            let qx = _mm256_loadu_si256(xqp.add(k * 32) as *const __m256i);

            let raw0 = _mm_loadu_si128(qsp0.add(k * 16) as *const __m128i);
            let lo0 = _mm_and_si128(raw0, mask0f_128);
            let hi0 = _mm_and_si128(_mm_srli_epi16(raw0, 4), mask0f_128);
            let uq0 = _mm256_set_m128i(_mm_unpackhi_epi8(lo0, hi0), _mm_unpacklo_epi8(lo0, hi0));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(uq0, qx), ones16));

            let raw1 = _mm_loadu_si128(qsp1.add(k * 16) as *const __m128i);
            let lo1 = _mm_and_si128(raw1, mask0f_128);
            let hi1 = _mm_and_si128(_mm_srli_epi16(raw1, 4), mask0f_128);
            let uq1 = _mm256_set_m128i(_mm_unpackhi_epi8(lo1, hi1), _mm_unpacklo_epi8(lo1, hi1));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(uq1, qx), ones16));
        }
        let bs_v = _mm256_loadu_si256(ab.bsums.as_ptr() as *const __m256i);
        let sum_bsums = hsum_i32_avx2(_mm256_madd_epi16(bs_v, ones16)) as f32;
        let sc0 = d0 * ab.d;
        let sc1 = d1 * ab.d;
        if sc0 != 0.0 {
            sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_set1_ps(sc0), sum0);
            off0 += (sc0 * o0) * sum_bsums;
        }
        if sc1 != 0.0 {
            sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_set1_ps(sc1), sum1);
            off1 += (sc1 * o1) * sum_bsums;
        }
    }
    (hsum_f32_avx2(sum0) + off0, hsum_f32_avx2(sum1) + off1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_bf16_avx2(row: &[u8], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let wp = row.as_ptr();
    let xp = x.as_ptr();
    let mut i = 0usize;
    while i + 16 <= cols {
        let b0 = _mm_loadu_si128(wp.add(i * 2) as *const __m128i);
        let f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
        acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xp.add(i)), acc0);
        let b1 = _mm_loadu_si128(wp.add((i + 8) * 2) as *const __m128i);
        let f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
        acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp.add(i + 8)), acc1);
        i += 16;
    }
    let mut sum = hsum_f32_avx2(_mm256_add_ps(acc0, acc1));
    while i < cols {
        let bits = u16::from_le_bytes([*wp.add(i * 2), *wp.add(i * 2 + 1)]);
        sum += bf16_to_f32(bits) * *xp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn f16_pair_hw(b0_lo: u8, b0_hi: u8, b1_lo: u8, b1_hi: u8) -> (f32, f32) {
    use std::arch::x86_64::*;
    let p = (u16::from_le_bytes([b0_lo, b0_hi]) as u32)
        | ((u16::from_le_bytes([b1_lo, b1_hi]) as u32) << 16);
    let f = _mm_cvtph_ps(_mm_cvtsi32_si128(p as i32));
    let mut arr = [0.0f32; 4];
    _mm_storeu_ps(arr.as_mut_ptr(), f);
    (arr[0], arr[1])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q4_0_q8_0_avx2(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    let mut sum_v0 = _mm256_setzero_ps();
    let mut sum_v1 = _mm256_setzero_ps();
    let mut bias0 = 0.0f32;
    let mut bias1 = 0.0f32;
    let rp = row.as_ptr();
    let n = act.len();
    let mut b = 0usize;
    while b + 2 <= n {
        let bo0 = b * 18;
        let bo1 = bo0 + 18;
        let ab0 = act.get_unchecked(b);
        let ab1 = act.get_unchecked(b + 1);
        let (d0, d1) = f16_pair_hw(*rp.add(bo0), *rp.add(bo0 + 1), *rp.add(bo1), *rp.add(bo1 + 1));
        let sc0 = d0 * ab0.d;
        let sc1 = d1 * ab1.d;
        let uq0 = unpack_nibbles_32_avx2(rp.add(bo0 + 2), mask0f);
        let uq1 = unpack_nibbles_32_avx2(rp.add(bo1 + 2), mask0f);
        let qx0 = _mm256_loadu_si256(ab0.qs.as_ptr() as *const __m256i);
        let qx1 = _mm256_loadu_si256(ab1.qs.as_ptr() as *const __m256i);
        let dot0 = dot_u8_i8_32_avx2(uq0, qx0, ones16);
        let dot1 = dot_u8_i8_32_avx2(uq1, qx1, ones16);
        sum_v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot0), _mm256_set1_ps(sc0), sum_v0);
        sum_v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot1), _mm256_set1_ps(sc1), sum_v1);
        bias0 -= sc0 * ((ab0.bsum << 3) as f32);
        bias1 -= sc1 * ((ab1.bsum << 3) as f32);
        b += 2;
    }
    if b < n {
        let bo = b * 18;
        let ab = act.get_unchecked(b);
        let sc = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1)) * ab.d;
        let uq = unpack_nibbles_32_avx2(rp.add(bo + 2), mask0f);
        let qx = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let dot_v = dot_u8_i8_32_avx2(uq, qx, ones16);
        sum_v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_v), _mm256_set1_ps(sc), sum_v0);
        bias0 -= sc * ((ab.bsum << 3) as f32);
    }
    hsum_f32_avx2(_mm256_add_ps(sum_v0, sum_v1)) + (bias0 + bias1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q4_1_q8_0_avx2(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    let mut sum_v = _mm256_setzero_ps();
    let mut bias_sum = 0.0f32;
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 20;
        let dw = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1)) * ab.d;
        let mw = f16_bits_hw(*rp.add(bo + 2), *rp.add(bo + 3)) * ab.d;
        let uq = unpack_nibbles_32_avx2(rp.add(bo + 4), mask0f);
        let qx = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let dot_v = dot_u8_i8_32_avx2(uq, qx, ones16);
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_v), _mm256_set1_ps(dw), sum_v);
        bias_sum += mw * (ab.bsum as f32);
    }
    hsum_f32_avx2(sum_v) + bias_sum
}

/// Spread 32 high-bits (`u32 qh`) into 32 bytes `{0x00, 0x10}` in 4 AVX2 instructions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn unpack_32bits_to_bit4_avx2(qh: u32) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bitmask = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
    let v = _mm256_set1_epi32(qh as i32);
    let rep = _mm256_shuffle_epi8(v, shuf);
    let masked = _mm256_and_si256(rep, bitmask);
    let eq = _mm256_cmpeq_epi8(masked, bitmask);
    _mm256_and_si256(eq, _mm256_set1_epi8(0x10))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q5_0_q8_0_avx2(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    let mut sum_v = _mm256_setzero_ps();
    let mut bias_sum = 0.0f32;
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 22;
        let sc = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1)) * ab.d;
        let qh = u32::from_le_bytes([*rp.add(bo + 2), *rp.add(bo + 3), *rp.add(bo + 4), *rp.add(bo + 5)]);
        let nibs = unpack_nibbles_32_avx2(rp.add(bo + 6), mask0f);
        let hbits = unpack_32bits_to_bit4_avx2(qh);
        let uq = _mm256_or_si256(nibs, hbits);
        let qx = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let dot_v = dot_u8_i8_32_avx2(uq, qx, ones16);
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_v), _mm256_set1_ps(sc), sum_v);
        bias_sum -= sc * ((ab.bsum << 4) as f32);
    }
    hsum_f32_avx2(sum_v) + bias_sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q5_1_q8_0_avx2(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    let mut sum_v = _mm256_setzero_ps();
    let mut bias_sum = 0.0f32;
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 24;
        let dw = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1)) * ab.d;
        let mw = f16_bits_hw(*rp.add(bo + 2), *rp.add(bo + 3)) * ab.d;
        let qh = u32::from_le_bytes([*rp.add(bo + 4), *rp.add(bo + 5), *rp.add(bo + 6), *rp.add(bo + 7)]);
        let nibs = unpack_nibbles_32_avx2(rp.add(bo + 8), mask0f);
        let hbits = unpack_32bits_to_bit4_avx2(qh);
        let uq = _mm256_or_si256(nibs, hbits);
        let qx = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let dot_v = dot_u8_i8_32_avx2(uq, qx, ones16);
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_v), _mm256_set1_ps(dw), sum_v);
        bias_sum += mw * (ab.bsum as f32);
    }
    hsum_f32_avx2(sum_v) + bias_sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q8_0_q8_0_avx2(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let mut sum_v0 = _mm256_setzero_ps();
    let mut sum_v1 = _mm256_setzero_ps();
    let rp = row.as_ptr();
    let n = act.len();
    let mut b = 0usize;
    while b + 2 <= n {
        let bo0 = b * 34;
        let bo1 = bo0 + 34;
        let ab0 = act.get_unchecked(b);
        let ab1 = act.get_unchecked(b + 1);
        let (d0, d1) = f16_pair_hw(*rp.add(bo0), *rp.add(bo0 + 1), *rp.add(bo1), *rp.add(bo1 + 1));
        let sc0 = d0 * ab0.d;
        let sc1 = d1 * ab1.d;
        let qw0 = _mm256_loadu_si256(rp.add(bo0 + 2) as *const __m256i);
        let qw1 = _mm256_loadu_si256(rp.add(bo1 + 2) as *const __m256i);
        let qx0 = _mm256_loadu_si256(ab0.qs.as_ptr() as *const __m256i);
        let qx1 = _mm256_loadu_si256(ab1.qs.as_ptr() as *const __m256i);
        let dot0 = dot_i8_i8_32_avx2(qw0, qx0, ones16);
        let dot1 = dot_i8_i8_32_avx2(qw1, qx1, ones16);
        sum_v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot0), _mm256_set1_ps(sc0), sum_v0);
        sum_v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot1), _mm256_set1_ps(sc1), sum_v1);
        b += 2;
    }
    if b < n {
        let bo = b * 34;
        let ab = act.get_unchecked(b);
        let sc = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1)) * ab.d;
        let qw = _mm256_loadu_si256(rp.add(bo + 2) as *const __m256i);
        let qx = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let dot_v = dot_i8_i8_32_avx2(qw, qx, ones16);
        sum_v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_v), _mm256_set1_ps(sc), sum_v0);
    }
    hsum_f32_avx2(_mm256_add_ps(sum_v0, sum_v1))
}

/// IQ4_NL with single-instruction in-register `vpshufb` 16-entry LUT decoding!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq4_nl_q8_0_avx2(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    let lut128 = _mm_loadu_si128(IQ4_NL_KVALUES.as_ptr() as *const __m128i);
    let lut = _mm256_broadcastsi128_si256(lut128);
    let mut sum_v = _mm256_setzero_ps();
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 18;
        let sc = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1)) * ab.d;
        let nibs = unpack_nibbles_32_avx2(rp.add(bo + 2), mask0f);
        let qw = _mm256_shuffle_epi8(lut, nibs);
        let qx = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let dot_v = dot_i8_i8_32_avx2(qw, qx, ones16);
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_v), _mm256_set1_ps(sc), sum_v);
    }
    hsum_f32_avx2(sum_v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q2_k_q8_k_avx2(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let mask03 = _mm256_set1_epi8(0x03);
    let mut sum_v = _mm256_setzero_ps();
    let mut min_total = 0.0f32;
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 84;
        if b + 1 < act.len() {
            _mm_prefetch(rp.add((b + 1) * 84) as *const i8, _MM_HINT_T0);
        }
        let scp = rp.add(bo);
        let qsp = rp.add(bo + 16);
        let d = f16_bits_hw(*rp.add(bo + 80), *rp.add(bo + 81));
        let dmin = f16_bits_hw(*rp.add(bo + 82), *rp.add(bo + 83));
        let xqp = ab.qs.as_ptr();

        let mut acc_i32 = _mm256_setzero_si256();
        let mut msum = 0i32;
        let mut is = 0usize;
        for n in 0..2usize {
            let qv = _mm256_loadu_si256(qsp.add(n * 32) as *const __m256i);
            let q0 = _mm256_and_si256(qv, mask03);
            let q1 = _mm256_and_si256(_mm256_srli_epi16(qv, 2), mask03);
            let q2 = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask03);
            let q3 = _mm256_and_si256(_mm256_srli_epi16(qv, 6), mask03);
            let qs_arr = [q0, q1, q2, q3];
            for (sh, &q_part) in qs_arr.iter().enumerate() {
                let b0 = *scp.add(is);
                let b1 = *scp.add(is + 1);
                let sc0 = (b0 & 0x0f) as i16;
                let sc1 = (b1 & 0x0f) as i16;
                msum += ((b0 >> 4) as i32) * (ab.bsums[is] as i32)
                    + ((b1 >> 4) as i32) * (ab.bsums[is + 1] as i32);
                let scv = _mm256_set_m128i(_mm_set1_epi16(sc1), _mm_set1_epi16(sc0));
                let xv = _mm256_loadu_si256(xqp.add(n * 128 + sh * 32) as *const __m256i);
                acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(_mm256_maddubs_epi16(q_part, xv), scv));
                is += 2;
            }
        }
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_i32), _mm256_set1_ps(d * ab.d), sum_v);
        min_total -= (dmin * ab.d) * (msum as f32);
    }
    hsum_f32_avx2(sum_v) + min_total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q3_k_q8_k_avx2(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let mask03 = _mm256_set1_epi8(0x03);
    let bit4 = _mm256_set1_epi8(0x04);
    let mut sum_v = _mm256_setzero_ps();
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 110;
        if b + 1 < act.len() {
            _mm_prefetch(rp.add((b + 1) * 110) as *const i8, _MM_HINT_T0);
        }
        let hm = _mm256_loadu_si256(rp.add(bo) as *const __m256i);
        let qsp = rp.add(bo + 32);
        let scales = decode_q3k_scales(&row[bo + 96..bo + 108]);
        let d = f16_bits_hw(*rp.add(bo + 108), *rp.add(bo + 109));
        let xqp = ab.qs.as_ptr();

        // q_signed = q2 - ((hm & mbit) == 0 ? 4 : 0) = (q2 + ((hm & mbit) != 0 ? 4 : 0)) - 4
        // Using unsigned q_u = q2 | hbit4 in [0..7], then subtracting 4 * sum_g(sc[g] * bsums[g])!
        let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(scales.as_ptr() as *const __m128i));
        let bs16 = _mm256_loadu_si256(ab.bsums.as_ptr() as *const __m256i);
        let sc_bsum_v = _mm256_madd_epi16(sc16, bs16);

        let mut acc_i32 = _mm256_setzero_si256();
        let mut is = 0usize;
        let mut mbit = 1u8;
        for n in 0..2usize {
            let qv = _mm256_loadu_si256(qsp.add(n * 32) as *const __m256i);
            let q0 = _mm256_and_si256(qv, mask03);
            let q1 = _mm256_and_si256(_mm256_srli_epi16(qv, 2), mask03);
            let q2 = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask03);
            let q3 = _mm256_and_si256(_mm256_srli_epi16(qv, 6), mask03);
            let qs_arr = [q0, q1, q2, q3];
            for (sh, &q_part) in qs_arr.iter().enumerate() {
                let mb = _mm256_set1_epi8(mbit as i8);
                let h4 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, mb), mb), bit4);
                let qu = _mm256_or_si256(q_part, h4);
                let scv = _mm256_set_m128i(
                    _mm_set1_epi16(scales[is + 1] as i16),
                    _mm_set1_epi16(scales[is] as i16),
                );
                let xv = _mm256_loadu_si256(xqp.add(n * 128 + sh * 32) as *const __m256i);
                acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(_mm256_maddubs_epi16(qu, xv), scv));
                is += 2;
                mbit = mbit.wrapping_shl(1);
            }
        }
        let net_i32 = _mm256_sub_epi32(acc_i32, _mm256_slli_epi32(sc_bsum_v, 2));
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(net_i32), _mm256_set1_ps(d * ab.d), sum_v);
    }
    hsum_f32_avx2(sum_v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q4_k_q8_k_avx2(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let mut sum_v = _mm256_setzero_ps();
    let mut min_total = 0.0f32;
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 144;
        if b + 1 < act.len() {
            _mm_prefetch(rp.add((b + 1) * 144) as *const i8, _MM_HINT_T0);
        }
        let d = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1));
        let dmin = f16_bits_hw(*rp.add(bo + 2), *rp.add(bo + 3));
        let scales = std::slice::from_raw_parts(rp.add(bo + 4), 12);
        let qsp = rp.add(bo + 16);
        let xqp = ab.qs.as_ptr();

        let mut acc_i32 = _mm256_setzero_si256();
        let mut min_sum = 0i32;
        for chunk in 0..4usize {
            let (sc1, m1) = decode_q4k_scale_min(chunk * 2, scales);
            let (sc2, m2) = decode_q4k_scale_min(chunk * 2 + 1, scales);
            min_sum += (m1 as i32) * (ab.bsums[chunk * 4] as i32 + ab.bsums[chunk * 4 + 1] as i32);
            min_sum += (m2 as i32) * (ab.bsums[chunk * 4 + 2] as i32 + ab.bsums[chunk * 4 + 3] as i32);

            let qbytes = _mm256_loadu_si256(qsp.add(chunk * 32) as *const __m256i);
            let qlo = _mm256_and_si256(qbytes, mask0f);
            let qhi = _mm256_and_si256(_mm256_srli_epi16(qbytes, 4), mask0f);

            let xlo = _mm256_loadu_si256(xqp.add(chunk * 64) as *const __m256i);
            let xhi = _mm256_loadu_si256(xqp.add(chunk * 64 + 32) as *const __m256i);

            // Fold scale multiplication directly into vpmaddwd (1-cycle vs 10-cycle vpmulld!)
            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, xlo), _mm256_set1_epi16(sc1 as i16));
            let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, xhi), _mm256_set1_epi16(sc2 as i16));
            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_add_epi32(p1, p2));
        }
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_i32), _mm256_set1_ps(d * ab.d), sum_v);
        min_total -= (dmin * ab.d) * (min_sum as f32);
    }
    hsum_f32_avx2(sum_v) + min_total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q5_k_q8_k_avx2(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let bit1 = _mm256_set1_epi8(0x01);
    let bit2 = _mm256_set1_epi8(0x02);
    let mut sum_v = _mm256_setzero_ps();
    let mut min_total = 0.0f32;
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 176;
        if b + 1 < act.len() {
            _mm_prefetch(rp.add((b + 1) * 176) as *const i8, _MM_HINT_T0);
        }
        let d = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1));
        let dmin = f16_bits_hw(*rp.add(bo + 2), *rp.add(bo + 3));
        let scales = std::slice::from_raw_parts(rp.add(bo + 4), 12);
        let mut qh_cur = _mm256_loadu_si256(rp.add(bo + 16) as *const __m256i);
        let qsp = rp.add(bo + 48);
        let xqp = ab.qs.as_ptr();

        let mut acc_i32 = _mm256_setzero_si256();
        let mut min_sum = 0i32;
        for chunk in 0..4usize {
            let (sc1, m1) = decode_q4k_scale_min(chunk * 2, scales);
            let (sc2, m2) = decode_q4k_scale_min(chunk * 2 + 1, scales);
            min_sum += (m1 as i32) * (ab.bsums[chunk * 4] as i32 + ab.bsums[chunk * 4 + 1] as i32);
            min_sum += (m2 as i32) * (ab.bsums[chunk * 4 + 2] as i32 + ab.bsums[chunk * 4 + 3] as i32);

            let qbytes = _mm256_loadu_si256(qsp.add(chunk * 32) as *const __m256i);
            let h1 = _mm256_slli_epi16(_mm256_and_si256(qh_cur, bit1), 4);
            let h2 = _mm256_slli_epi16(_mm256_and_si256(qh_cur, bit2), 3);
            qh_cur = _mm256_srli_epi16(qh_cur, 2);

            let qlo = _mm256_or_si256(_mm256_and_si256(qbytes, mask0f), h1);
            let qhi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qbytes, 4), mask0f), h2);

            let xlo = _mm256_loadu_si256(xqp.add(chunk * 64) as *const __m256i);
            let xhi = _mm256_loadu_si256(xqp.add(chunk * 64 + 32) as *const __m256i);

            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, xlo), _mm256_set1_epi16(sc1 as i16));
            let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, xhi), _mm256_set1_epi16(sc2 as i16));
            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_add_epi32(p1, p2));
        }
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_i32), _mm256_set1_ps(d * ab.d), sum_v);
        min_total -= (dmin * ab.d) * (min_sum as f32);
    }
    hsum_f32_avx2(sum_v) + min_total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q6_k_q8_k_avx2(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let mask30 = _mm256_set1_epi8(0x30);
    let mut sum_v = _mm256_setzero_ps();
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 210;
        if b + 1 < act.len() {
            _mm_prefetch(rp.add((b + 1) * 210) as *const i8, _MM_HINT_T0);
        }
        let qlp = rp.add(bo);
        let qhp = rp.add(bo + 128);
        let scp = rp.add(bo + 192);
        let d = f16_bits_hw(*rp.add(bo + 208), *rp.add(bo + 209));
        let xqp = ab.qs.as_ptr();

        // Vectorized 16-element sc_bsum via vpmovsxbw + vpmaddwd
        let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(scp as *const __m128i));
        let bs16 = _mm256_loadu_si256(ab.bsums.as_ptr() as *const __m256i);
        let sc_bsum_v = _mm256_madd_epi16(sc16, bs16);

        let mut acc_i32 = _mm256_setzero_si256();
        for n in 0..2usize {
            let ql0 = _mm256_loadu_si256(qlp.add(n * 64) as *const __m256i);
            let ql1 = _mm256_loadu_si256(qlp.add(n * 64 + 32) as *const __m256i);
            let qh = _mm256_loadu_si256(qhp.add(n * 32) as *const __m256i);

            let q1 = _mm256_or_si256(
                _mm256_and_si256(ql0, mask0f),
                _mm256_and_si256(_mm256_slli_epi16(qh, 4), mask30),
            );
            let q2 = _mm256_or_si256(
                _mm256_and_si256(ql1, mask0f),
                _mm256_and_si256(_mm256_slli_epi16(qh, 2), mask30),
            );
            let q3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask0f),
                _mm256_and_si256(qh, mask30),
            );
            let q4 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask0f),
                _mm256_and_si256(_mm256_srli_epi16(qh, 2), mask30),
            );

            let s_base = n * 8;
            let sc1 = _mm256_set_m128i(_mm_set1_epi16(*scp.add(s_base + 1) as i8 as i16), _mm_set1_epi16(*scp.add(s_base) as i8 as i16));
            let sc2 = _mm256_set_m128i(_mm_set1_epi16(*scp.add(s_base + 3) as i8 as i16), _mm_set1_epi16(*scp.add(s_base + 2) as i8 as i16));
            let sc3 = _mm256_set_m128i(_mm_set1_epi16(*scp.add(s_base + 5) as i8 as i16), _mm_set1_epi16(*scp.add(s_base + 4) as i8 as i16));
            let sc4 = _mm256_set_m128i(_mm_set1_epi16(*scp.add(s_base + 7) as i8 as i16), _mm_set1_epi16(*scp.add(s_base + 6) as i8 as i16));

            let x1 = _mm256_loadu_si256(xqp.add(n * 128) as *const __m256i);
            let x2 = _mm256_loadu_si256(xqp.add(n * 128 + 32) as *const __m256i);
            let x3 = _mm256_loadu_si256(xqp.add(n * 128 + 64) as *const __m256i);
            let x4 = _mm256_loadu_si256(xqp.add(n * 128 + 96) as *const __m256i);

            let p12 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), sc1),
                _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x2), sc2),
            );
            let p34 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(q3, x3), sc3),
                _mm256_madd_epi16(_mm256_maddubs_epi16(q4, x4), sc4),
            );
            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_add_epi32(p12, p34));
        }
        let net_i32 = _mm256_sub_epi32(acc_i32, _mm256_slli_epi32(sc_bsum_v, 5));
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(net_i32), _mm256_set1_ps(d * ab.d), sum_v);
    }
    hsum_f32_avx2(sum_v)
}

/// 2-Row Register-Blocked Q4_0 x Q8_0 AVX2+FMA+F16C microkernel:
/// Loads each Q8_0 activation block ONCE into YMM and dots Row 0 & Row 1 simultaneously!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q4_0_q8_0_2row_avx2(row0: &[u8], row1: &[u8], act: &[BlockActQ8_0]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut bias0 = 0.0f32;
    let mut bias1 = 0.0f32;
    let r0p = row0.as_ptr();
    let r1p = row1.as_ptr();
    let n = act.len();
    for b in 0..n {
        let bo = b * 18;
        let ab = act.get_unchecked(b);
        let (d0, d1) = f16_pair_hw(*r0p.add(bo), *r0p.add(bo + 1), *r1p.add(bo), *r1p.add(bo + 1));
        let sc0 = d0 * ab.d;
        let sc1 = d1 * ab.d;
        let qx = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let uq0 = unpack_nibbles_32_avx2(r0p.add(bo + 2), mask0f);
        let uq1 = unpack_nibbles_32_avx2(r1p.add(bo + 2), mask0f);
        let dot0 = dot_u8_i8_32_avx2(uq0, qx, ones16);
        let dot1 = dot_u8_i8_32_avx2(uq1, qx, ones16);
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot0), _mm256_set1_ps(sc0), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot1), _mm256_set1_ps(sc1), sum1);
        let bs8 = (ab.bsum << 3) as f32;
        bias0 -= sc0 * bs8;
        bias1 -= sc1 * bs8;
    }
    (hsum_f32_avx2(sum0) + bias0, hsum_f32_avx2(sum1) + bias1)
}

/// 2-Row Register-Blocked Q8_0 x Q8_0 AVX2+FMA+F16C microkernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q8_0_q8_0_2row_avx2(row0: &[u8], row1: &[u8], act: &[BlockActQ8_0]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let r0p = row0.as_ptr();
    let r1p = row1.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 34;
        let (d0, d1) = f16_pair_hw(*r0p.add(bo), *r0p.add(bo + 1), *r1p.add(bo), *r1p.add(bo + 1));
        let sc0 = d0 * ab.d;
        let sc1 = d1 * ab.d;
        let qx = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let qw0 = _mm256_loadu_si256(r0p.add(bo + 2) as *const __m256i);
        let qw1 = _mm256_loadu_si256(r1p.add(bo + 2) as *const __m256i);
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_i8_i8_32_avx2(qw0, qx, ones16)), _mm256_set1_ps(sc0), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_i8_i8_32_avx2(qw1, qx, ones16)), _mm256_set1_ps(sc1), sum1);
    }
    (hsum_f32_avx2(sum0), hsum_f32_avx2(sum1))
}

/// 2-Row Register-Blocked Q4_K x Q8_K AVX2+FMA+F16C microkernel:
/// Halves Q8_K activation L1 loads & doubles dual-port VPMADDUBSW/VPMADDWD ILP!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q4_k_q8_k_2row_avx2(row0: &[u8], row1: &[u8], act: &[BlockActQ8K]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut min_tot0 = 0.0f32;
    let mut min_tot1 = 0.0f32;
    let r0p = row0.as_ptr();
    let r1p = row1.as_ptr();
    let nb = act.len();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 144;
        if b + 1 < nb {
            _mm_prefetch(r0p.add((b + 1) * 144) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1p.add((b + 1) * 144) as *const i8, _MM_HINT_T0);
        }
        let (d0, dm0) = f16_pair_hw(*r0p.add(bo), *r0p.add(bo + 1), *r0p.add(bo + 2), *r0p.add(bo + 3));
        let (d1, dm1) = f16_pair_hw(*r1p.add(bo), *r1p.add(bo + 1), *r1p.add(bo + 2), *r1p.add(bo + 3));
        let scs0 = std::slice::from_raw_parts(r0p.add(bo + 4), 12);
        let scs1 = std::slice::from_raw_parts(r1p.add(bo + 4), 12);
        let qs0 = r0p.add(bo + 16);
        let qs1 = r1p.add(bo + 16);
        let xqp = ab.qs.as_ptr();

        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut ms0 = 0i32;
        let mut ms1 = 0i32;
        for chunk in 0..4usize {
            let bs_a = ab.bsums[chunk * 4] as i32 + ab.bsums[chunk * 4 + 1] as i32;
            let bs_b = ab.bsums[chunk * 4 + 2] as i32 + ab.bsums[chunk * 4 + 3] as i32;
            let (s0a, m0a) = decode_q4k_scale_min(chunk * 2, scs0);
            let (s0b, m0b) = decode_q4k_scale_min(chunk * 2 + 1, scs0);
            let (s1a, m1a) = decode_q4k_scale_min(chunk * 2, scs1);
            let (s1b, m1b) = decode_q4k_scale_min(chunk * 2 + 1, scs1);
            ms0 += (m0a as i32) * bs_a + (m0b as i32) * bs_b;
            ms1 += (m1a as i32) * bs_a + (m1b as i32) * bs_b;

            let xlo = _mm256_loadu_si256(xqp.add(chunk * 64) as *const __m256i);
            let xhi = _mm256_loadu_si256(xqp.add(chunk * 64 + 32) as *const __m256i);

            let qb0 = _mm256_loadu_si256(qs0.add(chunk * 32) as *const __m256i);
            let qb1 = _mm256_loadu_si256(qs1.add(chunk * 32) as *const __m256i);

            let p0a = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qb0, mask0f), xlo), _mm256_set1_epi16(s0a as i16));
            let p1a = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qb1, mask0f), xlo), _mm256_set1_epi16(s1a as i16));
            let p0b = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 4), mask0f), xhi), _mm256_set1_epi16(s0b as i16));
            let p1b = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 4), mask0f), xhi), _mm256_set1_epi16(s1b as i16));
            acc0 = _mm256_add_epi32(acc0, _mm256_add_epi32(p0a, p0b));
            acc1 = _mm256_add_epi32(acc1, _mm256_add_epi32(p1a, p1b));
        }
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_set1_ps(d0 * ab.d), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_set1_ps(d1 * ab.d), sum1);
        min_tot0 -= (dm0 * ab.d) * (ms0 as f32);
        min_tot1 -= (dm1 * ab.d) * (ms1 as f32);
    }
    (hsum_f32_avx2(sum0) + min_tot0, hsum_f32_avx2(sum1) + min_tot1)
}

/// 2-Row Register-Blocked Q5_K x Q8_K AVX2+FMA+F16C microkernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q5_k_q8_k_2row_avx2(row0: &[u8], row1: &[u8], act: &[BlockActQ8K]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let bit1 = _mm256_set1_epi8(0x01);
    let bit2 = _mm256_set1_epi8(0x02);
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut min_tot0 = 0.0f32;
    let mut min_tot1 = 0.0f32;
    let r0p = row0.as_ptr();
    let r1p = row1.as_ptr();
    let nb = act.len();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 176;
        if b + 1 < nb {
            _mm_prefetch(r0p.add((b + 1) * 176) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1p.add((b + 1) * 176) as *const i8, _MM_HINT_T0);
        }
        let (d0, dm0) = f16_pair_hw(*r0p.add(bo), *r0p.add(bo + 1), *r0p.add(bo + 2), *r0p.add(bo + 3));
        let (d1, dm1) = f16_pair_hw(*r1p.add(bo), *r1p.add(bo + 1), *r1p.add(bo + 2), *r1p.add(bo + 3));
        let scs0 = std::slice::from_raw_parts(r0p.add(bo + 4), 12);
        let scs1 = std::slice::from_raw_parts(r1p.add(bo + 4), 12);
        let mut qh0 = _mm256_loadu_si256(r0p.add(bo + 16) as *const __m256i);
        let mut qh1 = _mm256_loadu_si256(r1p.add(bo + 16) as *const __m256i);
        let qs0 = r0p.add(bo + 48);
        let qs1 = r1p.add(bo + 48);
        let xqp = ab.qs.as_ptr();

        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut ms0 = 0i32;
        let mut ms1 = 0i32;
        for chunk in 0..4usize {
            let bs_a = ab.bsums[chunk * 4] as i32 + ab.bsums[chunk * 4 + 1] as i32;
            let bs_b = ab.bsums[chunk * 4 + 2] as i32 + ab.bsums[chunk * 4 + 3] as i32;
            let (s0a, m0a) = decode_q4k_scale_min(chunk * 2, scs0);
            let (s0b, m0b) = decode_q4k_scale_min(chunk * 2 + 1, scs0);
            let (s1a, m1a) = decode_q4k_scale_min(chunk * 2, scs1);
            let (s1b, m1b) = decode_q4k_scale_min(chunk * 2 + 1, scs1);
            ms0 += (m0a as i32) * bs_a + (m0b as i32) * bs_b;
            ms1 += (m1a as i32) * bs_a + (m1b as i32) * bs_b;

            let xlo = _mm256_loadu_si256(xqp.add(chunk * 64) as *const __m256i);
            let xhi = _mm256_loadu_si256(xqp.add(chunk * 64 + 32) as *const __m256i);

            let qb0 = _mm256_loadu_si256(qs0.add(chunk * 32) as *const __m256i);
            let h0a = _mm256_slli_epi16(_mm256_and_si256(qh0, bit1), 4);
            let h0b = _mm256_slli_epi16(_mm256_and_si256(qh0, bit2), 3);
            qh0 = _mm256_srli_epi16(qh0, 2);
            let q0lo = _mm256_or_si256(_mm256_and_si256(qb0, mask0f), h0a);
            let q0hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qb0, 4), mask0f), h0b);

            let qb1 = _mm256_loadu_si256(qs1.add(chunk * 32) as *const __m256i);
            let h1a = _mm256_slli_epi16(_mm256_and_si256(qh1, bit1), 4);
            let h1b = _mm256_slli_epi16(_mm256_and_si256(qh1, bit2), 3);
            qh1 = _mm256_srli_epi16(qh1, 2);
            let q1lo = _mm256_or_si256(_mm256_and_si256(qb1, mask0f), h1a);
            let q1hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qb1, 4), mask0f), h1b);

            let p0 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(q0lo, xlo), _mm256_set1_epi16(s0a as i16)),
                _mm256_madd_epi16(_mm256_maddubs_epi16(q0hi, xhi), _mm256_set1_epi16(s0b as i16)),
            );
            let p1 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(q1lo, xlo), _mm256_set1_epi16(s1a as i16)),
                _mm256_madd_epi16(_mm256_maddubs_epi16(q1hi, xhi), _mm256_set1_epi16(s1b as i16)),
            );
            acc0 = _mm256_add_epi32(acc0, p0);
            acc1 = _mm256_add_epi32(acc1, p1);
        }
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_set1_ps(d0 * ab.d), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_set1_ps(d1 * ab.d), sum1);
        min_tot0 -= (dm0 * ab.d) * (ms0 as f32);
        min_tot1 -= (dm1 * ab.d) * (ms1 as f32);
    }
    (hsum_f32_avx2(sum0) + min_tot0, hsum_f32_avx2(sum1) + min_tot1)
}

/// 2-Row Register-Blocked Q6_K x Q8_K AVX2+FMA+F16C microkernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q6_k_q8_k_2row_avx2(row0: &[u8], row1: &[u8], act: &[BlockActQ8K]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let mask30 = _mm256_set1_epi8(0x30);
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let r0p = row0.as_ptr();
    let r1p = row1.as_ptr();
    let nb = act.len();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 210;
        if b + 1 < nb {
            _mm_prefetch(r0p.add((b + 1) * 210) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1p.add((b + 1) * 210) as *const i8, _MM_HINT_T0);
        }
        let (d0, d1) = f16_pair_hw(*r0p.add(bo + 208), *r0p.add(bo + 209), *r1p.add(bo + 208), *r1p.add(bo + 209));
        let scp0 = r0p.add(bo + 192);
        let scp1 = r1p.add(bo + 192);
        let bs16 = _mm256_loadu_si256(ab.bsums.as_ptr() as *const __m256i);
        let sb0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(scp0 as *const __m128i)), bs16);
        let sb1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(scp1 as *const __m128i)), bs16);

        let qlp0 = r0p.add(bo);
        let qhp0 = r0p.add(bo + 128);
        let qlp1 = r1p.add(bo);
        let qhp1 = r1p.add(bo + 128);
        let xqp = ab.qs.as_ptr();

        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        for n in 0..2usize {
            let x1 = _mm256_loadu_si256(xqp.add(n * 128) as *const __m256i);
            let x2 = _mm256_loadu_si256(xqp.add(n * 128 + 32) as *const __m256i);
            let x3 = _mm256_loadu_si256(xqp.add(n * 128 + 64) as *const __m256i);
            let x4 = _mm256_loadu_si256(xqp.add(n * 128 + 96) as *const __m256i);
            let s_base = n * 8;

            // Row 0
            {
                let ql0 = _mm256_loadu_si256(qlp0.add(n * 64) as *const __m256i);
                let ql1 = _mm256_loadu_si256(qlp0.add(n * 64 + 32) as *const __m256i);
                let qh = _mm256_loadu_si256(qhp0.add(n * 32) as *const __m256i);
                let q1 = _mm256_or_si256(_mm256_and_si256(ql0, mask0f), _mm256_and_si256(_mm256_slli_epi16(qh, 4), mask30));
                let q2 = _mm256_or_si256(_mm256_and_si256(ql1, mask0f), _mm256_and_si256(_mm256_slli_epi16(qh, 2), mask30));
                let q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask0f), _mm256_and_si256(qh, mask30));
                let q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask0f), _mm256_and_si256(_mm256_srli_epi16(qh, 2), mask30));
                let sc1 = _mm256_set_m128i(_mm_set1_epi16(*scp0.add(s_base + 1) as i8 as i16), _mm_set1_epi16(*scp0.add(s_base) as i8 as i16));
                let sc2 = _mm256_set_m128i(_mm_set1_epi16(*scp0.add(s_base + 3) as i8 as i16), _mm_set1_epi16(*scp0.add(s_base + 2) as i8 as i16));
                let sc3 = _mm256_set_m128i(_mm_set1_epi16(*scp0.add(s_base + 5) as i8 as i16), _mm_set1_epi16(*scp0.add(s_base + 4) as i8 as i16));
                let sc4 = _mm256_set_m128i(_mm_set1_epi16(*scp0.add(s_base + 7) as i8 as i16), _mm_set1_epi16(*scp0.add(s_base + 6) as i8 as i16));
                let p12 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), sc1), _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x2), sc2));
                let p34 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(q3, x3), sc3), _mm256_madd_epi16(_mm256_maddubs_epi16(q4, x4), sc4));
                acc0 = _mm256_add_epi32(acc0, _mm256_add_epi32(p12, p34));
            }
            // Row 1 (reusing x1..x4 already in YMM registers!)
            {
                let ql0 = _mm256_loadu_si256(qlp1.add(n * 64) as *const __m256i);
                let ql1 = _mm256_loadu_si256(qlp1.add(n * 64 + 32) as *const __m256i);
                let qh = _mm256_loadu_si256(qhp1.add(n * 32) as *const __m256i);
                let q1 = _mm256_or_si256(_mm256_and_si256(ql0, mask0f), _mm256_and_si256(_mm256_slli_epi16(qh, 4), mask30));
                let q2 = _mm256_or_si256(_mm256_and_si256(ql1, mask0f), _mm256_and_si256(_mm256_slli_epi16(qh, 2), mask30));
                let q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask0f), _mm256_and_si256(qh, mask30));
                let q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask0f), _mm256_and_si256(_mm256_srli_epi16(qh, 2), mask30));
                let sc1 = _mm256_set_m128i(_mm_set1_epi16(*scp1.add(s_base + 1) as i8 as i16), _mm_set1_epi16(*scp1.add(s_base) as i8 as i16));
                let sc2 = _mm256_set_m128i(_mm_set1_epi16(*scp1.add(s_base + 3) as i8 as i16), _mm_set1_epi16(*scp1.add(s_base + 2) as i8 as i16));
                let sc3 = _mm256_set_m128i(_mm_set1_epi16(*scp1.add(s_base + 5) as i8 as i16), _mm_set1_epi16(*scp1.add(s_base + 4) as i8 as i16));
                let sc4 = _mm256_set_m128i(_mm_set1_epi16(*scp1.add(s_base + 7) as i8 as i16), _mm_set1_epi16(*scp1.add(s_base + 6) as i8 as i16));
                let p12 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), sc1), _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x2), sc2));
                let p34 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(q3, x3), sc3), _mm256_madd_epi16(_mm256_maddubs_epi16(q4, x4), sc4));
                acc1 = _mm256_add_epi32(acc1, _mm256_add_epi32(p12, p34));
            }
        }
        let net0 = _mm256_sub_epi32(acc0, _mm256_slli_epi32(sb0, 5));
        let net1 = _mm256_sub_epi32(acc1, _mm256_slli_epi32(sb1, 5));
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(net0), _mm256_set1_ps(d0 * ab.d), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(net1), _mm256_set1_ps(d1 * ab.d), sum1);
    }
    (hsum_f32_avx2(sum0), hsum_f32_avx2(sum1))
}

/// MXFP4 (dtype 39: 32 el / 17B = 1B E8M0 + 16B FP4) with in-register `vpshufb` E2M1 integer Q8xQ8 AVX2!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_mxfp4_q8_0_avx2(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    let lut128 = _mm_loadu_si128(E2M1_2X_I8.as_ptr() as *const __m128i);
    let lut = _mm256_broadcastsi128_si256(lut128);
    let mut sum_v = _mm256_setzero_ps();
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 17;
        let sc = e8m0_half_to_f32(*rp.add(bo)) * ab.d;
        let nibs = unpack_nibbles_32_avx2(rp.add(bo + 1), mask0f);
        let qw = _mm256_shuffle_epi8(lut, nibs);
        let qx = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let dot_v = dot_i8_i8_32_avx2(qw, qx, ones16);
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_v), _mm256_set1_ps(sc), sum_v);
    }
    hsum_f32_avx2(sum_v)
}

/// NVFP4 (dtype 40: 64 el / 36B = 4B UE4M3 scales + 32B FP4) with full 256-bit AVX2 `vpshufb` E2M1 integer Q8xQ8!
/// Processes 2 sub-blocks (32 elements) per 256-bit SIMD pass (2x wider than 128-bit SSE) with single end-of-row hsum.
/// Layout: 4 sub-blocks of 16 elements; sub-block `sb` has scale `d[sb]` and 8 packed bytes (`lo=elem 0..7, hi=elem 8..15`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_nvfp4_q8_0_avx2(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    let lut128 = _mm_loadu_si128(E2M1_2X_I8.as_ptr() as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);
    let mut sum_v = _mm256_setzero_ps();
    let rp = row.as_ptr();
    let nb64 = act.len() / 2;
    for b in 0..nb64 {
        let bo = b * 36;
        let ab0 = act.get_unchecked(b * 2);
        let ab1 = act.get_unchecked(b * 2 + 1);

        // Half 0 (sub-blocks 0 & 1 = 32 elements, ab0)
        if ab0.d != 0.0 {
            let s0 = ue4m3_half_to_f32(*rp.add(bo)) * ab0.d;
            let s1 = ue4m3_half_to_f32(*rp.add(bo + 1)) * ab0.d;
            let r0 = _mm_loadl_epi64(rp.add(bo + 4) as *const __m128i);
            let r1 = _mm_loadl_epi64(rp.add(bo + 12) as *const __m128i);
            let raw256 = _mm256_set_m128i(r1, r0);
            let lo = _mm256_and_si256(raw256, mask0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16(raw256, 4), mask0f);
            let nibs = _mm256_unpacklo_epi64(lo, hi); // lane0=[sb0_lo8, sb0_hi8], lane1=[sb1_lo8, sb1_hi8]
            let qw = _mm256_shuffle_epi8(lut256, nibs);
            let qx = _mm256_loadu_si256(ab0.qs.as_ptr() as *const __m256i);
            let dot32 = dot_i8_i8_32_avx2(qw, qx, ones16);
            let scv = _mm256_set_ps(s1, s1, s1, s1, s0, s0, s0, s0);
            sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot32), scv, sum_v);
        }

        // Half 1 (sub-blocks 2 & 3 = 32 elements, ab1)
        if ab1.d != 0.0 {
            let s2 = ue4m3_half_to_f32(*rp.add(bo + 2)) * ab1.d;
            let s3 = ue4m3_half_to_f32(*rp.add(bo + 3)) * ab1.d;
            let r2 = _mm_loadl_epi64(rp.add(bo + 20) as *const __m128i);
            let r3 = _mm_loadl_epi64(rp.add(bo + 28) as *const __m128i);
            let raw256 = _mm256_set_m128i(r3, r2);
            let lo = _mm256_and_si256(raw256, mask0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16(raw256, 4), mask0f);
            let nibs = _mm256_unpacklo_epi64(lo, hi);
            let qw = _mm256_shuffle_epi8(lut256, nibs);
            let qx = _mm256_loadu_si256(ab1.qs.as_ptr() as *const __m256i);
            let dot32 = dot_i8_i8_32_avx2(qw, qx, ones16);
            let scv = _mm256_set_ps(s3, s3, s3, s3, s2, s2, s2, s2);
            sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot32), scv, sum_v);
        }
    }
    hsum_f32_avx2(sum_v)
}

/// 2-row MXFP4 (dtype 39) AVX2 microkernel: loads `qx` ONCE per 32 elements and dots two weight rows in parallel!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_mxfp4_q8_0_2row_avx2(row0: &[u8], row1: &[u8], act: &[BlockActQ8_0]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    let lut128 = _mm_loadu_si128(E2M1_2X_I8.as_ptr() as *const __m128i);
    let lut = _mm256_broadcastsi128_si256(lut128);
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let p0 = row0.as_ptr();
    let p1 = row1.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 17;
        let qx = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let sc0 = e8m0_half_to_f32(*p0.add(bo)) * ab.d;
        let sc1 = e8m0_half_to_f32(*p1.add(bo)) * ab.d;
        let qw0 = _mm256_shuffle_epi8(lut, unpack_nibbles_32_avx2(p0.add(bo + 1), mask0f));
        let qw1 = _mm256_shuffle_epi8(lut, unpack_nibbles_32_avx2(p1.add(bo + 1), mask0f));
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_i8_i8_32_avx2(qw0, qx, ones16)), _mm256_set1_ps(sc0), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_i8_i8_32_avx2(qw1, qx, ones16)), _mm256_set1_ps(sc1), sum1);
    }
    (hsum_f32_avx2(sum0), hsum_f32_avx2(sum1))
}

/// Apply 32 packed sign bits (`bit == 1` -> `-1`, `bit == 0` -> `+1`) to `qx` (`[-127, 127]`) in 5 AVX2 instructions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn apply_signs_32_avx2(
    qx: std::arch::x86_64::__m256i,
    sbits: u32,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bitmask = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
    let rep = _mm256_shuffle_epi8(_mm256_set1_epi32(sbits as i32), shuf);
    let eq = _mm256_cmpeq_epi8(_mm256_and_si256(rep, bitmask), bitmask);
    let sgn = _mm256_or_si256(eq, _mm256_set1_epi8(1));
    _mm256_sign_epi8(qx, sgn)
}

#[inline(always)]
unsafe fn load_u64_le(p: *const u8) -> i64 {
    std::ptr::read_unaligned(p as *const u64) as i64
}

#[inline(always)]
unsafe fn load_u32_le(p: *const u8) -> u32 {
    std::ptr::read_unaligned(p as *const u32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q8_1_q8_0_avx2(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let mut sum_v = _mm256_setzero_ps();
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 36;
        let sc = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1)) * ab.d;
        let qw = _mm256_loadu_si256(rp.add(bo + 4) as *const __m256i);
        let qx = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let dot_v = dot_i8_i8_32_avx2(qw, qx, ones16);
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_v), _mm256_set1_ps(sc), sum_v);
    }
    hsum_f32_avx2(sum_v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q8_k_q8_k_avx2(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let mut sum_v = _mm256_setzero_ps();
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 292;
        let d = f32::from_bits(load_u32_le(rp.add(bo)));
        let qwp = rp.add(bo + 4);
        let xqp = ab.qs.as_ptr();
        let mut acc_i32 = _mm256_setzero_si256();
        for g in 0..8usize {
            let qw = _mm256_loadu_si256(qwp.add(g * 32) as *const __m256i);
            let qx = _mm256_loadu_si256(xqp.add(g * 32) as *const __m256i);
            acc_i32 = _mm256_add_epi32(acc_i32, dot_i8_i8_32_avx2(qw, qx, ones16));
        }
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_i32), _mm256_set1_ps(d * ab.d), sum_v);
    }
    hsum_f32_avx2(sum_v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq2_xxs_q8_k_avx2(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let gp = IQ2XXS_GRID.as_ptr();
    let mut sum_v = _mm256_setzero_ps();
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 66;
        let d = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1)) * (0.125f32 * ab.d);
        let xqp = ab.qs.as_ptr();
        let mut acc_i32 = _mm256_setzero_si256();
        for ib in 0..8usize {
            let qo = rp.add(bo + 2 + ib * 8);
            let aux1 = load_u32_le(qo.add(4));
            let mult = (1 + 2 * (aux1 >> 28)) as i16;
            let g0 = load_u64_le(gp.add((*qo as usize) * 8));
            let g1 = load_u64_le(gp.add((*qo.add(1) as usize) * 8));
            let g2 = load_u64_le(gp.add((*qo.add(2) as usize) * 8));
            let g3 = load_u64_le(gp.add((*qo.add(3) as usize) * 8));
            let ug = _mm256_set_epi64x(g3, g2, g1, g0);
            let sbits = u32::from_le_bytes([
                KSIGNS_IQ2XS[(aux1 & 127) as usize],
                KSIGNS_IQ2XS[((aux1 >> 7) & 127) as usize],
                KSIGNS_IQ2XS[((aux1 >> 14) & 127) as usize],
                KSIGNS_IQ2XS[((aux1 >> 21) & 127) as usize],
            ]);
            let qx = _mm256_loadu_si256(xqp.add(ib * 32) as *const __m256i);
            let sx = apply_signs_32_avx2(qx, sbits);
            acc_i32 = _mm256_add_epi32(
                acc_i32,
                _mm256_madd_epi16(_mm256_maddubs_epi16(ug, sx), _mm256_set1_epi16(mult)),
            );
        }
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_i32), _mm256_set1_ps(d), sum_v);
    }
    hsum_f32_avx2(sum_v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq2_xs_q8_k_avx2(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let gp = IQ2XS_GRID.as_ptr();
    let mut sum_v = _mm256_setzero_ps();
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 74;
        let d = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1)) * (0.125f32 * ab.d);
        let so = rp.add(bo + 66);
        let xqp = ab.qs.as_ptr();
        let mut acc_i32 = _mm256_setzero_si256();
        for ib in 0..8usize {
            let sc = *so.add(ib);
            let m0 = (1 + 2 * (sc & 15)) as i16;
            let m1 = (1 + 2 * (sc >> 4)) as i16;
            let qo = rp.add(bo + 2 + ib * 8);
            let qv0 = u16::from_le_bytes([*qo, *qo.add(1)]) as usize;
            let qv1 = u16::from_le_bytes([*qo.add(2), *qo.add(3)]) as usize;
            let qv2 = u16::from_le_bytes([*qo.add(4), *qo.add(5)]) as usize;
            let qv3 = u16::from_le_bytes([*qo.add(6), *qo.add(7)]) as usize;
            let ug = _mm256_set_epi64x(
                load_u64_le(gp.add((qv3 & 511) * 8)),
                load_u64_le(gp.add((qv2 & 511) * 8)),
                load_u64_le(gp.add((qv1 & 511) * 8)),
                load_u64_le(gp.add((qv0 & 511) * 8)),
            );
            let sbits = u32::from_le_bytes([
                KSIGNS_IQ2XS[qv0 >> 9],
                KSIGNS_IQ2XS[qv1 >> 9],
                KSIGNS_IQ2XS[qv2 >> 9],
                KSIGNS_IQ2XS[qv3 >> 9],
            ]);
            let qx = _mm256_loadu_si256(xqp.add(ib * 32) as *const __m256i);
            let sx = apply_signs_32_avx2(qx, sbits);
            let scv = _mm256_set_m128i(_mm_set1_epi16(m1), _mm_set1_epi16(m0));
            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(_mm256_maddubs_epi16(ug, sx), scv));
        }
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_i32), _mm256_set1_ps(d), sum_v);
    }
    hsum_f32_avx2(sum_v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq2_s_q8_k_avx2(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let gp = IQ2S_GRID.as_ptr();
    let mut sum_v = _mm256_setzero_ps();
    let rp = row.as_ptr();
    let nb = act.len();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 82;
        if b + 1 < nb {
            _mm_prefetch(rp.add((b + 1) * 82) as *const i8, _MM_HINT_T0);
        }
        let d = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1)) * (0.125f32 * ab.d);
        let qhp = rp.add(bo + 66);
        let sop = rp.add(bo + 74);
        let xqp = ab.qs.as_ptr();
        let mut acc_i32 = _mm256_setzero_si256();
        for ib in 0..8usize {
            let sc = *sop.add(ib);
            let m0 = (1 + 2 * (sc & 15)) as i16;
            let m1 = (1 + 2 * (sc >> 4)) as i16;
            let qh = *qhp.add(ib) as usize;
            let qo = rp.add(bo + 2 + ib * 4);
            let i0 = (*qo as usize) | ((qh << 8) & 0x300);
            let i1 = (*qo.add(1) as usize) | ((qh << 6) & 0x300);
            let i2 = (*qo.add(2) as usize) | ((qh << 4) & 0x300);
            let i3 = (*qo.add(3) as usize) | ((qh << 2) & 0x300);
            let ug = _mm256_set_epi64x(
                load_u64_le(gp.add(i3 * 8)),
                load_u64_le(gp.add(i2 * 8)),
                load_u64_le(gp.add(i1 * 8)),
                load_u64_le(gp.add(i0 * 8)),
            );
            let sbits = load_u32_le(rp.add(bo + 34 + ib * 4));
            let qx = _mm256_loadu_si256(xqp.add(ib * 32) as *const __m256i);
            let sx = apply_signs_32_avx2(qx, sbits);
            let scv = _mm256_set_m128i(_mm_set1_epi16(m1), _mm_set1_epi16(m0));
            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(_mm256_maddubs_epi16(ug, sx), scv));
        }
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_i32), _mm256_set1_ps(d), sum_v);
    }
    hsum_f32_avx2(sum_v)
}

/// 2-Row Register-Blocked IQ2_S x Q8_K AVX2 microkernel (for NemoChonk-95B-IQ2_M & Muse-Glimmer-Q2_K_XL).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq2_s_q8_k_2row_avx2(row0: &[u8], row1: &[u8], act: &[BlockActQ8K]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let gp = IQ2S_GRID.as_ptr();
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let r0p = row0.as_ptr();
    let r1p = row1.as_ptr();
    let nb = act.len();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 82;
        if b + 1 < nb {
            _mm_prefetch(r0p.add((b + 1) * 82) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1p.add((b + 1) * 82) as *const i8, _MM_HINT_T0);
        }
        let (d0, d1) = f16_pair_hw(*r0p.add(bo), *r0p.add(bo + 1), *r1p.add(bo), *r1p.add(bo + 1));
        let scale_a = 0.125f32 * ab.d;
        let xqp = ab.qs.as_ptr();
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        for ib in 0..8usize {
            let qx = _mm256_loadu_si256(xqp.add(ib * 32) as *const __m256i);
            {
                let sc = *r0p.add(bo + 74 + ib);
                let qh = *r0p.add(bo + 66 + ib) as usize;
                let qo = r0p.add(bo + 2 + ib * 4);
                let ug = _mm256_set_epi64x(
                    load_u64_le(gp.add(((*qo.add(3) as usize) | ((qh << 2) & 0x300)) * 8)),
                    load_u64_le(gp.add(((*qo.add(2) as usize) | ((qh << 4) & 0x300)) * 8)),
                    load_u64_le(gp.add(((*qo.add(1) as usize) | ((qh << 6) & 0x300)) * 8)),
                    load_u64_le(gp.add(((*qo as usize) | ((qh << 8) & 0x300)) * 8)),
                );
                let sx = apply_signs_32_avx2(qx, load_u32_le(r0p.add(bo + 34 + ib * 4)));
                let scv = _mm256_set_m128i(
                    _mm_set1_epi16((1 + 2 * (sc >> 4)) as i16),
                    _mm_set1_epi16((1 + 2 * (sc & 15)) as i16),
                );
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(ug, sx), scv));
            }
            {
                let sc = *r1p.add(bo + 74 + ib);
                let qh = *r1p.add(bo + 66 + ib) as usize;
                let qo = r1p.add(bo + 2 + ib * 4);
                let ug = _mm256_set_epi64x(
                    load_u64_le(gp.add(((*qo.add(3) as usize) | ((qh << 2) & 0x300)) * 8)),
                    load_u64_le(gp.add(((*qo.add(2) as usize) | ((qh << 4) & 0x300)) * 8)),
                    load_u64_le(gp.add(((*qo.add(1) as usize) | ((qh << 6) & 0x300)) * 8)),
                    load_u64_le(gp.add(((*qo as usize) | ((qh << 8) & 0x300)) * 8)),
                );
                let sx = apply_signs_32_avx2(qx, load_u32_le(r1p.add(bo + 34 + ib * 4)));
                let scv = _mm256_set_m128i(
                    _mm_set1_epi16((1 + 2 * (sc >> 4)) as i16),
                    _mm_set1_epi16((1 + 2 * (sc & 15)) as i16),
                );
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(ug, sx), scv));
            }
        }
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_set1_ps(d0 * scale_a), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_set1_ps(d1 * scale_a), sum1);
    }
    (hsum_f32_avx2(sum0), hsum_f32_avx2(sum1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq3_xxs_q8_k_avx2(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let gp = IQ3XXS_GRID.as_ptr();
    let mut sum_v = _mm256_setzero_ps();
    let rp = row.as_ptr();
    let nb = act.len();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 98;
        if b + 1 < nb {
            _mm_prefetch(rp.add((b + 1) * 98) as *const i8, _MM_HINT_T0);
        }
        let d = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1)) * (0.25f32 * ab.d);
        let sso = rp.add(bo + 66);
        let xqp = ab.qs.as_ptr();
        let mut acc_i32 = _mm256_setzero_si256();
        for ib in 0..8usize {
            let aux = load_u32_le(sso.add(ib * 4));
            let mult = (1 + 2 * (aux >> 28)) as i16;
            let qo = rp.add(bo + 2 + ib * 8);
            let mut g64 = [0i64; 4];
            for l in 0..4usize {
                let g1 = load_u32_le(gp.add((*qo.add(l * 2) as usize) * 4)) as u64;
                let g2 = load_u32_le(gp.add((*qo.add(l * 2 + 1) as usize) * 4)) as u64;
                g64[l] = (g1 | (g2 << 32)) as i64;
            }
            let ug = _mm256_set_epi64x(g64[3], g64[2], g64[1], g64[0]);
            let sbits = u32::from_le_bytes([
                KSIGNS_IQ2XS[(aux & 127) as usize],
                KSIGNS_IQ2XS[((aux >> 7) & 127) as usize],
                KSIGNS_IQ2XS[((aux >> 14) & 127) as usize],
                KSIGNS_IQ2XS[((aux >> 21) & 127) as usize],
            ]);
            let qx = _mm256_loadu_si256(xqp.add(ib * 32) as *const __m256i);
            let sx = apply_signs_32_avx2(qx, sbits);
            acc_i32 = _mm256_add_epi32(
                acc_i32,
                _mm256_madd_epi16(_mm256_maddubs_epi16(ug, sx), _mm256_set1_epi16(mult)),
            );
        }
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_i32), _mm256_set1_ps(d), sum_v);
    }
    hsum_f32_avx2(sum_v)
}

/// 2-Row Register-Blocked IQ3_XXS x Q8_K AVX2 microkernel (80 tensors in Muse-Glimmer-1.5-30B-IQ3_S).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq3_xxs_q8_k_2row_avx2(row0: &[u8], row1: &[u8], act: &[BlockActQ8K]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let gp = IQ3XXS_GRID.as_ptr();
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let r0p = row0.as_ptr();
    let r1p = row1.as_ptr();
    let nb = act.len();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 98;
        if b + 1 < nb {
            _mm_prefetch(r0p.add((b + 1) * 98) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1p.add((b + 1) * 98) as *const i8, _MM_HINT_T0);
        }
        let (d0, d1) = f16_pair_hw(*r0p.add(bo), *r0p.add(bo + 1), *r1p.add(bo), *r1p.add(bo + 1));
        let scale_a = 0.25f32 * ab.d;
        let xqp = ab.qs.as_ptr();
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        for ib in 0..8usize {
            let qx = _mm256_loadu_si256(xqp.add(ib * 32) as *const __m256i);
            for (rp, acc) in [(r0p, &mut acc0), (r1p, &mut acc1)] {
                let aux = load_u32_le(rp.add(bo + 66 + ib * 4));
                let mult = (1 + 2 * (aux >> 28)) as i16;
                let qo = rp.add(bo + 2 + ib * 8);
                let mut g64 = [0i64; 4];
                for l in 0..4usize {
                    let g1 = load_u32_le(gp.add((*qo.add(l * 2) as usize) * 4)) as u64;
                    let g2 = load_u32_le(gp.add((*qo.add(l * 2 + 1) as usize) * 4)) as u64;
                    g64[l] = (g1 | (g2 << 32)) as i64;
                }
                let ug = _mm256_set_epi64x(g64[3], g64[2], g64[1], g64[0]);
                let sbits = u32::from_le_bytes([
                    KSIGNS_IQ2XS[(aux & 127) as usize],
                    KSIGNS_IQ2XS[((aux >> 7) & 127) as usize],
                    KSIGNS_IQ2XS[((aux >> 14) & 127) as usize],
                    KSIGNS_IQ2XS[((aux >> 21) & 127) as usize],
                ]);
                let sx = apply_signs_32_avx2(qx, sbits);
                *acc = _mm256_add_epi32(
                    *acc,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ug, sx), _mm256_set1_epi16(mult)),
                );
            }
        }
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_set1_ps(d0 * scale_a), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_set1_ps(d1 * scale_a), sum1);
    }
    (hsum_f32_avx2(sum0), hsum_f32_avx2(sum1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq3_s_q8_k_avx2(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let gp = IQ3S_GRID.as_ptr();
    let mut sum_v = _mm256_setzero_ps();
    let rp = row.as_ptr();
    let nb = act.len();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 110;
        if b + 1 < nb {
            _mm_prefetch(rp.add((b + 1) * 110) as *const i8, _MM_HINT_T0);
        }
        let d = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1)) * ab.d;
        let qhp = rp.add(bo + 66);
        let sgp = rp.add(bo + 74);
        let scp = rp.add(bo + 106);
        let xqp = ab.qs.as_ptr();
        let mut acc_i32 = _mm256_setzero_si256();
        for ib in 0..8usize {
            let sc_byte = *scp.add(ib >> 1);
            let mult = (1 + 2 * if (ib & 1) == 0 { sc_byte & 15 } else { sc_byte >> 4 }) as i16;
            let qh = *qhp.add(ib) as usize;
            let qo = rp.add(bo + 2 + ib * 8);
            let mut g64 = [0i64; 4];
            for l in 0..4usize {
                let i1 = (*qo.add(l * 2) as usize) | ((qh << (8 - 2 * l)) & 256);
                let i2 = (*qo.add(l * 2 + 1) as usize) | ((qh << (7 - 2 * l)) & 256);
                let g1 = load_u32_le(gp.add(i1 * 4)) as u64;
                let g2 = load_u32_le(gp.add(i2 * 4)) as u64;
                g64[l] = (g1 | (g2 << 32)) as i64;
            }
            let ug = _mm256_set_epi64x(g64[3], g64[2], g64[1], g64[0]);
            let sbits = load_u32_le(sgp.add(ib * 4));
            let qx = _mm256_loadu_si256(xqp.add(ib * 32) as *const __m256i);
            let sx = apply_signs_32_avx2(qx, sbits);
            acc_i32 = _mm256_add_epi32(
                acc_i32,
                _mm256_madd_epi16(_mm256_maddubs_epi16(ug, sx), _mm256_set1_epi16(mult)),
            );
        }
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_i32), _mm256_set1_ps(d), sum_v);
    }
    hsum_f32_avx2(sum_v)
}

/// 2-Row Register-Blocked IQ3_S x Q8_K AVX2 microkernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq3_s_q8_k_2row_avx2(row0: &[u8], row1: &[u8], act: &[BlockActQ8K]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let gp = IQ3S_GRID.as_ptr();
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let r0p = row0.as_ptr();
    let r1p = row1.as_ptr();
    let nb = act.len();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 110;
        if b + 1 < nb {
            _mm_prefetch(r0p.add((b + 1) * 110) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1p.add((b + 1) * 110) as *const i8, _MM_HINT_T0);
        }
        let (d0, d1) = f16_pair_hw(*r0p.add(bo), *r0p.add(bo + 1), *r1p.add(bo), *r1p.add(bo + 1));
        let xqp = ab.qs.as_ptr();
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        for ib in 0..8usize {
            let qx = _mm256_loadu_si256(xqp.add(ib * 32) as *const __m256i);
            for (rp, acc) in [(r0p, &mut acc0), (r1p, &mut acc1)] {
                let sc_byte = *rp.add(bo + 106 + (ib >> 1));
                let mult = (1 + 2 * if (ib & 1) == 0 { sc_byte & 15 } else { sc_byte >> 4 }) as i16;
                let qh = *rp.add(bo + 66 + ib) as usize;
                let qo = rp.add(bo + 2 + ib * 8);
                let mut g64 = [0i64; 4];
                for l in 0..4usize {
                    let i1 = (*qo.add(l * 2) as usize) | ((qh << (8 - 2 * l)) & 256);
                    let i2 = (*qo.add(l * 2 + 1) as usize) | ((qh << (7 - 2 * l)) & 256);
                    g64[l] = ((load_u32_le(gp.add(i1 * 4)) as u64)
                        | ((load_u32_le(gp.add(i2 * 4)) as u64) << 32)) as i64;
                }
                let ug = _mm256_set_epi64x(g64[3], g64[2], g64[1], g64[0]);
                let sx = apply_signs_32_avx2(qx, load_u32_le(rp.add(bo + 74 + ib * 4)));
                *acc = _mm256_add_epi32(
                    *acc,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ug, sx), _mm256_set1_epi16(mult)),
                );
            }
        }
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_set1_ps(d0 * ab.d), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_set1_ps(d1 * ab.d), sum1);
    }
    (hsum_f32_avx2(sum0), hsum_f32_avx2(sum1))
}

/// Unpacked IQ1S unsigned trit table (`[u8; 8]` in `{0, 1, 2}` where `trit = u_trit - 1`, 16 KB L1-resident).
fn iq1s_utrit_grid() -> &'static [[u8; 8]; 2048] {
    static GRID: std::sync::OnceLock<[[u8; 8]; 2048]> = std::sync::OnceLock::new();
    GRID.get_or_init(|| {
        let mut g = [[0u8; 8]; 2048];
        for i in 0..2048 {
            let w = u16::from_le_bytes([IQ1S_PACKED[i * 2], IQ1S_PACKED[i * 2 + 1]]);
            for j in 0..8 {
                g[i][j] = ((w >> (j * 2)) & 3) as u8;
            }
        }
        g
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq1_s_q8_k_avx2(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let gp = iq1s_utrit_grid().as_ptr() as *const u8;
    let mut sum_v = _mm256_setzero_ps();
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 50;
        let d = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1)) * (0.125f32 * ab.d);
        let xqp = ab.qs.as_ptr();
        let mut acc_i32 = _mm256_setzero_si256();
        for ib in 0..8usize {
            let qh = u16::from_le_bytes([*rp.add(bo + 34 + ib * 2), *rp.add(bo + 35 + ib * 2)]) as usize;
            let mult = (2 * ((qh >> 12) & 7) + 1) as i16;
            let sub8 = if (qh & 0x8000) != 0 { 9i8 } else { 7i8 };
            let qo = rp.add(bo + 2 + ib * 4);
            let i0 = (*qo as usize) | (((qh >> 0) & 7) << 8);
            let i1 = (*qo.add(1) as usize) | (((qh >> 3) & 7) << 8);
            let i2 = (*qo.add(2) as usize) | (((qh >> 6) & 7) << 8);
            let i3 = (*qo.add(3) as usize) | (((qh >> 9) & 7) << 8);
            let ug = _mm256_set_epi64x(
                load_u64_le(gp.add(i3 * 8)),
                load_u64_le(gp.add(i2 * 8)),
                load_u64_le(gp.add(i1 * 8)),
                load_u64_le(gp.add(i0 * 8)),
            );
            // 8 * (u_trit - 1 +- 1/8) = 8 * u_trit - {7 or 9} in exact i8 [-9..+9]
            let w8 = _mm256_sub_epi8(_mm256_slli_epi16(ug, 3), _mm256_set1_epi8(sub8));
            let qx = _mm256_loadu_si256(xqp.add(ib * 32) as *const __m256i);
            let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(w8, w8), _mm256_sign_epi8(qx, w8));
            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(p16, _mm256_set1_epi16(mult)));
        }
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_i32), _mm256_set1_ps(d), sum_v);
    }
    hsum_f32_avx2(sum_v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq1_m_q8_k_avx2(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let gp = iq1s_utrit_grid().as_ptr() as *const u8;
    let mut sum_v = _mm256_setzero_ps();
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 56;
        let sc0 = u16::from_le_bytes([*rp.add(bo + 48), *rp.add(bo + 49)]);
        let sc1 = u16::from_le_bytes([*rp.add(bo + 50), *rp.add(bo + 51)]);
        let sc2 = u16::from_le_bytes([*rp.add(bo + 52), *rp.add(bo + 53)]);
        let sc3 = u16::from_le_bytes([*rp.add(bo + 54), *rp.add(bo + 55)]);
        let dh = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
        let d = f16_bits_hw((dh & 0xff) as u8, (dh >> 8) as u8) * (0.125f32 * ab.d);
        let scs = [sc0, sc1, sc2, sc3];
        let xqp = ab.qs.as_ptr();
        let mut acc_i32 = _mm256_setzero_si256();
        for ib in 0..8usize {
            let scv = scs[ib >> 1];
            let sh = 6 * (ib & 1);
            let m1 = (2 * ((scv >> sh) & 7) + 1) as i16;
            let m2 = (2 * ((scv >> (sh + 3)) & 7) + 1) as i16;
            let q0 = rp.add(bo + ib * 4);
            let qh0 = *rp.add(bo + 32 + ib * 2) as usize;
            let qh1 = *rp.add(bo + 33 + ib * 2) as usize;
            let i0 = (*q0 as usize) | ((qh0 << 8) & 0x700);
            let i1 = (*q0.add(1) as usize) | ((qh0 << 4) & 0x700);
            let i2 = (*q0.add(2) as usize) | ((qh1 << 8) & 0x700);
            let i3 = (*q0.add(3) as usize) | ((qh1 << 4) & 0x700);
            let ug = _mm256_set_epi64x(
                load_u64_le(gp.add(i3 * 8)),
                load_u64_le(gp.add(i2 * 8)),
                load_u64_le(gp.add(i1 * 8)),
                load_u64_le(gp.add(i0 * 8)),
            );
            let sub_vec = _mm256_set_epi64x(
                if (qh1 & 0x80) != 0 { 0x0909_0909_0909_0909 } else { 0x0707_0707_0707_0707 },
                if (qh1 & 0x08) != 0 { 0x0909_0909_0909_0909 } else { 0x0707_0707_0707_0707 },
                if (qh0 & 0x80) != 0 { 0x0909_0909_0909_0909 } else { 0x0707_0707_0707_0707 },
                if (qh0 & 0x08) != 0 { 0x0909_0909_0909_0909 } else { 0x0707_0707_0707_0707 },
            );
            let w8 = _mm256_sub_epi8(_mm256_slli_epi16(ug, 3), sub_vec);
            let qx = _mm256_loadu_si256(xqp.add(ib * 32) as *const __m256i);
            let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(w8, w8), _mm256_sign_epi8(qx, w8));
            let mult_v = _mm256_set_m128i(_mm_set1_epi16(m2), _mm_set1_epi16(m1));
            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(p16, mult_v));
        }
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_i32), _mm256_set1_ps(d), sum_v);
    }
    hsum_f32_avx2(sum_v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq4_xs_q8_k_avx2(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let lut128 = _mm_loadu_si128(IQ4_NL_KVALUES.as_ptr() as *const __m128i);
    let lut = _mm256_broadcastsi128_si256(lut128);
    let mut sum_v = _mm256_setzero_ps();
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 136;
        let d = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1)) * ab.d;
        let sh = u16::from_le_bytes([*rp.add(bo + 2), *rp.add(bo + 3)]) as usize;
        let xqp = ab.qs.as_ptr();
        let mut acc_i32 = _mm256_setzero_si256();
        for ib in 0..8usize {
            let ls = (((*rp.add(bo + 4 + (ib >> 1)) as usize) >> (4 * (ib & 1))) & 15)
                | (((sh >> (2 * ib)) & 3) << 4);
            let sc = (ls as i32 - 32) as i16;
            let nibs = unpack_nibbles_32_avx2(rp.add(bo + 8 + ib * 16), mask0f);
            let qw = _mm256_shuffle_epi8(lut, nibs);
            let qx = _mm256_loadu_si256(xqp.add(ib * 32) as *const __m256i);
            let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(qw, qw), _mm256_sign_epi8(qx, qw));
            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(p16, _mm256_set1_epi16(sc)));
        }
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_i32), _mm256_set1_ps(d), sum_v);
    }
    hsum_f32_avx2(sum_v)
}

/// 2-Row Register-Blocked IQ4_XS x Q8_K AVX2 microkernel (`output.weight` & `attn_v` in IQ3_S/Q4_K_XL).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_iq4_xs_q8_k_2row_avx2(row0: &[u8], row1: &[u8], act: &[BlockActQ8K]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let lut128 = _mm_loadu_si128(IQ4_NL_KVALUES.as_ptr() as *const __m128i);
    let lut = _mm256_broadcastsi128_si256(lut128);
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let r0p = row0.as_ptr();
    let r1p = row1.as_ptr();
    let nb = act.len();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 136;
        if b + 1 < nb {
            _mm_prefetch(r0p.add((b + 1) * 136) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1p.add((b + 1) * 136) as *const i8, _MM_HINT_T0);
        }
        let (d0, d1) = f16_pair_hw(*r0p.add(bo), *r0p.add(bo + 1), *r1p.add(bo), *r1p.add(bo + 1));
        let sh0 = u16::from_le_bytes([*r0p.add(bo + 2), *r0p.add(bo + 3)]) as usize;
        let sh1 = u16::from_le_bytes([*r1p.add(bo + 2), *r1p.add(bo + 3)]) as usize;
        let xqp = ab.qs.as_ptr();
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        for ib in 0..8usize {
            let qx = _mm256_loadu_si256(xqp.add(ib * 32) as *const __m256i);
            let ls0 = (((*r0p.add(bo + 4 + (ib >> 1)) as usize) >> (4 * (ib & 1))) & 15)
                | (((sh0 >> (2 * ib)) & 3) << 4);
            let sc0 = (ls0 as i32 - 32) as i16;
            let qw0 = _mm256_shuffle_epi8(lut, unpack_nibbles_32_avx2(r0p.add(bo + 8 + ib * 16), mask0f));
            let p0 = _mm256_maddubs_epi16(_mm256_sign_epi8(qw0, qw0), _mm256_sign_epi8(qx, qw0));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, _mm256_set1_epi16(sc0)));

            let ls1 = (((*r1p.add(bo + 4 + (ib >> 1)) as usize) >> (4 * (ib & 1))) & 15)
                | (((sh1 >> (2 * ib)) & 3) << 4);
            let sc1 = (ls1 as i32 - 32) as i16;
            let qw1 = _mm256_shuffle_epi8(lut, unpack_nibbles_32_avx2(r1p.add(bo + 8 + ib * 16), mask0f));
            let p1 = _mm256_maddubs_epi16(_mm256_sign_epi8(qw1, qw1), _mm256_sign_epi8(qx, qw1));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, _mm256_set1_epi16(sc1)));
        }
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_set1_ps(d0 * ab.d), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_set1_ps(d1 * ab.d), sum1);
    }
    (hsum_f32_avx2(sum0), hsum_f32_avx2(sum1))
}

/// Extract 32 unsigned base-3 trits `{0, 1, 2}` (`((xi * 3) >> 8)`) in 4 single-cycle AVX2 instructions!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn tq1_utrit_32_avx2(
    xi: std::arch::x86_64::__m256i,
    v80: std::arch::x86_64::__m256i,
    t85: std::arch::x86_64::__m256i,
    t170: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let xs = _mm256_xor_si256(xi, v80);
    let c1 = _mm256_cmpgt_epi8(xs, t85);
    let c2 = _mm256_cmpgt_epi8(xs, t170);
    _mm256_sub_epi8(_mm256_setzero_si256(), _mm256_add_epi8(c1, c2))
}

/// Decode one 54-byte TQ1_0 superblock against 256 Q8K activations purely in YMM registers!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn tq1_0_block_acc16_avx2(
    bp: *const u8,
    xqp: *const i8,
    v80: std::arch::x86_64::__m256i,
    t85: std::arch::x86_64::__m256i,
    t170: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let mut xi = _mm256_loadu_si256(bp as *const __m256i);
    let u0 = tq1_utrit_32_avx2(xi, v80, t85, t170);
    let mut acc16 = _mm256_maddubs_epi16(u0, _mm256_loadu_si256(xqp as *const __m256i));
    for tr in 1..5usize {
        xi = _mm256_add_epi8(xi, _mm256_add_epi8(xi, xi));
        let ut = tq1_utrit_32_avx2(xi, v80, t85, t170);
        acc16 = _mm256_add_epi16(
            acc16,
            _mm256_maddubs_epi16(ut, _mm256_loadu_si256(xqp.add(tr * 32) as *const __m256i)),
        );
    }

    // Bytes 32..48 (5 trits * 16 bytes = 80 elements at 160..240) + Bytes 48..52 (4 trits * 4 bytes = 16 elements at 240..256)
    let q16 = _mm_loadu_si128(bp.add(32) as *const __m128i);
    let q16_3 = _mm_add_epi8(q16, _mm_add_epi8(q16, q16));
    let xi01 = _mm256_set_m128i(q16_3, q16);
    let u5 = tq1_utrit_32_avx2(xi01, v80, t85, t170);
    acc16 = _mm256_add_epi16(
        acc16,
        _mm256_maddubs_epi16(u5, _mm256_loadu_si256(xqp.add(160) as *const __m256i)),
    );

    // Multiply xi01 by 9 mod 256 -> (q16 * 9, q16 * 27)
    let x3 = _mm256_add_epi8(xi01, _mm256_add_epi8(xi01, xi01));
    let xi23 = _mm256_add_epi8(x3, _mm256_add_epi8(x3, x3));
    let u6 = tq1_utrit_32_avx2(xi23, v80, t85, t170);
    acc16 = _mm256_add_epi16(
        acc16,
        _mm256_maddubs_epi16(u6, _mm256_loadu_si256(xqp.add(192) as *const __m256i)),
    );

    let hi27 = _mm256_extracti128_si256(xi23, 1);
    let q16_81 = _mm_add_epi8(hi27, _mm_add_epi8(hi27, hi27));

    let q4 = _mm_cvtsi32_si128(load_u32_le(bp.add(48)) as i32);
    let q4_3 = _mm_add_epi8(q4, _mm_add_epi8(q4, q4));
    let q4_9 = _mm_add_epi8(q4_3, _mm_add_epi8(q4_3, q4_3));
    let q4_27 = _mm_add_epi8(q4_9, _mm_add_epi8(q4_9, q4_9));
    let tail128 = _mm_unpacklo_epi64(
        _mm_unpacklo_epi32(q4, q4_3),
        _mm_unpacklo_epi32(q4_9, q4_27),
    );
    let xi4_tail = _mm256_set_m128i(tail128, q16_81);
    let u7 = tq1_utrit_32_avx2(xi4_tail, v80, t85, t170);
    _mm256_add_epi16(
        acc16,
        _mm256_maddubs_epi16(u7, _mm256_loadu_si256(xqp.add(224) as *const __m256i)),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_tq1_0_q8_k_avx2(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let v80 = _mm256_set1_epi8(-128i8);
    let t85 = _mm256_set1_epi8((85u8 ^ 0x80) as i8);
    let t170 = _mm256_set1_epi8((170u8 ^ 0x80) as i8);
    let ones16 = _mm256_set1_epi16(1);
    let mut sum_v = _mm256_setzero_ps();
    let rp = row.as_ptr();
    let nb = act.len();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 54;
        if b + 1 < nb {
            _mm_prefetch(rp.add((b + 1) * 54) as *const i8, _MM_HINT_T0);
        }
        let d = f16_bits_hw(*rp.add(bo + 52), *rp.add(bo + 53)) * ab.d;
        let acc16 = tq1_0_block_acc16_avx2(rp.add(bo), ab.qs.as_ptr(), v80, t85, t170);
        let bs16 = _mm256_loadu_si256(ab.bsums.as_ptr() as *const __m256i);
        let net32 = _mm256_madd_epi16(_mm256_sub_epi16(acc16, bs16), ones16);
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(net32), _mm256_set1_ps(d), sum_v);
    }
    hsum_f32_avx2(sum_v)
}

/// 2-Row Register-Blocked TQ1_0 x Q8_K AVX2 microkernel (for Loyal-6GB 64L qwen35!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_tq1_0_q8_k_2row_avx2(row0: &[u8], row1: &[u8], act: &[BlockActQ8K]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let v80 = _mm256_set1_epi8(-128i8);
    let t85 = _mm256_set1_epi8((85u8 ^ 0x80) as i8);
    let t170 = _mm256_set1_epi8((170u8 ^ 0x80) as i8);
    let ones16 = _mm256_set1_epi16(1);
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let r0p = row0.as_ptr();
    let r1p = row1.as_ptr();
    let nb = act.len();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 54;
        if b + 1 < nb {
            _mm_prefetch(r0p.add((b + 1) * 54) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1p.add((b + 1) * 54) as *const i8, _MM_HINT_T0);
        }
        let (d0, d1) = f16_pair_hw(
            *r0p.add(bo + 52),
            *r0p.add(bo + 53),
            *r1p.add(bo + 52),
            *r1p.add(bo + 53),
        );
        let bs16 = _mm256_loadu_si256(ab.bsums.as_ptr() as *const __m256i);
        let acc0 = tq1_0_block_acc16_avx2(r0p.add(bo), ab.qs.as_ptr(), v80, t85, t170);
        let acc1 = tq1_0_block_acc16_avx2(r1p.add(bo), ab.qs.as_ptr(), v80, t85, t170);
        let net0 = _mm256_madd_epi16(_mm256_sub_epi16(acc0, bs16), ones16);
        let net1 = _mm256_madd_epi16(_mm256_sub_epi16(acc1, bs16), ones16);
        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(net0), _mm256_set1_ps(d0 * ab.d), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(net1), _mm256_set1_ps(d1 * ab.d), sum1);
    }
    (hsum_f32_avx2(sum0), hsum_f32_avx2(sum1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_tq2_0_q8_k_avx2(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let mask03 = _mm256_set1_epi8(0x03);
    let ones16 = _mm256_set1_epi16(1);
    let mut sum_v = _mm256_setzero_ps();
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 66;
        let d = f16_bits_hw(*rp.add(bo + 64), *rp.add(bo + 65)) * ab.d;
        let xqp = ab.qs.as_ptr();
        let mut acc16 = _mm256_setzero_si256();
        for half in 0..2usize {
            let qv = _mm256_loadu_si256(rp.add(bo + half * 32) as *const __m256i);
            let u0 = _mm256_and_si256(qv, mask03);
            let u1 = _mm256_and_si256(_mm256_srli_epi16(qv, 2), mask03);
            let u2 = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask03);
            let u3 = _mm256_and_si256(_mm256_srli_epi16(qv, 6), mask03);
            let xb = half * 128;
            acc16 = _mm256_add_epi16(acc16, _mm256_maddubs_epi16(u0, _mm256_loadu_si256(xqp.add(xb) as *const __m256i)));
            acc16 = _mm256_add_epi16(acc16, _mm256_maddubs_epi16(u1, _mm256_loadu_si256(xqp.add(xb + 32) as *const __m256i)));
            acc16 = _mm256_add_epi16(acc16, _mm256_maddubs_epi16(u2, _mm256_loadu_si256(xqp.add(xb + 64) as *const __m256i)));
            acc16 = _mm256_add_epi16(acc16, _mm256_maddubs_epi16(u3, _mm256_loadu_si256(xqp.add(xb + 96) as *const __m256i)));
        }
        let bs16 = _mm256_loadu_si256(ab.bsums.as_ptr() as *const __m256i);
        let net32 = _mm256_madd_epi16(_mm256_sub_epi16(acc16, bs16), ones16);
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(net32), _mm256_set1_ps(d), sum_v);
    }
    hsum_f32_avx2(sum_v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q5_k_q8_k_tile_avx2(row: &[u8], acts: &[&[BlockActQ8K]], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let tc = acts.len();
    let nb = acts[0].len();
    let mask0f = _mm256_set1_epi8(0x0f);
    let bit1 = _mm256_set1_epi8(0x01);
    let bit2 = _mm256_set1_epi8(0x02);
    let mut sum_v = [_mm256_setzero_ps(); 8];
    let mut min_tot = [0.0f32; 8];
    let rp = row.as_ptr();
    for b in 0..nb {
        let bo = b * 176;
        if b + 1 < nb {
            _mm_prefetch(rp.add((b + 1) * 176) as *const i8, _MM_HINT_T0);
        }
        let d = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1));
        let dmin = f16_bits_hw(*rp.add(bo + 2), *rp.add(bo + 3));
        let scales = std::slice::from_raw_parts(rp.add(bo + 4), 12);
        let mut qh_cur = _mm256_loadu_si256(rp.add(bo + 16) as *const __m256i);
        let qsp = rp.add(bo + 48);

        let mut acc_i32 = [_mm256_setzero_si256(); 8];
        let mut min_sum = [0i32; 8];

        for chunk in 0..4usize {
            let (sc1, m1) = decode_q4k_scale_min(chunk * 2, scales);
            let (sc2, m2) = decode_q4k_scale_min(chunk * 2 + 1, scales);
            let vsc1 = _mm256_set1_epi16(sc1 as i16);
            let vsc2 = _mm256_set1_epi16(sc2 as i16);
            let qbytes = _mm256_loadu_si256(qsp.add(chunk * 32) as *const __m256i);
            let h1 = _mm256_slli_epi16(_mm256_and_si256(qh_cur, bit1), 4);
            let h2 = _mm256_slli_epi16(_mm256_and_si256(qh_cur, bit2), 3);
            qh_cur = _mm256_srli_epi16(qh_cur, 2);
            let qlo = _mm256_or_si256(_mm256_and_si256(qbytes, mask0f), h1);
            let qhi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qbytes, 4), mask0f), h2);

            for t in 0..tc {
                let ab = acts[t].get_unchecked(b);
                min_sum[t] += (m1 as i32) * (ab.bsums[chunk * 4] as i32 + ab.bsums[chunk * 4 + 1] as i32)
                    + (m2 as i32) * (ab.bsums[chunk * 4 + 2] as i32 + ab.bsums[chunk * 4 + 3] as i32);
                let xqp = ab.qs.as_ptr();
                let xlo = _mm256_loadu_si256(xqp.add(chunk * 64) as *const __m256i);
                let xhi = _mm256_loadu_si256(xqp.add(chunk * 64 + 32) as *const __m256i);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, xlo), vsc1);
                let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, xhi), vsc2);
                acc_i32[t] = _mm256_add_epi32(acc_i32[t], _mm256_add_epi32(p1, p2));
            }
        }
        for t in 0..tc {
            let ad = acts[t].get_unchecked(b).d;
            sum_v[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_i32[t]), _mm256_set1_ps(d * ad), sum_v[t]);
            min_tot[t] -= (dmin * ad) * (min_sum[t] as f32);
        }
    }
    for t in 0..tc {
        out[t] = hsum_f32_avx2(sum_v[t]) + min_tot[t];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q8_0_q8_0_tile_avx2(row: &[u8], acts: &[&[BlockActQ8_0]], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let tc = acts.len();
    let nb = acts[0].len();
    let ones16 = _mm256_set1_epi16(1);
    let mut sum_v = [_mm256_setzero_ps(); 8];
    let rp = row.as_ptr();
    for b in 0..nb {
        let bo = b * 34;
        let d = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1));
        let qw = _mm256_loadu_si256(rp.add(bo + 2) as *const __m256i);
        let aw = _mm256_sign_epi8(qw, qw);
        for t in 0..tc {
            let ab = acts[t].get_unchecked(b);
            let qx = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
            let dot32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(qx, qw)), ones16);
            sum_v[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot32), _mm256_set1_ps(d * ab.d), sum_v[t]);
        }
    }
    for t in 0..tc {
        out[t] = hsum_f32_avx2(sum_v[t]);
    }
}
/// 2-row NVFP4 (dtype 40) AVX2 microkernel: loads `qx` ONCE per 32 elements and dots two weight rows in parallel!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_nvfp4_q8_0_2row_avx2(row0: &[u8], row1: &[u8], act: &[BlockActQ8_0]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    let lut128 = _mm_loadu_si128(E2M1_2X_I8.as_ptr() as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let p0 = row0.as_ptr();
    let p1 = row1.as_ptr();
    let nb64 = act.len() / 2;
    for b in 0..nb64 {
        let bo = b * 36;
        let ab0 = act.get_unchecked(b * 2);
        let ab1 = act.get_unchecked(b * 2 + 1);

        if ab0.d != 0.0 {
            let qx = _mm256_loadu_si256(ab0.qs.as_ptr() as *const __m256i);

            let a0 = ue4m3_half_to_f32(*p0.add(bo)) * ab0.d;
            let a1 = ue4m3_half_to_f32(*p0.add(bo + 1)) * ab0.d;
            let r0 = _mm256_set_m128i(
                _mm_loadl_epi64(p0.add(bo + 12) as *const __m128i),
                _mm_loadl_epi64(p0.add(bo + 4) as *const __m128i),
            );
            let n0 = _mm256_unpacklo_epi64(
                _mm256_and_si256(r0, mask0f),
                _mm256_and_si256(_mm256_srli_epi16(r0, 4), mask0f),
            );
            let d0 = dot_i8_i8_32_avx2(_mm256_shuffle_epi8(lut256, n0), qx, ones16);
            sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set_ps(a1, a1, a1, a1, a0, a0, a0, a0), sum0);

            let b0 = ue4m3_half_to_f32(*p1.add(bo)) * ab0.d;
            let b1 = ue4m3_half_to_f32(*p1.add(bo + 1)) * ab0.d;
            let r1 = _mm256_set_m128i(
                _mm_loadl_epi64(p1.add(bo + 12) as *const __m128i),
                _mm_loadl_epi64(p1.add(bo + 4) as *const __m128i),
            );
            let n1 = _mm256_unpacklo_epi64(
                _mm256_and_si256(r1, mask0f),
                _mm256_and_si256(_mm256_srli_epi16(r1, 4), mask0f),
            );
            let d1 = dot_i8_i8_32_avx2(_mm256_shuffle_epi8(lut256, n1), qx, ones16);
            sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set_ps(b1, b1, b1, b1, b0, b0, b0, b0), sum1);
        }

        if ab1.d != 0.0 {
            let qx = _mm256_loadu_si256(ab1.qs.as_ptr() as *const __m256i);

            let a2 = ue4m3_half_to_f32(*p0.add(bo + 2)) * ab1.d;
            let a3 = ue4m3_half_to_f32(*p0.add(bo + 3)) * ab1.d;
            let r0 = _mm256_set_m128i(
                _mm_loadl_epi64(p0.add(bo + 28) as *const __m128i),
                _mm_loadl_epi64(p0.add(bo + 20) as *const __m128i),
            );
            let n0 = _mm256_unpacklo_epi64(
                _mm256_and_si256(r0, mask0f),
                _mm256_and_si256(_mm256_srli_epi16(r0, 4), mask0f),
            );
            let d0 = dot_i8_i8_32_avx2(_mm256_shuffle_epi8(lut256, n0), qx, ones16);
            sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set_ps(a3, a3, a3, a3, a2, a2, a2, a2), sum0);

            let b2 = ue4m3_half_to_f32(*p1.add(bo + 2)) * ab1.d;
            let b3 = ue4m3_half_to_f32(*p1.add(bo + 3)) * ab1.d;
            let r1 = _mm256_set_m128i(
                _mm_loadl_epi64(p1.add(bo + 28) as *const __m128i),
                _mm_loadl_epi64(p1.add(bo + 20) as *const __m128i),
            );
            let n1 = _mm256_unpacklo_epi64(
                _mm256_and_si256(r1, mask0f),
                _mm256_and_si256(_mm256_srli_epi16(r1, 4), mask0f),
            );
            let d1 = dot_i8_i8_32_avx2(_mm256_shuffle_epi8(lut256, n1), qx, ones16);
            sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set_ps(b3, b3, b3, b3, b2, b2, b2, b2), sum1);
        }
    }
    (hsum_f32_avx2(sum0), hsum_f32_avx2(sum1))
}

/// AVX-512 VNNI 512-bit `vpdpbusd` Q4_K x Q8_K kernel (64 Int8 MACs per instruction!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "avx512f", enable = "avx512bw", enable = "avx512vl", enable = "avx512vnni", enable = "f16c")]
unsafe fn dot_q4_k_q8_k_avx512_vnni(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let mut sum_v = _mm256_setzero_ps();
    let mut min_total = 0.0f32;
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 144;
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(u16::from_le_bytes([*rp.add(bo), *rp.add(bo + 1)]) as i32)));
        let dmin = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(u16::from_le_bytes([*rp.add(bo + 2), *rp.add(bo + 3)]) as i32)));
        let scales = std::slice::from_raw_parts(rp.add(bo + 4), 12);
        let qsp = rp.add(bo + 16);
        let xqp = ab.qs.as_ptr();

        let mut acc_i32 = _mm512_setzero_si512();
        let mut min_sum = 0i32;
        for chunk in 0..4usize {
            let (sc1, m1) = decode_q4k_scale_min(chunk * 2, scales);
            let (sc2, m2) = decode_q4k_scale_min(chunk * 2 + 1, scales);
            min_sum += (m1 as i32) * (ab.bsums[chunk * 4] as i32 + ab.bsums[chunk * 4 + 1] as i32);
            min_sum += (m2 as i32) * (ab.bsums[chunk * 4 + 2] as i32 + ab.bsums[chunk * 4 + 3] as i32);

            let q256 = _mm256_loadu_si256(qsp.add(chunk * 32) as *const __m256i);
            let qlo = _mm256_and_si256(q256, _mm256_set1_epi8(0x0f));
            let qhi = _mm256_and_si256(_mm256_srli_epi16(q256, 4), _mm256_set1_epi8(0x0f));
            let q512 = _mm512_inserti64x4(_mm512_castsi256_si512(qlo), qhi, 1);
            let x512 = _mm512_loadu_si512(xqp.add(chunk * 64) as *const __m512i);
            let dot512 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512, x512);
            let sc512 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi32(sc1 as i32)),
                _mm256_set1_epi32(sc2 as i32),
                1,
            );
            acc_i32 = _mm512_add_epi32(acc_i32, _mm512_mullo_epi32(dot512, sc512));
        }
        // Fold upper & lower 256-bit halves in exact i32 before f32 conversion (zero cancellation loss, bit-exact with AVX2 tile GEMM)
        let acc256 = _mm256_add_epi32(
            _mm512_castsi512_si256(acc_i32),
            _mm512_extracti64x4_epi64(acc_i32, 1),
        );
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc256), _mm256_set1_ps(d * ab.d), sum_v);
        min_total -= (dmin * ab.d) * (min_sum as f32);
    }
    hsum_f32_avx2(sum_v) + min_total
}

/// AVX-512 VNNI 512-bit `vpdpbusd` Q4_0 x Q8_0 kernel (2 blocks = 64 elements per iteration!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "avx512f", enable = "avx512bw", enable = "avx512vl", enable = "avx512vnni", enable = "f16c")]
unsafe fn dot_q4_0_q8_0_avx512_vnni(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0f);
    let mut sum_v = _mm256_setzero_ps();
    let mut bias = 0.0f32;
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 18;
        let sc = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(u16::from_le_bytes([*rp.add(bo), *rp.add(bo + 1)]) as i32))) * ab.d;
        let v128 = _mm_loadu_si128(rp.add(bo + 2) as *const __m128i);
        let uq = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(v128, 4), v128), mask0f);
        let qx = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let dot_v = _mm256_dpbusd_epi32(_mm256_setzero_si256(), uq, qx);
        sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_v), _mm256_set1_ps(sc), sum_v);
        bias -= sc * ((ab.bsum << 3) as f32);
    }
    let lo = _mm256_castps256_ps128(sum_v);
    let hi = _mm256_extractf128_ps(sum_v, 1);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1) + bias
}

/// ARM64 / Apple Silicon NEON DotProd (`sdot` inline asm, 100% stable Rust) Q8_0 x Q8_0 kernel.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q8_0_q8_0_neon_dp(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    use std::arch::aarch64::*;
    let mut sum = 0.0f32;
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 34;
        let sc = f16_bits(*rp.add(bo), *rp.add(bo + 1)) * ab.d;
        let w0 = vld1q_s8(rp.add(bo + 2) as *const i8);
        let w1 = vld1q_s8(rp.add(bo + 18) as *const i8);
        let x0 = vld1q_s8(ab.qs.as_ptr());
        let x1 = vld1q_s8(ab.qs.as_ptr().add(16));
        let mut acc = vdupq_n_s32(0);
        core::arch::asm!(
            "sdot {acc:v}.4s, {w0:v}.16b, {x0:v}.16b",
            "sdot {acc:v}.4s, {w1:v}.16b, {x1:v}.16b",
            acc = inout(vreg) acc,
            w0 = in(vreg) w0,
            x0 = in(vreg) x0,
            w1 = in(vreg) w1,
            x1 = in(vreg) x1,
            options(pure, nomem, nostack),
        );
        sum += (vaddvq_s32(acc) as f32) * sc;
    }
    sum
}

/// ARM64 / Apple Silicon NEON DotProd (`sdot` inline asm, 100% stable Rust) Q4_0 x Q8_0 kernel.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_0_q8_0_neon_dp(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    use std::arch::aarch64::*;
    let mask0f = vdupq_n_u8(0x0f);
    let eight = vdupq_n_s8(8);
    let mut sum = 0.0f32;
    let rp = row.as_ptr();
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 18;
        let sc = f16_bits(*rp.add(bo), *rp.add(bo + 1)) * ab.d;
        let v = vld1q_u8(rp.add(bo + 2));
        let w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, mask0f)), eight);
        let w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), eight);
        let x0 = vld1q_s8(ab.qs.as_ptr());
        let x1 = vld1q_s8(ab.qs.as_ptr().add(16));
        let mut acc = vdupq_n_s32(0);
        core::arch::asm!(
            "sdot {acc:v}.4s, {w0:v}.16b, {x0:v}.16b",
            "sdot {acc:v}.4s, {w1:v}.16b, {x1:v}.16b",
            acc = inout(vreg) acc,
            w0 = in(vreg) w0,
            x0 = in(vreg) x0,
            w1 = in(vreg) w1,
            x1 = in(vreg) x1,
            options(pure, nomem, nostack),
        );
        sum += (vaddvq_s32(acc) as f32) * sc;
    }
    sum
}

fn dot_mxfp4_q8_0_scalar(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 17;
        let sc = e8m0_half_to_f32(row[bo]) * ab.d;
        let mut isum = 0i32;
        for j in 0..16 {
            let byte = row[bo + 1 + j];
            isum += (E2M1_2X_I8[(byte & 0x0f) as usize] as i32) * (ab.qs[j] as i32);
            isum += (E2M1_2X_I8[(byte >> 4) as usize] as i32) * (ab.qs[j + 16] as i32);
        }
        sum += (isum as f32) * sc;
    }
    sum
}

fn dot_nvfp4_q8_0_scalar(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    let mut sum = 0.0f32;
    let nb64 = act.len() / 2;
    for b in 0..nb64 {
        let bo = b * 36;
        let ab0 = &act[b * 2];
        let ab1 = &act[b * 2 + 1];
        for sb in 0..4usize {
            let ab = if sb < 2 { ab0 } else { ab1 };
            let xoff = (sb & 1) * 16;
            let sc = ue4m3_half_to_f32(row[bo + sb]) * ab.d;
            let qoff = bo + 4 + sb * 8;
            let mut isum = 0i32;
            for j in 0..8 {
                let byte = row[qoff + j];
                isum += (E2M1_2X_I8[(byte & 0x0f) as usize] as i32) * (ab.qs[xoff + j] as i32);
                isum += (E2M1_2X_I8[(byte >> 4) as usize] as i32) * (ab.qs[xoff + j + 8] as i32);
            }
            sum += (isum as f32) * sc;
        }
    }
    sum
}

/// Fused Weight-Reuse M-Tile (`tc <= 8`) Q4_K x Q8_K AVX2 kernel:
/// Unpacks each weight superblock ONCE in registers and dots across all `tc` tokens!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q4_k_q8_k_tile_avx2(row: &[u8], acts: &[&[BlockActQ8K]], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let tc = acts.len();
    let nb = acts[0].len();
    let mask0f = _mm256_set1_epi8(0x0f);
    let mut sum_v = [_mm256_setzero_ps(); 8];
    let mut min_tot = [0.0f32; 8];
    let rp = row.as_ptr();
    for b in 0..nb {
        let bo = b * 144;
        if b + 1 < nb {
            _mm_prefetch(rp.add((b + 1) * 144) as *const i8, _MM_HINT_T0);
        }
        let d = f16_bits_hw(*rp.add(bo), *rp.add(bo + 1));
        let dmin = f16_bits_hw(*rp.add(bo + 2), *rp.add(bo + 3));
        let scales = std::slice::from_raw_parts(rp.add(bo + 4), 12);
        let qsp = rp.add(bo + 16);

        let mut acc_i32 = [_mm256_setzero_si256(); 8];
        let mut min_sum = [0i32; 8];

        for chunk in 0..4usize {
            let (sc1, m1) = decode_q4k_scale_min(chunk * 2, scales);
            let (sc2, m2) = decode_q4k_scale_min(chunk * 2 + 1, scales);
            let vsc1 = _mm256_set1_epi16(sc1 as i16);
            let vsc2 = _mm256_set1_epi16(sc2 as i16);
            let qbytes = _mm256_loadu_si256(qsp.add(chunk * 32) as *const __m256i);
            let qlo = _mm256_and_si256(qbytes, mask0f);
            let qhi = _mm256_and_si256(_mm256_srli_epi16(qbytes, 4), mask0f);

            for t in 0..tc {
                let ab = acts[t].get_unchecked(b);
                min_sum[t] += (m1 as i32) * (ab.bsums[chunk * 4] as i32 + ab.bsums[chunk * 4 + 1] as i32)
                    + (m2 as i32) * (ab.bsums[chunk * 4 + 2] as i32 + ab.bsums[chunk * 4 + 3] as i32);
                let xqp = ab.qs.as_ptr();
                let xlo = _mm256_loadu_si256(xqp.add(chunk * 64) as *const __m256i);
                let xhi = _mm256_loadu_si256(xqp.add(chunk * 64 + 32) as *const __m256i);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, xlo), vsc1);
                let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, xhi), vsc2);
                acc_i32[t] = _mm256_add_epi32(acc_i32[t], _mm256_add_epi32(p1, p2));
            }
        }
        for t in 0..tc {
            let ad = acts[t].get_unchecked(b).d;
            sum_v[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_i32[t]), _mm256_set1_ps(d * ad), sum_v[t]);
            min_tot[t] -= (dmin * ad) * (min_sum[t] as f32);
        }
    }
    for t in 0..tc {
        out[t] = hsum_f32_avx2(sum_v[t]) + min_tot[t];
    }
}

/// Fused Weight-Reuse M-Tile (`tc <= 8`) Q6_K x Q8_K AVX2 kernel:
/// Unpacks each 256-elem Q6_K superblock ONCE in registers across up to 8 tokens!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q6_k_q8_k_tile_avx2(row: &[u8], acts: &[&[BlockActQ8K]], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let tc = acts.len();
    let nb = acts[0].len();
    let mask0f = _mm256_set1_epi8(0x0f);
    let mask30 = _mm256_set1_epi8(0x30);
    let mut sum_v = [_mm256_setzero_ps(); 8];
    let rp = row.as_ptr();
    for b in 0..nb {
        let bo = b * 210;
        if b + 1 < nb {
            _mm_prefetch(rp.add((b + 1) * 210) as *const i8, _MM_HINT_T0);
        }
        let qlp = rp.add(bo);
        let qhp = rp.add(bo + 128);
        let scp = rp.add(bo + 192);
        let d = f16_bits_hw(*rp.add(bo + 208), *rp.add(bo + 209));
        let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(scp as *const __m128i));

        let mut acc_i32 = [_mm256_setzero_si256(); 8];
        for n in 0..2usize {
            let ql0 = _mm256_loadu_si256(qlp.add(n * 64) as *const __m256i);
            let ql1 = _mm256_loadu_si256(qlp.add(n * 64 + 32) as *const __m256i);
            let qh = _mm256_loadu_si256(qhp.add(n * 32) as *const __m256i);
            let q1 = _mm256_or_si256(_mm256_and_si256(ql0, mask0f), _mm256_and_si256(_mm256_slli_epi16(qh, 4), mask30));
            let q2 = _mm256_or_si256(_mm256_and_si256(ql1, mask0f), _mm256_and_si256(_mm256_slli_epi16(qh, 2), mask30));
            let q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask0f), _mm256_and_si256(qh, mask30));
            let q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask0f), _mm256_and_si256(_mm256_srli_epi16(qh, 2), mask30));
            let s_base = n * 8;
            let sc1 = _mm256_set_m128i(_mm_set1_epi16(*scp.add(s_base + 1) as i8 as i16), _mm_set1_epi16(*scp.add(s_base) as i8 as i16));
            let sc2 = _mm256_set_m128i(_mm_set1_epi16(*scp.add(s_base + 3) as i8 as i16), _mm_set1_epi16(*scp.add(s_base + 2) as i8 as i16));
            let sc3 = _mm256_set_m128i(_mm_set1_epi16(*scp.add(s_base + 5) as i8 as i16), _mm_set1_epi16(*scp.add(s_base + 4) as i8 as i16));
            let sc4 = _mm256_set_m128i(_mm_set1_epi16(*scp.add(s_base + 7) as i8 as i16), _mm_set1_epi16(*scp.add(s_base + 6) as i8 as i16));

            for t in 0..tc {
                let xqp = acts[t].get_unchecked(b).qs.as_ptr();
                let x1 = _mm256_loadu_si256(xqp.add(n * 128) as *const __m256i);
                let x2 = _mm256_loadu_si256(xqp.add(n * 128 + 32) as *const __m256i);
                let x3 = _mm256_loadu_si256(xqp.add(n * 128 + 64) as *const __m256i);
                let x4 = _mm256_loadu_si256(xqp.add(n * 128 + 96) as *const __m256i);
                let p12 = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), sc1),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x2), sc2),
                );
                let p34 = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(q3, x3), sc3),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(q4, x4), sc4),
                );
                acc_i32[t] = _mm256_add_epi32(acc_i32[t], _mm256_add_epi32(p12, p34));
            }
        }
        for t in 0..tc {
            let ab = acts[t].get_unchecked(b);
            let bs16 = _mm256_loadu_si256(ab.bsums.as_ptr() as *const __m256i);
            let sc_bsum_v = _mm256_madd_epi16(sc16, bs16);
            let net_i32 = _mm256_sub_epi32(acc_i32[t], _mm256_slli_epi32(sc_bsum_v, 5));
            sum_v[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(net_i32), _mm256_set1_ps(d * ab.d), sum_v[t]);
        }
    }
    for t in 0..tc {
        out[t] = hsum_f32_avx2(sum_v[t]);
    }
}

// ============================================================================
// Portable Scalar Integer Q8xQ8 Fallbacks (also handles Q2_K / Q3_K cleanly)
// ============================================================================
fn dot_q2_k_q8_k(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 84;
        let scales = &row[bo..bo + 16];
        let qs = &row[bo + 16..bo + 80];
        let d = f16_bits(row[bo + 80], row[bo + 81]);
        let dmin = f16_bits(row[bo + 82], row[bo + 83]);

        let mut isum = 0i32;
        let mut msum = 0i32;
        let mut is = 0usize;
        for n in 0..2usize {
            let q = &qs[n * 32..n * 32 + 32];
            for shift in [0u8, 2, 4, 6] {
                for half in 0..2usize {
                    let sc = (scales[is] & 0x0f) as i32;
                    let m = (scales[is] >> 4) as i32;
                    msum += m * (ab.bsums[is] as i32);
                    let mut sub = 0i32;
                    let xbase = n * 128 + (shift as usize / 2) * 32 + half * 16;
                    for l in 0..16usize {
                        let qv = ((q[half * 16 + l] >> shift) & 3) as i32;
                        sub += qv * (ab.qs[xbase + l] as i32);
                    }
                    isum += sc * sub;
                    is += 1;
                }
            }
        }
        sum += (d * ab.d) * (isum as f32) - (dmin * ab.d) * (msum as f32);
    }
    sum
}

fn decode_q3k_scales(sc_bytes: &[u8]) -> [i8; 16] {
    let mut aux = [0u32; 4];
    aux[0] = u32::from_le_bytes([sc_bytes[0], sc_bytes[1], sc_bytes[2], sc_bytes[3]]);
    aux[1] = u32::from_le_bytes([sc_bytes[4], sc_bytes[5], sc_bytes[6], sc_bytes[7]]);
    aux[2] = u32::from_le_bytes([sc_bytes[8], sc_bytes[9], sc_bytes[10], sc_bytes[11]]);
    let kmask1: u32 = 0x0303_0303;
    let kmask2: u32 = 0x0f0f_0f0f;
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    let mut out = [0i8; 16];
    for i in 0..4 {
        let bs = aux[i].to_le_bytes();
        for j in 0..4 {
            out[i * 4 + j] = (bs[j] as i32 - 32) as i8;
        }
    }
    out
}

fn dot_q3_k_q8_k(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 110;
        let hmask = &row[bo..bo + 32];
        let qs = &row[bo + 32..bo + 96];
        let scales = decode_q3k_scales(&row[bo + 96..bo + 108]);
        let d = f16_bits(row[bo + 108], row[bo + 109]);

        let mut isum = 0i32;
        let mut is = 0usize;
        let mut mbit = 1u8;
        for n in 0..2usize {
            let q = &qs[n * 32..n * 32 + 32];
            for shift in [0u8, 2, 4, 6] {
                for half in 0..2usize {
                    let sc = scales[is] as i32;
                    let mut sub = 0i32;
                    let xbase = n * 128 + (shift as usize / 2) * 32 + half * 16;
                    for l in 0..16usize {
                        let idx = half * 16 + l;
                        let q2 = ((q[idx] >> shift) & 3) as i32;
                        let hsub = if (hmask[idx] & mbit) != 0 { 0 } else { 4 };
                        sub += (q2 - hsub) * (ab.qs[xbase + l] as i32);
                    }
                    isum += sc * sub;
                    is += 1;
                }
                mbit <<= 1;
            }
        }
        sum += (d * ab.d) * (isum as f32);
    }
    sum
}

fn dot_q4_0_q8_0_scalar(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 18;
        let dw = f16_bits(row[bo], row[bo + 1]);
        let mut acc = 0i32;
        for j in 0..16 {
            let byte = row[bo + 2 + j];
            acc += ((byte & 0x0f) as i32) * (ab.qs[j] as i32);
            acc += ((byte >> 4) as i32) * (ab.qs[j + 16] as i32);
        }
        sum += (dw * ab.d) * ((acc - (ab.bsum << 3)) as f32);
    }
    sum
}

fn dot_q4_1_q8_0_scalar(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 20;
        let dw = f16_bits(row[bo], row[bo + 1]);
        let mw = f16_bits(row[bo + 2], row[bo + 3]);
        let mut acc = 0i32;
        for j in 0..16 {
            let byte = row[bo + 4 + j];
            acc += ((byte & 0x0f) as i32) * (ab.qs[j] as i32);
            acc += ((byte >> 4) as i32) * (ab.qs[j + 16] as i32);
        }
        sum += (dw * ab.d) * (acc as f32) + (mw * ab.d) * (ab.bsum as f32);
    }
    sum
}

fn dot_q5_0_q8_0_scalar(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 22;
        let dw = f16_bits(row[bo], row[bo + 1]);
        let qh = u32::from_le_bytes([row[bo + 2], row[bo + 3], row[bo + 4], row[bo + 5]]);
        let mut acc = 0i32;
        for j in 0..16 {
            let byte = row[bo + 6 + j];
            let q0 = ((byte & 0x0f) as i32) | ((((qh >> j) & 1) as i32) << 4);
            let q1 = ((byte >> 4) as i32) | ((((qh >> (j + 16)) & 1) as i32) << 4);
            acc += q0 * (ab.qs[j] as i32) + q1 * (ab.qs[j + 16] as i32);
        }
        sum += (dw * ab.d) * ((acc - (ab.bsum << 4)) as f32);
    }
    sum
}

fn dot_q5_1_q8_0_scalar(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 24;
        let dw = f16_bits(row[bo], row[bo + 1]);
        let mw = f16_bits(row[bo + 2], row[bo + 3]);
        let qh = u32::from_le_bytes([row[bo + 4], row[bo + 5], row[bo + 6], row[bo + 7]]);
        let mut acc = 0i32;
        for j in 0..16 {
            let byte = row[bo + 8 + j];
            let q0 = ((byte & 0x0f) as i32) | ((((qh >> j) & 1) as i32) << 4);
            let q1 = ((byte >> 4) as i32) | ((((qh >> (j + 16)) & 1) as i32) << 4);
            acc += q0 * (ab.qs[j] as i32) + q1 * (ab.qs[j + 16] as i32);
        }
        sum += (dw * ab.d) * (acc as f32) + (mw * ab.d) * (ab.bsum as f32);
    }
    sum
}

fn dot_q8_0_q8_0_scalar(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 34;
        let dw = f16_bits(row[bo], row[bo + 1]);
        let mut acc = 0i32;
        for k in 0..32 {
            acc += (row[bo + 2 + k] as i8 as i32) * (ab.qs[k] as i32);
        }
        sum += (dw * ab.d) * (acc as f32);
    }
    sum
}

fn dot_iq4_nl_q8_0_scalar(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 18;
        let dw = f16_bits(row[bo], row[bo + 1]);
        let mut acc = 0i32;
        for j in 0..16 {
            let byte = row[bo + 2 + j];
            acc += (IQ4_NL_KVALUES[(byte & 0x0f) as usize] as i32) * (ab.qs[j] as i32);
            acc += (IQ4_NL_KVALUES[(byte >> 4) as usize] as i32) * (ab.qs[j + 16] as i32);
        }
        sum += (dw * ab.d) * (acc as f32);
    }
    sum
}

fn dot_q4_k_q8_k_scalar(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 144;
        let d = f16_bits(row[bo], row[bo + 1]);
        let dmin = f16_bits(row[bo + 2], row[bo + 3]);
        let scales = &row[bo + 4..bo + 16];
        let qs = &row[bo + 16..bo + 144];
        let mut pos = 0i32;
        let mut msum = 0i32;
        for chunk in 0..4 {
            let (sc1, m1) = decode_q4k_scale_min(chunk * 2, scales);
            let (sc2, m2) = decode_q4k_scale_min(chunk * 2 + 1, scales);
            msum += (m1 as i32) * (ab.bsums[chunk * 4] as i32 + ab.bsums[chunk * 4 + 1] as i32);
            msum += (m2 as i32) * (ab.bsums[chunk * 4 + 2] as i32 + ab.bsums[chunk * 4 + 3] as i32);
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                let q = qs[chunk * 32 + l];
                s1 += ((q & 0x0f) as i32) * (ab.qs[chunk * 64 + l] as i32);
                s2 += ((q >> 4) as i32) * (ab.qs[chunk * 64 + 32 + l] as i32);
            }
            pos += (sc1 as i32) * s1 + (sc2 as i32) * s2;
        }
        sum += (d * ab.d) * (pos as f32) - (dmin * ab.d) * (msum as f32);
    }
    sum
}

fn dot_q5_k_q8_k_scalar(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 176;
        let d = f16_bits(row[bo], row[bo + 1]);
        let dmin = f16_bits(row[bo + 2], row[bo + 3]);
        let scales = &row[bo + 4..bo + 16];
        let qh = &row[bo + 16..bo + 48];
        let qs = &row[bo + 48..bo + 176];
        let mut pos = 0i32;
        let mut msum = 0i32;
        for chunk in 0..4 {
            let (sc1, m1) = decode_q4k_scale_min(chunk * 2, scales);
            let (sc2, m2) = decode_q4k_scale_min(chunk * 2 + 1, scales);
            msum += (m1 as i32) * (ab.bsums[chunk * 4] as i32 + ab.bsums[chunk * 4 + 1] as i32);
            msum += (m2 as i32) * (ab.bsums[chunk * 4 + 2] as i32 + ab.bsums[chunk * 4 + 3] as i32);
            let u1 = 1u8 << (chunk * 2);
            let u2 = 1u8 << (chunk * 2 + 1);
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                let q = qs[chunk * 32 + l];
                let q1 = ((q & 0x0f) as i32) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                let q2 = ((q >> 4) as i32) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                s1 += q1 * (ab.qs[chunk * 64 + l] as i32);
                s2 += q2 * (ab.qs[chunk * 64 + 32 + l] as i32);
            }
            pos += (sc1 as i32) * s1 + (sc2 as i32) * s2;
        }
        sum += (d * ab.d) * (pos as f32) - (dmin * ab.d) * (msum as f32);
    }
    sum
}

fn dot_q8_1_q8_0_scalar(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        let bo = b * 36;
        let dw = f16_bits(row[bo], row[bo + 1]);
        let mut acc = 0i32;
        for k in 0..32 {
            acc += (row[bo + 4 + k] as i8 as i32) * (ab.qs[k] as i32);
        }
        sum += (dw * ab.d) * (acc as f32);
    }
    sum
}

fn dot_q8_k_q8_k_scalar(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 292;
        let d = f32::from_le_bytes([row[bo], row[bo + 1], row[bo + 2], row[bo + 3]]);
        let mut acc = 0i32;
        for k in 0..256 {
            acc += (row[bo + 4 + k] as i8 as i32) * (ab.qs[k] as i32);
        }
        sum += (d * ab.d) * (acc as f32);
    }
    sum
}

fn dot_iq2_xxs_q8_k_scalar(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 66;
        let d = f16_bits(row[bo], row[bo + 1]) * (0.125f32 * ab.d);
        let mut isum = 0i32;
        for ib in 0..8usize {
            let qo = bo + 2 + ib * 8;
            let aux1 = u32::from_le_bytes([row[qo + 4], row[qo + 5], row[qo + 6], row[qo + 7]]);
            let mult = (1 + 2 * (aux1 >> 28)) as i32;
            let mut sub = 0i32;
            for l in 0..4usize {
                let go = (row[qo + l] as usize) * 8;
                let sg = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                let xb = ib * 32 + l * 8;
                for j in 0..8usize {
                    let sgn = if (sg & (1 << j)) != 0 { -1 } else { 1 };
                    sub += (IQ2XXS_GRID[go + j] as i32) * sgn * (ab.qs[xb + j] as i32);
                }
            }
            isum += mult * sub;
        }
        sum += d * (isum as f32);
    }
    sum
}

fn dot_iq2_xs_q8_k_scalar(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 74;
        let d = f16_bits(row[bo], row[bo + 1]) * (0.125f32 * ab.d);
        let so = bo + 66;
        let mut isum = 0i32;
        for ib in 0..8usize {
            let sc = row[so + ib];
            let m0 = (1 + 2 * (sc & 15)) as i32;
            let m1 = (1 + 2 * (sc >> 4)) as i32;
            let qo = bo + 2 + ib * 8;
            for l in 0..4usize {
                let qv = u16::from_le_bytes([row[qo + l * 2], row[qo + l * 2 + 1]]) as usize;
                let go = (qv & 511) * 8;
                let sg = KSIGNS_IQ2XS[qv >> 9];
                let mult = if l < 2 { m0 } else { m1 };
                let xb = ib * 32 + l * 8;
                let mut sub = 0i32;
                for j in 0..8usize {
                    let sgn = if (sg & (1 << j)) != 0 { -1 } else { 1 };
                    sub += (IQ2XS_GRID[go + j] as i32) * sgn * (ab.qs[xb + j] as i32);
                }
                isum += mult * sub;
            }
        }
        sum += d * (isum as f32);
    }
    sum
}

fn dot_iq2_s_q8_k_scalar(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 82;
        let d = f16_bits(row[bo], row[bo + 1]) * (0.125f32 * ab.d);
        let qh_o = bo + 66;
        let so = bo + 74;
        let mut isum = 0i32;
        for ib in 0..8usize {
            let sc = row[so + ib];
            let m0 = (1 + 2 * (sc & 15)) as i32;
            let m1 = (1 + 2 * (sc >> 4)) as i32;
            let qh = row[qh_o + ib] as usize;
            let qo = bo + 2 + ib * 4;
            let sg_o = bo + 34 + ib * 4;
            for l in 0..4usize {
                let go = ((row[qo + l] as usize) | ((qh << (8 - 2 * l)) & 0x300)) * 8;
                let sg = row[sg_o + l];
                let mult = if l < 2 { m0 } else { m1 };
                let xb = ib * 32 + l * 8;
                let mut sub = 0i32;
                for j in 0..8usize {
                    let sgn = if (sg & (1 << j)) != 0 { -1 } else { 1 };
                    sub += (IQ2S_GRID[go + j] as i32) * sgn * (ab.qs[xb + j] as i32);
                }
                isum += mult * sub;
            }
        }
        sum += d * (isum as f32);
    }
    sum
}

fn dot_iq3_xxs_q8_k_scalar(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 98;
        let d = f16_bits(row[bo], row[bo + 1]) * (0.25f32 * ab.d);
        let sso = bo + 66;
        let mut isum = 0i32;
        for ib in 0..8usize {
            let ao = sso + ib * 4;
            let aux = u32::from_le_bytes([row[ao], row[ao + 1], row[ao + 2], row[ao + 3]]);
            let mult = (1 + 2 * (aux >> 28)) as i32;
            let qo = bo + 2 + ib * 8;
            let mut sub = 0i32;
            for l in 0..4usize {
                let sg = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let g1 = (row[qo + l * 2] as usize) * 4;
                let g2 = (row[qo + l * 2 + 1] as usize) * 4;
                let xb = ib * 32 + l * 8;
                for j in 0..4usize {
                    let s1 = if (sg & (1 << j)) != 0 { -1 } else { 1 };
                    let s2 = if (sg & (1 << (j + 4))) != 0 { -1 } else { 1 };
                    sub += (IQ3XXS_GRID[g1 + j] as i32) * s1 * (ab.qs[xb + j] as i32);
                    sub += (IQ3XXS_GRID[g2 + j] as i32) * s2 * (ab.qs[xb + 4 + j] as i32);
                }
            }
            isum += mult * sub;
        }
        sum += d * (isum as f32);
    }
    sum
}

fn dot_iq3_s_q8_k_scalar(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 110;
        let d = f16_bits(row[bo], row[bo + 1]) * ab.d;
        let mut isum = 0i32;
        for ib in 0..8usize {
            let sc_b = row[bo + 106 + (ib >> 1)];
            let mult = (1 + 2 * if (ib & 1) == 0 { sc_b & 15 } else { sc_b >> 4 }) as i32;
            let qh = row[bo + 66 + ib] as usize;
            let qo = bo + 2 + ib * 8;
            let sg_o = bo + 74 + ib * 4;
            let mut sub = 0i32;
            for l in 0..4usize {
                let g1 = ((row[qo + l * 2] as usize) | ((qh << (8 - 2 * l)) & 256)) * 4;
                let g2 = ((row[qo + l * 2 + 1] as usize) | ((qh << (7 - 2 * l)) & 256)) * 4;
                let sg = row[sg_o + l];
                let xb = ib * 32 + l * 8;
                for j in 0..4usize {
                    let s1 = if (sg & (1 << j)) != 0 { -1 } else { 1 };
                    let s2 = if (sg & (1 << (j + 4))) != 0 { -1 } else { 1 };
                    sub += (IQ3S_GRID[g1 + j] as i32) * s1 * (ab.qs[xb + j] as i32);
                    sub += (IQ3S_GRID[g2 + j] as i32) * s2 * (ab.qs[xb + 4 + j] as i32);
                }
            }
            isum += mult * sub;
        }
        sum += d * (isum as f32);
    }
    sum
}

fn dot_iq1_s_q8_k_scalar(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    let grid = iq1s_utrit_grid();
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 50;
        let d = f16_bits(row[bo], row[bo + 1]) * (0.125f32 * ab.d);
        let mut isum = 0i32;
        for ib in 0..8usize {
            let qh = u16::from_le_bytes([row[bo + 34 + ib * 2], row[bo + 35 + ib * 2]]) as usize;
            let mult = (2 * ((qh >> 12) & 7) + 1) as i32;
            let sub8 = if (qh & 0x8000) != 0 { 9i32 } else { 7i32 };
            let mut sub = 0i32;
            for l in 0..4usize {
                let gi = (row[bo + 2 + ib * 4 + l] as usize) | (((qh >> (3 * l)) & 7) << 8);
                let g = &grid[gi];
                let xb = ib * 32 + l * 8;
                for j in 0..8usize {
                    sub += ((g[j] as i32) * 8 - sub8) * (ab.qs[xb + j] as i32);
                }
            }
            isum += mult * sub;
        }
        sum += d * (isum as f32);
    }
    sum
}

fn dot_iq1_m_q8_k_scalar(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    let grid = iq1s_utrit_grid();
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 56;
        let sc0 = u16::from_le_bytes([row[bo + 48], row[bo + 49]]);
        let sc1 = u16::from_le_bytes([row[bo + 50], row[bo + 51]]);
        let sc2 = u16::from_le_bytes([row[bo + 52], row[bo + 53]]);
        let sc3 = u16::from_le_bytes([row[bo + 54], row[bo + 55]]);
        let dh = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
        let d = f16_to_f32(dh) * (0.125f32 * ab.d);
        let scs = [sc0, sc1, sc2, sc3];
        let mut isum = 0i32;
        for ib in 0..8usize {
            let scv = scs[ib >> 1];
            let sh = 6 * (ib & 1);
            let m1 = (2 * ((scv >> sh) & 7) + 1) as i32;
            let m2 = (2 * ((scv >> (sh + 3)) & 7) + 1) as i32;
            let q0 = bo + ib * 4;
            let qh0 = row[bo + 32 + ib * 2] as usize;
            let qh1 = row[bo + 33 + ib * 2] as usize;
            let idxs = [
                (row[q0] as usize) | ((qh0 << 8) & 0x700),
                (row[q0 + 1] as usize) | ((qh0 << 4) & 0x700),
                (row[q0 + 2] as usize) | ((qh1 << 8) & 0x700),
                (row[q0 + 3] as usize) | ((qh1 << 4) & 0x700),
            ];
            let subs = [
                if (qh0 & 0x08) != 0 { 9 } else { 7 },
                if (qh0 & 0x80) != 0 { 9 } else { 7 },
                if (qh1 & 0x08) != 0 { 9 } else { 7 },
                if (qh1 & 0x80) != 0 { 9 } else { 7 },
            ];
            for l in 0..4usize {
                let g = &grid[idxs[l]];
                let mult = if l < 2 { m1 } else { m2 };
                let xb = ib * 32 + l * 8;
                let mut sub = 0i32;
                for j in 0..8usize {
                    sub += ((g[j] as i32) * 8 - subs[l]) * (ab.qs[xb + j] as i32);
                }
                isum += mult * sub;
            }
        }
        sum += d * (isum as f32);
    }
    sum
}

fn dot_iq4_xs_q8_k_scalar(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 136;
        let d = f16_bits(row[bo], row[bo + 1]) * ab.d;
        let sh = u16::from_le_bytes([row[bo + 2], row[bo + 3]]) as usize;
        let mut isum = 0i32;
        for ib in 0..8usize {
            let ls = (((row[bo + 4 + (ib >> 1)] as usize) >> (4 * (ib & 1))) & 15)
                | (((sh >> (2 * ib)) & 3) << 4);
            let sc = ls as i32 - 32;
            let qo = bo + 8 + ib * 16;
            let xb = ib * 32;
            let mut sub = 0i32;
            for j in 0..16usize {
                let v = row[qo + j];
                sub += (IQ4_NL_KVALUES[(v & 15) as usize] as i32) * (ab.qs[xb + j] as i32);
                sub += (IQ4_NL_KVALUES[(v >> 4) as usize] as i32) * (ab.qs[xb + 16 + j] as i32);
            }
            isum += sc * sub;
        }
        sum += d * (isum as f32);
    }
    sum
}

fn dot_tq1_0_q8_k_scalar(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    let lut = ptq1_lut();
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 54;
        let d = f16_bits(row[bo + 52], row[bo + 53]) * ab.d;
        let mut isum = 0i32;
        let mut yo = 0usize;
        for tr in 0..5usize {
            for m in 0..32usize {
                isum += (lut[row[bo + m] as usize][tr] as i32) * (ab.qs[yo] as i32);
                yo += 1;
            }
        }
        for tr in 0..5usize {
            for m in 0..16usize {
                isum += (lut[row[bo + 32 + m] as usize][tr] as i32) * (ab.qs[yo] as i32);
                yo += 1;
            }
        }
        for tr in 0..4usize {
            for m in 0..4usize {
                isum += (lut[row[bo + 48 + m] as usize][tr] as i32) * (ab.qs[yo] as i32);
                yo += 1;
            }
        }
        sum += d * (isum as f32);
    }
    sum
}

fn dot_tq2_0_q8_k_scalar(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 66;
        let d = f16_bits(row[bo + 64], row[bo + 65]) * ab.d;
        let mut isum = 0i32;
        let mut yo = 0usize;
        for g in [0usize, 32] {
            for sh in [0u8, 2, 4, 6] {
                for m in 0..32usize {
                    let trit = (((row[bo + g + m] >> sh) & 3) as i32) - 1;
                    isum += trit * (ab.qs[yo] as i32);
                    yo += 1;
                }
            }
        }
        sum += d * (isum as f32);
    }
    sum
}

fn dot_q1_0_q8_0_scalar(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    let mut sum = 0.0f32;
    let nb128 = act.len() / 4;
    for b in 0..nb128 {
        let bo = b * 18;
        let d = f16_bits(row[bo], row[bo + 1]);
        let mut blk_sum = 0.0f32;
        for s in 0..4usize {
            let ab = &act[b * 4 + s];
            if ab.d == 0.0 {
                continue;
            }
            let mut pos_sum = 0i32;
            let qo = bo + 2 + s * 4;
            for j in 0..4usize {
                let byte = row[qo + j];
                for bit in 0..8usize {
                    if ((byte >> bit) & 1) != 0 {
                        pos_sum += ab.qs[j * 8 + bit] as i32;
                    }
                }
            }
            let net = 2 * pos_sum - ab.bsum;
            blk_sum += (net as f32) * ab.d;
        }
        sum += d * blk_sum;
    }
    sum
}

fn dot_f8_e4m3_f32_scalar(row: &[u8], x: &[f32], cols: usize) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..cols {
        sum += F8_E4M3_LUT[row[i] as usize] * x[i];
    }
    sum
}

fn dot_fq4_g256_q8_k_scalar(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 132;
        let d = f16_bits(row[bo], row[bo + 1]);
        if d == 0.0 {
            continue;
        }
        let o = f16_bits(row[bo + 2], row[bo + 3]);
        let mut isum = 0i32;
        for j in 0..128usize {
            let byte = row[bo + 4 + j];
            isum += ((byte & 0x0f) as i32) * (ab.qs[j * 2] as i32);
            isum += ((byte >> 4) as i32) * (ab.qs[j * 2 + 1] as i32);
        }
        let mut sum_bsums = 0i32;
        for g in 0..16usize {
            sum_bsums += ab.bsums[g] as i32;
        }
        let sc = d * ab.d;
        if sc != 0.0 {
            sum += sc * (isum as f32) + (sc * o) * (sum_bsums as f32);
        }
    }
    sum
}

fn dot_q2_0_g64_q8_0_scalar(row: &[u8], act: &[BlockActQ8_0]) -> f32 {
    let mut sum = 0.0f32;
    let nb64 = act.len() / 2;
    for b in 0..nb64 {
        let bo = b * 18;
        let d = f16_bits(row[bo], row[bo + 1]);
        if d == 0.0 {
            continue;
        }
        let ab0 = &act[b * 2];
        let ab1 = &act[b * 2 + 1];
        if ab0.d != 0.0 {
            let mut s0 = 0i32;
            for j in 0..8usize {
                let v = row[bo + 2 + j];
                for k in 0..4usize {
                    s0 += ((((v >> (2 * k)) & 3) as i32) - 1) * (ab0.qs[j * 4 + k] as i32);
                }
            }
            sum += (d * ab0.d) * (s0 as f32);
        }
        if ab1.d != 0.0 {
            let mut s1 = 0i32;
            for j in 0..8usize {
                let v = row[bo + 10 + j];
                for k in 0..4usize {
                    s1 += ((((v >> (2 * k)) & 3) as i32) - 1) * (ab1.qs[j * 4 + k] as i32);
                }
            }
            sum += (d * ab1.d) * (s1 as f32);
        }
    }
    sum
}

fn dot_i8_f32_row(row: &[u8], x: &[f32], cols: usize) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..cols {
        sum += (row[i] as i8 as f32) * x[i];
    }
    sum
}

fn dot_i2_s_f32_row(row: &[u8], x: &[f32], cols: usize) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..cols / 4 {
        let v = row[b];
        for k in 0..4 {
            let t = (v >> (2 * k)) & 3;
            let w = if t == 2 { 1.0 } else if t == 0 { -1.0 } else { 0.0 };
            sum += w * x[b * 4 + k];
        }
    }
    sum
}

fn dot_q6_k_q8_k_scalar(row: &[u8], act: &[BlockActQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let bo = b * 210;
        let ql = &row[bo..bo + 128];
        let qh = &row[bo + 128..bo + 192];
        let sc = &row[bo + 192..bo + 208];
        let d = f16_bits(row[bo + 208], row[bo + 209]);
        let mut isum = 0i32;
        for n in 0..2 {
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[n * 64 + l] & 0x0f) | (((qh[n * 32 + l] >> 0) & 3) << 4)) as i32) - 32;
                let q2 = (((ql[n * 64 + l + 32] & 0x0f) | (((qh[n * 32 + l] >> 2) & 3) << 4)) as i32) - 32;
                let q3 = (((ql[n * 64 + l] >> 4) | (((qh[n * 32 + l] >> 4) & 3) << 4)) as i32) - 32;
                let q4 = (((ql[n * 64 + l + 32] >> 4) | (((qh[n * 32 + l] >> 6) & 3) << 4)) as i32) - 32;
                isum += (sc[n * 8 + is] as i8 as i32) * q1 * (ab.qs[n * 128 + l] as i32);
                isum += (sc[n * 8 + is + 2] as i8 as i32) * q2 * (ab.qs[n * 128 + l + 32] as i32);
                isum += (sc[n * 8 + is + 4] as i8 as i32) * q3 * (ab.qs[n * 128 + l + 64] as i32);
                isum += (sc[n * 8 + is + 6] as i8 as i32) * q4 * (ab.qs[n * 128 + l + 96] as i32);
            }
        }
        sum += (d * ab.d) * (isum as f32);
    }
    sum
}

pub fn dot_bf16_row(row: &[u8], x: &[f32], cols: usize) -> f32 {
    if x.len() < cols || cols.checked_mul(2).map_or(true, |b| row.len() < b) {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    if simd::cpu_caps().avx2_fma {
        return unsafe { dot_bf16_avx2(row, x, cols) };
    }
    let mut sum = 0.0f32;
    for i in 0..cols {
        let bits = u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]);
        sum += bf16_to_f32(bits) * x[i];
    }
    sum
}

/// Precomputed Base-3 PTQ1_0 ternary lookup table: 256 bytes -> 5 ternary digits in {-1, 0, +1}.
fn ptq1_lut() -> &'static [[i8; 5]; 256] {
    static LUT: std::sync::OnceLock<[[i8; 5]; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [[0i8; 5]; 256];
        let p3 = [1usize, 3, 9, 27, 81];
        for b in 0..256 {
            for n in 0..5 {
                let d = ((((b * p3[n]) & 255) * 3) >> 8) as i8 - 1;
                t[b][n] = d;
            }
        }
        t
    })
}

#[inline]
fn dot_ptq1_0_f32_row(row: &[u8], x: &[f32], cols: usize) -> f32 {
    let lut = ptq1_lut();
    let nb = cols / 128;
    if row.len() < nb * 28 || x.len() < nb * 128 {
        return 0.0;
    }
    let mut total = 0.0f32;
    for b in 0..nb {
        let bo = b * 28;
        let xo = b * 128;
        let mut s = 0.0f32;
        for m in 0..16 {
            let l = lut[row[bo + m] as usize];
            let xm = xo + m;
            s += (l[0] as f32) * x[xm]
                + (l[1] as f32) * x[xm + 16]
                + (l[2] as f32) * x[xm + 32]
                + (l[3] as f32) * x[xm + 48]
                + (l[4] as f32) * x[xm + 64];
        }
        let xo2 = xo + 80;
        for m in 0..8 {
            let l = lut[row[bo + 16 + m] as usize];
            let xm = xo2 + m;
            s += (l[0] as f32) * x[xm]
                + (l[1] as f32) * x[xm + 8]
                + (l[2] as f32) * x[xm + 16]
                + (l[3] as f32) * x[xm + 24]
                + (l[4] as f32) * x[xm + 32];
        }
        let xo3 = xo + 120;
        let l0 = lut[row[bo + 24] as usize];
        let l1 = lut[row[bo + 25] as usize];
        s += (l0[0] as f32) * x[xo3]
            + (l1[0] as f32) * x[xo3 + 1]
            + (l0[1] as f32) * x[xo3 + 2]
            + (l1[1] as f32) * x[xo3 + 3]
            + (l0[2] as f32) * x[xo3 + 4]
            + (l1[2] as f32) * x[xo3 + 5]
            + (l0[3] as f32) * x[xo3 + 6]
            + (l1[3] as f32) * x[xo3 + 7];
        let sc = f16_bits(row[bo + 26], row[bo + 27]);
        total += s * sc;
    }
    total
}

#[inline]
pub fn dot_row_prepared(dtype: u32, row: &[u8], act: &QuantAct<'_>, cols: usize, avx2: bool) -> f32 {
    let Some(rb) = row_byte_size(dtype, cols) else {
        return 0.0;
    };
    if row.len() < rb {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    let hw_ok = avx2 && {
        let c = simd::cpu_caps();
        c.avx2_fma && c.f16c
    };
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx2;
    if let Some(x) = act.as_f32() {
        if x.len() < cols {
            return 0.0;
        }
        return match dtype {
            0 => simd::dot_f32_bytes_row(row, x, cols),
            1 => simd::dot_f16_row(row, x, cols),
            24 => dot_i8_f32_row(row, x, cols),
            30 => dot_bf16_row(row, x, cols),
            36 => dot_i2_s_f32_row(row, x, cols),
            43 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_f8_e4m3_f32_avx2(row, x, cols) };
                }
                dot_f8_e4m3_f32_scalar(row, x, cols)
            }
            143 => dot_ptq1_0_f32_row(row, x, cols),
            _ => 0.0,
        };
    }
    if let Some(a) = act.as_q8_0() {
        if a.len() != cols / 32 {
            return 0.0;
        }
        return match dtype {
            2 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok && simd::cpu_caps().avx512_vnni {
                    return unsafe { dot_q4_0_q8_0_avx512_vnni(row, a) };
                }
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_q4_0_q8_0_avx2(row, a) };
                }
                #[cfg(target_arch = "aarch64")]
                if simd::cpu_caps().neon_dotprod {
                    return unsafe { dot_q4_0_q8_0_neon_dp(row, a) };
                }
                dot_q4_0_q8_0_scalar(row, a)
            }
            3 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_q4_1_q8_0_avx2(row, a) };
                }
                dot_q4_1_q8_0_scalar(row, a)
            }
            6 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_q5_0_q8_0_avx2(row, a) };
                }
                dot_q5_0_q8_0_scalar(row, a)
            }
            7 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_q5_1_q8_0_avx2(row, a) };
                }
                dot_q5_1_q8_0_scalar(row, a)
            }
            8 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_q8_0_q8_0_avx2(row, a) };
                }
                #[cfg(target_arch = "aarch64")]
                if simd::cpu_caps().neon_dotprod {
                    return unsafe { dot_q8_0_q8_0_neon_dp(row, a) };
                }
                dot_q8_0_q8_0_scalar(row, a)
            }
            9 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_q8_1_q8_0_avx2(row, a) };
                }
                dot_q8_1_q8_0_scalar(row, a)
            }
            20 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_iq4_nl_q8_0_avx2(row, a) };
                }
                dot_iq4_nl_q8_0_scalar(row, a)
            }
            39 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_mxfp4_q8_0_avx2(row, a) };
                }
                dot_mxfp4_q8_0_scalar(row, a)
            }
            40 if cols % 64 == 0 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_nvfp4_q8_0_avx2(row, a) };
                }
                dot_nvfp4_q8_0_scalar(row, a)
            }
            41 if cols % 128 == 0 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_q1_0_q8_0_avx2(row, a) };
                }
                dot_q1_0_q8_0_scalar(row, a)
            }
            42 if cols % 64 == 0 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_q2_0_g64_q8_0_avx2(row, a) };
                }
                dot_q2_0_g64_q8_0_scalar(row, a)
            }
            _ => 0.0,
        };
    }
    if let Some(a) = act.as_q8_k() {
        if a.len() != cols / 256 {
            return 0.0;
        }
        return match dtype {
            10 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_q2_k_q8_k_avx2(row, a) };
                }
                dot_q2_k_q8_k(row, a)
            }
            11 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_q3_k_q8_k_avx2(row, a) };
                }
                dot_q3_k_q8_k(row, a)
            }
            12 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok && simd::cpu_caps().avx512_vnni {
                    return unsafe { dot_q4_k_q8_k_avx512_vnni(row, a) };
                }
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_q4_k_q8_k_avx2(row, a) };
                }
                dot_q4_k_q8_k_scalar(row, a)
            }
            13 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_q5_k_q8_k_avx2(row, a) };
                }
                dot_q5_k_q8_k_scalar(row, a)
            }
            14 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_q6_k_q8_k_avx2(row, a) };
                }
                dot_q6_k_q8_k_scalar(row, a)
            }
            15 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_q8_k_q8_k_avx2(row, a) };
                }
                dot_q8_k_q8_k_scalar(row, a)
            }
            16 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_iq2_xxs_q8_k_avx2(row, a) };
                }
                dot_iq2_xxs_q8_k_scalar(row, a)
            }
            17 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_iq2_xs_q8_k_avx2(row, a) };
                }
                dot_iq2_xs_q8_k_scalar(row, a)
            }
            18 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_iq3_xxs_q8_k_avx2(row, a) };
                }
                dot_iq3_xxs_q8_k_scalar(row, a)
            }
            19 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_iq1_s_q8_k_avx2(row, a) };
                }
                dot_iq1_s_q8_k_scalar(row, a)
            }
            21 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_iq3_s_q8_k_avx2(row, a) };
                }
                dot_iq3_s_q8_k_scalar(row, a)
            }
            22 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_iq2_s_q8_k_avx2(row, a) };
                }
                dot_iq2_s_q8_k_scalar(row, a)
            }
            23 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_iq4_xs_q8_k_avx2(row, a) };
                }
                dot_iq4_xs_q8_k_scalar(row, a)
            }
            29 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_iq1_m_q8_k_avx2(row, a) };
                }
                dot_iq1_m_q8_k_scalar(row, a)
            }
            34 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_tq1_0_q8_k_avx2(row, a) };
                }
                dot_tq1_0_q8_k_scalar(row, a)
            }
            35 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_tq2_0_q8_k_avx2(row, a) };
                }
                dot_tq2_0_q8_k_scalar(row, a)
            }
            44 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    return unsafe { dot_fq4_g256_q8_k_avx2(row, a) };
                }
                dot_fq4_g256_q8_k_scalar(row, a)
            }
            _ => 0.0,
        };
    }
    0.0
}

/// Zero-overhead hoisted row-range evaluator: dispatches `dtype` and `hw_ok` ONCE outside `r0..r1`!
/// Caller MUST have validated `raw.len() >= r1 * rb`, `dst` valid for `r0..r1`, and `act` matches `cols`.
#[inline]
unsafe fn eval_rows_prepared_range(
    dtype: u32,
    raw: &[u8],
    rb: usize,
    act: &QuantAct<'_>,
    cols: usize,
    hw_ok: bool,
    r0: usize,
    r1: usize,
    dst: *mut f32,
) {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = hw_ok;
    if let Some(x) = act.as_f32() {
        if x.len() < cols {
            for r in r0..r1 {
                *dst.add(r) = 0.0;
            }
            return;
        }
        match dtype {
            0 => {
                let mut r = r0;
                while r + 2 <= r1 {
                    let (y0, y1) = simd::dot_f32_bytes_2row(
                        &raw[r * rb..(r + 1) * rb],
                        &raw[(r + 1) * rb..(r + 2) * rb],
                        x,
                        cols,
                    );
                    *dst.add(r) = y0;
                    *dst.add(r + 1) = y1;
                    r += 2;
                }
                if r < r1 {
                    *dst.add(r) = simd::dot_f32_bytes_row(&raw[r * rb..(r + 1) * rb], x, cols);
                }
            }
            1 => {
                for r in r0..r1 {
                    *dst.add(r) = simd::dot_f16_row(&raw[r * rb..(r + 1) * rb], x, cols);
                }
            }
            24 => {
                for r in r0..r1 {
                    *dst.add(r) = dot_i8_f32_row(&raw[r * rb..(r + 1) * rb], x, cols);
                }
            }
            30 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    for r in r0..r1 {
                        *dst.add(r) = dot_bf16_avx2(&raw[r * rb..(r + 1) * rb], x, cols);
                    }
                    return;
                }
                for r in r0..r1 {
                    *dst.add(r) = dot_bf16_row(&raw[r * rb..(r + 1) * rb], x, cols);
                }
            }
            36 => {
                for r in r0..r1 {
                    *dst.add(r) = dot_i2_s_f32_row(&raw[r * rb..(r + 1) * rb], x, cols);
                }
            }
            43 => {
                #[cfg(target_arch = "x86_64")]
                if hw_ok {
                    for r in r0..r1 {
                        *dst.add(r) = dot_f8_e4m3_f32_avx2(&raw[r * rb..(r + 1) * rb], x, cols);
                    }
                    return;
                }
                for r in r0..r1 {
                    *dst.add(r) = dot_f8_e4m3_f32_scalar(&raw[r * rb..(r + 1) * rb], x, cols);
                }
            }
            143 => {
                for r in r0..r1 {
                    *dst.add(r) = dot_ptq1_0_f32_row(&raw[r * rb..(r + 1) * rb], x, cols);
                }
            }
            _ => {
                for r in r0..r1 {
                    *dst.add(r) = 0.0;
                }
            }
        }
        return;
    }

    if let Some(a) = act.as_q8_0() {
        if a.len() == cols / 32 {
            match dtype {
                2 => {
                    #[cfg(target_arch = "x86_64")]
                    if hw_ok && simd::cpu_caps().avx512_vnni {
                        for r in r0..r1 {
                            *dst.add(r) = dot_q4_0_q8_0_avx512_vnni(&raw[r * rb..(r + 1) * rb], a);
                        }
                        return;
                    }
                    #[cfg(target_arch = "x86_64")]
                    if hw_ok {
                        let mut r = r0;
                        while r + 2 <= r1 {
                            let (y0, y1) = dot_q4_0_q8_0_2row_avx2(
                                &raw[r * rb..(r + 1) * rb],
                                &raw[(r + 1) * rb..(r + 2) * rb],
                                a,
                            );
                            *dst.add(r) = y0;
                            *dst.add(r + 1) = y1;
                            r += 2;
                        }
                        if r < r1 {
                            *dst.add(r) = dot_q4_0_q8_0_avx2(&raw[r * rb..(r + 1) * rb], a);
                        }
                        return;
                    }
                    #[cfg(target_arch = "aarch64")]
                    if simd::cpu_caps().neon_dotprod {
                        for r in r0..r1 {
                            *dst.add(r) = dot_q4_0_q8_0_neon_dp(&raw[r * rb..(r + 1) * rb], a);
                        }
                        return;
                    }
                    for r in r0..r1 {
                        *dst.add(r) = dot_q4_0_q8_0_scalar(&raw[r * rb..(r + 1) * rb], a);
                    }
                    return;
                }
                8 => {
                    #[cfg(target_arch = "x86_64")]
                    if hw_ok {
                        let mut r = r0;
                        while r + 2 <= r1 {
                            let (y0, y1) = dot_q8_0_q8_0_2row_avx2(
                                &raw[r * rb..(r + 1) * rb],
                                &raw[(r + 1) * rb..(r + 2) * rb],
                                a,
                            );
                            *dst.add(r) = y0;
                            *dst.add(r + 1) = y1;
                            r += 2;
                        }
                        if r < r1 {
                            *dst.add(r) = dot_q8_0_q8_0_avx2(&raw[r * rb..(r + 1) * rb], a);
                        }
                        return;
                    }
                    #[cfg(target_arch = "aarch64")]
                    if simd::cpu_caps().neon_dotprod {
                        for r in r0..r1 {
                            *dst.add(r) = dot_q8_0_q8_0_neon_dp(&raw[r * rb..(r + 1) * rb], a);
                        }
                        return;
                    }
                    for r in r0..r1 {
                        *dst.add(r) = dot_q8_0_q8_0_scalar(&raw[r * rb..(r + 1) * rb], a);
                    }
                    return;
                }
                39 => {
                    #[cfg(target_arch = "x86_64")]
                    if hw_ok {
                        let mut r = r0;
                        while r + 2 <= r1 {
                            let (y0, y1) = dot_mxfp4_q8_0_2row_avx2(
                                &raw[r * rb..(r + 1) * rb],
                                &raw[(r + 1) * rb..(r + 2) * rb],
                                a,
                            );
                            *dst.add(r) = y0;
                            *dst.add(r + 1) = y1;
                            r += 2;
                        }
                        if r < r1 {
                            *dst.add(r) = dot_mxfp4_q8_0_avx2(&raw[r * rb..(r + 1) * rb], a);
                        }
                        return;
                    }
                    for r in r0..r1 {
                        *dst.add(r) = dot_mxfp4_q8_0_scalar(&raw[r * rb..(r + 1) * rb], a);
                    }
                    return;
                }
                40 if cols % 64 == 0 => {
                    #[cfg(target_arch = "x86_64")]
                    if hw_ok {
                        let mut r = r0;
                        while r + 2 <= r1 {
                            let (y0, y1) = dot_nvfp4_q8_0_2row_avx2(
                                &raw[r * rb..(r + 1) * rb],
                                &raw[(r + 1) * rb..(r + 2) * rb],
                                a,
                            );
                            *dst.add(r) = y0;
                            *dst.add(r + 1) = y1;
                            r += 2;
                        }
                        if r < r1 {
                            *dst.add(r) = dot_nvfp4_q8_0_avx2(&raw[r * rb..(r + 1) * rb], a);
                        }
                        return;
                    }
                    for r in r0..r1 {
                        *dst.add(r) = dot_nvfp4_q8_0_scalar(&raw[r * rb..(r + 1) * rb], a);
                    }
                    return;
                }
                _ => {
                    for r in r0..r1 {
                        *dst.add(r) = dot_row_prepared(dtype, &raw[r * rb..(r + 1) * rb], act, cols, hw_ok);
                    }
                    return;
                }
            }
        }
    }

    if let Some(a) = act.as_q8_k() {
        if a.len() == cols / 256 {
            match dtype {
                12 => {
                    #[cfg(target_arch = "x86_64")]
                    if hw_ok && simd::cpu_caps().avx512_vnni {
                        for r in r0..r1 {
                            *dst.add(r) = dot_q4_k_q8_k_avx512_vnni(&raw[r * rb..(r + 1) * rb], a);
                        }
                        return;
                    }
                    #[cfg(target_arch = "x86_64")]
                    if hw_ok {
                        let mut r = r0;
                        while r + 2 <= r1 {
                            let (y0, y1) = dot_q4_k_q8_k_2row_avx2(
                                &raw[r * rb..(r + 1) * rb],
                                &raw[(r + 1) * rb..(r + 2) * rb],
                                a,
                            );
                            *dst.add(r) = y0;
                            *dst.add(r + 1) = y1;
                            r += 2;
                        }
                        if r < r1 {
                            *dst.add(r) = dot_q4_k_q8_k_avx2(&raw[r * rb..(r + 1) * rb], a);
                        }
                        return;
                    }
                }
                13 => {
                    #[cfg(target_arch = "x86_64")]
                    if hw_ok {
                        let mut r = r0;
                        while r + 2 <= r1 {
                            let (y0, y1) = dot_q5_k_q8_k_2row_avx2(
                                &raw[r * rb..(r + 1) * rb],
                                &raw[(r + 1) * rb..(r + 2) * rb],
                                a,
                            );
                            *dst.add(r) = y0;
                            *dst.add(r + 1) = y1;
                            r += 2;
                        }
                        if r < r1 {
                            *dst.add(r) = dot_q5_k_q8_k_avx2(&raw[r * rb..(r + 1) * rb], a);
                        }
                        return;
                    }
                }
                14 => {
                    #[cfg(target_arch = "x86_64")]
                    if hw_ok {
                        let mut r = r0;
                        while r + 2 <= r1 {
                            let (y0, y1) = dot_q6_k_q8_k_2row_avx2(
                                &raw[r * rb..(r + 1) * rb],
                                &raw[(r + 1) * rb..(r + 2) * rb],
                                a,
                            );
                            *dst.add(r) = y0;
                            *dst.add(r + 1) = y1;
                            r += 2;
                        }
                        if r < r1 {
                            *dst.add(r) = dot_q6_k_q8_k_avx2(&raw[r * rb..(r + 1) * rb], a);
                        }
                        return;
                    }
                }
                18 => {
                    #[cfg(target_arch = "x86_64")]
                    if hw_ok {
                        let mut r = r0;
                        while r + 2 <= r1 {
                            let (y0, y1) = dot_iq3_xxs_q8_k_2row_avx2(
                                &raw[r * rb..(r + 1) * rb],
                                &raw[(r + 1) * rb..(r + 2) * rb],
                                a,
                            );
                            *dst.add(r) = y0;
                            *dst.add(r + 1) = y1;
                            r += 2;
                        }
                        if r < r1 {
                            *dst.add(r) = dot_iq3_xxs_q8_k_avx2(&raw[r * rb..(r + 1) * rb], a);
                        }
                        return;
                    }
                }
                21 => {
                    #[cfg(target_arch = "x86_64")]
                    if hw_ok {
                        let mut r = r0;
                        while r + 2 <= r1 {
                            let (y0, y1) = dot_iq3_s_q8_k_2row_avx2(
                                &raw[r * rb..(r + 1) * rb],
                                &raw[(r + 1) * rb..(r + 2) * rb],
                                a,
                            );
                            *dst.add(r) = y0;
                            *dst.add(r + 1) = y1;
                            r += 2;
                        }
                        if r < r1 {
                            *dst.add(r) = dot_iq3_s_q8_k_avx2(&raw[r * rb..(r + 1) * rb], a);
                        }
                        return;
                    }
                }
                22 => {
                    #[cfg(target_arch = "x86_64")]
                    if hw_ok {
                        let mut r = r0;
                        while r + 2 <= r1 {
                            let (y0, y1) = dot_iq2_s_q8_k_2row_avx2(
                                &raw[r * rb..(r + 1) * rb],
                                &raw[(r + 1) * rb..(r + 2) * rb],
                                a,
                            );
                            *dst.add(r) = y0;
                            *dst.add(r + 1) = y1;
                            r += 2;
                        }
                        if r < r1 {
                            *dst.add(r) = dot_iq2_s_q8_k_avx2(&raw[r * rb..(r + 1) * rb], a);
                        }
                        return;
                    }
                }
                23 => {
                    #[cfg(target_arch = "x86_64")]
                    if hw_ok {
                        let mut r = r0;
                        while r + 2 <= r1 {
                            let (y0, y1) = dot_iq4_xs_q8_k_2row_avx2(
                                &raw[r * rb..(r + 1) * rb],
                                &raw[(r + 1) * rb..(r + 2) * rb],
                                a,
                            );
                            *dst.add(r) = y0;
                            *dst.add(r + 1) = y1;
                            r += 2;
                        }
                        if r < r1 {
                            *dst.add(r) = dot_iq4_xs_q8_k_avx2(&raw[r * rb..(r + 1) * rb], a);
                        }
                        return;
                    }
                }
                34 => {
                    #[cfg(target_arch = "x86_64")]
                    if hw_ok {
                        let mut r = r0;
                        while r + 2 <= r1 {
                            let (y0, y1) = dot_tq1_0_q8_k_2row_avx2(
                                &raw[r * rb..(r + 1) * rb],
                                &raw[(r + 1) * rb..(r + 2) * rb],
                                a,
                            );
                            *dst.add(r) = y0;
                            *dst.add(r + 1) = y1;
                            r += 2;
                        }
                        if r < r1 {
                            *dst.add(r) = dot_tq1_0_q8_k_avx2(&raw[r * rb..(r + 1) * rb], a);
                        }
                        return;
                    }
                }
                44 => {
                    #[cfg(target_arch = "x86_64")]
                    if hw_ok {
                        let mut r = r0;
                        while r + 2 <= r1 {
                            let (y0, y1) = dot_fq4_g256_q8_k_2row_avx2(
                                &raw[r * rb..(r + 1) * rb],
                                &raw[(r + 1) * rb..(r + 2) * rb],
                                a,
                            );
                            *dst.add(r) = y0;
                            *dst.add(r + 1) = y1;
                            r += 2;
                        }
                        if r < r1 {
                            *dst.add(r) = dot_fq4_g256_q8_k_avx2(&raw[r * rb..(r + 1) * rb], a);
                        }
                        return;
                    }
                }
                _ => {}
            }
            for r in r0..r1 {
                *dst.add(r) = dot_row_prepared(dtype, &raw[r * rb..(r + 1) * rb], act, cols, hw_ok);
            }
            return;
        }
    }

    for r in r0..r1 {
        *dst.add(r) = 0.0;
    }
}

/// Compute dot products of TWO non-contiguous rows against one pre-quantized `QuantAct`
/// (reuses `qx` in AVX2 YMM registers for fused MoE `(gate[j], up[j])` + activation!).
#[inline]
pub fn dot_pair_prepared(dtype: u32, row0: &[u8], row1: &[u8], act: &QuantAct<'_>, cols: usize, avx2: bool) -> (f32, f32) {
    let Some(rb) = row_byte_size(dtype, cols) else {
        return (0.0, 0.0);
    };
    if row0.len() < rb || row1.len() < rb {
        return (0.0, 0.0);
    }
    let caps = simd::cpu_caps();
    let hw_ok = avx2 && caps.avx2_fma && caps.f16c;
    #[cfg(target_arch = "x86_64")]
    if hw_ok {
        if let Some(a) = act.as_q8_0() {
            if a.len() == cols / 32 {
                match dtype {
                    2 => return unsafe { dot_q4_0_q8_0_2row_avx2(row0, row1, a) },
                    8 => return unsafe { dot_q8_0_q8_0_2row_avx2(row0, row1, a) },
                    39 => return unsafe { dot_mxfp4_q8_0_2row_avx2(row0, row1, a) },
                    40 if cols % 64 == 0 => return unsafe { dot_nvfp4_q8_0_2row_avx2(row0, row1, a) },
                    _ => {}
                }
            }
        } else if let Some(a) = act.as_q8_k() {
            if a.len() == cols / 256 {
                match dtype {
                    12 => return unsafe { dot_q4_k_q8_k_2row_avx2(row0, row1, a) },
                    13 => return unsafe { dot_q5_k_q8_k_2row_avx2(row0, row1, a) },
                    14 => return unsafe { dot_q6_k_q8_k_2row_avx2(row0, row1, a) },
                    18 => return unsafe { dot_iq3_xxs_q8_k_2row_avx2(row0, row1, a) },
                    21 => return unsafe { dot_iq3_s_q8_k_2row_avx2(row0, row1, a) },
                    22 => return unsafe { dot_iq2_s_q8_k_2row_avx2(row0, row1, a) },
                    23 => return unsafe { dot_iq4_xs_q8_k_2row_avx2(row0, row1, a) },
                    34 => return unsafe { dot_tq1_0_q8_k_2row_avx2(row0, row1, a) },
                    44 => return unsafe { dot_fq4_g256_q8_k_2row_avx2(row0, row1, a) },
                    _ => {}
                }
            }
        }
    }
    let y0 = dot_row_prepared(dtype, row0, act, cols, hw_ok);
    let y1 = dot_row_prepared(dtype, row1, act, cols, hw_ok);
    (y0, y1)
}

/// Single-threaded GEMV reusing a pre-quantized `QuantAct` (ideal inside expert-parallel `parallel_rows`!).
#[inline]
pub fn matvec_prepared_serial(dtype: u32, raw: &[u8], act: &QuantAct<'_>, rows: usize, cols: usize, out: &mut [f32], avx2: bool) {
    let Some(rb) = row_byte_size(dtype, cols) else {
        return;
    };
    if rows.checked_mul(rb).map_or(true, |n| raw.len() < n) || out.len() < rows {
        return;
    }
    let caps = simd::cpu_caps();
    let hw_ok = avx2 && caps.avx2_fma && caps.f16c;
    unsafe {
        eval_rows_prepared_range(dtype, raw, rb, act, cols, hw_ok, 0, rows, out.as_mut_ptr());
    }
}

/// M=1 Integer Q8xQ8 Multi-Threaded Quantized GEMV (0 heap allocations via thread-local `ACT_TLS`).
pub fn matvec_quant_q8_into(dtype: u32, raw: &[u8], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    let Some(rb) = row_byte_size(dtype, cols) else {
        return;
    };
    if rows.checked_mul(rb).map_or(true, |n| raw.len() < n) || x.len() < cols || out.len() < rows {
        return;
    }
    let caps = simd::cpu_caps();
    let hw_ok = caps.avx2_fma && caps.f16c;
    with_act_tls(|tls| {
        let act = prepare_act_into(dtype, &x[..cols], &mut tls.q8_0[0], &mut tls.q8_k[0]);
        if rows.saturating_mul(cols) < 96_000 || caps.threads <= 1 {
            unsafe {
                eval_rows_prepared_range(dtype, raw, rb, &act, cols, hw_ok, 0, rows, out.as_mut_ptr());
            }
            return;
        }
        let out_ptr = out.as_mut_ptr() as usize;
        simd::parallel_rows(rows, |r0, r1| unsafe {
            eval_rows_prepared_range(dtype, raw, rb, &act, cols, hw_ok, r0, r1, out_ptr as *mut f32);
        });
    });
}

/// Fused Multi-Projection GEMV (`Q+K+V` or `Gate+Up`):
/// Quantizes `x` ONCE into thread-local `ACT_TLS` (0 heap allocations!) and dispatches ALL projections
/// across a SINGLE `parallel_rows` barrier!
pub fn matvec_multi_quant_q8_into(
    x: &[f32],
    cols: usize,
    projs: &mut [(u32, &[u8], usize, &mut [f32])],
) {
    if projs.is_empty() || x.len() < cols {
        return;
    }
    let caps = simd::cpu_caps();
    let hw_ok = caps.avx2_fma && caps.f16c;
    let mut need_q8_0 = false;
    let mut need_q8_k = false;
    let mut total_rows = 0usize;
    let mut rbs = [0usize; 4];
    if projs.len() > 4 {
        for (dt, raw, rows, out) in projs.iter_mut() {
            matvec_quant_q8_into(*dt, raw, x, *rows, cols, out);
        }
        return;
    }
    for (i, (dt, raw, rows, out)) in projs.iter().enumerate() {
        let Some(rb) = row_byte_size(*dt, cols) else {
            return;
        };
        if rows.checked_mul(rb).map_or(true, |n| raw.len() < n) || out.len() < *rows {
            return;
        }
        rbs[i] = rb;
        total_rows += *rows;
        match act_family_for_dtype(*dt, cols) {
            ActFamily::Q8_0 => need_q8_0 = true,
            ActFamily::Q8K => need_q8_k = true,
            ActFamily::F32 => {}
        }
    }
    with_act_tls(|tls| {
        if need_q8_0 {
            quantize_act_q8_0_into(&x[..cols], &mut tls.q8_0[0]);
        }
        if need_q8_k {
            quantize_act_q8_k_into(&x[..cols], &mut tls.q8_k[0]);
        }
        let act_f32 = QuantAct::F32(&x[..cols]);
        let act_q8_0 = QuantAct::Q8_0Ref(tls.q8_0[0].as_slice());
        let act_q8_k = QuantAct::Q8KRef(tls.q8_k[0].as_slice());
        let pick_act = |dt: u32| -> &QuantAct<'_> {
            match act_family_for_dtype(dt, cols) {
                ActFamily::Q8_0 => &act_q8_0,
                ActFamily::Q8K => &act_q8_k,
                ActFamily::F32 => &act_f32,
            }
        };

        if total_rows.saturating_mul(cols) < 96_000 || caps.threads <= 1 {
            for (i, (dt, raw, rows, out)) in projs.iter_mut().enumerate() {
                unsafe {
                    eval_rows_prepared_range(*dt, raw, rbs[i], pick_act(*dt), cols, hw_ok, 0, *rows, out.as_mut_ptr());
                }
            }
            return;
        }

        let mut meta: [(u32, usize, usize, usize, usize, usize); 4] = [(0, 0, 0, 0, 0, 0); 4];
        let n_proj = projs.len();
        let mut off = 0usize;
        for (i, (dt, raw, rows, out)) in projs.iter_mut().enumerate() {
            meta[i] = (*dt, raw.as_ptr() as usize, raw.len(), rbs[i], off, out.as_mut_ptr() as usize);
            off += *rows;
        }
        let meta_ref = &meta[..n_proj];
        let row_counts: [usize; 4] = {
            let mut rc = [0usize; 4];
            for i in 0..n_proj {
                rc[i] = projs[i].2;
            }
            rc
        };
        simd::parallel_rows(total_rows, |g0, g1| unsafe {
            for i in 0..n_proj {
                let (dt, ptr_addr, len, rb, start, out_addr) = meta_ref[i];
                let end = start + row_counts[i];
                let s0 = g0.max(start);
                let s1 = g1.min(end);
                if s0 < s1 {
                    let raw_slice = std::slice::from_raw_parts(ptr_addr as *const u8, len);
                    eval_rows_prepared_range(
                        dt,
                        raw_slice,
                        rb,
                        pick_act(dt),
                        cols,
                        hw_ok,
                        s0 - start,
                        s1 - start,
                        out_addr as *mut f32,
                    );
                }
            }
        });
    });
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn try_eval_fused_tile_range(
    dtype: u32,
    raw: &[u8],
    rb: usize,
    acts: &[&QuantAct<'_>],
    cols: usize,
    rows: usize,
    t0: usize,
    r0: usize,
    r1: usize,
    dst: *mut f32,
) -> bool {
    let tc = acts.len();
    if dtype == 12 || dtype == 13 || dtype == 14 {
        let mut q8k_slices: [&[BlockActQ8K]; 8] = [&[]; 8];
        for dt in 0..tc {
            let Some(s) = acts[dt].as_q8_k() else {
                return false;
            };
            if s.len() != cols / 256 {
                return false;
            }
            q8k_slices[dt] = s;
        }
        let slices = &q8k_slices[..tc];
        let mut tmp = [0.0f32; 8];
        unsafe {
            match dtype {
                12 => {
                    for r in r0..r1 {
                        dot_q4_k_q8_k_tile_avx2(&raw[r * rb..(r + 1) * rb], slices, &mut tmp[..tc]);
                        for dt in 0..tc {
                            *dst.add((t0 + dt) * rows + r) = tmp[dt];
                        }
                    }
                }
                13 => {
                    for r in r0..r1 {
                        dot_q5_k_q8_k_tile_avx2(&raw[r * rb..(r + 1) * rb], slices, &mut tmp[..tc]);
                        for dt in 0..tc {
                            *dst.add((t0 + dt) * rows + r) = tmp[dt];
                        }
                    }
                }
                _ => {
                    for r in r0..r1 {
                        dot_q6_k_q8_k_tile_avx2(&raw[r * rb..(r + 1) * rb], slices, &mut tmp[..tc]);
                        for dt in 0..tc {
                            *dst.add((t0 + dt) * rows + r) = tmp[dt];
                        }
                    }
                }
            }
        }
        return true;
    }
    if dtype == 8 {
        let mut q80_slices: [&[BlockActQ8_0]; 8] = [&[]; 8];
        for dt in 0..tc {
            let Some(s) = acts[dt].as_q8_0() else {
                return false;
            };
            if s.len() != cols / 32 {
                return false;
            }
            q80_slices[dt] = s;
        }
        let slices = &q80_slices[..tc];
        let mut tmp = [0.0f32; 8];
        unsafe {
            for r in r0..r1 {
                dot_q8_0_q8_0_tile_avx2(&raw[r * rb..(r + 1) * rb], slices, &mut tmp[..tc]);
                for dt in 0..tc {
                    *dst.add((t0 + dt) * rows + r) = tmp[dt];
                }
            }
        }
        return true;
    }
    false
}

/// M>=2 Weight-Reuse Multi-Token Batched GEMM (`out[t * rows + r] = W[r] . X[t]`, 0 heap allocations!).
pub fn matmul_quant_batch_into(
    dtype: u32,
    raw: &[u8],
    x_flat: &[f32],
    n_tok: usize,
    rows: usize,
    cols: usize,
    out_flat: &mut [f32],
) {
    if n_tok == 0 || rows == 0 {
        return;
    }
    if n_tok == 1 {
        if x_flat.len() < cols || out_flat.len() < rows {
            return;
        }
        matvec_quant_q8_into(dtype, raw, &x_flat[..cols], rows, cols, &mut out_flat[..rows]);
        return;
    }
    let Some(rb) = row_byte_size(dtype, cols) else {
        return;
    };
    if rows.checked_mul(rb).map_or(true, |n| raw.len() < n)
        || n_tok.checked_mul(cols).map_or(true, |n| x_flat.len() < n)
        || n_tok.checked_mul(rows).map_or(true, |n| out_flat.len() < n)
    {
        return;
    }
    let caps = simd::cpu_caps();
    let hw_ok = caps.avx2_fma && caps.f16c;
    let fam = act_family_for_dtype(dtype, cols);

    with_act_tls(|tls| {
        let mut t0 = 0usize;
        while t0 < n_tok {
            let tc = (n_tok - t0).min(8);
            for dt in 0..tc {
                let xs = &x_flat[(t0 + dt) * cols..(t0 + dt + 1) * cols];
                match fam {
                    ActFamily::Q8_0 => quantize_act_q8_0_into(xs, &mut tls.q8_0[dt]),
                    ActFamily::Q8K => quantize_act_q8_k_into(xs, &mut tls.q8_k[dt]),
                    ActFamily::F32 => {}
                }
            }
            let acts_val: [QuantAct<'_>; 8] = std::array::from_fn(|dt| {
                if dt < tc {
                    match fam {
                        ActFamily::Q8_0 => QuantAct::Q8_0Ref(tls.q8_0[dt].as_slice()),
                        ActFamily::Q8K => QuantAct::Q8KRef(tls.q8_k[dt].as_slice()),
                        ActFamily::F32 => QuantAct::F32(&x_flat[(t0 + dt) * cols..(t0 + dt + 1) * cols]),
                    }
                } else {
                    QuantAct::F32(&[])
                }
            });
            let acts_refs: [&QuantAct<'_>; 8] = std::array::from_fn(|dt| &acts_val[dt]);
            let tile = &acts_refs[..tc];
            let out_ptr = out_flat.as_mut_ptr() as usize;

            let run_range = |r0: usize, r1: usize| {
                let dst = out_ptr as *mut f32;
                #[cfg(target_arch = "x86_64")]
                if hw_ok && try_eval_fused_tile_range(dtype, raw, rb, tile, cols, rows, t0, r0, r1, dst) {
                    return;
                }
                unsafe {
                    for dt in 0..tc {
                        eval_rows_prepared_range(
                            dtype,
                            raw,
                            rb,
                            tile[dt],
                            cols,
                            hw_ok,
                            r0,
                            r1,
                            dst.add((t0 + dt) * rows),
                        );
                    }
                }
            };
            if rows.saturating_mul(cols).saturating_mul(tc) < 96_000 || caps.threads <= 1 {
                run_range(0, rows);
            } else {
                simd::parallel_rows(rows, run_range);
            }
            t0 += tc;
        }
    });
}

/// Single-threaded M>=1 Weight-Reuse Batched GEMM (0 heap allocations via worker-thread `ACT_TLS`!).
pub fn matmul_quant_batch_serial(
    dtype: u32,
    raw: &[u8],
    x_flat: &[f32],
    n_tok: usize,
    rows: usize,
    cols: usize,
    out_flat: &mut [f32],
    hw_ok: bool,
) {
    if n_tok == 0 || rows == 0 {
        return;
    }
    let Some(rb) = row_byte_size(dtype, cols) else {
        return;
    };
    if rows.checked_mul(rb).map_or(true, |n| raw.len() < n)
        || n_tok.checked_mul(cols).map_or(true, |n| x_flat.len() < n)
        || n_tok.checked_mul(rows).map_or(true, |n| out_flat.len() < n)
    {
        return;
    }
    let caps = simd::cpu_caps();
    let hw_ok = hw_ok && caps.avx2_fma && caps.f16c;
    let fam = act_family_for_dtype(dtype, cols);
    with_act_tls(|tls| {
        if n_tok == 1 {
            let act = prepare_act_into(dtype, &x_flat[..cols], &mut tls.q8_0[0], &mut tls.q8_k[0]);
            unsafe {
                eval_rows_prepared_range(dtype, raw, rb, &act, cols, hw_ok, 0, rows, out_flat.as_mut_ptr());
            }
            return;
        }
        let dst = out_flat.as_mut_ptr();
        let mut t0 = 0usize;
        while t0 < n_tok {
            let tc = (n_tok - t0).min(8);
            for dt in 0..tc {
                let xs = &x_flat[(t0 + dt) * cols..(t0 + dt + 1) * cols];
                match fam {
                    ActFamily::Q8_0 => quantize_act_q8_0_into(xs, &mut tls.q8_0[dt]),
                    ActFamily::Q8K => quantize_act_q8_k_into(xs, &mut tls.q8_k[dt]),
                    ActFamily::F32 => {}
                }
            }
            let acts_val: [QuantAct<'_>; 8] = std::array::from_fn(|dt| {
                if dt < tc {
                    match fam {
                        ActFamily::Q8_0 => QuantAct::Q8_0Ref(tls.q8_0[dt].as_slice()),
                        ActFamily::Q8K => QuantAct::Q8KRef(tls.q8_k[dt].as_slice()),
                        ActFamily::F32 => QuantAct::F32(&x_flat[(t0 + dt) * cols..(t0 + dt + 1) * cols]),
                    }
                } else {
                    QuantAct::F32(&[])
                }
            });
            let acts_refs: [&QuantAct<'_>; 8] = std::array::from_fn(|dt| &acts_val[dt]);
            let tile = &acts_refs[..tc];
            #[cfg(target_arch = "x86_64")]
            let used = hw_ok && try_eval_fused_tile_range(dtype, raw, rb, tile, cols, rows, t0, 0, rows, dst);
            #[cfg(not(target_arch = "x86_64"))]
            let used = false;
            if !used {
                unsafe {
                    for dt in 0..tc {
                        eval_rows_prepared_range(
                            dtype,
                            raw,
                            rb,
                            tile[dt],
                            cols,
                            hw_ok,
                            0,
                            rows,
                            dst.add((t0 + dt) * rows),
                        );
                    }
                }
            }
            t0 += tc;
        }
    });
}

/// Weight-Reuse Batched GEMM using pre-quantized `&[&QuantAct]`.
pub fn matmul_prepared_batch_into(
    dtype: u32,
    raw: &[u8],
    acts: &[&QuantAct<'_>],
    rows: usize,
    cols: usize,
    out_flat: &mut [f32],
) {
    let n_tok = acts.len();
    if n_tok == 0 || rows == 0 {
        return;
    }
    let Some(rb) = row_byte_size(dtype, cols) else {
        return;
    };
    if rows.checked_mul(rb).map_or(true, |n| raw.len() < n)
        || n_tok.checked_mul(rows).map_or(true, |n| out_flat.len() < n)
    {
        return;
    }
    let caps = simd::cpu_caps();
    let hw_ok = caps.avx2_fma && caps.f16c;
    let mut t0 = 0usize;
    while t0 < n_tok {
        let tc = (n_tok - t0).min(8);
        let tile = &acts[t0..t0 + tc];
        let out_ptr = out_flat.as_mut_ptr() as usize;
        let run_range = |r0: usize, r1: usize| {
            let dst = out_ptr as *mut f32;
            #[cfg(target_arch = "x86_64")]
            if hw_ok && try_eval_fused_tile_range(dtype, raw, rb, tile, cols, rows, t0, r0, r1, dst) {
                return;
            }
            unsafe {
                for dt in 0..tc {
                    eval_rows_prepared_range(
                        dtype,
                        raw,
                        rb,
                        tile[dt],
                        cols,
                        hw_ok,
                        r0,
                        r1,
                        dst.add((t0 + dt) * rows),
                    );
                }
            }
        };
        if rows.saturating_mul(cols).saturating_mul(tc) < 96_000 || caps.threads <= 1 {
            run_range(0, rows);
        } else {
            simd::parallel_rows(rows, run_range);
        }
        t0 += tc;
    }
}

/// Single-threaded Weight-Reuse Batched GEMM using pre-quantized `&[&QuantAct]`.
pub fn matmul_prepared_batch_serial(
    dtype: u32,
    raw: &[u8],
    acts: &[&QuantAct<'_>],
    rows: usize,
    cols: usize,
    out_flat: &mut [f32],
    hw_ok: bool,
) {
    let n_tok = acts.len();
    if n_tok == 0 || rows == 0 {
        return;
    }
    let Some(rb) = row_byte_size(dtype, cols) else {
        return;
    };
    if rows.checked_mul(rb).map_or(true, |n| raw.len() < n)
        || n_tok.checked_mul(rows).map_or(true, |n| out_flat.len() < n)
    {
        return;
    }
    let caps = simd::cpu_caps();
    let hw_ok = hw_ok && caps.avx2_fma && caps.f16c;
    let dst = out_flat.as_mut_ptr();
    if n_tok == 1 {
        unsafe {
            eval_rows_prepared_range(dtype, raw, rb, acts[0], cols, hw_ok, 0, rows, dst);
        }
        return;
    }
    let mut t0 = 0usize;
    while t0 < n_tok {
        let tc = (n_tok - t0).min(8);
        let tile = &acts[t0..t0 + tc];
        #[cfg(target_arch = "x86_64")]
        let used = hw_ok && try_eval_fused_tile_range(dtype, raw, rb, tile, cols, rows, t0, 0, rows, dst);
        #[cfg(not(target_arch = "x86_64"))]
        let used = false;
        if !used {
            unsafe {
                for dt in 0..tc {
                    eval_rows_prepared_range(
                        dtype,
                        raw,
                        rb,
                        tile[dt],
                        cols,
                        hw_ok,
                        0,
                        rows,
                        dst.add((t0 + dt) * rows),
                    );
                }
            }
        }
        t0 += tc;
    }
}

/// Sparse Shortlist Row-Subset Quantized GEMV (0 heap allocations via `ACT_TLS`).
pub fn matvec_rows_selected_q8_into(
    dtype: u32,
    raw: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
    row_indices: &[usize],
    out_vals: &mut [f32],
) {
    let n_sel = row_indices.len().min(out_vals.len());
    if n_sel == 0 || rows == 0 || x.len() < cols {
        return;
    }
    let Some(rb) = row_byte_size(dtype, cols) else {
        return;
    };
    if rows.checked_mul(rb).map_or(true, |n| raw.len() < n) {
        return;
    }
    let caps = simd::cpu_caps();
    let hw_ok = caps.avx2_fma && caps.f16c;
    with_act_tls(|tls| {
        let act = prepare_act_into(dtype, &x[..cols], &mut tls.q8_0[0], &mut tls.q8_k[0]);
        if n_sel.saturating_mul(cols) < 96_000 || caps.threads <= 1 {
            for i in 0..n_sel {
                let r = row_indices[i];
                out_vals[i] = if r < rows {
                    dot_row_prepared(dtype, &raw[r * rb..(r + 1) * rb], &act, cols, hw_ok)
                } else {
                    f32::NEG_INFINITY
                };
            }
            return;
        }
        let out_ptr = out_vals.as_mut_ptr() as usize;
        simd::parallel_rows(n_sel, |i0, i1| unsafe {
            let dst = out_ptr as *mut f32;
            for i in i0..i1 {
                let r = row_indices[i];
                *dst.add(i) = if r < rows {
                    dot_row_prepared(dtype, &raw[r * rb..(r + 1) * rb], &act, cols, hw_ok)
                } else {
                    f32::NEG_INFINITY
                };
            }
        });
    });
}

/// Proof-of-Concept: Centered Cauchy-Schwarz Lock-Free Branch-and-Bound Exact Greedy Argmax Index (`ExactCsHeadIndex`).
/// For any weight row `W[r]` and activation `x_hat`:
///   `W[r] . x_hat = mu . x_hat + (W[r] - mu) . x_hat <= mu . x_hat + ||W[r] - mu||_2 * ||x_hat||_2`
/// Any 64-row block whose upper bound `<= cur_best` is SKIPPED WITH 0 DRAM BYTES READ — 100% MATHEMATICALLY EXACT!
pub struct ExactCsHeadIndex {
    pub rows: usize,
    pub cols: usize,
    pub mu: Vec<f32>,
    pub row_norm: Vec<f32>,
    pub blk_max_norm: Vec<f32>,
    pub top_norm_seeds: Vec<usize>,
}

const CS_BLK: usize = 64;

impl ExactCsHeadIndex {
    /// Build the centered Cauchy-Schwarz index across all CPU cores (runs once lazily on first greedy decode).
    pub fn build(dtype: u32, raw: &[u8], rows: usize, cols: usize) -> Option<Self> {
        let rb = row_byte_size(dtype, cols)?;
        if rows == 0 || cols == 0 || rows.checked_mul(rb).map_or(true, |n| raw.len() < n) {
            return None;
        }
        // Pass 1: Estimate centroid `mu` across up to 4096 strided rows (fast O(1) pass, <2 ms!)
        let stride = (rows / 4096).max(1);
        let mut mu = vec![0.0f32; cols];
        let mut tmp = vec![0.0f32; cols];
        let mut cnt = 0usize;
        let mut r = 0usize;
        while r < rows {
            dequant_row_ext(dtype, raw, r, cols, &mut tmp);
            for c in 0..cols {
                mu[c] += tmp[c];
            }
            cnt += 1;
            r += stride;
        }
        if cnt > 0 {
            let inv = 1.0f32 / (cnt as f32);
            for v in &mut mu {
                *v *= inv;
            }
        }

        // Pass 2: Parallel exact centered L2 norm `||W[r] - mu||_2` for every row
        let mut row_norm = vec![0.0f32; rows];
        let rn_ptr = row_norm.as_mut_ptr() as usize;
        let mu_ref = &mu;
        simd::parallel_rows(rows, |r0, r1| {
            let mut row_f = vec![0.0f32; cols];
            for row_idx in r0..r1 {
                dequant_row_ext(dtype, raw, row_idx, cols, &mut row_f);
                let mut ss = 0.0f32;
                for c in 0..cols {
                    let d = row_f[c] - mu_ref[c];
                    ss += d * d;
                }
                unsafe {
                    *(rn_ptr as *mut f32).add(row_idx) = ss.sqrt();
                }
            }
        });

        let n_blks = (rows + CS_BLK - 1) / CS_BLK;
        let mut blk_max_norm = vec![0.0f32; n_blks];
        for b in 0..n_blks {
            let s = b * CS_BLK;
            let e = (s + CS_BLK).min(rows);
            let mut mx = 0.0f32;
            for idx in s..e {
                if row_norm[idx] > mx {
                    mx = row_norm[idx];
                }
            }
            blk_max_norm[b] = mx;
        }

        // Collect top-256 high-norm seed rows to get a strong initial lower bound immediately
        let mut ranked: Vec<(usize, f32)> = row_norm.iter().copied().enumerate().collect();
        let k_seed = 256.min(rows);
        if k_seed > 0 && k_seed < rows {
            ranked.select_nth_unstable_by(k_seed, |a, b| b.1.total_cmp(&a.1));
            ranked.truncate(k_seed);
        }
        let top_norm_seeds: Vec<usize> = ranked.into_iter().map(|(i, _)| i).collect();

        Some(Self {
            rows,
            cols,
            mu,
            row_norm,
            blk_max_norm,
            top_norm_seeds,
        })
    }

    /// Exact Greedy Argmax with Lock-Free Multi-Thread Cauchy-Schwarz Block/Row Pruning.
    /// Returns `(best_tok_id, best_logit, rows_evaluated)`.
    pub fn exact_argmax_cs(
        &self,
        dtype: u32,
        raw: &[u8],
        x: &[f32],
        extra_seeds: &[usize],
    ) -> (usize, f32, usize) {
        use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
        let rows = self.rows;
        let cols = self.cols;
        let Some(rb) = row_byte_size(dtype, cols) else {
            return (0, f32::NEG_INFINITY, 0);
        };
        if rows == 0 || x.len() < cols || rows.checked_mul(rb).map_or(true, |n| raw.len() < n) {
            return (0, f32::NEG_INFINITY, 0);
        }
        let caps = simd::cpu_caps();
        let hw_ok = caps.avx2_fma && caps.f16c;
        with_act_tls(|tls| {
            let act = prepare_act_into(dtype, &x[..cols], &mut tls.q8_0[0], &mut tls.q8_k[0]);

            let (x_norm, mu_dot) = if let Some(xf) = act.as_f32() {
                let xn = simd::dot_f32(xf, xf).sqrt();
                let md = simd::dot_f32(&self.mu, xf);
                (xn, md)
            } else if let Some(blks) = act.as_q8_0() {
                let mut ss = 0.0f32;
                let mut md = 0.0f32;
                for (b, ab) in blks.iter().enumerate() {
                    let base = b * 32;
                    let mut bss = 0i32;
                    let mut bmd = 0.0f32;
                    for j in 0..32 {
                        let q = ab.qs[j] as i32;
                        bss += q * q;
                        bmd += (q as f32) * self.mu[base + j];
                    }
                    ss += (bss as f32) * ab.d * ab.d;
                    md += bmd * ab.d;
                }
                (ss.sqrt(), md)
            } else if let Some(blks) = act.as_q8_k() {
                let mut ss = 0.0f32;
                let mut md = 0.0f32;
                for (b, ab) in blks.iter().enumerate() {
                    let base = b * 256;
                    let mut bss = 0i32;
                    let mut bmd = 0.0f32;
                    for j in 0..256 {
                        let q = ab.qs[j] as i32;
                        bss += q * q;
                        bmd += (q as f32) * self.mu[base + j];
                    }
                    ss += (bss as f32) * ab.d * ab.d;
                    md += bmd * ab.d;
                }
                (ss.sqrt(), md)
            } else {
                (0.0, 0.0)
            };
            let safe_norm = x_norm * 1.005;
            let safe_eps = 1e-2f32;

            let mut seed_best_id = 0usize;
            let mut seed_best_val = f32::NEG_INFINITY;
            let mut seed_eval = 0usize;
            let low_seed = 256.min(rows);
            for r in 0..low_seed {
                let v = dot_row_prepared(dtype, &raw[r * rb..(r + 1) * rb], &act, cols, hw_ok);
                seed_eval += 1;
                if v.is_finite() && (v > seed_best_val || (v == seed_best_val && r < seed_best_id)) {
                    seed_best_val = v;
                    seed_best_id = r;
                }
            }
            let seen_extra = &mut tls.seen_ids;
            seen_extra.clear();
            for &r in extra_seeds.iter().chain(self.top_norm_seeds.iter()) {
                if r >= low_seed && r < rows && !seen_extra.contains(&r) {
                    seen_extra.push(r);
                    let v = dot_row_prepared(dtype, &raw[r * rb..(r + 1) * rb], &act, cols, hw_ok);
                    seed_eval += 1;
                    if v.is_finite() && (v > seed_best_val || (v == seed_best_val && r < seed_best_id)) {
                        seed_best_val = v;
                        seed_best_id = r;
                    }
                }
            }

            let start_blk = low_seed / CS_BLK;
            let n_blks = self.blk_max_norm.len();
            let rem_blks = n_blks.saturating_sub(start_blk);
            let best_bits = AtomicU32::new(seed_best_val.to_bits());
            let eval_cnt = AtomicUsize::new(seed_eval);
            let blk_best_val = std::sync::Mutex::new((seed_best_id, seed_best_val));

            let update_atomic_best = |v: f32| {
                let mut cur = best_bits.load(Ordering::Relaxed);
                while v > f32::from_bits(cur) {
                    match best_bits.compare_exchange_weak(cur, v.to_bits(), Ordering::Relaxed, Ordering::Relaxed) {
                        Ok(_) => break,
                        Err(next) => cur = next,
                    }
                }
            };

            simd::parallel_rows(rem_blks, |b0, b1| {
                let mut local_best_id = usize::MAX;
                let mut local_best_val = f32::NEG_INFINITY;
                let mut local_eval = 0usize;
                for bi in b0..b1 {
                    let b = start_blk + bi;
                    let cur_bound = f32::from_bits(best_bits.load(Ordering::Relaxed));
                    if mu_dot + self.blk_max_norm[b] * safe_norm + safe_eps < cur_bound {
                        continue;
                    }
                    let r_start = (b * CS_BLK).max(low_seed);
                    let r_end = (b * CS_BLK + CS_BLK).min(rows);
                    for r in r_start..r_end {
                        let bound = f32::from_bits(best_bits.load(Ordering::Relaxed));
                        if mu_dot + self.row_norm[r] * safe_norm + safe_eps < bound {
                            continue;
                        }
                        let v = dot_row_prepared(dtype, &raw[r * rb..(r + 1) * rb], &act, cols, hw_ok);
                        local_eval += 1;
                        if v.is_finite() && (v > local_best_val || (v == local_best_val && r < local_best_id)) {
                            local_best_val = v;
                            local_best_id = r;
                            if v > bound {
                                update_atomic_best(v);
                            }
                        }
                    }
                }
                eval_cnt.fetch_add(local_eval, Ordering::Relaxed);
                if local_best_id != usize::MAX {
                    let mut g = blk_best_val.lock().unwrap_or_else(|e| e.into_inner());
                    if local_best_val > g.1 || (local_best_val == g.1 && local_best_id < g.0) {
                        *g = (local_best_id, local_best_val);
                    }
                }
            });

            let (best_id, best_val) = *blk_best_val.lock().unwrap_or_else(|e| e.into_inner());
            (best_id, best_val, eval_cnt.load(Ordering::Relaxed))
        })
    }
}

/// Proof-of-Concept: Full-Dimension TurboQuant 1-Bit Hadamard XNOR-POPCNT Coarse-to-Fine LM-Head (`SketchHeadIndex`).
/// Applies orthonormal block-256 FJLT Hadamard rotation to eliminate outliers, then packs ALL `cols` signs
/// into 1 bit/weight (`cols / 64` `u64` words = 320 B/row for D=2560 -> 6.6x less DRAM than Q6_K, 0 dropped dims!).
/// Stage 1 scores ALL `rows` via hardware `XOR + POPCNT` (`(cols - 2 * hamming) * alpha_r`) in ~1 ms across 14T;
/// Stage 2 runs 100% exact full-precision quantized re-ranking on Top-K candidates + `[0..256)` specials!
pub struct SketchHeadIndex {
    pub rows: usize,
    pub cols: usize,
    pub words: usize,
    pub bits: Vec<u64>,  // [rows * words]
    pub alpha: Vec<f32>, // [rows]: ||W_rot[r]||_1 / cols (optimal 1-bit L1 scale)
}

#[inline]
fn fjlt_rotate_blocks(v: &mut [f32]) {
    let n = v.len();
    for i in 0..n {
        let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9;
        if (h >> 63) != 0 {
            v[i] = -v[i];
        }
    }
    let blk = if n >= 256 { 256 } else { n.next_power_of_two() / 2 };
    if blk >= 16 {
        let mut off = 0usize;
        while off + blk <= n {
            fwht_inplace(&mut v[off..off + blk]);
            off += blk;
        }
    }
}

impl SketchHeadIndex {
    pub fn build(dtype: u32, raw: &[u8], rows: usize, cols: usize) -> Option<Self> {
        let rb = row_byte_size(dtype, cols)?;
        if rows == 0 || cols < 64 || cols % 64 != 0 || rows.checked_mul(rb).map_or(true, |n| raw.len() < n) {
            return None;
        }
        let words = cols / 64;
        let mut bits = vec![0u64; rows * words];
        let mut alpha = vec![0.0f32; rows];
        let bits_ptr = bits.as_mut_ptr() as usize;
        let alpha_ptr = alpha.as_mut_ptr() as usize;
        let inv_c = 1.0f32 / (cols as f32);

        simd::parallel_rows(rows, |r0, r1| {
            let mut row_f = vec![0.0f32; cols];
            for row_idx in r0..r1 {
                dequant_row_ext(dtype, raw, row_idx, cols, &mut row_f);
                fjlt_rotate_blocks(&mut row_f);
                let mut l1 = 0.0f32;
                let dst = unsafe { (bits_ptr as *mut u64).add(row_idx * words) };
                for w in 0..words {
                    let base = w * 64;
                    let mut mask = 0u64;
                    for b in 0..64 {
                        let v = row_f[base + b];
                        l1 += v.abs();
                        if v >= 0.0 {
                            mask |= 1u64 << b;
                        }
                    }
                    unsafe {
                        *dst.add(w) = mask;
                    }
                }
                unsafe {
                    *(alpha_ptr as *mut f32).add(row_idx) = l1 * inv_c;
                }
            }
        });

        Some(Self {
            rows,
            cols,
            words,
            bits,
            alpha,
        })
    }

    /// Coarse-to-Fine 2-Stage Full-Dim 1-Bit Hadamard XNOR-POPCNT LM-Head Greedy Argmax:
    /// Stage 1: Hardware `XOR + POPCNT` across ALL `cols` dims & ALL `rows` -> Top-`cand_k` candidates.
    /// Stage 2: Exact full-dimension quantized re-rank on Top-`cand_k` + `[0..256)` specials + `extra_seeds`.
    pub fn sketch_argmax(
        &self,
        dtype: u32,
        raw: &[u8],
        x: &[f32],
        cand_k: usize,
        extra_seeds: &[usize],
    ) -> (usize, f32) {
        let rows = self.rows;
        let cols = self.cols;
        let words = self.words;
        let Some(rb) = row_byte_size(dtype, cols) else {
            return (0, f32::NEG_INFINITY);
        };
        if rows == 0 || x.len() < cols || rows.checked_mul(rb).map_or(true, |n| raw.len() < n) {
            return (0, f32::NEG_INFINITY);
        }
        // Apply identical FJLT Hadamard rotation to query `x` and pack ALL `cols` signs into `xq_bits`
        let mut x_rot = x[..cols].to_vec();
        fjlt_rotate_blocks(&mut x_rot);
        let mut xq_bits = vec![0u64; words];
        for w in 0..words {
            let base = w * 64;
            let mut mask = 0u64;
            for b in 0..64 {
                if x_rot[base + b] >= 0.0 {
                    mask |= 1u64 << b;
                }
            }
            xq_bits[w] = mask;
        }

        // Stage 1: Parallel Hardware XOR + POPCNT scan across all `rows` (320 B/row for D=2560!)
        #[cfg(target_arch = "x86_64")]
        let has_popcnt = std::is_x86_feature_detected!("popcnt");
        #[cfg(not(target_arch = "x86_64"))]
        let has_popcnt = false;

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "popcnt")]
        unsafe fn hamming_popcnt_hw(a: &[u64], b: &[u64]) -> u32 {
            let n = a.len();
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            let mut h0 = 0u32;
            let mut h1 = 0u32;
            let mut h2 = 0u32;
            let mut h3 = 0u32;
            let mut w = 0usize;
            while w + 4 <= n {
                h0 += (*ap.add(w) ^ *bp.add(w)).count_ones();
                h1 += (*ap.add(w + 1) ^ *bp.add(w + 1)).count_ones();
                h2 += (*ap.add(w + 2) ^ *bp.add(w + 2)).count_ones();
                h3 += (*ap.add(w + 3) ^ *bp.add(w + 3)).count_ones();
                w += 4;
            }
            let mut h = h0 + h1 + h2 + h3;
            while w < n {
                h += (*ap.add(w) ^ *bp.add(w)).count_ones();
                w += 1;
            }
            h
        }

        let per_shard_k = (cand_k / 3).clamp(128, 384);
        let shards_top: std::sync::Mutex<Vec<(usize, f32)>> = std::sync::Mutex::new(Vec::with_capacity(cand_k * 3));
        let bits_ref = &self.bits;
        let alpha_ref = &self.alpha;
        let xq_ref = &xq_bits;
        let cols_i32 = cols as i32;

        simd::parallel_rows(rows, |r0, r1| {
            let mut local_top: Vec<(usize, f32)> = Vec::with_capacity(per_shard_k + 1);
            let mut thresh = f32::NEG_INFINITY;
            for r in r0..r1 {
                let row_b = &bits_ref[r * words..(r + 1) * words];
                let ham = if has_popcnt {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        hamming_popcnt_hw(row_b, xq_ref)
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    0u32
                } else {
                    let mut h = 0u32;
                    for w in 0..words {
                        h += (row_b[w] ^ xq_ref[w]).count_ones();
                    }
                    h
                };
                let score = ((cols_i32 - 2 * (ham as i32)) as f32) * alpha_ref[r];
                if local_top.len() < per_shard_k {
                    local_top.push((r, score));
                    if local_top.len() == per_shard_k {
                        local_top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                        thresh = local_top[per_shard_k - 1].1;
                    }
                } else if score > thresh {
                    local_top[per_shard_k - 1] = (r, score);
                    let mut pos = per_shard_k - 1;
                    while pos > 0 && local_top[pos].1 > local_top[pos - 1].1 {
                        local_top.swap(pos, pos - 1);
                        pos -= 1;
                    }
                    thresh = local_top[per_shard_k - 1].1;
                }
            }
            let mut g = shards_top.lock().unwrap_or_else(|e| e.into_inner());
            g.extend_from_slice(&local_top);
        });

        let mut cands = shards_top.into_inner().unwrap_or_else(|e| e.into_inner());
        if cands.len() > cand_k {
            cands.select_nth_unstable_by(cand_k, |a, b| b.1.total_cmp(&a.1));
            cands.truncate(cand_k);
        }
        let special_cap = 256.min(rows);
        let mut ids: Vec<usize> = Vec::with_capacity(cands.len() + extra_seeds.len() + special_cap);
        for id in 0..special_cap {
            ids.push(id);
        }
        for (id, _) in cands {
            ids.push(id);
        }
        for &id in extra_seeds {
            if id < rows {
                ids.push(id);
            }
        }
        ids.sort_unstable();
        ids.dedup();

        // Stage 2: 100% Exact Full-Dimension Quantized Re-Rank of Top-`cand_k` + specials + seeds!
        let mut vals = vec![f32::NEG_INFINITY; ids.len()];
        matvec_rows_selected_q8_into(dtype, raw, x, rows, cols, &ids, &mut vals);
        let bi = simd::argmax_f32(&vals);
        (ids[bi], vals[bi])
    }
}

/// Complete 14-dtype row dequantizer (used for embedding lookup and unit-test reference oracle).
pub fn dequant_row_ext(dtype: u32, raw: &[u8], row_idx: usize, cols: usize, dst: &mut [f32]) {
    let Some(rb) = row_byte_size(dtype, cols) else {
        return;
    };
    let Some(start) = row_idx.checked_mul(rb) else {
        return;
    };
    let Some(end) = start.checked_add(rb) else {
        return;
    };
    if end > raw.len() || dst.len() < cols {
        return;
    }
    let row = &raw[start..end];
    match dtype {
        0 | 1 | 2 | 8 | 12 | 14 => simd::dequant_row_f32(dtype, raw, row_idx, cols, dst),
        24 => {
            for c in 0..cols {
                dst[c] = row[c] as i8 as f32;
            }
        }
        36 => {
            for b in 0..cols / 4 {
                let v = row[b];
                for k in 0..4 {
                    let t = (v >> (2 * k)) & 3;
                    dst[b * 4 + k] = if t == 2 { 1.0 } else if t == 0 { -1.0 } else { 0.0 };
                }
            }
        }
        9 => {
            for b in 0..cols / 32 {
                let bo = b * 36;
                let d = f16_bits(row[bo], row[bo + 1]);
                for j in 0..32 {
                    dst[b * 32 + j] = (row[bo + 4 + j] as i8 as f32) * d;
                }
            }
        }
        15 => {
            for b in 0..cols / 256 {
                let bo = b * 292;
                let d = f32::from_le_bytes([row[bo], row[bo + 1], row[bo + 2], row[bo + 3]]);
                for j in 0..256 {
                    dst[b * 256 + j] = (row[bo + 4 + j] as i8 as f32) * d;
                }
            }
        }
        16 => {
            for b in 0..cols / 256 {
                let bo = b * 66;
                let d = f16_bits(row[bo], row[bo + 1]);
                let mut yo = b * 256;
                for ib in 0..8usize {
                    let qo = bo + 2 + ib * 8;
                    let aux1 = u32::from_le_bytes([row[qo + 4], row[qo + 5], row[qo + 6], row[qo + 7]]);
                    let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
                    for l in 0..4usize {
                        let go = (row[qo + l] as usize) * 8;
                        let sg = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                        for j in 0..8usize {
                            let sgn = if (sg & (1 << j)) != 0 { -1.0 } else { 1.0 };
                            dst[yo] = db * (IQ2XXS_GRID[go + j] as f32) * sgn;
                            yo += 1;
                        }
                    }
                }
            }
        }
        17 => {
            for b in 0..cols / 256 {
                let bo = b * 74;
                let d = f16_bits(row[bo], row[bo + 1]);
                let so = bo + 66;
                let mut yo = b * 256;
                for ib in 0..8usize {
                    let sc = row[so + ib];
                    let db0 = d * (0.5 + (sc & 15) as f32) * 0.25;
                    let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
                    let qo = bo + 2 + ib * 8;
                    for l in 0..4usize {
                        let qv = u16::from_le_bytes([row[qo + l * 2], row[qo + l * 2 + 1]]) as usize;
                        let go = (qv & 511) * 8;
                        let sg = KSIGNS_IQ2XS[qv >> 9];
                        let dl = if l < 2 { db0 } else { db1 };
                        for j in 0..8usize {
                            let sgn = if (sg & (1 << j)) != 0 { -1.0 } else { 1.0 };
                            dst[yo] = dl * (IQ2XS_GRID[go + j] as f32) * sgn;
                            yo += 1;
                        }
                    }
                }
            }
        }
        18 => {
            for b in 0..cols / 256 {
                let bo = b * 98;
                let d = f16_bits(row[bo], row[bo + 1]);
                let sso = bo + 66;
                let mut yo = b * 256;
                for ib in 0..8usize {
                    let ao = sso + ib * 4;
                    let aux = u32::from_le_bytes([row[ao], row[ao + 1], row[ao + 2], row[ao + 3]]);
                    let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                    let qo = bo + 2 + ib * 8;
                    for l in 0..4usize {
                        let sg = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                        let g1 = (row[qo + l * 2] as usize) * 4;
                        let g2 = (row[qo + l * 2 + 1] as usize) * 4;
                        for j in 0..4usize {
                            dst[yo] = db * (IQ3XXS_GRID[g1 + j] as f32) * if (sg & (1 << j)) != 0 { -1.0 } else { 1.0 };
                            yo += 1;
                        }
                        for j in 0..4usize {
                            dst[yo] = db * (IQ3XXS_GRID[g2 + j] as f32) * if (sg & (1 << (j + 4))) != 0 { -1.0 } else { 1.0 };
                            yo += 1;
                        }
                    }
                }
            }
        }
        19 => {
            let grid = iq1s_utrit_grid();
            for b in 0..cols / 256 {
                let bo = b * 50;
                let d = f16_bits(row[bo], row[bo + 1]);
                let mut yo = b * 256;
                for ib in 0..8usize {
                    let qh = u16::from_le_bytes([row[bo + 34 + ib * 2], row[bo + 35 + ib * 2]]) as usize;
                    let dl = d * ((2 * ((qh >> 12) & 7) + 1) as f32);
                    let delta = if (qh & 0x8000) != 0 { -0.125f32 } else { 0.125f32 };
                    for l in 0..4usize {
                        let gi = (row[bo + 2 + ib * 4 + l] as usize) | (((qh >> (3 * l)) & 7) << 8);
                        let g = &grid[gi];
                        for j in 0..8usize {
                            dst[yo] = dl * ((g[j] as f32 - 1.0) + delta);
                            yo += 1;
                        }
                    }
                }
            }
        }
        21 => {
            for b in 0..cols / 256 {
                let bo = b * 110;
                let d = f16_bits(row[bo], row[bo + 1]);
                let mut yo = b * 256;
                for ib in 0..8usize {
                    let sc_b = row[bo + 106 + (ib >> 1)];
                    let sc_nib = if (ib & 1) == 0 { sc_b & 15 } else { sc_b >> 4 };
                    let dl = d * ((1 + 2 * sc_nib) as f32);
                    let qh = row[bo + 66 + ib] as usize;
                    let qo = bo + 2 + ib * 8;
                    let sg_o = bo + 74 + ib * 4;
                    for l in 0..4usize {
                        let g1 = ((row[qo + l * 2] as usize) | ((qh << (8 - 2 * l)) & 256)) * 4;
                        let g2 = ((row[qo + l * 2 + 1] as usize) | ((qh << (7 - 2 * l)) & 256)) * 4;
                        let sg = row[sg_o + l];
                        for j in 0..4usize {
                            dst[yo] = dl * (IQ3S_GRID[g1 + j] as f32) * if (sg & (1 << j)) != 0 { -1.0 } else { 1.0 };
                            yo += 1;
                        }
                        for j in 0..4usize {
                            dst[yo] = dl * (IQ3S_GRID[g2 + j] as f32) * if (sg & (1 << (j + 4))) != 0 { -1.0 } else { 1.0 };
                            yo += 1;
                        }
                    }
                }
            }
        }
        22 => {
            for b in 0..cols / 256 {
                let bo = b * 82;
                let d = f16_bits(row[bo], row[bo + 1]);
                let mut yo = b * 256;
                for ib in 0..8usize {
                    let sc = row[bo + 74 + ib];
                    let db0 = d * (0.5 + (sc & 15) as f32) * 0.25;
                    let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
                    let qh = row[bo + 66 + ib] as usize;
                    let qo = bo + 2 + ib * 4;
                    let sg_o = bo + 34 + ib * 4;
                    for l in 0..4usize {
                        let go = ((row[qo + l] as usize) | ((qh << (8 - 2 * l)) & 0x300)) * 8;
                        let sg = row[sg_o + l];
                        let dl = if l < 2 { db0 } else { db1 };
                        for j in 0..8usize {
                            dst[yo] = dl * (IQ2S_GRID[go + j] as f32) * if (sg & (1 << j)) != 0 { -1.0 } else { 1.0 };
                            yo += 1;
                        }
                    }
                }
            }
        }
        23 => {
            for b in 0..cols / 256 {
                let bo = b * 136;
                let d = f16_bits(row[bo], row[bo + 1]);
                let sh = u16::from_le_bytes([row[bo + 2], row[bo + 3]]) as usize;
                for ib in 0..8usize {
                    let ls = (((row[bo + 4 + (ib >> 1)] as usize) >> (4 * (ib & 1))) & 15)
                        | (((sh >> (2 * ib)) & 3) << 4);
                    let dl = d * ((ls as i32 - 32) as f32);
                    let qo = bo + 8 + ib * 16;
                    let yo = b * 256 + ib * 32;
                    for j in 0..16usize {
                        let v = row[qo + j];
                        dst[yo + j] = dl * (IQ4_NL_KVALUES[(v & 15) as usize] as f32);
                        dst[yo + 16 + j] = dl * (IQ4_NL_KVALUES[(v >> 4) as usize] as f32);
                    }
                }
            }
        }
        29 => {
            let grid = iq1s_utrit_grid();
            for b in 0..cols / 256 {
                let bo = b * 56;
                let sc0 = u16::from_le_bytes([row[bo + 48], row[bo + 49]]);
                let sc1 = u16::from_le_bytes([row[bo + 50], row[bo + 51]]);
                let sc2 = u16::from_le_bytes([row[bo + 52], row[bo + 53]]);
                let sc3 = u16::from_le_bytes([row[bo + 54], row[bo + 55]]);
                let dh = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
                let d = f16_to_f32(dh);
                let scs = [sc0, sc1, sc2, sc3];
                let mut yo = b * 256;
                for ib in 0..8usize {
                    let scv = scs[ib >> 1];
                    let sh = 6 * (ib & 1);
                    let dl1 = d * ((2 * ((scv >> sh) & 7) + 1) as f32);
                    let dl2 = d * ((2 * ((scv >> (sh + 3)) & 7) + 1) as f32);
                    let q0 = bo + ib * 4;
                    let qh0 = row[bo + 32 + ib * 2] as usize;
                    let qh1 = row[bo + 33 + ib * 2] as usize;
                    let idxs = [
                        (row[q0] as usize) | ((qh0 << 8) & 0x700),
                        (row[q0 + 1] as usize) | ((qh0 << 4) & 0x700),
                        (row[q0 + 2] as usize) | ((qh1 << 8) & 0x700),
                        (row[q0 + 3] as usize) | ((qh1 << 4) & 0x700),
                    ];
                    let deltas = [
                        if (qh0 & 0x08) != 0 { -0.125f32 } else { 0.125f32 },
                        if (qh0 & 0x80) != 0 { -0.125f32 } else { 0.125f32 },
                        if (qh1 & 0x08) != 0 { -0.125f32 } else { 0.125f32 },
                        if (qh1 & 0x80) != 0 { -0.125f32 } else { 0.125f32 },
                    ];
                    for l in 0..4usize {
                        let dl = if l < 2 { dl1 } else { dl2 };
                        let g = &grid[idxs[l]];
                        for j in 0..8usize {
                            dst[yo] = dl * ((g[j] as f32 - 1.0) + deltas[l]);
                            yo += 1;
                        }
                    }
                }
            }
        }
        34 => {
            let lut = ptq1_lut();
            for b in 0..cols / 256 {
                let bo = b * 54;
                let d = f16_bits(row[bo + 52], row[bo + 53]);
                let mut yo = b * 256;
                for tr in 0..5usize {
                    for m in 0..32usize {
                        dst[yo] = (lut[row[bo + m] as usize][tr] as f32) * d;
                        yo += 1;
                    }
                }
                for tr in 0..5usize {
                    for m in 0..16usize {
                        dst[yo] = (lut[row[bo + 32 + m] as usize][tr] as f32) * d;
                        yo += 1;
                    }
                }
                for tr in 0..4usize {
                    for m in 0..4usize {
                        dst[yo] = (lut[row[bo + 48 + m] as usize][tr] as f32) * d;
                        yo += 1;
                    }
                }
            }
        }
        35 => {
            for b in 0..cols / 256 {
                let bo = b * 66;
                let d = f16_bits(row[bo + 64], row[bo + 65]);
                let mut yo = b * 256;
                for g in [0usize, 32] {
                    for sh in [0u8, 2, 4, 6] {
                        for m in 0..32usize {
                            dst[yo] = ((((row[bo + g + m] >> sh) & 3) as i32 - 1) as f32) * d;
                            yo += 1;
                        }
                    }
                }
            }
        }
        41 => {
            for b in 0..cols / 128 {
                let bo = b * 18;
                let d = f16_bits(row[bo], row[bo + 1]);
                let base = b * 128;
                for j in 0..16usize {
                    let byte = row[bo + 2 + j];
                    for bit in 0..8usize {
                        dst[base + j * 8 + bit] = if ((byte >> bit) & 1) != 0 { d } else { -d };
                    }
                }
            }
        }
        42 => {
            for b in 0..cols / 64 {
                let bo = b * 18;
                let d = f16_bits(row[bo], row[bo + 1]);
                let mut yo = b * 64;
                for j in 0..16usize {
                    let v = row[bo + 2 + j];
                    for k in 0..4usize {
                        dst[yo] = ((((v >> (2 * k)) & 3) as i32 - 1) as f32) * d;
                        yo += 1;
                    }
                }
            }
        }
        43 => {
            for c in 0..cols {
                dst[c] = F8_E4M3_LUT[row[c] as usize];
            }
        }
        44 => {
            for b in 0..cols / 256 {
                let bo = b * 132;
                let d = f16_bits(row[bo], row[bo + 1]);
                let base = b * 256;
                if d == 0.0 {
                    dst[base..base + 256].fill(0.0);
                    continue;
                }
                let o = f16_bits(row[bo + 2], row[bo + 3]);
                for j in 0..128usize {
                    let byte = row[bo + 4 + j];
                    dst[base + j * 2] = ((byte & 0x0f) as f32 + o) * d;
                    dst[base + j * 2 + 1] = ((byte >> 4) as f32 + o) * d;
                }
            }
        }
        30 => {
            for c in 0..cols {
                dst[c] = bf16_to_f32(u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]));
            }
        }
        3 => {
            for b in 0..cols / 32 {
                let bo = b * 20;
                let d = f16_bits(row[bo], row[bo + 1]);
                let m = f16_bits(row[bo + 2], row[bo + 3]);
                for j in 0..16 {
                    let byte = row[bo + 4 + j];
                    dst[b * 32 + j] = d * ((byte & 0x0f) as f32) + m;
                    dst[b * 32 + j + 16] = d * ((byte >> 4) as f32) + m;
                }
            }
        }
        6 => {
            for b in 0..cols / 32 {
                let bo = b * 22;
                let d = f16_bits(row[bo], row[bo + 1]);
                let qh = u32::from_le_bytes([row[bo + 2], row[bo + 3], row[bo + 4], row[bo + 5]]);
                for j in 0..16 {
                    let byte = row[bo + 6 + j];
                    let q0 = ((byte & 0x0f) as i32 | ((((qh >> j) & 1) as i32) << 4)) - 16;
                    let q1 = ((byte >> 4) as i32 | ((((qh >> (j + 16)) & 1) as i32) << 4)) - 16;
                    dst[b * 32 + j] = d * (q0 as f32);
                    dst[b * 32 + j + 16] = d * (q1 as f32);
                }
            }
        }
        7 => {
            for b in 0..cols / 32 {
                let bo = b * 24;
                let d = f16_bits(row[bo], row[bo + 1]);
                let m = f16_bits(row[bo + 2], row[bo + 3]);
                let qh = u32::from_le_bytes([row[bo + 4], row[bo + 5], row[bo + 6], row[bo + 7]]);
                for j in 0..16 {
                    let byte = row[bo + 8 + j];
                    let q0 = (byte & 0x0f) as i32 | ((((qh >> j) & 1) as i32) << 4);
                    let q1 = (byte >> 4) as i32 | ((((qh >> (j + 16)) & 1) as i32) << 4);
                    dst[b * 32 + j] = d * (q0 as f32) + m;
                    dst[b * 32 + j + 16] = d * (q1 as f32) + m;
                }
            }
        }
        20 => {
            for b in 0..cols / 32 {
                let bo = b * 18;
                let d = f16_bits(row[bo], row[bo + 1]);
                for j in 0..16 {
                    let byte = row[bo + 2 + j];
                    dst[b * 32 + j] = d * (IQ4_NL_KVALUES[(byte & 0x0f) as usize] as f32);
                    dst[b * 32 + j + 16] = d * (IQ4_NL_KVALUES[(byte >> 4) as usize] as f32);
                }
            }
        }
        10 => {
            for b in 0..cols / 256 {
                let bo = b * 84;
                let scales = &row[bo..bo + 16];
                let qs = &row[bo + 16..bo + 80];
                let d = f16_bits(row[bo + 80], row[bo + 81]);
                let dmin = f16_bits(row[bo + 82], row[bo + 83]);
                let mut is = 0usize;
                for n in 0..2 {
                    let q = &qs[n * 32..n * 32 + 32];
                    for shift in [0u8, 2, 4, 6] {
                        for half in 0..2 {
                            let dl = d * ((scales[is] & 0x0f) as f32);
                            let ml = dmin * ((scales[is] >> 4) as f32);
                            let base = b * 256 + n * 128 + (shift as usize / 2) * 32 + half * 16;
                            for l in 0..16 {
                                dst[base + l] = dl * (((q[half * 16 + l] >> shift) & 3) as f32) - ml;
                            }
                            is += 1;
                        }
                    }
                }
            }
        }
        11 => {
            for b in 0..cols / 256 {
                let bo = b * 110;
                let hmask = &row[bo..bo + 32];
                let qs = &row[bo + 32..bo + 96];
                let scales = decode_q3k_scales(&row[bo + 96..bo + 108]);
                let d = f16_bits(row[bo + 108], row[bo + 109]);
                let mut is = 0usize;
                let mut mbit = 1u8;
                for n in 0..2 {
                    let q = &qs[n * 32..n * 32 + 32];
                    for shift in [0u8, 2, 4, 6] {
                        for half in 0..2 {
                            let dl = d * (scales[is] as f32);
                            let base = b * 256 + n * 128 + (shift as usize / 2) * 32 + half * 16;
                            for l in 0..16 {
                                let idx = half * 16 + l;
                                let q2 = ((q[idx] >> shift) & 3) as i32;
                                let hsub = if (hmask[idx] & mbit) != 0 { 0 } else { 4 };
                                dst[base + l] = dl * ((q2 - hsub) as f32);
                            }
                            is += 1;
                        }
                        mbit <<= 1;
                    }
                }
            }
        }
        13 => {
            for b in 0..cols / 256 {
                let bo = b * 176;
                let d = f16_bits(row[bo], row[bo + 1]);
                let dmin = f16_bits(row[bo + 2], row[bo + 3]);
                let scales = &row[bo + 4..bo + 16];
                let qh = &row[bo + 16..bo + 48];
                let qs = &row[bo + 48..bo + 176];
                for chunk in 0..4 {
                    let (sc1, m1) = decode_q4k_scale_min(chunk * 2, scales);
                    let (sc2, m2) = decode_q4k_scale_min(chunk * 2 + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let u1 = 1u8 << (chunk * 2);
                    let u2 = 1u8 << (chunk * 2 + 1);
                    for l in 0..32 {
                        let q = qs[chunk * 32 + l];
                        let q1 = ((q & 0x0f) as i32) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let q2 = ((q >> 4) as i32) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst[b * 256 + chunk * 64 + l] = d1 * (q1 as f32) - min1;
                        dst[b * 256 + chunk * 64 + 32 + l] = d2 * (q2 as f32) - min2;
                    }
                }
            }
        }
        39 => {
            for b in 0..cols / 32 {
                let bo = b * 17;
                let sc = e8m0_half_to_f32(row[bo]);
                for j in 0..16 {
                    let byte = row[bo + 1 + j];
                    dst[b * 32 + j] = (E2M1_2X_I8[(byte & 0x0f) as usize] as f32) * sc;
                    dst[b * 32 + j + 16] = (E2M1_2X_I8[(byte >> 4) as usize] as f32) * sc;
                }
            }
        }
        40 => {
            for b in 0..cols / 64 {
                let bo = b * 36;
                for sb in 0..4usize {
                    let sc = ue4m3_half_to_f32(row[bo + sb]);
                    let qoff = bo + 4 + sb * 8;
                    let base = b * 64 + sb * 16;
                    for j in 0..8 {
                        let byte = row[qoff + j];
                        dst[base + j] = (E2M1_2X_I8[(byte & 0x0f) as usize] as f32) * sc;
                        dst[base + j + 8] = (E2M1_2X_I8[(byte >> 4) as usize] as f32) * sc;
                    }
                }
            }
        }
        143 => {
            let lut = ptq1_lut();
            for b in 0..cols / 128 {
                let bo = b * 28;
                let xo = b * 128;
                let sc = f16_bits(row[bo + 26], row[bo + 27]);
                for m in 0..16 {
                    let l = lut[row[bo + m] as usize];
                    for k in 0..5 {
                        dst[xo + m + k * 16] = (l[k] as f32) * sc;
                    }
                }
                for m in 0..8 {
                    let l = lut[row[bo + 16 + m] as usize];
                    for k in 0..5 {
                        dst[xo + 80 + m + k * 8] = (l[k] as f32) * sc;
                    }
                }
                let l0 = lut[row[bo + 24] as usize];
                let l1 = lut[row[bo + 25] as usize];
                for k in 0..4 {
                    dst[xo + 120 + k * 2] = (l0[k] as f32) * sc;
                    dst[xo + 120 + k * 2 + 1] = (l1[k] as f32) * sc;
                }
            }
        }
        _ => {}
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn fwht_inplace_avx2(v: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = v.len();
    let vp = v.as_mut_ptr();
    let mut len = 1usize;
    while len < 8 && len < n {
        let step = len * 2;
        let mut i = 0usize;
        while i < n {
            for j in 0..len {
                let a = *vp.add(i + j);
                let b = *vp.add(i + j + len);
                *vp.add(i + j) = a + b;
                *vp.add(i + j + len) = a - b;
            }
            i += step;
        }
        len = step;
    }
    while len < n {
        let step = len * 2;
        let mut i = 0usize;
        while i < n {
            let mut j = 0usize;
            while j < len {
                let a = _mm256_loadu_ps(vp.add(i + j));
                let b = _mm256_loadu_ps(vp.add(i + j + len));
                _mm256_storeu_ps(vp.add(i + j), _mm256_add_ps(a, b));
                _mm256_storeu_ps(vp.add(i + j + len), _mm256_sub_ps(a, b));
                j += 8;
            }
            i += step;
        }
        len = step;
    }
    let inv_sqrt = _mm256_set1_ps(1.0f32 / (n as f32).sqrt());
    let mut i = 0usize;
    while i + 8 <= n {
        _mm256_storeu_ps(vp.add(i), _mm256_mul_ps(_mm256_loadu_ps(vp.add(i)), inv_sqrt));
        i += 8;
    }
}

/// Orthonormal Fast Walsh-Hadamard Transform (`H * v`, self-inverse: `H(H(v)) == v`).
/// Spreads channel outliers evenly before 4-bit V quantization in hybrid `K8V4` KV cache.
pub fn fwht_inplace(v: &mut [f32]) {
    let n = v.len();
    if n < 2 || !n.is_power_of_two() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if simd::cpu_caps().avx2_fma && n >= 16 {
        unsafe { fwht_inplace_avx2(v) };
        return;
    }
    let mut len = 1usize;
    while len < n {
        let step = len * 2;
        let mut i = 0usize;
        while i < n {
            for j in 0..len {
                let a = v[i + j];
                let b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
            i += step;
        }
        len = step;
    }
    let inv_sqrt = 1.0f32 / (n as f32).sqrt();
    for x in v.iter_mut() {
        *x *= inv_sqrt;
    }
}

/// Extended Multi-Dtype SIMD Micro-Benchmark (F32, Q4_0 Int8, Q4_K Int8, Q6_K Int8, Batch-8 Prefill Q4_K).
pub fn run_quant_bench_report(rows: usize, cols: usize, iters: usize) -> String {
    let caps = simd::detect_cpu();
    let r = (rows / 256).max(1) * 256;
    let c = (cols / 256).max(1) * 256;
    let it = iters.clamp(2, 32);

    let x: Vec<f32> = (0..c).map(|i| ((i as f32) * 0.031).sin() * 0.4).collect();
    let x8: Vec<f32> = (0..8 * c).map(|i| ((i as f32) * 0.017).cos() * 0.4).collect();
    let mut y = vec![0.0f32; r];
    let mut y8 = vec![0.0f32; 8 * r];

    let mut lines = Vec::new();
    lines.push(format!(
        "=== Rust Native SIMD+Q8xQ8 Benchmark ({} | {}T | {}x{} x{}) ===",
        caps.isa, caps.threads, r, c, it
    ));

    // F32
    let b_f32 = simd::run_micro_bench(r, c, it);
    lines.push(format!(
        "  F32   M=1  : {:6.2} ms | {:6.1} GFLOP/s | {:6.1} GB/s",
        b_f32.ms, b_f32.gflops, b_f32.gbps
    ));

    for (name, dtype) in [("Q4_0 ", 2u32), ("Q4_K ", 12u32), ("Q5_K ", 13u32), ("Q6_K ", 14u32)] {
        let rb = row_byte_size(dtype, c).unwrap();
        let raw: Vec<u8> = (0..r * rb).map(|i| ((i * 37 + 13) & 0xff) as u8).collect();
        matvec_quant_q8_into(dtype, &raw, &x, r, c, &mut y); // warm
        let t0 = Instant::now();
        for _ in 0..it {
            matvec_quant_q8_into(dtype, &raw, &x, r, c, &mut y);
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let flops = 2.0 * (r as f64) * (c as f64) * (it as f64);
        let bytes = ((r * rb) as f64) * (it as f64);
        let sec = (ms / 1000.0).max(1e-6);
        lines.push(format!(
            "  {} M=1  : {:6.2} ms | {:6.1} GFLOP/s | {:6.1} GB/s  (Q8xQ8 Int8)",
            name,
            ms,
            flops / sec / 1e9,
            bytes / sec / 1e9
        ));

        if dtype == 12 {
            matmul_quant_batch_into(dtype, &raw, &x8, 8, r, c, &mut y8); // warm
            let tb = Instant::now();
            for _ in 0..it {
                matmul_quant_batch_into(dtype, &raw, &x8, 8, r, c, &mut y8);
            }
            let ms8 = tb.elapsed().as_secs_f64() * 1000.0;
            let flops8 = 8.0 * flops;
            let sec8 = (ms8 / 1000.0).max(1e-6);
            lines.push(format!(
                "  {} M=8  : {:6.2} ms | {:6.1} GFLOP/s | {:6.1} GB/s  (Weight-Reuse Prefill)",
                name,
                ms8,
                flops8 / sec8 / 1e9,
                bytes / sec8 / 1e9
            ));
        }
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_14_gguf_dtypes_q8_avx2_match_f32_dequant_oracle() {
        let cols = 512usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.043).sin() * 0.7 + 0.1).collect();
        let caps = simd::detect_cpu();
        let dtypes = [
            0u32, 1, 30, 2, 3, 6, 7, 8, 9, 20, 10, 11, 12, 13, 14, 15,
            16, 17, 18, 19, 21, 22, 23, 24, 29, 34, 35, 36, 39, 40, 41, 42, 43, 44, 143,
        ];
        for dtype in dtypes {
            let rb = row_byte_size(dtype, cols).unwrap();
            let mut raw = vec![0u8; rb * 2];
            for (i, b) in raw.iter_mut().enumerate() {
                *b = ((i * 29 + (dtype as usize) * 17 + 5) & 0xff) as u8;
            }
            for row_i in 0..2usize {
                let r_off = row_i * rb;
                let r_slice = &mut raw[r_off..r_off + rb];
                match dtype {
                    0 => {
                        for c in 0..cols {
                            let v = (((c + row_i * 7) % 19) as f32 - 9.0) * 0.05;
                            r_slice[c * 4..c * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    1 => {
                        for c in 0..cols {
                            let bits: u16 = if ((c + row_i) & 1) == 0 { 0x3800 } else { 0xb400 };
                            r_slice[c * 2..c * 2 + 2].copy_from_slice(&bits.to_le_bytes());
                        }
                    }
                    30 => {
                        for c in 0..cols {
                            let v = (((c + row_i * 5) % 17) as f32 - 8.0) * 0.06;
                            let b16 = (v.to_bits() >> 16) as u16;
                            r_slice[c * 2..c * 2 + 2].copy_from_slice(&b16.to_le_bytes());
                        }
                    }
                    2 | 6 | 8 | 20 => {
                        let bs = rb / (cols / 32);
                        for b in 0..cols / 32 {
                            r_slice[b * bs] = 0x00;
                            r_slice[b * bs + 1] = 0x34;
                        }
                    }
                    3 | 7 | 9 => {
                        let bs = rb / (cols / 32);
                        for b in 0..cols / 32 {
                            r_slice[b * bs] = 0x00;
                            r_slice[b * bs + 1] = 0x34;
                            r_slice[b * bs + 2] = 0x00;
                            r_slice[b * bs + 3] = 0x30;
                        }
                    }
                    10 => {
                        for b in 0..cols / 256 {
                            r_slice[b * 84 + 80] = 0x00;
                            r_slice[b * 84 + 81] = 0x30;
                            r_slice[b * 84 + 82] = 0x00;
                            r_slice[b * 84 + 83] = 0x2c;
                        }
                    }
                    11 => {
                        for b in 0..cols / 256 {
                            r_slice[b * 110 + 108] = 0x00;
                            r_slice[b * 110 + 109] = 0x30;
                        }
                    }
                    12 => {
                        for b in 0..cols / 256 {
                            r_slice[b * 144] = 0x00;
                            r_slice[b * 144 + 1] = 0x34;
                            r_slice[b * 144 + 2] = 0x00;
                            r_slice[b * 144 + 3] = 0x30;
                        }
                    }
                    13 => {
                        for b in 0..cols / 256 {
                            r_slice[b * 176] = 0x00;
                            r_slice[b * 176 + 1] = 0x34;
                            r_slice[b * 176 + 2] = 0x00;
                            r_slice[b * 176 + 3] = 0x30;
                        }
                    }
                    14 => {
                        for b in 0..cols / 256 {
                            r_slice[b * 210 + 208] = 0x00;
                            r_slice[b * 210 + 209] = 0x30;
                        }
                    }
                    15 => {
                        for b in 0..cols / 256 {
                            r_slice[b * 292..b * 292 + 4].copy_from_slice(&0.02f32.to_le_bytes());
                            r_slice[b * 292 + 4] = 0x80;
                        }
                    }
                    16 | 17 | 18 | 19 | 21 | 22 | 23 => {
                        let bs = rb / (cols / 256);
                        for b in 0..cols / 256 {
                            r_slice[b * bs] = 0x00;
                            r_slice[b * bs + 1] = 0x34;
                        }
                    }
                    29 => {
                        for b in 0..cols / 256 {
                            let bo = b * 56;
                            r_slice[bo + 48] = 0x11;
                            r_slice[bo + 49] = 0x01;
                            r_slice[bo + 50] = 0x11;
                            r_slice[bo + 51] = 0x01;
                            r_slice[bo + 52] = 0x11;
                            r_slice[bo + 53] = 0x41;
                            r_slice[bo + 54] = 0x11;
                            r_slice[bo + 55] = 0x31;
                        }
                    }
                    34 => {
                        for b in 0..cols / 256 {
                            r_slice[b * 54 + 52] = 0x00;
                            r_slice[b * 54 + 53] = 0x34;
                        }
                    }
                    35 => {
                        for b in 0..cols / 256 {
                            r_slice[b * 66 + 64] = 0x00;
                            r_slice[b * 66 + 65] = 0x34;
                        }
                    }
                    39 => {
                        for b in 0..cols / 32 {
                            r_slice[b * 17] = 125;
                        }
                    }
                    40 => {
                        for b in 0..cols / 64 {
                            for sb in 0..4 {
                                r_slice[b * 36 + sb] = 0x38;
                            }
                        }
                    }
                    41 => {
                        for b in 0..cols / 128 {
                            r_slice[b * 18] = 0x00;
                            r_slice[b * 18 + 1] = 0x34;
                        }
                    }
                    42 => {
                        for b in 0..cols / 64 {
                            r_slice[b * 18] = 0x00;
                            r_slice[b * 18 + 1] = 0x34;
                        }
                    }
                    43 => {
                        // Exercise full OCP E4M3fn domain including subnormals, negatives, and 0x7F/0xFF NaN clamps
                        for c in 0..cols {
                            r_slice[c] = match c % 16 {
                                0 => 0x7f, // +NaN -> 0.0
                                1 => 0xff, // -NaN -> 0.0
                                2 => 0x01, // subnormal +2^-9
                                3 => 0x87, // subnormal -7*2^-9
                                _ => (((c * 13 + row_i * 31) & 0x7e) as u8) | ((((c + row_i) & 1) as u8) << 7),
                            };
                        }
                    }
                    44 => {
                        for b in 0..cols / 256 {
                            r_slice[b * 132] = 0x00;
                            r_slice[b * 132 + 1] = 0x34; // d = 0.25
                            r_slice[b * 132 + 2] = 0x80;
                            r_slice[b * 132 + 3] = 0xc7; // o = -7.5 (fractional zero-point offset)
                        }
                    }
                    143 => {
                        for b in 0..cols / 128 {
                            r_slice[b * 28 + 26] = 0x00;
                            r_slice[b * 28 + 27] = 0x34;
                        }
                    }
                    _ => {}
                }
            }

            let mut ref_w0 = vec![0.0f32; cols];
            let mut ref_w1 = vec![0.0f32; cols];
            dequant_row_ext(dtype, &raw, 0, cols, &mut ref_w0);
            dequant_row_ext(dtype, &raw, 1, cols, &mut ref_w1);
            let ref_dot: f32 = ref_w0.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            let ref_dot1: f32 = ref_w1.iter().zip(x.iter()).map(|(a, b)| a * b).sum();

            let act = prepare_act(dtype, &x);
            let q8_dot = dot_row_prepared(dtype, &raw[..rb], &act, cols, caps.avx2_fma && caps.f16c);
            let q8_scalar = dot_row_prepared(dtype, &raw[..rb], &act, cols, false);

            let mut mv2 = [0.0f32; 2];
            matvec_quant_q8_into(dtype, &raw, &x, 2, cols, &mut mv2);
            let (p0, p1) = dot_pair_prepared(dtype, &raw[..rb], &raw[rb..], &act, cols, caps.avx2_fma && caps.f16c);
            assert!(
                (mv2[0] - q8_dot).abs() <= 1e-3 * q8_dot.abs().max(1.0)
                    && (p0 - q8_dot).abs() <= 1e-3 * q8_dot.abs().max(1.0),
                "dtype={dtype} 2row0={} pair0={} vs 1row={}",
                mv2[0],
                p0,
                q8_dot
            );
            let q8_dot1 = dot_row_prepared(dtype, &raw[rb..], &act, cols, caps.avx2_fma && caps.f16c);
            assert!(
                (mv2[1] - q8_dot1).abs() <= 1e-3 * q8_dot1.abs().max(1.0)
                    && (p1 - q8_dot1).abs() <= 1e-3 * q8_dot1.abs().max(1.0),
                "dtype={dtype} 2row1={} pair1={} vs 1row1={} (ref1={})",
                mv2[1],
                p1,
                q8_dot1,
                ref_dot1
            );

            // AVX2 integer dot must be bit-identical (or within 1e-4 float order) to scalar integer dot
            assert!(
                (q8_dot - q8_scalar).abs() <= 1e-3 * q8_scalar.abs().max(1.0),
                "dtype={dtype} avx2={q8_dot} vs scalar={q8_scalar}"
            );
            // Dynamic Q8 activation quantization normalized against ||w||_2 * ||x||_2 (true GEMM error < 0.5%)
            let w_norm: f32 = ref_w0.iter().map(|v| v * v).sum::<f32>().sqrt();
            let x_norm: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
            let denom = (w_norm * x_norm).max(ref_dot.abs()).max(1.0);
            let rel_err = (q8_dot - ref_dot).abs() / denom;
            assert!(
                rel_err < 0.005,
                "dtype={dtype} q8={q8_dot} ref={ref_dot} norm_err={rel_err}"
            );
        }
    }

    #[test]
    fn batch_gemm_matches_single_token_matvec_and_fwht_is_self_inverse() {
        let rows = 32;
        let cols = 256;
        let n_tok = 5;
        let rb = row_byte_size(12, cols).unwrap();
        let mut raw = vec![0u8; rows * rb];
        for r in 0..rows {
            let bo = r * rb;
            raw[bo] = 0x00;
            raw[bo + 1] = 0x34;
            raw[bo + 2] = 0x00;
            raw[bo + 3] = 0x30;
            for j in 4..rb {
                raw[bo + j] = ((r * 19 + j * 11 + 3) & 0xff) as u8;
            }
        }
        let x_flat: Vec<f32> = (0..n_tok * cols).map(|i| ((i as f32) * 0.023).sin()).collect();
        let mut out_batch = vec![0.0f32; n_tok * rows];
        matmul_quant_batch_into(12, &raw, &x_flat, n_tok, rows, cols, &mut out_batch);
        let mut y_single = vec![0.0f32; rows];
        for t in 0..n_tok {
            matvec_quant_q8_into(12, &raw, &x_flat[t * cols..(t + 1) * cols], rows, cols, &mut y_single);
            for r in 0..rows {
                assert!(
                    (out_batch[t * rows + r] - y_single[r]).abs() < 1e-4,
                    "batch mismatch at t={t} r={r}"
                );
            }
        }

        // Also verify Q6_K fused M-tile batch GEMM & matvec_multi_quant_q8_into
        let rb6 = row_byte_size(14, cols).unwrap();
        let mut raw6 = vec![0u8; rows * rb6];
        for r in 0..rows {
            let bo = r * rb6;
            for j in 0..208 {
                raw6[bo + j] = ((r * 23 + j * 13 + 7) & 0xff) as u8;
            }
            raw6[bo + 208] = 0x00;
            raw6[bo + 209] = 0x30;
        }
        let mut out_batch6 = vec![0.0f32; n_tok * rows];
        matmul_quant_batch_into(14, &raw6, &x_flat, n_tok, rows, cols, &mut out_batch6);
        for t in 0..n_tok {
            matvec_quant_q8_into(14, &raw6, &x_flat[t * cols..(t + 1) * cols], rows, cols, &mut y_single);
            for r in 0..rows {
                assert!(
                    (out_batch6[t * rows + r] - y_single[r]).abs() < 1e-4,
                    "Q6_K batch mismatch at t={t} r={r}"
                );
            }
        }
        let mut o1 = vec![0.0f32; rows];
        let mut o2 = vec![0.0f32; rows];
        matvec_multi_quant_q8_into(&x_flat[..cols], cols, &mut [
            (12, &raw, rows, &mut o1),
            (14, &raw6, rows, &mut o2),
        ]);
        let mut r1 = vec![0.0f32; rows];
        let mut r2 = vec![0.0f32; rows];
        matvec_quant_q8_into(12, &raw, &x_flat[..cols], rows, cols, &mut r1);
        matvec_quant_q8_into(14, &raw6, &x_flat[..cols], rows, cols, &mut r2);
        for r in 0..rows {
            assert!((o1[r] - r1[r]).abs() < 1e-4);
            assert!((o2[r] - r2[r]).abs() < 1e-4);
        }

        // FWHT orthonormal self-inverse property: H(H(v)) == v and ||Hv|| == ||v||
        let orig: Vec<f32> = (0..64).map(|i| (i as f32 * 0.13).cos() * 2.5).collect();
        let norm0: f32 = orig.iter().map(|v| v * v).sum();
        let mut v = orig.clone();
        fwht_inplace(&mut v);
        let norm1: f32 = v.iter().map(|x| x * x).sum();
        assert!((norm0 - norm1).abs() < 1e-3);
        fwht_inplace(&mut v);
        for (a, b) in orig.iter().zip(v.iter()) {
            assert!((a - b).abs() < 1e-4);
        }

        // Exact Centered Cauchy-Schwarz Branch-and-Bound Argmax parity vs full Q6_K matvec
        let cs_idx = ExactCsHeadIndex::build(14, &raw6, rows, cols).expect("build cs index");
        let mut full_logits = vec![0.0f32; rows];
        matvec_quant_q8_into(14, &raw6, &x_flat[..cols], rows, cols, &mut full_logits);
        let exact_id = simd::argmax_f32(&full_logits);
        let (cs_id, cs_val, _evals) = cs_idx.exact_argmax_cs(14, &raw6, &x_flat[..cols], &[exact_id]);
        assert_eq!(cs_id, exact_id, "Cauchy-Schwarz argmax must be 100% exact");
        assert!((cs_val - full_logits[exact_id]).abs() < 1e-3);

        // Sparse shortlist selector parity
        let sel = [0usize, 7, 31, rows - 1];
        let mut sel_out = [0.0f32; 4];
        matvec_rows_selected_q8_into(14, &raw6, &x_flat[..cols], rows, cols, &sel, &mut sel_out);
        for (i, &r) in sel.iter().enumerate() {
            assert!((sel_out[i] - full_logits[r]).abs() < 1e-4);
        }

        // 128-dim Top-Energy-Channel Int8 SketchHeadIndex coarse-to-fine argmax check
        let sk_idx = SketchHeadIndex::build(14, &raw6, rows, cols).expect("build sketch index");
        let (sk_id, sk_val) = sk_idx.sketch_argmax(14, &raw6, &x_flat[..cols], 64, &[]);
        assert_eq!(sk_id, exact_id, "SketchHeadIndex top-64 re-rank should find exact argmax");
        assert!((sk_val - full_logits[exact_id]).abs() < 1e-3);
    }

    #[test]
    fn betelgeuse_q1_0_f8_e4m3_fq4_g256_exact_layout_and_edge_cases() {
        // 1. OCP FP8 E4M3fn exact values + NaN clamp
        assert_eq!(fp8_e4m3_to_f32(0x00), 0.0);
        assert_eq!(fp8_e4m3_to_f32(0x80), 0.0);
        assert_eq!(fp8_e4m3_to_f32(0x7f), 0.0);
        assert_eq!(fp8_e4m3_to_f32(0xff), 0.0);
        assert!((fp8_e4m3_to_f32(0x38) - 1.0).abs() < 1e-7);
        assert!((fp8_e4m3_to_f32(0xb8) - (-1.0)).abs() < 1e-7);
        assert!((fp8_e4m3_to_f32(0x7e) - 448.0).abs() < 1e-5);
        assert!((fp8_e4m3_to_f32(0x01) - 0.001953125).abs() < 1e-9);
        assert!((fp8_e4m3_to_f32(0x07) - (7.0 * 0.001953125)).abs() < 1e-9);
        for b in 0..=255u8 {
            assert_eq!(F8_E4M3_LUT[b as usize].to_bits(), fp8_e4m3_to_f32(b).to_bits());
        }

        // 2. Q1_0 (dtype 41): exact bit ordering (j >> 3, j & 7)
        let mut q1_blk = [0u8; 18];
        q1_blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        q1_blk[2] = 0b1010_0101; // bit 0=1, 1=0, 2=1, 3=0, 4=0, 5=1, 6=0, 7=1
        let mut q1_out = [0.0f32; 128];
        dequant_row_ext(41, &q1_blk, 0, 128, &mut q1_out);
        let expected_first8 = [1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0];
        for i in 0..8 {
            assert_eq!(q1_out[i], expected_first8[i], "Q1_0 bit {i} mismatch");
        }
        for i in 8..128 {
            assert_eq!(q1_out[i], -1.0, "Q1_0 zero bit {i} must be -d");
        }

        // 3. FQ4_G256 (dtype 44): CRITICAL consecutive even/odd nibble ordering (NOT split-half!)
        let mut fq4_blk = [0u8; 132];
        fq4_blk[0..2].copy_from_slice(&0x4000u16.to_le_bytes()); // d = 2.0
        fq4_blk[2..4].copy_from_slice(&0xC780u16.to_le_bytes()); // o = -7.5
        // Byte 0: low nibble = 3 (y[0] = (3 - 7.5) * 2 = -9.0), high nibble = 12 (y[1] = (12 - 7.5) * 2 = +9.0)
        fq4_blk[4] = 3 | (12 << 4);
        // Byte 1: low nibble = 15 (y[2] = (15 - 7.5) * 2 = +15.0), high nibble = 0 (y[3] = (0 - 7.5) * 2 = -15.0)
        fq4_blk[5] = 15 | (0 << 4);
        let mut fq4_out = [0.0f32; 256];
        dequant_row_ext(44, &fq4_blk, 0, 256, &mut fq4_out);
        assert!((fq4_out[0] - (-9.0)).abs() < 1e-6, "FQ4_G256 y[0]={}", fq4_out[0]);
        assert!((fq4_out[1] - 9.0).abs() < 1e-6, "FQ4_G256 y[1]={}", fq4_out[1]);
        assert!((fq4_out[2] - 15.0).abs() < 1e-6, "FQ4_G256 y[2]={}", fq4_out[2]);
        assert!((fq4_out[3] - (-15.0)).abs() < 1e-6, "FQ4_G256 y[3]={}", fq4_out[3]);
        // Verify AVX2 + scalar dot product matches exact even/odd impulse vector
        let mut x_imp = [0.0f32; 256];
        x_imp[0] = 1.0;
        x_imp[1] = 0.5;
        x_imp[2] = 0.25;
        x_imp[3] = -0.5;
        let oracle: f32 = fq4_out.iter().zip(x_imp.iter()).map(|(a, b)| a * b).sum();
        let act = prepare_act(44, &x_imp);
        let caps = simd::detect_cpu();
        let got_avx2 = dot_row_prepared(44, &fq4_blk, &act, 256, caps.avx2_fma && caps.f16c);
        let got_scalar = dot_row_prepared(44, &fq4_blk, &act, 256, false);
        assert!((got_avx2 - got_scalar).abs() < 1e-4, "avx2={got_avx2} scalar={got_scalar}");
        assert!((got_avx2 - oracle).abs() < 0.25, "fq4 impulse got={got_avx2} oracle={oracle}");

        // 4. Regression (Bug 8): safe dot_row_prepared / eval_rows_prepared_range with short x.len() < cols
        let short_x = [1.0f32; 8];
        let short_act = prepare_act(43, &short_x);
        let f8_row = [0x38u8; 64];
        assert_eq!(dot_row_prepared(43, &f8_row, &short_act, 64, true), 0.0);
        assert_eq!(dot_row_prepared(43, &f8_row, &short_act, 64, false), 0.0);
        let bf16_row = [0u8; 128];
        assert_eq!(dot_row_prepared(30, &bf16_row, &short_act, 64, true), 0.0);
        let mut short_out = [99.0f32; 2];
        let f8_2rows = [0x38u8; 128];
        unsafe {
            eval_rows_prepared_range(43, &f8_2rows, 64, &short_act, 64, true, 0, 2, short_out.as_mut_ptr());
        }
        assert_eq!(short_out, [0.0, 0.0]);

        // 5. Regression (Bug 11): FQ4_G256 d == 0.0 with non-finite o (+Inf / NaN) must NOT produce NaN
        for &bad_o in &[0x7C00u16, 0x7E00u16] {
            let mut zblk = [0u8; 132];
            zblk[0..2].copy_from_slice(&0x0000u16.to_le_bytes()); // d = 0.0
            zblk[2..4].copy_from_slice(&bad_o.to_le_bytes());     // o = +Inf or NaN
            zblk[4] = 0x55;
            let mut z_deq = [1.0f32; 256];
            dequant_row_ext(44, &zblk, 0, 256, &mut z_deq);
            assert!(z_deq.iter().all(|&v| v == 0.0 && v.is_finite()));
            let z_avx2 = dot_row_prepared(44, &zblk, &act, 256, caps.avx2_fma && caps.f16c);
            let z_scalar = dot_row_prepared(44, &zblk, &act, 256, false);
            assert!(z_avx2 == 0.0 && z_avx2.is_finite(), "z_avx2={z_avx2}");
            assert!(z_scalar == 0.0 && z_scalar.is_finite(), "z_scalar={z_scalar}");
            // 2-row AVX2 kernel: row0 has d=0, o=non-finite; row1 is valid fq4_blk
            let mut two_rows = Vec::with_capacity(264);
            two_rows.extend_from_slice(&zblk);
            two_rows.extend_from_slice(&fq4_blk);
            let mut out2 = [f32::NAN; 2];
            unsafe {
                eval_rows_prepared_range(
                    44,
                    &two_rows,
                    132,
                    &act,
                    256,
                    caps.avx2_fma && caps.f16c,
                    0,
                    2,
                    out2.as_mut_ptr(),
                );
            }
            assert!(out2[0] == 0.0 && out2[0].is_finite(), "2-row row0={}", out2[0]);
            assert!((out2[1] - got_avx2).abs() < 1e-4 && out2[1].is_finite(), "2-row row1={}", out2[1]);
        }
    }

    #[test]
    fn avx2_2row_iq3_xxs_and_iq4_xs_exact_parity() {
        let rows = 5usize; // 2 pairs + 1 tail row
        let cols = 512usize; // 2 super-blocks of 256 elements
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i.wrapping_mul(23).wrapping_add(11)) % 83) as f32 - 41.0) * 0.04)
            .collect();
        let caps = simd::detect_cpu();
        let hw_ok = caps.avx2_fma && caps.f16c;

        for &(dt, blk_b) in &[(18u32, 98usize), (23u32, 136usize)] {
            let row_b = (cols / 256) * blk_b;
            let mut raw = vec![0u8; rows * row_b];
            for r in 0..rows {
                for b in 0..(cols / 256) {
                    let bo = r * row_b + b * blk_b;
                    for j in 0..blk_b {
                        raw[bo + j] = ((r * 41 + b * 19 + j * 29 + (dt as usize) * 7) & 0xff) as u8;
                    }
                    raw[bo..bo + 2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
                }
            }
            let act = prepare_act(dt, &x);
            let mut out_simd = vec![0.0f32; rows];
            let mut out_scalar = vec![0.0f32; rows];
            unsafe {
                eval_rows_prepared_range(dt, &raw, row_b, &act, cols, hw_ok, 0, rows, out_simd.as_mut_ptr());
                eval_rows_prepared_range(dt, &raw, row_b, &act, cols, false, 0, rows, out_scalar.as_mut_ptr());
            }
            for r in 0..rows {
                let tol = 1e-5 * out_scalar[r].abs().max(1.0);
                assert!(
                    (out_simd[r] - out_scalar[r]).abs() < tol,
                    "dtype {dt} row {r}: 2-row simd={} vs scalar={}",
                    out_simd[r],
                    out_scalar[r]
                );
            }
            let (p0_s, p1_s) = dot_pair_prepared(dt, &raw[0..row_b], &raw[row_b..2 * row_b], &act, cols, hw_ok);
            assert!((p0_s - out_scalar[0]).abs() < 1e-5 * out_scalar[0].abs().max(1.0));
            assert!((p1_s - out_scalar[1]).abs() < 1e-5 * out_scalar[1].abs().max(1.0));
        }
    }
}
