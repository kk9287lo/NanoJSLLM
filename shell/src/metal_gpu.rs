//! Zero-Crate Native Apple Metal GPU Compute Backend (macOS Apple Silicon M1/M2/M3/M4 & Intel/AMD Macs).
//!
//! Features:
//! - Direct Objective-C runtime FFI (`MTLCreateSystemDefaultDevice` + `objc_msgSend`) with zero external crates.
//! - Apple Silicon Unified Memory zero-copy buffer binding (`newBufferWithBytesNoCopy:length:options:deallocator:`)
//!   for page-aligned `mmap` GGUF weight slices (zero PCIe/RAM duplication).
//! - Dynamic SIMD-width (`threads_per_simdgroup` / `[pso threadExecutionWidth]`) quantized Metal Shading Language
//!   (MSL) compute kernels safe across Apple Silicon (32), Intel Macs (8/16), and AMD Radeon Macs (64):
//!   `gemv_f32`, `gemv_q4_0`, `gemv_q8_0`, `gemv_q4_k`, `gemv_q6_k`, `gemm_q4_0_simdgroup` (MSL >= 2.3),
//!   `rms_norm_f32`, and `silu_mul_f32`.
//! - On Windows/Linux, exposes zero-overhead probe returning `Err("Metal GPU backend requires macOS")`
//!   while keeping MSL source, page-alignment helpers, and dispatch grid calculators testable on all OSes.

use std::sync::Arc;

/// Page alignment required by Metal `newBufferWithBytesNoCopy` on Apple Silicon (16 KiB) / Intel Mac (4 KiB).
pub const METAL_NOCOPY_PAGE_ALIGN: usize = 16384;

/// Embedded Metal Shading Language (MSL) compute shaders for Apple Silicon, Intel, and AMD Macs.
/// Uses dynamic `sg_sz [[threads_per_simdgroup]]` + `simd_sum` reductions so SIMD widths 8/16/32/64 all match exact CPU results.
pub const METAL_MSL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Helper: unpack GGUF Q4_K 6-bit scale & min for sub-block j in [0..7]
inline void q4k_get_scale_min(uint j, device const uchar* sc, thread uchar& d, thread uchar& m) {
    if (j < 4) {
        d = sc[j] & 63;
        m = sc[j + 4] & 63;
    } else {
        d = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4);
        m = (sc[j + 4] >> 4)   | ((sc[j]     >> 6) << 4);
    }
}

// Warp-cooperative F32 GEMV (1 SIMD group of dynamic `sg_sz` lanes per output row)
kernel void gemv_f32(
    device const float* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint2& dims  [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_sz [[threads_per_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]])
{
    uint r = tgid * nsg + sgid;
    uint rows = dims.x;
    uint cols = dims.y;
    if (r >= rows) return;
    float acc = 0.0f;
    ulong base = ulong(r) * ulong(cols);
    for (uint c = lane; c < cols; c += sg_sz) {
        acc = fma(W[base + ulong(c)], X[c], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) Y[r] = acc;
}

// Dynamic SIMD-group Q4_0 GEMV (18 bytes / 32 weights: half d + 16 packed nibble bytes)
kernel void gemv_q4_0(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint2& dims  [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_sz [[threads_per_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]])
{
    uint r = tgid * nsg + sgid;
    uint rows = dims.x;
    uint cols = dims.y;
    if (r >= rows) return;
    uint nb = cols >> 5;
    ulong row_off = ulong(r) * ulong(nb) * 18ul;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += sg_sz) {
        ulong p = row_off + ulong(b) * 18ul;
        ushort dh = ushort(W[p]) | (ushort(W[p + 1]) << 8);
        float d = float(as_type<half>(dh));
        uint xb = b << 5;
        float s = 0.0f;
        for (uint j = 0; j < 16; ++j) {
            uchar q = W[p + 2 + j];
            float w0 = float(int(q & 0x0F) - 8);
            float w1 = float(int(q >> 4)   - 8);
            s = fma(w0, X[xb + j],      s);
            s = fma(w1, X[xb + 16 + j], s);
        }
        acc = fma(d, s, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) Y[r] = acc;
}

// Dynamic SIMD-group Q8_0 GEMV (34 bytes / 32 weights: half d + 32 int8 weights)
kernel void gemv_q8_0(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint2& dims  [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_sz [[threads_per_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]])
{
    uint r = tgid * nsg + sgid;
    uint rows = dims.x;
    uint cols = dims.y;
    if (r >= rows) return;
    uint nb = cols >> 5;
    ulong row_off = ulong(r) * ulong(nb) * 34ul;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += sg_sz) {
        ulong p = row_off + ulong(b) * 34ul;
        ushort dh = ushort(W[p]) | (ushort(W[p + 1]) << 8);
        float d = float(as_type<half>(dh));
        uint xb = b << 5;
        float s = 0.0f;
        for (uint j = 0; j < 32; ++j) {
            float w = float(as_type<char>(W[p + 2 + j]));
            s = fma(w, X[xb + j], s);
        }
        acc = fma(d, s, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) Y[r] = acc;
}

// Dynamic SIMD-group Q4_K GEMV (144 bytes / 256 weights: half d, half dmin, 12B scales, 128B qs)
kernel void gemv_q4_k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint2& dims  [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_sz [[threads_per_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]])
{
    uint r = tgid * nsg + sgid;
    uint rows = dims.x;
    uint cols = dims.y;
    if (r >= rows) return;
    uint nb = cols >> 8;
    ulong row_off = ulong(r) * ulong(nb) * 144ul;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += sg_sz) {
        ulong p = row_off + ulong(b) * 144ul;
        float d    = float(as_type<half>(ushort(W[p])     | (ushort(W[p + 1]) << 8)));
        float dmin = float(as_type<half>(ushort(W[p + 2]) | (ushort(W[p + 3]) << 8)));
        device const uchar* sc = W + p + 4;
        device const uchar* qs = W + p + 16;
        uint xb = b << 8;
        for (uint j = 0; j < 4; ++j) {
            uchar sc0, mn0, sc1, mn1;
            q4k_get_scale_min(j * 2,     sc, sc0, mn0);
            q4k_get_scale_min(j * 2 + 1, sc, sc1, mn1);
            float d0 = d * float(sc0), m0 = dmin * float(mn0);
            float d1 = d * float(sc1), m1 = dmin * float(mn1);
            uint x0 = xb + j * 64;
            uint q0 = j * 32;
            float s0 = 0.0f, s1 = 0.0f;
            float xsum0 = 0.0f, xsum1 = 0.0f;
            for (uint l = 0; l < 32; ++l) {
                uchar q = qs[q0 + l];
                float xv0 = X[x0 + l];
                float xv1 = X[x0 + 32 + l];
                s0 = fma(float(q & 0x0F), xv0, s0);
                s1 = fma(float(q >> 4),   xv1, s1);
                xsum0 += xv0;
                xsum1 += xv1;
            }
            acc += (d0 * s0 - m0 * xsum0) + (d1 * s1 - m1 * xsum1);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) Y[r] = acc;
}

// Dynamic SIMD-group Q6_K GEMV (210 bytes / 256 weights: 128B ql, 64B qh, 16B scales, half d)
kernel void gemv_q6_k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint2& dims  [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_sz [[threads_per_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]])
{
    uint r = tgid * nsg + sgid;
    uint rows = dims.x;
    uint cols = dims.y;
    if (r >= rows) return;
    uint nb = cols >> 8;
    ulong row_off = ulong(r) * ulong(nb) * 210ul;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += sg_sz) {
        ulong p = row_off + ulong(b) * 210ul;
        device const uchar* ql = W + p;
        device const uchar* qh = W + p + 128;
        device const char*  sc = (device const char*)(W + p + 192);
        float d = float(as_type<half>(ushort(W[p + 208]) | (ushort(W[p + 209]) << 8)));
        uint xb = b << 8;
        float bsum = 0.0f;
        for (uint n = 0; n < 2; ++n) {
            uint ql_o = n * 64;
            uint qh_o = n * 32;
            uint sc_o = n * 8;
            uint x_o  = xb + n * 128;
            for (uint l = 0; l < 32; ++l) {
                uint is = l >> 4;
                int q1 = int((ql[ql_o + l]      & 0x0F) | (((qh[qh_o + l] >> 0) & 3) << 4)) - 32;
                int q2 = int((ql[ql_o + l + 32] & 0x0F) | (((qh[qh_o + l] >> 2) & 3) << 4)) - 32;
                int q3 = int((ql[ql_o + l]      >> 4)   | (((qh[qh_o + l] >> 4) & 3) << 4)) - 32;
                int q4 = int((ql[ql_o + l + 32] >> 4)   | (((qh[qh_o + l] >> 6) & 3) << 4)) - 32;
                bsum = fma(float(sc[sc_o + is + 0]) * float(q1), X[x_o + l],      bsum);
                bsum = fma(float(sc[sc_o + is + 2]) * float(q2), X[x_o + l + 32], bsum);
                bsum = fma(float(sc[sc_o + is + 4]) * float(q3), X[x_o + l + 64], bsum);
                bsum = fma(float(sc[sc_o + is + 6]) * float(q4), X[x_o + l + 96], bsum);
            }
        }
        acc = fma(d, bsum, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) Y[r] = acc;
}

#if defined(__METAL_MACOS__) && (__METAL_VERSION__ >= 230)
// Apple Silicon hardware simdgroup_float8x8 Q4_0 Batched GEMM (guarded for MSL >= 2.3 so Intel Macs compile cleanly)
kernel void gemm_q4_0_simdgroup(
    device const uchar* W [[buffer(0)]],
    device const float* A [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint3& dims  [[buffer(3)]], // (M, N, K)
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_sz [[threads_per_simdgroup]])
{
    uint M = dims.x, N = dims.y, K = dims.z;
    uint m0 = tgid.y * 8;
    uint n0 = tgid.x * 8;
    if (m0 >= M || n0 >= N) return;

    threadgroup float sA[64];
    threadgroup float sB[64];
    threadgroup float sC[64];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint nb = K >> 5;
    for (uint k0 = 0; k0 < K; k0 += 8) {
        for (uint idx = lane; idx < 64; idx += sg_sz) {
            uint lr = idx >> 3;
            uint lc = idx & 7;
            uint gr = m0 + lr;
            uint gc = k0 + lc;
            sA[idx] = (gr < M && gc < K) ? A[ulong(gr) * ulong(K) + ulong(gc)] : 0.0f;

            uint wn = n0 + lc;
            float wv = 0.0f;
            if (wn < N && (k0 + lr) < K) {
                uint bk = (k0 + lr) >> 5;
                uint wi = (k0 + lr) & 31;
                ulong p = (ulong(wn) * ulong(nb) + ulong(bk)) * 18ul;
                float d = float(as_type<half>(ushort(W[p]) | (ushort(W[p + 1]) << 8)));
                uchar q = W[p + 2 + (wi & 15)];
                int iv = (wi < 16) ? int(q & 0x0F) - 8 : int(q >> 4) - 8;
                wv = d * float(iv);
            }
            sB[lr * 8 + lc] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 ma, mb;
        simdgroup_load(ma, sA, 8);
        simdgroup_load(mb, sB, 8);
        simdgroup_multiply_accumulate(acc, ma, mb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, sC, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64; idx += sg_sz) {
        uint lr = idx >> 3;
        uint lc = idx & 7;
        if (m0 + lr < M && n0 + lc < N) {
            Y[ulong(m0 + lr) * ulong(N) + ulong(n0 + lc)] = sC[idx];
        }
    }
}
#endif

kernel void rms_norm_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint& n      [[buffer(3)]],
    constant float& eps   [[buffer(4)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]])
{
    if (n == 0) return;
    threadgroup float sbuf[64];
    float ss = 0.0f;
    for (uint i = tid; i < n; i += tg_sz) {
        float v = X[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0 && sgid < 64) sbuf[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        uint lim = min(nsg, 64u);
        for (uint s = 0; s < lim; ++s) tot += sbuf[s];
        sbuf[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(sbuf[0] / float(n) + eps);
    for (uint i = tid; i < n; i += tg_sz) {
        Y[i] = X[i] * inv * W[i];
    }
}

kernel void silu_mul_f32(
    device float* G       [[buffer(0)]],
    device const float* U [[buffer(1)]],
    constant uint& n      [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    float g = G[tid];
    G[tid] = (g / (1.0f + exp(-g))) * U[tid];
}
"#;

/// Check whether a host pointer + length satisfies Apple Silicon Metal `newBufferWithBytesNoCopy` page alignment.
#[inline]
pub fn is_nocopy_page_aligned(ptr_addr: usize, len: usize) -> bool {
    len > 0 && (ptr_addr % METAL_NOCOPY_PAGE_ALIGN == 0) && (len % METAL_NOCOPY_PAGE_ALIGN == 0)
}

/// Compute `(threadgroups, threads_per_tg)` for `rows` outputs given hardware `simd_width` (8/16/32/64).
#[inline]
pub fn metal_gemv_dispatch_for_width(rows: usize, simd_width: usize) -> (usize, usize) {
    let sw = simd_width.clamp(8, 64);
    let nsg = (128 / sw).max(1);
    (rows.div_ceil(nsg).max(1), nsg * sw)
}

/// Compute Metal threadgroup count for `rows` outputs assuming Apple Silicon SIMD width 32 (4 SIMD groups / TG).
#[inline]
pub fn metal_gemv_threadgroups(rows: usize) -> usize {
    metal_gemv_dispatch_for_width(rows, 32).0
}

/// Validate GGUF dtype, column alignment, and minimum weight buffer byte length for Metal `matvec_quant`.
pub fn validate_metal_quant_shape(dtype: u32, w_len: usize, rows: usize, cols: usize) -> Result<usize, String> {
    if rows == 0 || cols == 0 || rows > u32::MAX as usize || cols > u32::MAX as usize {
        return Err("Invalid Metal matvec_quant dimensions".to_string());
    }
    let (be, bb) = match dtype {
        0 => (1usize, 4usize),
        2 => (32, 18),
        8 => (32, 34),
        12 => (256, 144),
        14 => (256, 210),
        _ => return Err(format!("Metal quantized kernel unsupported for dtype {}", dtype)),
    };
    if cols % be != 0 {
        return Err(format!("Metal dtype {} requires cols % {} == 0 (got {})", dtype, be, cols));
    }
    let need = (cols / be)
        .checked_mul(bb)
        .and_then(|rb| rb.checked_mul(rows))
        .ok_or_else(|| "Metal weight byte size overflow".to_string())?;
    if w_len < need {
        return Err(format!("Metal weight buffer truncated ({} < {})", w_len, need));
    }
    Ok(need)
}

/// List of GGUF dtypes accelerated directly by native Metal MSL quantized kernels.
pub fn metal_supported_quant_dtype(dtype: u32) -> Option<&'static str> {
    match dtype {
        0 => Some("gemv_f32"),
        2 => Some("gemv_q4_0"),
        8 => Some("gemv_q8_0"),
        12 => Some("gemv_q4_k"),
        14 => Some("gemv_q6_k"),
        _ => None,
    }
}

#[derive(Clone, Debug)]
pub struct MetalDeviceInfo {
    pub name: String,
    pub unified_memory_mb: usize,
    pub max_buffer_bytes: u64,
    pub has_unified_memory: bool,
    pub supports_quant_kernels: bool,
}

#[cfg(target_os = "macos")]
mod mac {
    use super::*;
    use std::ffi::{c_char, c_void, CStr};
    use std::sync::{Mutex, OnceLock};

    const MTL_RESOURCE_STORAGE_MODE_SHARED: u64 = 0;
    const MTL_COMMAND_BUFFER_STATUS_COMPLETED: u64 = 4;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MTLSize {
        width: usize,
        height: usize,
        depth: usize,
    }

    #[link(name = "Metal", kind = "framework")]
    extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut c_void;
    }

    #[link(name = "objc")]
    extern "C" {
        fn objc_getClass(name: *const c_char) -> *mut c_void;
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    struct AutoreleasePool(*mut c_void);
    impl AutoreleasePool {
        unsafe fn new() -> Self {
            Self(objc_autoreleasePoolPush())
        }
    }
    impl Drop for AutoreleasePool {
        fn drop(&mut self) {
            unsafe {
                objc_autoreleasePoolPop(self.0);
            }
        }
    }

    /// RAII ownership guard for Objective-C `+1` retained objects (prevents leaks on early error return).
    struct OwnedObj(*mut c_void);
    impl OwnedObj {
        fn new(ptr: *mut c_void) -> Self { Self(ptr) }
        fn as_ptr(&self) -> *mut c_void { self.0 }
        fn into_raw(mut self) -> *mut c_void {
            let p = self.0;
            self.0 = std::ptr::null_mut();
            p
        }
    }
    impl Drop for OwnedObj {
        fn drop(&mut self) {
            unsafe { release_obj(self.0); }
        }
    }

    #[inline]
    unsafe fn release_obj(obj: *mut c_void) {
        if !obj.is_null() {
            let msg_void: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                std::mem::transmute(objc_msgSend as *const c_void);
            let sel_rel = sel_registerName(b"release\0".as_ptr() as *const c_char);
            msg_void(obj, sel_rel);
        }
    }

    #[inline]
    unsafe fn nsstring_from_utf8(s: &str) -> *mut c_void {
        let cls = objc_getClass(b"NSString\0".as_ptr() as *const c_char);
        let sel_alloc = sel_registerName(b"alloc\0".as_ptr() as *const c_char);
        let sel_init = sel_registerName(b"initWithBytes:length:encoding:\0".as_ptr() as *const c_char);
        let msg0: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
            std::mem::transmute(objc_msgSend as *const c_void);
        let msg_init: unsafe extern "C" fn(*mut c_void, *mut c_void, *const u8, usize, u64) -> *mut c_void =
            std::mem::transmute(objc_msgSend as *const c_void);
        let raw = msg0(cls, sel_alloc);
        msg_init(raw, sel_init, s.as_ptr(), s.len(), 4)
    }

    unsafe fn build_pipeline(dev: *mut c_void, lib: *mut c_void, fn_name: &str) -> Result<OwnedObj, String> {
        let ns_fn = OwnedObj::new(nsstring_from_utf8(fn_name));
        let sel_new_fn = sel_registerName(b"newFunctionWithName:\0".as_ptr() as *const c_char);
        let msg1: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> *mut c_void =
            std::mem::transmute(objc_msgSend as *const c_void);
        let func = OwnedObj::new(msg1(lib, sel_new_fn, ns_fn.as_ptr()));
        if func.as_ptr().is_null() {
            return Err(format!("Metal MSL function '{}' not found", fn_name));
        }
        let sel_pso = sel_registerName(b"newComputePipelineStateWithFunction:error:\0".as_ptr() as *const c_char);
        let msg_pso: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut *mut c_void) -> *mut c_void =
            std::mem::transmute(objc_msgSend as *const c_void);
        let mut err: *mut c_void = std::ptr::null_mut();
        let pso = OwnedObj::new(msg_pso(dev, sel_pso, func.as_ptr(), &mut err));
        if pso.as_ptr().is_null() {
            return Err(format!("Metal pipeline '{}' creation failed", fn_name));
        }
        Ok(pso)
    }

    pub struct MetalRuntime {
        device: *mut c_void,
        queue: *mut c_void,
        library: *mut c_void,
        pso_f32: *mut c_void,
        pso_q4_0: *mut c_void,
        pso_q8_0: *mut c_void,
        pso_q4_k: *mut c_void,
        pso_q6_k: *mut c_void,
        pub info: MetalDeviceInfo,
        lock: Mutex<()>,
    }

    impl Drop for MetalRuntime {
        fn drop(&mut self) {
            unsafe {
                release_obj(self.pso_q6_k);
                release_obj(self.pso_q4_k);
                release_obj(self.pso_q8_0);
                release_obj(self.pso_q4_0);
                release_obj(self.pso_f32);
                release_obj(self.library);
                release_obj(self.queue);
                release_obj(self.device);
            }
        }
    }

    unsafe impl Send for MetalRuntime {}
    unsafe impl Sync for MetalRuntime {}

    static METAL_GLOBAL: OnceLock<Result<Arc<MetalRuntime>, String>> = OnceLock::new();

    pub fn get_metal_result() -> Result<Arc<MetalRuntime>, String> {
        METAL_GLOBAL.get_or_init(|| MetalRuntime::init().map(Arc::new)).clone()
    }

    impl MetalRuntime {
        fn init() -> Result<Self, String> {
            unsafe {
                let _pool = AutoreleasePool::new();
                let dev = OwnedObj::new(MTLCreateSystemDefaultDevice());
                if dev.as_ptr().is_null() {
                    return Err("MTLCreateSystemDefaultDevice returned null".to_string());
                }
                let msg_id: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                    std::mem::transmute(objc_msgSend as *const c_void);
                let msg_u64: unsafe extern "C" fn(*mut c_void, *mut c_void) -> u64 =
                    std::mem::transmute(objc_msgSend as *const c_void);
                let msg_bool: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i8 =
                    std::mem::transmute(objc_msgSend as *const c_void);
                let msg_responds: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> i8 =
                    std::mem::transmute(objc_msgSend as *const c_void);
                let msg_utf8: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *const c_char =
                    std::mem::transmute(objc_msgSend as *const c_void);

                let sel_responds = sel_registerName(b"respondsToSelector:\0".as_ptr() as *const c_char);
                let sel_name = sel_registerName(b"name\0".as_ptr() as *const c_char);
                let sel_utf8 = sel_registerName(b"UTF8String\0".as_ptr() as *const c_char);
                let sel_mem = sel_registerName(b"recommendedMaxWorkingSetSize\0".as_ptr() as *const c_char);
                let sel_max_buf = sel_registerName(b"maxBufferLength\0".as_ptr() as *const c_char);
                let sel_uni = sel_registerName(b"hasUnifiedMemory\0".as_ptr() as *const c_char);
                let sel_queue = sel_registerName(b"newCommandQueue\0".as_ptr() as *const c_char);

                let ns_name = msg_id(dev.as_ptr(), sel_name);
                let name = if !ns_name.is_null() {
                    let cs = msg_utf8(ns_name, sel_utf8);
                    if !cs.is_null() {
                        CStr::from_ptr(cs).to_string_lossy().into_owned()
                    } else {
                        "Apple Metal GPU".to_string()
                    }
                } else {
                    "Apple Metal GPU".to_string()
                };
                let max_mem = if msg_responds(dev.as_ptr(), sel_responds, sel_mem) != 0 {
                    msg_u64(dev.as_ptr(), sel_mem)
                } else {
                    0
                };
                let max_buf = if msg_responds(dev.as_ptr(), sel_responds, sel_max_buf) != 0 {
                    msg_u64(dev.as_ptr(), sel_max_buf)
                } else {
                    0
                };
                let has_unified = if msg_responds(dev.as_ptr(), sel_responds, sel_uni) != 0 {
                    msg_bool(dev.as_ptr(), sel_uni) != 0
                } else {
                    false
                };

                let queue = OwnedObj::new(msg_id(dev.as_ptr(), sel_queue));
                if queue.as_ptr().is_null() {
                    return Err("Metal newCommandQueue failed".to_string());
                }

                let ns_src = OwnedObj::new(nsstring_from_utf8(METAL_MSL_SRC));
                let sel_lib = sel_registerName(b"newLibraryWithSource:options:error:\0".as_ptr() as *const c_char);
                let msg_lib: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *mut c_void,
                    *mut c_void,
                    *mut *mut c_void,
                ) -> *mut c_void = std::mem::transmute(objc_msgSend as *const c_void);
                let mut err: *mut c_void = std::ptr::null_mut();
                let library = OwnedObj::new(msg_lib(dev.as_ptr(), sel_lib, ns_src.as_ptr(), std::ptr::null_mut(), &mut err));
                if library.as_ptr().is_null() {
                    return Err("Metal MSL library compilation failed".to_string());
                }

                // OwnedObj automatically releases all previously allocated objects if any pipeline fails!
                let pso_f32 = build_pipeline(dev.as_ptr(), library.as_ptr(), "gemv_f32")?;
                let pso_q4_0 = build_pipeline(dev.as_ptr(), library.as_ptr(), "gemv_q4_0")?;
                let pso_q8_0 = build_pipeline(dev.as_ptr(), library.as_ptr(), "gemv_q8_0")?;
                let pso_q4_k = build_pipeline(dev.as_ptr(), library.as_ptr(), "gemv_q4_k")?;
                let pso_q6_k = build_pipeline(dev.as_ptr(), library.as_ptr(), "gemv_q6_k")?;

                Ok(Self {
                    device: dev.into_raw(),
                    queue: queue.into_raw(),
                    library: library.into_raw(),
                    pso_f32: pso_f32.into_raw(),
                    pso_q4_0: pso_q4_0.into_raw(),
                    pso_q8_0: pso_q8_0.into_raw(),
                    pso_q4_k: pso_q4_k.into_raw(),
                    pso_q6_k: pso_q6_k.into_raw(),
                    info: MetalDeviceInfo {
                        name,
                        unified_memory_mb: (max_mem / 1_048_576) as usize,
                        max_buffer_bytes: if max_buf > 0 { max_buf } else { max_mem.max(1 << 30) },
                        has_unified_memory: has_unified,
                        supports_quant_kernels: true,
                    },
                    lock: Mutex::new(()),
                })
            }
        }

        /// Bind a host byte slice into a Metal buffer, using Apple Silicon zero-copy
        /// `newBufferWithBytesNoCopy` whenever page-aligned on Unified Memory.
        unsafe fn wrap_or_copy_buffer(&self, data: &[u8]) -> Result<OwnedObj, String> {
            let ptr = data.as_ptr() as *mut c_void;
            let len = data.len();
            if self.info.has_unified_memory && is_nocopy_page_aligned(ptr as usize, len) {
                let sel_nc = sel_registerName(
                    b"newBufferWithBytesNoCopy:length:options:deallocator:\0".as_ptr() as *const c_char,
                );
                let msg_nc: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *mut c_void,
                    usize,
                    u64,
                    *mut c_void,
                ) -> *mut c_void = std::mem::transmute(objc_msgSend as *const c_void);
                let buf = msg_nc(
                    self.device,
                    sel_nc,
                    ptr,
                    len,
                    MTL_RESOURCE_STORAGE_MODE_SHARED,
                    std::ptr::null_mut(),
                );
                if !buf.is_null() {
                    return Ok(OwnedObj::new(buf));
                }
            }
            let sel_cp = sel_registerName(b"newBufferWithBytes:length:options:\0".as_ptr() as *const c_char);
            let msg_cp: unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void, usize, u64) -> *mut c_void =
                std::mem::transmute(objc_msgSend as *const c_void);
            let buf = msg_cp(self.device, sel_cp, ptr, len, MTL_RESOURCE_STORAGE_MODE_SHARED);
            if buf.is_null() {
                return Err("Metal newBufferWithBytes failed".to_string());
            }
            Ok(OwnedObj::new(buf))
        }

        /// Execute quantized or F32 GEMV (`out[rows] = W[rows, cols] * x[cols]`) on Apple Metal GPU.
        /// Automatically row-shards giant >maxBufferLength matrices so 512 GB - 1 TB+ Unified Memory models never fail MTLBuffer caps.
        pub fn matvec_quant(
            &self,
            dtype: u32,
            w_bytes: &[u8],
            x: &[f32],
            rows: usize,
            cols: usize,
            out: &mut [f32],
        ) -> Result<(), String> {
            let need_w = validate_metal_quant_shape(dtype, w_bytes.len(), rows, cols)?;
            if x.len() < cols || out.len() < rows {
                return Err("Invalid Metal X/Y buffer length".to_string());
            }
            let max_buf = (self.info.max_buffer_bytes as usize).max(256 * 1_048_576);
            if need_w > max_buf && rows > 1 {
                let row_b = need_w / rows;
                let rows_per_shard = (max_buf / row_b.max(1)).max(1).min(rows);
                if rows_per_shard < rows {
                    let mut r0 = 0usize;
                    while r0 < rows {
                        let rc = (rows - r0).min(rows_per_shard);
                        let b0 = r0 * row_b;
                        let b1 = (r0 + rc) * row_b;
                        self.matvec_quant_single(dtype, &w_bytes[b0..b1], x, rc, cols, &mut out[r0..r0 + rc])?;
                        r0 += rc;
                    }
                    return Ok(());
                }
            }
            self.matvec_quant_single(dtype, &w_bytes[..need_w], x, rows, cols, out)
        }

        fn matvec_quant_single(
            &self,
            dtype: u32,
            w_bytes: &[u8],
            x: &[f32],
            rows: usize,
            cols: usize,
            out: &mut [f32],
        ) -> Result<(), String> {
            let need_w = validate_metal_quant_shape(dtype, w_bytes.len(), rows, cols)?;
            if x.len() < cols || out.len() < rows {
                return Err("Invalid Metal X/Y buffer length".to_string());
            }
            let x_nbytes = cols.checked_mul(4).ok_or("Metal X byte overflow")?;
            let y_nbytes = rows.checked_mul(4).ok_or("Metal Y byte overflow")?;
            let pso = match dtype {
                0 => self.pso_f32,
                2 => self.pso_q4_0,
                8 => self.pso_q8_0,
                12 => self.pso_q4_k,
                14 => self.pso_q6_k,
                _ => return Err(format!("Metal quantized kernel unsupported for dtype {}", dtype)),
            };
            let _guard = self.lock.lock().map_err(|_| "Metal mutex poisoned")?;
            unsafe {
                let _pool = AutoreleasePool::new();
                let bw = self.wrap_or_copy_buffer(&w_bytes[..need_w])?;
                let x_bytes = std::slice::from_raw_parts(x.as_ptr() as *const u8, x_nbytes);
                let bx = self.wrap_or_copy_buffer(x_bytes)?;
                let sel_len = sel_registerName(b"newBufferWithLength:options:\0".as_ptr() as *const c_char);
                let msg_len: unsafe extern "C" fn(*mut c_void, *mut c_void, usize, u64) -> *mut c_void =
                    std::mem::transmute(objc_msgSend as *const c_void);
                let by = OwnedObj::new(msg_len(self.device, sel_len, y_nbytes, MTL_RESOURCE_STORAGE_MODE_SHARED));
                if by.as_ptr().is_null() {
                    return Err("Metal output buffer alloc failed".to_string());
                }

                let msg0: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                    std::mem::transmute(objc_msgSend as *const c_void);
                let msg_u64: unsafe extern "C" fn(*mut c_void, *mut c_void) -> u64 =
                    std::mem::transmute(objc_msgSend as *const c_void);
                let msg_void: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                    std::mem::transmute(objc_msgSend as *const c_void);
                let sel_tew = sel_registerName(b"threadExecutionWidth\0".as_ptr() as *const c_char);
                let sel_cb = sel_registerName(b"commandBuffer\0".as_ptr() as *const c_char);
                let sel_enc = sel_registerName(b"computeCommandEncoder\0".as_ptr() as *const c_char);
                let sel_set_pso = sel_registerName(b"setComputePipelineState:\0".as_ptr() as *const c_char);
                let sel_set_buf = sel_registerName(b"setBuffer:offset:atIndex:\0".as_ptr() as *const c_char);
                let sel_set_bytes = sel_registerName(b"setBytes:length:atIndex:\0".as_ptr() as *const c_char);
                let sel_disp = sel_registerName(
                    b"dispatchThreadgroups:threadsPerThreadgroup:\0".as_ptr() as *const c_char,
                );
                let sel_end = sel_registerName(b"endEncoding\0".as_ptr() as *const c_char);
                let sel_commit = sel_registerName(b"commit\0".as_ptr() as *const c_char);
                let sel_wait = sel_registerName(b"waitUntilCompleted\0".as_ptr() as *const c_char);
                let sel_status = sel_registerName(b"status\0".as_ptr() as *const c_char);
                let sel_contents = sel_registerName(b"contents\0".as_ptr() as *const c_char);

                let cb = msg0(self.queue, sel_cb);
                if cb.is_null() {
                    return Err("Metal commandBuffer returned null".to_string());
                }
                let enc = msg0(cb, sel_enc);
                if enc.is_null() {
                    return Err("Metal computeCommandEncoder returned null".to_string());
                }
                let simd_width = (msg_u64(pso, sel_tew) as usize).clamp(8, 64);
                let (n_tg, tg_threads) = metal_gemv_dispatch_for_width(rows, simd_width);

                let msg_set_pso: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                    std::mem::transmute(objc_msgSend as *const c_void);
                let msg_set_buf: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, usize, usize) =
                    std::mem::transmute(objc_msgSend as *const c_void);
                let msg_set_bytes: unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void, usize, usize) =
                    std::mem::transmute(objc_msgSend as *const c_void);
                let msg_disp: unsafe extern "C" fn(*mut c_void, *mut c_void, MTLSize, MTLSize) =
                    std::mem::transmute(objc_msgSend as *const c_void);

                msg_set_pso(enc, sel_set_pso, pso);
                msg_set_buf(enc, sel_set_buf, bw.as_ptr(), 0, 0);
                msg_set_buf(enc, sel_set_buf, bx.as_ptr(), 0, 1);
                msg_set_buf(enc, sel_set_buf, by.as_ptr(), 0, 2);
                let dims = [rows as u32, cols as u32];
                msg_set_bytes(enc, sel_set_bytes, dims.as_ptr() as *const c_void, 8, 3);
                msg_disp(
                    enc,
                    sel_disp,
                    MTLSize { width: n_tg, height: 1, depth: 1 },
                    MTLSize { width: tg_threads, height: 1, depth: 1 },
                );
                msg_void(enc, sel_end);
                msg_void(cb, sel_commit);
                msg_void(cb, sel_wait);

                let status = msg_u64(cb, sel_status);
                if status != MTL_COMMAND_BUFFER_STATUS_COMPLETED {
                    return Err(format!("Metal commandBuffer failed with status {}", status));
                }
                let dst_ptr = msg0(by.as_ptr(), sel_contents) as *const f32;
                if dst_ptr.is_null() {
                    return Err("Metal output buffer contents() returned null".to_string());
                }
                std::ptr::copy_nonoverlapping(dst_ptr, out.as_mut_ptr(), rows);
            }
            Ok(())
        }

        pub fn raw_device(&self) -> *mut c_void {
            self.device
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod mac {
    use super::*;

    pub struct MetalRuntime {
        pub info: MetalDeviceInfo,
    }

    impl MetalRuntime {
        pub fn matvec_quant(
            &self,
            _dtype: u32,
            _w_bytes: &[u8],
            _x: &[f32],
            _rows: usize,
            _cols: usize,
            _out: &mut [f32],
        ) -> Result<(), String> {
            Err("Metal GPU backend requires macOS".to_string())
        }
    }

    pub fn get_metal_result() -> Result<Arc<MetalRuntime>, String> {
        Err("Metal GPU backend requires macOS".to_string())
    }
}

pub use mac::{get_metal_result, MetalRuntime};

pub fn get_metal() -> Option<Arc<MetalRuntime>> {
    get_metal_result().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_msl_quantized_kernels_and_nocopy_alignment() {
        for sym in [
            "kernel void gemv_f32",
            "kernel void gemv_q4_0",
            "kernel void gemv_q8_0",
            "kernel void gemv_q4_k",
            "kernel void gemv_q6_k",
            "kernel void gemm_q4_0_simdgroup",
            "__METAL_VERSION__ >= 230",
            "threads_per_simdgroup",
            "simdgroup_float8x8",
            "simd_sum(",
            "kernel void rms_norm_f32",
            "kernel void silu_mul_f32",
        ] {
            assert!(METAL_MSL_SRC.contains(sym), "Missing MSL symbol: {}", sym);
        }
        assert!(is_nocopy_page_aligned(0x4000, 0x8000));
        assert!(!is_nocopy_page_aligned(0x4004, 0x8000));
        assert!(!is_nocopy_page_aligned(0x4000, 0x1000));
        // Dynamic SIMD width dispatch across Intel (16), Apple Silicon (32), AMD (64)
        assert_eq!(metal_gemv_dispatch_for_width(17, 16), (3, 128));
        assert_eq!(metal_gemv_dispatch_for_width(5, 32), (2, 128));
        assert_eq!(metal_gemv_dispatch_for_width(5, 64), (3, 128));
        assert!(validate_metal_quant_shape(2, 18 * 4, 2, 64).is_ok());
        assert!(validate_metal_quant_shape(2, 18 * 4 - 1, 2, 64).is_err());
        assert!(validate_metal_quant_shape(2, 1024, 2, 30).is_err());
        assert!(validate_metal_quant_shape(12, 144 * 2, 2, 256).is_ok());
        assert!(validate_metal_quant_shape(12, 144 * 2, 2, 128).is_err());
        assert_eq!(metal_supported_quant_dtype(2), Some("gemv_q4_0"));
        assert_eq!(metal_supported_quant_dtype(12), Some("gemv_q4_k"));
        assert_eq!(metal_supported_quant_dtype(14), Some("gemv_q6_k"));
    }
}
