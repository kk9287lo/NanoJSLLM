//! Zero-Crate Native NVIDIA CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) + Embedded PTX 7.0 GPU Compute Backend.
//!
//! - ZERO external Cargo crates, ZERO `nvcc` / CUDA Toolkit required at build time.
//! - Dynamically loads the OS NVIDIA display driver (`nvcuda.dll` on Windows, `libcuda.so.1` on Linux)
//!   and JIT-compiles embedded warp-cooperative PTX 7.0 (`sm_70+`) kernels directly to native GPU machine code
//!   (Volta / Turing / Ampere / Ada Lovelace RTX 40xx / Hopper / Blackwell).
//! - Gracefully returns `None` on non-NVIDIA systems so CPU execution always works seamlessly.
//! - Supports 8 native GGUF quantization formats on GPU (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`),
//!   multi-token Batch GEMM (`grid.y = n_tok`), fused GPU `silu_mul` + `axpy` MoE bursts, and GPU parallel argmax!

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

type CuResult = i32;
type CuDevice = i32;
type CuDevicePtr = u64;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuStream = *mut c_void;
type CuEvent = *mut c_void;
type CuGraph = *mut c_void;
type CuGraphExec = *mut c_void;

const CUDA_SUCCESS: CuResult = 0;

struct CudaDriver {
    cu_init: unsafe extern "C" fn(u32) -> CuResult,
    cu_device_get_count: unsafe extern "C" fn(*mut i32) -> CuResult,
    cu_device_get: unsafe extern "C" fn(*mut CuDevice, i32) -> CuResult,
    cu_device_get_name: unsafe extern "C" fn(*mut u8, i32, CuDevice) -> CuResult,
    cu_device_get_attribute: unsafe extern "C" fn(*mut i32, i32, CuDevice) -> CuResult,
    cu_ctx_create_v2: unsafe extern "C" fn(*mut CuContext, u32, CuDevice) -> CuResult,
    cu_ctx_destroy_v2: unsafe extern "C" fn(CuContext) -> CuResult,
    cu_ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
    cu_mem_get_info_v2: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
    cu_mem_alloc_v2: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    cu_mem_free_v2: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    cu_mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> CuResult,
    cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> CuResult,
    cu_memcpy_htod_v2: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    cu_memcpy_htod_async_v2: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult,
    cu_memcpy_dtoh_async_v2: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult,
    cu_memcpy_dtod_async_v2: unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult,
    cu_memset_d8_async: unsafe extern "C" fn(CuDevicePtr, u8, usize, CuStream) -> CuResult,
    cu_stream_create: unsafe extern "C" fn(*mut CuStream, u32) -> CuResult,
    cu_stream_destroy_v2: unsafe extern "C" fn(CuStream) -> CuResult,
    cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    cu_module_load_data_ex: unsafe extern "C" fn(
        *mut CuModule,
        *const c_void,
        u32,
        *mut i32,
        *mut *mut c_void,
    ) -> CuResult,
    cu_module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
    cu_module_get_function: unsafe extern "C" fn(*mut CuFunction, CuModule, *const u8) -> CuResult,
    cu_module_get_global_v2:
        unsafe extern "C" fn(*mut CuDevicePtr, *mut usize, CuModule, *const u8) -> CuResult,
    cu_launch_kernel: unsafe extern "C" fn(
        CuFunction,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    cu_stream_begin_capture: Option<unsafe extern "C" fn(CuStream, u32) -> CuResult>,
    cu_stream_end_capture: Option<unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult>,
    cu_graph_instantiate_with_flags: Option<unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult>,
    cu_graph_launch: Option<unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult>,
    cu_graph_exec_destroy: Option<unsafe extern "C" fn(CuGraphExec) -> CuResult>,
    cu_graph_destroy: Option<unsafe extern "C" fn(CuGraph) -> CuResult>,
    cu_event_create: Option<unsafe extern "C" fn(*mut CuEvent, u32) -> CuResult>,
    cu_event_destroy_v2: Option<unsafe extern "C" fn(CuEvent) -> CuResult>,
    cu_event_record: Option<unsafe extern "C" fn(CuEvent, CuStream) -> CuResult>,
    cu_stream_wait_event: Option<unsafe extern "C" fn(CuStream, CuEvent, u32) -> CuResult>,
}

unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

impl CudaDriver {
    #[cfg(windows)]
    fn load() -> Result<Self, String> {
        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryA(name: *const u8) -> *mut c_void;
            fn GetProcAddress(h: *mut c_void, name: *const u8) -> *const c_void;
        }
        unsafe {
            let h = LoadLibraryA(b"nvcuda.dll\0".as_ptr());
            if h.is_null() {
                return Err("nvcuda.dll not found".to_string());
            }
            let sym = |name: &[u8]| -> Result<*const c_void, String> {
                let p = GetProcAddress(h, name.as_ptr());
                if p.is_null() {
                    Err(format!(
                        "missing nvcuda.dll symbol {}",
                        String::from_utf8_lossy(&name[..name.len().saturating_sub(1)])
                    ))
                } else {
                    Ok(p)
                }
            };
            Ok(Self {
                cu_init: std::mem::transmute(sym(b"cuInit\0")?),
                cu_device_get_count: std::mem::transmute(sym(b"cuDeviceGetCount\0")?),
                cu_device_get: std::mem::transmute(sym(b"cuDeviceGet\0")?),
                cu_device_get_name: std::mem::transmute(sym(b"cuDeviceGetName\0")?),
                cu_device_get_attribute: std::mem::transmute(sym(b"cuDeviceGetAttribute\0")?),
                cu_ctx_create_v2: std::mem::transmute(sym(b"cuCtxCreate_v2\0")?),
                cu_ctx_destroy_v2: std::mem::transmute(sym(b"cuCtxDestroy_v2\0")?),
                cu_ctx_set_current: std::mem::transmute(sym(b"cuCtxSetCurrent\0")?),
                cu_mem_get_info_v2: std::mem::transmute(sym(b"cuMemGetInfo_v2\0")?),
                cu_mem_alloc_v2: std::mem::transmute(sym(b"cuMemAlloc_v2\0")?),
                cu_mem_free_v2: std::mem::transmute(sym(b"cuMemFree_v2\0")?),
                cu_mem_host_alloc: std::mem::transmute(sym(b"cuMemHostAlloc\0")?),
                cu_mem_free_host: std::mem::transmute(sym(b"cuMemFreeHost\0")?),
                cu_memcpy_htod_v2: std::mem::transmute(sym(b"cuMemcpyHtoD_v2\0")?),
                cu_memcpy_htod_async_v2: std::mem::transmute(sym(b"cuMemcpyHtoDAsync_v2\0")?),
                cu_memcpy_dtoh_async_v2: std::mem::transmute(sym(b"cuMemcpyDtoHAsync_v2\0")?),
                cu_memcpy_dtod_async_v2: std::mem::transmute(sym(b"cuMemcpyDtoDAsync_v2\0")?),
                cu_memset_d8_async: std::mem::transmute(sym(b"cuMemsetD8Async\0")?),
                cu_stream_create: std::mem::transmute(sym(b"cuStreamCreate\0")?),
                cu_stream_destroy_v2: std::mem::transmute(sym(b"cuStreamDestroy_v2\0")?),
                cu_stream_synchronize: std::mem::transmute(sym(b"cuStreamSynchronize\0")?),
                cu_module_load_data_ex: std::mem::transmute(sym(b"cuModuleLoadDataEx\0")?),
                cu_module_unload: std::mem::transmute(sym(b"cuModuleUnload\0")?),
                cu_module_get_function: std::mem::transmute(sym(b"cuModuleGetFunction\0")?),
                cu_module_get_global_v2: std::mem::transmute(sym(b"cuModuleGetGlobal_v2\0")?),
                cu_launch_kernel: std::mem::transmute(sym(b"cuLaunchKernel\0")?),
                cu_stream_begin_capture: {
                    let p = GetProcAddress(h, b"cuStreamBeginCapture_v2\0".as_ptr());
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
                cu_stream_end_capture: {
                    let p = GetProcAddress(h, b"cuStreamEndCapture\0".as_ptr());
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
                cu_graph_instantiate_with_flags: {
                    let p = GetProcAddress(h, b"cuGraphInstantiateWithFlags\0".as_ptr());
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
                cu_graph_launch: {
                    let p = GetProcAddress(h, b"cuGraphLaunch\0".as_ptr());
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
                cu_graph_exec_destroy: {
                    let p = GetProcAddress(h, b"cuGraphExecDestroy\0".as_ptr());
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
                cu_graph_destroy: {
                    let p = GetProcAddress(h, b"cuGraphDestroy\0".as_ptr());
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
                cu_event_create: {
                    let p = GetProcAddress(h, b"cuEventCreate\0".as_ptr());
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
                cu_event_destroy_v2: {
                    let p = GetProcAddress(h, b"cuEventDestroy_v2\0".as_ptr());
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
                cu_event_record: {
                    let p = GetProcAddress(h, b"cuEventRecord\0".as_ptr());
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
                cu_stream_wait_event: {
                    let p = GetProcAddress(h, b"cuStreamWaitEvent\0".as_ptr());
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
            })
        }
    }

    #[cfg(unix)]
    fn load() -> Result<Self, String> {
        use core::ffi::c_char;
        extern "C" {
            fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *const c_void;
        }
        unsafe {
            let candidates: &[&[u8]] = &[
                b"libcuda.so.1\0",
                b"libcuda.so\0",
                b"/usr/lib/wsl/lib/libcuda.so.1\0",
                b"/usr/lib/x86_64-linux-gnu/libcuda.so.1\0",
                b"/usr/lib/aarch64-linux-gnu/libcuda.so.1\0",
                b"/usr/lib64/libcuda.so.1\0",
                b"/usr/lib/libcuda.so.1\0",
                b"/run/opengl-driver/lib/libcuda.so.1\0",
            ];
            let mut h: *mut c_void = std::ptr::null_mut();
            for c in candidates {
                h = dlopen(c.as_ptr() as *const c_char, 1 /* RTLD_LAZY */);
                if !h.is_null() {
                    break;
                }
            }
            if h.is_null() {
                return Err("libcuda.so.1 not found".to_string());
            }
            let sym = |name: &[u8]| -> Result<*const c_void, String> {
                let p = dlsym(h, name.as_ptr() as *const c_char);
                if p.is_null() {
                    Err(format!(
                        "missing libcuda symbol {}",
                        String::from_utf8_lossy(&name[..name.len().saturating_sub(1)])
                    ))
                } else {
                    Ok(p)
                }
            };
            Ok(Self {
                cu_init: std::mem::transmute(sym(b"cuInit\0")?),
                cu_device_get_count: std::mem::transmute(sym(b"cuDeviceGetCount\0")?),
                cu_device_get: std::mem::transmute(sym(b"cuDeviceGet\0")?),
                cu_device_get_name: std::mem::transmute(sym(b"cuDeviceGetName\0")?),
                cu_device_get_attribute: std::mem::transmute(sym(b"cuDeviceGetAttribute\0")?),
                cu_ctx_create_v2: std::mem::transmute(sym(b"cuCtxCreate_v2\0")?),
                cu_ctx_destroy_v2: std::mem::transmute(sym(b"cuCtxDestroy_v2\0")?),
                cu_ctx_set_current: std::mem::transmute(sym(b"cuCtxSetCurrent\0")?),
                cu_mem_get_info_v2: std::mem::transmute(sym(b"cuMemGetInfo_v2\0")?),
                cu_mem_alloc_v2: std::mem::transmute(sym(b"cuMemAlloc_v2\0")?),
                cu_mem_free_v2: std::mem::transmute(sym(b"cuMemFree_v2\0")?),
                cu_mem_host_alloc: std::mem::transmute(sym(b"cuMemHostAlloc\0")?),
                cu_mem_free_host: std::mem::transmute(sym(b"cuMemFreeHost\0")?),
                cu_memcpy_htod_v2: std::mem::transmute(sym(b"cuMemcpyHtoD_v2\0")?),
                cu_memcpy_htod_async_v2: std::mem::transmute(sym(b"cuMemcpyHtoDAsync_v2\0")?),
                cu_memcpy_dtoh_async_v2: std::mem::transmute(sym(b"cuMemcpyDtoHAsync_v2\0")?),
                cu_memcpy_dtod_async_v2: std::mem::transmute(sym(b"cuMemcpyDtoDAsync_v2\0")?),
                cu_memset_d8_async: std::mem::transmute(sym(b"cuMemsetD8Async\0")?),
                cu_stream_create: std::mem::transmute(sym(b"cuStreamCreate\0")?),
                cu_stream_destroy_v2: std::mem::transmute(sym(b"cuStreamDestroy_v2\0")?),
                cu_stream_synchronize: std::mem::transmute(sym(b"cuStreamSynchronize\0")?),
                cu_module_load_data_ex: std::mem::transmute(sym(b"cuModuleLoadDataEx\0")?),
                cu_module_unload: std::mem::transmute(sym(b"cuModuleUnload\0")?),
                cu_module_get_function: std::mem::transmute(sym(b"cuModuleGetFunction\0")?),
                cu_module_get_global_v2: std::mem::transmute(sym(b"cuModuleGetGlobal_v2\0")?),
                cu_launch_kernel: std::mem::transmute(sym(b"cuLaunchKernel\0")?),
                cu_stream_begin_capture: {
                    let p = dlsym(h, b"cuStreamBeginCapture_v2\0".as_ptr() as *const c_char);
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
                cu_stream_end_capture: {
                    let p = dlsym(h, b"cuStreamEndCapture\0".as_ptr() as *const c_char);
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
                cu_graph_instantiate_with_flags: {
                    let p = dlsym(h, b"cuGraphInstantiateWithFlags\0".as_ptr() as *const c_char);
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
                cu_graph_launch: {
                    let p = dlsym(h, b"cuGraphLaunch\0".as_ptr() as *const c_char);
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
                cu_graph_exec_destroy: {
                    let p = dlsym(h, b"cuGraphExecDestroy\0".as_ptr() as *const c_char);
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
                cu_graph_destroy: {
                    let p = dlsym(h, b"cuGraphDestroy\0".as_ptr() as *const c_char);
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
                cu_event_create: {
                    let p = dlsym(h, b"cuEventCreate\0".as_ptr() as *const c_char);
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
                cu_event_destroy_v2: {
                    let p = dlsym(h, b"cuEventDestroy_v2\0".as_ptr() as *const c_char);
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
                cu_event_record: {
                    let p = dlsym(h, b"cuEventRecord\0".as_ptr() as *const c_char);
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
                cu_stream_wait_event: {
                    let p = dlsym(h, b"cuStreamWaitEvent\0".as_ptr() as *const c_char);
                    if p.is_null() { None } else { Some(std::mem::transmute(p)) }
                },
            })
        }
    }

    #[cfg(not(any(windows, unix)))]
    fn load() -> Result<Self, String> {
        Err("CUDA unsupported on this OS".to_string())
    }
}

// ============================================================================
// Hand-Assembled PTX 7.0 (sm_70+) Warp-Cooperative Quantized GPU Kernels
// 1 Warp (32 threads) per output row, 4 Warps (128 threads) per block,
// grid.y = n_tok for multi-token weight-reuse batched GEMM!
// ============================================================================
const CUDA_PTX_SRC: &str = concat!(
    r#"
.version 7.0
.target sm_70
.address_size 64

// Shared L1/L2-cached codebook grids for IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_S/M, and KSIGNS_IQ2XS:
//   [0..2048]      IQ2XXS_GRID (256 x 8B)
//   [2048..6144]   IQ2XS_GRID  (512 x 8B)
//   [6144..14336]  IQ2S_GRID   (1024 x 8B)
//   [14336..15360] IQ3XXS_GRID (256 x 4B)
//   [15360..17408] IQ3S_GRID   (512 x 4B)
//   [17408..33792] IQ1S_UTRIT  (2048 x 8B unpacked {0, 1, 2})
//   [33792..33920] KSIGNS_IQ2XS (128B parity-completed 8-bit sign LUT)
.global .align 16 .u8 g_iq_tables[33920];

// ---- 1. F32 GEMV / Batch GEMM (1 warp = 32 lanes / row) ----
.visible .entry gemv_f32(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y,
    .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;           // lane = tid & 31
    shr.u32 %r5, %r3, 5;            // warp = tid >> 5
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;          // row = ctaid.x * 4 + warp
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra F32_RET;

    mov.u32 %r8, %ctaid.y;          // tok
    mul.wide.u32 %rd4, %r7, %r2;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd1, %rd4;       // w_row = W + row * cols * 4

    mul.wide.u32 %rd6, %r8, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;       // x_tok = X + tok * cols * 4

    mov.f32 %f1, 0f00000000;
    or.b64 %rd8, %rd5, %rd7;
    and.b64 %rd8, %rd8, 15;
    setp.ne.u64 %p2, %rd8, 0;
    @%p2 bra F32_UNALIGNED;
    shr.u32 %r10, %r2, 2;           // cols4 = cols / 4
    shl.b32 %r11, %r10, 2;          // aligned = cols4 * 4
    mov.u32 %r9, %r4;               // i4 = lane
F32_V4_LOOP:
    setp.ge.u32 %p2, %r9, %r10;
    @%p2 bra F32_TAIL_INIT;
    mul.wide.u32 %rd8, %r9, 16;
    add.u64 %rd9, %rd5, %rd8;
    add.u64 %rd10, %rd7, %rd8;
    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd9];
    ld.global.v4.f32 {%f6, %f7, %f8, %f9}, [%rd10];
    fma.rn.f32 %f1, %f2, %f6, %f1;
    fma.rn.f32 %f1, %f3, %f7, %f1;
    fma.rn.f32 %f1, %f4, %f8, %f1;
    fma.rn.f32 %f1, %f5, %f9, %f1;
    add.u32 %r9, %r9, 32;
    bra F32_V4_LOOP;
F32_UNALIGNED:
    mov.u32 %r11, 0;
F32_TAIL_INIT:
    add.u32 %r9, %r11, %r4;
F32_LOOP:
    setp.ge.u32 %p2, %r9, %r2;
    @%p2 bra F32_REDUCE;
    mul.wide.u32 %rd8, %r9, 4;
    add.u64 %rd9, %rd5, %rd8;
    add.u64 %rd10, %rd7, %rd8;
    ld.global.f32 %f2, [%rd9];
    ld.global.f32 %f3, [%rd10];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r9, %r9, 32;
    bra F32_LOOP;

F32_REDUCE:
    shfl.sync.bfly.b32 %f4, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f4;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra F32_RET;
    mul.wide.u32 %rd11, %r8, %r1;
    cvt.u64.u32 %rd8, %r7;
    add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd3, %rd11;
    st.global.f32 [%rd11], %f1;
F32_RET:
    ret;
}

// ---- 2. F16 GEMV / Batch GEMM ----
.visible .entry gemv_f16(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y,
    .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b16 %h<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra F16_RET;

    mov.u32 %r8, %ctaid.y;
    mul.wide.u32 %rd4, %r7, %r2;
    shl.b64 %rd4, %rd4, 1;
    add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r9, %r4;
F16_LOOP:
    setp.ge.u32 %p2, %r9, %r2;
    @%p2 bra F16_REDUCE;
    mul.wide.u32 %rd8, %r9, 2;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9];
    cvt.f32.f16 %f2, %h1;
    shl.b64 %rd8, %rd8, 1;
    add.u64 %rd10, %rd7, %rd8;
    ld.global.f32 %f3, [%rd10];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r9, %r9, 32;
    bra F16_LOOP;

F16_REDUCE:
    shfl.sync.bfly.b32 %f4, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f4;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra F16_RET;
    mul.wide.u32 %rd11, %r8, %r1;
    cvt.u64.u32 %rd8, %r7;
    add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd3, %rd11;
    st.global.f32 [%rd11], %f1;
F16_RET:
    ret;
}

// ---- 3. BF16 GEMV / Batch GEMM ----
.visible .entry gemv_bf16(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y,
    .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra BF16_RET;

    mov.u32 %r8, %ctaid.y;
    mul.wide.u32 %rd4, %r7, %r2;
    shl.b64 %rd4, %rd4, 1;
    add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r9, %r4;
BF16_LOOP:
    setp.ge.u32 %p2, %r9, %r2;
    @%p2 bra BF16_REDUCE;
    mul.wide.u32 %rd8, %r9, 2;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.u16 %r10, [%rd9];
    shl.b32 %r10, %r10, 16;
    mov.b32 %f2, %r10;
    shl.b64 %rd8, %rd8, 1;
    add.u64 %rd10, %rd7, %rd8;
    ld.global.f32 %f3, [%rd10];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r9, %r9, 32;
    bra BF16_LOOP;

BF16_REDUCE:
    shfl.sync.bfly.b32 %f4, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f4;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra BF16_RET;
    mul.wide.u32 %rd11, %r8, %r1;
    cvt.u64.u32 %rd8, %r7;
    add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd3, %rd11;
    st.global.f32 [%rd11], %f1;
BF16_RET:
    ret;
}

// ---- 4. Q4_0 GEMV / Batch GEMM (32 el / 18B block: 1 warp processes entire block!) ----
.visible .entry gemv_q4_0(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y,
    .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .s32 %s<4>;
    .reg .u32 %r<20>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;           // lane 0..31
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;          // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra Q40_RET;

    mov.u32 %r8, %ctaid.y;          // tok
    shr.u32 %r9, %r2, 5;            // nb = cols / 32
    mul.lo.u32 %r10, %r9, 18;       // row_bytes = nb * 18
    mul.wide.u32 %rd4, %r7, %r10;
    add.u64 %rd5, %rd1, %rd4;       // w_row

    mul.wide.u32 %rd6, %r8, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;       // x_tok

    and.b32 %r11, %r4, 15;          // byte_idx = lane & 15
    shr.u32 %r12, %r4, 4;           // hi_flag = lane >> 4 (0 or 1)
    shl.b32 %r12, %r12, 2;          // shift = 0 or 4
    add.u32 %r13, %r11, 2;          // byte_off_in_blk = 2 + (lane & 15)
    cvt.u64.u32 %rd12, %r13;
    mul.wide.u32 %rd13, %r4, 4;     // lane * 4

    mov.f32 %f1, 0f00000000;
    mov.u32 %r14, 0;                // b = 0
Q40_LOOP:
    setp.ge.u32 %p2, %r14, %r9;
    @%p2 bra Q40_REDUCE;
    mul.wide.u32 %rd8, %r14, 18;
    add.u64 %rd9, %rd5, %rd8;       // blk_ptr
    ld.global.b16 %h1, [%rd9];
    cvt.f32.f16 %f2, %h1;           // d
    add.u64 %rd10, %rd9, %rd12;
    ld.global.u8 %r15, [%rd10];
    shr.u32 %r15, %r15, %r12;
    and.b32 %r15, %r15, 15;
    sub.s32 %s1, %r15, 8;
    cvt.rn.f32.s32 %f3, %s1;        // q = nib - 8
    mul.f32 %f3, %f3, %f2;          // w_val = d * q
    mul.wide.u32 %rd11, %r14, 128;  // b * 32 * 4
    add.u64 %rd11, %rd11, %rd13;
    add.u64 %rd11, %rd7, %rd11;
    ld.global.f32 %f4, [%rd11];
    fma.rn.f32 %f1, %f3, %f4, %f1;
    add.u32 %r14, %r14, 1;
    bra Q40_LOOP;

Q40_REDUCE:
    shfl.sync.bfly.b32 %f5, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f5;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra Q40_RET;
    mul.wide.u32 %rd11, %r8, %r1;
    cvt.u64.u32 %rd8, %r7;
    add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd3, %rd11;
    st.global.f32 [%rd11], %f1;
Q40_RET:
    ret;
}

// ---- 5. Q8_0 GEMV / Batch GEMM (32 el / 34B block: 1 warp processes entire block!) ----
.visible .entry gemv_q8_0(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y,
    .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .s32 %s<4>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra Q80_RET;

    mov.u32 %r8, %ctaid.y;
    shr.u32 %r9, %r2, 5;            // nb = cols / 32
    mul.lo.u32 %r10, %r9, 34;       // row_bytes = nb * 34
    mul.wide.u32 %rd4, %r7, %r10;
    add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;

    add.u32 %r11, %r4, 2;
    cvt.u64.u32 %rd12, %r11;
    mul.wide.u32 %rd13, %r4, 4;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r14, 0;
Q80_LOOP:
    setp.ge.u32 %p2, %r14, %r9;
    @%p2 bra Q80_REDUCE;
    mul.wide.u32 %rd8, %r14, 34;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9];
    cvt.f32.f16 %f2, %h1;
    add.u64 %rd10, %rd9, %rd12;
    ld.global.s8 %s1, [%rd10];
    cvt.rn.f32.s32 %f3, %s1;
    mul.f32 %f3, %f3, %f2;
    mul.wide.u32 %rd11, %r14, 128;
    add.u64 %rd11, %rd11, %rd13;
    add.u64 %rd11, %rd7, %rd11;
    ld.global.f32 %f4, [%rd11];
    fma.rn.f32 %f1, %f3, %f4, %f1;
    add.u32 %r14, %r14, 1;
    bra Q80_LOOP;

Q80_REDUCE:
    shfl.sync.bfly.b32 %f5, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f5;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra Q80_RET;
    mul.wide.u32 %rd11, %r8, %r1;
    cvt.u64.u32 %rd8, %r7;
    add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd3, %rd11;
    st.global.f32 [%rd11], %f1;
Q80_RET:
    ret;
}
"#,
    r#"
// ---- 6. Q4_K GEMV / Batch GEMM (256 el / 144B superblock, warp-cooperative!) ----
.visible .entry gemv_q4_k(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y,
    .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<6>;
    .reg .b16 %h<4>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;           // lane 0..31
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;          // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra Q4K_RET;

    mov.u32 %r8, %ctaid.y;          // tok
    shr.u32 %r9, %r2, 8;            // nb = cols / 256
    mul.lo.u32 %r10, %r9, 144;      // row_bytes
    mul.wide.u32 %rd4, %r7, %r10;
    add.u64 %rd5, %rd1, %rd4;       // w_row
    mul.wide.u32 %rd6, %r8, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;       // x_tok

    cvt.u64.u32 %rd13, %r4;         // lane (u64)
    mov.f32 %f1, 0f00000000;
    mov.u32 %r11, 0;                // b = 0
Q4K_BLK:
    setp.ge.u32 %p2, %r11, %r9;
    @%p2 bra Q4K_REDUCE;
    mul.wide.u32 %rd8, %r11, 144;
    add.u64 %rd9, %rd5, %rd8;       // blk_ptr
    ld.global.b16 %h1, [%rd9];
    ld.global.b16 %h2, [%rd9+2];
    cvt.f32.f16 %f2, %h1;           // d
    cvt.f32.f16 %f3, %h2;           // dmin

    // Load 12 scale bytes into 3 u32 words (s0=[4..7], s1=[8..11], s2=[12..15])
    ld.global.u32 %r12, [%rd9+4];
    ld.global.u32 %r13, [%rd9+8];
    ld.global.u32 %r14, [%rd9+12];

    mul.wide.u32 %rd10, %r11, 1024; // b * 256 * 4
    add.u64 %rd10, %rd7, %rd10;     // x_blk
    shl.b64 %rd11, %rd13, 2;
    add.u64 %rd10, %rd10, %rd11;    // x_blk + lane * 4
    add.u64 %rd12, %rd9, 16;
    add.u64 %rd12, %rd12, %rd13;    // qs_ptr = blk + 16 + lane

    mov.u32 %r15, 0;                // chunk = 0..3
Q4K_CHUNK:
    setp.ge.u32 %p3, %r15, 4;
    @%p3 bra Q4K_BLK_NEXT;
    // Decode (sc1, m1) for is = chunk*2 and (sc2, m2) for is = chunk*2 + 1
    setp.lt.u32 %p4, %r15, 2;
    @%p4 bra Q4K_SC_LO;
    // chunk 2 or 3 (is = 4,5 or 6,7)
    sub.u32 %r16, %r15, 2;          // 0 or 1
    shl.b32 %r17, %r16, 4;          // bit_shift = 0 or 16
    shr.u32 %r18, %r14, %r17;       // pair of bytes from s2
    shr.u32 %r19, %r12, %r17;       // top bits for sc from s0
    shr.u32 %r20, %r13, %r17;       // top bits for m from s1
    // sc1 = (s2[0] & 15) | ((s0[0] >> 6) << 4); m1 = (s2[0] >> 4) & 15 | ((s1[0] >> 6) << 4)
    and.b32 %r21, %r18, 15;
    shr.u32 %r22, %r19, 6; and.b32 %r22, %r22, 3; shl.b32 %r22, %r22, 4; or.b32 %r21, %r21, %r22;
    shr.u32 %r23, %r18, 4; and.b32 %r23, %r23, 15;
    shr.u32 %r24, %r20, 6; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24;
    // sc2, m2 from next byte (+8 bits)
    shr.u32 %r18, %r18, 8; shr.u32 %r19, %r19, 8; shr.u32 %r20, %r20, 8;
    and.b32 %r25, %r18, 15;
    shr.u32 %r22, %r19, 6; and.b32 %r22, %r22, 3; shl.b32 %r22, %r22, 4; or.b32 %r25, %r25, %r22;
    shr.u32 %r26, %r18, 4; and.b32 %r26, %r26, 15;
    shr.u32 %r24, %r20, 6; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r26, %r26, %r24;
    bra Q4K_SC_DONE;
Q4K_SC_LO:
    // chunk 0 or 1 (is = 0,1 or 2,3)
    shl.b32 %r17, %r15, 4;          // bit_shift = 0 or 16
    shr.u32 %r19, %r12, %r17;
    shr.u32 %r20, %r13, %r17;
    and.b32 %r21, %r19, 63;         // sc1
    and.b32 %r23, %r20, 63;         // m1
    shr.u32 %r19, %r19, 8;
    shr.u32 %r20, %r20, 8;
    and.b32 %r25, %r19, 63;         // sc2
    and.b32 %r26, %r20, 63;         // m2
Q4K_SC_DONE:
    cvt.rn.f32.u32 %f4, %r21; mul.f32 %f4, %f4, %f2;    // d1 = d * sc1
    cvt.rn.f32.u32 %f5, %r23; mul.f32 %f5, %f5, %f3;    // mn1 = dmin * m1
    cvt.rn.f32.u32 %f6, %r25; mul.f32 %f6, %f6, %f2;    // d2 = d * sc2
    cvt.rn.f32.u32 %f7, %r26; mul.f32 %f7, %f7, %f3;    // mn2 = dmin * m2

    ld.global.u8 %r27, [%rd12];
    and.b32 %r28, %r27, 15;
    shr.u32 %r29, %r27, 4;
    cvt.rn.f32.u32 %f8, %r28;
    cvt.rn.f32.u32 %f9, %r29;
    mul.f32 %f8, %f8, %f4; sub.f32 %f8, %f8, %f5;       // w_lo = d1*qlo - mn1
    mul.f32 %f9, %f9, %f6; sub.f32 %f9, %f9, %f7;       // w_hi = d2*qhi - mn2

    ld.global.f32 %f10, [%rd10];
    ld.global.f32 %f11, [%rd10+128];
    fma.rn.f32 %f1, %f8, %f10, %f1;
    fma.rn.f32 %f1, %f9, %f11, %f1;

    add.u64 %rd12, %rd12, 32;
    add.u64 %rd10, %rd10, 256;
    add.u32 %r15, %r15, 1;
    bra Q4K_CHUNK;

Q4K_BLK_NEXT:
    add.u32 %r11, %r11, 1;
    bra Q4K_BLK;

Q4K_REDUCE:
    shfl.sync.bfly.b32 %f12, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f12;

    setp.ne.u32 %p5, %r4, 0;
    @%p5 bra Q4K_RET;
    mul.wide.u32 %rd14, %r8, %r1;
    cvt.u64.u32 %rd15, %r7;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd3, %rd14;
    st.global.f32 [%rd14], %f1;
Q4K_RET:
    ret;
}

// ---- 7. Q5_K GEMV / Batch GEMM (256 el / 176B superblock, warp-cooperative!) ----
.visible .entry gemv_q5_k(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y,
    .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<6>;
    .reg .b16 %h<4>;
    .reg .u32 %r<40>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra Q5K_RET;

    mov.u32 %r8, %ctaid.y;
    shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 176;
    mul.wide.u32 %rd4, %r7, %r10;
    add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;

    cvt.u64.u32 %rd13, %r4;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r11, 0;
Q5K_BLK:
    setp.ge.u32 %p2, %r11, %r9;
    @%p2 bra Q5K_REDUCE;
    mul.wide.u32 %rd8, %r11, 176;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9];
    ld.global.b16 %h2, [%rd9+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
    ld.global.u32 %r12, [%rd9+4];
    ld.global.u32 %r13, [%rd9+8];
    ld.global.u32 %r14, [%rd9+12];

    add.u64 %rd15, %rd9, 16;
    add.u64 %rd15, %rd15, %rd13;
    ld.global.u8 %r30, [%rd15];     // qh[lane]

    mul.wide.u32 %rd10, %r11, 1024;
    add.u64 %rd10, %rd7, %rd10;
    shl.b64 %rd11, %rd13, 2;
    add.u64 %rd10, %rd10, %rd11;
    add.u64 %rd12, %rd9, 48;
    add.u64 %rd12, %rd12, %rd13;    // qs[lane]

    mov.u32 %r15, 0;
Q5K_CHUNK:
    setp.ge.u32 %p3, %r15, 4;
    @%p3 bra Q5K_BLK_NEXT;
    setp.lt.u32 %p4, %r15, 2;
    @%p4 bra Q5K_SC_LO;
    sub.u32 %r16, %r15, 2;
    shl.b32 %r17, %r16, 4;
    shr.u32 %r18, %r14, %r17;
    shr.u32 %r19, %r12, %r17;
    shr.u32 %r20, %r13, %r17;
    and.b32 %r21, %r18, 15;
    shr.u32 %r22, %r19, 6; and.b32 %r22, %r22, 3; shl.b32 %r22, %r22, 4; or.b32 %r21, %r21, %r22;
    shr.u32 %r23, %r18, 4; and.b32 %r23, %r23, 15;
    shr.u32 %r24, %r20, 6; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24;
    shr.u32 %r18, %r18, 8; shr.u32 %r19, %r19, 8; shr.u32 %r20, %r20, 8;
    and.b32 %r25, %r18, 15;
    shr.u32 %r22, %r19, 6; and.b32 %r22, %r22, 3; shl.b32 %r22, %r22, 4; or.b32 %r25, %r25, %r22;
    shr.u32 %r26, %r18, 4; and.b32 %r26, %r26, 15;
    shr.u32 %r24, %r20, 6; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r26, %r26, %r24;
    bra Q5K_SC_DONE;
Q5K_SC_LO:
    shl.b32 %r17, %r15, 4;
    shr.u32 %r19, %r12, %r17;
    shr.u32 %r20, %r13, %r17;
    and.b32 %r21, %r19, 63;
    and.b32 %r23, %r20, 63;
    shr.u32 %r19, %r19, 8;
    shr.u32 %r20, %r20, 8;
    and.b32 %r25, %r19, 63;
    and.b32 %r26, %r20, 63;
Q5K_SC_DONE:
    cvt.rn.f32.u32 %f4, %r21; mul.f32 %f4, %f4, %f2;
    cvt.rn.f32.u32 %f5, %r23; mul.f32 %f5, %f5, %f3;
    cvt.rn.f32.u32 %f6, %r25; mul.f32 %f6, %f6, %f2;
    cvt.rn.f32.u32 %f7, %r26; mul.f32 %f7, %f7, %f3;

    ld.global.u8 %r27, [%rd12];
    and.b32 %r28, %r27, 15;
    shr.u32 %r29, %r27, 4;
    // Inject high bits from qh_cur (%r30)
    and.b32 %r31, %r30, 1; shl.b32 %r31, %r31, 4; or.b32 %r28, %r28, %r31;
    and.b32 %r32, %r30, 2; shl.b32 %r32, %r32, 3; or.b32 %r29, %r29, %r32;
    shr.u32 %r30, %r30, 2;

    cvt.rn.f32.u32 %f8, %r28;
    cvt.rn.f32.u32 %f9, %r29;
    mul.f32 %f8, %f8, %f4; sub.f32 %f8, %f8, %f5;
    mul.f32 %f9, %f9, %f6; sub.f32 %f9, %f9, %f7;

    ld.global.f32 %f10, [%rd10];
    ld.global.f32 %f11, [%rd10+128];
    fma.rn.f32 %f1, %f8, %f10, %f1;
    fma.rn.f32 %f1, %f9, %f11, %f1;

    add.u64 %rd12, %rd12, 32;
    add.u64 %rd10, %rd10, 256;
    add.u32 %r15, %r15, 1;
    bra Q5K_CHUNK;

Q5K_BLK_NEXT:
    add.u32 %r11, %r11, 1;
    bra Q5K_BLK;

Q5K_REDUCE:
    shfl.sync.bfly.b32 %f12, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f12;

    setp.ne.u32 %p5, %r4, 0;
    @%p5 bra Q5K_RET;
    mul.wide.u32 %rd14, %r8, %r1;
    cvt.u64.u32 %rd15, %r7;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd3, %rd14;
    st.global.f32 [%rd14], %f1;
Q5K_RET:
    ret;
}

// ---- 8. Q6_K GEMV / Batch GEMM (256 el / 210B superblock, warp-cooperative!) ----
.visible .entry gemv_q6_k(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y,
    .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<5>;
    .reg .b16 %h<2>;
    .reg .s32 %s<10>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;           // lane 0..31
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;          // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra Q6K_RET;

    mov.u32 %r8, %ctaid.y;          // tok
    shr.u32 %r9, %r2, 8;            // nb = cols / 256
    mul.lo.u32 %r10, %r9, 210;
    mul.wide.u32 %rd4, %r7, %r10;
    add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;

    cvt.u64.u32 %rd13, %r4;
    shr.u32 %r12, %r4, 4;           // is = lane >> 4 (0 or 1)
    cvt.u64.u32 %rd14, %r12;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r11, 0;
Q6K_BLK:
    setp.ge.u32 %p2, %r11, %r9;
    @%p2 bra Q6K_REDUCE;
    mul.wide.u32 %rd8, %r11, 210;
    add.u64 %rd9, %rd5, %rd8;       // blk_ptr
    ld.global.b16 %h1, [%rd9+208];
    cvt.f32.f16 %f2, %h1;           // d

    mul.wide.u32 %rd10, %r11, 1024;
    add.u64 %rd10, %rd7, %rd10;
    shl.b64 %rd11, %rd13, 2;
    add.u64 %rd10, %rd10, %rd11;    // x_blk + lane * 4

    add.u64 %rd11, %rd9, %rd13;     // ql_ptr = blk + lane
    add.u64 %rd12, %rd9, 128;
    add.u64 %rd12, %rd12, %rd13;    // qh_ptr = blk + 128 + lane
    add.u64 %rd15, %rd9, 192;
    add.u64 %rd15, %rd15, %rd14;    // sc_ptr = blk + 192 + is

    mov.f32 %f15, 0f00000000;
    mov.u32 %r13, 0;                // n = 0..1
Q6K_HALF:
    setp.ge.u32 %p3, %r13, 2;
    @%p3 bra Q6K_BLK_NEXT;
    ld.global.u8 %r14, [%rd11];     // ql0
    ld.global.u8 %r15, [%rd11+32];  // ql1
    ld.global.u8 %r16, [%rd12];     // qh

    and.b32 %r17, %r14, 15; and.b32 %r18, %r16, 3; shl.b32 %r18, %r18, 4; or.b32 %r17, %r17, %r18; sub.s32 %s1, %r17, 32;
    and.b32 %r19, %r15, 15; shr.u32 %r20, %r16, 2; and.b32 %r20, %r20, 3; shl.b32 %r20, %r20, 4; or.b32 %r19, %r19, %r20; sub.s32 %s2, %r19, 32;
    shr.u32 %r21, %r14, 4;  shr.u32 %r22, %r16, 4; and.b32 %r22, %r22, 3; shl.b32 %r22, %r22, 4; or.b32 %r21, %r21, %r22; sub.s32 %s3, %r21, 32;
    shr.u32 %r23, %r15, 4;  shr.u32 %r24, %r16, 6; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24; sub.s32 %s4, %r23, 32;

    ld.global.s8 %s5, [%rd15];
    ld.global.s8 %s6, [%rd15+2];
    ld.global.s8 %s7, [%rd15+4];
    ld.global.s8 %s8, [%rd15+6];

    mul.lo.s32 %s1, %s1, %s5; cvt.rn.f32.s32 %f3, %s1;
    mul.lo.s32 %s2, %s2, %s6; cvt.rn.f32.s32 %f4, %s2;
    mul.lo.s32 %s3, %s3, %s7; cvt.rn.f32.s32 %f5, %s3;
    mul.lo.s32 %s4, %s4, %s8; cvt.rn.f32.s32 %f6, %s4;

    ld.global.f32 %f7,  [%rd10];
    ld.global.f32 %f8,  [%rd10+128];
    ld.global.f32 %f9,  [%rd10+256];
    ld.global.f32 %f10, [%rd10+384];

    fma.rn.f32 %f15, %f3, %f7, %f15;
    fma.rn.f32 %f15, %f4, %f8, %f15;
    fma.rn.f32 %f15, %f5, %f9, %f15;
    fma.rn.f32 %f15, %f6, %f10, %f15;

    add.u64 %rd11, %rd11, 64;
    add.u64 %rd12, %rd12, 32;
    add.u64 %rd15, %rd15, 8;
    add.u64 %rd10, %rd10, 512;
    add.u32 %r13, %r13, 1;
    bra Q6K_HALF;

Q6K_BLK_NEXT:
    fma.rn.f32 %f1, %f15, %f2, %f1;
    add.u32 %r11, %r11, 1;
    bra Q6K_BLK;

Q6K_REDUCE:
    shfl.sync.bfly.b32 %f12, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f12;

    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra Q6K_RET;
    mul.wide.u32 %rd14, %r8, %r1;
    cvt.u64.u32 %rd15, %r7;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd3, %rd14;
    st.global.f32 [%rd14], %f1;
Q6K_RET:
    ret;
}

// ---- 9. GPU SiLU-Mul: g[i] = (g[i] / (1 + exp(-g[i]))) * u[i] ----
.visible .entry silu_mul_f32(
    .param .u64 p_g, .param .u64 p_u, .param .u32 p_n
) {
    .reg .pred %p1;
    .reg .u32 %r<5>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [p_g];
    ld.param.u64 %rd2, [p_u];
    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra SILU_RET;

    mul.wide.u32 %rd3, %r2, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4];
    ld.global.f32 %f2, [%rd5];
    // exp(-g) = 2^(-g * log2(e))
    mul.f32 %f3, %f1, 0fBFB8AA3B;   // -1.4426950408889634
    ex2.approx.f32 %f4, %f3;
    add.f32 %f4, %f4, 0f3F800000;   // 1 + exp(-g)
    rcp.approx.f32 %f5, %f4;
    mul.f32 %f6, %f1, %f5;
    mul.f32 %f6, %f6, %f2;
    st.global.f32 [%rd4], %f6;
SILU_RET:
    ret;
}

// ---- 10. GPU AXPY: dst[i] += alpha * src[i] ----
.visible .entry axpy_f32(
    .param .u64 p_dst, .param .u64 p_src, .param .f32 p_alpha, .param .u32 p_n
) {
    .reg .pred %p1;
    .reg .u32 %r<5>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_src];
    ld.param.f32 %f1, [p_alpha];
    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra AXPY_RET;

    mul.wide.u32 %rd3, %r2, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f2, [%rd4];
    ld.global.f32 %f3, [%rd5];
    fma.rn.f32 %f2, %f1, %f3, %f2;
    st.global.f32 [%rd4], %f2;
AXPY_RET:
    ret;
}

// ---- 11. GPU Block-Level Parallel Argmax (shrinks 786 KB logits readback -> 6 KB!) ----
.visible .entry argmax_p1_f32(
    .param .u64 p_x, .param .u64 p_out_val, .param .u64 p_out_idx, .param .u32 p_n
) {
    .shared .f32 sh_val[256];
    .shared .u32 sh_idx[256];
    .reg .pred %p<9>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_out_val];
    ld.param.u64 %rd3, [p_out_idx];
    ld.param.u32 %r1, [p_n];

    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mad.lo.u32 %r5, %r3, %r4, %r2;  // gid
    mov.f32 %f1, 0fFF800000;        // -inf
    mov.u32 %r6, 0;
    setp.lt.u32 %p1, %r5, %r1;
    @!%p1 bra AM_STORE_SH;
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd4, %rd1, %rd4;
    ld.global.f32 %f2, [%rd4];
    abs.f32 %f3, %f2;
    setp.lt.f32 %p2, %f3, 0f7F800000; // true iff strictly finite (rejects NaN and +/-inf)
    @!%p2 bra AM_STORE_SH;
    mov.f32 %f1, %f2;
    mov.u32 %r6, %r5;
AM_STORE_SH:
    mov.u64 %rd6, sh_val;
    mov.u64 %rd7, sh_idx;
    mul.wide.u32 %rd8, %r2, 4;
    add.u64 %rd9, %rd6, %rd8;       // &sh_val[tid]
    add.u64 %rd10, %rd7, %rd8;      // &sh_idx[tid]
    st.shared.f32 [%rd9], %f1;
    st.shared.u32 [%rd10], %r6;
    bar.sync 0;

    mov.u32 %r8, 128;
AM_RED:
    setp.eq.u32 %p3, %r8, 0;
    @%p3 bra AM_DONE;
    setp.lt.u32 %p4, %r2, %r8;
    @!%p4 bra AM_BAR;
    add.u32 %r9, %r2, %r8;
    mul.wide.u32 %rd11, %r9, 4;
    add.u64 %rd4, %rd6, %rd11;
    add.u64 %rd5, %rd7, %rd11;
    ld.shared.f32 %f2, [%rd4];
    ld.shared.u32 %r11, [%rd5];
    setp.gt.f32 %p5, %f2, %f1;
    setp.eq.f32 %p6, %f2, %f1;
    setp.lt.u32 %p7, %r11, %r6;
    and.pred %p6, %p6, %p7;
    or.pred %p5, %p5, %p6;
    @!%p5 bra AM_BAR;
    mov.f32 %f1, %f2;
    mov.u32 %r6, %r11;
    st.shared.f32 [%rd9], %f1;
    st.shared.u32 [%rd10], %r6;
AM_BAR:
    bar.sync 0;
    shr.u32 %r8, %r8, 1;
    bra AM_RED;

AM_DONE:
    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra AM_EXIT;
    mul.wide.u32 %rd5, %r3, 4;
    add.u64 %rd6, %rd2, %rd5;
    add.u64 %rd7, %rd3, %rd5;
    st.global.f32 [%rd6], %f1;
    st.global.u32 [%rd7], %r6;
AM_EXIT:
    ret;
}

// ---- 12. Fused Multi-Expert Q4_K Gate + Up + SiLU*Up (1 kernel for ALL top-k experts!) ----
// grid.x = ceil(exp_ff / 4), grid.y = k_cnt, block.x = 128
.visible .entry moe_gu_silu_q4_k(
    .param .u64 p_g_ptrs, .param .u64 p_u_ptrs, .param .u64 p_x, .param .u64 p_mid,
    .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<6>;
    .reg .b16 %h<4>;
    .reg .u32 %r<34>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [p_g_ptrs];
    ld.param.u64 %rd2, [p_u_ptrs];
    ld.param.u64 %rd3, [p_x];
    ld.param.u64 %rd16, [p_mid];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;          // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra MGU_RET;

    mov.u32 %r8, %ctaid.y;          // ki = 0..k_cnt-1
    mul.wide.u32 %rd4, %r8, 8;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.u64 %rd17, [%rd5];    // d_gate_expert
    add.u64 %rd6, %rd2, %rd4;
    ld.global.u64 %rd18, [%rd6];    // d_up_expert

    shr.u32 %r9, %r2, 8;            // nb = cols / 256
    mul.lo.u32 %r10, %r9, 144;
    mul.wide.u32 %rd4, %r7, %r10;
    add.u64 %rd17, %rd17, %rd4;     // g_row_ptr
    add.u64 %rd18, %rd18, %rd4;     // u_row_ptr

    cvt.u64.u32 %rd13, %r4;
    mov.f32 %f1, 0f00000000;        // acc_g
    mov.f32 %f16, 0f00000000;       // acc_u

    // Pass 0 = Gate (%rd17 -> %f1), Pass 1 = Up (%rd18 -> %f16)
    mov.u32 %r31, 0;
MGU_PASS:
    setp.ge.u32 %p5, %r31, 2;
    @%p5 bra MGU_REDUCE;
    setp.eq.u32 %p4, %r31, 0;
    selp.u64 %rd5, %rd17, %rd18, %p4;
    mov.f32 %f17, 0f00000000;
    mov.u32 %r11, 0;
MGU_BLK:
    setp.ge.u32 %p2, %r11, %r9;
    @%p2 bra MGU_PASS_END;
    mul.wide.u32 %rd8, %r11, 144;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9];
    ld.global.b16 %h2, [%rd9+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
    ld.global.u32 %r12, [%rd9+4];
    ld.global.u32 %r13, [%rd9+8];
    ld.global.u32 %r14, [%rd9+12];

    mul.wide.u32 %rd10, %r11, 1024;
    add.u64 %rd10, %rd3, %rd10;
    shl.b64 %rd11, %rd13, 2;
    add.u64 %rd10, %rd10, %rd11;
    add.u64 %rd12, %rd9, 16;
    add.u64 %rd12, %rd12, %rd13;

    mov.u32 %r15, 0;
MGU_CHUNK:
    setp.ge.u32 %p3, %r15, 4;
    @%p3 bra MGU_BLK_NEXT;
    setp.lt.u32 %p4, %r15, 2;
    @%p4 bra MGU_SC_LO;
    sub.u32 %r16, %r15, 2;
    shl.b32 %r17, %r16, 4;
    shr.u32 %r18, %r14, %r17;
    shr.u32 %r19, %r12, %r17;
    shr.u32 %r20, %r13, %r17;
    and.b32 %r21, %r18, 15;
    shr.u32 %r22, %r19, 6; and.b32 %r22, %r22, 3; shl.b32 %r22, %r22, 4; or.b32 %r21, %r21, %r22;
    shr.u32 %r23, %r18, 4; and.b32 %r23, %r23, 15;
    shr.u32 %r24, %r20, 6; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24;
    shr.u32 %r18, %r18, 8; shr.u32 %r19, %r19, 8; shr.u32 %r20, %r20, 8;
    and.b32 %r25, %r18, 15;
    shr.u32 %r22, %r19, 6; and.b32 %r22, %r22, 3; shl.b32 %r22, %r22, 4; or.b32 %r25, %r25, %r22;
    shr.u32 %r26, %r18, 4; and.b32 %r26, %r26, 15;
    shr.u32 %r24, %r20, 6; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r26, %r26, %r24;
    bra MGU_SC_DONE;
MGU_SC_LO:
    shl.b32 %r17, %r15, 4;
    shr.u32 %r19, %r12, %r17;
    shr.u32 %r20, %r13, %r17;
    and.b32 %r21, %r19, 63;
    and.b32 %r23, %r20, 63;
    shr.u32 %r19, %r19, 8;
    shr.u32 %r20, %r20, 8;
    and.b32 %r25, %r19, 63;
    and.b32 %r26, %r20, 63;
MGU_SC_DONE:
    cvt.rn.f32.u32 %f4, %r21; mul.f32 %f4, %f4, %f2;
    cvt.rn.f32.u32 %f5, %r23; mul.f32 %f5, %f5, %f3;
    cvt.rn.f32.u32 %f6, %r25; mul.f32 %f6, %f6, %f2;
    cvt.rn.f32.u32 %f7, %r26; mul.f32 %f7, %f7, %f3;
    ld.global.u8 %r27, [%rd12];
    and.b32 %r28, %r27, 15;
    shr.u32 %r29, %r27, 4;
    cvt.rn.f32.u32 %f8, %r28;
    cvt.rn.f32.u32 %f9, %r29;
    mul.f32 %f8, %f8, %f4; sub.f32 %f8, %f8, %f5;
    mul.f32 %f9, %f9, %f6; sub.f32 %f9, %f9, %f7;
    ld.global.f32 %f10, [%rd10];
    ld.global.f32 %f11, [%rd10+128];
    fma.rn.f32 %f17, %f8, %f10, %f17;
    fma.rn.f32 %f17, %f9, %f11, %f17;
    add.u64 %rd12, %rd12, 32;
    add.u64 %rd10, %rd10, 256;
    add.u32 %r15, %r15, 1;
    bra MGU_CHUNK;
MGU_BLK_NEXT:
    add.u32 %r11, %r11, 1;
    bra MGU_BLK;
MGU_PASS_END:
    setp.eq.u32 %p4, %r31, 0;
    selp.f32 %f1, %f17, %f1, %p4;
    selp.f32 %f16, %f16, %f17, %p4;
    add.u32 %r31, %r31, 1;
    bra MGU_PASS;

MGU_REDUCE:
    shfl.sync.bfly.b32 %f12, %f1,  16, 31, 0xffffffff; add.f32 %f1,  %f1,  %f12;
    shfl.sync.bfly.b32 %f12, %f1,   8, 31, 0xffffffff; add.f32 %f1,  %f1,  %f12;
    shfl.sync.bfly.b32 %f12, %f1,   4, 31, 0xffffffff; add.f32 %f1,  %f1,  %f12;
    shfl.sync.bfly.b32 %f12, %f1,   2, 31, 0xffffffff; add.f32 %f1,  %f1,  %f12;
    shfl.sync.bfly.b32 %f12, %f1,   1, 31, 0xffffffff; add.f32 %f1,  %f1,  %f12;
    shfl.sync.bfly.b32 %f12, %f16, 16, 31, 0xffffffff; add.f32 %f16, %f16, %f12;
    shfl.sync.bfly.b32 %f12, %f16,  8, 31, 0xffffffff; add.f32 %f16, %f16, %f12;
    shfl.sync.bfly.b32 %f12, %f16,  4, 31, 0xffffffff; add.f32 %f16, %f16, %f12;
    shfl.sync.bfly.b32 %f12, %f16,  2, 31, 0xffffffff; add.f32 %f16, %f16, %f12;
    shfl.sync.bfly.b32 %f12, %f16,  1, 31, 0xffffffff; add.f32 %f16, %f16, %f12;

    setp.ne.u32 %p5, %r4, 0;
    @%p5 bra MGU_RET;
    // SiLU(f1) * f16
    mul.f32 %f13, %f1, 0fBFB8AA3B;
    ex2.approx.f32 %f14, %f13;
    add.f32 %f14, %f14, 0f3F800000;
    rcp.approx.f32 %f15, %f14;
    mul.f32 %f1, %f1, %f15;
    mul.f32 %f1, %f1, %f16;

    mul.wide.u32 %rd14, %r8, %r1;
    cvt.u64.u32 %rd15, %r7;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd16, %rd14;
    st.global.f32 [%rd14], %f1;
MGU_RET:
    ret;
}

// ---- 13. Batched Multi-Expert Down Q6_K (1 kernel for ALL top-k experts!) ----
.visible .entry moe_down_q6_k(
    .param .u64 p_d_ptrs, .param .u64 p_mid, .param .u64 p_ytmp,
    .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<5>;
    .reg .b16 %h<2>;
    .reg .s32 %s<10>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd1, [p_d_ptrs];
    ld.param.u64 %rd2, [p_mid];
    ld.param.u64 %rd3, [p_ytmp];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra MD6_RET;

    mov.u32 %r8, %ctaid.y;          // ki
    mul.wide.u32 %rd16, %r8, 8;
    add.u64 %rd16, %rd1, %rd16;
    ld.global.u64 %rd17, [%rd16];   // d_down_expert

    shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 210;
    mul.wide.u32 %rd4, %r7, %r10;
    add.u64 %rd5, %rd17, %rd4;
    mul.wide.u32 %rd6, %r8, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;       // mid[ki]

    cvt.u64.u32 %rd13, %r4;
    shr.u32 %r12, %r4, 4;
    cvt.u64.u32 %rd14, %r12;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r11, 0;
MD6_BLK:
    setp.ge.u32 %p2, %r11, %r9;
    @%p2 bra MD6_REDUCE;
    mul.wide.u32 %rd8, %r11, 210;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9+208];
    cvt.f32.f16 %f2, %h1;
    mul.wide.u32 %rd10, %r11, 1024;
    add.u64 %rd10, %rd7, %rd10;
    shl.b64 %rd11, %rd13, 2;
    add.u64 %rd10, %rd10, %rd11;
    add.u64 %rd11, %rd9, %rd13;
    add.u64 %rd12, %rd9, 128;
    add.u64 %rd12, %rd12, %rd13;
    add.u64 %rd15, %rd9, 192;
    add.u64 %rd15, %rd15, %rd14;

    mov.f32 %f15, 0f00000000;
    mov.u32 %r13, 0;
MD6_HALF:
    setp.ge.u32 %p3, %r13, 2;
    @%p3 bra MD6_BLK_NEXT;
    ld.global.u8 %r14, [%rd11];
    ld.global.u8 %r15, [%rd11+32];
    ld.global.u8 %r16, [%rd12];
    and.b32 %r17, %r14, 15; and.b32 %r18, %r16, 3; shl.b32 %r18, %r18, 4; or.b32 %r17, %r17, %r18; sub.s32 %s1, %r17, 32;
    and.b32 %r19, %r15, 15; shr.u32 %r20, %r16, 2; and.b32 %r20, %r20, 3; shl.b32 %r20, %r20, 4; or.b32 %r19, %r19, %r20; sub.s32 %s2, %r19, 32;
    shr.u32 %r21, %r14, 4;  shr.u32 %r22, %r16, 4; and.b32 %r22, %r22, 3; shl.b32 %r22, %r22, 4; or.b32 %r21, %r21, %r22; sub.s32 %s3, %r21, 32;
    shr.u32 %r23, %r15, 4;  shr.u32 %r24, %r16, 6; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24; sub.s32 %s4, %r23, 32;
    ld.global.s8 %s5, [%rd15];
    ld.global.s8 %s6, [%rd15+2];
    ld.global.s8 %s7, [%rd15+4];
    ld.global.s8 %s8, [%rd15+6];
    mul.lo.s32 %s1, %s1, %s5; cvt.rn.f32.s32 %f3, %s1;
    mul.lo.s32 %s2, %s2, %s6; cvt.rn.f32.s32 %f4, %s2;
    mul.lo.s32 %s3, %s3, %s7; cvt.rn.f32.s32 %f5, %s3;
    mul.lo.s32 %s4, %s4, %s8; cvt.rn.f32.s32 %f6, %s4;
    ld.global.f32 %f7,  [%rd10];
    ld.global.f32 %f8,  [%rd10+128];
    ld.global.f32 %f9,  [%rd10+256];
    ld.global.f32 %f10, [%rd10+384];
    fma.rn.f32 %f15, %f3, %f7,  %f15;
    fma.rn.f32 %f15, %f4, %f8,  %f15;
    fma.rn.f32 %f15, %f5, %f9,  %f15;
    fma.rn.f32 %f15, %f6, %f10, %f15;
    add.u64 %rd11, %rd11, 64;
    add.u64 %rd12, %rd12, 32;
    add.u64 %rd15, %rd15, 8;
    add.u64 %rd10, %rd10, 512;
    add.u32 %r13, %r13, 1;
    bra MD6_HALF;
MD6_BLK_NEXT:
    fma.rn.f32 %f1, %f2, %f15, %f1;
    add.u32 %r11, %r11, 1;
    bra MD6_BLK;
MD6_REDUCE:
    shfl.sync.bfly.b32 %f12, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra MD6_RET;
    mul.wide.u32 %rd14, %r8, %r1;
    cvt.u64.u32 %rd15, %r7;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd3, %rd14;
    st.global.f32 [%rd14], %f1;
MD6_RET:
    ret;
}

// ---- 14. Batched Multi-Expert Down Q4_K (1 kernel for ALL top-k experts!) ----
.visible .entry moe_down_q4_k(
    .param .u64 p_d_ptrs, .param .u64 p_mid, .param .u64 p_ytmp,
    .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<6>;
    .reg .b16 %h<4>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [p_d_ptrs];
    ld.param.u64 %rd2, [p_mid];
    ld.param.u64 %rd3, [p_ytmp];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra MD4_RET;

    mov.u32 %r8, %ctaid.y;
    mul.wide.u32 %rd16, %r8, 8;
    add.u64 %rd16, %rd1, %rd16;
    ld.global.u64 %rd17, [%rd16];

    shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 144;
    mul.wide.u32 %rd4, %r7, %r10;
    add.u64 %rd5, %rd17, %rd4;
    mul.wide.u32 %rd6, %r8, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;

    cvt.u64.u32 %rd13, %r4;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r11, 0;
MD4_BLK:
    setp.ge.u32 %p2, %r11, %r9;
    @%p2 bra MD4_REDUCE;
    mul.wide.u32 %rd8, %r11, 144;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9];
    ld.global.b16 %h2, [%rd9+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
    ld.global.u32 %r12, [%rd9+4];
    ld.global.u32 %r13, [%rd9+8];
    ld.global.u32 %r14, [%rd9+12];
    mul.wide.u32 %rd10, %r11, 1024;
    add.u64 %rd10, %rd7, %rd10;
    shl.b64 %rd11, %rd13, 2;
    add.u64 %rd10, %rd10, %rd11;
    add.u64 %rd12, %rd9, 16;
    add.u64 %rd12, %rd12, %rd13;

    mov.u32 %r15, 0;
MD4_CHUNK:
    setp.ge.u32 %p3, %r15, 4;
    @%p3 bra MD4_BLK_NEXT;
    setp.lt.u32 %p4, %r15, 2;
    @%p4 bra MD4_SC_LO;
    sub.u32 %r16, %r15, 2;
    shl.b32 %r17, %r16, 4;
    shr.u32 %r18, %r14, %r17;
    shr.u32 %r19, %r12, %r17;
    shr.u32 %r20, %r13, %r17;
    and.b32 %r21, %r18, 15;
    shr.u32 %r22, %r19, 6; and.b32 %r22, %r22, 3; shl.b32 %r22, %r22, 4; or.b32 %r21, %r21, %r22;
    shr.u32 %r23, %r18, 4; and.b32 %r23, %r23, 15;
    shr.u32 %r24, %r20, 6; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24;
    shr.u32 %r18, %r18, 8; shr.u32 %r19, %r19, 8; shr.u32 %r20, %r20, 8;
    and.b32 %r25, %r18, 15;
    shr.u32 %r22, %r19, 6; and.b32 %r22, %r22, 3; shl.b32 %r22, %r22, 4; or.b32 %r25, %r25, %r22;
    shr.u32 %r26, %r18, 4; and.b32 %r26, %r26, 15;
    shr.u32 %r24, %r20, 6; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r26, %r26, %r24;
    bra MD4_SC_DONE;
MD4_SC_LO:
    shl.b32 %r17, %r15, 4;
    shr.u32 %r19, %r12, %r17;
    shr.u32 %r20, %r13, %r17;
    and.b32 %r21, %r19, 63;
    and.b32 %r23, %r20, 63;
    shr.u32 %r19, %r19, 8;
    shr.u32 %r20, %r20, 8;
    and.b32 %r25, %r19, 63;
    and.b32 %r26, %r20, 63;
MD4_SC_DONE:
    cvt.rn.f32.u32 %f4, %r21; mul.f32 %f4, %f4, %f2;
    cvt.rn.f32.u32 %f5, %r23; mul.f32 %f5, %f5, %f3;
    cvt.rn.f32.u32 %f6, %r25; mul.f32 %f6, %f6, %f2;
    cvt.rn.f32.u32 %f7, %r26; mul.f32 %f7, %f7, %f3;
    ld.global.u8 %r27, [%rd12];
    and.b32 %r28, %r27, 15;
    shr.u32 %r29, %r27, 4;
    cvt.rn.f32.u32 %f8, %r28;
    cvt.rn.f32.u32 %f9, %r29;
    mul.f32 %f8, %f8, %f4; sub.f32 %f8, %f8, %f5;
    mul.f32 %f9, %f9, %f6; sub.f32 %f9, %f9, %f7;
    ld.global.f32 %f10, [%rd10];
    ld.global.f32 %f11, [%rd10+128];
    fma.rn.f32 %f1, %f8, %f10, %f1;
    fma.rn.f32 %f1, %f9, %f11, %f1;
    add.u64 %rd12, %rd12, 32;
    add.u64 %rd10, %rd10, 256;
    add.u32 %r15, %r15, 1;
    bra MD4_CHUNK;
MD4_BLK_NEXT:
    add.u32 %r11, %r11, 1;
    bra MD4_BLK;
MD4_REDUCE:
    shfl.sync.bfly.b32 %f12, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    shfl.sync.bfly.b32 %f12, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f12;
    setp.ne.u32 %p5, %r4, 0;
    @%p5 bra MD4_RET;
    mul.wide.u32 %rd14, %r8, %r1;
    cvt.u64.u32 %rd15, %r7;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd3, %rd14;
    st.global.f32 [%rd14], %f1;
MD4_RET:
    ret;
}

// ---- 15. Fused Weighted Expert Output Reduction: out[i] = sum_k wts[k] * ytmp[k*d + i] ----
.visible .entry moe_reduce_f32(
    .param .u64 p_ytmp, .param .u64 p_wts, .param .u64 p_out,
    .param .u32 p_d, .param .u32 p_k
) {
    .reg .pred %p<3>;
    .reg .u32 %r<7>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [p_ytmp];
    ld.param.u64 %rd2, [p_wts];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_d];
    ld.param.u32 %r2, [p_k];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r3, %r3, %r4, %r5;  // idx
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra MRED_RET;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r6, 0;                 // ki = 0..k-1
MRED_LOOP:
    setp.ge.u32 %p2, %r6, %r2;
    @%p2 bra MRED_STORE;
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f2, [%rd5];      // wts[ki]
    mul.wide.u32 %rd6, %r6, %r1;
    cvt.u64.u32 %rd7, %r3;
    add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd1, %rd6;
    ld.global.f32 %f3, [%rd6];      // ytmp[ki*d + idx]
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r6, %r6, 1;
    bra MRED_LOOP;
MRED_STORE:
    mul.wide.u32 %rd8, %r3, 4;
    add.u64 %rd8, %rd3, %rd8;
    st.global.f32 [%rd8], %f1;
MRED_RET:
    ret;
}

// ---- 16. Quantize FP32 [n_tok, cols] -> Q8_1 [n_tok, cols/32] (40 bytes/block: 32*i8 + f32 d + f32 ds) ----
// grid.x = cols / 32, grid.y = n_tok, block.x = 32
.visible .entry quant_f32_to_q8_1(
    .param .u64 p_x, .param .u64 p_q8, .param .u32 p_cols
) {
    .shared .align 4 .b8 q8_sh[32];
    .reg .pred %p<5>;
    .reg .u32 %r<16>;
    .reg .s32 %s<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_q8];
    ld.param.u32 %r1, [p_cols];

    mov.u32 %r2, %tid.x;            // lane = 0..31
    mov.u32 %r3, %ctaid.x;          // blk = 0..cols/32-1
    mov.u32 %r4, %ctaid.y;          // tok
    shr.u32 %r5, %r1, 5;            // n_blks = cols / 32

    mul.wide.u32 %rd3, %r4, %r1;    // tok * cols
    shl.b32 %r6, %r3, 5;
    add.u32 %r6, %r6, %r2;          // blk*32 + lane
    cvt.u64.u32 %rd4, %r6;
    add.u64 %rd3, %rd3, %rd4;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.f32 %f1, [%rd3];      // val
    abs.f32 %f2, %f1;               // amax

    shfl.sync.bfly.b32 %f3, %f2, 16, 31, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 31, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 31, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 31, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 31, 0xffffffff; max.f32 %f2, %f2, %f3;

    // d = amax / 127.0, id = (amax > 2^-99 && finite) ? 127.0 / amax : 0.0 (guards subnormal overflow & +inf -> NaN!)
    setp.gt.f32 %p1, %f2, 0f0E000000;
    setp.lt.f32 %p4, %f2, 0f7F800000;
    and.pred %p1, %p1, %p4;
    @%p1 mul.f32 %f4, %f2, 0f3C010204;   // 1/127 = 0.0078740157
    @!%p1 mov.f32 %f4, 0f00000000;
    @%p1 rcp.approx.f32 %f5, %f2;
    @%p1 mul.f32 %f5, %f5, 0f42FE0000; // 127.0 / amax
    @!%p1 mov.f32 %f5, 0f00000000;

    mul.f32 %f6, %f1, %f5;
    cvt.rni.s32.f32 %s1, %f6;
    max.s32 %s1, %s1, -127;
    min.s32 %s1, %s1, 127;

    mov.u64 %rd5, q8_sh;
    cvt.u64.u32 %rd6, %r2;
    add.u64 %rd7, %rd5, %rd6;
    mov.b32 %r7, %s1;
    st.shared.u8 [%rd7], %r7;
    bar.sync 0;

    // sum of q across 32 lanes
    mov.b32 %r8, %s1;
    shfl.sync.bfly.b32 %r9, %r8, 16, 31, 0xffffffff; add.u32 %r8, %r8, %r9;
    shfl.sync.bfly.b32 %r9, %r8,  8, 31, 0xffffffff; add.u32 %r8, %r8, %r9;
    shfl.sync.bfly.b32 %r9, %r8,  4, 31, 0xffffffff; add.u32 %r8, %r8, %r9;
    shfl.sync.bfly.b32 %r9, %r8,  2, 31, 0xffffffff; add.u32 %r8, %r8, %r9;
    shfl.sync.bfly.b32 %r9, %r8,  1, 31, 0xffffffff; add.u32 %r8, %r8, %r9;
    mov.b32 %s2, %r8;

    // dst = q8_ptr + (tok * n_blks + blk) * 40
    mul.lo.u32 %r10, %r4, %r5;
    add.u32 %r10, %r10, %r3;
    mul.wide.u32 %rd8, %r10, 40;
    add.u64 %rd8, %rd2, %rd8;

    setp.lt.u32 %p2, %r2, 8;
    @!%p2 bra Q8Q_END;
    mul.wide.u32 %rd9, %r2, 4;
    add.u64 %rd6, %rd5, %rd9;
    ld.shared.u32 %r11, [%rd6];
    add.u64 %rd7, %rd8, %rd9;
    st.global.u32 [%rd7], %r11;

    setp.eq.u32 %p3, %r2, 0;
    @!%p3 bra Q8Q_END;
    cvt.rn.f32.s32 %f7, %s2;
    mul.f32 %f7, %f7, %f4;          // ds = d * sum(q)
    st.global.f32 [%rd8+32], %f4;
    st.global.f32 [%rd8+36], %f7;
Q8Q_END:
    ret;
}

// ---- 17. PTX 7.0 dp4a Q4_K x Q8_1 GEMV (1 coalesced u32 load + 2x dp4a/lane, ZERO inner loop!) ----
// grid.x = ceil(rows / 4), grid.y = n_tok, block.x = 128
.visible .entry gemv_q4_k_dp4a(
    .param .u64 p_w, .param .u64 p_q8, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<5>;
    .reg .b16 %h<3>;
    .reg .u32 %r<32>;
    .reg .s32 %s<8>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_q8];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;           // lane = 0..31
    shr.u32 %r5, %r3, 5;            // warp = 0..3
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;          // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra Q4KD_RET;

    mov.u32 %r8, %ctaid.y;          // tok
    shr.u32 %r9, %r2, 8;            // nb = cols / 256
    mul.lo.u32 %r10, %r9, 144;
    mul.wide.u32 %rd4, %r7, %r10;
    add.u64 %rd4, %rd1, %rd4;       // w_row

    // q8_tok = q8 + tok * (nb * 8) * 40 = q8 + tok * nb * 320
    mul.lo.u32 %r11, %r9, 320;
    mul.wide.u32 %rd5, %r8, %r11;
    add.u64 %rd5, %rd2, %rd5;       // q8_tok

    shr.u32 %r12, %r4, 3;           // g = lane >> 3 (0..3)
    and.b32 %r13, %r4, 7;           // k = lane & 7 (0..7)
    shl.b32 %r14, %r13, 2;          // k * 4 (byte offset inside 32-byte q8 qs)
    cvt.u64.u32 %rd13, %r14;
    shl.b32 %r15, %r4, 2;           // lane * 4 (byte offset inside 128-byte qs)
    cvt.u64.u32 %rd14, %r15;
    mul.wide.u32 %rd15, %r12, 80;   // g * 2 * 40 (pair of Q8_1 blocks for group g)

    mov.f32 %f1, 0f00000000;
    mov.u32 %r16, 0;
Q4KD_BLK:
    setp.ge.u32 %p2, %r16, %r9;
    @%p2 bra Q4KD_RED;
    mul.wide.u32 %rd6, %r16, 144;
    add.u64 %rd7, %rd4, %rd6;       // superblock ptr (16B aligned!)
    ld.global.b16 %h1, [%rd7];
    ld.global.b16 %h2, [%rd7+2];
    cvt.f32.f16 %f2, %h1;           // d
    cvt.f32.f16 %f3, %h2;           // dmin
    ld.global.u32 %r17, [%rd7+4];   // s0
    ld.global.u32 %r18, [%rd7+8];   // s1
    ld.global.u32 %r19, [%rd7+12];  // s2

    // Decode ONLY this lane's group g (0..3): (sc0=%r23, mn0=%r24, sc1=%r25, mn1=%r26)
    setp.lt.u32 %p3, %r12, 2;
    @%p3 bra Q4KD_SC_LO;
    sub.u32 %r20, %r12, 2;
    shl.b32 %r21, %r20, 4;
    shr.u32 %r22, %r19, %r21;
    shr.u32 %r27, %r17, %r21;
    shr.u32 %r28, %r18, %r21;
    and.b32 %r23, %r22, 15;
    shr.u32 %r29, %r27, 6; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4; or.b32 %r23, %r23, %r29;
    shr.u32 %r24, %r22, 4; and.b32 %r24, %r24, 15;
    shr.u32 %r30, %r28, 6; and.b32 %r30, %r30, 3; shl.b32 %r30, %r30, 4; or.b32 %r24, %r24, %r30;
    shr.u32 %r22, %r22, 8; shr.u32 %r27, %r27, 8; shr.u32 %r28, %r28, 8;
    and.b32 %r25, %r22, 15;
    shr.u32 %r29, %r27, 6; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4; or.b32 %r25, %r25, %r29;
    shr.u32 %r26, %r22, 4; and.b32 %r26, %r26, 15;
    shr.u32 %r30, %r28, 6; and.b32 %r30, %r30, 3; shl.b32 %r30, %r30, 4; or.b32 %r26, %r26, %r30;
    bra Q4KD_SC_OK;
Q4KD_SC_LO:
    shl.b32 %r21, %r12, 4;
    shr.u32 %r27, %r17, %r21;
    shr.u32 %r28, %r18, %r21;
    and.b32 %r23, %r27, 63;
    and.b32 %r24, %r28, 63;
    shr.u32 %r27, %r27, 8;
    shr.u32 %r28, %r28, 8;
    and.b32 %r25, %r27, 63;
    and.b32 %r26, %r28, 63;
Q4KD_SC_OK:
    // ONE 128-byte coalesced u32 load per warp!
    add.u64 %rd8, %rd7, 16;
    add.u64 %rd8, %rd8, %rd14;
    ld.global.u32 %r20, [%rd8];
    and.b32 %r21, %r20, 0x0f0f0f0f; // q_lo (4 unsigned nibbles)
    shr.u32 %r22, %r20, 4;
    and.b32 %r22, %r22, 0x0f0f0f0f; // q_hi (4 unsigned nibbles)

    mul.wide.u32 %rd9, %r16, 320;
    add.u64 %rd9, %rd5, %rd9;
    add.u64 %rd9, %rd9, %rd15;      // &q8_blk0 (sub-block 2g)
    add.u64 %rd10, %rd9, 40;        // &q8_blk1 (sub-block 2g+1)

    add.u64 %rd11, %rd9, %rd13;
    add.u64 %rd12, %rd10, %rd13;
    ld.global.u32 %r27, [%rd11];
    ld.global.u32 %r28, [%rd12];
    mov.b32 %s1, %r27;
    mov.b32 %s2, %r28;
    mov.s32 %s5, 0;
    dp4a.u32.s32 %s3, %r21, %s1, %s5;
    dp4a.u32.s32 %s4, %r22, %s2, %s5;

    ld.global.f32 %f4, [%rd9+32];   // dx0
    ld.global.f32 %f5, [%rd10+32];  // dx1
    cvt.rn.f32.u32 %f6, %r23; mul.f32 %f6, %f6, %f2; mul.f32 %f6, %f6, %f4; // d*sc0*dx0
    cvt.rn.f32.u32 %f7, %r25; mul.f32 %f7, %f7, %f2; mul.f32 %f7, %f7, %f5; // d*sc1*dx1
    cvt.rn.f32.s32 %f8, %s3;
    cvt.rn.f32.s32 %f9, %s4;
    fma.rn.f32 %f1, %f6, %f8, %f1;
    fma.rn.f32 %f1, %f7, %f9, %f1;

    // Only lanes with k == 0 (lanes 0, 8, 16, 24) subtract dmin * (mn0*ds0 + mn1*ds1)
    setp.eq.u32 %p4, %r13, 0;
    @!%p4 bra Q4KD_NEXT;
    ld.global.f32 %f10, [%rd9+36];  // ds0
    ld.global.f32 %f11, [%rd10+36]; // ds1
    cvt.rn.f32.u32 %f12, %r24; mul.f32 %f12, %f12, %f10;
    cvt.rn.f32.u32 %f13, %r26; fma.rn.f32 %f12, %f13, %f11, %f12;
    mul.f32 %f12, %f12, %f3;
    sub.f32 %f1, %f1, %f12;
Q4KD_NEXT:
    add.u32 %r16, %r16, 1;
    bra Q4KD_BLK;

Q4KD_RED:
    shfl.sync.bfly.b32 %f14, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra Q4KD_RET;
    mul.wide.u32 %rd6, %r8, %r1;
    cvt.u64.u32 %rd7, %r7;
    add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd3, %rd6;
    st.global.f32 [%rd6], %f1;
Q4KD_RET:
    ret;
}

// ---- 18. M-Tile=4 Weight-Reuse PTX 7.0 dp4a Q4_K Prefill GEMM (loads W ONCE for 4 tokens!) ----
// grid.x = ceil(rows / 4), grid.y = ceil(n_tok / 4), block.x = 128
.visible .entry gemm_q4_k_m4_dp4a(
    .param .u64 p_w, .param .u64 p_q8, .param .u64 p_y,
    .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_ntok
) {
    .reg .pred %p<8>;
    .reg .b16 %h<3>;
    .reg .u32 %r<34>;
    .reg .s32 %s<8>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_q8];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.u32 %r31, [p_ntok];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;          // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra Q4KM4_RET;

    mov.u32 %r8, %ctaid.y;
    shl.b32 %r8, %r8, 2;            // t0 = ctaid.y * 4
    setp.ge.u32 %p1, %r8, %r31;
    @%p1 bra Q4KM4_RET;
    sub.u32 %r32, %r31, %r8;
    min.u32 %r32, %r32, 4;          // rem = min(4, n_tok - t0)

    shr.u32 %r9, %r2, 8;            // nb
    mul.lo.u32 %r10, %r9, 144;
    mul.wide.u32 %rd4, %r7, %r10;
    add.u64 %rd4, %rd1, %rd4;       // w_row

    mul.lo.u32 %r11, %r9, 320;      // q8_tok_stride
    cvt.u64.u32 %rd16, %r11;
    mul.wide.u32 %rd5, %r8, %r11;
    add.u64 %rd5, %rd2, %rd5;       // q8_t0

    shr.u32 %r12, %r4, 3;
    and.b32 %r13, %r4, 7;
    shl.b32 %r14, %r13, 2;
    cvt.u64.u32 %rd13, %r14;
    shl.b32 %r15, %r4, 2;
    cvt.u64.u32 %rd14, %r15;
    mul.wide.u32 %rd15, %r12, 80;

    mov.f32 %f16, 0f00000000;       // acc0
    mov.f32 %f17, 0f00000000;       // acc1
    mov.f32 %f18, 0f00000000;       // acc2
    mov.f32 %f19, 0f00000000;       // acc3
    mov.s32 %s5, 0;
    setp.gt.u32 %p5, %r32, 1;
    setp.gt.u32 %p6, %r32, 2;
    setp.gt.u32 %p7, %r32, 3;

    mov.u32 %r16, 0;
Q4KM4_BLK:
    setp.ge.u32 %p2, %r16, %r9;
    @%p2 bra Q4KM4_RED;
    mul.wide.u32 %rd6, %r16, 144;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.b16 %h1, [%rd7];
    ld.global.b16 %h2, [%rd7+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
    ld.global.u32 %r17, [%rd7+4];
    ld.global.u32 %r18, [%rd7+8];
    ld.global.u32 %r19, [%rd7+12];

    setp.lt.u32 %p3, %r12, 2;
    @%p3 bra Q4KM4_SC_LO;
    sub.u32 %r20, %r12, 2;
    shl.b32 %r21, %r20, 4;
    shr.u32 %r22, %r19, %r21;
    shr.u32 %r27, %r17, %r21;
    shr.u32 %r28, %r18, %r21;
    and.b32 %r23, %r22, 15;
    shr.u32 %r29, %r27, 6; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4; or.b32 %r23, %r23, %r29;
    shr.u32 %r24, %r22, 4; and.b32 %r24, %r24, 15;
    shr.u32 %r30, %r28, 6; and.b32 %r30, %r30, 3; shl.b32 %r30, %r30, 4; or.b32 %r24, %r24, %r30;
    shr.u32 %r22, %r22, 8; shr.u32 %r27, %r27, 8; shr.u32 %r28, %r28, 8;
    and.b32 %r25, %r22, 15;
    shr.u32 %r29, %r27, 6; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4; or.b32 %r25, %r25, %r29;
    shr.u32 %r26, %r22, 4; and.b32 %r26, %r26, 15;
    shr.u32 %r30, %r28, 6; and.b32 %r30, %r30, 3; shl.b32 %r30, %r30, 4; or.b32 %r26, %r26, %r30;
    bra Q4KM4_SC_OK;
Q4KM4_SC_LO:
    shl.b32 %r21, %r12, 4;
    shr.u32 %r27, %r17, %r21;
    shr.u32 %r28, %r18, %r21;
    and.b32 %r23, %r27, 63;
    and.b32 %r24, %r28, 63;
    shr.u32 %r27, %r27, 8;
    shr.u32 %r28, %r28, 8;
    and.b32 %r25, %r27, 63;
    and.b32 %r26, %r28, 63;
Q4KM4_SC_OK:
    cvt.rn.f32.u32 %f6, %r23; mul.f32 %f6, %f6, %f2;  // d*sc0
    cvt.rn.f32.u32 %f7, %r25; mul.f32 %f7, %f7, %f2;  // d*sc1
    cvt.rn.f32.u32 %f12, %r24; mul.f32 %f12, %f12, %f3; // dmin*mn0
    cvt.rn.f32.u32 %f13, %r26; mul.f32 %f13, %f13, %f3; // dmin*mn1

    add.u64 %rd8, %rd7, 16;
    add.u64 %rd8, %rd8, %rd14;
    ld.global.u32 %r20, [%rd8];
    and.b32 %r21, %r20, 0x0f0f0f0f;
    shr.u32 %r22, %r20, 4;
    and.b32 %r22, %r22, 0x0f0f0f0f;

    mul.wide.u32 %rd9, %r16, 320;
    add.u64 %rd9, %rd5, %rd9;
    add.u64 %rd9, %rd9, %rd15;      // &q8[t0]

    setp.eq.u32 %p4, %r13, 0;
    mov.u32 %r33, 0;
Q4KM4_TOK:
    setp.ge.u32 %p3, %r33, %r32;
    @%p3 bra Q4KM4_NEXT;
    add.u64 %rd10, %rd9, 40;
    add.u64 %rd11, %rd9, %rd13;
    add.u64 %rd12, %rd10, %rd13;
    ld.global.u32 %r27, [%rd11];
    ld.global.u32 %r28, [%rd12];
    mov.b32 %s1, %r27;
    mov.b32 %s2, %r28;
    dp4a.u32.s32 %s3, %r21, %s1, %s5;
    dp4a.u32.s32 %s4, %r22, %s2, %s5;
    ld.global.f32 %f4, [%rd9+32];
    ld.global.f32 %f5, [%rd10+32];
    cvt.rn.f32.s32 %f8, %s3; mul.f32 %f8, %f8, %f4;
    cvt.rn.f32.s32 %f9, %s4; mul.f32 %f9, %f9, %f5;
    mul.f32 %f14, %f6, %f8;
    fma.rn.f32 %f14, %f7, %f9, %f14;
    @!%p4 bra Q4KM4_NO_MIN;
    ld.global.f32 %f10, [%rd9+36];
    ld.global.f32 %f11, [%rd10+36];
    mul.f32 %f15, %f12, %f10;
    fma.rn.f32 %f15, %f13, %f11, %f15;
    sub.f32 %f14, %f14, %f15;
Q4KM4_NO_MIN:
    setp.eq.u32 %p3, %r33, 0; @%p3 add.f32 %f16, %f16, %f14;
    setp.eq.u32 %p3, %r33, 1; @%p3 add.f32 %f17, %f17, %f14;
    setp.eq.u32 %p3, %r33, 2; @%p3 add.f32 %f18, %f18, %f14;
    setp.eq.u32 %p3, %r33, 3; @%p3 add.f32 %f19, %f19, %f14;
    add.u64 %rd9, %rd9, %rd16;
    add.u32 %r33, %r33, 1;
    bra Q4KM4_TOK;
Q4KM4_NEXT:
    add.u32 %r16, %r16, 1;
    bra Q4KM4_BLK;

Q4KM4_RED:
    shfl.sync.bfly.b32 %f20, %f16, 16, 31, 0xffffffff; add.f32 %f16, %f16, %f20;
    shfl.sync.bfly.b32 %f20, %f16,  8, 31, 0xffffffff; add.f32 %f16, %f16, %f20;
    shfl.sync.bfly.b32 %f20, %f16,  4, 31, 0xffffffff; add.f32 %f16, %f16, %f20;
    shfl.sync.bfly.b32 %f20, %f16,  2, 31, 0xffffffff; add.f32 %f16, %f16, %f20;
    shfl.sync.bfly.b32 %f20, %f16,  1, 31, 0xffffffff; add.f32 %f16, %f16, %f20;
    @%p5 shfl.sync.bfly.b32 %f20, %f17, 16, 31, 0xffffffff; @%p5 add.f32 %f17, %f17, %f20;
    @%p5 shfl.sync.bfly.b32 %f20, %f17,  8, 31, 0xffffffff; @%p5 add.f32 %f17, %f17, %f20;
    @%p5 shfl.sync.bfly.b32 %f20, %f17,  4, 31, 0xffffffff; @%p5 add.f32 %f17, %f17, %f20;
    @%p5 shfl.sync.bfly.b32 %f20, %f17,  2, 31, 0xffffffff; @%p5 add.f32 %f17, %f17, %f20;
    @%p5 shfl.sync.bfly.b32 %f20, %f17,  1, 31, 0xffffffff; @%p5 add.f32 %f17, %f17, %f20;
    @%p6 shfl.sync.bfly.b32 %f20, %f18, 16, 31, 0xffffffff; @%p6 add.f32 %f18, %f18, %f20;
    @%p6 shfl.sync.bfly.b32 %f20, %f18,  8, 31, 0xffffffff; @%p6 add.f32 %f18, %f18, %f20;
    @%p6 shfl.sync.bfly.b32 %f20, %f18,  4, 31, 0xffffffff; @%p6 add.f32 %f18, %f18, %f20;
    @%p6 shfl.sync.bfly.b32 %f20, %f18,  2, 31, 0xffffffff; @%p6 add.f32 %f18, %f18, %f20;
    @%p6 shfl.sync.bfly.b32 %f20, %f18,  1, 31, 0xffffffff; @%p6 add.f32 %f18, %f18, %f20;
    @%p7 shfl.sync.bfly.b32 %f20, %f19, 16, 31, 0xffffffff; @%p7 add.f32 %f19, %f19, %f20;
    @%p7 shfl.sync.bfly.b32 %f20, %f19,  8, 31, 0xffffffff; @%p7 add.f32 %f19, %f19, %f20;
    @%p7 shfl.sync.bfly.b32 %f20, %f19,  4, 31, 0xffffffff; @%p7 add.f32 %f19, %f19, %f20;
    @%p7 shfl.sync.bfly.b32 %f20, %f19,  2, 31, 0xffffffff; @%p7 add.f32 %f19, %f19, %f20;
    @%p7 shfl.sync.bfly.b32 %f20, %f19,  1, 31, 0xffffffff; @%p7 add.f32 %f19, %f19, %f20;

    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra Q4KM4_RET;
    mul.wide.u32 %rd6, %r8, %r1;
    cvt.u64.u32 %rd7, %r7;
    add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd3, %rd6;
    mul.wide.u32 %rd17, %r1, 4;
    st.global.f32 [%rd6], %f16;
    @%p5 add.u64 %rd6, %rd6, %rd17; @%p5 st.global.f32 [%rd6], %f17;
    @%p6 add.u64 %rd6, %rd6, %rd17; @%p6 st.global.f32 [%rd6], %f18;
    @%p7 add.u64 %rd6, %rd6, %rd17; @%p7 st.global.f32 [%rd6], %f19;
Q4KM4_RET:
    ret;
}

// ---- 19. GPU RMSNorm (works in-place or out-of-place): grid.x = n_tok, block.x = 256 ----
.visible .entry rms_norm_f32(
    .param .u64 p_x, .param .u64 p_w, .param .u64 p_out, .param .u32 p_d, .param .f32 p_eps
) {
    .shared .align 4 .f32 rms_sh[8];
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_d];
    ld.param.f32 %f7, [p_eps];

    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ctaid.x;          // tok
    mul.wide.u32 %rd4, %r3, %r1;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd1, %rd1, %rd4;
    add.u64 %rd3, %rd3, %rd4;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r4, %r2;
RMS_SUM:
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra RMS_WRED;
    mul.wide.u32 %rd5, %r4, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r4, %r4, 256;
    bra RMS_SUM;

RMS_WRED:
    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f3;

    and.b32 %r5, %r2, 31;
    shr.u32 %r6, %r2, 5;
    mov.u64 %rd7, rms_sh;
    setp.eq.u32 %p1, %r5, 0;
    @!%p1 bra RMS_BAR1;
    mul.wide.u32 %rd8, %r6, 4;
    add.u64 %rd8, %rd7, %rd8;
    st.shared.f32 [%rd8], %f1;
RMS_BAR1:
    bar.sync 0;

    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra RMS_BAR2;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r7, 0;
RMS_S8:
    setp.ge.u32 %p2, %r7, 8;
    @%p2 bra RMS_INV;
    mul.wide.u32 %rd8, %r7, 4;
    add.u64 %rd8, %rd7, %rd8;
    ld.shared.f32 %f5, [%rd8];
    add.f32 %f4, %f4, %f5;
    add.u32 %r7, %r7, 1;
    bra RMS_S8;
RMS_INV:
    cvt.rn.f32.u32 %f5, %r1;
    div.rn.f32 %f4, %f4, %f5;
    add.f32 %f4, %f4, %f7;
    rsqrt.approx.f32 %f4, %f4;
    st.shared.f32 [%rd7], %f4;
RMS_BAR2:
    bar.sync 0;
    ld.shared.f32 %f4, [%rd7];      // inv_rms

    mov.u32 %r4, %r2;
    setp.ne.u64 %p2, %rd2, 0;
RMS_WR:
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra RMS_RET;
    mul.wide.u32 %rd5, %r4, 4;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd9, %rd3, %rd5;
    ld.global.f32 %f2, [%rd6];
    mov.f32 %f3, 0f3F800000;
    @%p2 add.u64 %rd8, %rd2, %rd5;
    @%p2 ld.global.f32 %f3, [%rd8];
    mul.f32 %f2, %f2, %f4;
    mul.f32 %f2, %f2, %f3;
    st.global.f32 [%rd9], %f2;
    add.u32 %r4, %r4, 256;
    bra RMS_WR;
RMS_RET:
    ret;
}

// ---- 20. Elementwise GPU Resident Primitives (add_inplace, add_bias, sigmoid_mul, gelu_mul, relu2) ----
.visible .entry add_inplace_f32(.param .u64 p_dst, .param .u64 p_src, .param .u32 p_n) {
    .reg .pred %p1; .reg .u32 %r<5>; .reg .u64 %rd<5>; .reg .f32 %f<3>;
    ld.param.u64 %rd1, [p_dst]; ld.param.u64 %rd2, [p_src]; ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ntid.x; mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1; @%p1 bra ADDI_RET;
    mul.wide.u32 %rd3, %r2, 4; add.u64 %rd4, %rd1, %rd3; add.u64 %rd3, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4]; ld.global.f32 %f2, [%rd3]; add.f32 %f1, %f1, %f2;
    st.global.f32 [%rd4], %f1;
ADDI_RET: ret;
}

.visible .entry add_bias_f32(.param .u64 p_x, .param .u64 p_b, .param .u32 p_d) {
    .reg .pred %p1; .reg .u32 %r<5>; .reg .u64 %rd<5>; .reg .f32 %f<3>;
    ld.param.u64 %rd1, [p_x]; ld.param.u64 %rd2, [p_b]; ld.param.u32 %r1, [p_d];
    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ntid.x; mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1; @%p1 bra ADDB_RET;
    mul.wide.u32 %rd3, %r2, 4; add.u64 %rd4, %rd1, %rd3; add.u64 %rd3, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4]; ld.global.f32 %f2, [%rd3]; add.f32 %f1, %f1, %f2;
    st.global.f32 [%rd4], %f1;
ADDB_RET: ret;
}

.visible .entry sigmoid_mul_f32(.param .u64 p_a, .param .u64 p_g, .param .u32 p_n) {
    .reg .pred %p1; .reg .u32 %r<5>; .reg .u64 %rd<5>; .reg .f32 %f<5>;
    ld.param.u64 %rd1, [p_a]; ld.param.u64 %rd2, [p_g]; ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ntid.x; mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1; @%p1 bra SIGM_RET;
    mul.wide.u32 %rd3, %r2, 4; add.u64 %rd4, %rd1, %rd3; add.u64 %rd3, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4]; ld.global.f32 %f2, [%rd3];
    mul.f32 %f3, %f2, 0fBFB8AA3B; ex2.approx.f32 %f4, %f3; add.f32 %f4, %f4, 0f3F800000;
    rcp.approx.f32 %f4, %f4; mul.f32 %f1, %f1, %f4;
    st.global.f32 [%rd4], %f1;
SIGM_RET: ret;
}

.visible .entry gelu_mul_f32(.param .u64 p_g, .param .u64 p_u, .param .u32 p_n) {
    .reg .pred %p1; .reg .u32 %r<5>; .reg .u64 %rd<5>; .reg .f32 %f<7>;
    ld.param.u64 %rd1, [p_g]; ld.param.u64 %rd2, [p_u]; ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ntid.x; mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1; @%p1 bra GELM_RET;
    mul.wide.u32 %rd3, %r2, 4; add.u64 %rd4, %rd1, %rd3; add.u64 %rd3, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4]; ld.global.f32 %f2, [%rd3];
    // GELU(x) = 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3))) = x / (1 + exp(-2*k))
    mul.f32 %f3, %f1, %f1; mul.f32 %f3, %f3, %f1;
    fma.rn.f32 %f3, %f3, 0f3D372713, %f1;       // x + 0.044715*x^3
    mul.f32 %f3, %f3, 0fC0135761;               // -2 * sqrt(2/pi) * log2(e) = -2.3022082
    ex2.approx.f32 %f4, %f3; add.f32 %f4, %f4, 0f3F800000;
    rcp.approx.f32 %f4, %f4; mul.f32 %f1, %f1, %f4; mul.f32 %f1, %f1, %f2;
    st.global.f32 [%rd4], %f1;
GELM_RET: ret;
}

.visible .entry relu2_f32(.param .u64 p_x, .param .u32 p_n) {
    .reg .pred %p1; .reg .u32 %r<5>; .reg .u64 %rd<3>; .reg .f32 %f<3>;
    ld.param.u64 %rd1, [p_x]; ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ntid.x; mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1; @%p1 bra REL2_RET;
    mul.wide.u32 %rd2, %r2, 4; add.u64 %rd2, %rd1, %rd2;
    ld.global.f32 %f1, [%rd2]; max.f32 %f1, %f1, 0f00000000; mul.f32 %f1, %f1, %f1;
    st.global.f32 [%rd2], %f1;
REL2_RET: ret;
}

// ---- 21. Fused QK-Norm + Optional V-Norm + RoPE (NeoX/Standard/Partial) + FP16 GPU KV Cache Write ----
// grid.x = heads (+ kv_heads when writing KV), block.x = 32 (1 warp per head, hd <= 512)
// p_vn: 0 = no V norm, 1 = weightless V RMSNorm (Gemma-4), >1 = device ptr to V norm weights
.visible .entry qk_norm_rope_kv_f16(
    .param .u64 p_q, .param .u64 p_k, .param .u64 p_v,
    .param .u64 p_qn, .param .u64 p_kn,
    .param .u64 p_cos, .param .u64 p_sin,
    .param .u64 p_kvk, .param .u64 p_kvv,
    .param .u32 p_heads, .param .u32 p_kvh, .param .u32 p_hd,
    .param .u32 p_rdim, .param .u32 p_neox, .param .u32 p_pos, .param .u32 p_ctx, .param .f32 p_eps,
    .param .u64 p_vn, .param .u32 p_rstride
) {
    .shared .align 4 .f32 qkr_sh[512];
    .reg .pred %p<7>;
    .reg .b16 %h<3>;
    .reg .u32 %r<24>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [p_q];
    ld.param.u64 %rd2, [p_k];
    ld.param.u64 %rd3, [p_v];
    ld.param.u64 %rd4, [p_qn];
    ld.param.u64 %rd5, [p_kn];
    ld.param.u64 %rd6, [p_cos];
    ld.param.u64 %rd7, [p_sin];
    ld.param.u64 %rd8, [p_kvk];
    ld.param.u64 %rd9, [p_kvv];
    ld.param.u32 %r1, [p_heads];
    ld.param.u32 %r2, [p_kvh];
    ld.param.u32 %r3, [p_hd];
    ld.param.u32 %r4, [p_rdim];
    ld.param.u32 %r5, [p_neox];
    ld.param.u32 %r6, [p_pos];
    ld.param.u32 %r7, [p_ctx];
    ld.param.f32 %f11, [p_eps];
    ld.param.u64 %rd18, [p_vn];
    ld.param.u32 %r22, [p_rstride];

    mov.u32 %r8, %ctaid.x;          // bid = 0..heads+kvh-1
    mov.u32 %r9, %tid.x;            // lane = 0..31
    setp.lt.u32 %p1, %r8, %r1;      // p1 = is_q
    sub.u32 %r10, %r8, %r1;
    selp.u32 %r11, %r8, %r10, %p1;  // head idx (h or kh)
    selp.u64 %rd10, %rd1, %rd2, %p1;// src_base (q or k)
    selp.u64 %rd11, %rd4, %rd5, %p1;// norm_ptr (qn or kn)
    mul.wide.u32 %rd12, %r11, %r3;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd10, %rd10, %rd12;    // head vec ptr

    mov.u64 %rd13, qkr_sh;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r12, %r9;
QKRK_LD:
    setp.ge.u32 %p2, %r12, %r3;
    @%p2 bra QKRK_NORM;
    mul.wide.u32 %rd14, %r12, 4;
    add.u64 %rd15, %rd10, %rd14;
    add.u64 %rd16, %rd13, %rd14;
    ld.global.f32 %f2, [%rd15];
    st.shared.f32 [%rd16], %f2;
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r12, %r12, 32;
    bra QKRK_LD;

QKRK_NORM:
    setp.eq.u64 %p2, %rd11, 0;
    @%p2 bra QKRK_ROPE_INIT;
    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    cvt.rn.f32.u32 %f3, %r3;
    div.rn.f32 %f1, %f1, %f3;
    add.f32 %f1, %f1, %f11;
    rsqrt.approx.f32 %f1, %f1;      // inv_rms
    mov.u32 %r12, %r9;
QKRK_NLOOP:
    setp.ge.u32 %p2, %r12, %r3;
    @%p2 bra QKRK_ROPE_INIT;
    mul.wide.u32 %rd14, %r12, 4;
    add.u64 %rd15, %rd11, %rd14;
    add.u64 %rd16, %rd13, %rd14;
    ld.shared.f32 %f2, [%rd16];
    ld.global.f32 %f3, [%rd15];
    mul.f32 %f2, %f2, %f1;
    mul.f32 %f2, %f2, %f3;
    st.shared.f32 [%rd16], %f2;
    add.u32 %r12, %r12, 32;
    bra QKRK_NLOOP;

QKRK_ROPE_INIT:
    bar.sync 0;
    shr.u32 %r13, %r4, 1;           // half = rope_dim / 2
    setp.eq.u32 %p2, %r13, 0;
    @%p2 bra QKRK_WRITE;
    setp.gt.u32 %p4, %r22, 0;
    selp.u32 %r23, %r22, %r13, %p4; // eff_rstride
    rem.u32 %r14, %r6, %r7;         // pos % ctx
    mul.lo.u32 %r15, %r14, %r23;    // ro = (pos % ctx) * eff_rstride
    mul.wide.u32 %rd14, %r15, 4;
    add.u64 %rd6, %rd6, %rd14;      // cos_row
    add.u64 %rd7, %rd7, %rd14;      // sin_row
    setp.ne.u32 %p3, %r5, 0;        // p3 = rope_neox

    mov.u32 %r12, %r9;
QKRK_RLOOP:
    setp.ge.u32 %p2, %r12, %r13;
    @%p2 bra QKRK_WRITE;
    mul.wide.u32 %rd14, %r12, 4;
    add.u64 %rd15, %rd6, %rd14; ld.global.f32 %f4, [%rd15]; // cos
    add.u64 %rd15, %rd7, %rd14; ld.global.f32 %f5, [%rd15]; // sin
    shl.b32 %r16, %r12, 1;
    add.u32 %r17, %r16, 1;
    add.u32 %r18, %r12, %r13;
    selp.u32 %r19, %r12, %r16, %p3; // i0
    selp.u32 %r20, %r18, %r17, %p3; // i1
    mul.wide.u32 %rd15, %r19, 4; add.u64 %rd15, %rd13, %rd15;
    mul.wide.u32 %rd16, %r20, 4; add.u64 %rd16, %rd13, %rd16;
    ld.shared.f32 %f6, [%rd15];     // a
    ld.shared.f32 %f7, [%rd16];     // b
    mul.f32 %f8, %f6, %f4; neg.f32 %f10, %f7; fma.rn.f32 %f8, %f10, %f5, %f8;
    mul.f32 %f9, %f6, %f5; fma.rn.f32 %f9, %f7, %f4, %f9;
    st.shared.f32 [%rd15], %f8;
    st.shared.f32 [%rd16], %f9;
    add.u32 %r12, %r12, 32;
    bra QKRK_RLOOP;

QKRK_WRITE:
    bar.sync 0;
    @%p1 bra QKRK_WR_Q;
    // K-head: write rotated K as f16 into kv_k[(pos*kvh + kh)*hd + i] (64-bit safe for 1TB+ KV caches!)
    mul.wide.u32 %rd14, %r6, %r2;
    cvt.u64.u32 %rd15, %r11;
    add.u64 %rd14, %rd14, %rd15;
    cvt.u64.u32 %rd15, %r3;
    mul.lo.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 1;
    add.u64 %rd8, %rd8, %rd14;
    add.u64 %rd9, %rd9, %rd14;
    add.u64 %rd3, %rd3, %rd12;      // &v[kh*hd]
    setp.ne.u64 %p5, %rd18, 0;
    @%p5 bra QKRK_WK_VNORM;
    mov.u32 %r12, %r9;
QKRK_WK:
    setp.ge.u32 %p2, %r12, %r3;
    @%p2 bra QKRK_RET;
    mul.wide.u32 %rd15, %r12, 4;
    mul.wide.u32 %rd16, %r12, 2;
    add.u64 %rd17, %rd13, %rd15; ld.shared.f32 %f2, [%rd17];
    cvt.rn.f16.f32 %h1, %f2;
    add.u64 %rd17, %rd8, %rd16; st.global.b16 [%rd17], %h1;
    add.u64 %rd17, %rd3, %rd15; ld.global.f32 %f3, [%rd17];
    cvt.rn.f16.f32 %h2, %f3;
    add.u64 %rd17, %rd9, %rd16; st.global.b16 [%rd17], %h2;
    add.u32 %r12, %r12, 32;
    bra QKRK_WK;

QKRK_WK_VNORM:
    mov.f32 %f1, 0f00000000;
    mov.u32 %r12, %r9;
QKRK_WK_ONLY:
    setp.ge.u32 %p2, %r12, %r3;
    @%p2 bra QKRK_VN_RED;
    mul.wide.u32 %rd15, %r12, 4;
    mul.wide.u32 %rd16, %r12, 2;
    add.u64 %rd17, %rd13, %rd15; ld.shared.f32 %f2, [%rd17];
    cvt.rn.f16.f32 %h1, %f2;
    add.u64 %rd17, %rd8, %rd16; st.global.b16 [%rd17], %h1;
    add.u64 %rd17, %rd3, %rd15; ld.global.f32 %f3, [%rd17];
    add.u64 %rd19, %rd13, %rd15; st.shared.f32 [%rd19], %f3;
    fma.rn.f32 %f1, %f3, %f3, %f1;
    add.u32 %r12, %r12, 32;
    bra QKRK_WK_ONLY;
QKRK_VN_RED:
    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    cvt.rn.f32.u32 %f3, %r3;
    div.rn.f32 %f1, %f1, %f3;
    add.f32 %f1, %f1, %f11;
    rsqrt.approx.f32 %f1, %f1;
    setp.gt.u64 %p6, %rd18, 1;
    mov.u32 %r12, %r9;
QKRK_WV_NORM:
    setp.ge.u32 %p2, %r12, %r3;
    @%p2 bra QKRK_RET;
    mul.wide.u32 %rd15, %r12, 4;
    mul.wide.u32 %rd16, %r12, 2;
    add.u64 %rd17, %rd13, %rd15; ld.shared.f32 %f2, [%rd17];
    mov.f32 %f3, 0f3F800000;
    @%p6 add.u64 %rd19, %rd18, %rd15;
    @%p6 ld.global.f32 %f3, [%rd19];
    mul.f32 %f2, %f2, %f1;
    mul.f32 %f2, %f2, %f3;
    cvt.rn.f16.f32 %h2, %f2;
    add.u64 %rd17, %rd9, %rd16; st.global.b16 [%rd17], %h2;
    add.u32 %r12, %r12, 32;
    bra QKRK_WV_NORM;

QKRK_WR_Q:
    mov.u32 %r12, %r9;
QKRK_WQ:
    setp.ge.u32 %p2, %r12, %r3;
    @%p2 bra QKRK_RET;
    mul.wide.u32 %rd15, %r12, 4;
    add.u64 %rd16, %rd13, %rd15; ld.shared.f32 %f2, [%rd16];
    add.u64 %rd17, %rd10, %rd15; st.global.f32 [%rd17], %f2;
    add.u32 %r12, %r12, 32;
    bra QKRK_WQ;
QKRK_RET:
    ret;
}

// ---- 22. 4-Warp Split-T Online-Softmax Flash-Decoding GQA (FP16 KV + SWA + Softcap + optional fused attn_gate!) ----
// grid.x = heads, block.x = 128 (4 warps/head, hd <= 512)
.visible .entry flash_gqa_decode_f16(
    .param .u64 p_q, .param .u64 p_kvk, .param .u64 p_kvv,
    .param .u64 p_out, .param .u64 p_gate,
    .param .u32 p_heads, .param .u32 p_kvh, .param .u32 p_hd, .param .u32 p_npos, .param .f32 p_scale,
    .param .u32 p_tstart, .param .f32 p_softcap
) {
    .shared .align 4 .f32 fg_sq[512];
    .shared .align 4 .f32 fg_sm[4];
    .shared .align 4 .f32 fg_sl[4];
    .shared .align 4 .f32 fg_acc[2048]; // 4 warps * 512
    .reg .pred %p<6>;
    .reg .b16 %h<3>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [p_q];
    ld.param.u64 %rd2, [p_kvk];
    ld.param.u64 %rd3, [p_kvv];
    ld.param.u64 %rd4, [p_out];
    ld.param.u64 %rd5, [p_gate];
    ld.param.u32 %r1, [p_heads];
    ld.param.u32 %r2, [p_kvh];
    ld.param.u32 %r3, [p_hd];
    ld.param.u32 %r4, [p_npos];
    ld.param.f32 %f15, [p_scale];
    ld.param.u32 %r20, [p_tstart];
    ld.param.f32 %f18, [p_softcap];

    mov.u32 %r5, %ctaid.x;          // head h
    mov.u32 %r6, %tid.x;            // tid 0..127
    and.b32 %r7, %r6, 31;           // lane 0..31
    shr.u32 %r8, %r6, 5;            // warp 0..3
    div.u32 %r9, %r1, %r2;          // gqa = heads / kvh
    div.u32 %r10, %r5, %r9;         // kh = h / gqa

    // Cooperatively load Q[h] into fg_sq[0..hd]
    mul.wide.u32 %rd6, %r5, %r3;
    shl.b64 %rd6, %rd6, 2;          // h * hd * 4
    add.u64 %rd7, %rd1, %rd6;       // &q[h*hd]
    mov.u64 %rd8, fg_sq;
    mov.u32 %r11, %r6;
FGQA_LDQ:
    setp.ge.u32 %p1, %r11, %r3;
    @%p1 bra FGQA_ZERO;
    mul.wide.u32 %rd9, %r11, 4;
    add.u64 %rd10, %rd7, %rd9; ld.global.f32 %f1, [%rd10];
    add.u64 %rd10, %rd8, %rd9; st.shared.f32 [%rd10], %f1;
    add.u32 %r11, %r11, 128;
    bra FGQA_LDQ;

FGQA_ZERO:
    // Zero this warp's accumulator fg_acc[w*512 .. w*512 + hd]
    mov.u64 %rd9, fg_acc;
    mul.wide.u32 %rd10, %r8, 2048;  // w * 512 * 4
    add.u64 %rd11, %rd9, %rd10;     // &fg_acc[w*512]
    mov.u32 %r11, %r7;
    mov.f32 %f1, 0f00000000;
FGQA_ZLOOP:
    setp.ge.u32 %p1, %r11, %r3;
    @%p1 bra FGQA_START;
    mul.wide.u32 %rd12, %r11, 4;
    add.u64 %rd12, %rd11, %rd12;
    st.shared.f32 [%rd12], %f1;
    add.u32 %r11, %r11, 32;
    bra FGQA_ZLOOP;

FGQA_START:
    bar.sync 0;
    setp.gt.f32 %p5, %f18, 0f00000000;
    mov.f32 %f2, 0fFF800000;        // m_w = -inf
    mov.f32 %f3, 0f00000000;        // l_w = 0
    add.u32 %r12, %r8, %r20;        // t = tstart + warp
FGQA_TLOOP:
    setp.ge.u32 %p1, %r12, %r4;
    @%p1 bra FGQA_WSAVE;
    mul.wide.u32 %rd12, %r12, %r2;
    cvt.u64.u32 %rd15, %r10;
    add.u64 %rd12, %rd12, %rd15;
    cvt.u64.u32 %rd15, %r3;
    mul.lo.u64 %rd12, %rd12, %rd15;
    shl.b64 %rd12, %rd12, 1;
    add.u64 %rd13, %rd2, %rd12;     // &kv_k[t, kh]
    add.u64 %rd14, %rd3, %rd12;     // &kv_v[t, kh]

    mov.f32 %f4, 0f00000000;        // dot
    mov.u32 %r11, %r7;
FGQA_DOT:
    setp.ge.u32 %p2, %r11, %r3;
    @%p2 bra FGQA_DOT_RED;
    mul.wide.u32 %rd15, %r11, 4; add.u64 %rd15, %rd8, %rd15; ld.shared.f32 %f5, [%rd15];
    mul.wide.u32 %rd16, %r11, 2; add.u64 %rd16, %rd13, %rd16; ld.global.b16 %h1, [%rd16];
    cvt.f32.f16 %f6, %h1;
    fma.rn.f32 %f4, %f5, %f6, %f4;
    add.u32 %r11, %r11, 32;
    bra FGQA_DOT;
FGQA_DOT_RED:
    shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    mul.f32 %f4, %f4, %f15;         // score = dot * scale
    @!%p5 bra FGQA_NOSC;
    div.approx.f32 %f19, %f4, %f18;
    min.f32 %f19, %f19, 0f41a00000;
    max.f32 %f19, %f19, 0fc1a00000;
    mul.f32 %f19, %f19, 0fc038aa3b;
    ex2.approx.f32 %f19, %f19;
    sub.f32 %f5, 0f3f800000, %f19;
    add.f32 %f6, 0f3f800000, %f19;
    div.approx.f32 %f4, %f5, %f6;
    mul.f32 %f4, %f4, %f18;
FGQA_NOSC:
    // Online softmax update
    max.f32 %f7, %f2, %f4;          // new_m
    setp.gt.f32 %p2, %f3, 0f00000000;
    sub.f32 %f8, %f2, %f7;
    mul.f32 %f8, %f8, 0f3FB8AA3B;
    ex2.approx.f32 %f8, %f8;        // alpha
    selp.f32 %f8, %f8, 0f00000000, %p2;
    sub.f32 %f9, %f4, %f7;
    mul.f32 %f9, %f9, 0f3FB8AA3B;
    ex2.approx.f32 %f9, %f9;        // beta
    fma.rn.f32 %f3, %f3, %f8, %f9;
    mov.f32 %f2, %f7;

    mov.u32 %r11, %r7;
FGQA_VACC:
    setp.ge.u32 %p2, %r11, %r3;
    @%p2 bra FGQA_TNEXT;
    mul.wide.u32 %rd15, %r11, 4; add.u64 %rd15, %rd11, %rd15;
    ld.shared.f32 %f10, [%rd15];
    mul.wide.u32 %rd16, %r11, 2; add.u64 %rd16, %rd14, %rd16;
    ld.global.b16 %h2, [%rd16];
    cvt.f32.f16 %f11, %h2;
    mul.f32 %f10, %f10, %f8;
    fma.rn.f32 %f10, %f9, %f11, %f10;
    st.shared.f32 [%rd15], %f10;
    add.u32 %r11, %r11, 32;
    bra FGQA_VACC;
FGQA_TNEXT:
    add.u32 %r12, %r12, 4;
    bra FGQA_TLOOP;

FGQA_WSAVE:
    setp.eq.u32 %p1, %r7, 0;
    @!%p1 bra FGQA_MERGE;
    mov.u64 %rd12, fg_sm; mov.u64 %rd13, fg_sl;
    mul.wide.u32 %rd14, %r8, 4;
    add.u64 %rd12, %rd12, %rd14; st.shared.f32 [%rd12], %f2;
    add.u64 %rd13, %rd13, %rd14; st.shared.f32 [%rd13], %f3;
FGQA_MERGE:
    bar.sync 0;
    setp.ne.u32 %p1, %r8, 0;
    @%p1 bra FGQA_RET;

    mov.u64 %rd12, fg_sm; mov.u64 %rd13, fg_sl;
    ld.shared.f32 %f2, [%rd12];     ld.shared.f32 %f6, [%rd13];
    ld.shared.f32 %f3, [%rd12+4];   ld.shared.f32 %f7, [%rd13+4];
    ld.shared.f32 %f4, [%rd12+8];   ld.shared.f32 %f8, [%rd13+8];
    ld.shared.f32 %f5, [%rd12+12];  ld.shared.f32 %f9, [%rd13+12];
    max.f32 %f10, %f2, %f3; max.f32 %f11, %f4, %f5; max.f32 %f10, %f10, %f11;

    setp.gt.f32 %p2, %f6, 0f00000000; sub.f32 %f11, %f2, %f10; mul.f32 %f11, %f11, 0f3FB8AA3B; ex2.approx.f32 %f11, %f11; selp.f32 %f11, %f11, 0f00000000, %p2;
    setp.gt.f32 %p2, %f7, 0f00000000; sub.f32 %f12, %f3, %f10; mul.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; selp.f32 %f12, %f12, 0f00000000, %p2;
    setp.gt.f32 %p2, %f8, 0f00000000; sub.f32 %f13, %f4, %f10; mul.f32 %f13, %f13, 0f3FB8AA3B; ex2.approx.f32 %f13, %f13; selp.f32 %f13, %f13, 0f00000000, %p2;
    setp.gt.f32 %p2, %f9, 0f00000000; sub.f32 %f14, %f5, %f10; mul.f32 %f14, %f14, 0f3FB8AA3B; ex2.approx.f32 %f14, %f14; selp.f32 %f14, %f14, 0f00000000, %p2;

    mul.f32 %f16, %f6, %f11;
    fma.rn.f32 %f16, %f7, %f12, %f16;
    fma.rn.f32 %f16, %f8, %f13, %f16;
    fma.rn.f32 %f16, %f9, %f14, %f16;
    setp.gt.f32 %p2, %f16, 0f00000000;
    @%p2 rcp.approx.f32 %f16, %f16;
    @!%p2 mov.f32 %f16, 0f00000000;

    add.u64 %rd14, %rd4, %rd6;      // &out[h*hd]
    setp.ne.u64 %p3, %rd5, 0;       // has_gate
    add.u64 %rd15, %rd5, %rd6;      // &gate[h*hd]
    mov.u32 %r11, %r7;
FGQA_OUT:
    setp.ge.u32 %p2, %r11, %r3;
    @%p2 bra FGQA_RET;
    mul.wide.u32 %rd16, %r11, 4;
    add.u64 %rd17, %rd9, %rd16;
    ld.shared.f32 %f2, [%rd17];
    ld.shared.f32 %f3, [%rd17+2048];
    ld.shared.f32 %f4, [%rd17+4096];
    ld.shared.f32 %f5, [%rd17+6144];
    mul.f32 %f17, %f2, %f11;
    fma.rn.f32 %f17, %f3, %f12, %f17;
    fma.rn.f32 %f17, %f4, %f13, %f17;
    fma.rn.f32 %f17, %f5, %f14, %f17;
    mul.f32 %f17, %f17, %f16;
    @!%p3 bra FGQA_ST;
    add.u64 %rd17, %rd15, %rd16;
    ld.global.f32 %f2, [%rd17];
    mul.f32 %f2, %f2, 0fBFB8AA3B; ex2.approx.f32 %f2, %f2; add.f32 %f2, %f2, 0f3F800000;
    rcp.approx.f32 %f2, %f2; mul.f32 %f17, %f17, %f2;
FGQA_ST:
    add.u64 %rd17, %rd14, %rd16;
    st.global.f32 [%rd17], %f17;
    add.u32 %r11, %r11, 32;
    bra FGQA_OUT;
FGQA_RET:
    ret;
}

// ---- 23. GPU MoE Top-K Router (Softmax or Sigmoid + optional exp_probs_b + renorm * scale) ----
// grid.x = 1, block.x = 256, n_exp <= 2048, top_k <= 32
.visible .entry moe_topk_router_f32(
    .param .u64 p_logits, .param .u64 p_bias, .param .u64 p_ids, .param .u64 p_wts,
    .param .u32 p_nexp, .param .u32 p_topk, .param .u32 p_sig, .param .u32 p_norm, .param .f32 p_scale
) {
    .shared .align 4 .f32 mt_sc[2048];
    .shared .align 4 .f32 mt_wt[2048];
    .shared .align 4 .u32 mt_used[2048];
    .shared .align 4 .f32 mt_tmp[32];
    .reg .pred %p<7>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p_logits];
    ld.param.u64 %rd2, [p_bias];
    ld.param.u64 %rd3, [p_ids];
    ld.param.u64 %rd4, [p_wts];
    ld.param.u32 %r1, [p_nexp];
    ld.param.u32 %r2, [p_topk];
    ld.param.u32 %r3, [p_sig];
    ld.param.u32 %r4, [p_norm];
    ld.param.f32 %f9, [p_scale];

    mov.u32 %r5, %tid.x;
    setp.ne.u32 %p1, %r5, 0;
    @%p1 bra MTOP_RET;

    mov.u64 %rd5, mt_sc;
    mov.u64 %rd6, mt_wt;
    setp.ne.u32 %p2, %r3, 0;        // p2 = use_sigmoid
    setp.ne.u64 %p3, %rd2, 0;       // p3 = has_bias
    @%p2 bra MTOP_SIG;

    // Softmax path: max then exp/sum
    mov.f32 %f1, 0fFF800000;
    mov.u32 %r6, 0;
MTOP_MX:
    setp.ge.u32 %p4, %r6, %r1; @%p4 bra MTOP_EXP0;
    mul.wide.u32 %rd7, %r6, 4; add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f2, [%rd8]; max.f32 %f1, %f1, %f2;
    add.u32 %r6, %r6, 1; bra MTOP_MX;
MTOP_EXP0:
    mov.f32 %f3, 0f00000000;
    mov.u32 %r6, 0;
MTOP_EXP:
    setp.ge.u32 %p4, %r6, %r1; @%p4 bra MTOP_NORM0;
    mul.wide.u32 %rd7, %r6, 4; add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f2, [%rd8]; sub.f32 %f2, %f2, %f1;
    mul.f32 %f2, %f2, 0f3FB8AA3B; ex2.approx.f32 %f2, %f2;
    add.u64 %rd9, %rd6, %rd7; st.shared.f32 [%rd9], %f2;
    add.f32 %f3, %f3, %f2;
    add.u32 %r6, %r6, 1; bra MTOP_EXP;
MTOP_NORM0:
    setp.gt.f32 %p4, %f3, 0f00000000;
    @%p4 rcp.approx.f32 %f3, %f3;
    @!%p4 mov.f32 %f3, 0f00000000;
    mov.u32 %r6, 0;
MTOP_SMW:
    setp.ge.u32 %p4, %r6, %r1; @%p4 bra MTOP_SEL0;
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd9, %rd6, %rd7; ld.shared.f32 %f2, [%rd9]; mul.f32 %f2, %f2, %f3; st.shared.f32 [%rd9], %f2;
    mov.f32 %f4, %f2;
    @%p3 add.u64 %rd8, %rd2, %rd7; @%p3 ld.global.f32 %f5, [%rd8]; @%p3 add.f32 %f4, %f4, %f5;
    add.u64 %rd10, %rd5, %rd7; st.shared.f32 [%rd10], %f4;
    add.u32 %r6, %r6, 1; bra MTOP_SMW;

MTOP_SIG:
    mov.u32 %r6, 0;
MTOP_SL:
    setp.ge.u32 %p4, %r6, %r1; @%p4 bra MTOP_SEL0;
    mul.wide.u32 %rd7, %r6, 4; add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f2, [%rd8];
    mul.f32 %f2, %f2, 0fBFB8AA3B; ex2.approx.f32 %f2, %f2; add.f32 %f2, %f2, 0f3F800000;
    rcp.approx.f32 %f2, %f2;
    add.u64 %rd9, %rd6, %rd7; st.shared.f32 [%rd9], %f2;
    mov.f32 %f4, %f2;
    @%p3 add.u64 %rd8, %rd2, %rd7; @%p3 ld.global.f32 %f5, [%rd8]; @%p3 add.f32 %f4, %f4, %f5;
    add.u64 %rd10, %rd5, %rd7; st.shared.f32 [%rd10], %f4;
    add.u32 %r6, %r6, 1; bra MTOP_SL;

MTOP_SEL0:
    mov.u64 %rd12, mt_used;
    mov.u32 %r6, 0;
    mov.u32 %r9, 0;
MTOP_ZU:
    setp.ge.u32 %p4, %r6, %r1; @%p4 bra MTOP_SEL1;
    mul.wide.u32 %rd7, %r6, 4; add.u64 %rd13, %rd12, %rd7;
    st.shared.u32 [%rd13], %r9;
    add.u32 %r6, %r6, 1; bra MTOP_ZU;
MTOP_SEL1:
    mov.u64 %rd11, mt_tmp;
    mov.f32 %f6, 0f00000000;        // wsum
    mov.u32 %r7, 0;                 // ki = 0..topk-1
MTOP_KLOOP:
    setp.ge.u32 %p4, %r7, %r2; @%p4 bra MTOP_FINAL;
    mov.f32 %f1, 0fFF800000;
    mov.u32 %r8, 0xffffffff;        // sentinel: no expert picked yet
    mov.u32 %r6, 0;
MTOP_SCAN:
    setp.ge.u32 %p5, %r6, %r1; @%p5 bra MTOP_PICK;
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd13, %rd12, %rd7; ld.shared.u32 %r10, [%rd13];
    setp.ne.u32 %p5, %r10, 0; @%p5 bra MTOP_SNEXT;
    add.u64 %rd10, %rd5, %rd7; ld.shared.f32 %f2, [%rd10];
    setp.eq.u32 %p6, %r8, 0xffffffff;
    setp.gt.f32 %p5, %f2, %f1;
    or.pred %p5, %p5, %p6;
    @%p5 mov.f32 %f1, %f2;
    @%p5 mov.u32 %r8, %r6;
MTOP_SNEXT:
    add.u32 %r6, %r6, 1; bra MTOP_SCAN;
MTOP_PICK:
    setp.eq.u32 %p6, %r8, 0xffffffff;
    @%p6 mov.u32 %r8, 0;
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd13, %rd12, %rd7; mov.u32 %r10, 1; st.shared.u32 [%rd13], %r10;
    add.u64 %rd9, %rd6, %rd7; ld.shared.f32 %f2, [%rd9];
    add.f32 %f6, %f6, %f2;
    mul.wide.u32 %rd8, %r7, 4;
    add.u64 %rd10, %rd3, %rd8; st.global.u32 [%rd10], %r8;
    add.u64 %rd10, %rd11, %rd8; st.shared.f32 [%rd10], %f2;
    add.u32 %r7, %r7, 1; bra MTOP_KLOOP;

MTOP_FINAL:
    setp.ne.u32 %p4, %r4, 0;        // norm_weights
    setp.gt.f32 %p5, %f6, 0f00000000;
    and.pred %p4, %p4, %p5;
    @%p4 rcp.approx.f32 %f8, %f6;
    @!%p4 mov.f32 %f8, 0f3F800000;
    mul.f32 %f8, %f8, %f9;          // mult = (norm ? 1/wsum : 1) * exp_scale
    mov.u32 %r7, 0;
MTOP_WOUT:
    setp.ge.u32 %p4, %r7, %r2; @%p4 bra MTOP_RET;
    mul.wide.u32 %rd8, %r7, 4;
    add.u64 %rd10, %rd11, %rd8; ld.shared.f32 %f2, [%rd10];
    mul.f32 %f2, %f2, %f8;
    add.u64 %rd10, %rd4, %rd8; st.global.f32 [%rd10], %f2;
    add.u32 %r7, %r7, 1; bra MTOP_WOUT;
MTOP_RET:
    ret;
}

// ---- 24. Indirect GPU-Indexed dp4a Q4_K Fused Gate+Up+SiLU*Up (reads q8_1 ONCE for Gate & Up!) ----
// grid.x = ceil(exp_ff / 4), grid.y = k_cnt, block.x = 128
.visible .entry moe_gu_silu_idx_q4_k_dp4a(
    .param .u64 p_gbase, .param .u64 p_ubase, .param .u64 p_ids, .param .u64 p_q8, .param .u64 p_mid,
    .param .u32 p_rows, .param .u32 p_cols, .param .u64 p_gstride, .param .u64 p_ustride
) {
    .reg .pred %p<6>;
    .reg .b16 %h<5>;
    .reg .u32 %r<34>;
    .reg .s32 %s<8>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [p_gbase];
    ld.param.u64 %rd2, [p_ubase];
    ld.param.u64 %rd3, [p_ids];
    ld.param.u64 %rd4, [p_q8];
    ld.param.u64 %rd5, [p_mid];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.u64 %rd18, [p_gstride];
    ld.param.u64 %rd19, [p_ustride];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;          // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra MGUI_RET;

    mov.u32 %r8, %ctaid.y;          // ki
    mul.wide.u32 %rd6, %r8, 4;
    add.u64 %rd6, %rd3, %rd6;
    ld.global.u32 %r31, [%rd6];     // expert_id
    cvt.u64.u32 %rd20, %r31;
    mul.lo.u64 %rd6, %rd20, %rd18;
    add.u64 %rd1, %rd1, %rd6;       // gate_expert_base
    mul.lo.u64 %rd6, %rd20, %rd19;
    add.u64 %rd2, %rd2, %rd6;       // up_expert_base

    shr.u32 %r9, %r2, 8;            // nb
    mul.lo.u32 %r10, %r9, 144;
    mul.wide.u32 %rd6, %r7, %r10;
    add.u64 %rd1, %rd1, %rd6;       // g_row
    add.u64 %rd2, %rd2, %rd6;       // u_row

    shr.u32 %r12, %r4, 3;           // g = lane >> 3
    and.b32 %r13, %r4, 7;           // k = lane & 7
    shl.b32 %r14, %r13, 2; cvt.u64.u32 %rd13, %r14;
    shl.b32 %r15, %r4, 2;  cvt.u64.u32 %rd14, %r15;
    mul.wide.u32 %rd15, %r12, 80;

    mov.f32 %f1, 0f00000000;        // acc_g
    mov.f32 %f16, 0f00000000;       // acc_u
    mov.s32 %s5, 0;
    setp.eq.u32 %p4, %r13, 0;

    mov.u32 %r16, 0;
MGUI_BLK:
    setp.ge.u32 %p2, %r16, %r9;
    @%p2 bra MGUI_RED;

    // Load q8_1 ONCE for both Gate & Up!
    mul.wide.u32 %rd9, %r16, 320;
    add.u64 %rd9, %rd4, %rd9;
    add.u64 %rd9, %rd9, %rd15;      // &q8_blk0
    add.u64 %rd10, %rd9, 40;        // &q8_blk1
    add.u64 %rd11, %rd9, %rd13; ld.global.u32 %r27, [%rd11]; mov.b32 %s1, %r27;
    add.u64 %rd12, %rd10, %rd13; ld.global.u32 %r28, [%rd12]; mov.b32 %s2, %r28;
    ld.global.f32 %f4, [%rd9+32];   // dx0
    ld.global.f32 %f5, [%rd10+32];  // dx1
    @%p4 ld.global.f32 %f10, [%rd9+36];
    @%p4 ld.global.f32 %f11, [%rd10+36];

    mul.wide.u32 %rd6, %r16, 144;
    mov.u32 %r32, 0;                // pass 0=gate, 1=up
MGUI_PASS:
    setp.ge.u32 %p5, %r32, 2;
    @%p5 bra MGUI_NEXT;
    setp.eq.u32 %p3, %r32, 0;
    selp.u64 %rd7, %rd1, %rd2, %p3;
    add.u64 %rd7, %rd7, %rd6;
    ld.global.b16 %h1, [%rd7];
    ld.global.b16 %h2, [%rd7+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
    ld.global.u32 %r17, [%rd7+4];
    ld.global.u32 %r18, [%rd7+8];
    ld.global.u32 %r19, [%rd7+12];

    setp.lt.u32 %p3, %r12, 2;
    @%p3 bra MGUI_SC_LO;
    sub.u32 %r20, %r12, 2;
    shl.b32 %r21, %r20, 4;
    shr.u32 %r22, %r19, %r21;
    shr.u32 %r27, %r17, %r21;
    shr.u32 %r28, %r18, %r21;
    and.b32 %r23, %r22, 15;
    shr.u32 %r29, %r27, 6; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4; or.b32 %r23, %r23, %r29;
    shr.u32 %r24, %r22, 4; and.b32 %r24, %r24, 15;
    shr.u32 %r30, %r28, 6; and.b32 %r30, %r30, 3; shl.b32 %r30, %r30, 4; or.b32 %r24, %r24, %r30;
    shr.u32 %r22, %r22, 8; shr.u32 %r27, %r27, 8; shr.u32 %r28, %r28, 8;
    and.b32 %r25, %r22, 15;
    shr.u32 %r29, %r27, 6; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4; or.b32 %r25, %r25, %r29;
    shr.u32 %r26, %r22, 4; and.b32 %r26, %r26, 15;
    shr.u32 %r30, %r28, 6; and.b32 %r30, %r30, 3; shl.b32 %r30, %r30, 4; or.b32 %r26, %r26, %r30;
    bra MGUI_SC_OK;
MGUI_SC_LO:
    shl.b32 %r21, %r12, 4;
    shr.u32 %r27, %r17, %r21;
    shr.u32 %r28, %r18, %r21;
    and.b32 %r23, %r27, 63;
    and.b32 %r24, %r28, 63;
    shr.u32 %r27, %r27, 8;
    shr.u32 %r28, %r28, 8;
    and.b32 %r25, %r27, 63;
    and.b32 %r26, %r28, 63;
MGUI_SC_OK:
    add.u64 %rd8, %rd7, 16;
    add.u64 %rd8, %rd8, %rd14;
    ld.global.u32 %r20, [%rd8];
    and.b32 %r21, %r20, 0x0f0f0f0f;
    shr.u32 %r22, %r20, 4;
    and.b32 %r22, %r22, 0x0f0f0f0f;
    dp4a.u32.s32 %s3, %r21, %s1, %s5;
    dp4a.u32.s32 %s4, %r22, %s2, %s5;
    cvt.rn.f32.u32 %f6, %r23; mul.f32 %f6, %f6, %f2; mul.f32 %f6, %f6, %f4;
    cvt.rn.f32.u32 %f7, %r25; mul.f32 %f7, %f7, %f2; mul.f32 %f7, %f7, %f5;
    cvt.rn.f32.s32 %f8, %s3;
    cvt.rn.f32.s32 %f9, %s4;
    mul.f32 %f17, %f6, %f8;
    fma.rn.f32 %f17, %f7, %f9, %f17;
    @!%p4 bra MGUI_ADD;
    cvt.rn.f32.u32 %f12, %r24; mul.f32 %f12, %f12, %f10;
    cvt.rn.f32.u32 %f13, %r26; fma.rn.f32 %f12, %f13, %f11, %f12;
    mul.f32 %f12, %f12, %f3;
    sub.f32 %f17, %f17, %f12;
MGUI_ADD:
    setp.eq.u32 %p3, %r32, 0;
    @%p3 add.f32 %f1, %f1, %f17;
    @!%p3 add.f32 %f16, %f16, %f17;
    add.u32 %r32, %r32, 1;
    bra MGUI_PASS;
MGUI_NEXT:
    add.u32 %r16, %r16, 1;
    bra MGUI_BLK;

MGUI_RED:
    shfl.sync.bfly.b32 %f14, %f1,  16, 31, 0xffffffff; add.f32 %f1,  %f1,  %f14;
    shfl.sync.bfly.b32 %f14, %f1,   8, 31, 0xffffffff; add.f32 %f1,  %f1,  %f14;
    shfl.sync.bfly.b32 %f14, %f1,   4, 31, 0xffffffff; add.f32 %f1,  %f1,  %f14;
    shfl.sync.bfly.b32 %f14, %f1,   2, 31, 0xffffffff; add.f32 %f1,  %f1,  %f14;
    shfl.sync.bfly.b32 %f14, %f1,   1, 31, 0xffffffff; add.f32 %f1,  %f1,  %f14;
    shfl.sync.bfly.b32 %f14, %f16, 16, 31, 0xffffffff; add.f32 %f16, %f16, %f14;
    shfl.sync.bfly.b32 %f14, %f16,  8, 31, 0xffffffff; add.f32 %f16, %f16, %f14;
    shfl.sync.bfly.b32 %f14, %f16,  4, 31, 0xffffffff; add.f32 %f16, %f16, %f14;
    shfl.sync.bfly.b32 %f14, %f16,  2, 31, 0xffffffff; add.f32 %f16, %f16, %f14;
    shfl.sync.bfly.b32 %f14, %f16,  1, 31, 0xffffffff; add.f32 %f16, %f16, %f14;

    setp.ne.u32 %p5, %r4, 0;
    @%p5 bra MGUI_RET;
    mul.f32 %f13, %f1, 0fBFB8AA3B; ex2.approx.f32 %f14, %f13; add.f32 %f14, %f14, 0f3F800000;
    rcp.approx.f32 %f15, %f14; mul.f32 %f1, %f1, %f15; mul.f32 %f1, %f1, %f16;
    mul.wide.u32 %rd14, %r8, %r1;
    cvt.u64.u32 %rd15, %r7;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd5, %rd14;
    st.global.f32 [%rd14], %f1;
MGUI_RET:
    ret;
}

// ---- 25. Indirect GPU-Indexed Q6_K Down Projection ----
.visible .entry moe_down_idx_q6_k(
    .param .u64 p_dbase, .param .u64 p_ids, .param .u64 p_mid, .param .u64 p_ytmp,
    .param .u32 p_rows, .param .u32 p_cols, .param .u64 p_dstride
) {
    .reg .pred %p<5>;
    .reg .b16 %h<2>;
    .reg .u32 %r<32>;
    .reg .s32 %s<4>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [p_dbase];
    ld.param.u64 %rd2, [p_ids];
    ld.param.u64 %rd3, [p_mid];
    ld.param.u64 %rd15, [p_ytmp];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.u64 %rd16, [p_dstride];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra MD6I_RET;

    mov.u32 %r8, %ctaid.y;          // ki
    mul.wide.u32 %rd4, %r8, 4;
    add.u64 %rd4, %rd2, %rd4;
    ld.global.u32 %r31, [%rd4];     // expert_id
    cvt.u64.u32 %rd17, %r31;
    mul.lo.u64 %rd4, %rd17, %rd16;
    add.u64 %rd1, %rd1, %rd4;       // d_expert_base

    shr.u32 %r9, %r2, 8;            // nb
    mul.lo.u32 %r10, %r9, 210;
    mul.wide.u32 %rd4, %r7, %r10;
    add.u64 %rd4, %rd1, %rd4;       // w_row

    mul.wide.u32 %rd5, %r8, %r2;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd3, %rd5;       // x_ki

    mov.f32 %f1, 0f00000000;
    mov.u32 %r11, 0;
MD6I_BLK:
    setp.ge.u32 %p2, %r11, %r9;
    @%p2 bra MD6I_RED;
    mul.wide.u32 %rd6, %r11, 210;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.b16 %h1, [%rd7+208];
    cvt.f32.f16 %f2, %h1;

    mul.wide.u32 %rd8, %r11, 1024;
    add.u64 %rd8, %rd5, %rd8;

    mov.u32 %r12, 0;
MD6I_HALF:
    setp.ge.u32 %p3, %r12, 2;
    @%p3 bra MD6I_NEXT;
    shl.b32 %r13, %r12, 6;
    shl.b32 %r14, %r12, 5;
    shl.b32 %r15, %r12, 3;
    shl.b32 %r16, %r12, 7;

    add.u32 %r17, %r13, %r4; cvt.u64.u32 %rd9, %r17; add.u64 %rd9, %rd7, %rd9;
    ld.global.u8 %r18, [%rd9];
    ld.global.u8 %r19, [%rd9+32];
    add.u32 %r17, %r14, %r4; add.u32 %r17, %r17, 128; cvt.u64.u32 %rd10, %r17; add.u64 %rd10, %rd7, %rd10;
    ld.global.u8 %r20, [%rd10];

    shr.u32 %r21, %r4, 4;
    add.u32 %r22, %r15, %r21;
    add.u32 %r22, %r22, 192;
    cvt.u64.u32 %rd11, %r22; add.u64 %rd11, %rd7, %rd11;

    ld.global.s8 %s1, [%rd11];   cvt.rn.f32.s32 %f3, %s1; mul.f32 %f3, %f3, %f2;
    ld.global.s8 %s1, [%rd11+2]; cvt.rn.f32.s32 %f4, %s1; mul.f32 %f4, %f4, %f2;
    ld.global.s8 %s1, [%rd11+4]; cvt.rn.f32.s32 %f5, %s1; mul.f32 %f5, %f5, %f2;
    ld.global.s8 %s1, [%rd11+6]; cvt.rn.f32.s32 %f6, %s1; mul.f32 %f6, %f6, %f2;

    add.u32 %r23, %r16, %r4; mul.wide.u32 %rd12, %r23, 4; add.u64 %rd12, %rd8, %rd12;

    and.b32 %r24, %r18, 15; and.b32 %r25, %r20, 3; shl.b32 %r25, %r25, 4; or.b32 %r24, %r24, %r25;
    sub.s32 %s2, %r24, 32; cvt.rn.f32.s32 %f7, %s2; mul.f32 %f7, %f7, %f3;
    ld.global.f32 %f8, [%rd12]; fma.rn.f32 %f1, %f7, %f8, %f1;

    and.b32 %r24, %r19, 15; shr.u32 %r25, %r20, 2; and.b32 %r25, %r25, 3; shl.b32 %r25, %r25, 4; or.b32 %r24, %r24, %r25;
    sub.s32 %s2, %r24, 32; cvt.rn.f32.s32 %f7, %s2; mul.f32 %f7, %f7, %f4;
    ld.global.f32 %f8, [%rd12+128]; fma.rn.f32 %f1, %f7, %f8, %f1;

    shr.u32 %r24, %r18, 4; shr.u32 %r25, %r20, 4; and.b32 %r25, %r25, 3; shl.b32 %r25, %r25, 4; or.b32 %r24, %r24, %r25;
    sub.s32 %s2, %r24, 32; cvt.rn.f32.s32 %f7, %s2; mul.f32 %f7, %f7, %f5;
    ld.global.f32 %f8, [%rd12+256]; fma.rn.f32 %f1, %f7, %f8, %f1;

    shr.u32 %r24, %r19, 4; shr.u32 %r25, %r20, 6; and.b32 %r25, %r25, 3; shl.b32 %r25, %r25, 4; or.b32 %r24, %r24, %r25;
    sub.s32 %s2, %r24, 32; cvt.rn.f32.s32 %f7, %s2; mul.f32 %f7, %f7, %f6;
    ld.global.f32 %f8, [%rd12+384]; fma.rn.f32 %f1, %f7, %f8, %f1;

    add.u32 %r12, %r12, 1;
    bra MD6I_HALF;
MD6I_NEXT:
    add.u32 %r11, %r11, 1;
    bra MD6I_BLK;

MD6I_RED:
    shfl.sync.bfly.b32 %f9, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra MD6I_RET;
    mul.wide.u32 %rd13, %r8, %r1;
    cvt.u64.u32 %rd14, %r7;
    add.u64 %rd13, %rd13, %rd14;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd15, %rd13;
    st.global.f32 [%rd13], %f1;
MD6I_RET:
    ret;
}

// ---- 26. Indirect GPU-Indexed dp4a Q4_K Down Projection ----
.visible .entry moe_down_idx_q4_k_dp4a(
    .param .u64 p_dbase, .param .u64 p_ids, .param .u64 p_mid_q8, .param .u64 p_ytmp,
    .param .u32 p_rows, .param .u32 p_cols, .param .u64 p_dstride
) {
    .reg .pred %p<5>;
    .reg .b16 %h<3>;
    .reg .u32 %r<34>;
    .reg .s32 %s<8>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [p_dbase];
    ld.param.u64 %rd2, [p_ids];
    ld.param.u64 %rd3, [p_mid_q8];
    ld.param.u64 %rd16, [p_ytmp];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.u64 %rd17, [p_dstride];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra MD4I_RET;

    mov.u32 %r8, %ctaid.y;          // ki
    mul.wide.u32 %rd4, %r8, 4;
    add.u64 %rd4, %rd2, %rd4;
    ld.global.u32 %r31, [%rd4];
    cvt.u64.u32 %rd4, %r31;
    mul.lo.u64 %rd4, %rd4, %rd17;
    add.u64 %rd1, %rd1, %rd4;

    shr.u32 %r9, %r2, 8;            // nb
    mul.lo.u32 %r10, %r9, 144;
    mul.wide.u32 %rd4, %r7, %r10;
    add.u64 %rd4, %rd1, %rd4;

    mul.lo.u32 %r11, %r9, 320;
    mul.wide.u32 %rd5, %r8, %r11;
    add.u64 %rd5, %rd3, %rd5;       // q8_ki

    shr.u32 %r12, %r4, 3;
    and.b32 %r13, %r4, 7;
    shl.b32 %r14, %r13, 2; cvt.u64.u32 %rd13, %r14;
    shl.b32 %r15, %r4, 2;  cvt.u64.u32 %rd14, %r15;
    mul.wide.u32 %rd15, %r12, 80;

    mov.f32 %f1, 0f00000000;
    mov.s32 %s5, 0;
    mov.u32 %r16, 0;
MD4I_BLK:
    setp.ge.u32 %p2, %r16, %r9;
    @%p2 bra MD4I_RED;
    mul.wide.u32 %rd6, %r16, 144;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.b16 %h1, [%rd7];
    ld.global.b16 %h2, [%rd7+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
    ld.global.u32 %r17, [%rd7+4];
    ld.global.u32 %r18, [%rd7+8];
    ld.global.u32 %r19, [%rd7+12];

    setp.lt.u32 %p3, %r12, 2;
    @%p3 bra MD4I_SC_LO;
    sub.u32 %r20, %r12, 2;
    shl.b32 %r21, %r20, 4;
    shr.u32 %r22, %r19, %r21;
    shr.u32 %r27, %r17, %r21;
    shr.u32 %r28, %r18, %r21;
    and.b32 %r23, %r22, 15;
    shr.u32 %r29, %r27, 6; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4; or.b32 %r23, %r23, %r29;
    shr.u32 %r24, %r22, 4; and.b32 %r24, %r24, 15;
    shr.u32 %r30, %r28, 6; and.b32 %r30, %r30, 3; shl.b32 %r30, %r30, 4; or.b32 %r24, %r24, %r30;
    shr.u32 %r22, %r22, 8; shr.u32 %r27, %r27, 8; shr.u32 %r28, %r28, 8;
    and.b32 %r25, %r22, 15;
    shr.u32 %r29, %r27, 6; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4; or.b32 %r25, %r25, %r29;
    shr.u32 %r26, %r22, 4; and.b32 %r26, %r26, 15;
    shr.u32 %r30, %r28, 6; and.b32 %r30, %r30, 3; shl.b32 %r30, %r30, 4; or.b32 %r26, %r26, %r30;
    bra MD4I_SC_OK;
MD4I_SC_LO:
    shl.b32 %r21, %r12, 4;
    shr.u32 %r27, %r17, %r21;
    shr.u32 %r28, %r18, %r21;
    and.b32 %r23, %r27, 63;
    and.b32 %r24, %r28, 63;
    shr.u32 %r27, %r27, 8;
    shr.u32 %r28, %r28, 8;
    and.b32 %r25, %r27, 63;
    and.b32 %r26, %r28, 63;
MD4I_SC_OK:
    add.u64 %rd8, %rd7, 16; add.u64 %rd8, %rd8, %rd14;
    ld.global.u32 %r20, [%rd8];
    and.b32 %r21, %r20, 0x0f0f0f0f;
    shr.u32 %r22, %r20, 4; and.b32 %r22, %r22, 0x0f0f0f0f;

    mul.wide.u32 %rd9, %r16, 320; add.u64 %rd9, %rd5, %rd9; add.u64 %rd9, %rd9, %rd15;
    add.u64 %rd10, %rd9, 40;
    add.u64 %rd11, %rd9, %rd13; ld.global.u32 %r27, [%rd11]; mov.b32 %s1, %r27;
    add.u64 %rd12, %rd10, %rd13; ld.global.u32 %r28, [%rd12]; mov.b32 %s2, %r28;
    dp4a.u32.s32 %s3, %r21, %s1, %s5;
    dp4a.u32.s32 %s4, %r22, %s2, %s5;

    ld.global.f32 %f4, [%rd9+32];
    ld.global.f32 %f5, [%rd10+32];
    cvt.rn.f32.u32 %f6, %r23; mul.f32 %f6, %f6, %f2; mul.f32 %f6, %f6, %f4;
    cvt.rn.f32.u32 %f7, %r25; mul.f32 %f7, %f7, %f2; mul.f32 %f7, %f7, %f5;
    cvt.rn.f32.s32 %f8, %s3;
    cvt.rn.f32.s32 %f9, %s4;
    fma.rn.f32 %f1, %f6, %f8, %f1;
    fma.rn.f32 %f1, %f7, %f9, %f1;

    setp.eq.u32 %p4, %r13, 0;
    @!%p4 bra MD4I_NEXT;
    ld.global.f32 %f10, [%rd9+36];
    ld.global.f32 %f11, [%rd10+36];
    cvt.rn.f32.u32 %f12, %r24; mul.f32 %f12, %f12, %f10;
    cvt.rn.f32.u32 %f13, %r26; fma.rn.f32 %f12, %f13, %f11, %f12;
    mul.f32 %f12, %f12, %f3;
    sub.f32 %f1, %f1, %f12;
MD4I_NEXT:
    add.u32 %r16, %r16, 1;
    bra MD4I_BLK;

MD4I_RED:
    shfl.sync.bfly.b32 %f14, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra MD4I_RET;
    mul.wide.u32 %rd6, %r8, %r1;
    cvt.u64.u32 %rd7, %r7;
    add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd16, %rd6;
    st.global.f32 [%rd6], %f1;
MD4I_RET:
    ret;
}

// ---- 27. Fused MoE Weighted Reduce + Optional Shared Expert + Residual Add (dst[i] += sum + sh[i]) ----
.visible .entry moe_reduce_add_f32(
    .param .u64 p_dst, .param .u64 p_ytmp, .param .u64 p_wts, .param .u64 p_sh,
    .param .u32 p_d, .param .u32 p_k
) {
    .reg .pred %p<4>;
    .reg .u32 %r<7>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<5>;

    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_ytmp];
    ld.param.u64 %rd3, [p_wts];
    ld.param.u64 %rd4, [p_sh];
    ld.param.u32 %r1, [p_d];
    ld.param.u32 %r2, [p_k];

    mov.u32 %r3, %ctaid.x; mov.u32 %r4, %ntid.x; mov.u32 %r5, %tid.x;
    mad.lo.u32 %r3, %r3, %r4, %r5;
    setp.ge.u32 %p1, %r3, %r1; @%p1 bra MRAD_RET;

    mul.wide.u32 %rd8, %r3, 4;
    add.u64 %rd9, %rd1, %rd8;
    ld.global.f32 %f1, [%rd9];
    setp.ne.u64 %p3, %rd4, 0;
    @%p3 add.u64 %rd5, %rd4, %rd8; @%p3 ld.global.f32 %f4, [%rd5]; @%p3 add.f32 %f1, %f1, %f4;

    mov.u32 %r6, 0;
MRAD_LOOP:
    setp.ge.u32 %p2, %r6, %r2; @%p2 bra MRAD_ST;
    mul.wide.u32 %rd5, %r6, 4; add.u64 %rd5, %rd3, %rd5; ld.global.f32 %f2, [%rd5];
    mul.wide.u32 %rd6, %r6, %r1; cvt.u64.u32 %rd7, %r3; add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6; ld.global.f32 %f3, [%rd6];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r6, %r6, 1; bra MRAD_LOOP;
MRAD_ST:
    st.global.f32 [%rd9], %f1;
MRAD_RET:
    ret;
}

// ---- 28. Stage-2 Single-Block Parallel Argmax (reduces argmax_p1 -> 8 bytes total!) ----
.visible .entry argmax_p2_f32(
    .param .u64 p_iv, .param .u64 p_ii, .param .u64 p_ov, .param .u64 p_oi, .param .u32 p_n
) {
    .shared .align 4 .f32 a2_val[256];
    .shared .align 4 .u32 a2_idx[256];
    .reg .pred %p<8>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [p_iv];
    ld.param.u64 %rd2, [p_ii];
    ld.param.u64 %rd3, [p_ov];
    ld.param.u64 %rd4, [p_oi];
    ld.param.u32 %r1, [p_n];

    mov.u32 %r2, %tid.x;
    mov.f32 %f1, 0fFF800000;
    mov.u32 %r3, 0;
    mov.u32 %r4, %r2;
AMP2_LD:
    setp.ge.u32 %p1, %r4, %r1; @%p1 bra AMP2_SH;
    mul.wide.u32 %rd5, %r4, 4;
    add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f2, [%rd6];
    add.u64 %rd7, %rd2, %rd5; ld.global.u32 %r5, [%rd7];
    abs.f32 %f3, %f2;
    setp.lt.f32 %p2, %f3, 0f7F800000;
    @!%p2 bra AMP2_NEXT;
    setp.gt.f32 %p3, %f2, %f1;
    setp.eq.f32 %p4, %f2, %f1;
    setp.lt.u32 %p5, %r5, %r3;
    and.pred %p4, %p4, %p5;
    or.pred %p3, %p3, %p4;
    @%p3 mov.f32 %f1, %f2;
    @%p3 mov.u32 %r3, %r5;
AMP2_NEXT:
    add.u32 %r4, %r4, 256; bra AMP2_LD;

AMP2_SH:
    mov.u64 %rd6, a2_val; mov.u64 %rd7, a2_idx;
    mul.wide.u32 %rd8, %r2, 4;
    add.u64 %rd9, %rd6, %rd8; st.shared.f32 [%rd9], %f1;
    add.u64 %rd10, %rd7, %rd8; st.shared.u32 [%rd10], %r3;
    bar.sync 0;

    mov.u32 %r6, 128;
AMP2_RED:
    setp.eq.u32 %p1, %r6, 0; @%p1 bra AMP2_OUT;
    setp.lt.u32 %p2, %r2, %r6; @!%p2 bra AMP2_BAR;
    add.u32 %r7, %r2, %r6;
    mul.wide.u32 %rd5, %r7, 4;
    add.u64 %rd11, %rd6, %rd5; ld.shared.f32 %f2, [%rd11];
    add.u64 %rd11, %rd7, %rd5; ld.shared.u32 %r5, [%rd11];
    setp.gt.f32 %p3, %f2, %f1;
    setp.eq.f32 %p4, %f2, %f1;
    setp.lt.u32 %p5, %r5, %r3;
    and.pred %p4, %p4, %p5;
    or.pred %p3, %p3, %p4;
    @!%p3 bra AMP2_BAR;
    mov.f32 %f1, %f2; mov.u32 %r3, %r5;
    st.shared.f32 [%rd9], %f1; st.shared.u32 [%rd10], %r3;
AMP2_BAR:
    bar.sync 0;
    shr.u32 %r6, %r6, 1;
    bra AMP2_RED;

AMP2_OUT:
    setp.ne.u32 %p1, %r2, 0; @%p1 bra AMP2_RET;
    st.global.f32 [%rd3], %f1;
    st.global.u32 [%rd4], %r3;
AMP2_RET:
    ret;
}
"#,
    r#"
// ---- 28. Q5_0 GEMV / Batch GEMM (32 el / 22B block, 1 warp = 32 lanes) ----
.visible .entry gemv_q5_0(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y,
    .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .s32 %s<2>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra Q50_RET;

    mov.u32 %r8, %ctaid.y;
    shr.u32 %r9, %r2, 5;
    mul.lo.u32 %r10, %r9, 22;
    mul.wide.u32 %rd4, %r7, %r10;
    add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r11, %r4, 4;
    shl.b32 %r12, %r11, 2;
    and.b32 %r13, %r4, 15;
    add.u32 %r15, %r13, 6;
    cvt.u64.u32 %rd12, %r15;
    mul.wide.u32 %rd13, %r4, 4;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r14, 0;
Q50_LOOP:
    setp.ge.u32 %p2, %r14, %r9;
    @%p2 bra Q50_RED;
    mul.wide.u32 %rd8, %r14, 22;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9];
    cvt.f32.f16 %f2, %h1;
    ld.global.u16 %r16, [%rd9+2];
    ld.global.u16 %r17, [%rd9+4];
    shl.b32 %r17, %r17, 16;
    or.b32 %r16, %r16, %r17;
    add.u64 %rd10, %rd9, %rd12;
    ld.global.u8 %r18, [%rd10];
    shr.u32 %r18, %r18, %r12;
    and.b32 %r18, %r18, 15;
    shr.u32 %r19, %r16, %r4;
    and.b32 %r19, %r19, 1;
    shl.b32 %r19, %r19, 4;
    or.b32 %r18, %r18, %r19;
    sub.s32 %s1, %r18, 16;
    cvt.rn.f32.s32 %f3, %s1;
    mul.f32 %f3, %f3, %f2;
    mul.wide.u32 %rd11, %r14, 128;
    add.u64 %rd11, %rd11, %rd13;
    add.u64 %rd11, %rd7, %rd11;
    ld.global.f32 %f4, [%rd11];
    fma.rn.f32 %f1, %f3, %f4, %f1;
    add.u32 %r14, %r14, 1;
    bra Q50_LOOP;

Q50_RED:
    shfl.sync.bfly.b32 %f5, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra Q50_RET;
    mul.wide.u32 %rd11, %r8, %r1;
    cvt.u64.u32 %rd8, %r7;
    add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd3, %rd11;
    st.global.f32 [%rd11], %f1;
Q50_RET:
    ret;
}

// ---- 29. Indirect GPU-Indexed Q5_0 MoE Down Projection ----
.visible .entry moe_down_idx_q5_0(
    .param .u64 p_dbase, .param .u64 p_ids, .param .u64 p_mid, .param .u64 p_ytmp,
    .param .u32 p_rows, .param .u32 p_cols, .param .u64 p_dstride
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .s32 %s<2>;
    .reg .u32 %r<23>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd1, [p_dbase];
    ld.param.u64 %rd2, [p_ids];
    ld.param.u64 %rd3, [p_mid];
    ld.param.u64 %rd15, [p_ytmp];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.u64 %rd16, [p_dstride];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra MD5I_RET;

    mov.u32 %r8, %ctaid.y;
    mul.wide.u32 %rd4, %r8, 4;
    add.u64 %rd4, %rd2, %rd4;
    ld.global.u32 %r20, [%rd4];
    cvt.u64.u32 %rd17, %r20;
    mul.lo.u64 %rd4, %rd17, %rd16;
    add.u64 %rd1, %rd1, %rd4;

    shr.u32 %r9, %r2, 5;
    mul.lo.u32 %r10, %r9, 22;
    mul.wide.u32 %rd4, %r7, %r10;
    add.u64 %rd5, %rd1, %rd4;

    mul.wide.u32 %rd6, %r8, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd3, %rd6;

    shr.u32 %r11, %r4, 4;
    shl.b32 %r12, %r11, 2;
    and.b32 %r13, %r4, 15;
    add.u32 %r15, %r13, 6;
    cvt.u64.u32 %rd12, %r15;
    mul.wide.u32 %rd13, %r4, 4;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r14, 0;
MD5I_LOOP:
    setp.ge.u32 %p2, %r14, %r9;
    @%p2 bra MD5I_RED;
    mul.wide.u32 %rd8, %r14, 22;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9];
    cvt.f32.f16 %f2, %h1;
    ld.global.u16 %r16, [%rd9+2];
    ld.global.u16 %r17, [%rd9+4];
    shl.b32 %r17, %r17, 16;
    or.b32 %r16, %r16, %r17;
    add.u64 %rd10, %rd9, %rd12;
    ld.global.u8 %r18, [%rd10];
    shr.u32 %r18, %r18, %r12;
    and.b32 %r18, %r18, 15;
    shr.u32 %r19, %r16, %r4;
    and.b32 %r19, %r19, 1;
    shl.b32 %r19, %r19, 4;
    or.b32 %r18, %r18, %r19;
    sub.s32 %s1, %r18, 16;
    cvt.rn.f32.s32 %f3, %s1;
    mul.f32 %f3, %f3, %f2;
    mul.wide.u32 %rd11, %r14, 128;
    add.u64 %rd11, %rd11, %rd13;
    add.u64 %rd11, %rd7, %rd11;
    ld.global.f32 %f4, [%rd11];
    fma.rn.f32 %f1, %f3, %f4, %f1;
    add.u32 %r14, %r14, 1;
    bra MD5I_LOOP;

MD5I_RED:
    shfl.sync.bfly.b32 %f5, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra MD5I_RET;
    mul.wide.u32 %rd11, %r8, %r1;
    cvt.u64.u32 %rd8, %r7;
    add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd15, %rd11;
    st.global.f32 [%rd11], %f1;
MD5I_RET:
    ret;
}

// ---- 30. Indirect GPU-Indexed Q8_0 MoE Down Projection ----
.visible .entry moe_down_idx_q8_0(
    .param .u64 p_dbase, .param .u64 p_ids, .param .u64 p_mid, .param .u64 p_ytmp,
    .param .u32 p_rows, .param .u32 p_cols, .param .u64 p_dstride
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .s32 %s<2>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd1, [p_dbase];
    ld.param.u64 %rd2, [p_ids];
    ld.param.u64 %rd3, [p_mid];
    ld.param.u64 %rd15, [p_ytmp];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.u64 %rd16, [p_dstride];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra MD8I_RET;

    mov.u32 %r8, %ctaid.y;
    mul.wide.u32 %rd4, %r8, 4;
    add.u64 %rd4, %rd2, %rd4;
    ld.global.u32 %r16, [%rd4];
    cvt.u64.u32 %rd17, %r16;
    mul.lo.u64 %rd4, %rd17, %rd16;
    add.u64 %rd1, %rd1, %rd4;

    shr.u32 %r9, %r2, 5;
    mul.lo.u32 %r10, %r9, 34;
    mul.wide.u32 %rd4, %r7, %r10;
    add.u64 %rd5, %rd1, %rd4;

    mul.wide.u32 %rd6, %r8, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd3, %rd6;

    add.u32 %r11, %r4, 2;
    cvt.u64.u32 %rd12, %r11;
    mul.wide.u32 %rd13, %r4, 4;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r14, 0;
MD8I_LOOP:
    setp.ge.u32 %p2, %r14, %r9;
    @%p2 bra MD8I_RED;
    mul.wide.u32 %rd8, %r14, 34;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9];
    cvt.f32.f16 %f2, %h1;
    add.u64 %rd10, %rd9, %rd12;
    ld.global.s8 %s1, [%rd10];
    cvt.rn.f32.s32 %f3, %s1;
    mul.f32 %f3, %f3, %f2;
    mul.wide.u32 %rd11, %r14, 128;
    add.u64 %rd11, %rd11, %rd13;
    add.u64 %rd11, %rd7, %rd11;
    ld.global.f32 %f4, [%rd11];
    fma.rn.f32 %f1, %f3, %f4, %f1;
    add.u32 %r14, %r14, 1;
    bra MD8I_LOOP;

MD8I_RED:
    shfl.sync.bfly.b32 %f5, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra MD8I_RET;
    mul.wide.u32 %rd11, %r8, %r1;
    cvt.u64.u32 %rd8, %r7;
    add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd15, %rd11;
    st.global.f32 [%rd11], %f1;
MD8I_RET:
    ret;
}

// ---- 26. Fused NVFP4 (dtype 40) Gate+Up+SiTU Indexed MoE (32-lane coalesced E2M1 + UE4M3) ----
.visible .entry moe_gu_situ_nvfp4(
    .param .u64 p_wgu, .param .u64 p_ids, .param .u64 p_sc,
    .param .u64 p_x, .param .u64 p_mid,
    .param .u32 p_ff, .param .u32 p_cols, .param .u64 p_stride,
    .param .f32 p_beta, .param .f32 p_inv_beta, .param .f32 p_lb, .param .f32 p_inv_lb
) {
    .reg .pred %p<6>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [p_wgu];
    ld.param.u64 %rd2, [p_ids];
    ld.param.u64 %rd3, [p_sc];
    ld.param.u64 %rd4, [p_x];
    ld.param.u64 %rd5, [p_mid];
    ld.param.u32 %r1, [p_ff];
    ld.param.u32 %r2, [p_cols];
    ld.param.u64 %rd6, [p_stride];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;       // lane = 0..31
    shr.u32 %r5, %r3, 5;        // warp = 0..3
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;      // row = 0..ff-1
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra MGSN_RET;

    mov.u32 %r8, %ctaid.y;      // k = 0..top_k-1
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd7, %rd2, %rd7;
    ld.global.u32 %r9, [%rd7];  // eid
    cvt.u64.u32 %rd8, %r9;
    mul.lo.u64 %rd8, %rd8, %rd6;
    add.u64 %rd1, %rd1, %rd8;   // exp_base

    shr.u32 %r10, %r2, 6;       // nb = cols / 64
    mul.lo.u32 %r11, %r10, 36;  // row_bytes = nb * 36
    mul.wide.u32 %rd9, %r7, %r11;
    add.u64 %rd10, %rd1, %rd9;  // g_row_ptr
    add.u32 %r12, %r7, %r1;     // row + ff
    mul.wide.u32 %rd11, %r12, %r11;
    add.u64 %rd12, %rd1, %rd11; // u_row_ptr

    shr.u32 %r13, %r4, 3;       // sb = lane >> 3 (0..3)
    and.b32 %r14, %r4, 7;       // j  = lane & 7  (0..7)
    add.u32 %r15, %r4, 4;       // q_off = 4 + lane
    shl.b32 %r16, %r13, 4;      // sb * 16
    add.u32 %r16, %r16, %r14;   // lo_idx = sb*16 + j
    shl.b32 %r17, %r16, 2;      // x_lo_off bytes
    add.u32 %r18, %r17, 32;     // x_hi_off bytes (+8 floats)
    cvt.u64.u32 %rd13, %r13;    // sb64
    cvt.u64.u32 %rd14, %r15;    // q_off64
    cvt.u64.u32 %rd15, %r17;    // x_lo_off64
    cvt.u64.u32 %rd16, %r18;    // x_hi_off64

    mov.f32 %f1, 0f00000000;    // acc_g
    mov.f32 %f2, 0f00000000;    // acc_u
    mov.u32 %r19, 0;            // b = 0
MGSN_LOOP:
    setp.ge.u32 %p2, %r19, %r10;
    @%p2 bra MGSN_RED;

    // Load x_lo & x_hi once for both gate & up
    mul.wide.u32 %rd17, %r19, 256;
    add.u64 %rd18, %rd4, %rd17;
    add.u64 %rd19, %rd18, %rd15;
    ld.global.f32 %f3, [%rd19]; // x_lo
    add.u64 %rd19, %rd18, %rd16;
    ld.global.f32 %f4, [%rd19]; // x_hi

    mul.wide.u32 %rd17, %r19, 36;

    // ---- Gate block ----
    add.u64 %rd18, %rd10, %rd17;
    add.u64 %rd19, %rd18, %rd13;
    ld.global.u8 %r20, [%rd19]; // sc_u8
    shr.u32 %r21, %r20, 3;      // exp
    and.b32 %r22, %r20, 7;      // mant
    setp.eq.u32 %p3, %r21, 0;
    @%p3 cvt.rn.f32.u32 %f5, %r22;
    @%p3 mul.f32 %f5, %f5, 0f3a800000; // 1/1024
    @!%p3 add.u32 %r23, %r21, 119;
    @!%p3 shl.b32 %r23, %r23, 23;
    @!%p3 shl.b32 %r24, %r22, 20;
    @!%p3 or.b32 %r23, %r23, %r24;
    @!%p3 mov.b32 %f5, %r23;     // ue4m3_half

    add.u64 %rd19, %rd18, %rd14;
    ld.global.u8 %r25, [%rd19]; // packed byte
    and.b32 %r26, %r25, 7;
    shl.b32 %r26, %r26, 2;
    shr.u32 %r27, 0xc8643210, %r26;
    and.b32 %r27, %r27, 15;
    cvt.rn.f32.u32 %f6, %r27;
    and.b32 %r28, %r25, 8;
    setp.ne.u32 %p4, %r28, 0;
    @%p4 neg.f32 %f6, %f6;

    shr.u32 %r29, %r25, 4;
    and.b32 %r26, %r29, 7;
    shl.b32 %r26, %r26, 2;
    shr.u32 %r27, 0xc8643210, %r26;
    and.b32 %r27, %r27, 15;
    cvt.rn.f32.u32 %f7, %r27;
    and.b32 %r28, %r29, 8;
    setp.ne.u32 %p4, %r28, 0;
    @%p4 neg.f32 %f7, %f7;

    mul.f32 %f8, %f6, %f3;
    fma.rn.f32 %f8, %f7, %f4, %f8;
    fma.rn.f32 %f1, %f8, %f5, %f1;

    // ---- Up block ----
    add.u64 %rd18, %rd12, %rd17;
    add.u64 %rd19, %rd18, %rd13;
    ld.global.u8 %r20, [%rd19];
    shr.u32 %r21, %r20, 3;
    and.b32 %r22, %r20, 7;
    setp.eq.u32 %p3, %r21, 0;
    @%p3 cvt.rn.f32.u32 %f5, %r22;
    @%p3 mul.f32 %f5, %f5, 0f3a800000;
    @!%p3 add.u32 %r23, %r21, 119;
    @!%p3 shl.b32 %r23, %r23, 23;
    @!%p3 shl.b32 %r24, %r22, 20;
    @!%p3 or.b32 %r23, %r23, %r24;
    @!%p3 mov.b32 %f5, %r23;

    add.u64 %rd19, %rd18, %rd14;
    ld.global.u8 %r25, [%rd19];
    and.b32 %r26, %r25, 7;
    shl.b32 %r26, %r26, 2;
    shr.u32 %r27, 0xc8643210, %r26;
    and.b32 %r27, %r27, 15;
    cvt.rn.f32.u32 %f6, %r27;
    and.b32 %r28, %r25, 8;
    setp.ne.u32 %p4, %r28, 0;
    @%p4 neg.f32 %f6, %f6;

    shr.u32 %r29, %r25, 4;
    and.b32 %r26, %r29, 7;
    shl.b32 %r26, %r26, 2;
    shr.u32 %r27, 0xc8643210, %r26;
    and.b32 %r27, %r27, 15;
    cvt.rn.f32.u32 %f7, %r27;
    and.b32 %r28, %r29, 8;
    setp.ne.u32 %p4, %r28, 0;
    @%p4 neg.f32 %f7, %f7;

    mul.f32 %f8, %f6, %f3;
    fma.rn.f32 %f8, %f7, %f4, %f8;
    fma.rn.f32 %f2, %f8, %f5, %f2;

    add.u32 %r19, %r19, 1;
    bra MGSN_LOOP;

MGSN_RED:
    shfl.sync.bfly.b32 %f9, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f9;

    shfl.sync.bfly.b32 %f9, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2,  8, 31, 0xffffffff; add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2,  4, 31, 0xffffffff; add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2,  2, 31, 0xffffffff; add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2,  1, 31, 0xffffffff; add.f32 %f2, %f2, %f9;

    setp.ne.u32 %p5, %r4, 0;
    @%p5 bra MGSN_RET;

    // Multiply by per-expert gu_scale
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd7, %rd3, %rd7;
    ld.global.f32 %f10, [%rd7];
    mul.f32 %f1, %f1, %f10;     // gv
    mul.f32 %f2, %f2, %f10;     // uv

    // SiTU: act = beta * tanh(gv * inv_beta) * sigmoid(gv)
    ld.param.f32 %f11, [p_beta];
    ld.param.f32 %f12, [p_inv_beta];
    ld.param.f32 %f13, [p_lb];
    ld.param.f32 %f14, [p_inv_lb];

    mul.f32 %f15, %f1, %f12;
    min.f32 %f15, %f15, 0f41200000; // +10.0
    max.f32 %f15, %f15, 0fc1200000; // -10.0
    mul.f32 %f15, %f15, 0fc038aa3b; // -2 * log2(e)
    ex2.approx.f32 %f16, %f15;      // exp(-2*z)
    sub.f32 %f17, 0f3f800000, %f16;
    add.f32 %f18, 0f3f800000, %f16;
    div.approx.f32 %f17, %f17, %f18; // tanh(gv * inv_beta)

    min.f32 %f19, %f1, 0f41a00000;  // +20.0
    max.f32 %f19, %f19, 0fc1a00000; // -20.0
    mul.f32 %f19, %f19, 0fbfb8aa3b; // -log2(e)
    ex2.approx.f32 %f19, %f19;
    add.f32 %f19, 0f3f800000, %f19;
    rcp.approx.f32 %f19, %f19;      // sigmoid(gv)

    mul.f32 %f17, %f17, %f11;
    mul.f32 %f17, %f17, %f19;       // act

    setp.gt.f32 %p5, %f13, 0f00000000;
    @!%p5 bra MGSN_NOLB;
    mul.f32 %f20, %f2, %f14;
    min.f32 %f20, %f20, 0f41200000;
    max.f32 %f20, %f20, 0fc1200000;
    mul.f32 %f20, %f20, 0fc038aa3b;
    ex2.approx.f32 %f21, %f20;
    sub.f32 %f20, 0f3f800000, %f21;
    add.f32 %f21, 0f3f800000, %f21;
    div.approx.f32 %f20, %f20, %f21;
    mul.f32 %f2, %f20, %f13;
MGSN_NOLB:
    mul.f32 %f17, %f17, %f2;

    mul.wide.u32 %rd17, %r8, %r1;
    cvt.u64.u32 %rd18, %r7;
    add.u64 %rd17, %rd17, %rd18;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd5, %rd17;
    st.global.f32 [%rd17], %f17;
MGSN_RET:
    ret;
}

// ---- 27. NVFP4 (dtype 40) Down Indexed MoE (32-lane coalesced E2M1 + UE4M3 + scale) ----
.visible .entry moe_down_nvfp4(
    .param .u64 p_wd, .param .u64 p_ids, .param .u64 p_sc,
    .param .u64 p_mid, .param .u64 p_out,
    .param .u32 p_rows, .param .u32 p_cols, .param .u64 p_stride
) {
    .reg .pred %p<5>;
    .reg .u32 %r<30>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [p_wd];
    ld.param.u64 %rd2, [p_ids];
    ld.param.u64 %rd3, [p_sc];
    ld.param.u64 %rd4, [p_mid];
    ld.param.u64 %rd5, [p_out];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.u64 %rd6, [p_stride];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra MDN_RET;

    mov.u32 %r8, %ctaid.y;
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd7, %rd2, %rd7;
    ld.global.u32 %r9, [%rd7];
    cvt.u64.u32 %rd8, %r9;
    mul.lo.u64 %rd8, %rd8, %rd6;
    add.u64 %rd1, %rd1, %rd8;

    shr.u32 %r10, %r2, 6;
    mul.lo.u32 %r11, %r10, 36;
    mul.wide.u32 %rd9, %r7, %r11;
    add.u64 %rd10, %rd1, %rd9;

    // mid_k base = p_mid + k * cols * 4
    mul.wide.u32 %rd11, %r8, %r2;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd4, %rd4, %rd11;

    shr.u32 %r13, %r4, 3;
    and.b32 %r14, %r4, 7;
    add.u32 %r15, %r4, 4;
    shl.b32 %r16, %r13, 4;
    add.u32 %r16, %r16, %r14;
    shl.b32 %r17, %r16, 2;
    add.u32 %r18, %r17, 32;
    cvt.u64.u32 %rd13, %r13;
    cvt.u64.u32 %rd14, %r15;
    cvt.u64.u32 %rd15, %r17;
    cvt.u64.u32 %rd16, %r18;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r19, 0;
MDN_LOOP:
    setp.ge.u32 %p2, %r19, %r10;
    @%p2 bra MDN_RED;

    mul.wide.u32 %rd17, %r19, 256;
    add.u64 %rd18, %rd4, %rd17;
    add.u64 %rd19, %rd18, %rd15;
    ld.global.f32 %f3, [%rd19];
    add.u64 %rd19, %rd18, %rd16;
    ld.global.f32 %f4, [%rd19];

    mul.wide.u32 %rd17, %r19, 36;
    add.u64 %rd18, %rd10, %rd17;
    add.u64 %rd19, %rd18, %rd13;
    ld.global.u8 %r20, [%rd19];
    shr.u32 %r21, %r20, 3;
    and.b32 %r22, %r20, 7;
    setp.eq.u32 %p3, %r21, 0;
    @%p3 cvt.rn.f32.u32 %f5, %r22;
    @%p3 mul.f32 %f5, %f5, 0f3a800000;
    @!%p3 add.u32 %r23, %r21, 119;
    @!%p3 shl.b32 %r23, %r23, 23;
    @!%p3 shl.b32 %r24, %r22, 20;
    @!%p3 or.b32 %r23, %r23, %r24;
    @!%p3 mov.b32 %f5, %r23;

    add.u64 %rd19, %rd18, %rd14;
    ld.global.u8 %r25, [%rd19];
    and.b32 %r26, %r25, 7;
    shl.b32 %r26, %r26, 2;
    shr.u32 %r27, 0xc8643210, %r26;
    and.b32 %r27, %r27, 15;
    cvt.rn.f32.u32 %f6, %r27;
    and.b32 %r28, %r25, 8;
    setp.ne.u32 %p4, %r28, 0;
    @%p4 neg.f32 %f6, %f6;

    shr.u32 %r29, %r25, 4;
    and.b32 %r26, %r29, 7;
    shl.b32 %r26, %r26, 2;
    shr.u32 %r27, 0xc8643210, %r26;
    and.b32 %r27, %r27, 15;
    cvt.rn.f32.u32 %f7, %r27;
    and.b32 %r28, %r29, 8;
    setp.ne.u32 %p4, %r28, 0;
    @%p4 neg.f32 %f7, %f7;

    mul.f32 %f8, %f6, %f3;
    fma.rn.f32 %f8, %f7, %f4, %f8;
    fma.rn.f32 %f1, %f8, %f5, %f1;

    add.u32 %r19, %r19, 1;
    bra MDN_LOOP;

MDN_RED:
    shfl.sync.bfly.b32 %f9, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f9;

    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra MDN_RET;

    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd7, %rd3, %rd7;
    ld.global.f32 %f10, [%rd7];
    mul.f32 %f1, %f1, %f10;

    mul.wide.u32 %rd17, %r8, %r1;
    cvt.u64.u32 %rd18, %r7;
    add.u64 %rd17, %rd17, %rd18;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd5, %rd17;
    st.global.f32 [%rd17], %f1;
MDN_RET:
    ret;
}

// ---- 28. Fused Q8_0 (dtype 8) Gate+Up+SiTU Indexed MoE ----
.visible .entry moe_gu_situ_q8_0(
    .param .u64 p_wgu, .param .u64 p_ids,
    .param .u64 p_x, .param .u64 p_mid,
    .param .u32 p_ff, .param .u32 p_cols, .param .u64 p_stride,
    .param .f32 p_beta, .param .f32 p_inv_beta, .param .f32 p_lb, .param .f32 p_inv_lb
) {
    .reg .pred %p<4>;
    .reg .b16 %h<3>;
    .reg .s32 %s<3>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [p_wgu];
    ld.param.u64 %rd2, [p_ids];
    ld.param.u64 %rd3, [p_x];
    ld.param.u64 %rd4, [p_mid];
    ld.param.u32 %r1, [p_ff];
    ld.param.u32 %r2, [p_cols];
    ld.param.u64 %rd5, [p_stride];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra MGS8_RET;

    mov.u32 %r8, %ctaid.y;
    mul.wide.u32 %rd6, %r8, 4;
    add.u64 %rd6, %rd2, %rd6;
    ld.global.u32 %r9, [%rd6];
    cvt.u64.u32 %rd7, %r9;
    mul.lo.u64 %rd7, %rd7, %rd5;
    add.u64 %rd1, %rd1, %rd7;

    shr.u32 %r10, %r2, 5;       // nb = cols / 32
    mul.lo.u32 %r11, %r10, 34;  // row_bytes
    mul.wide.u32 %rd8, %r7, %r11;
    add.u64 %rd9, %rd1, %rd8;   // g_row
    add.u32 %r12, %r7, %r1;
    mul.wide.u32 %rd10, %r12, %r11;
    add.u64 %rd11, %rd1, %rd10; // u_row

    add.u32 %r13, %r4, 2;
    cvt.u64.u32 %rd12, %r13;
    mul.wide.u32 %rd13, %r4, 4;

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r14, 0;
MGS8_LOOP:
    setp.ge.u32 %p2, %r14, %r10;
    @%p2 bra MGS8_RED;
    mul.wide.u32 %rd14, %r14, 128;
    add.u64 %rd14, %rd14, %rd13;
    add.u64 %rd14, %rd3, %rd14;
    ld.global.f32 %f3, [%rd14]; // x

    mul.wide.u32 %rd15, %r14, 34;
    add.u64 %rd16, %rd9, %rd15;
    ld.global.b16 %h1, [%rd16];
    cvt.f32.f16 %f4, %h1;
    add.u64 %rd17, %rd16, %rd12;
    ld.global.s8 %s1, [%rd17];
    cvt.rn.f32.s32 %f5, %s1;
    mul.f32 %f5, %f5, %f4;
    fma.rn.f32 %f1, %f5, %f3, %f1;

    add.u64 %rd16, %rd11, %rd15;
    ld.global.b16 %h2, [%rd16];
    cvt.f32.f16 %f6, %h2;
    add.u64 %rd17, %rd16, %rd12;
    ld.global.s8 %s2, [%rd17];
    cvt.rn.f32.s32 %f7, %s2;
    mul.f32 %f7, %f7, %f6;
    fma.rn.f32 %f2, %f7, %f3, %f2;

    add.u32 %r14, %r14, 1;
    bra MGS8_LOOP;

MGS8_RED:
    shfl.sync.bfly.b32 %f9, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f9;

    shfl.sync.bfly.b32 %f9, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2,  8, 31, 0xffffffff; add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2,  4, 31, 0xffffffff; add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2,  2, 31, 0xffffffff; add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2,  1, 31, 0xffffffff; add.f32 %f2, %f2, %f9;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra MGS8_RET;

    ld.param.f32 %f11, [p_beta];
    ld.param.f32 %f12, [p_inv_beta];
    ld.param.f32 %f13, [p_lb];
    ld.param.f32 %f14, [p_inv_lb];

    mul.f32 %f15, %f1, %f12;
    min.f32 %f15, %f15, 0f41200000;
    max.f32 %f15, %f15, 0fc1200000;
    mul.f32 %f15, %f15, 0fc038aa3b;
    ex2.approx.f32 %f16, %f15;
    sub.f32 %f17, 0f3f800000, %f16;
    add.f32 %f18, 0f3f800000, %f16;
    div.approx.f32 %f17, %f17, %f18;

    min.f32 %f19, %f1, 0f41a00000;
    max.f32 %f19, %f19, 0fc1a00000;
    mul.f32 %f19, %f19, 0fbfb8aa3b;
    ex2.approx.f32 %f19, %f19;
    add.f32 %f19, 0f3f800000, %f19;
    rcp.approx.f32 %f19, %f19;

    mul.f32 %f17, %f17, %f11;
    mul.f32 %f17, %f17, %f19;

    setp.gt.f32 %p3, %f13, 0f00000000;
    @!%p3 bra MGS8_NOLB;
    mul.f32 %f20, %f2, %f14;
    min.f32 %f20, %f20, 0f41200000;
    max.f32 %f20, %f20, 0fc1200000;
    mul.f32 %f20, %f20, 0fc038aa3b;
    ex2.approx.f32 %f21, %f20;
    sub.f32 %f20, 0f3f800000, %f21;
    add.f32 %f21, 0f3f800000, %f21;
    div.approx.f32 %f20, %f20, %f21;
    mul.f32 %f2, %f20, %f13;
MGS8_NOLB:
    mul.f32 %f17, %f17, %f2;

    mul.wide.u32 %rd14, %r8, %r1;
    cvt.u64.u32 %rd15, %r7;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd4, %rd14;
    st.global.f32 [%rd14], %f17;
MGS8_RET:
    ret;
}

// ---- 34. PTX 7.0 dp4a Q8_0 x Q8_1 GEMV (4 blocks / warp / iter, alignment-safe u16+dp4a) ----
// grid.x = ceil(rows / 4), grid.y = n_tok, block.x = 128
.visible .entry gemv_q8_0_dp4a(
    .param .u64 p_w, .param .u64 p_q8, .param .u64 p_y,
    .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .s32 %s<5>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_q8];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra Q8D_RET;

    mov.u32 %r8, %ctaid.y;
    shr.u32 %r9, %r2, 5;
    mul.lo.u32 %r10, %r9, 34;
    mul.wide.u32 %rd4, %r7, %r10;
    add.u64 %rd5, %rd1, %rd4;

    mul.lo.u32 %r11, %r8, %r9;
    mul.wide.u32 %rd6, %r11, 40;
    add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r12, %r4, 3;
    and.b32 %r13, %r4, 7;
    shl.b32 %r14, %r13, 2;
    add.u32 %r15, %r14, 2;
    cvt.u64.u32 %rd12, %r14;
    cvt.u64.u32 %rd13, %r15;

    mov.f32 %f1, 0f00000000;
    mov.s32 %s3, 0;
    mov.u32 %r16, %r12;
Q8D_LOOP:
    setp.ge.u32 %p2, %r16, %r9;
    @%p2 bra Q8D_RED;

    mul.wide.u32 %rd8, %r16, 34;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9];
    cvt.f32.f16 %f2, %h1;

    add.u64 %rd10, %rd9, %rd13;
    ld.global.u16 %r17, [%rd10];
    ld.global.u16 %r18, [%rd10+2];
    shl.b32 %r18, %r18, 16;
    or.b32 %r17, %r17, %r18;

    mul.wide.u32 %rd8, %r16, 40;
    add.u64 %rd11, %rd7, %rd8;
    ld.global.f32 %f3, [%rd11+32];
    add.u64 %rd10, %rd11, %rd12;
    ld.global.u32 %r19, [%rd10];

    mov.b32 %s1, %r17;
    mov.b32 %s2, %r19;
    dp4a.s32.s32 %s4, %s1, %s2, %s3;
    cvt.rn.f32.s32 %f4, %s4;
    mul.f32 %f5, %f2, %f3;
    fma.rn.f32 %f1, %f4, %f5, %f1;

    add.u32 %r16, %r16, 4;
    bra Q8D_LOOP;

Q8D_RED:
    shfl.sync.bfly.b32 %f6, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f6;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra Q8D_RET;
    mul.wide.u32 %rd14, %r8, %r1;
    cvt.u64.u32 %rd15, %r7;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd3, %rd14;
    st.global.f32 [%rd14], %f1;
Q8D_RET:
    ret;
}

// ---- 35. Scale + Optional Tanh Softcap in-place: x[i] *= scale; if cap > 0: x[i] = cap * tanh(x[i] / cap) ----
.visible .entry scale_softcap_f32(
    .param .u64 p_x, .param .u32 p_n, .param .f32 p_scale, .param .f32 p_cap
) {
    .reg .pred %p<3>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<4>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [p_x];
    ld.param.u32 %r1, [p_n];
    ld.param.f32 %f1, [p_scale];
    ld.param.f32 %f2, [p_cap];

    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ntid.x; mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra SCSC_RET;

    mul.wide.u32 %rd2, %r2, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f3, [%rd3];
    mul.f32 %f3, %f3, %f1;
    setp.gt.f32 %p2, %f2, 0f00000000;
    @!%p2 bra SCSC_ST;
    abs.f32 %f7, %f3;
    setp.gtu.f32 %p2, %f7, 0f7f7fffff;
    @%p2 bra SCSC_ST;
    div.approx.f32 %f4, %f3, %f2;
    min.f32 %f4, %f4, 0f41a00000;
    max.f32 %f4, %f4, 0fc1a00000;
    mul.f32 %f4, %f4, 0fc038aa3b;
    ex2.approx.f32 %f5, %f4;
    sub.f32 %f6, 0f3f800000, %f5;
    add.f32 %f7, 0f3f800000, %f5;
    div.approx.f32 %f3, %f6, %f7;
    mul.f32 %f3, %f3, %f2;
SCSC_ST:
    st.global.f32 [%rd3], %f3;
SCSC_RET:
    ret;
}

// ---- 36. Tanh-Softcapped ReLU^2 in-place (for NemoChonk / Nemotron-H DenseNoGate) ----
.visible .entry relu2_clamp_f32(
    .param .u64 p_x, .param .u32 p_n, .param .f32 p_clamp
) {
    .reg .pred %p<4>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<4>;
    .reg .f32 %f<7>;

    ld.param.u64 %rd1, [p_x];
    ld.param.u32 %r1, [p_n];
    ld.param.f32 %f2, [p_clamp];

    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ntid.x; mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra R2CL_RET;

    mul.wide.u32 %rd2, %r2, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];
    setp.gt.f32 %p2, %f1, 0f00000000;
    @!%p2 mov.f32 %f1, 0f00000000;
    @!%p2 bra R2CL_ST;
    setp.gt.f32 %p3, %f2, 0f00000000;
    @!%p3 bra R2CL_SQ;
    div.approx.f32 %f3, %f1, %f2;
    min.f32 %f3, %f3, 0f41a00000;
    mul.f32 %f3, %f3, 0fc038aa3b;
    ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3f800000, %f4;
    add.f32 %f6, 0f3f800000, %f4;
    div.approx.f32 %f1, %f5, %f6;
    mul.f32 %f1, %f1, %f2;
R2CL_SQ:
    mul.f32 %f1, %f1, %f1;
R2CL_ST:
    st.global.f32 [%rd3], %f1;
R2CL_RET:
    ret;
}

// ---- 37. PTX 7.0 dp4a Q5_K x Q8_1 GEMV (256 el / 176B superblock, 2x dp4a/lane!) ----
.visible .entry gemv_q5_k_dp4a(
    .param .u64 p_w, .param .u64 p_q8, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<5>;
    .reg .b16 %h<3>;
    .reg .u32 %r<36>;
    .reg .s32 %s<8>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_q8];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra Q5KD_RET;

    mov.u32 %r8, %ctaid.y;
    shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 176;
    mul.wide.u32 %rd4, %r7, %r10;
    add.u64 %rd4, %rd1, %rd4;

    mul.lo.u32 %r11, %r9, 320;
    mul.wide.u32 %rd5, %r8, %r11;
    add.u64 %rd5, %rd2, %rd5;

    shr.u32 %r12, %r4, 3;
    and.b32 %r13, %r4, 7;
    shl.b32 %r14, %r13, 2;
    cvt.u64.u32 %rd13, %r14;
    shl.b32 %r15, %r4, 2;
    cvt.u64.u32 %rd14, %r15;
    mul.wide.u32 %rd15, %r12, 80;
    shl.b32 %r34, %r12, 1;

    mov.f32 %f1, 0f00000000;
    mov.s32 %s5, 0;
    mov.u32 %r16, 0;
Q5KD_BLK:
    setp.ge.u32 %p2, %r16, %r9;
    @%p2 bra Q5KD_RED;
    mul.wide.u32 %rd6, %r16, 176;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.b16 %h1, [%rd7];
    ld.global.b16 %h2, [%rd7+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
    ld.global.u32 %r17, [%rd7+4];
    ld.global.u32 %r18, [%rd7+8];
    ld.global.u32 %r19, [%rd7+12];

    setp.lt.u32 %p3, %r12, 2;
    @%p3 bra Q5KD_SC_LO;
    sub.u32 %r20, %r12, 2;
    shl.b32 %r21, %r20, 4;
    shr.u32 %r22, %r19, %r21;
    shr.u32 %r27, %r17, %r21;
    shr.u32 %r28, %r18, %r21;
    and.b32 %r23, %r22, 15;
    shr.u32 %r29, %r27, 6; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4; or.b32 %r23, %r23, %r29;
    shr.u32 %r24, %r22, 4; and.b32 %r24, %r24, 15;
    shr.u32 %r30, %r28, 6; and.b32 %r30, %r30, 3; shl.b32 %r30, %r30, 4; or.b32 %r24, %r24, %r30;
    shr.u32 %r22, %r22, 8; shr.u32 %r27, %r27, 8; shr.u32 %r28, %r28, 8;
    and.b32 %r25, %r22, 15;
    shr.u32 %r29, %r27, 6; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4; or.b32 %r25, %r25, %r29;
    shr.u32 %r26, %r22, 4; and.b32 %r26, %r26, 15;
    shr.u32 %r30, %r28, 6; and.b32 %r30, %r30, 3; shl.b32 %r30, %r30, 4; or.b32 %r26, %r26, %r30;
    bra Q5KD_SC_OK;
Q5KD_SC_LO:
    shl.b32 %r21, %r12, 4;
    shr.u32 %r27, %r17, %r21;
    shr.u32 %r28, %r18, %r21;
    and.b32 %r23, %r27, 63;
    and.b32 %r24, %r28, 63;
    shr.u32 %r27, %r27, 8;
    shr.u32 %r28, %r28, 8;
    and.b32 %r25, %r27, 63;
    and.b32 %r26, %r28, 63;
Q5KD_SC_OK:
    add.u64 %rd8, %rd7, 16;
    add.u64 %rd8, %rd8, %rd13;
    ld.global.u32 %r31, [%rd8];
    shr.u32 %r32, %r31, %r34;
    and.b32 %r31, %r32, 0x01010101;
    shl.b32 %r31, %r31, 4;
    shr.u32 %r32, %r32, 1;
    and.b32 %r32, %r32, 0x01010101;
    shl.b32 %r32, %r32, 4;

    add.u64 %rd8, %rd7, 48;
    add.u64 %rd8, %rd8, %rd14;
    ld.global.u32 %r20, [%rd8];
    and.b32 %r21, %r20, 0x0f0f0f0f;
    or.b32  %r21, %r21, %r31;
    shr.u32 %r22, %r20, 4;
    and.b32 %r22, %r22, 0x0f0f0f0f;
    or.b32  %r22, %r22, %r32;

    mul.wide.u32 %rd9, %r16, 320;
    add.u64 %rd9, %rd5, %rd9;
    add.u64 %rd9, %rd9, %rd15;
    add.u64 %rd10, %rd9, 40;
    add.u64 %rd11, %rd9, %rd13;
    add.u64 %rd12, %rd10, %rd13;
    ld.global.u32 %r27, [%rd11];
    ld.global.u32 %r28, [%rd12];
    mov.b32 %s1, %r27;
    mov.b32 %s2, %r28;
    dp4a.u32.s32 %s3, %r21, %s1, %s5;
    dp4a.u32.s32 %s4, %r22, %s2, %s5;

    ld.global.f32 %f4, [%rd9+32];
    ld.global.f32 %f5, [%rd10+32];
    cvt.rn.f32.u32 %f6, %r23; mul.f32 %f6, %f6, %f2; mul.f32 %f6, %f6, %f4;
    cvt.rn.f32.u32 %f7, %r25; mul.f32 %f7, %f7, %f2; mul.f32 %f7, %f7, %f5;
    cvt.rn.f32.s32 %f8, %s3;
    cvt.rn.f32.s32 %f9, %s4;
    fma.rn.f32 %f1, %f6, %f8, %f1;
    fma.rn.f32 %f1, %f7, %f9, %f1;

    setp.eq.u32 %p4, %r13, 0;
    @!%p4 bra Q5KD_NEXT;
    ld.global.f32 %f10, [%rd9+36];
    ld.global.f32 %f11, [%rd10+36];
    cvt.rn.f32.u32 %f12, %r24; mul.f32 %f12, %f12, %f10;
    cvt.rn.f32.u32 %f13, %r26; fma.rn.f32 %f12, %f13, %f11, %f12;
    mul.f32 %f12, %f12, %f3;
    sub.f32 %f1, %f1, %f12;
Q5KD_NEXT:
    add.u32 %r16, %r16, 1;
    bra Q5KD_BLK;

Q5KD_RED:
    shfl.sync.bfly.b32 %f14, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra Q5KD_RET;
    mul.wide.u32 %rd6, %r8, %r1;
    cvt.u64.u32 %rd7, %r7;
    add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd3, %rd6;
    st.global.f32 [%rd6], %f1;
Q5KD_RET:
    ret;
}

// ---- 38. Indirect GPU-Indexed dp4a Q5_K Fused Gate+Up+SiLU*Up (for MiniCPM5-15B-Q5_K_M!) ----
.visible .entry moe_gu_silu_idx_q5_k_dp4a(
    .param .u64 p_gbase, .param .u64 p_ubase, .param .u64 p_ids, .param .u64 p_q8, .param .u64 p_mid,
    .param .u32 p_rows, .param .u32 p_cols, .param .u64 p_gstride, .param .u64 p_ustride
) {
    .reg .pred %p<6>;
    .reg .b16 %h<5>;
    .reg .u32 %r<38>;
    .reg .s32 %s<8>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [p_gbase];
    ld.param.u64 %rd2, [p_ubase];
    ld.param.u64 %rd3, [p_ids];
    ld.param.u64 %rd4, [p_q8];
    ld.param.u64 %rd5, [p_mid];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.u64 %rd18, [p_gstride];
    ld.param.u64 %rd19, [p_ustride];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra MGUI5_RET;

    mov.u32 %r8, %ctaid.y;
    mul.wide.u32 %rd6, %r8, 4;
    add.u64 %rd6, %rd3, %rd6;
    ld.global.u32 %r31, [%rd6];
    cvt.u64.u32 %rd20, %r31;
    mul.lo.u64 %rd6, %rd20, %rd18;
    add.u64 %rd1, %rd1, %rd6;
    mul.lo.u64 %rd6, %rd20, %rd19;
    add.u64 %rd2, %rd2, %rd6;

    shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 176;
    mul.wide.u32 %rd6, %r7, %r10;
    add.u64 %rd1, %rd1, %rd6;
    add.u64 %rd2, %rd2, %rd6;

    shr.u32 %r12, %r4, 3;
    and.b32 %r13, %r4, 7;
    shl.b32 %r14, %r13, 2; cvt.u64.u32 %rd13, %r14;
    shl.b32 %r15, %r4, 2;  cvt.u64.u32 %rd14, %r15;
    mul.wide.u32 %rd15, %r12, 80;
    shl.b32 %r35, %r12, 1;

    mov.f32 %f1, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.s32 %s5, 0;
    setp.eq.u32 %p4, %r13, 0;

    mov.u32 %r16, 0;
MGUI5_BLK:
    setp.ge.u32 %p2, %r16, %r9;
    @%p2 bra MGUI5_RED;

    mul.wide.u32 %rd9, %r16, 320;
    add.u64 %rd9, %rd4, %rd9;
    add.u64 %rd9, %rd9, %rd15;
    add.u64 %rd10, %rd9, 40;
    add.u64 %rd11, %rd9, %rd13; ld.global.u32 %r27, [%rd11]; mov.b32 %s1, %r27;
    add.u64 %rd12, %rd10, %rd13; ld.global.u32 %r28, [%rd12]; mov.b32 %s2, %r28;
    ld.global.f32 %f4, [%rd9+32];
    ld.global.f32 %f5, [%rd10+32];
    @%p4 ld.global.f32 %f10, [%rd9+36];
    @%p4 ld.global.f32 %f11, [%rd10+36];

    mul.wide.u32 %rd6, %r16, 176;
    mov.u32 %r32, 0;
MGUI5_PASS:
    setp.ge.u32 %p5, %r32, 2;
    @%p5 bra MGUI5_NEXT;
    setp.eq.u32 %p3, %r32, 0;
    selp.u64 %rd7, %rd1, %rd2, %p3;
    add.u64 %rd7, %rd7, %rd6;
    ld.global.b16 %h1, [%rd7];
    ld.global.b16 %h2, [%rd7+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
    ld.global.u32 %r17, [%rd7+4];
    ld.global.u32 %r18, [%rd7+8];
    ld.global.u32 %r19, [%rd7+12];

    setp.lt.u32 %p3, %r12, 2;
    @%p3 bra MGUI5_SC_LO;
    sub.u32 %r20, %r12, 2;
    shl.b32 %r21, %r20, 4;
    shr.u32 %r22, %r19, %r21;
    shr.u32 %r27, %r17, %r21;
    shr.u32 %r28, %r18, %r21;
    and.b32 %r23, %r22, 15;
    shr.u32 %r29, %r27, 6; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4; or.b32 %r23, %r23, %r29;
    shr.u32 %r24, %r22, 4; and.b32 %r24, %r24, 15;
    shr.u32 %r30, %r28, 6; and.b32 %r30, %r30, 3; shl.b32 %r30, %r30, 4; or.b32 %r24, %r24, %r30;
    shr.u32 %r22, %r22, 8; shr.u32 %r27, %r27, 8; shr.u32 %r28, %r28, 8;
    and.b32 %r25, %r22, 15;
    shr.u32 %r29, %r27, 6; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4; or.b32 %r25, %r25, %r29;
    shr.u32 %r26, %r22, 4; and.b32 %r26, %r26, 15;
    shr.u32 %r30, %r28, 6; and.b32 %r30, %r30, 3; shl.b32 %r30, %r30, 4; or.b32 %r26, %r26, %r30;
    bra MGUI5_SC_OK;
MGUI5_SC_LO:
    shl.b32 %r21, %r12, 4;
    shr.u32 %r27, %r17, %r21;
    shr.u32 %r28, %r18, %r21;
    and.b32 %r23, %r27, 63;
    and.b32 %r24, %r28, 63;
    shr.u32 %r27, %r27, 8;
    shr.u32 %r28, %r28, 8;
    and.b32 %r25, %r27, 63;
    and.b32 %r26, %r28, 63;
MGUI5_SC_OK:
    add.u64 %rd8, %rd7, 16;
    add.u64 %rd8, %rd8, %rd13;
    ld.global.u32 %r33, [%rd8];
    shr.u32 %r34, %r33, %r35;
    and.b32 %r33, %r34, 0x01010101;
    shl.b32 %r33, %r33, 4;
    shr.u32 %r34, %r34, 1;
    and.b32 %r34, %r34, 0x01010101;
    shl.b32 %r34, %r34, 4;

    add.u64 %rd8, %rd7, 48;
    add.u64 %rd8, %rd8, %rd14;
    ld.global.u32 %r20, [%rd8];
    and.b32 %r21, %r20, 0x0f0f0f0f;
    or.b32  %r21, %r21, %r33;
    shr.u32 %r22, %r20, 4;
    and.b32 %r22, %r22, 0x0f0f0f0f;
    or.b32  %r22, %r22, %r34;

    dp4a.u32.s32 %s3, %r21, %s1, %s5;
    dp4a.u32.s32 %s4, %r22, %s2, %s5;
    cvt.rn.f32.u32 %f6, %r23; mul.f32 %f6, %f6, %f2; mul.f32 %f6, %f6, %f4;
    cvt.rn.f32.u32 %f7, %r25; mul.f32 %f7, %f7, %f2; mul.f32 %f7, %f7, %f5;
    cvt.rn.f32.s32 %f8, %s3;
    cvt.rn.f32.s32 %f9, %s4;
    mul.f32 %f17, %f6, %f8;
    fma.rn.f32 %f17, %f7, %f9, %f17;
    @!%p4 bra MGUI5_ADD;
    cvt.rn.f32.u32 %f12, %r24; mul.f32 %f12, %f12, %f10;
    cvt.rn.f32.u32 %f13, %r26; fma.rn.f32 %f12, %f13, %f11, %f12;
    mul.f32 %f12, %f12, %f3;
    sub.f32 %f17, %f17, %f12;
MGUI5_ADD:
    setp.eq.u32 %p3, %r32, 0;
    @%p3 add.f32 %f1, %f1, %f17;
    @!%p3 add.f32 %f16, %f16, %f17;
    add.u32 %r32, %r32, 1;
    bra MGUI5_PASS;
MGUI5_NEXT:
    add.u32 %r16, %r16, 1;
    bra MGUI5_BLK;

MGUI5_RED:
    shfl.sync.bfly.b32 %f14, %f1,  16, 31, 0xffffffff; add.f32 %f1,  %f1,  %f14;
    shfl.sync.bfly.b32 %f14, %f1,   8, 31, 0xffffffff; add.f32 %f1,  %f1,  %f14;
    shfl.sync.bfly.b32 %f14, %f1,   4, 31, 0xffffffff; add.f32 %f1,  %f1,  %f14;
    shfl.sync.bfly.b32 %f14, %f1,   2, 31, 0xffffffff; add.f32 %f1,  %f1,  %f14;
    shfl.sync.bfly.b32 %f14, %f1,   1, 31, 0xffffffff; add.f32 %f1,  %f1,  %f14;
    shfl.sync.bfly.b32 %f14, %f16, 16, 31, 0xffffffff; add.f32 %f16, %f16, %f14;
    shfl.sync.bfly.b32 %f14, %f16,  8, 31, 0xffffffff; add.f32 %f16, %f16, %f14;
    shfl.sync.bfly.b32 %f14, %f16,  4, 31, 0xffffffff; add.f32 %f16, %f16, %f14;
    shfl.sync.bfly.b32 %f14, %f16,  2, 31, 0xffffffff; add.f32 %f16, %f16, %f14;
    shfl.sync.bfly.b32 %f14, %f16,  1, 31, 0xffffffff; add.f32 %f16, %f16, %f14;

    setp.ne.u32 %p5, %r4, 0;
    @%p5 bra MGUI5_RET;
    mul.f32 %f13, %f1, 0fBFB8AA3B; ex2.approx.f32 %f14, %f13; add.f32 %f14, %f14, 0f3F800000;
    rcp.approx.f32 %f15, %f14; mul.f32 %f1, %f1, %f15; mul.f32 %f1, %f1, %f16;
    mul.wide.u32 %rd14, %r8, %r1;
    cvt.u64.u32 %rd15, %r7;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd5, %rd14;
    st.global.f32 [%rd14], %f1;
MGUI5_RET:
    ret;
}

// ---- 39. Indirect GPU-Indexed dp4a Q5_K Down Projection ----
.visible .entry moe_down_idx_q5_k_dp4a(
    .param .u64 p_dbase, .param .u64 p_ids, .param .u64 p_mid_q8, .param .u64 p_ytmp,
    .param .u32 p_rows, .param .u32 p_cols, .param .u64 p_dstride
) {
    .reg .pred %p<5>;
    .reg .b16 %h<3>;
    .reg .u32 %r<37>;
    .reg .s32 %s<8>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [p_dbase];
    ld.param.u64 %rd2, [p_ids];
    ld.param.u64 %rd3, [p_mid_q8];
    ld.param.u64 %rd16, [p_ytmp];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.u64 %rd17, [p_dstride];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra MD5KI_RET;

    mov.u32 %r8, %ctaid.y;
    mul.wide.u32 %rd4, %r8, 4;
    add.u64 %rd4, %rd2, %rd4;
    ld.global.u32 %r31, [%rd4];
    cvt.u64.u32 %rd4, %r31;
    mul.lo.u64 %rd4, %rd4, %rd17;
    add.u64 %rd1, %rd1, %rd4;

    shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 176;
    mul.wide.u32 %rd4, %r7, %r10;
    add.u64 %rd4, %rd1, %rd4;

    mul.lo.u32 %r11, %r9, 320;
    mul.wide.u32 %rd5, %r8, %r11;
    add.u64 %rd5, %rd3, %rd5;

    shr.u32 %r12, %r4, 3;
    and.b32 %r13, %r4, 7;
    shl.b32 %r14, %r13, 2; cvt.u64.u32 %rd13, %r14;
    shl.b32 %r15, %r4, 2;  cvt.u64.u32 %rd14, %r15;
    mul.wide.u32 %rd15, %r12, 80;
    shl.b32 %r35, %r12, 1;

    mov.f32 %f1, 0f00000000;
    mov.s32 %s5, 0;
    mov.u32 %r16, 0;
MD5KI_BLK:
    setp.ge.u32 %p2, %r16, %r9;
    @%p2 bra MD5KI_RED;
    mul.wide.u32 %rd6, %r16, 176;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.b16 %h1, [%rd7];
    ld.global.b16 %h2, [%rd7+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
    ld.global.u32 %r17, [%rd7+4];
    ld.global.u32 %r18, [%rd7+8];
    ld.global.u32 %r19, [%rd7+12];

    setp.lt.u32 %p3, %r12, 2;
    @%p3 bra MD5KI_SC_LO;
    sub.u32 %r20, %r12, 2;
    shl.b32 %r21, %r20, 4;
    shr.u32 %r22, %r19, %r21;
    shr.u32 %r27, %r17, %r21;
    shr.u32 %r28, %r18, %r21;
    and.b32 %r23, %r22, 15;
    shr.u32 %r29, %r27, 6; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4; or.b32 %r23, %r23, %r29;
    shr.u32 %r24, %r22, 4; and.b32 %r24, %r24, 15;
    shr.u32 %r30, %r28, 6; and.b32 %r30, %r30, 3; shl.b32 %r30, %r30, 4; or.b32 %r24, %r24, %r30;
    shr.u32 %r22, %r22, 8; shr.u32 %r27, %r27, 8; shr.u32 %r28, %r28, 8;
    and.b32 %r25, %r22, 15;
    shr.u32 %r29, %r27, 6; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4; or.b32 %r25, %r25, %r29;
    shr.u32 %r26, %r22, 4; and.b32 %r26, %r26, 15;
    shr.u32 %r30, %r28, 6; and.b32 %r30, %r30, 3; shl.b32 %r30, %r30, 4; or.b32 %r26, %r26, %r30;
    bra MD5KI_SC_OK;
MD5KI_SC_LO:
    shl.b32 %r21, %r12, 4;
    shr.u32 %r27, %r17, %r21;
    shr.u32 %r28, %r18, %r21;
    and.b32 %r23, %r27, 63;
    and.b32 %r24, %r28, 63;
    shr.u32 %r27, %r27, 8;
    shr.u32 %r28, %r28, 8;
    and.b32 %r25, %r27, 63;
    and.b32 %r26, %r28, 63;
MD5KI_SC_OK:
    add.u64 %rd8, %rd7, 16;
    add.u64 %rd8, %rd8, %rd13;
    ld.global.u32 %r33, [%rd8];
    shr.u32 %r34, %r33, %r35;
    and.b32 %r33, %r34, 0x01010101;
    shl.b32 %r33, %r33, 4;
    shr.u32 %r34, %r34, 1;
    and.b32 %r34, %r34, 0x01010101;
    shl.b32 %r34, %r34, 4;

    add.u64 %rd8, %rd7, 48;
    add.u64 %rd8, %rd8, %rd14;
    ld.global.u32 %r20, [%rd8];
    and.b32 %r21, %r20, 0x0f0f0f0f;
    or.b32  %r21, %r21, %r33;
    shr.u32 %r22, %r20, 4;
    and.b32 %r22, %r22, 0x0f0f0f0f;
    or.b32  %r22, %r22, %r34;

    mul.wide.u32 %rd9, %r16, 320; add.u64 %rd9, %rd5, %rd9; add.u64 %rd9, %rd9, %rd15;
    add.u64 %rd10, %rd9, 40;
    add.u64 %rd11, %rd9, %rd13; ld.global.u32 %r27, [%rd11]; mov.b32 %s1, %r27;
    add.u64 %rd12, %rd10, %rd13; ld.global.u32 %r28, [%rd12]; mov.b32 %s2, %r28;
    dp4a.u32.s32 %s3, %r21, %s1, %s5;
    dp4a.u32.s32 %s4, %r22, %s2, %s5;

    ld.global.f32 %f4, [%rd9+32];
    ld.global.f32 %f5, [%rd10+32];
    cvt.rn.f32.u32 %f6, %r23; mul.f32 %f6, %f6, %f2; mul.f32 %f6, %f6, %f4;
    cvt.rn.f32.u32 %f7, %r25; mul.f32 %f7, %f7, %f2; mul.f32 %f7, %f7, %f5;
    cvt.rn.f32.s32 %f8, %s3;
    cvt.rn.f32.s32 %f9, %s4;
    fma.rn.f32 %f1, %f6, %f8, %f1;
    fma.rn.f32 %f1, %f7, %f9, %f1;

    setp.eq.u32 %p4, %r13, 0;
    @!%p4 bra MD5KI_NEXT;
    ld.global.f32 %f10, [%rd9+36];
    ld.global.f32 %f11, [%rd10+36];
    cvt.rn.f32.u32 %f12, %r24; mul.f32 %f12, %f12, %f10;
    cvt.rn.f32.u32 %f13, %r26; fma.rn.f32 %f12, %f13, %f11, %f12;
    mul.f32 %f12, %f12, %f3;
    sub.f32 %f1, %f1, %f12;
MD5KI_NEXT:
    add.u32 %r16, %r16, 1;
    bra MD5KI_BLK;

MD5KI_RED:
    shfl.sync.bfly.b32 %f14, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra MD5KI_RET;
    mul.wide.u32 %rd6, %r8, %r1;
    cvt.u64.u32 %rd7, %r7;
    add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd16, %rd6;
    st.global.f32 [%rd6], %f1;
MD5KI_RET:
    ret;
}

// ---- 40. Indirect GPU-Indexed Q6_K Fused Gate+Up+SiLU*Up ----
.visible .entry moe_gu_silu_idx_q6_k(
    .param .u64 p_gbase, .param .u64 p_ubase, .param .u64 p_ids, .param .u64 p_x, .param .u64 p_mid,
    .param .u32 p_rows, .param .u32 p_cols, .param .u64 p_gstride, .param .u64 p_ustride
) {
    .reg .pred %p<6>;
    .reg .b16 %h<2>;
    .reg .u32 %r<34>;
    .reg .s32 %s<4>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd1, [p_gbase];
    ld.param.u64 %rd2, [p_ubase];
    ld.param.u64 %rd3, [p_ids];
    ld.param.u64 %rd4, [p_x];
    ld.param.u64 %rd5, [p_mid];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.u64 %rd18, [p_gstride];
    ld.param.u64 %rd19, [p_ustride];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra MGUI6_RET;

    mov.u32 %r8, %ctaid.y;
    mul.wide.u32 %rd6, %r8, 4;
    add.u64 %rd6, %rd3, %rd6;
    ld.global.u32 %r31, [%rd6];
    cvt.u64.u32 %rd20, %r31;
    mul.lo.u64 %rd6, %rd20, %rd18;
    add.u64 %rd1, %rd1, %rd6;
    mul.lo.u64 %rd6, %rd20, %rd19;
    add.u64 %rd2, %rd2, %rd6;

    shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 210;
    mul.wide.u32 %rd6, %r7, %r10;
    add.u64 %rd1, %rd1, %rd6;
    add.u64 %rd2, %rd2, %rd6;

    mov.f32 %f1, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.u32 %r32, 0;
MGUI6_PASS:
    setp.ge.u32 %p5, %r32, 2;
    @%p5 bra MGUI6_RED;
    setp.eq.u32 %p4, %r32, 0;
    selp.u64 %rd17, %rd1, %rd2, %p4;
    mov.f32 %f17, 0f00000000;
    mov.u32 %r11, 0;
MGUI6_BLK:
    setp.ge.u32 %p2, %r11, %r9;
    @%p2 bra MGUI6_PASS_END;
    mul.wide.u32 %rd6, %r11, 210;
    add.u64 %rd7, %rd17, %rd6;
    ld.global.b16 %h1, [%rd7+208];
    cvt.f32.f16 %f2, %h1;
    mul.wide.u32 %rd8, %r11, 1024;
    add.u64 %rd8, %rd4, %rd8;

    mov.u32 %r12, 0;
MGUI6_HALF:
    setp.ge.u32 %p3, %r12, 2;
    @%p3 bra MGUI6_NEXT;
    shl.b32 %r13, %r12, 6;
    shl.b32 %r14, %r12, 5;
    shl.b32 %r15, %r12, 3;
    shl.b32 %r16, %r12, 7;

    add.u32 %r17, %r13, %r4; cvt.u64.u32 %rd9, %r17; add.u64 %rd9, %rd7, %rd9;
    ld.global.u8 %r18, [%rd9];
    ld.global.u8 %r19, [%rd9+32];
    add.u32 %r17, %r14, %r4; add.u32 %r17, %r17, 128; cvt.u64.u32 %rd10, %r17; add.u64 %rd10, %rd7, %rd10;
    ld.global.u8 %r20, [%rd10];

    shr.u32 %r21, %r4, 4;
    add.u32 %r22, %r15, %r21;
    add.u32 %r22, %r22, 192;
    cvt.u64.u32 %rd11, %r22; add.u64 %rd11, %rd7, %rd11;

    ld.global.s8 %s1, [%rd11];   cvt.rn.f32.s32 %f3, %s1; mul.f32 %f3, %f3, %f2;
    ld.global.s8 %s1, [%rd11+2]; cvt.rn.f32.s32 %f4, %s1; mul.f32 %f4, %f4, %f2;
    ld.global.s8 %s1, [%rd11+4]; cvt.rn.f32.s32 %f5, %s1; mul.f32 %f5, %f5, %f2;
    ld.global.s8 %s1, [%rd11+6]; cvt.rn.f32.s32 %f6, %s1; mul.f32 %f6, %f6, %f2;

    add.u32 %r23, %r16, %r4; mul.wide.u32 %rd12, %r23, 4; add.u64 %rd12, %rd8, %rd12;

    and.b32 %r24, %r18, 15; and.b32 %r25, %r20, 3; shl.b32 %r25, %r25, 4; or.b32 %r24, %r24, %r25;
    sub.s32 %s2, %r24, 32; cvt.rn.f32.s32 %f7, %s2; mul.f32 %f7, %f7, %f3;
    ld.global.f32 %f8, [%rd12]; fma.rn.f32 %f17, %f7, %f8, %f17;

    and.b32 %r24, %r19, 15; shr.u32 %r25, %r20, 2; and.b32 %r25, %r25, 3; shl.b32 %r25, %r25, 4; or.b32 %r24, %r24, %r25;
    sub.s32 %s2, %r24, 32; cvt.rn.f32.s32 %f7, %s2; mul.f32 %f7, %f7, %f4;
    ld.global.f32 %f8, [%rd12+128]; fma.rn.f32 %f17, %f7, %f8, %f17;

    shr.u32 %r24, %r18, 4; shr.u32 %r25, %r20, 4; and.b32 %r25, %r25, 3; shl.b32 %r25, %r25, 4; or.b32 %r24, %r24, %r25;
    sub.s32 %s2, %r24, 32; cvt.rn.f32.s32 %f7, %s2; mul.f32 %f7, %f7, %f5;
    ld.global.f32 %f8, [%rd12+256]; fma.rn.f32 %f17, %f7, %f8, %f17;

    shr.u32 %r24, %r19, 4; shr.u32 %r25, %r20, 6; and.b32 %r25, %r25, 3; shl.b32 %r25, %r25, 4; or.b32 %r24, %r24, %r25;
    sub.s32 %s2, %r24, 32; cvt.rn.f32.s32 %f7, %s2; mul.f32 %f7, %f7, %f6;
    ld.global.f32 %f8, [%rd12+384]; fma.rn.f32 %f17, %f7, %f8, %f17;

    add.u32 %r12, %r12, 1;
    bra MGUI6_HALF;
MGUI6_NEXT:
    add.u32 %r11, %r11, 1;
    bra MGUI6_BLK;
MGUI6_PASS_END:
    setp.eq.u32 %p4, %r32, 0;
    selp.f32 %f1, %f17, %f1, %p4;
    selp.f32 %f16, %f16, %f17, %p4;
    add.u32 %r32, %r32, 1;
    bra MGUI6_PASS;

MGUI6_RED:
    shfl.sync.bfly.b32 %f9, %f1,  16, 31, 0xffffffff; add.f32 %f1,  %f1,  %f9;
    shfl.sync.bfly.b32 %f9, %f1,   8, 31, 0xffffffff; add.f32 %f1,  %f1,  %f9;
    shfl.sync.bfly.b32 %f9, %f1,   4, 31, 0xffffffff; add.f32 %f1,  %f1,  %f9;
    shfl.sync.bfly.b32 %f9, %f1,   2, 31, 0xffffffff; add.f32 %f1,  %f1,  %f9;
    shfl.sync.bfly.b32 %f9, %f1,   1, 31, 0xffffffff; add.f32 %f1,  %f1,  %f9;
    shfl.sync.bfly.b32 %f9, %f16, 16, 31, 0xffffffff; add.f32 %f16, %f16, %f9;
    shfl.sync.bfly.b32 %f9, %f16,  8, 31, 0xffffffff; add.f32 %f16, %f16, %f9;
    shfl.sync.bfly.b32 %f9, %f16,  4, 31, 0xffffffff; add.f32 %f16, %f16, %f9;
    shfl.sync.bfly.b32 %f9, %f16,  2, 31, 0xffffffff; add.f32 %f16, %f16, %f9;
    shfl.sync.bfly.b32 %f9, %f16,  1, 31, 0xffffffff; add.f32 %f16, %f16, %f9;
    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra MGUI6_RET;
    mul.f32 %f13, %f1, 0fBFB8AA3B; ex2.approx.f32 %f14, %f13; add.f32 %f14, %f14, 0f3F800000;
    rcp.approx.f32 %f15, %f14; mul.f32 %f1, %f1, %f15; mul.f32 %f1, %f1, %f16;
    mul.wide.u32 %rd13, %r8, %r1;
    cvt.u64.u32 %rd14, %r7;
    add.u64 %rd13, %rd13, %rd14;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd5, %rd13;
    st.global.f32 [%rd13], %f1;
MGUI6_RET:
    ret;
}

// ---- 41. Q4_1 GEMV (32 el / 20B: f16 d, f16 m, 16B qs) ----
.visible .entry gemv_q4_1(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b16 %h<3>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<7>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra Q41_RET;

    mov.u32 %r8, %ctaid.y; shr.u32 %r9, %r2, 5;
    mul.lo.u32 %r10, %r9, 20; mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r11, %r4, 4; shl.b32 %r12, %r11, 2; and.b32 %r13, %r4, 15;
    add.u32 %r15, %r13, 4; cvt.u64.u32 %rd12, %r15; mul.wide.u32 %rd13, %r4, 4;
    mov.f32 %f1, 0f00000000; mov.u32 %r14, 0;
Q41_LOOP:
    setp.ge.u32 %p2, %r14, %r9; @%p2 bra Q41_RED;
    mul.wide.u32 %rd8, %r14, 20; add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9]; cvt.f32.f16 %f2, %h1;
    ld.global.b16 %h2, [%rd9+2]; cvt.f32.f16 %f3, %h2;
    add.u64 %rd10, %rd9, %rd12; ld.global.u8 %r16, [%rd10];
    shr.u32 %r16, %r16, %r12; and.b32 %r16, %r16, 15;
    cvt.rn.f32.u32 %f4, %r16; fma.rn.f32 %f4, %f4, %f2, %f3;
    mul.wide.u32 %rd11, %r14, 128; add.u64 %rd11, %rd11, %rd13; add.u64 %rd11, %rd7, %rd11;
    ld.global.f32 %f5, [%rd11]; fma.rn.f32 %f1, %f4, %f5, %f1;
    add.u32 %r14, %r14, 1; bra Q41_LOOP;
Q41_RED:
    shfl.sync.bfly.b32 %f6, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    setp.ne.u32 %p3, %r4, 0; @%p3 bra Q41_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
Q41_RET: ret;
}

// ---- 42. Q5_1 GEMV (32 el / 24B: f16 d, f16 m, u32 qh, 16B qs) ----
.visible .entry gemv_q5_1(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b16 %h<3>;
    .reg .u32 %r<21>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<7>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra Q51_RET;

    mov.u32 %r8, %ctaid.y; shr.u32 %r9, %r2, 5;
    mul.lo.u32 %r10, %r9, 24; mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r11, %r4, 4; shl.b32 %r12, %r11, 2; and.b32 %r13, %r4, 15;
    add.u32 %r15, %r13, 8; cvt.u64.u32 %rd12, %r15; mul.wide.u32 %rd13, %r4, 4;
    mov.f32 %f1, 0f00000000; mov.u32 %r14, 0;
Q51_LOOP:
    setp.ge.u32 %p2, %r14, %r9; @%p2 bra Q51_RED;
    mul.wide.u32 %rd8, %r14, 24; add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9]; cvt.f32.f16 %f2, %h1;
    ld.global.b16 %h2, [%rd9+2]; cvt.f32.f16 %f3, %h2;
    ld.global.u16 %r16, [%rd9+4]; ld.global.u16 %r17, [%rd9+6]; shl.b32 %r17, %r17, 16; or.b32 %r16, %r16, %r17;
    add.u64 %rd10, %rd9, %rd12; ld.global.u8 %r18, [%rd10];
    shr.u32 %r18, %r18, %r12; and.b32 %r18, %r18, 15;
    shr.u32 %r19, %r16, %r4; and.b32 %r19, %r19, 1; shl.b32 %r19, %r19, 4; or.b32 %r18, %r18, %r19;
    cvt.rn.f32.u32 %f4, %r18; fma.rn.f32 %f4, %f4, %f2, %f3;
    mul.wide.u32 %rd11, %r14, 128; add.u64 %rd11, %rd11, %rd13; add.u64 %rd11, %rd7, %rd11;
    ld.global.f32 %f5, [%rd11]; fma.rn.f32 %f1, %f4, %f5, %f1;
    add.u32 %r14, %r14, 1; bra Q51_LOOP;
Q51_RED:
    shfl.sync.bfly.b32 %f6, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    setp.ne.u32 %p3, %r4, 0; @%p3 bra Q51_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
Q51_RET: ret;
}

// ---- 43. IQ4_NL GEMV (32 el / 18B: f16 d, 16B qs, in-register 16-entry non-linear LUT) ----
.visible .entry gemv_iq4_nl(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<5>;
    .reg .b16 %h<2>;
    .reg .s32 %s<2>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra IQ4N_RET;

    mov.u32 %r8, %ctaid.y; shr.u32 %r9, %r2, 5;
    mul.lo.u32 %r10, %r9, 18; mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r11, %r4, 4; shl.b32 %r12, %r11, 2; and.b32 %r13, %r4, 15;
    add.u32 %r15, %r13, 2; cvt.u64.u32 %rd12, %r15; mul.wide.u32 %rd13, %r4, 4;
    mov.f32 %f1, 0f00000000; mov.u32 %r14, 0;
IQ4N_LOOP:
    setp.ge.u32 %p2, %r14, %r9; @%p2 bra IQ4N_RED;
    mul.wide.u32 %rd8, %r14, 18; add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9]; cvt.f32.f16 %f2, %h1;
    add.u64 %rd10, %rd9, %rd12; ld.global.u8 %r16, [%rd10];
    shr.u32 %r16, %r16, %r12; and.b32 %r16, %r16, 15;
    shr.u32 %r17, %r16, 2;
    and.b32 %r18, %r16, 3; shl.b32 %r18, %r18, 3;
    mov.u32 %r19, 0x3f2d1801;
    setp.eq.u32 %p4, %r17, 1; @%p4 mov.u32 %r19, 0x766a5d4f;
    setp.eq.u32 %p4, %r17, 2; @%p4 mov.u32 %r19, 0xa6998d81;
    setp.eq.u32 %p4, %r17, 3; @%p4 mov.u32 %r19, 0xf1d9c5b5;
    shr.u32 %r20, %r19, %r18; and.b32 %r20, %r20, 255;
    sub.s32 %s1, %r20, 128;
    cvt.rn.f32.s32 %f3, %s1; mul.f32 %f3, %f3, %f2;
    mul.wide.u32 %rd11, %r14, 128; add.u64 %rd11, %rd11, %rd13; add.u64 %rd11, %rd7, %rd11;
    ld.global.f32 %f4, [%rd11]; fma.rn.f32 %f1, %f3, %f4, %f1;
    add.u32 %r14, %r14, 1; bra IQ4N_LOOP;
IQ4N_RED:
    shfl.sync.bfly.b32 %f5, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    setp.ne.u32 %p3, %r4, 0; @%p3 bra IQ4N_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
IQ4N_RET: ret;
}

// ---- 44. IQ4_XS GEMV (256 el / 136B: f16 d, u16 sh, u32 sl, 128B qs) ----
.visible .entry gemv_iq4_xs(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<5>;
    .reg .b16 %h<2>;
    .reg .s32 %s<3>;
    .reg .u32 %r<27>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<7>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra IQ4X_RET;

    mov.u32 %r8, %ctaid.y; shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 136; mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r11, %r4, 4; shl.b32 %r12, %r11, 2; and.b32 %r13, %r4, 15;
    cvt.u64.u32 %rd12, %r13; mul.wide.u32 %rd13, %r4, 4;
    mov.f32 %f1, 0f00000000; mov.u32 %r14, 0;
IQ4X_BLK:
    setp.ge.u32 %p2, %r14, %r9; @%p2 bra IQ4X_RED;
    mul.wide.u32 %rd8, %r14, 136; add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9]; cvt.f32.f16 %f2, %h1;
    ld.global.u16 %r15, [%rd9+2];
    ld.global.u32 %r16, [%rd9+4];
    mov.u32 %r17, 0;
IQ4X_IB:
    setp.ge.u32 %p3, %r17, 8; @%p3 bra IQ4X_NEXT;
    shl.b32 %r18, %r17, 2; shr.u32 %r19, %r16, %r18; and.b32 %r19, %r19, 15;
    shl.b32 %r18, %r17, 1; shr.u32 %r20, %r15, %r18; and.b32 %r20, %r20, 3; shl.b32 %r20, %r20, 4;
    or.b32 %r19, %r19, %r20;
    sub.s32 %s2, %r19, 32; cvt.rn.f32.s32 %f3, %s2; mul.f32 %f3, %f3, %f2;

    shl.b32 %r18, %r17, 4; add.u32 %r18, %r18, 8; cvt.u64.u32 %rd10, %r18;
    add.u64 %rd10, %rd9, %rd10; add.u64 %rd10, %rd10, %rd12;
    ld.global.u8 %r21, [%rd10];
    shr.u32 %r21, %r21, %r12; and.b32 %r21, %r21, 15;
    shr.u32 %r22, %r21, 2;
    and.b32 %r23, %r21, 3; shl.b32 %r23, %r23, 3;
    mov.u32 %r24, 0x3f2d1801;
    setp.eq.u32 %p4, %r22, 1; @%p4 mov.u32 %r24, 0x766a5d4f;
    setp.eq.u32 %p4, %r22, 2; @%p4 mov.u32 %r24, 0xa6998d81;
    setp.eq.u32 %p4, %r22, 3; @%p4 mov.u32 %r24, 0xf1d9c5b5;
    shr.u32 %r25, %r24, %r23; and.b32 %r25, %r25, 255;
    sub.s32 %s1, %r25, 128;
    cvt.rn.f32.s32 %f4, %s1; mul.f32 %f4, %f4, %f3;

    shl.b32 %r26, %r14, 8; shl.b32 %r18, %r17, 5; add.u32 %r26, %r26, %r18;
    mul.wide.u32 %rd11, %r26, 4; add.u64 %rd11, %rd11, %rd13; add.u64 %rd11, %rd7, %rd11;
    ld.global.f32 %f5, [%rd11]; fma.rn.f32 %f1, %f4, %f5, %f1;
    add.u32 %r17, %r17, 1; bra IQ4X_IB;
IQ4X_NEXT:
    add.u32 %r14, %r14, 1; bra IQ4X_BLK;
IQ4X_RED:
    shfl.sync.bfly.b32 %f6, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    setp.ne.u32 %p3, %r4, 0; @%p3 bra IQ4X_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
IQ4X_RET: ret;
}

// ---- 45. Q2_K GEMV (256 el / 84B: 16B scales, 64B qs, f16 d, f16 dmin) ----
.visible .entry gemv_q2_k(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<5>;
    .reg .b16 %h<3>;
    .reg .u32 %r<26>;
    .reg .u64 %rd<15>;
    .reg .f32 %f<9>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra Q2K_RET;

    mov.u32 %r8, %ctaid.y; shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 84; mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r11, %r4, 4; // half 0..1
    cvt.u64.u32 %rd13, %r4;
    mov.f32 %f1, 0f00000000; mov.u32 %r12, 0;
Q2K_BLK:
    setp.ge.u32 %p2, %r12, %r9; @%p2 bra Q2K_RED;
    mul.wide.u32 %rd8, %r12, 84; add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9+80]; cvt.f32.f16 %f2, %h1;
    ld.global.b16 %h2, [%rd9+82]; cvt.f32.f16 %f3, %h2;
    mov.u32 %r13, 0;
Q2K_N:
    setp.ge.u32 %p3, %r13, 2; @%p3 bra Q2K_NEXT;
    shl.b32 %r14, %r13, 5; add.u32 %r14, %r14, 16; add.u32 %r14, %r14, %r4;
    cvt.u64.u32 %rd10, %r14; add.u64 %rd10, %rd9, %rd10;
    ld.global.u8 %r15, [%rd10]; // qbyte
    mov.u32 %r16, 0;
Q2K_SH:
    setp.ge.u32 %p4, %r16, 4; @%p4 bra Q2K_NNEXT;
    shl.b32 %r17, %r13, 3; shl.b32 %r18, %r16, 1; add.u32 %r17, %r17, %r18; add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd11, %r17; add.u64 %rd11, %rd9, %rd11;
    ld.global.u8 %r19, [%rd11];
    and.b32 %r20, %r19, 15; shr.u32 %r21, %r19, 4;
    cvt.rn.f32.u32 %f4, %r20; mul.f32 %f4, %f4, %f2;
    cvt.rn.f32.u32 %f5, %r21; mul.f32 %f5, %f5, %f3;
    shr.u32 %r22, %r15, %r18; and.b32 %r22, %r22, 3;
    cvt.rn.f32.u32 %f6, %r22; mul.f32 %f6, %f6, %f4; sub.f32 %f6, %f6, %f5;

    shl.b32 %r23, %r12, 8; shl.b32 %r24, %r13, 7; add.u32 %r23, %r23, %r24;
    shl.b32 %r24, %r16, 5; add.u32 %r23, %r23, %r24; add.u32 %r23, %r23, %r4;
    mul.wide.u32 %rd12, %r23, 4; add.u64 %rd12, %rd7, %rd12;
    ld.global.f32 %f7, [%rd12]; fma.rn.f32 %f1, %f6, %f7, %f1;
    add.u32 %r16, %r16, 1; bra Q2K_SH;
Q2K_NNEXT:
    add.u32 %r13, %r13, 1; bra Q2K_N;
Q2K_NEXT:
    add.u32 %r12, %r12, 1; bra Q2K_BLK;
Q2K_RED:
    shfl.sync.bfly.b32 %f8, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f8, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f8, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f8, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f8, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f8;
    setp.ne.u32 %p2, %r4, 0; @%p2 bra Q2K_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
Q2K_RET: ret;
}

// ---- 46. Q3_K GEMV (256 el / 110B, 2B-alignment safe!) ----
.visible .entry gemv_q3_k(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<6>;
    .reg .b16 %h<2>;
    .reg .s32 %s<3>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<7>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra Q3K_RET;

    mov.u32 %r8, %ctaid.y; shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 110; mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r11, %r4, 4; // half 0..1
    cvt.u64.u32 %rd13, %r4;
    mov.f32 %f1, 0f00000000; mov.u32 %r12, 0;
Q3K_BLK:
    setp.ge.u32 %p2, %r12, %r9; @%p2 bra Q3K_RED;
    mul.wide.u32 %rd8, %r12, 110; add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9+108]; cvt.f32.f16 %f2, %h1;
    add.u64 %rd10, %rd9, %rd13; ld.global.u8 %r13, [%rd10]; // hm_b

    // 2-byte-aligned 12B scale load -> s0,s1,s2,s3
    ld.global.u16 %r14, [%rd9+96];  ld.global.u16 %r15, [%rd9+98];  shl.b32 %r15, %r15, 16; or.b32 %r14, %r14, %r15; // a0
    ld.global.u16 %r15, [%rd9+100]; ld.global.u16 %r16, [%rd9+102]; shl.b32 %r16, %r16, 16; or.b32 %r15, %r15, %r16; // a1
    ld.global.u16 %r16, [%rd9+104]; ld.global.u16 %r17, [%rd9+106]; shl.b32 %r17, %r17, 16; or.b32 %r16, %r16, %r17; // a2

    and.b32 %r18, %r14, 0x0f0f0f0f; and.b32 %r22, %r16, 0x03030303; shl.b32 %r22, %r22, 4; or.b32 %r18, %r18, %r22; // s0
    and.b32 %r19, %r15, 0x0f0f0f0f; shr.u32 %r22, %r16, 2; and.b32 %r22, %r22, 0x03030303; shl.b32 %r22, %r22, 4; or.b32 %r19, %r19, %r22; // s1
    shr.u32 %r20, %r14, 4; and.b32 %r20, %r20, 0x0f0f0f0f; shr.u32 %r22, %r16, 4; and.b32 %r22, %r22, 0x03030303; shl.b32 %r22, %r22, 4; or.b32 %r20, %r20, %r22; // s2
    shr.u32 %r21, %r15, 4; and.b32 %r21, %r21, 0x0f0f0f0f; shr.u32 %r22, %r16, 6; and.b32 %r22, %r22, 0x03030303; shl.b32 %r22, %r22, 4; or.b32 %r21, %r21, %r22; // s3

    mov.u32 %r23, 0;
Q3K_N:
    setp.ge.u32 %p3, %r23, 2; @%p3 bra Q3K_NEXT;
    shl.b32 %r24, %r23, 5; add.u32 %r24, %r24, 32; add.u32 %r24, %r24, %r4;
    cvt.u64.u32 %rd10, %r24; add.u64 %rd10, %rd9, %rd10;
    ld.global.u8 %r25, [%rd10]; // qbyte
    mov.u32 %r26, 0;
Q3K_SH:
    setp.ge.u32 %p4, %r26, 4; @%p4 bra Q3K_NNEXT;
    shl.b32 %r27, %r23, 3; shl.b32 %r28, %r26, 1; add.u32 %r27, %r27, %r28; add.u32 %r27, %r27, %r11; // is 0..15
    shr.u32 %r29, %r27, 2;
    and.b32 %r30, %r27, 3; shl.b32 %r30, %r30, 3;
    mov.u32 %r31, %r18;
    setp.eq.u32 %p5, %r29, 1; @%p5 mov.u32 %r31, %r19;
    setp.eq.u32 %p5, %r29, 2; @%p5 mov.u32 %r31, %r20;
    setp.eq.u32 %p5, %r29, 3; @%p5 mov.u32 %r31, %r21;
    shr.u32 %r31, %r31, %r30; and.b32 %r31, %r31, 63;
    sub.s32 %s1, %r31, 32; cvt.rn.f32.s32 %f3, %s1; mul.f32 %f3, %f3, %f2;

    shr.u32 %r32, %r25, %r28; and.b32 %r32, %r32, 3;
    shl.b32 %r33, %r23, 2; add.u32 %r33, %r33, %r26; // bit 0..7
    shr.u32 %r34, %r13, %r33; and.b32 %r34, %r34, 1;
    shl.b32 %r34, %r34, 2; or.b32 %r32, %r32, %r34;
    sub.s32 %s2, %r32, 4; cvt.rn.f32.s32 %f4, %s2; mul.f32 %f4, %f4, %f3;

    shl.b32 %r35, %r12, 8; shl.b32 %r29, %r23, 7; add.u32 %r35, %r35, %r29;
    shl.b32 %r29, %r26, 5; add.u32 %r35, %r35, %r29; add.u32 %r35, %r35, %r4;
    mul.wide.u32 %rd11, %r35, 4; add.u64 %rd11, %rd7, %rd11;
    ld.global.f32 %f5, [%rd11]; fma.rn.f32 %f1, %f4, %f5, %f1;
    add.u32 %r26, %r26, 1; bra Q3K_SH;
Q3K_NNEXT:
    add.u32 %r23, %r23, 1; bra Q3K_N;
Q3K_NEXT:
    add.u32 %r12, %r12, 1; bra Q3K_BLK;
Q3K_RED:
    shfl.sync.bfly.b32 %f6, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    setp.ne.u32 %p2, %r4, 0; @%p2 bra Q3K_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
Q3K_RET: ret;
}

// ---- 47. TQ1_0 GEMV (dtype 34: 256 el / 54B base-3 ternary, for Loyal-6GB!) ----
.visible .entry gemv_tq1_0(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<6>;
    .reg .b16 %h<2>;
    .reg .s32 %s<2>;
    .reg .u32 %r<24>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<7>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra TQ1_RET;

    mov.u32 %r8, %ctaid.y; shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 54; mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    cvt.u64.u32 %rd12, %r4;
    setp.lt.u32 %p4, %r4, 16;
    mov.f32 %f1, 0f00000000; mov.u32 %r11, 0;
TQ1_BLK:
    setp.ge.u32 %p2, %r11, %r9; @%p2 bra TQ1_RED;
    mul.wide.u32 %rd8, %r11, 54; add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9+52]; cvt.f32.f16 %f2, %h1;
    mul.wide.u32 %rd10, %r11, 1024; add.u64 %rd10, %rd7, %rd10;
    mov.f32 %f3, 0f00000000;

    // Step A: el 0..160 (all 32 lanes x 5 trits)
    add.u64 %rd11, %rd9, %rd12; ld.global.u8 %r12, [%rd11];
    mov.u32 %r13, 1; mov.u32 %r14, 0;
TQ1_A:
    setp.ge.u32 %p3, %r14, 5; @%p3 bra TQ1_B0;
    mul.lo.u32 %r15, %r12, %r13; and.b32 %r15, %r15, 255;
    mul.lo.u32 %r15, %r15, 3; shr.u32 %r15, %r15, 8;
    sub.s32 %s1, %r15, 1; cvt.rn.f32.s32 %f4, %s1;
    shl.b32 %r16, %r14, 5; add.u32 %r16, %r16, %r4;
    mul.wide.u32 %rd11, %r16, 4; add.u64 %rd11, %rd10, %rd11;
    ld.global.f32 %f5, [%rd11]; fma.rn.f32 %f3, %f4, %f5, %f3;
    mul.lo.u32 %r13, %r13, 3; add.u32 %r14, %r14, 1; bra TQ1_A;

TQ1_B0:
    @!%p4 bra TQ1_C0;
    // Step B: lanes 0..15 -> el 160..240 (16 lanes x 5 trits)
    add.u32 %r17, %r4, 32; cvt.u64.u32 %rd11, %r17; add.u64 %rd11, %rd9, %rd11;
    ld.global.u8 %r12, [%rd11];
    mov.u32 %r13, 1; mov.u32 %r14, 0;
TQ1_B:
    setp.ge.u32 %p3, %r14, 5; @%p3 bra TQ1_ACC;
    mul.lo.u32 %r15, %r12, %r13; and.b32 %r15, %r15, 255;
    mul.lo.u32 %r15, %r15, 3; shr.u32 %r15, %r15, 8;
    sub.s32 %s1, %r15, 1; cvt.rn.f32.s32 %f4, %s1;
    shl.b32 %r16, %r14, 4; add.u32 %r16, %r16, 160; add.u32 %r16, %r16, %r4;
    mul.wide.u32 %rd11, %r16, 4; add.u64 %rd11, %rd10, %rd11;
    ld.global.f32 %f5, [%rd11]; fma.rn.f32 %f3, %f4, %f5, %f3;
    mul.lo.u32 %r13, %r13, 3; add.u32 %r14, %r14, 1; bra TQ1_B;

TQ1_C0:
    // Step C: lanes 16..31 -> el 240..256 (m = lane - 16, tr = m >> 2, j = m & 3)
    sub.u32 %r18, %r4, 16;
    shr.u32 %r19, %r18, 2;
    and.b32 %r20, %r18, 3;
    add.u32 %r20, %r20, 48; cvt.u64.u32 %rd11, %r20; add.u64 %rd11, %rd9, %rd11;
    ld.global.u8 %r12, [%rd11];
    mov.u32 %r13, 1;
    setp.eq.u32 %p5, %r19, 1; @%p5 mov.u32 %r13, 3;
    setp.eq.u32 %p5, %r19, 2; @%p5 mov.u32 %r13, 9;
    setp.eq.u32 %p5, %r19, 3; @%p5 mov.u32 %r13, 27;
    mul.lo.u32 %r15, %r12, %r13; and.b32 %r15, %r15, 255;
    mul.lo.u32 %r15, %r15, 3; shr.u32 %r15, %r15, 8;
    sub.s32 %s1, %r15, 1; cvt.rn.f32.s32 %f4, %s1;
    add.u32 %r21, %r4, 224;
    mul.wide.u32 %rd11, %r21, 4; add.u64 %rd11, %rd10, %rd11;
    ld.global.f32 %f5, [%rd11]; fma.rn.f32 %f3, %f4, %f5, %f3;

TQ1_ACC:
    fma.rn.f32 %f1, %f3, %f2, %f1;
    add.u32 %r11, %r11, 1; bra TQ1_BLK;
TQ1_RED:
    shfl.sync.bfly.b32 %f6, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    setp.ne.u32 %p2, %r4, 0; @%p2 bra TQ1_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
TQ1_RET: ret;
}

// ---- 48. TQ2_0 GEMV (dtype 35: 256 el / 66B 2-bit ternary) ----
.visible .entry gemv_tq2_0(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<5>;
    .reg .b16 %h<2>;
    .reg .s32 %s<2>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<13>;
    .reg .f32 %f<7>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra TQ2_RET;

    mov.u32 %r8, %ctaid.y; shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 66; mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    mov.f32 %f1, 0f00000000; mov.u32 %r11, 0;
TQ2_BLK:
    setp.ge.u32 %p2, %r11, %r9; @%p2 bra TQ2_RED;
    mul.wide.u32 %rd8, %r11, 66; add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9+64]; cvt.f32.f16 %f2, %h1;
    mul.wide.u32 %rd10, %r11, 1024; add.u64 %rd10, %rd7, %rd10;
    mov.f32 %f3, 0f00000000; mov.u32 %r12, 0;
TQ2_H:
    setp.ge.u32 %p3, %r12, 2; @%p3 bra TQ2_NEXT;
    shl.b32 %r13, %r12, 5; add.u32 %r13, %r13, %r4;
    cvt.u64.u32 %rd11, %r13; add.u64 %rd11, %rd9, %rd11;
    ld.global.u8 %r14, [%rd11];
    mov.u32 %r15, 0;
TQ2_S:
    setp.ge.u32 %p4, %r15, 4; @%p4 bra TQ2_HN;
    shl.b32 %r16, %r15, 1; shr.u32 %r17, %r14, %r16; and.b32 %r17, %r17, 3;
    sub.s32 %s1, %r17, 1; cvt.rn.f32.s32 %f4, %s1;
    shl.b32 %r18, %r12, 7; shl.b32 %r19, %r15, 5; add.u32 %r18, %r18, %r19; add.u32 %r18, %r18, %r4;
    mul.wide.u32 %rd11, %r18, 4; add.u64 %rd11, %rd10, %rd11;
    ld.global.f32 %f5, [%rd11]; fma.rn.f32 %f3, %f4, %f5, %f3;
    add.u32 %r15, %r15, 1; bra TQ2_S;
TQ2_HN:
    add.u32 %r12, %r12, 1; bra TQ2_H;
TQ2_NEXT:
    fma.rn.f32 %f1, %f3, %f2, %f1;
    add.u32 %r11, %r11, 1; bra TQ2_BLK;
TQ2_RED:
    shfl.sync.bfly.b32 %f6, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f6;
    setp.ne.u32 %p2, %r4, 0; @%p2 bra TQ2_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
TQ2_RET: ret;
}

// ---- 49. MXFP4 GEMV (dtype 39: 32 el / 17B = 1B E8M0 + 16B E2M1, for NemoChonk-95B!) ----
.visible .entry gemv_mxfp4(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<6>;
    .reg .u32 %r<24>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra MX4_RET;

    mov.u32 %r8, %ctaid.y; shr.u32 %r9, %r2, 5;
    mul.lo.u32 %r10, %r9, 17; mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r11, %r4, 4; shl.b32 %r12, %r11, 2; and.b32 %r13, %r4, 15;
    add.u32 %r15, %r13, 1; cvt.u64.u32 %rd12, %r15; mul.wide.u32 %rd13, %r4, 4;
    mov.f32 %f1, 0f00000000; mov.u32 %r14, 0;
MX4_LOOP:
    setp.ge.u32 %p2, %r14, %r9; @%p2 bra MX4_RED;
    mul.wide.u32 %rd8, %r14, 17; add.u64 %rd9, %rd5, %rd8;
    ld.global.u8 %r16, [%rd9];
    setp.ge.u32 %p3, %r16, 2;
    setp.eq.u32 %p4, %r16, 1;
    mov.u32 %r17, 0x00200000;
    @%p4 mov.u32 %r17, 0x00400000;
    @%p3 sub.u32 %r17, %r16, 1;
    @%p3 shl.b32 %r17, %r17, 23;
    mov.b32 %f2, %r17;

    add.u64 %rd10, %rd9, %rd12; ld.global.u8 %r18, [%rd10];
    shr.u32 %r18, %r18, %r12; and.b32 %r18, %r18, 15;
    and.b32 %r19, %r18, 7; shl.b32 %r19, %r19, 2;
    shr.u32 %r20, 0xc8643210, %r19; and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f3, %r20;
    and.b32 %r21, %r18, 8; setp.ne.u32 %p5, %r21, 0;
    @%p5 neg.f32 %f3, %f3;
    mul.f32 %f3, %f3, %f2;

    mul.wide.u32 %rd11, %r14, 128; add.u64 %rd11, %rd11, %rd13; add.u64 %rd11, %rd7, %rd11;
    ld.global.f32 %f4, [%rd11]; fma.rn.f32 %f1, %f3, %f4, %f1;
    add.u32 %r14, %r14, 1; bra MX4_LOOP;
MX4_RED:
    shfl.sync.bfly.b32 %f5, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    setp.ne.u32 %p2, %r4, 0; @%p2 bra MX4_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
MX4_RET: ret;
}

// ---- 50. NVFP4 GEMV (dtype 40: 64 el / 36B = 4B UE4M3 + 32B E2M1) ----
.visible .entry gemv_nvfp4(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<6>;
    .reg .u32 %r<30>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra NV4_RET;

    mov.u32 %r8, %ctaid.y; shr.u32 %r9, %r2, 6;
    mul.lo.u32 %r10, %r9, 36; mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r13, %r4, 3;
    and.b32 %r14, %r4, 7;
    add.u32 %r15, %r4, 4;
    shl.b32 %r16, %r13, 4; add.u32 %r16, %r16, %r14;
    shl.b32 %r17, %r16, 2; add.u32 %r18, %r17, 32;
    cvt.u64.u32 %rd13, %r13; cvt.u64.u32 %rd14, %r15;
    cvt.u64.u32 %rd15, %r17; cvt.u64.u32 %rd16, %r18;

    mov.f32 %f1, 0f00000000; mov.u32 %r19, 0;
NV4_LOOP:
    setp.ge.u32 %p2, %r19, %r9; @%p2 bra NV4_RED;
    mul.wide.u32 %rd8, %r19, 256; add.u64 %rd9, %rd7, %rd8;
    add.u64 %rd10, %rd9, %rd15; ld.global.f32 %f3, [%rd10];
    add.u64 %rd10, %rd9, %rd16; ld.global.f32 %f4, [%rd10];

    mul.wide.u32 %rd8, %r19, 36; add.u64 %rd9, %rd5, %rd8;
    add.u64 %rd10, %rd9, %rd13; ld.global.u8 %r20, [%rd10];
    setp.eq.u32 %p5, %r20, 0x7f; setp.eq.u32 %p4, %r20, 0xff; or.pred %p5, %p5, %p4;
    shr.u32 %r21, %r20, 3; and.b32 %r22, %r20, 7;
    setp.eq.u32 %p3, %r21, 0;
    @%p3 cvt.rn.f32.u32 %f5, %r22;
    @%p3 mul.f32 %f5, %f5, 0f3a800000;
    @!%p3 add.u32 %r23, %r21, 119;
    @!%p3 shl.b32 %r23, %r23, 23;
    @!%p3 shl.b32 %r24, %r22, 20;
    @!%p3 or.b32 %r23, %r23, %r24;
    @!%p3 mov.b32 %f5, %r23;
    @%p5 mov.f32 %f5, 0f00000000;

    add.u64 %rd10, %rd9, %rd14; ld.global.u8 %r25, [%rd10];
    and.b32 %r26, %r25, 7; shl.b32 %r26, %r26, 2;
    shr.u32 %r27, 0xc8643210, %r26; and.b32 %r27, %r27, 15;
    cvt.rn.f32.u32 %f6, %r27;
    and.b32 %r28, %r25, 8; setp.ne.u32 %p4, %r28, 0; @%p4 neg.f32 %f6, %f6;

    shr.u32 %r29, %r25, 4;
    and.b32 %r26, %r29, 7; shl.b32 %r26, %r26, 2;
    shr.u32 %r27, 0xc8643210, %r26; and.b32 %r27, %r27, 15;
    cvt.rn.f32.u32 %f7, %r27;
    and.b32 %r28, %r29, 8; setp.ne.u32 %p4, %r28, 0; @%p4 neg.f32 %f7, %f7;

    mul.f32 %f8, %f6, %f3; fma.rn.f32 %f8, %f7, %f4, %f8;
    fma.rn.f32 %f1, %f8, %f5, %f1;
    add.u32 %r19, %r19, 1; bra NV4_LOOP;
NV4_RED:
    shfl.sync.bfly.b32 %f9, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    setp.ne.u32 %p2, %r4, 0; @%p2 bra NV4_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
NV4_RET: ret;
}

// ---- 51. Q1_0 GEMV (dtype 41: 128 el / 18B = f16 d + 16B packed 1-bit signs {-1,+1}) ----
.visible .entry gemv_q1_0(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra Q10_RET;

    mov.u32 %r8, %ctaid.y;
    shr.u32 %r9, %r2, 7;             // nb = cols / 128
    mul.lo.u32 %r10, %r9, 18;        // row_bytes
    mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r11, %r4, 1; add.u32 %r11, %r11, 2; // byte_off = 2 + (lane >> 1)
    and.b32 %r12, %r4, 1; shl.b32 %r12, %r12, 2; // shift = (lane & 1) * 4
    cvt.u64.u32 %rd12, %r11;
    shl.b32 %r13, %r4, 4; cvt.u64.u32 %rd13, %r13; // lane * 16 bytes (4 f32)

    mov.f32 %f1, 0f00000000;
    mov.u32 %r14, 0;
Q10_LOOP:
    setp.ge.u32 %p2, %r14, %r9; @%p2 bra Q10_RED;
    mul.wide.u32 %rd8, %r14, 18; add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9]; cvt.f32.f16 %f2, %h1; // d
    add.u64 %rd10, %rd9, %rd12; ld.global.u8 %r15, [%rd10];
    shr.u32 %r15, %r15, %r12;        // 4 bits for this lane

    mul.wide.u32 %rd11, %r14, 512; add.u64 %rd11, %rd7, %rd11; add.u64 %rd11, %rd11, %rd13;
    ld.global.f32 %f3, [%rd11];
    ld.global.f32 %f4, [%rd11+4];
    ld.global.f32 %f5, [%rd11+8];
    ld.global.f32 %f6, [%rd11+12];

    and.b32 %r16, %r15, 1; setp.ne.u32 %p3, %r16, 0; neg.f32 %f7, %f3; selp.f32 %f8, %f3, %f7, %p3;
    and.b32 %r16, %r15, 2; setp.ne.u32 %p3, %r16, 0; neg.f32 %f7, %f4; selp.f32 %f7, %f4, %f7, %p3; add.f32 %f8, %f8, %f7;
    and.b32 %r16, %r15, 4; setp.ne.u32 %p3, %r16, 0; neg.f32 %f7, %f5; selp.f32 %f7, %f5, %f7, %p3; add.f32 %f8, %f8, %f7;
    and.b32 %r16, %r15, 8; setp.ne.u32 %p3, %r16, 0; neg.f32 %f7, %f6; selp.f32 %f7, %f6, %f7, %p3; add.f32 %f8, %f8, %f7;
    fma.rn.f32 %f1, %f8, %f2, %f1;
    add.u32 %r14, %r14, 1; bra Q10_LOOP;

Q10_RED:
    shfl.sync.bfly.b32 %f9, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    setp.ne.u32 %p2, %r4, 0; @%p2 bra Q10_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
Q10_RET: ret;
}

// ---- 52. Q2_0 GEMV (dtype 42: 64 el / 18B = f16 d + 16B packed 2-bit quants (q - 1)) ----
.visible .entry gemv_q2_0(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .s32 %s<4>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra Q20_RET;

    mov.u32 %r8, %ctaid.y;
    shr.u32 %r9, %r2, 6;             // nb = cols / 64
    mul.lo.u32 %r10, %r9, 18;
    mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r11, %r4, 1; add.u32 %r11, %r11, 2; // byte_off = 2 + (lane >> 1)
    and.b32 %r12, %r4, 1; shl.b32 %r12, %r12, 2; // shift0 = (lane & 1) * 4 (0 or 4)
    add.u32 %r13, %r12, 2;                       // shift1 = shift0 + 2 (2 or 6)
    cvt.u64.u32 %rd12, %r11;
    shl.b32 %r14, %r4, 3; cvt.u64.u32 %rd13, %r14; // lane * 8 bytes (2 f32)

    mov.f32 %f1, 0f00000000;
    mov.u32 %r15, 0;
Q20_LOOP:
    setp.ge.u32 %p2, %r15, %r9; @%p2 bra Q20_RED;
    mul.wide.u32 %rd8, %r15, 18; add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9]; cvt.f32.f16 %f2, %h1;
    add.u64 %rd10, %rd9, %rd12; ld.global.u8 %r16, [%rd10];

    shr.u32 %r17, %r16, %r12; and.b32 %r17, %r17, 3; sub.s32 %s1, %r17, 1; cvt.rn.f32.s32 %f3, %s1;
    shr.u32 %r18, %r16, %r13; and.b32 %r18, %r18, 3; sub.s32 %s2, %r18, 1; cvt.rn.f32.s32 %f4, %s2;

    mul.wide.u32 %rd11, %r15, 256; add.u64 %rd11, %rd7, %rd11; add.u64 %rd11, %rd11, %rd13;
    ld.global.f32 %f5, [%rd11];
    ld.global.f32 %f6, [%rd11+4];
    mul.f32 %f7, %f3, %f5;
    fma.rn.f32 %f7, %f4, %f6, %f7;
    fma.rn.f32 %f1, %f7, %f2, %f1;
    add.u32 %r15, %r15, 1; bra Q20_LOOP;

Q20_RED:
    shfl.sync.bfly.b32 %f8, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f8, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f8, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f8, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f8, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f8;
    setp.ne.u32 %p2, %r4, 0; @%p2 bra Q20_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
Q20_RET: ret;
}

// ---- 53. F8_E4M3 GEMV (dtype 43: 1B/elem signed OCP E4M3fn with exact subnormal + NaN guard) ----
.visible .entry gemv_f8_e4m3(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<6>;
    .reg .u32 %r<20>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra F8_RET;

    mov.u32 %r8, %ctaid.y;
    mul.wide.u32 %rd4, %r7, %r2; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r9, %r4;
F8_LOOP:
    setp.ge.u32 %p2, %r9, %r2; @%p2 bra F8_RED;
    cvt.u64.u32 %rd8, %r9;
    add.u64 %rd9, %rd5, %rd8; ld.global.u8 %r10, [%rd9];
    and.b32 %r11, %r10, 0x7f;        // ax = b & 0x7f
    setp.eq.u32 %p3, %r11, 0x7f;     // NaN guard
    shr.u32 %r12, %r11, 3;           // exp (0..15)
    and.b32 %r13, %r11, 7;           // man (0..7)
    setp.eq.u32 %p4, %r12, 0;
    @%p4 cvt.rn.f32.u32 %f2, %r13;
    @%p4 mul.f32 %f2, %f2, 0f3B000000; // man * 2^-9
    @!%p4 add.u32 %r14, %r12, 120;
    @!%p4 shl.b32 %r14, %r14, 23;
    @!%p4 shl.b32 %r15, %r13, 20;
    @!%p4 or.b32 %r14, %r14, %r15;
    @!%p4 mov.b32 %f2, %r14;
    and.b32 %r16, %r10, 0x80;
    setp.ne.u32 %p5, %r16, 0;
    @%p5 neg.f32 %f2, %f2;
    @%p3 mov.f32 %f2, 0f00000000;

    shl.b64 %rd10, %rd8, 2; add.u64 %rd10, %rd7, %rd10;
    ld.global.f32 %f3, [%rd10];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r9, %r9, 32; bra F8_LOOP;

F8_RED:
    shfl.sync.bfly.b32 %f4, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    setp.ne.u32 %p2, %r4, 0; @%p2 bra F8_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
F8_RET: ret;
}

// ---- 54. FQ4_G256 F32 Fallback GEMV (dtype 44: 256 el / 132B = f16 d, f16 o, 128B even/odd nibbles) ----
.visible .entry gemv_fq4_g256(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b16 %h<3>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra FQ4F_RET;

    mov.u32 %r8, %ctaid.y;
    shr.u32 %r9, %r2, 8;             // nb = cols / 256
    mul.lo.u32 %r10, %r9, 132;
    mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    shl.b32 %r11, %r4, 2; add.u32 %r11, %r11, 4; cvt.u64.u32 %rd12, %r11; // 4 + lane * 4
    shl.b32 %r12, %r4, 5; cvt.u64.u32 %rd13, %r12; // lane * 32 bytes (8 f32)

    mov.f32 %f1, 0f00000000;
    mov.u32 %r13, 0;
FQ4F_BLK:
    setp.ge.u32 %p2, %r13, %r9; @%p2 bra FQ4F_RED;
    mul.wide.u32 %rd8, %r13, 132; add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9]; cvt.f32.f16 %f2, %h1;     // d
    setp.eq.f32 %p3, %f2, 0f00000000; @%p3 add.u32 %r13, %r13, 1; @%p3 bra FQ4F_BLK;
    ld.global.b16 %h2, [%rd9+2]; cvt.f32.f16 %f3, %h2;   // o
    add.u64 %rd10, %rd9, %rd12; ld.global.u32 %r14, [%rd10];
    mul.wide.u32 %rd11, %r13, 1024; add.u64 %rd11, %rd7, %rd11; add.u64 %rd11, %rd11, %rd13;

    mov.f32 %f4, 0f00000000;         // sum(q * x)
    mov.f32 %f5, 0f00000000;         // sum(x)
    mov.u32 %r15, 0;
FQ4F_J:
    setp.ge.u32 %p3, %r15, 4; @%p3 bra FQ4F_NEXT;
    and.b32 %r16, %r14, 15; cvt.rn.f32.u32 %f6, %r16;
    shr.u32 %r17, %r14, 4; and.b32 %r17, %r17, 15; cvt.rn.f32.u32 %f7, %r17;
    ld.global.f32 %f8, [%rd11];
    ld.global.f32 %f9, [%rd11+4];
    fma.rn.f32 %f4, %f6, %f8, %f4;
    fma.rn.f32 %f4, %f7, %f9, %f4;
    add.f32 %f5, %f5, %f8;
    add.f32 %f5, %f5, %f9;
    shr.u32 %r14, %r14, 8;
    add.u64 %rd11, %rd11, 8;
    add.u32 %r15, %r15, 1;
    bra FQ4F_J;

FQ4F_NEXT:
    fma.rn.f32 %f4, %f3, %f5, %f4;   // sum(q*x) + o * sum(x)
    fma.rn.f32 %f1, %f2, %f4, %f1;   // acc += d * (...)
    add.u32 %r13, %r13, 1; bra FQ4F_BLK;

FQ4F_RED:
    shfl.sync.bfly.b32 %f10, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    setp.ne.u32 %p2, %r4, 0; @%p2 bra FQ4F_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
FQ4F_RET: ret;
}

// ---- 55. FQ4_G256 dp4a GEMV (dtype 44: 256 el / 132B, consecutive even/odd nibbles + Q8_1 dp4a!) ----
.visible .entry gemv_fq4_g256_dp4a(
    .param .u64 p_w, .param .u64 p_q8, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<5>;
    .reg .b16 %h<3>;
    .reg .u32 %r<28>;
    .reg .s32 %s<6>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_q8]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra FQ4D_RET;

    mov.u32 %r8, %ctaid.y;           // tok
    shr.u32 %r9, %r2, 8;             // nb = cols / 256
    mul.lo.u32 %r10, %r9, 132;
    mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd4, %rd1, %rd4; // w_row
    mul.lo.u32 %r11, %r9, 320;       // 8 * 40 bytes per 256-el superblock
    mul.wide.u32 %rd5, %r8, %r11; add.u64 %rd5, %rd2, %rd5; // q8_tok

    shr.u32 %r12, %r4, 2;            // sb = lane >> 2 (0..7)
    and.b32 %r13, %r4, 3;            // sub = lane & 3 (0..3)
    setp.eq.u32 %p4, %r13, 0;        // sub == 0 adds (d * o) * s_x for this sb
    shl.b32 %r14, %r4, 2; add.u32 %r14, %r14, 4; cvt.u64.u32 %rd12, %r14; // 4 + lane * 4
    mul.wide.u32 %rd13, %r12, 40;    // sb * 40
    shl.b32 %r15, %r13, 3; cvt.u64.u32 %rd14, %r15; // sub * 8

    mov.f32 %f1, 0f00000000;
    mov.u32 %r16, 0;
FQ4D_BLK:
    setp.ge.u32 %p2, %r16, %r9; @%p2 bra FQ4D_RED;
    mul.wide.u32 %rd6, %r16, 132; add.u64 %rd7, %rd4, %rd6; // blk ptr
    ld.global.b16 %h1, [%rd7]; cvt.f32.f16 %f2, %h1;     // d
    setp.eq.f32 %p2, %f2, 0f00000000; @%p2 add.u32 %r16, %r16, 1; @%p2 bra FQ4D_BLK;
    ld.global.b16 %h2, [%rd7+2]; cvt.f32.f16 %f3, %h2;   // o
    mul.f32 %f4, %f2, %f3;           // d * o

    add.u64 %rd8, %rd7, %rd12;
    ld.global.u32 %r20, [%rd8];      // 4 consecutive bytes -> 8 consecutive nibbles
    and.b32 %r21, %r20, 0x0f0f0f0f;  // even nibbles [b3_lo, b2_lo, b1_lo, b0_lo]
    shr.u32 %r22, %r20, 4;
    and.b32 %r22, %r22, 0x0f0f0f0f;  // odd nibbles  [b3_hi, b2_hi, b1_hi, b0_hi]
    prmt.b32 %r23, %r21, %r22, 0x5140; // [b1_hi, b1_lo, b0_hi, b0_lo]
    prmt.b32 %r24, %r21, %r22, 0x7362; // [b3_hi, b3_lo, b2_hi, b2_lo]

    mul.wide.u32 %rd9, %r16, 320; add.u64 %rd9, %rd5, %rd9; add.u64 %rd9, %rd9, %rd13; // &q8_sb
    add.u64 %rd10, %rd9, %rd14;
    ld.global.u32 %r25, [%rd10];
    ld.global.u32 %r26, [%rd10+4];
    mov.b32 %s1, %r25;
    mov.b32 %s2, %r26;
    mov.s32 %s3, 0;
    dp4a.u32.s32 %s3, %r23, %s1, %s3;
    dp4a.u32.s32 %s3, %r24, %s2, %s3;

    ld.global.f32 %f5, [%rd9+32];    // d_x
    mul.f32 %f6, %f2, %f5;           // d * d_x
    cvt.rn.f32.s32 %f7, %s3;
    fma.rn.f32 %f1, %f6, %f7, %f1;   // acc += (d * d_x) * dot_i32
    @%p4 ld.global.f32 %f8, [%rd9+36]; // s_x
    @%p4 fma.rn.f32 %f1, %f4, %f8, %f1; // acc += (d * o) * s_x
    add.u32 %r16, %r16, 1; bra FQ4D_BLK;

FQ4D_RED:
    shfl.sync.bfly.b32 %f9, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    setp.ne.u32 %p2, %r4, 0; @%p2 bra FQ4D_RET;
    mul.wide.u32 %rd6, %r8, %r1; cvt.u64.u32 %rd7, %r7; add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6; st.global.f32 [%rd6], %f1;
FQ4D_RET: ret;
}

// ---- 56. GPU 4.5-bit NVFP4 KV Cache Writer ([hd/2 packed E2M1 | hd/16 E4M3fn scales]) ----
// grid.x = kv_heads * (hd / 16), grid.y = n_tok, block.x = 32 (lanes 0..15 write K, lanes 16..31 write V)
.visible .entry kv_write_nvfp4(
    .param .u64 p_k, .param .u64 p_v, .param .u64 p_kc, .param .u64 p_vc,
    .param .u32 p_pos, .param .u32 p_kvh, .param .u32 p_hd
) {
    .reg .pred %p<6>;
    .reg .u32 %r<30>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p_k]; ld.param.u64 %rd2, [p_v];
    ld.param.u64 %rd3, [p_kc]; ld.param.u64 %rd4, [p_vc];
    ld.param.u32 %r1, [p_pos]; ld.param.u32 %r2, [p_kvh]; ld.param.u32 %r3, [p_hd];

    mov.u32 %r4, %tid.x;             // 0..31
    shr.u32 %r5, %r4, 4;             // is_v = 0 (K) or 1 (V)
    and.b32 %r6, %r4, 15;            // lane16 = 0..15
    shr.u32 %r7, %r3, 4;             // ng = hd / 16
    mov.u32 %r8, %ctaid.x;
    div.u32 %r9, %r8, %r7;           // kh = ctaid.x / ng
    rem.u32 %r10, %r8, %r7;          // g  = ctaid.x % ng
    mov.u32 %r11, %ctaid.y;          // tok_off
    add.u32 %r12, %r1, %r11;         // pos = p_pos + tok_off

    setp.eq.u32 %p1, %r5, 0;
    selp.u64 %rd5, %rd1, %rd2, %p1;  // src_base
    selp.u64 %rd6, %rd3, %rd4, %p1;  // dst_base
    setp.ne.u64 %p2, %rd5, 0;
    setp.ne.u64 %p3, %rd6, 0;
    and.pred %p1, %p2, %p3;          // active = src != 0 && dst != 0

    // src offset = ((tok_off * kvh + kh) * hd + g * 16 + lane16) * 4
    mul.lo.u32 %r13, %r11, %r2;
    add.u32 %r13, %r13, %r9;
    mul.lo.u32 %r13, %r13, %r3;
    shl.b32 %r14, %r10, 4;
    add.u32 %r13, %r13, %r14;
    add.u32 %r13, %r13, %r6;
    mul.wide.u32 %rd7, %r13, 4;
    add.u64 %rd7, %rd5, %rd7;
    mov.f32 %f1, 0f00000000;
    @%p1 ld.global.f32 %f1, [%rd7];
    abs.f32 %f2, %f1;                // |x|

    // Half-warp amax reduction (stays strictly inside 0..15 or 16..31)
    mov.f32 %f3, %f2;
    shfl.sync.bfly.b32 %f4, %f3, 8, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 4, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 2, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 1, 31, 0xffffffff; max.f32 %f3, %f3, %f4;

    // Guard amax > 0 && finite
    setp.gt.f32 %p2, %f3, 0f00000000;
    setp.lt.f32 %p3, %f3, 0f7F800000;
    and.pred %p2, %p2, %p3;          // valid_nonzero

    mov.u32 %r15, 0;                 // eb (E4M3fn scale byte)
    mov.u32 %r16, 0;                 // nib (4-bit E2M1)
    @!%p2 bra KVNV_PACK;

    // s = clamp(amax / 6.0, 2^-9, 448.0)
    div.rn.f32 %f5, %f3, 0f40C00000;
    max.f32 %f5, %f5, 0f3B000000;    // 2^-9
    min.f32 %f5, %f5, 0f43E00000;    // 448.0

    mov.b32 %r17, %f5;
    shr.u32 %r18, %r17, 23; and.b32 %r18, %r18, 0xff; // f_exp
    setp.lt.u32 %p4, %r18, 121;      // subnormal E4M3 (< 2^-6)?
    @%p4 mul.f32 %f6, %f5, 0f44000000; // * 512.0
    @%p4 cvt.rni.u32.f32 %r15, %f6;
    @%p4 max.u32 %r15, %r15, 1;
    @!%p4 sub.u32 %r19, %r18, 120;
    @!%p4 and.b32 %r20, %r17, 0x7fffff;
    @!%p4 shr.u32 %r21, %r20, 20;
    @!%p4 and.b32 %r21, %r21, 1;
    @!%p4 add.u32 %r20, %r20, 0x0007ffff;
    @!%p4 add.u32 %r20, %r20, %r21;
    @!%p4 shr.u32 %r20, %r20, 20;
    @!%p4 shl.b32 %r15, %r19, 3;
    @!%p4 add.u32 %r15, %r15, %r20;
    min.u32 %r15, %r15, 0x7e;        // 0x7f Inf/NaN guard!

    // Decode exact representable E4M3fn scale back to f32
    shr.u32 %r22, %r15, 3;
    and.b32 %r23, %r15, 7;
    setp.eq.u32 %p5, %r22, 0;
    @%p5 cvt.rn.f32.u32 %f7, %r23;
    @%p5 mul.f32 %f7, %f7, 0f3B000000;
    @!%p5 add.u32 %r24, %r22, 120;
    @!%p5 shl.b32 %r24, %r24, 23;
    @!%p5 shl.b32 %r25, %r23, 20;
    @!%p5 or.b32 %r24, %r24, %r25;
    @!%p5 mov.b32 %f7, %r24;

    // Quantize |x| / scale -> E2M1 mag 0..7 via 7 exact midpoints
    div.rn.f32 %f8, %f2, %f7;
    mov.u32 %r26, 0;
    setp.ge.f32 %p4, %f8, 0f3E800000; @%p4 add.u32 %r26, %r26, 1; // 0.25
    setp.ge.f32 %p4, %f8, 0f3F400000; @%p4 add.u32 %r26, %r26, 1; // 0.75
    setp.ge.f32 %p4, %f8, 0f3FA00000; @%p4 add.u32 %r26, %r26, 1; // 1.25
    setp.ge.f32 %p4, %f8, 0f3FE00000; @%p4 add.u32 %r26, %r26, 1; // 1.75
    setp.ge.f32 %p4, %f8, 0f40200000; @%p4 add.u32 %r26, %r26, 1; // 2.50
    setp.ge.f32 %p4, %f8, 0f40600000; @%p4 add.u32 %r26, %r26, 1; // 3.50
    setp.ge.f32 %p4, %f8, 0f40A00000; @%p4 add.u32 %r26, %r26, 1; // 5.00

    mov.b32 %r27, %f1;
    shr.u32 %r27, %r27, 28;
    and.b32 %r27, %r27, 8;
    setp.eq.u32 %p4, %r26, 0;
    @%p4 mov.u32 %r27, 0;
    or.b32 %r16, %r26, %r27;

KVNV_PACK:
    // Convergent full-warp shuffle: even lanes get odd partner's nibble
    shfl.sync.bfly.b32 %r28, %r16, 1, 31, 0xffffffff;
    @!%p1 bra KVNV_RET;

    // dst head offset = (pos * kvh + kh) * (hd/2 + hd/16) (64-bit safe!)
    shr.u32 %r24, %r3, 1;            // hd / 2
    add.u32 %r25, %r24, %r7;         // head_bytes = hd/2 + hd/16
    mul.wide.u32 %rd8, %r12, %r2;
    cvt.u64.u32 %rd9, %r9;
    add.u64 %rd8, %rd8, %rd9;
    cvt.u64.u32 %rd9, %r25;
    mul.lo.u64 %rd8, %rd8, %rd9;
    add.u64 %rd8, %rd6, %rd8;        // dst_head_ptr

    and.b32 %r27, %r6, 1;
    setp.eq.u32 %p4, %r27, 0;
    @!%p4 bra KVNV_RET;
    shl.b32 %r29, %r28, 4;
    or.b32 %r29, %r29, %r16;
    shl.b32 %r27, %r10, 3;           // g * 8
    shr.u32 %r28, %r6, 1;            // lane16 >> 1
    add.u32 %r27, %r27, %r28;
    cvt.u64.u32 %rd9, %r27;
    add.u64 %rd9, %rd8, %rd9;
    st.global.u8 [%rd9], %r29;

    setp.eq.u32 %p5, %r6, 0;
    @!%p5 bra KVNV_RET;
    add.u32 %r27, %r24, %r10;        // hd/2 + g
    cvt.u64.u32 %rd10, %r27;
    add.u64 %rd10, %rd8, %rd10;
    st.global.u8 [%rd10], %r15;
KVNV_RET: ret;
}

// ---- 57. 4-Warp Split-T Online-Softmax Flash-Decoding GQA on 4.5-bit NVFP4 KV Cache ----
// Unpacks 2 E2M1 nibbles/byte in registers via `prmt.b32` over 0x3e3c3800 / 0x46444240 FP16 high-byte LUT!
// grid.x = heads, block.x = 128 (4 warps/head, hd <= 512, hd % 16 == 0)
.visible .entry flash_gqa_decode_nvfp4(
    .param .u64 p_q, .param .u64 p_kvk, .param .u64 p_kvv,
    .param .u64 p_out, .param .u64 p_gate,
    .param .u32 p_heads, .param .u32 p_kvh, .param .u32 p_hd, .param .u32 p_npos, .param .f32 p_scale,
    .param .u32 p_tstart, .param .f32 p_softcap
) {
    .shared .align 4 .f32 fnv_sq[512];
    .shared .align 4 .f32 fnv_sm[4];
    .shared .align 4 .f32 fnv_sl[4];
    .shared .align 4 .f32 fnv_acc[2048];
    .reg .pred %p<7>;
    .reg .b16 %h<3>;
    .reg .u32 %r<34>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [p_q]; ld.param.u64 %rd2, [p_kvk]; ld.param.u64 %rd3, [p_kvv];
    ld.param.u64 %rd4, [p_out]; ld.param.u64 %rd5, [p_gate];
    ld.param.u32 %r1, [p_heads]; ld.param.u32 %r2, [p_kvh]; ld.param.u32 %r3, [p_hd];
    ld.param.u32 %r4, [p_npos]; ld.param.f32 %f15, [p_scale];
    ld.param.u32 %r20, [p_tstart]; ld.param.f32 %f18, [p_softcap];

    mov.u32 %r5, %ctaid.x;           // head h
    mov.u32 %r6, %tid.x;             // tid 0..127
    and.b32 %r7, %r6, 31;            // lane 0..31
    shr.u32 %r8, %r6, 5;             // warp 0..3
    div.u32 %r9, %r1, %r2;           // gqa
    div.u32 %r10, %r5, %r9;          // kh
    shr.u32 %r21, %r3, 1;            // half_hd = hd / 2
    shr.u32 %r22, %r3, 4;            // ng = hd / 16
    add.u32 %r23, %r21, %r22;        // head_bytes = hd/2 + hd/16
    cvt.u64.u32 %rd18, %r21;         // hd/2 as u64

    // Cooperatively load Q[h] into fnv_sq[0..hd]
    mul.wide.u32 %rd6, %r5, %r3; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd1, %rd6;
    mov.u64 %rd8, fnv_sq;
    mov.u32 %r11, %r6;
FNV_LDQ:
    setp.ge.u32 %p1, %r11, %r3; @%p1 bra FNV_ZERO;
    mul.wide.u32 %rd9, %r11, 4;
    add.u64 %rd10, %rd7, %rd9; ld.global.f32 %f1, [%rd10];
    add.u64 %rd10, %rd8, %rd9; st.shared.f32 [%rd10], %f1;
    add.u32 %r11, %r11, 128; bra FNV_LDQ;

FNV_ZERO:
    mov.u64 %rd9, fnv_acc;
    mul.wide.u32 %rd10, %r8, 2048;
    add.u64 %rd11, %rd9, %rd10;
    mov.u32 %r11, %r7;
    mov.f32 %f1, 0f00000000;
FNV_ZLOOP:
    setp.ge.u32 %p1, %r11, %r3; @%p1 bra FNV_START;
    mul.wide.u32 %rd12, %r11, 4; add.u64 %rd12, %rd11, %rd12;
    st.shared.f32 [%rd12], %f1;
    add.u32 %r11, %r11, 32; bra FNV_ZLOOP;

FNV_START:
    bar.sync 0;
    mov.b32 %r32, 0x3e3c3800;        // FP16 high-byte LUT [0.0, 0.5, 1.0, 1.5]
    mov.b32 %r33, 0x46444240;        // FP16 high-byte LUT [2.0, 3.0, 4.0, 6.0]
    setp.gt.f32 %p5, %f18, 0f00000000;
    mov.f32 %f2, 0fFF800000;         // m_w = -inf
    mov.f32 %f3, 0f00000000;         // l_w = 0
    add.u32 %r12, %r8, %r20;         // t = tstart + warp
FNV_TLOOP:
    setp.ge.u32 %p1, %r12, %r4; @%p1 bra FNV_WSAVE;
    mul.wide.u32 %rd12, %r12, %r2;
    cvt.u64.u32 %rd15, %r10;
    add.u64 %rd12, %rd12, %rd15;
    cvt.u64.u32 %rd15, %r23;
    mul.lo.u64 %rd12, %rd12, %rd15;
    add.u64 %rd13, %rd2, %rd12;      // &kv_k[t, kh]
    add.u64 %rd14, %rd3, %rd12;      // &kv_v[t, kh]

    mov.f32 %f4, 0f00000000;         // dot
    mov.u32 %r11, %r7;               // p = byte idx in 0..hd/2
FNV_DOT:
    setp.ge.u32 %p2, %r11, %r21; @%p2 bra FNV_DOT_RED;
    cvt.u64.u32 %rd15, %r11;
    add.u64 %rd16, %rd13, %rd15; ld.global.u8 %r14, [%rd16]; // packed byte
    shr.u32 %r15, %r11, 3;           // g = p >> 3
    cvt.u64.u32 %rd17, %r15;
    add.u64 %rd16, %rd13, %rd18; add.u64 %rd16, %rd16, %rd17;
    ld.global.u8 %r16, [%rd16];      // E4M3fn scale byte
    // Decode E4M3fn scale -> %f5
    and.b32 %r17, %r16, 0x7f;
    setp.eq.u32 %p6, %r17, 0x7f;
    shr.u32 %r18, %r17, 3; and.b32 %r19, %r17, 7;
    setp.eq.u32 %p3, %r18, 0;
    @%p3 cvt.rn.f32.u32 %f5, %r19;
    @%p3 mul.f32 %f5, %f5, 0f3B000000;
    @!%p3 add.u32 %r24, %r18, 120; @!%p3 shl.b32 %r24, %r24, 23;
    @!%p3 shl.b32 %r25, %r19, 20; @!%p3 or.b32 %r24, %r24, %r25;
    @!%p3 mov.b32 %f5, %r24;
    @%p6 mov.f32 %f5, 0f00000000;

    // Unpack 2 E2M1 nibbles via prmt.b32 FP16 high-byte LUT (zero LUT mem reads!)
    and.b32 %r26, %r14, 7;
    shr.u32 %r27, %r14, 4; and.b32 %r27, %r27, 7;
    shl.b32 %r28, %r26, 4; shl.b32 %r29, %r27, 12; or.b32 %r28, %r28, %r29;
    prmt.b32 %r30, %r32, %r33, %r28;
    and.b32 %r26, %r14, 8; shl.b32 %r26, %r26, 12;
    and.b32 %r27, %r14, 0x80; shl.b32 %r27, %r27, 24;
    or.b32 %r30, %r30, %r26; or.b32 %r30, %r30, %r27;
    mov.b32 {%h1, %h2}, %r30;
    cvt.f32.f16 %f6, %h1;
    cvt.f32.f16 %f7, %h2;

    shl.b64 %rd19, %rd15, 3; add.u64 %rd19, %rd8, %rd19; // &fnv_sq[2*p]
    ld.shared.f32 %f10, [%rd19];
    ld.shared.f32 %f11, [%rd19+4];
    mul.f32 %f12, %f6, %f10;
    fma.rn.f32 %f12, %f7, %f11, %f12;
    fma.rn.f32 %f4, %f12, %f5, %f4;
    add.u32 %r11, %r11, 32; bra FNV_DOT;

FNV_DOT_RED:
    shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    mul.f32 %f4, %f4, %f15;
    @!%p5 bra FNV_NOSC;
    div.approx.f32 %f19, %f4, %f18;
    min.f32 %f19, %f19, 0f41a00000; max.f32 %f19, %f19, 0fc1a00000;
    mul.f32 %f19, %f19, 0fc038aa3b; ex2.approx.f32 %f19, %f19;
    sub.f32 %f5, 0f3f800000, %f19; add.f32 %f6, 0f3f800000, %f19;
    div.approx.f32 %f4, %f5, %f6; mul.f32 %f4, %f4, %f18;
FNV_NOSC:
    max.f32 %f7, %f2, %f4;
    setp.gt.f32 %p2, %f3, 0f00000000;
    sub.f32 %f8, %f2, %f7; mul.f32 %f8, %f8, 0f3FB8AA3B; ex2.approx.f32 %f8, %f8;
    selp.f32 %f8, %f8, 0f00000000, %p2;
    sub.f32 %f9, %f4, %f7; mul.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;
    fma.rn.f32 %f3, %f3, %f8, %f9;
    mov.f32 %f2, %f7;

    mov.u32 %r11, %r7;
FNV_VACC:
    setp.ge.u32 %p2, %r11, %r21; @%p2 bra FNV_TNEXT;
    cvt.u64.u32 %rd15, %r11;
    add.u64 %rd16, %rd14, %rd15; ld.global.u8 %r14, [%rd16];
    shr.u32 %r15, %r11, 3;
    cvt.u64.u32 %rd17, %r15;
    add.u64 %rd16, %rd14, %rd18; add.u64 %rd16, %rd16, %rd17;
    ld.global.u8 %r16, [%rd16];
    and.b32 %r17, %r16, 0x7f;
    setp.eq.u32 %p6, %r17, 0x7f;
    shr.u32 %r18, %r17, 3; and.b32 %r19, %r17, 7;
    setp.eq.u32 %p3, %r18, 0;
    @%p3 cvt.rn.f32.u32 %f5, %r19;
    @%p3 mul.f32 %f5, %f5, 0f3B000000;
    @!%p3 add.u32 %r24, %r18, 120; @!%p3 shl.b32 %r24, %r24, 23;
    @!%p3 shl.b32 %r25, %r19, 20; @!%p3 or.b32 %r24, %r24, %r25;
    @!%p3 mov.b32 %f5, %r24;
    @%p6 mov.f32 %f5, 0f00000000;

    and.b32 %r26, %r14, 7;
    shr.u32 %r27, %r14, 4; and.b32 %r27, %r27, 7;
    shl.b32 %r28, %r26, 4; shl.b32 %r29, %r27, 12; or.b32 %r28, %r28, %r29;
    prmt.b32 %r30, %r32, %r33, %r28;
    and.b32 %r26, %r14, 8; shl.b32 %r26, %r26, 12;
    and.b32 %r27, %r14, 0x80; shl.b32 %r27, %r27, 24;
    or.b32 %r30, %r30, %r26; or.b32 %r30, %r30, %r27;
    mov.b32 {%h1, %h2}, %r30;
    cvt.f32.f16 %f6, %h1;
    cvt.f32.f16 %f7, %h2;
    mul.f32 %f20, %f9, %f5;          // beta * scale

    shl.b64 %rd19, %rd15, 3; add.u64 %rd19, %rd11, %rd19; // &fnv_acc[w*512 + 2*p]
    ld.shared.f32 %f10, [%rd19];
    ld.shared.f32 %f11, [%rd19+4];
    mul.f32 %f10, %f10, %f8; fma.rn.f32 %f10, %f20, %f6, %f10;
    mul.f32 %f11, %f11, %f8; fma.rn.f32 %f11, %f20, %f7, %f11;
    st.shared.f32 [%rd19], %f10;
    st.shared.f32 [%rd19+4], %f11;
    add.u32 %r11, %r11, 32; bra FNV_VACC;

FNV_TNEXT:
    add.u32 %r12, %r12, 4; bra FNV_TLOOP;

FNV_WSAVE:
    setp.eq.u32 %p1, %r7, 0; @!%p1 bra FNV_MERGE;
    mov.u64 %rd12, fnv_sm; mov.u64 %rd13, fnv_sl;
    mul.wide.u32 %rd14, %r8, 4;
    add.u64 %rd12, %rd12, %rd14; st.shared.f32 [%rd12], %f2;
    add.u64 %rd13, %rd13, %rd14; st.shared.f32 [%rd13], %f3;
FNV_MERGE:
    bar.sync 0;
    setp.ne.u32 %p1, %r8, 0; @%p1 bra FNV_RET;

    mov.u64 %rd12, fnv_sm; mov.u64 %rd13, fnv_sl;
    ld.shared.f32 %f2, [%rd12];    ld.shared.f32 %f6, [%rd13];
    ld.shared.f32 %f3, [%rd12+4];  ld.shared.f32 %f7, [%rd13+4];
    ld.shared.f32 %f4, [%rd12+8];  ld.shared.f32 %f8, [%rd13+8];
    ld.shared.f32 %f5, [%rd12+12]; ld.shared.f32 %f9, [%rd13+12];
    max.f32 %f10, %f2, %f3; max.f32 %f11, %f4, %f5; max.f32 %f10, %f10, %f11;

    setp.gt.f32 %p2, %f6, 0f00000000; sub.f32 %f11, %f2, %f10; mul.f32 %f11, %f11, 0f3FB8AA3B; ex2.approx.f32 %f11, %f11; selp.f32 %f11, %f11, 0f00000000, %p2;
    setp.gt.f32 %p2, %f7, 0f00000000; sub.f32 %f12, %f3, %f10; mul.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; selp.f32 %f12, %f12, 0f00000000, %p2;
    setp.gt.f32 %p2, %f8, 0f00000000; sub.f32 %f13, %f4, %f10; mul.f32 %f13, %f13, 0f3FB8AA3B; ex2.approx.f32 %f13, %f13; selp.f32 %f13, %f13, 0f00000000, %p2;
    setp.gt.f32 %p2, %f9, 0f00000000; sub.f32 %f14, %f5, %f10; mul.f32 %f14, %f14, 0f3FB8AA3B; ex2.approx.f32 %f14, %f14; selp.f32 %f14, %f14, 0f00000000, %p2;

    mul.f32 %f16, %f6, %f11;
    fma.rn.f32 %f16, %f7, %f12, %f16;
    fma.rn.f32 %f16, %f8, %f13, %f16;
    fma.rn.f32 %f16, %f9, %f14, %f16;
    setp.gt.f32 %p2, %f16, 0f00000000;
    @%p2 rcp.approx.f32 %f16, %f16;
    @!%p2 mov.f32 %f16, 0f00000000;

    add.u64 %rd14, %rd4, %rd6;
    setp.ne.u64 %p3, %rd5, 0;
    add.u64 %rd15, %rd5, %rd6;
    mov.u32 %r11, %r7;
FNV_OUT:
    setp.ge.u32 %p2, %r11, %r3; @%p2 bra FNV_RET;
    mul.wide.u32 %rd16, %r11, 4;
    add.u64 %rd17, %rd9, %rd16;
    ld.shared.f32 %f2, [%rd17];
    ld.shared.f32 %f3, [%rd17+2048];
    ld.shared.f32 %f4, [%rd17+4096];
    ld.shared.f32 %f5, [%rd17+6144];
    mul.f32 %f17, %f2, %f11;
    fma.rn.f32 %f17, %f3, %f12, %f17;
    fma.rn.f32 %f17, %f4, %f13, %f17;
    fma.rn.f32 %f17, %f5, %f14, %f17;
    mul.f32 %f17, %f17, %f16;
    @!%p3 bra FNV_ST;
    add.u64 %rd17, %rd15, %rd16;
    ld.global.f32 %f2, [%rd17];
    mul.f32 %f2, %f2, 0fBFB8AA3B; ex2.approx.f32 %f2, %f2; add.f32 %f2, %f2, 0f3F800000;
    rcp.approx.f32 %f2, %f2; mul.f32 %f17, %f17, %f2;
FNV_ST:
    add.u64 %rd17, %rd14, %rd16;
    st.global.f32 [%rd17], %f17;
    add.u32 %r11, %r11, 32; bra FNV_OUT;
FNV_RET: ret;
}

// ---- 56. IQ2_XXS GEMV (dtype 16, 256 el / 66B: f16 d, 8 x [4B grid_idx + u32 aux]) ----
.visible .entry gemv_iq2_xxs(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra IQ2XXS_RET;

    mov.u32 %r8, %ctaid.y; shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 66; mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r11, %r4, 2;           // ib = lane >> 2 (0..7)
    and.b32 %r12, %r4, 3;           // l  = lane & 3  (0..3)
    mul.lo.u32 %r13, %r12, 7;       // 7 * l
    shl.b32 %r15, %r11, 3;
    add.u32 %r16, %r15, 2;
    add.u32 %r16, %r16, %r12;
    cvt.u64.u32 %rd12, %r16;        // 2 + ib * 8 + l
    add.u32 %r17, %r15, 6;
    cvt.u64.u32 %rd13, %r17;        // 6 + ib * 8 (even -> 2B aligned!)
    shl.b32 %r17, %r4, 5;
    cvt.u64.u32 %rd14, %r17;        // lane * 32 bytes (8 floats)
    mov.u64 %rd15, g_iq_tables;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r14, 0;
IQ2XXS_BLK:
    setp.ge.u32 %p2, %r14, %r9; @%p2 bra IQ2XXS_RED;
    mul.wide.u32 %rd8, %r14, 66; add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9]; cvt.f32.f16 %f2, %h1;
    add.u64 %rd10, %rd9, %rd12; ld.global.u8 %r18, [%rd10];
    add.u64 %rd10, %rd9, %rd13;
    ld.global.u16 %r19, [%rd10]; ld.global.u16 %r20, [%rd10+2];
    shl.b32 %r20, %r20, 16; or.b32 %r19, %r19, %r20;

    shr.u32 %r23, %r19, 28; shl.b32 %r23, %r23, 1; add.u32 %r23, %r23, 1;
    cvt.rn.f32.u32 %f3, %r23; mul.f32 %f3, %f3, 0f3E000000; mul.f32 %f3, %f3, %f2;

    shr.u32 %r23, %r19, %r13; and.b32 %r23, %r23, 127;
    add.u32 %r23, %r23, 33792; cvt.u64.u32 %rd16, %r23; add.u64 %rd16, %rd15, %rd16;
    ld.global.u8 %r22, [%rd16];

    shl.b32 %r18, %r18, 3; cvt.u64.u32 %rd16, %r18; add.u64 %rd16, %rd15, %rd16;
    ld.global.u32 %r20, [%rd16]; ld.global.u32 %r21, [%rd16+4];

    mul.wide.u32 %rd17, %r14, 1024;
    add.u64 %rd17, %rd17, %rd14; add.u64 %rd17, %rd7, %rd17;
    ld.global.f32 %f6,  [%rd17];    ld.global.f32 %f7,  [%rd17+4];
    ld.global.f32 %f8,  [%rd17+8];  ld.global.f32 %f9,  [%rd17+12];
    ld.global.f32 %f10, [%rd17+16]; ld.global.f32 %f11, [%rd17+20];
    ld.global.f32 %f12, [%rd17+24]; ld.global.f32 %f13, [%rd17+28];

    and.b32 %r24, %r20, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 31; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    mul.f32 %f4, %f5, %f6;
    shr.u32 %r24, %r20, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 30; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f7, %f4;
    shr.u32 %r24, %r20, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 29; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f8, %f4;
    shr.u32 %r24, %r20, 24; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 28; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f9, %f4;
    and.b32 %r24, %r21, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 27; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f10, %f4;
    shr.u32 %r24, %r21, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 26; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f11, %f4;
    shr.u32 %r24, %r21, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 25; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f12, %f4;
    shr.u32 %r24, %r21, 24; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 24; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f13, %f4;

    fma.rn.f32 %f1, %f4, %f3, %f1;
    add.u32 %r14, %r14, 1; bra IQ2XXS_BLK;
IQ2XXS_RED:
    shfl.sync.bfly.b32 %f14, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    setp.ne.u32 %p3, %r4, 0; @%p3 bra IQ2XXS_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
IQ2XXS_RET: ret;
}

// ---- 57. IQ2_XS GEMV (dtype 17, 256 el / 74B: f16 d, 32 x u16 qs, 8B scales) ----
.visible .entry gemv_iq2_xs(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra IQ2XS_RET;

    mov.u32 %r8, %ctaid.y; shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 74; mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r11, %r4, 2;           // ib = lane >> 2
    and.b32 %r12, %r4, 3;           // l  = lane & 3
    shr.u32 %r13, %r12, 1;
    shl.b32 %r13, %r13, 2;          // sc_shift = (l >> 1) * 4 (0 or 4)
    shl.b32 %r15, %r4, 1;
    add.u32 %r15, %r15, 2;
    cvt.u64.u32 %rd12, %r15;        // 2 + lane * 2 (even -> 2B aligned!)
    add.u32 %r16, %r11, 66;
    cvt.u64.u32 %rd13, %r16;        // 66 + ib
    shl.b32 %r17, %r4, 5;
    cvt.u64.u32 %rd14, %r17;        // lane * 32 bytes
    mov.u64 %rd15, g_iq_tables;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r14, 0;
IQ2XS_BLK:
    setp.ge.u32 %p2, %r14, %r9; @%p2 bra IQ2XS_RED;
    mul.wide.u32 %rd8, %r14, 74; add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9]; cvt.f32.f16 %f2, %h1;
    add.u64 %rd10, %rd9, %rd12; ld.global.u16 %r18, [%rd10];
    add.u64 %rd10, %rd9, %rd13; ld.global.u8 %r19, [%rd10];

    shr.u32 %r19, %r19, %r13; and.b32 %r19, %r19, 15;
    shl.b32 %r19, %r19, 1; add.u32 %r19, %r19, 1;
    cvt.rn.f32.u32 %f3, %r19; mul.f32 %f3, %f3, 0f3E000000; mul.f32 %f3, %f3, %f2;

    shr.u32 %r23, %r18, 9; add.u32 %r23, %r23, 33792;
    cvt.u64.u32 %rd16, %r23; add.u64 %rd16, %rd15, %rd16;
    ld.global.u8 %r22, [%rd16];

    and.b32 %r18, %r18, 511; shl.b32 %r18, %r18, 3; add.u32 %r18, %r18, 2048;
    cvt.u64.u32 %rd16, %r18; add.u64 %rd16, %rd15, %rd16;
    ld.global.u32 %r20, [%rd16]; ld.global.u32 %r21, [%rd16+4];

    mul.wide.u32 %rd17, %r14, 1024;
    add.u64 %rd17, %rd17, %rd14; add.u64 %rd17, %rd7, %rd17;
    ld.global.f32 %f6,  [%rd17];    ld.global.f32 %f7,  [%rd17+4];
    ld.global.f32 %f8,  [%rd17+8];  ld.global.f32 %f9,  [%rd17+12];
    ld.global.f32 %f10, [%rd17+16]; ld.global.f32 %f11, [%rd17+20];
    ld.global.f32 %f12, [%rd17+24]; ld.global.f32 %f13, [%rd17+28];

    and.b32 %r24, %r20, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 31; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    mul.f32 %f4, %f5, %f6;
    shr.u32 %r24, %r20, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 30; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f7, %f4;
    shr.u32 %r24, %r20, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 29; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f8, %f4;
    shr.u32 %r24, %r20, 24; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 28; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f9, %f4;
    and.b32 %r24, %r21, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 27; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f10, %f4;
    shr.u32 %r24, %r21, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 26; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f11, %f4;
    shr.u32 %r24, %r21, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 25; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f12, %f4;
    shr.u32 %r24, %r21, 24; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 24; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f13, %f4;

    fma.rn.f32 %f1, %f4, %f3, %f1;
    add.u32 %r14, %r14, 1; bra IQ2XS_BLK;
IQ2XS_RED:
    shfl.sync.bfly.b32 %f14, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    setp.ne.u32 %p3, %r4, 0; @%p3 bra IQ2XS_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
IQ2XS_RET: ret;
}

// ---- 58. IQ3_XXS GEMV (dtype 18, 256 el / 98B: f16 d, 64B qs, 8 x u32 signs_scales) ----
.visible .entry gemv_iq3_xxs(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra IQ3XXS_RET;

    mov.u32 %r8, %ctaid.y; shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 98; mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r11, %r4, 2;           // ib = lane >> 2
    and.b32 %r12, %r4, 3;           // l  = lane & 3
    mul.lo.u32 %r13, %r12, 7;       // 7 * l
    shl.b32 %r15, %r4, 1;
    add.u32 %r15, %r15, 2;
    cvt.u64.u32 %rd12, %r15;        // 2 + lane * 2 (even -> 2B aligned!)
    shl.b32 %r16, %r11, 2;
    add.u32 %r16, %r16, 66;
    cvt.u64.u32 %rd13, %r16;        // 66 + ib * 4 (even -> 2B aligned!)
    shl.b32 %r17, %r4, 5;
    cvt.u64.u32 %rd14, %r17;        // lane * 32 bytes
    mov.u64 %rd15, g_iq_tables;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r14, 0;
IQ3XXS_BLK:
    setp.ge.u32 %p2, %r14, %r9; @%p2 bra IQ3XXS_RED;
    mul.wide.u32 %rd8, %r14, 98; add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9]; cvt.f32.f16 %f2, %h1;
    add.u64 %rd10, %rd9, %rd12; ld.global.u16 %r18, [%rd10];
    add.u64 %rd10, %rd9, %rd13;
    ld.global.u16 %r19, [%rd10]; ld.global.u16 %r20, [%rd10+2];
    shl.b32 %r20, %r20, 16; or.b32 %r19, %r19, %r20;

    shr.u32 %r23, %r19, 28; shl.b32 %r23, %r23, 1; add.u32 %r23, %r23, 1;
    cvt.rn.f32.u32 %f3, %r23; mul.f32 %f3, %f3, 0f3E800000; mul.f32 %f3, %f3, %f2;

    shr.u32 %r23, %r19, %r13; and.b32 %r23, %r23, 127;
    add.u32 %r23, %r23, 33792; cvt.u64.u32 %rd16, %r23; add.u64 %rd16, %rd15, %rd16;
    ld.global.u8 %r22, [%rd16];

    and.b32 %r23, %r18, 255; shl.b32 %r23, %r23, 2; add.u32 %r23, %r23, 14336;
    cvt.u64.u32 %rd16, %r23; add.u64 %rd16, %rd15, %rd16;
    ld.global.u32 %r20, [%rd16];
    shr.u32 %r23, %r18, 8; shl.b32 %r23, %r23, 2; add.u32 %r23, %r23, 14336;
    cvt.u64.u32 %rd16, %r23; add.u64 %rd16, %rd15, %rd16;
    ld.global.u32 %r21, [%rd16];

    mul.wide.u32 %rd17, %r14, 1024;
    add.u64 %rd17, %rd17, %rd14; add.u64 %rd17, %rd7, %rd17;
    ld.global.f32 %f6,  [%rd17];    ld.global.f32 %f7,  [%rd17+4];
    ld.global.f32 %f8,  [%rd17+8];  ld.global.f32 %f9,  [%rd17+12];
    ld.global.f32 %f10, [%rd17+16]; ld.global.f32 %f11, [%rd17+20];
    ld.global.f32 %f12, [%rd17+24]; ld.global.f32 %f13, [%rd17+28];

    and.b32 %r24, %r20, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 31; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    mul.f32 %f4, %f5, %f6;
    shr.u32 %r24, %r20, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 30; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f7, %f4;
    shr.u32 %r24, %r20, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 29; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f8, %f4;
    shr.u32 %r24, %r20, 24; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 28; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f9, %f4;
    and.b32 %r24, %r21, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 27; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f10, %f4;
    shr.u32 %r24, %r21, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 26; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f11, %f4;
    shr.u32 %r24, %r21, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 25; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f12, %f4;
    shr.u32 %r24, %r21, 24; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 24; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f13, %f4;

    fma.rn.f32 %f1, %f4, %f3, %f1;
    add.u32 %r14, %r14, 1; bra IQ3XXS_BLK;
IQ3XXS_RED:
    shfl.sync.bfly.b32 %f14, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    setp.ne.u32 %p3, %r4, 0; @%p3 bra IQ3XXS_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
IQ3XXS_RET: ret;
}

// ---- 59. IQ1_S GEMV (dtype 19, 256 el / 50B: f16 d, 32B qs, 8 x u16 qh) ----
.visible .entry gemv_iq1_s(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .s32 %s<3>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra IQ1S_RET;

    mov.u32 %r8, %ctaid.y; shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 50; mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r11, %r4, 2;           // ib = lane >> 2
    and.b32 %r12, %r4, 3;           // l  = lane & 3
    mul.lo.u32 %r13, %r12, 3;       // 3 * l
    add.u32 %r15, %r4, 2;
    cvt.u64.u32 %rd12, %r15;        // 2 + lane
    shl.b32 %r16, %r11, 1;
    add.u32 %r16, %r16, 34;
    cvt.u64.u32 %rd13, %r16;        // 34 + ib * 2 (even -> 2B aligned!)
    shl.b32 %r17, %r4, 5;
    cvt.u64.u32 %rd14, %r17;        // lane * 32 bytes
    mov.u64 %rd15, g_iq_tables;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r14, 0;
IQ1S_BLK:
    setp.ge.u32 %p2, %r14, %r9; @%p2 bra IQ1S_RED;
    mul.wide.u32 %rd8, %r14, 50; add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9]; cvt.f32.f16 %f2, %h1;
    add.u64 %rd10, %rd9, %rd12; ld.global.u8 %r18, [%rd10];
    add.u64 %rd10, %rd9, %rd13; ld.global.u16 %r19, [%rd10];

    shr.u32 %r23, %r19, 12; and.b32 %r23, %r23, 7;
    shl.b32 %r23, %r23, 1; add.u32 %r23, %r23, 1;
    cvt.rn.f32.u32 %f3, %r23; mul.f32 %f3, %f3, 0f3E000000; mul.f32 %f3, %f3, %f2;

    shr.u32 %r22, %r19, 15; shl.b32 %r22, %r22, 1; add.u32 %r22, %r22, 7;
    mov.b32 %s2, %r22;              // sub8 = 9 if (qh & 0x8000) else 7

    shr.u32 %r23, %r19, %r13; and.b32 %r23, %r23, 7; shl.b32 %r23, %r23, 8;
    or.b32 %r18, %r18, %r23;
    shl.b32 %r18, %r18, 3; add.u32 %r18, %r18, 17408;
    cvt.u64.u32 %rd16, %r18; add.u64 %rd16, %rd15, %rd16;
    ld.global.u32 %r20, [%rd16]; ld.global.u32 %r21, [%rd16+4];

    mul.wide.u32 %rd17, %r14, 1024;
    add.u64 %rd17, %rd17, %rd14; add.u64 %rd17, %rd7, %rd17;
    ld.global.f32 %f6,  [%rd17];    ld.global.f32 %f7,  [%rd17+4];
    ld.global.f32 %f8,  [%rd17+8];  ld.global.f32 %f9,  [%rd17+12];
    ld.global.f32 %f10, [%rd17+16]; ld.global.f32 %f11, [%rd17+20];
    ld.global.f32 %f12, [%rd17+24]; ld.global.f32 %f13, [%rd17+28];

    and.b32 %r24, %r20, 255; shl.b32 %r24, %r24, 3; mov.b32 %s1, %r24; sub.s32 %s1, %s1, %s2; cvt.rn.f32.s32 %f5, %s1; mul.f32 %f4, %f5, %f6;
    shr.u32 %r24, %r20, 8;  and.b32 %r24, %r24, 255; shl.b32 %r24, %r24, 3; mov.b32 %s1, %r24; sub.s32 %s1, %s1, %s2; cvt.rn.f32.s32 %f5, %s1; fma.rn.f32 %f4, %f5, %f7, %f4;
    shr.u32 %r24, %r20, 16; and.b32 %r24, %r24, 255; shl.b32 %r24, %r24, 3; mov.b32 %s1, %r24; sub.s32 %s1, %s1, %s2; cvt.rn.f32.s32 %f5, %s1; fma.rn.f32 %f4, %f5, %f8, %f4;
    shr.u32 %r24, %r20, 24; shl.b32 %r24, %r24, 3; mov.b32 %s1, %r24; sub.s32 %s1, %s1, %s2; cvt.rn.f32.s32 %f5, %s1; fma.rn.f32 %f4, %f5, %f9, %f4;
    and.b32 %r24, %r21, 255; shl.b32 %r24, %r24, 3; mov.b32 %s1, %r24; sub.s32 %s1, %s1, %s2; cvt.rn.f32.s32 %f5, %s1; fma.rn.f32 %f4, %f5, %f10, %f4;
    shr.u32 %r24, %r21, 8;  and.b32 %r24, %r24, 255; shl.b32 %r24, %r24, 3; mov.b32 %s1, %r24; sub.s32 %s1, %s1, %s2; cvt.rn.f32.s32 %f5, %s1; fma.rn.f32 %f4, %f5, %f11, %f4;
    shr.u32 %r24, %r21, 16; and.b32 %r24, %r24, 255; shl.b32 %r24, %r24, 3; mov.b32 %s1, %r24; sub.s32 %s1, %s1, %s2; cvt.rn.f32.s32 %f5, %s1; fma.rn.f32 %f4, %f5, %f12, %f4;
    shr.u32 %r24, %r21, 24; shl.b32 %r24, %r24, 3; mov.b32 %s1, %r24; sub.s32 %s1, %s1, %s2; cvt.rn.f32.s32 %f5, %s1; fma.rn.f32 %f4, %f5, %f13, %f4;

    fma.rn.f32 %f1, %f4, %f3, %f1;
    add.u32 %r14, %r14, 1; bra IQ1S_BLK;
IQ1S_RED:
    shfl.sync.bfly.b32 %f14, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    setp.ne.u32 %p3, %r4, 0; @%p3 bra IQ1S_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
IQ1S_RET: ret;
}

// ---- 60. IQ3_S GEMV (dtype 21, 256 el / 110B: f16 d, 64B qs, 8B qh, 32B signs, 4B scales) ----
.visible .entry gemv_iq3_s(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra IQ3S_RET;

    mov.u32 %r8, %ctaid.y; shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 110; mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r11, %r4, 2;           // ib = lane >> 2
    and.b32 %r12, %r4, 3;           // l  = lane & 3
    shl.b32 %r13, %r12, 1;
    mov.u32 %r15, 8; sub.u32 %r15, %r15, %r13; // sh1 = 8 - 2*l
    mov.u32 %r16, 7; sub.u32 %r16, %r16, %r13; // sh2 = 7 - 2*l
    and.b32 %r13, %r11, 1; shl.b32 %r13, %r13, 2; // sc_shift = (ib & 1) * 4

    shl.b32 %r17, %r4, 1; add.u32 %r17, %r17, 2;
    cvt.u64.u32 %rd12, %r17;        // 2 + lane * 2 (even -> 2B aligned!)
    add.u32 %r17, %r11, 66;
    cvt.u64.u32 %rd13, %r17;        // 66 + ib
    mov.u64 %rd15, g_iq_tables;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r14, 0;
IQ3S_BLK:
    setp.ge.u32 %p2, %r14, %r9; @%p2 bra IQ3S_RED;
    mul.wide.u32 %rd8, %r14, 110; add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9]; cvt.f32.f16 %f2, %h1;
    add.u64 %rd10, %rd9, %rd12; ld.global.u16 %r18, [%rd10];
    add.u64 %rd10, %rd9, %rd13; ld.global.u8 %r19, [%rd10];

    add.u32 %r17, %r4, 74; cvt.u64.u32 %rd10, %r17; add.u64 %rd10, %rd9, %rd10;
    ld.global.u8 %r22, [%rd10];

    shr.u32 %r17, %r11, 1; add.u32 %r17, %r17, 106; cvt.u64.u32 %rd10, %r17; add.u64 %rd10, %rd9, %rd10;
    ld.global.u8 %r23, [%rd10];
    shr.u32 %r23, %r23, %r13; and.b32 %r23, %r23, 15;
    shl.b32 %r23, %r23, 1; add.u32 %r23, %r23, 1;
    cvt.rn.f32.u32 %f3, %r23; mul.f32 %f3, %f3, %f2;

    and.b32 %r23, %r18, 255; shl.b32 %r24, %r19, %r15; and.b32 %r24, %r24, 256; or.b32 %r23, %r23, %r24;
    shl.b32 %r23, %r23, 2; add.u32 %r23, %r23, 15360;
    cvt.u64.u32 %rd16, %r23; add.u64 %rd16, %rd15, %rd16;
    ld.global.u32 %r20, [%rd16];

    shr.u32 %r23, %r18, 8; shl.b32 %r24, %r19, %r16; and.b32 %r24, %r24, 256; or.b32 %r23, %r23, %r24;
    shl.b32 %r23, %r23, 2; add.u32 %r23, %r23, 15360;
    cvt.u64.u32 %rd16, %r23; add.u64 %rd16, %rd15, %rd16;
    ld.global.u32 %r21, [%rd16];

    mul.wide.u32 %rd17, %r14, 1024; shl.b32 %r17, %r4, 5; cvt.u64.u32 %rd16, %r17;
    add.u64 %rd17, %rd17, %rd16; add.u64 %rd17, %rd7, %rd17;
    ld.global.f32 %f6,  [%rd17];    ld.global.f32 %f7,  [%rd17+4];
    ld.global.f32 %f8,  [%rd17+8];  ld.global.f32 %f9,  [%rd17+12];
    ld.global.f32 %f10, [%rd17+16]; ld.global.f32 %f11, [%rd17+20];
    ld.global.f32 %f12, [%rd17+24]; ld.global.f32 %f13, [%rd17+28];

    and.b32 %r24, %r20, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 31; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    mul.f32 %f4, %f5, %f6;
    shr.u32 %r24, %r20, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 30; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f7, %f4;
    shr.u32 %r24, %r20, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 29; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f8, %f4;
    shr.u32 %r24, %r20, 24; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 28; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f9, %f4;
    and.b32 %r24, %r21, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 27; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f10, %f4;
    shr.u32 %r24, %r21, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 26; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f11, %f4;
    shr.u32 %r24, %r21, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 25; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f12, %f4;
    shr.u32 %r24, %r21, 24; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 24; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f13, %f4;

    fma.rn.f32 %f1, %f4, %f3, %f1;
    add.u32 %r14, %r14, 1; bra IQ3S_BLK;
IQ3S_RED:
    shfl.sync.bfly.b32 %f14, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    setp.ne.u32 %p3, %r4, 0; @%p3 bra IQ3S_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
IQ3S_RET: ret;
}

// ---- 61. IQ2_S GEMV (dtype 22, 256 el / 82B: f16 d, 32B qs, 32B signs, 8B qh, 8B scales) ----
.visible .entry gemv_iq2_s(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra IQ2S_RET;

    mov.u32 %r8, %ctaid.y; shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 82; mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r11, %r4, 2;           // ib = lane >> 2
    and.b32 %r12, %r4, 3;           // l  = lane & 3
    shr.u32 %r13, %r12, 1;
    shl.b32 %r13, %r13, 2;          // sc_shift = (l >> 1) * 4
    shl.b32 %r15, %r12, 1;
    mov.u32 %r16, 8; sub.u32 %r15, %r16, %r15; // qh_shift = 8 - 2*l

    add.u32 %r17, %r4, 2;  cvt.u64.u32 %rd12, %r17; // 2 + lane
    add.u32 %r17, %r4, 34; cvt.u64.u32 %rd13, %r17; // 34 + lane
    shl.b32 %r17, %r4, 5;  cvt.u64.u32 %rd14, %r17; // lane * 32 bytes
    mov.u64 %rd15, g_iq_tables;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r14, 0;
IQ2S_BLK:
    setp.ge.u32 %p2, %r14, %r9; @%p2 bra IQ2S_RED;
    mul.wide.u32 %rd8, %r14, 82; add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9]; cvt.f32.f16 %f2, %h1;
    add.u64 %rd10, %rd9, %rd12; ld.global.u8 %r18, [%rd10];
    add.u64 %rd10, %rd9, %rd13; ld.global.u8 %r22, [%rd10];

    add.u32 %r17, %r11, 66; cvt.u64.u32 %rd10, %r17; add.u64 %rd10, %rd9, %rd10;
    ld.global.u8 %r19, [%rd10];
    add.u32 %r17, %r11, 74; cvt.u64.u32 %rd10, %r17; add.u64 %rd10, %rd9, %rd10;
    ld.global.u8 %r23, [%rd10];

    shr.u32 %r23, %r23, %r13; and.b32 %r23, %r23, 15;
    shl.b32 %r23, %r23, 1; add.u32 %r23, %r23, 1;
    cvt.rn.f32.u32 %f3, %r23; mul.f32 %f3, %f3, 0f3E000000; mul.f32 %f3, %f3, %f2;

    shl.b32 %r19, %r19, %r15; and.b32 %r19, %r19, 0x300; or.b32 %r18, %r18, %r19;
    shl.b32 %r18, %r18, 3; add.u32 %r18, %r18, 6144;
    cvt.u64.u32 %rd16, %r18; add.u64 %rd16, %rd15, %rd16;
    ld.global.u32 %r20, [%rd16]; ld.global.u32 %r21, [%rd16+4];

    mul.wide.u32 %rd17, %r14, 1024;
    add.u64 %rd17, %rd17, %rd14; add.u64 %rd17, %rd7, %rd17;
    ld.global.f32 %f6,  [%rd17];    ld.global.f32 %f7,  [%rd17+4];
    ld.global.f32 %f8,  [%rd17+8];  ld.global.f32 %f9,  [%rd17+12];
    ld.global.f32 %f10, [%rd17+16]; ld.global.f32 %f11, [%rd17+20];
    ld.global.f32 %f12, [%rd17+24]; ld.global.f32 %f13, [%rd17+28];

    and.b32 %r24, %r20, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 31; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    mul.f32 %f4, %f5, %f6;
    shr.u32 %r24, %r20, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 30; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f7, %f4;
    shr.u32 %r24, %r20, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 29; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f8, %f4;
    shr.u32 %r24, %r20, 24; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 28; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f9, %f4;
    and.b32 %r24, %r21, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 27; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f10, %f4;
    shr.u32 %r24, %r21, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 26; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f11, %f4;
    shr.u32 %r24, %r21, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 25; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f12, %f4;
    shr.u32 %r24, %r21, 24; cvt.rn.f32.u32 %f5, %r24;
    shl.b32 %r25, %r22, 24; and.b32 %r25, %r25, 0x80000000; mov.b32 %r26, %f5; xor.b32 %r26, %r26, %r25; mov.b32 %f5, %r26;
    fma.rn.f32 %f4, %f5, %f13, %f4;

    fma.rn.f32 %f1, %f4, %f3, %f1;
    add.u32 %r14, %r14, 1; bra IQ2S_BLK;
IQ2S_RED:
    shfl.sync.bfly.b32 %f14, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    setp.ne.u32 %p3, %r4, 0; @%p3 bra IQ2S_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
IQ2S_RET: ret;
}

// ---- 62. IQ1_M GEMV (dtype 29, 256 el / 56B: 32B qs, 16B qh, 4 x u16 scales+dh) ----
.visible .entry gemv_iq1_m(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b16 %h<3>;
    .reg .s32 %s<3>;
    .reg .u32 %r<30>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows]; ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra IQ1M_RET;

    mov.u32 %r8, %ctaid.y; shr.u32 %r9, %r2, 8;
    mul.lo.u32 %r10, %r9, 56; mul.wide.u32 %rd4, %r7, %r10; add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r8, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd2, %rd6;

    shr.u32 %r11, %r4, 2;           // ib = lane >> 2
    and.b32 %r12, %r4, 3;           // l  = lane & 3
    and.b32 %r13, %r11, 1; mul.lo.u32 %r13, %r13, 6;
    shr.u32 %r15, %r12, 1; mul.lo.u32 %r16, %r15, 3;
    add.u32 %r13, %r13, %r16;       // sc_shift = 6 * (ib & 1) + 3 * (l >> 1)
    and.b32 %r16, %r12, 1; shl.b32 %r16, %r16, 2; // qh_nib_shift = 4 * (l & 1)

    cvt.u64.u32 %rd12, %r4;         // qs offset = lane
    shl.b32 %r17, %r11, 1; add.u32 %r17, %r17, 32; add.u32 %r17, %r17, %r15;
    cvt.u64.u32 %rd13, %r17;        // qh byte offset = 32 + ib*2 + (l >> 1)
    shr.u32 %r17, %r11, 1; shl.b32 %r17, %r17, 1; add.u32 %r17, %r17, 48;
    cvt.u64.u32 %rd14, %r17;        // sc u16 offset = 48 + (ib >> 1) * 2 (even -> 2B aligned!)
    mov.u64 %rd15, g_iq_tables;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r14, 0;
IQ1M_BLK:
    setp.ge.u32 %p2, %r14, %r9; @%p2 bra IQ1M_RED;
    mul.wide.u32 %rd8, %r14, 56; add.u64 %rd9, %rd5, %rd8;

    ld.global.u16 %r25, [%rd9+48]; ld.global.u16 %r26, [%rd9+50];
    ld.global.u16 %r27, [%rd9+52]; ld.global.u16 %r28, [%rd9+54];
    shr.u32 %r25, %r25, 12;
    shr.u32 %r26, %r26, 8; and.b32 %r26, %r26, 0x00f0; or.b32 %r25, %r25, %r26;
    shr.u32 %r27, %r27, 4; and.b32 %r27, %r27, 0x0f00; or.b32 %r25, %r25, %r27;
    and.b32 %r28, %r28, 0xf000; or.b32 %r25, %r25, %r28;
    mov.b32 {%h1, %h2}, %r25; cvt.f32.f16 %f2, %h1;

    add.u64 %rd10, %rd9, %rd14; ld.global.u16 %r23, [%rd10];
    shr.u32 %r23, %r23, %r13; and.b32 %r23, %r23, 7;
    shl.b32 %r23, %r23, 1; add.u32 %r23, %r23, 1;
    cvt.rn.f32.u32 %f3, %r23; mul.f32 %f3, %f3, 0f3E000000; mul.f32 %f3, %f3, %f2;

    add.u64 %rd10, %rd9, %rd12; ld.global.u8 %r18, [%rd10];
    add.u64 %rd10, %rd9, %rd13; ld.global.u8 %r19, [%rd10];
    shr.u32 %r19, %r19, %r16; and.b32 %r19, %r19, 15;
    shr.u32 %r22, %r19, 3; shl.b32 %r22, %r22, 1; add.u32 %r22, %r22, 7;
    mov.b32 %s2, %r22;              // sub8 = 9 if delta_neg else 7

    and.b32 %r19, %r19, 7; shl.b32 %r19, %r19, 8; or.b32 %r18, %r18, %r19;
    shl.b32 %r18, %r18, 3; add.u32 %r18, %r18, 17408;
    cvt.u64.u32 %rd16, %r18; add.u64 %rd16, %rd15, %rd16;
    ld.global.u32 %r20, [%rd16]; ld.global.u32 %r21, [%rd16+4];

    mul.wide.u32 %rd17, %r14, 1024; shl.b32 %r17, %r4, 5; cvt.u64.u32 %rd16, %r17;
    add.u64 %rd17, %rd17, %rd16; add.u64 %rd17, %rd7, %rd17;
    ld.global.f32 %f6,  [%rd17];    ld.global.f32 %f7,  [%rd17+4];
    ld.global.f32 %f8,  [%rd17+8];  ld.global.f32 %f9,  [%rd17+12];
    ld.global.f32 %f10, [%rd17+16]; ld.global.f32 %f11, [%rd17+20];
    ld.global.f32 %f12, [%rd17+24]; ld.global.f32 %f13, [%rd17+28];

    and.b32 %r24, %r20, 255; shl.b32 %r24, %r24, 3; mov.b32 %s1, %r24; sub.s32 %s1, %s1, %s2; cvt.rn.f32.s32 %f5, %s1; mul.f32 %f4, %f5, %f6;
    shr.u32 %r24, %r20, 8;  and.b32 %r24, %r24, 255; shl.b32 %r24, %r24, 3; mov.b32 %s1, %r24; sub.s32 %s1, %s1, %s2; cvt.rn.f32.s32 %f5, %s1; fma.rn.f32 %f4, %f5, %f7, %f4;
    shr.u32 %r24, %r20, 16; and.b32 %r24, %r24, 255; shl.b32 %r24, %r24, 3; mov.b32 %s1, %r24; sub.s32 %s1, %s1, %s2; cvt.rn.f32.s32 %f5, %s1; fma.rn.f32 %f4, %f5, %f8, %f4;
    shr.u32 %r24, %r20, 24; shl.b32 %r24, %r24, 3; mov.b32 %s1, %r24; sub.s32 %s1, %s1, %s2; cvt.rn.f32.s32 %f5, %s1; fma.rn.f32 %f4, %f5, %f9, %f4;
    and.b32 %r24, %r21, 255; shl.b32 %r24, %r24, 3; mov.b32 %s1, %r24; sub.s32 %s1, %s1, %s2; cvt.rn.f32.s32 %f5, %s1; fma.rn.f32 %f4, %f5, %f10, %f4;
    shr.u32 %r24, %r21, 8;  and.b32 %r24, %r24, 255; shl.b32 %r24, %r24, 3; mov.b32 %s1, %r24; sub.s32 %s1, %s1, %s2; cvt.rn.f32.s32 %f5, %s1; fma.rn.f32 %f4, %f5, %f11, %f4;
    shr.u32 %r24, %r21, 16; and.b32 %r24, %r24, 255; shl.b32 %r24, %r24, 3; mov.b32 %s1, %r24; sub.s32 %s1, %s1, %s2; cvt.rn.f32.s32 %f5, %s1; fma.rn.f32 %f4, %f5, %f12, %f4;
    shr.u32 %r24, %r21, 24; shl.b32 %r24, %r24, 3; mov.b32 %s1, %r24; sub.s32 %s1, %s1, %s2; cvt.rn.f32.s32 %f5, %s1; fma.rn.f32 %f4, %f5, %f13, %f4;

    fma.rn.f32 %f1, %f4, %f3, %f1;
    add.u32 %r14, %r14, 1; bra IQ1M_BLK;
IQ1M_RED:
    shfl.sync.bfly.b32 %f14, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    setp.ne.u32 %p3, %r4, 0; @%p3 bra IQ1M_RET;
    mul.wide.u32 %rd11, %r8, %r1; cvt.u64.u32 %rd8, %r7; add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %f1;
IQ1M_RET: ret;
}
"#,
    "\0"
);

#[derive(Clone, Debug)]
pub struct CudaDeviceInfo {
    pub name: String,
    pub device_ordinal: i32,
    pub device_count: usize,
    pub is_tcc_driver: bool,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub mp_count: i32,
    pub vram_total_mb: usize,
    pub vram_free_mb: usize,
    pub cluster_vram_total_mb: usize,
    pub cluster_vram_free_mb: usize,
}

struct ScratchBufs {
    d_x: CuDevicePtr,
    cap_x: usize,
    d_y: CuDevicePtr,
    cap_y: usize,
    d_g: CuDevicePtr,
    cap_g: usize,
    d_u: CuDevicePtr,
    cap_u: usize,
    d_tmp: CuDevicePtr,
    cap_tmp: usize,
    d_meta: CuDevicePtr,
    cap_meta: usize,
    d_am_val: CuDevicePtr,
    cap_am_val: usize,
    d_am_idx: CuDevicePtr,
    cap_am_idx: usize,
    d_q8: CuDevicePtr,
    cap_q8: usize,
    // Zero-Sync GPU-Resident Layer Buffers (100% in VRAM — zero per-layer PCIe traffic!)
    d_rx: CuDevicePtr,
    cap_rx: usize,
    d_rh: CuDevicePtr,
    cap_rh: usize,
    d_rq: CuDevicePtr,
    cap_rq: usize,
    d_rk: CuDevicePtr,
    cap_rk: usize,
    d_rv: CuDevicePtr,
    cap_rv: usize,
    d_rag: CuDevicePtr,
    cap_rag: usize,
    d_ratt: CuDevicePtr,
    cap_ratt: usize,
    d_rmid: CuDevicePtr,
    cap_rmid: usize,
    d_rytmp: CuDevicePtr,
    cap_rytmp: usize,
    d_rsh: CuDevicePtr,
    cap_rsh: usize,
    d_rids: CuDevicePtr,
    cap_rids: usize,
    d_rwts: CuDevicePtr,
    cap_rwts: usize,
    d_ram1: CuDevicePtr,
    cap_ram1: usize,
    d_mma_a: CuDevicePtr,
    cap_mma_a: usize,
    d_ple: CuDevicePtr,
    cap_ple: usize,
    d_tap: CuDevicePtr,
    cap_tap: usize,
    h_stage: *mut u8,
    cap_h_stage: usize,
    h_up: *mut u8,
    cap_h_up: usize,
    pinned_stage_ptr: *mut u8,
    pinned_stage_cap: usize,
    moe_h_cpu: Vec<f32>,
    moe_out_cpu: Vec<f32>,
    moe_ids_cpu: Vec<u32>,
    moe_wts_cpu: Vec<f32>,
    moe_gpu_slots: Vec<u32>,
    moe_gpu_wts: Vec<f32>,
    moe_cpu_eids: Vec<u32>,
    moe_cpu_wts: Vec<f32>,
}

unsafe impl Send for ScratchBufs {}

impl Default for ScratchBufs {
    fn default() -> Self {
        Self {
            d_x: 0,
            cap_x: 0,
            d_y: 0,
            cap_y: 0,
            d_g: 0,
            cap_g: 0,
            d_u: 0,
            cap_u: 0,
            d_tmp: 0,
            cap_tmp: 0,
            d_meta: 0,
            cap_meta: 0,
            d_am_val: 0,
            cap_am_val: 0,
            d_am_idx: 0,
            cap_am_idx: 0,
            d_q8: 0,
            cap_q8: 0,
            d_rx: 0,
            cap_rx: 0,
            d_rh: 0,
            cap_rh: 0,
            d_rq: 0,
            cap_rq: 0,
            d_rk: 0,
            cap_rk: 0,
            d_rv: 0,
            cap_rv: 0,
            d_rag: 0,
            cap_rag: 0,
            d_ratt: 0,
            cap_ratt: 0,
            d_rmid: 0,
            cap_rmid: 0,
            d_rytmp: 0,
            cap_rytmp: 0,
            d_rsh: 0,
            cap_rsh: 0,
            d_rids: 0,
            cap_rids: 0,
            d_rwts: 0,
            cap_rwts: 0,
            d_ram1: 0,
            cap_ram1: 0,
            d_mma_a: 0,
            cap_mma_a: 0,
            d_ple: 0,
            cap_ple: 0,
            d_tap: 0,
            cap_tap: 0,
            h_stage: std::ptr::null_mut(),
            cap_h_stage: 0,
            h_up: std::ptr::null_mut(),
            cap_h_up: 0,
            pinned_stage_ptr: std::ptr::null_mut(),
            pinned_stage_cap: 0,
            moe_h_cpu: Vec::new(),
            moe_out_cpu: Vec::new(),
            moe_ids_cpu: Vec::new(),
            moe_wts_cpu: Vec::new(),
            moe_gpu_slots: Vec::new(),
            moe_gpu_wts: Vec::new(),
            moe_cpu_eids: Vec::new(),
            moe_cpu_wts: Vec::new(),
        }
    }
}

// ============================================================================
// Hand-Assembled PTX 7.0 (sm_80+) Hardware Tensor Core MMA Prefill Kernels
// 1. `gemm_f16_mma_m16n8k16`: FP16 Tensor Core MMA
// 2. `gemm_q4_0_marlin_mma_m16n8k16`: Marlin-style fused `cp.async` + `lop3.b32`
//    register-only Q4_0 -> FP16 dequant fed straight into `mma.sync.aligned.m16n8k16`!
// 3. `flash_gqa_prefill_f16`: Causal multi-query FlashAttention-2 Prefill kernel!
// ============================================================================
const CUDA_PTX_MMA_SRC: &str = concat!(
    r#"
.version 7.0
.target sm_80
.address_size 64

// Convert row-major F32 [m, k] -> zero-padded FP16 [m_pad, k] (64-bit grid-stride loop for >4B elements!)
.visible .entry f32_to_f16_pad(
    .param .u64 p_src, .param .u64 p_dst,
    .param .u32 p_m, .param .u32 p_m_pad, .param .u32 p_k
) {
    .reg .pred %p<3>;
    .reg .b16 %h<2>;
    .reg .u32 %r<9>;
    .reg .u64 %rd<13>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd1, [p_src];
    ld.param.u64 %rd2, [p_dst];
    ld.param.u32 %r1, [p_m];
    ld.param.u32 %r2, [p_m_pad];
    ld.param.u32 %r3, [p_k];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mov.u32 %r7, %nctaid.x;
    mul.wide.u32 %rd7, %r4, %r5;
    cvt.u64.u32 %rd8, %r6;
    add.u64 %rd7, %rd7, %rd8;        // idx (64-bit)
    mul.wide.u32 %rd8, %r7, %r5;     // stride = gridDim.x * blockDim.x (64-bit)
    mul.wide.u32 %rd9, %r2, %r3;     // total = u64(m_pad) * u64(k)
    cvt.u64.u32 %rd10, %r3;          // u64(k)
    cvt.u64.u32 %rd11, %r1;          // u64(m)

F16P_LOOP:
    setp.ge.u64 %p1, %rd7, %rd9;
    @%p1 bra F16P_RET;

    div.u64 %rd12, %rd7, %rd10;      // row = idx / k
    setp.lt.u64 %p2, %rd12, %rd11;
    shl.b64 %rd3, %rd7, 1;
    add.u64 %rd4, %rd2, %rd3;
    @!%p2 bra F16P_ZERO;

    shl.b64 %rd5, %rd7, 2;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];
    cvt.rn.f16.f32 %h1, %f1;
    st.global.b16 [%rd4], %h1;
    bra F16P_NEXT;
F16P_ZERO:
    mov.b16 %h1, 0;
    st.global.b16 [%rd4], %h1;
F16P_NEXT:
    add.u64 %rd7, %rd7, %rd8;
    bra F16P_LOOP;
F16P_RET:
    ret;
}

// Tensor Core MMA GEMM: Y[M, N] = A_f16[M_pad, K] @ W_f16[N, K]^T (F32 accumulate)
// Grid: ((N/8 + 3)/4, (M + 15)/16, 1), Block: (128, 1, 1) (4 warps, each computes 16x8 tile)
// Requires N % 8 == 0, K % 16 == 0, A_f16 padded to M_pad = ((M+15)/16)*16 rows.
.visible .entry gemm_f16_mma_m16n8k16(
    .param .u64 p_w, .param .u64 p_a, .param .u64 p_y,
    .param .u32 p_m, .param .u32 p_n, .param .u32 p_k
) {
    .reg .pred %p<5>;
    .reg .u32 %r<20>;
    .reg .b32 %ba<4>;
    .reg .b32 %bb<2>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [p_w];        // W_f16[N, K]
    ld.param.u64 %rd2, [p_a];        // A_f16[M_pad, K]
    ld.param.u64 %rd3, [p_y];        // Y_f32[M, N]
    ld.param.u32 %r1, [p_m];         // M
    ld.param.u32 %r2, [p_n];         // N
    ld.param.u32 %r3, [p_k];         // K

    mov.u32 %r4, %tid.x;
    and.b32 %r5, %r4, 31;            // lane 0..31
    shr.u32 %r6, %r4, 5;             // warp_id 0..3
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 2;
    add.u32 %r7, %r7, %r6;           // global warp_n
    shl.b32 %r8, %r7, 3;             // n_tile = warp_n * 8
    setp.ge.u32 %p1, %r8, %r2;
    @%p1 bra MMA_RET;

    mov.u32 %r9, %ctaid.y;
    shl.b32 %r9, %r9, 4;             // m_tile = ctaid.y * 16

    shr.u32 %r10, %r5, 2;            // grp = lane >> 2 (0..7)
    and.b32 %r11, %r5, 3;            // tig = lane & 3 (0..3)
    shl.b32 %r12, %r11, 1;           // k_lane = tig * 2 (0,2,4,6)

    add.u32 %r13, %r9, %r10;         // a_row0 = m_tile + grp
    add.u32 %r14, %r13, 8;           // a_row1 = m_tile + grp + 8
    add.u32 %r15, %r8, %r10;         // w_row = n_tile + grp

    // Base pointers for k=0 (bytes): row * K * 2 + k_lane * 2
    mul.wide.u32 %rd4, %r13, %r3;
    cvt.u64.u32 %rd5, %r12;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 1;
    add.u64 %rd6, %rd2, %rd4;        // ptr_a0

    mul.wide.u32 %rd4, %r14, %r3;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 1;
    add.u64 %rd7, %rd2, %rd4;        // ptr_a1

    mul.wide.u32 %rd4, %r15, %r3;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 1;
    add.u64 %rd8, %rd1, %rd4;        // ptr_b0

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;

    mov.u32 %r16, 0;                 // k = 0
MMA_KLOOP:
    setp.ge.u32 %p2, %r16, %r3;
    @%p2 bra MMA_STORE;

    ld.global.b32 %ba0, [%rd6];
    ld.global.b32 %ba1, [%rd7];
    ld.global.b32 %ba2, [%rd6+16];
    ld.global.b32 %ba3, [%rd7+16];
    ld.global.b32 %bb0, [%rd8];
    ld.global.b32 %bb1, [%rd8+16];

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%f0, %f1, %f2, %f3},
        {%ba0, %ba1, %ba2, %ba3},
        {%bb0, %bb1},
        {%f0, %f1, %f2, %f3};

    add.u64 %rd6, %rd6, 32;
    add.u64 %rd7, %rd7, 32;
    add.u64 %rd8, %rd8, 32;
    add.u32 %r16, %r16, 16;
    bra MMA_KLOOP;

MMA_STORE:
    add.u32 %r17, %r8, %r12;         // col0 = n_tile + tig * 2
    cvt.u64.u32 %rd9, %r17;

    setp.lt.u32 %p3, %r13, %r1;      // a_row0 < M
    @!%p3 bra MMA_ROW1;
    mul.wide.u32 %rd10, %r13, %r2;
    add.u64 %rd10, %rd10, %rd9;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd3, %rd10;
    st.global.f32 [%rd10], %f0;
    st.global.f32 [%rd10+4], %f1;

MMA_ROW1:
    setp.lt.u32 %p4, %r14, %r1;      // a_row1 < M
    @!%p4 bra MMA_RET;
    mul.wide.u32 %rd11, %r14, %r2;
    add.u64 %rd11, %rd11, %rd9;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd3, %rd11;
    st.global.f32 [%rd11], %f2;
    st.global.f32 [%rd11+4], %f3;

MMA_RET:
    ret;
}

// Marlin-style Fused Q4_0 -> FP16 Register-Only Tensor Core MMA GEMM!
// Stages A_f16[16x32] asynchronously via `cp.async.ca.shared.global` and decodes Q4_0 nibbles
// directly into FP16x2 MMA fragments in registers using `lop3.b32` (0xEA) with IEEE-754 magic 0x6400
// (ZERO dequantized weight traffic to VRAM or Shared Memory!).
// Grid: ((N/8 + 3)/4, (M + 15)/16, 1), Block: (128, 1, 1) (4 warps; each computes 16x8 output tile).
// Requires N % 8 == 0, K % 32 == 0, A_f16 padded to M_pad = ((M+15)/16)*16 rows.
.visible .entry gemm_q4_0_marlin_mma_m16n8k16(
    .param .u64 p_w_q4, .param .u64 p_a_f16, .param .u64 p_y,
    .param .u32 p_m, .param .u32 p_n, .param .u32 p_k
) {
    .shared .align 16 .b8 smem_a[1024]; // 16 rows x 32 halfs = 1024 bytes
    .reg .pred %p<6>;
    .reg .b16 %hd;
    .reg .b32 %r<28>;
    .reg .b32 %ba<4>;
    .reg .b32 %bb<2>;
    .reg .b32 %d2, %c_mask, %c_exp, %c_bias, %raw_lo, %raw_hi, %p_lo, %p_hi;
    .reg .u64 %rd<16>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [p_w_q4];     // W_q4_0[N, K/32 * 18B]
    ld.param.u64 %rd2, [p_a_f16];    // A_f16[M_pad, K]
    ld.param.u64 %rd3, [p_y];        // Y_f32[M, N]
    ld.param.u32 %r1, [p_m];         // M
    ld.param.u32 %r2, [p_n];         // N
    ld.param.u32 %r3, [p_k];         // K

    mov.u32 %r4, %tid.x;             // 0..127
    and.b32 %r5, %r4, 31;            // lane 0..31
    shr.u32 %r6, %r4, 5;             // warp_id 0..3
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 2;
    add.u32 %r7, %r7, %r6;           // global warp_n
    shl.b32 %r8, %r7, 3;             // n_tile = warp_n * 8
    setp.lt.u32 %p5, %r8, %r2;       // active_warp = (n_tile < N)

    mov.u32 %r9, %ctaid.y;
    shl.b32 %r9, %r9, 4;             // m_tile = ctaid.y * 16

    shr.u32 %r10, %r5, 2;            // grp = lane >> 2 (0..7)
    and.b32 %r11, %r5, 3;            // tig = lane & 3 (0..3)
    shl.b32 %r12, %r11, 1;           // k_lane = tig * 2 (0,2,4,6)

    add.u32 %r13, %r9, %r10;         // a_row0 = m_tile + grp
    add.u32 %r14, %r13, 8;           // a_row1 = m_tile + grp + 8
    add.u32 %r15, %r8, %r10;         // w_row = n_tile + grp

    // Cooperatively cp.async 16x32 FP16 A-tile (1024B = 64 x 16B chunks; threads 0..63 each copy 16B)
    setp.lt.u32 %p1, %r4, 64;
    shr.u32 %r17, %r4, 2;            // copy_row = tid >> 2 (0..15)
    and.b32 %r18, %r4, 3;            // copy_col4 = tid & 3 (0..3 -> 0,16,32,48 bytes)
    shl.b32 %r19, %r18, 4;           // copy_col_bytes = copy_col4 * 16
    shl.b32 %r20, %r17, 6;           // copy_row * 64B (32 halfs)
    add.u32 %r20, %r20, %r19;        // smem_dst_off
    mov.u32 %r21, smem_a;
    add.u32 %r21, %r21, %r20;        // smem_dst_addr (u32 shared space)

    // Precompute smem read offsets for MMA A fragments
    shl.b32 %r22, %r10, 6;           // grp * 64B
    shl.b32 %r23, %r12, 1;           // k_lane * 2B (0,4,8,12)
    add.u32 %r22, %r22, %r23;        // smem_a0_off = grp*64 + k_lane*2
    mov.u32 %r24, smem_a;
    add.u32 %r24, %r24, %r22;        // smem_a0_addr

    // Q4_0 row stride in bytes = (K >> 5) * 18
    shr.u32 %r25, %r3, 5;            // nb = K / 32
    mul.lo.u32 %r26, %r25, 18;       // row_stride_bytes
    mul.wide.u32 %rd4, %r15, %r26;
    add.u64 %rd8, %rd1, %rd4;        // ptr_w_block (starts at block 0 of w_row)

    // Base global pointer for cp.async thread: (m_tile + copy_row) * K * 2 + copy_col_bytes
    add.u32 %r27, %r9, %r17;
    mul.wide.u32 %rd5, %r27, %r3;
    shl.b64 %rd5, %rd5, 1;
    cvt.u64.u32 %rd6, %r19;
    add.u64 %rd5, %rd5, %rd6;
    add.u64 %rd7, %rd2, %rd5;        // ptr_a_cp_base

    mov.b32 %c_mask, 0x000F000F;
    mov.b32 %c_exp,  0x64006400;     // FP16 1024.0 packed x2
    mov.b32 %c_bias, 0x64086408;     // FP16 1032.0 packed x2 (= 1024 + 8)

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;

    mov.u32 %r16, 0;                 // k = 0 (step 32)
MARLIN_KLOOP:
    setp.ge.u32 %p2, %r16, %r3;
    @%p2 bra MARLIN_STORE;

    // 1. Async copy A[m_tile..m_tile+16, k..k+32] -> smem_a (1024 bytes)
    @%p1 cp.async.ca.shared.global [%r21], [%rd7], 16;
    cp.async.commit_group;
    cp.async.wait_group 0;
    bar.sync 0;

    @!%p5 bra MARLIN_NEXT;

    // 2. Load Q4_0 block scale `d` + 4 packed nibble bytes ONCE for both k_sub=0..16 & 16..32
    ld.global.b16 %hd, [%rd8];
    mov.b32 %d2, {%hd, %hd};         // f16x2 [d, d]

    // Bytes for k_lane (0,2,4,6) and k_lane+8 (8,10,12,14) live at offsets (2 + k_lane) and (10 + k_lane)
    cvt.u64.u32 %rd9, %r12;
    add.u64 %rd10, %rd8, %rd9;
    ld.global.u8 %r27, [%rd10+2];
    ld.global.u8 %raw_lo, [%rd10+3];
    shl.b32 %raw_lo, %raw_lo, 16;
    or.b32 %raw_lo, %raw_lo, %r27;   // [byte(2+k_lane), byte(3+k_lane)] in low/high 16-bit lanes

    ld.global.u8 %r27, [%rd10+10];
    ld.global.u8 %raw_hi, [%rd10+11];
    shl.b32 %raw_hi, %raw_hi, 16;
    or.b32 %raw_hi, %raw_hi, %r27;   // [byte(10+k_lane), byte(11+k_lane)]

    // 3a. k_sub = 0..16 (low nibbles): lop3.b32 (a & 0x000F000F) | 0x64006400 -> exact FP16!
    lop3.b32 %bb0, %raw_lo, %c_mask, %c_exp, 0xEA;
    sub.rn.f16x2 %bb0, %bb0, %c_bias;
    mul.rn.f16x2 %bb0, %bb0, %d2;

    lop3.b32 %bb1, %raw_hi, %c_mask, %c_exp, 0xEA;
    sub.rn.f16x2 %bb1, %bb1, %c_bias;
    mul.rn.f16x2 %bb1, %bb1, %d2;

    ld.shared.b32 %ba0, [%r24];
    ld.shared.b32 %ba1, [%r24+512];
    ld.shared.b32 %ba2, [%r24+16];
    ld.shared.b32 %ba3, [%r24+528];

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%f0, %f1, %f2, %f3},
        {%ba0, %ba1, %ba2, %ba3},
        {%bb0, %bb1},
        {%f0, %f1, %f2, %f3};

    // 3b. k_sub = 16..32 (high nibbles): shift >> 4 then lop3.b32 -> exact FP16!
    shr.u32 %p_lo, %raw_lo, 4;
    lop3.b32 %bb0, %p_lo, %c_mask, %c_exp, 0xEA;
    sub.rn.f16x2 %bb0, %bb0, %c_bias;
    mul.rn.f16x2 %bb0, %bb0, %d2;

    shr.u32 %p_hi, %raw_hi, 4;
    lop3.b32 %bb1, %p_hi, %c_mask, %c_exp, 0xEA;
    sub.rn.f16x2 %bb1, %bb1, %c_bias;
    mul.rn.f16x2 %bb1, %bb1, %d2;

    ld.shared.b32 %ba0, [%r24+32];
    ld.shared.b32 %ba1, [%r24+544];
    ld.shared.b32 %ba2, [%r24+48];
    ld.shared.b32 %ba3, [%r24+560];

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%f0, %f1, %f2, %f3},
        {%ba0, %ba1, %ba2, %ba3},
        {%bb0, %bb1},
        {%f0, %f1, %f2, %f3};

MARLIN_NEXT:
    bar.sync 0;
    add.u64 %rd7, %rd7, 64;          // +32 FP16 elements
    add.u64 %rd8, %rd8, 18;          // +1 Q4_0 block (18 bytes)
    add.u32 %r16, %r16, 32;
    bra MARLIN_KLOOP;

MARLIN_STORE:
    @!%p5 bra MARLIN_RET;
    add.u32 %r27, %r8, %r12;         // col0 = n_tile + tig * 2
    cvt.u64.u32 %rd11, %r27;

    setp.lt.u32 %p3, %r13, %r1;
    @!%p3 bra MARLIN_ROW1;
    mul.wide.u32 %rd12, %r13, %r2;
    add.u64 %rd12, %rd12, %rd11;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd3, %rd12;
    st.global.f32 [%rd12], %f0;
    st.global.f32 [%rd12+4], %f1;

MARLIN_ROW1:
    setp.lt.u32 %p4, %r14, %r1;
    @!%p4 bra MARLIN_RET;
    mul.wide.u32 %rd13, %r14, %r2;
    add.u64 %rd13, %rd13, %rd11;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd3, %rd13;
    st.global.f32 [%rd13], %f2;
    st.global.f32 [%rd13+4], %f3;

MARLIN_RET:
    ret;
}

// Multi-Query Causal FlashAttention-2 Prefill PTX Kernel (FP16 KV Cache, Online Softmax).
// Grid: (n_heads, M, 1), Block: (32, 1, 1) (1 warp per (head, query_token) pair).
// Computes causal attention over t in [t_start ..= pos_base + m_idx] for each query token m_idx in 0..M.
.visible .entry flash_gqa_prefill_f16(
    .param .u64 p_q, .param .u64 p_kc, .param .u64 p_vc, .param .u64 p_out,
    .param .u32 p_m, .param .u32 p_n_heads, .param .u32 p_kv_heads, .param .u32 p_hd,
    .param .u32 p_pos_base, .param .u32 p_swa_win, .param .f32 p_scale
) {
    .reg .pred %p<5>;
    .reg .b16 %h<2>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<16>;
    .reg .f32 %qv<8>;
    .reg .f32 %ov<8>;

    ld.param.u64 %rd1, [p_q];
    ld.param.u64 %rd2, [p_kc];
    ld.param.u64 %rd3, [p_vc];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r1, [p_m];
    ld.param.u32 %r2, [p_n_heads];
    ld.param.u32 %r3, [p_kv_heads];
    ld.param.u32 %r4, [p_hd];
    ld.param.u32 %r5, [p_pos_base];
    ld.param.u32 %r6, [p_swa_win];
    ld.param.f32 %f1, [p_scale];

    mov.u32 %r7, %ctaid.x;           // head h
    mov.u32 %r8, %ctaid.y;           // token m_idx (0..M-1)
    mov.u32 %r9, %tid.x;             // lane (0..31)
    setp.ge.u32 %p1, %r7, %r2;
    setp.ge.u32 %p2, %r8, %r1;
    or.pred %p1, %p1, %p2;
    @%p1 bra FGP_RET;

    div.u32 %r10, %r2, %r3;          // gqa = n_heads / kv_heads
    div.u32 %r11, %r7, %r10;         // kvh = h / gqa
    mul.lo.u32 %r12, %r3, %r4;       // kv_dim = kv_heads * hd
    mul.lo.u32 %r13, %r2, %r4;       // q_dim = n_heads * hd

    // Q row base = (m_idx * q_dim + h * hd) * 4 (64-bit safe!)
    mul.wide.u32 %rd5, %r8, %r13;
    mul.wide.u32 %rd8, %r7, %r4;
    add.u64 %rd5, %rd5, %rd8;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd1, %rd5;        // ptr_q_h
    add.u64 %rd7, %rd4, %rd5;        // ptr_out_h

    // Load up to 8 Q elements per lane (supports hd <= 256!) into registers %qv0..7
    mov.f32 %qv0, 0f00000000; mov.f32 %qv1, 0f00000000;
    mov.f32 %qv2, 0f00000000; mov.f32 %qv3, 0f00000000;
    mov.f32 %qv4, 0f00000000; mov.f32 %qv5, 0f00000000;
    mov.f32 %qv6, 0f00000000; mov.f32 %qv7, 0f00000000;
    mov.f32 %ov0, 0f00000000; mov.f32 %ov1, 0f00000000;
    mov.f32 %ov2, 0f00000000; mov.f32 %ov3, 0f00000000;
    mov.f32 %ov4, 0f00000000; mov.f32 %ov5, 0f00000000;
    mov.f32 %ov6, 0f00000000; mov.f32 %ov7, 0f00000000;

    setp.lt.u32 %p3, %r9, %r4;
    @%p3 mul.wide.u32 %rd8, %r9, 4;
    @%p3 add.u64 %rd8, %rd6, %rd8;
    @%p3 ld.global.f32 %qv0, [%rd8];

    add.u32 %r15, %r9, 32;
    setp.lt.u32 %p3, %r15, %r4;
    @%p3 mul.wide.u32 %rd8, %r15, 4;
    @%p3 add.u64 %rd8, %rd6, %rd8;
    @%p3 ld.global.f32 %qv1, [%rd8];

    add.u32 %r15, %r9, 64;
    setp.lt.u32 %p3, %r15, %r4;
    @%p3 mul.wide.u32 %rd8, %r15, 4;
    @%p3 add.u64 %rd8, %rd6, %rd8;
    @%p3 ld.global.f32 %qv2, [%rd8];

    add.u32 %r15, %r9, 96;
    setp.lt.u32 %p3, %r15, %r4;
    @%p3 mul.wide.u32 %rd8, %r15, 4;
    @%p3 add.u64 %rd8, %rd6, %rd8;
    @%p3 ld.global.f32 %qv3, [%rd8];

    add.u32 %r15, %r9, 128;
    setp.lt.u32 %p3, %r15, %r4;
    @%p3 mul.wide.u32 %rd8, %r15, 4;
    @%p3 add.u64 %rd8, %rd6, %rd8;
    @%p3 ld.global.f32 %qv4, [%rd8];

    add.u32 %r15, %r9, 160;
    setp.lt.u32 %p3, %r15, %r4;
    @%p3 mul.wide.u32 %rd8, %r15, 4;
    @%p3 add.u64 %rd8, %rd6, %rd8;
    @%p3 ld.global.f32 %qv5, [%rd8];

    add.u32 %r15, %r9, 192;
    setp.lt.u32 %p3, %r15, %r4;
    @%p3 mul.wide.u32 %rd8, %r15, 4;
    @%p3 add.u64 %rd8, %rd6, %rd8;
    @%p3 ld.global.f32 %qv6, [%rd8];

    add.u32 %r15, %r9, 224;
    setp.lt.u32 %p3, %r15, %r4;
    @%p3 mul.wide.u32 %rd8, %r15, 4;
    @%p3 add.u64 %rd8, %rd6, %rd8;
    @%p3 ld.global.f32 %qv7, [%rd8];

    // Causal range: t_end = pos_base + m_idx; t_start = (swa > 0 && t_end >= swa) ? (t_end + 1 - swa) : 0
    add.u32 %r16, %r5, %r8;          // t_end
    mov.u32 %r17, 0;                 // t_start
    setp.gt.u32 %p3, %r6, 0;
    setp.ge.u32 %p4, %r16, %r6;
    and.pred %p3, %p3, %p4;
    @%p3 add.u32 %r17, %r16, 1;
    @%p3 sub.u32 %r17, %r17, %r6;

    mov.f32 %f2, 0fFF7FFFFF;         // m_max = -FLT_MAX
    mov.f32 %f3, 0f00000000;         // l_sum = 0.0
    mul.lo.u32 %r18, %r11, %r4;      // kvh * hd

    mov.u32 %r19, %r17;              // t = t_start
FGP_TLOOP:
    setp.gt.u32 %p3, %r19, %r16;
    @%p3 bra FGP_WRITE;

    // 64-bit KV offset = (t * kv_dim + kvh * hd) * 2
    mul.wide.u32 %rd9, %r19, %r12;
    cvt.u64.u32 %rd12, %r18;
    add.u64 %rd9, %rd9, %rd12;
    shl.b64 %rd9, %rd9, 1;
    add.u64 %rd10, %rd2, %rd9;       // ptr_k_t
    add.u64 %rd11, %rd3, %rd9;       // ptr_v_t

    mov.f32 %f4, 0f00000000;         // partial dot(q, k)

    setp.lt.u32 %p4, %r9, %r4;
    @%p4 mul.wide.u32 %rd12, %r9, 2;
    @%p4 add.u64 %rd13, %rd10, %rd12;
    @%p4 ld.global.b16 %h0, [%rd13];
    @%p4 cvt.f32.f16 %f5, %h0;
    @%p4 fma.rn.f32 %f4, %qv0, %f5, %f4;

    add.u32 %r15, %r9, 32;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.wide.u32 %rd12, %r15, 2;
    @%p4 add.u64 %rd13, %rd10, %rd12;
    @%p4 ld.global.b16 %h0, [%rd13];
    @%p4 cvt.f32.f16 %f5, %h0;
    @%p4 fma.rn.f32 %f4, %qv1, %f5, %f4;

    add.u32 %r15, %r9, 64;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.wide.u32 %rd12, %r15, 2;
    @%p4 add.u64 %rd13, %rd10, %rd12;
    @%p4 ld.global.b16 %h0, [%rd13];
    @%p4 cvt.f32.f16 %f5, %h0;
    @%p4 fma.rn.f32 %f4, %qv2, %f5, %f4;

    add.u32 %r15, %r9, 96;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.wide.u32 %rd12, %r15, 2;
    @%p4 add.u64 %rd13, %rd10, %rd12;
    @%p4 ld.global.b16 %h0, [%rd13];
    @%p4 cvt.f32.f16 %f5, %h0;
    @%p4 fma.rn.f32 %f4, %qv3, %f5, %f4;

    add.u32 %r15, %r9, 128;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.wide.u32 %rd12, %r15, 2;
    @%p4 add.u64 %rd13, %rd10, %rd12;
    @%p4 ld.global.b16 %h0, [%rd13];
    @%p4 cvt.f32.f16 %f5, %h0;
    @%p4 fma.rn.f32 %f4, %qv4, %f5, %f4;

    add.u32 %r15, %r9, 160;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.wide.u32 %rd12, %r15, 2;
    @%p4 add.u64 %rd13, %rd10, %rd12;
    @%p4 ld.global.b16 %h0, [%rd13];
    @%p4 cvt.f32.f16 %f5, %h0;
    @%p4 fma.rn.f32 %f4, %qv5, %f5, %f4;

    add.u32 %r15, %r9, 192;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.wide.u32 %rd12, %r15, 2;
    @%p4 add.u64 %rd13, %rd10, %rd12;
    @%p4 ld.global.b16 %h0, [%rd13];
    @%p4 cvt.f32.f16 %f5, %h0;
    @%p4 fma.rn.f32 %f4, %qv6, %f5, %f4;

    add.u32 %r15, %r9, 224;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.wide.u32 %rd12, %r15, 2;
    @%p4 add.u64 %rd13, %rd10, %rd12;
    @%p4 ld.global.b16 %h0, [%rd13];
    @%p4 cvt.f32.f16 %f5, %h0;
    @%p4 fma.rn.f32 %f4, %qv7, %f5, %f4;

    // Warp all-reduce dot(q, k)
    shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f5;

    mul.f32 %f4, %f4, %f1;           // score = dot * scale
    max.f32 %f6, %f2, %f4;           // new_m = max(m_max, score)
    sub.f32 %f7, %f2, %f6;           // m_max - new_m
    mul.f32 %f7, %f7, 0f3FB8AA3B;    // * log2(e)
    ex2.approx.f32 %f8, %f7;         // alpha = exp(m_max - new_m)
    setp.le.f32 %p4, %f3, 0f00000000;
    selp.f32 %f8, 0f00000000, %f8, %p4;
    sub.f32 %f9, %f4, %f6;           // score - new_m
    mul.f32 %f9, %f9, 0f3FB8AA3B;
    ex2.approx.f32 %f10, %f9;        // p = exp(score - new_m)
    fma.rn.f32 %f3, %f3, %f8, %f10;  // l_sum = l_sum * alpha + p
    mov.f32 %f2, %f6;                // m_max = new_m

    // Update O = O * alpha + p * V[t]
    setp.lt.u32 %p4, %r9, %r4;
    @%p4 mul.wide.u32 %rd12, %r9, 2;
    @%p4 add.u64 %rd13, %rd11, %rd12;
    @%p4 ld.global.b16 %h1, [%rd13];
    @%p4 cvt.f32.f16 %f11, %h1;
    @%p4 mul.f32 %ov0, %ov0, %f8;
    @%p4 fma.rn.f32 %ov0, %f10, %f11, %ov0;

    add.u32 %r15, %r9, 32;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.wide.u32 %rd12, %r15, 2;
    @%p4 add.u64 %rd13, %rd11, %rd12;
    @%p4 ld.global.b16 %h1, [%rd13];
    @%p4 cvt.f32.f16 %f11, %h1;
    @%p4 mul.f32 %ov1, %ov1, %f8;
    @%p4 fma.rn.f32 %ov1, %f10, %f11, %ov1;

    add.u32 %r15, %r9, 64;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.wide.u32 %rd12, %r15, 2;
    @%p4 add.u64 %rd13, %rd11, %rd12;
    @%p4 ld.global.b16 %h1, [%rd13];
    @%p4 cvt.f32.f16 %f11, %h1;
    @%p4 mul.f32 %ov2, %ov2, %f8;
    @%p4 fma.rn.f32 %ov2, %f10, %f11, %ov2;

    add.u32 %r15, %r9, 96;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.wide.u32 %rd12, %r15, 2;
    @%p4 add.u64 %rd13, %rd11, %rd12;
    @%p4 ld.global.b16 %h1, [%rd13];
    @%p4 cvt.f32.f16 %f11, %h1;
    @%p4 mul.f32 %ov3, %ov3, %f8;
    @%p4 fma.rn.f32 %ov3, %f10, %f11, %ov3;

    add.u32 %r15, %r9, 128;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.wide.u32 %rd12, %r15, 2;
    @%p4 add.u64 %rd13, %rd11, %rd12;
    @%p4 ld.global.b16 %h1, [%rd13];
    @%p4 cvt.f32.f16 %f11, %h1;
    @%p4 mul.f32 %ov4, %ov4, %f8;
    @%p4 fma.rn.f32 %ov4, %f10, %f11, %ov4;

    add.u32 %r15, %r9, 160;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.wide.u32 %rd12, %r15, 2;
    @%p4 add.u64 %rd13, %rd11, %rd12;
    @%p4 ld.global.b16 %h1, [%rd13];
    @%p4 cvt.f32.f16 %f11, %h1;
    @%p4 mul.f32 %ov5, %ov5, %f8;
    @%p4 fma.rn.f32 %ov5, %f10, %f11, %ov5;

    add.u32 %r15, %r9, 192;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.wide.u32 %rd12, %r15, 2;
    @%p4 add.u64 %rd13, %rd11, %rd12;
    @%p4 ld.global.b16 %h1, [%rd13];
    @%p4 cvt.f32.f16 %f11, %h1;
    @%p4 mul.f32 %ov6, %ov6, %f8;
    @%p4 fma.rn.f32 %ov6, %f10, %f11, %ov6;

    add.u32 %r15, %r9, 224;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.wide.u32 %rd12, %r15, 2;
    @%p4 add.u64 %rd13, %rd11, %rd12;
    @%p4 ld.global.b16 %h1, [%rd13];
    @%p4 cvt.f32.f16 %f11, %h1;
    @%p4 mul.f32 %ov7, %ov7, %f8;
    @%p4 fma.rn.f32 %ov7, %f10, %f11, %ov7;

    add.u32 %r19, %r19, 1;
    bra FGP_TLOOP;

FGP_WRITE:
    rcp.rn.f32 %f12, %f3;
    setp.leu.f32 %p4, %f3, 0f00000000;
    selp.f32 %f12, 0f00000000, %f12, %p4;

    setp.lt.u32 %p4, %r9, %r4;
    @%p4 mul.f32 %ov0, %ov0, %f12;
    @%p4 mul.wide.u32 %rd8, %r9, 4;
    @%p4 add.u64 %rd8, %rd7, %rd8;
    @%p4 st.global.f32 [%rd8], %ov0;

    add.u32 %r15, %r9, 32;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.f32 %ov1, %ov1, %f12;
    @%p4 mul.wide.u32 %rd8, %r15, 4;
    @%p4 add.u64 %rd8, %rd7, %rd8;
    @%p4 st.global.f32 [%rd8], %ov1;

    add.u32 %r15, %r9, 64;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.f32 %ov2, %ov2, %f12;
    @%p4 mul.wide.u32 %rd8, %r15, 4;
    @%p4 add.u64 %rd8, %rd7, %rd8;
    @%p4 st.global.f32 [%rd8], %ov2;

    add.u32 %r15, %r9, 96;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.f32 %ov3, %ov3, %f12;
    @%p4 mul.wide.u32 %rd8, %r15, 4;
    @%p4 add.u64 %rd8, %rd7, %rd8;
    @%p4 st.global.f32 [%rd8], %ov3;

    add.u32 %r15, %r9, 128;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.f32 %ov4, %ov4, %f12;
    @%p4 mul.wide.u32 %rd8, %r15, 4;
    @%p4 add.u64 %rd8, %rd7, %rd8;
    @%p4 st.global.f32 [%rd8], %ov4;

    add.u32 %r15, %r9, 160;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.f32 %ov5, %ov5, %f12;
    @%p4 mul.wide.u32 %rd8, %r15, 4;
    @%p4 add.u64 %rd8, %rd7, %rd8;
    @%p4 st.global.f32 [%rd8], %ov5;

    add.u32 %r15, %r9, 192;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.f32 %ov6, %ov6, %f12;
    @%p4 mul.wide.u32 %rd8, %r15, 4;
    @%p4 add.u64 %rd8, %rd7, %rd8;
    @%p4 st.global.f32 [%rd8], %ov6;

    add.u32 %r15, %r9, 224;
    setp.lt.u32 %p4, %r15, %r4;
    @%p4 mul.f32 %ov7, %ov7, %f12;
    @%p4 mul.wide.u32 %rd8, %r15, 4;
    @%p4 add.u64 %rd8, %rd7, %rd8;
    @%p4 st.global.f32 [%rd8], %ov7;

FGP_RET:
    ret;
}

// 4. SM80+/SM86+ INT8 Tensor-Core MMA GEMM (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`):
//    32 INT8 MACs per instruction (2x K-throughput over FP16 m16n8k16!) directly on Q4_0 (dtype 2)
//    or FQ4_G256 (dtype 44) weights against Q8_1-quantized activation tiles [M, K] with precomputed
//    (d_x, s_x = d_x * sum(q_x)) epilogue FMA: y += fma(dw * dx, float(dot_s32), (dw * ow) * sx).
// Grid: ((N/8 + 3)/4, (M + 15)/16, 1), Block: (128, 1, 1) (4 warps; each computes 16x8 output tile).
.visible .entry gemm_q4_int8_mma_m16n8k32(
    .param .u64 p_w, .param .u64 p_q8, .param .u64 p_y,
    .param .u32 p_m, .param .u32 p_n, .param .u32 p_k,
    .param .u32 p_dtype
) {
    .reg .pred %p<6>;
    .reg .b16 %hd, %ho;
    .reg .u32 %r<34>;
    .reg .b32 %ba<4>, %bb<2>;
    .reg .s32 %d<4>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_q8];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_m];         // M
    ld.param.u32 %r2, [p_n];         // N (multiple of 8)
    ld.param.u32 %r3, [p_k];         // K (multiple of 32 for Q4_0, 256 for FQ4_G256)
    ld.param.u32 %r29, [p_dtype];    // 2 = Q4_0, 44 = FQ4_G256

    mov.u32 %r4, %tid.x;
    and.b32 %r5, %r4, 31;            // lane 0..31
    shr.u32 %r6, %r4, 5;             // warp_id 0..3
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 2;
    add.u32 %r7, %r7, %r6;           // global warp_n
    shl.b32 %r8, %r7, 3;             // n_tile = warp_n * 8
    setp.ge.u32 %p1, %r8, %r2;
    @%p1 bra I8MMA_RET;

    mov.u32 %r9, %ctaid.y;
    shl.b32 %r9, %r9, 4;             // m_tile = ctaid.y * 16

    shr.u32 %r10, %r5, 2;            // grp = lane >> 2 (0..7)
    and.b32 %r11, %r5, 3;            // tig = lane & 3 (0..3)
    shl.b32 %r12, %r11, 2;           // k_lane = tig * 4 (0,4,8,12)
    shl.b32 %r26, %r11, 3;           // src_lane0 = tig * 8 (0,8,16,24 -> n_col0 = 2*tig)
    add.u32 %r27, %r26, 4;           // src_lane1 = tig * 8 + 4 (4,12,20,28 -> n_col1 = 2*tig+1)

    add.u32 %r13, %r9, %r10;         // a_row0 = m_tile + grp
    add.u32 %r14, %r13, 8;           // a_row1 = m_tile + grp + 8
    sub.u32 %r28, %r1, 1;            // M - 1
    min.u32 %r24, %r13, %r28;        // clamped a_row0
    min.u32 %r25, %r14, %r28;        // clamped a_row1
    add.u32 %r15, %r8, %r10;         // w_row = n_tile + grp

    shr.u32 %r16, %r3, 5;            // nb32 = K / 32
    mul.lo.u32 %r17, %r16, 40;       // q8_row_bytes = nb32 * 40
    mul.wide.u32 %rd4, %r24, %r17; add.u64 %rd4, %rd2, %rd4; // ptr_q8_a0
    mul.wide.u32 %rd5, %r25, %r17; add.u64 %rd5, %rd2, %rd5; // ptr_q8_a1

    setp.eq.u32 %p5, %r29, 44;       // is_fq4_g256
    @%p5 shr.u32 %r18, %r3, 8;       // nb256 = K / 256
    @%p5 mul.lo.u32 %r19, %r18, 132;
    @!%p5 mul.lo.u32 %r19, %r16, 18; // nb32 * 18
    mul.wide.u32 %rd6, %r15, %r19; add.u64 %rd6, %rd1, %rd6; // w_row_base

    cvt.u64.u32 %rd14, %r12;         // k_lane (0,4,8,12)
    shl.b32 %r30, %r11, 1; cvt.u64.u32 %rd15, %r30; // tig * 2 (0,2,4,6)

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;

    mov.u32 %r20, 0;                 // kb = 0..nb32
I8MMA_KLOOP:
    setp.ge.u32 %p2, %r20, %r16;
    @%p2 bra I8MMA_STORE;

    // Load A_s8[16x32] fragments from Q8_1 blocks (4-byte aligned!)
    add.u64 %rd7, %rd4, %rd14;
    add.u64 %rd8, %rd5, %rd14;
    ld.global.b32 %ba0, [%rd7];
    ld.global.b32 %ba1, [%rd8];
    ld.global.b32 %ba2, [%rd7+16];
    ld.global.b32 %ba3, [%rd8+16];

    @%p5 bra I8MMA_FQ4;

    // Q4_0 weight block (18B/32w): 2-byte aligned u16 loads -> split-half unsigned nibbles [0..15]
    mul.wide.u32 %rd9, %r20, 18; add.u64 %rd9, %rd6, %rd9;
    ld.global.b16 %hd, [%rd9]; cvt.f32.f16 %f4, %hd;     // dw
    mul.f32 %f5, %f4, 0fC1000000;                        // dow = dw * -8.0
    add.u64 %rd10, %rd9, 2; add.u64 %rd10, %rd10, %rd14;
    ld.global.u16 %r21, [%rd10];
    ld.global.u16 %r22, [%rd10+2];
    shl.b32 %r22, %r22, 16;
    or.b32 %r21, %r21, %r22;
    and.b32 %bb0, %r21, 0x0f0f0f0f;
    shr.u32 %r23, %r21, 4;
    and.b32 %bb1, %r23, 0x0f0f0f0f;
    bra I8MMA_EXEC;

I8MMA_FQ4:
    // FQ4_G256 superblock (132B/256w): consecutive even/odd unsigned nibbles [0..15]
    shr.u32 %r21, %r20, 3;           // sb = kb >> 3
    and.b32 %r22, %r20, 7;           // sub32 = kb & 7
    mul.wide.u32 %rd9, %r21, 132; add.u64 %rd9, %rd6, %rd9;
    ld.global.b16 %hd, [%rd9]; cvt.f32.f16 %f4, %hd;     // dw
    setp.eq.f32 %p3, %f4, 0f00000000;
    @%p3 mov.f32 %f5, 0f00000000;
    @!%p3 ld.global.b16 %ho, [%rd9+2];
    @!%p3 cvt.f32.f16 %f5, %ho;                          // ow
    @!%p3 mul.f32 %f5, %f4, %f5;                         // dow = (dw == 0) ? 0 : dw * ow
    shl.b32 %r23, %r22, 4; add.u32 %r23, %r23, 4;
    cvt.u64.u32 %rd10, %r23;
    add.u64 %rd10, %rd9, %rd10; add.u64 %rd10, %rd10, %rd15;
    ld.global.u16 %r31, [%rd10];
    ld.global.u16 %r32, [%rd10+8];
    and.b32 %r33, %r31, 0x0f0f; shr.u32 %r31, %r31, 4; and.b32 %r31, %r31, 0x0f0f;
    prmt.b32 %bb0, %r33, %r31, 0x5140;
    and.b32 %r33, %r32, 0x0f0f; shr.u32 %r32, %r32, 4; and.b32 %r32, %r32, 0x0f0f;
    prmt.b32 %bb1, %r33, %r32, 0x5140;

I8MMA_EXEC:
    mov.s32 %d0, 0; mov.s32 %d1, 0; mov.s32 %d2, 0; mov.s32 %d3, 0;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
        {%d0, %d1, %d2, %d3},
        {%ba0, %ba1, %ba2, %ba3},
        {%bb0, %bb1},
        {%d0, %d1, %d2, %d3};

    // Warp-shuffle dw & dow from weight-row owners to accumulator column owners
    shfl.sync.idx.b32 %f6, %f4, %r26, 31, 0xffffffff;    // dw_c0
    shfl.sync.idx.b32 %f7, %f4, %r27, 31, 0xffffffff;    // dw_c1
    shfl.sync.idx.b32 %f8, %f5, %r26, 31, 0xffffffff;    // dow_c0
    shfl.sync.idx.b32 %f9, %f5, %r27, 31, 0xffffffff;    // dow_c1

    ld.global.f32 %f10, [%rd4+32];   // dx0
    ld.global.f32 %f11, [%rd4+36];   // sx0
    ld.global.f32 %f12, [%rd5+32];   // dx1
    ld.global.f32 %f13, [%rd5+36];   // sx1

    mul.f32 %f14, %f6, %f10; cvt.rn.f32.s32 %f15, %d0; fma.rn.f32 %f0, %f14, %f15, %f0; fma.rn.f32 %f0, %f8, %f11, %f0;
    mul.f32 %f14, %f7, %f10; cvt.rn.f32.s32 %f15, %d1; fma.rn.f32 %f1, %f14, %f15, %f1; fma.rn.f32 %f1, %f9, %f11, %f1;
    mul.f32 %f14, %f6, %f12; cvt.rn.f32.s32 %f15, %d2; fma.rn.f32 %f2, %f14, %f15, %f2; fma.rn.f32 %f2, %f8, %f13, %f2;
    mul.f32 %f14, %f7, %f12; cvt.rn.f32.s32 %f15, %d3; fma.rn.f32 %f3, %f14, %f15, %f3; fma.rn.f32 %f3, %f9, %f13, %f3;

    add.u64 %rd4, %rd4, 40;
    add.u64 %rd5, %rd5, 40;
    add.u32 %r20, %r20, 1;
    bra I8MMA_KLOOP;

I8MMA_STORE:
    shl.b32 %r21, %r11, 1;           // tig * 2
    add.u32 %r21, %r8, %r21;         // col0 = n_tile + tig * 2
    cvt.u64.u32 %rd11, %r21;

    setp.lt.u32 %p3, %r13, %r1;
    @!%p3 bra I8MMA_ROW1;
    mul.wide.u32 %rd12, %r13, %r2; add.u64 %rd12, %rd12, %rd11;
    shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;
    st.global.f32 [%rd12], %f0;
    st.global.f32 [%rd12+4], %f1;

I8MMA_ROW1:
    setp.lt.u32 %p4, %r14, %r1;
    @!%p4 bra I8MMA_RET;
    mul.wide.u32 %rd13, %r14, %r2; add.u64 %rd13, %rd13, %rd11;
    shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd3, %rd13;
    st.global.f32 [%rd13], %f2;
    st.global.f32 [%rd13+4], %f3;

I8MMA_RET:
    ret;
}
"#,
    "\0"
);

/// RAII handle for a captured & instantiated CUDA Graph executable (zero CPU launch overhead on replay).
pub struct CudaGraphExec {
    rt: Arc<CudaRuntime>,
    exec: CuGraphExec,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            self.rt.bind_ctx();
            let _sc = self.rt.scratch.lock().unwrap_or_else(|e| e.into_inner());
            self.rt.sync_stream();
            if let Some(destroy_fn) = self.rt.drv.cu_graph_exec_destroy {
                unsafe {
                    let _ = destroy_fn(self.exec);
                }
            }
            self.exec = std::ptr::null_mut();
        }
    }
}

/// Scoped recorder passed to `CudaRuntime::capture_graph` so callers can only enqueue
/// capture-safe device-only operations without re-locking `self.scratch`.
pub struct CudaGraphRecorder<'a> {
    rt: &'a CudaRuntime,
}

impl<'a> CudaGraphRecorder<'a> {
    /// Enqueue a device-only resident GEMV kernel for `dtype` into the capturing stream.
    pub unsafe fn launch_gemv_dtype(
        &self,
        dtype: u32,
        d_w: CuDevicePtr,
        d_x: CuDevicePtr,
        d_y: CuDevicePtr,
        rows: u32,
        cols: u32,
        n_tok: u32,
    ) -> Result<(), String> {
        if rows == 0
            || cols == 0
            || n_tok == 0
            || n_tok > 65535
            || !CudaRuntime::cols_aligned(dtype, cols as usize)
            || d_w == 0
            || (d_w & CudaRuntime::weight_ptr_align_mask(dtype)) != 0
            || d_x == 0
            || (d_x & 3) != 0
            || d_y == 0
            || (d_y & 3) != 0
        {
            return Err("invalid or misaligned gemv_dtype parameters".to_string());
        }
        let Some(func) = self.rt.kernel_for_dtype(dtype) else {
            return Err(format!("Unsupported CUDA dtype {}", dtype));
        };
        self.rt.launch_gemv_raw(func, d_w, d_x, d_y, rows, cols, n_tok)
    }
}

/// Live MoE Expert Cache telemetry snapshot reported by `CudaRuntime::moe_cache_stats()`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaMoeCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub promos: u64,
    pub async_prefetches: u64,
    pub hit_rate: f64,
}

pub struct CudaRuntime {
    drv: CudaDriver,
    ctx: CuContext,
    module: CuModule,
    module_mma: CuModule,
    stream: CuStream,
    copy_stream: CuStream,
    copy_event: CuEvent,
    fn_f32: CuFunction,
    fn_f16: CuFunction,
    fn_bf16: CuFunction,
    fn_q4_0: CuFunction,
    fn_q8_0: CuFunction,
    fn_q4_k: CuFunction,
    fn_q5_k: CuFunction,
    fn_q6_k: CuFunction,
    fn_silu_mul: CuFunction,
    fn_axpy: CuFunction,
    fn_argmax_p1: CuFunction,
    fn_moe_gu_q4_k: CuFunction,
    fn_moe_down_q6_k: CuFunction,
    fn_moe_down_q4_k: CuFunction,
    fn_moe_reduce: CuFunction,
    fn_quant_q8_1: CuFunction,
    fn_q4_k_dp4a: CuFunction,
    fn_q4_k_m4_dp4a: CuFunction,
    fn_q8_0_dp4a: CuFunction,
    fn_rms_norm: CuFunction,
    fn_add_inplace: CuFunction,
    fn_add_bias: CuFunction,
    #[allow(dead_code)]
    fn_sigmoid_mul: CuFunction,
    fn_gelu_mul: CuFunction,
    fn_relu2: CuFunction,
    fn_qk_rope_kv: CuFunction,
    fn_flash_gqa: CuFunction,
    fn_moe_router: CuFunction,
    fn_moe_gu_idx_q4_k: CuFunction,
    fn_moe_down_idx_q6_k: CuFunction,
    fn_moe_down_idx_q4_k: CuFunction,
    fn_q5_0: CuFunction,
    fn_moe_down_idx_q5_0: CuFunction,
    fn_moe_down_idx_q8_0: CuFunction,
    fn_moe_gu_situ_nvfp4: CuFunction,
    fn_moe_down_nvfp4: CuFunction,
    fn_moe_gu_situ_q8_0: CuFunction,
    fn_moe_reduce_add: CuFunction,
    fn_argmax_p2: CuFunction,
    fn_scale_softcap: CuFunction,
    fn_relu2_clamp: CuFunction,
    fn_q5_k_dp4a: CuFunction,
    fn_moe_gu_idx_q5_k: CuFunction,
    fn_moe_down_idx_q5_k: CuFunction,
    fn_moe_gu_idx_q6_k: CuFunction,
    fn_q4_1: CuFunction,
    fn_q5_1: CuFunction,
    fn_iq4_nl: CuFunction,
    fn_iq4_xs: CuFunction,
    fn_q2_k: CuFunction,
    fn_q3_k: CuFunction,
    fn_tq1_0: CuFunction,
    fn_tq2_0: CuFunction,
    fn_mxfp4: CuFunction,
    fn_nvfp4: CuFunction,
    fn_q1_0: CuFunction,
    fn_q2_0: CuFunction,
    fn_f8_e4m3: CuFunction,
    fn_fq4_g256: CuFunction,
    fn_fq4_g256_dp4a: CuFunction,
    fn_kv_write_nvfp4: CuFunction,
    fn_flash_gqa_nvfp4: CuFunction,
    fn_iq2_xxs: CuFunction,
    fn_iq2_xs: CuFunction,
    fn_iq3_xxs: CuFunction,
    fn_iq1_s: CuFunction,
    fn_iq3_s: CuFunction,
    fn_iq2_s: CuFunction,
    fn_iq1_m: CuFunction,
    fn_f32_to_f16_pad: CuFunction,
    fn_gemm_f16_mma: CuFunction,
    fn_gemm_q4_0_marlin: CuFunction,
    fn_flash_gqa_prefill: CuFunction,
    fn_gemm_q4_int8_mma: CuFunction,
    pub info: CudaDeviceInfo,
    scratch: Mutex<ScratchBufs>,
    moe_cache_hits: AtomicU64,
    moe_cache_misses: AtomicU64,
    moe_cache_promos: AtomicU64,
    moe_async_prefetches: AtomicU64,
}

unsafe impl Send for CudaRuntime {}
unsafe impl Sync for CudaRuntime {}

impl Drop for CudaRuntime {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.drv.cu_ctx_set_current)(self.ctx);
            if !self.stream.is_null() {
                let _ = (self.drv.cu_stream_synchronize)(self.stream);
            }
            if !self.copy_stream.is_null() {
                let _ = (self.drv.cu_stream_synchronize)(self.copy_stream);
            }
            let s = self.scratch.get_mut().unwrap_or_else(|e| e.into_inner());
            for ptr in [
                s.d_x, s.d_y, s.d_g, s.d_u, s.d_tmp, s.d_meta, s.d_am_val, s.d_am_idx, s.d_q8,
                s.d_rx, s.d_rh, s.d_rq, s.d_rk, s.d_rv, s.d_rag, s.d_ratt, s.d_rmid, s.d_rytmp,
                s.d_rsh, s.d_rids, s.d_rwts, s.d_ram1, s.d_mma_a, s.d_ple, s.d_tap,
            ] {
                if ptr != 0 {
                    let _ = (self.drv.cu_mem_free_v2)(ptr);
                }
            }
            if !s.h_stage.is_null() {
                let _ = (self.drv.cu_mem_free_host)(s.h_stage as *mut c_void);
            }
            if !s.h_up.is_null() {
                let _ = (self.drv.cu_mem_free_host)(s.h_up as *mut c_void);
            }
            if !s.pinned_stage_ptr.is_null() {
                let _ = (self.drv.cu_mem_free_host)(s.pinned_stage_ptr as *mut c_void);
            }
            *s = ScratchBufs::default();
            if !self.copy_event.is_null() {
                if let Some(destroy_ev) = self.drv.cu_event_destroy_v2 {
                    let _ = destroy_ev(self.copy_event);
                }
            }
            if !self.copy_stream.is_null() {
                let _ = (self.drv.cu_stream_destroy_v2)(self.copy_stream);
            }
            if !self.stream.is_null() {
                let _ = (self.drv.cu_stream_destroy_v2)(self.stream);
            }
            if !self.module_mma.is_null() {
                let _ = (self.drv.cu_module_unload)(self.module_mma);
            }
            if !self.module.is_null() {
                let _ = (self.drv.cu_module_unload)(self.module);
            }
            if !self.ctx.is_null() {
                let _ = (self.drv.cu_ctx_destroy_v2)(self.ctx);
            }
        }
    }
}

static CUDA_CLUSTER: OnceLock<Result<Vec<Arc<CudaRuntime>>, String>> = OnceLock::new();

/// Initialize and return all SM >= 7.0 CUDA GPUs in the system (up to 16 GPUs, e.g. 8x H200 = 1.13 TB or 8x B200 = 1.53 TB).
/// Ordered so index 0 is `NANOJSLLM_CUDA_DEVICE` (if set) or the GPU with the largest free VRAM.
pub fn get_cuda_cluster() -> &'static [Arc<CudaRuntime>] {
    match CUDA_CLUSTER.get_or_init(CudaRuntime::init_cluster) {
        Ok(v) => v.as_slice(),
        Err(_) => &[],
    }
}

pub fn get_cuda_result() -> Result<Arc<CudaRuntime>, String> {
    match CUDA_CLUSTER.get_or_init(CudaRuntime::init_cluster) {
        Ok(v) if !v.is_empty() => Ok(Arc::clone(&v[0])),
        Ok(_) => Err("no CUDA devices".to_string()),
        Err(e) => Err(e.clone()),
    }
}

pub fn get_cuda() -> Option<Arc<CudaRuntime>> {
    get_cuda_result().ok()
}

pub fn supports_dtype(dtype: u32) -> bool {
    matches!(
        dtype,
        0 | 1
            | 2
            | 3
            | 6
            | 7
            | 8
            | 10
            | 11
            | 12
            | 13
            | 14
            | 16
            | 17
            | 18
            | 19
            | 20
            | 21
            | 22
            | 23
            | 29
            | 30
            | 34
            | 35
            | 39
            | 40
            | 41
            | 42
            | 43
            | 44
    )
}

impl CudaRuntime {
    fn init_cluster() -> Result<Vec<Arc<Self>>, String> {
        let drv = CudaDriver::load()?;
        let mut count = 0i32;
        unsafe {
            if (drv.cu_init)(0) != CUDA_SUCCESS {
                return Err("cuInit failed".to_string());
            }
            if (drv.cu_device_get_count)(&mut count) != CUDA_SUCCESS || count <= 0 {
                return Err("no CUDA devices".to_string());
            }
        }
        let max_devs = count.min(16);
        let pinned_ord: Option<i32> = std::env::var("NANOJSLLM_CUDA_DEVICE")
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .filter(|&o| o >= 0 && o < max_devs);

        let mut rts: Vec<Self> = Vec::with_capacity(max_devs as usize);
        let mut first_err: Option<String> = None;
        for ord in 0..max_devs {
            match Self::init_device(ord, max_devs as usize) {
                Ok(rt) => rts.push(rt),
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        if rts.is_empty() {
            return Err(first_err.unwrap_or_else(|| "no supported SM >= 7.0 CUDA devices".to_string()));
        }
        // Order primary GPU first: explicit NANOJSLLM_CUDA_DEVICE if set, else largest free VRAM
        rts.sort_by(|a, b| {
            let a_pin = pinned_ord == Some(a.info.device_ordinal);
            let b_pin = pinned_ord == Some(b.info.device_ordinal);
            b_pin
                .cmp(&a_pin)
                .then_with(|| b.info.vram_free_mb.cmp(&a.info.vram_free_mb))
                .then_with(|| a.info.device_ordinal.cmp(&b.info.device_ordinal))
        });
        let cluster_total_mb: usize = rts.iter().map(|r| r.info.vram_total_mb).sum();
        let cluster_free_mb: usize = rts.iter().map(|r| r.info.vram_free_mb).sum();
        let active_cnt = rts.len();
        for rt in &mut rts {
            rt.info.device_count = active_cnt;
            rt.info.cluster_vram_total_mb = cluster_total_mb;
            rt.info.cluster_vram_free_mb = cluster_free_mb;
        }
        // Re-bind primary GPU context on calling thread before returning
        rts[0].bind_ctx();
        Ok(rts.into_iter().map(Arc::new).collect())
    }

    fn init_device(ordinal: i32, detected_count: usize) -> Result<Self, String> {
        let drv = CudaDriver::load()?;
        unsafe {
            let _ = (drv.cu_init)(0);
            let mut dev: CuDevice = 0;
            if (drv.cu_device_get)(&mut dev, ordinal) != CUDA_SUCCESS {
                return Err(format!("cuDeviceGet({}) failed", ordinal));
            }
            let mut name_buf = [0u8; 128];
            let _ = (drv.cu_device_get_name)(name_buf.as_mut_ptr(), 127, dev);
            let name_len = name_buf.iter().position(|&b| b == 0).unwrap_or(0);
            let name = String::from_utf8_lossy(&name_buf[..name_len]).trim().to_string();

            let mut sm_major = 0i32;
            let mut sm_minor = 0i32;
            let mut mp_count = 0i32;
            let mut tcc_mode = 0i32;
            let _ = (drv.cu_device_get_attribute)(&mut sm_major, 75 /* COMPUTE_CAPABILITY_MAJOR */, dev);
            let _ = (drv.cu_device_get_attribute)(&mut sm_minor, 76 /* COMPUTE_CAPABILITY_MINOR */, dev);
            let _ = (drv.cu_device_get_attribute)(&mut mp_count, 16 /* MULTIPROCESSOR_COUNT */, dev);
            let _ = (drv.cu_device_get_attribute)(&mut tcc_mode, 35 /* TCC_DRIVER */, dev);
            if sm_major < 7 {
                return Err(format!("GPU {} SM {}.{} < 7.0 unsupported", ordinal, sm_major, sm_minor));
            }

            let mut ctx: CuContext = std::ptr::null_mut();
            if (drv.cu_ctx_create_v2)(&mut ctx, 0, dev) != CUDA_SUCCESS || ctx.is_null() {
                return Err("cuCtxCreate_v2 failed".to_string());
            }
            let mut free_b = 0usize;
            let mut total_b = 0usize;
            let _ = (drv.cu_mem_get_info_v2)(&mut free_b, &mut total_b);

            let mut module: CuModule = std::ptr::null_mut();
            let mut err_log = vec![0u8; 4096];
            let mut opts: [i32; 2] = [
                5, // CU_JIT_ERROR_LOG_BUFFER
                6, // CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
            ];
            let mut opt_vals: [*mut c_void; 2] = [
                err_log.as_mut_ptr() as *mut c_void,
                err_log.len() as *mut c_void,
            ];
            let rc = (drv.cu_module_load_data_ex)(
                &mut module,
                CUDA_PTX_SRC.as_ptr() as *const c_void,
                2,
                opts.as_mut_ptr(),
                opt_vals.as_mut_ptr(),
            );
            if rc != CUDA_SUCCESS || module.is_null() {
                let log_end = err_log.iter().position(|&b| b == 0).unwrap_or(err_log.len());
                let msg = String::from_utf8_lossy(&err_log[..log_end]).trim().to_string();
                let _ = (drv.cu_ctx_destroy_v2)(ctx);
                return Err(format!("PTX JIT failed (rc={}): {}", rc, msg));
            }

            // Initialize 33,920-byte shared IQ codebook + parity sign LUT (`g_iq_tables`) in device global memory
            {
                let mut iq_tab = vec![0u8; 33920];
                iq_tab[0..17408].copy_from_slice(&crate::iq_grids::IQ_GRIDS_RAW);
                for i in 0..2048 {
                    let w = u16::from_le_bytes([
                        crate::iq_grids::IQ1S_PACKED[i * 2],
                        crate::iq_grids::IQ1S_PACKED[i * 2 + 1],
                    ]);
                    let base = 17408 + i * 8;
                    for j in 0..8 {
                        iq_tab[base + j] = ((w >> (j * 2)) & 3) as u8;
                    }
                }
                iq_tab[33792..33920].copy_from_slice(&crate::iq_grids::KSIGNS_IQ2XS);
                let mut d_iq_tab: CuDevicePtr = 0;
                let mut iq_tab_sz: usize = 0;
                if (drv.cu_module_get_global_v2)(
                    &mut d_iq_tab,
                    &mut iq_tab_sz,
                    module,
                    b"g_iq_tables\0".as_ptr(),
                ) != CUDA_SUCCESS
                    || d_iq_tab == 0
                    || iq_tab_sz < 33920
                    || (drv.cu_memcpy_htod_v2)(
                        d_iq_tab,
                        iq_tab.as_ptr() as *const c_void,
                        33920,
                    ) != CUDA_SUCCESS
                {
                    let _ = (drv.cu_module_unload)(module);
                    let _ = (drv.cu_ctx_destroy_v2)(ctx);
                    return Err("failed to upload g_iq_tables to CUDA module".to_string());
                }
            }

            let get_fn = |sym: &[u8]| -> Result<CuFunction, String> {
                let mut f: CuFunction = std::ptr::null_mut();
                if (drv.cu_module_get_function)(&mut f, module, sym.as_ptr()) != CUDA_SUCCESS || f.is_null() {
                    Err(format!("missing PTX kernel {:?}", std::str::from_utf8(sym)))
                } else {
                    Ok(f)
                }
            };
            let fns_res = (|| -> Result<_, String> {
                let g1 = (
                    get_fn(b"gemv_f32\0")?,
                    get_fn(b"gemv_f16\0")?,
                    get_fn(b"gemv_bf16\0")?,
                    get_fn(b"gemv_q4_0\0")?,
                    get_fn(b"gemv_q8_0\0")?,
                    get_fn(b"gemv_q4_k\0")?,
                    get_fn(b"gemv_q5_k\0")?,
                    get_fn(b"gemv_q6_k\0")?,
                    get_fn(b"silu_mul_f32\0")?,
                    get_fn(b"axpy_f32\0")?,
                    get_fn(b"argmax_p1_f32\0")?,
                    get_fn(b"moe_gu_silu_q4_k\0")?,
                    get_fn(b"moe_down_q6_k\0")?,
                    get_fn(b"moe_down_q4_k\0")?,
                    get_fn(b"moe_reduce_f32\0")?,
                );
                let g2 = (
                    get_fn(b"quant_f32_to_q8_1\0")?,
                    get_fn(b"gemv_q4_k_dp4a\0")?,
                    get_fn(b"gemm_q4_k_m4_dp4a\0")?,
                    get_fn(b"gemv_q8_0_dp4a\0")?,
                    get_fn(b"rms_norm_f32\0")?,
                    get_fn(b"add_inplace_f32\0")?,
                    get_fn(b"add_bias_f32\0")?,
                    get_fn(b"sigmoid_mul_f32\0")?,
                    get_fn(b"gelu_mul_f32\0")?,
                    get_fn(b"relu2_f32\0")?,
                    get_fn(b"qk_norm_rope_kv_f16\0")?,
                    get_fn(b"flash_gqa_decode_f16\0")?,
                    get_fn(b"moe_topk_router_f32\0")?,
                    get_fn(b"moe_gu_silu_idx_q4_k_dp4a\0")?,
                    get_fn(b"moe_down_idx_q6_k\0")?,
                    get_fn(b"moe_down_idx_q4_k_dp4a\0")?,
                    get_fn(b"gemv_q5_0\0")?,
                    get_fn(b"moe_down_idx_q5_0\0")?,
                    get_fn(b"moe_down_idx_q8_0\0")?,
                    get_fn(b"moe_gu_situ_nvfp4\0")?,
                    get_fn(b"moe_down_nvfp4\0")?,
                    get_fn(b"moe_gu_situ_q8_0\0")?,
                    get_fn(b"moe_reduce_add_f32\0")?,
                    get_fn(b"argmax_p2_f32\0")?,
                );
                let g3 = (
                    get_fn(b"scale_softcap_f32\0")?,
                    get_fn(b"relu2_clamp_f32\0")?,
                    get_fn(b"gemv_q5_k_dp4a\0")?,
                    get_fn(b"moe_gu_silu_idx_q5_k_dp4a\0")?,
                    get_fn(b"moe_down_idx_q5_k_dp4a\0")?,
                    get_fn(b"moe_gu_silu_idx_q6_k\0")?,
                    get_fn(b"gemv_q4_1\0")?,
                    get_fn(b"gemv_q5_1\0")?,
                    get_fn(b"gemv_iq4_nl\0")?,
                    get_fn(b"gemv_iq4_xs\0")?,
                    get_fn(b"gemv_q2_k\0")?,
                    get_fn(b"gemv_q3_k\0")?,
                    get_fn(b"gemv_tq1_0\0")?,
                    get_fn(b"gemv_tq2_0\0")?,
                    get_fn(b"gemv_mxfp4\0")?,
                    get_fn(b"gemv_nvfp4\0")?,
                );
                let g4 = (
                    get_fn(b"gemv_q1_0\0")?,
                    get_fn(b"gemv_q2_0\0")?,
                    get_fn(b"gemv_f8_e4m3\0")?,
                    get_fn(b"gemv_fq4_g256\0")?,
                    get_fn(b"gemv_fq4_g256_dp4a\0")?,
                    get_fn(b"kv_write_nvfp4\0")?,
                    get_fn(b"flash_gqa_decode_nvfp4\0")?,
                    get_fn(b"gemv_iq2_xxs\0")?,
                    get_fn(b"gemv_iq2_xs\0")?,
                    get_fn(b"gemv_iq3_xxs\0")?,
                    get_fn(b"gemv_iq1_s\0")?,
                    get_fn(b"gemv_iq3_s\0")?,
                    get_fn(b"gemv_iq2_s\0")?,
                    get_fn(b"gemv_iq1_m\0")?,
                );
                Ok((g1, g2, g3, g4))
            })();
            let (
                (
                    fn_f32,
                    fn_f16,
                    fn_bf16,
                    fn_q4_0,
                    fn_q8_0,
                    fn_q4_k,
                    fn_q5_k,
                    fn_q6_k,
                    fn_silu_mul,
                    fn_axpy,
                    fn_argmax_p1,
                    fn_moe_gu_q4_k,
                    fn_moe_down_q6_k,
                    fn_moe_down_q4_k,
                    fn_moe_reduce,
                ),
                (
                    fn_quant_q8_1,
                    fn_q4_k_dp4a,
                    fn_q4_k_m4_dp4a,
                    fn_q8_0_dp4a,
                    fn_rms_norm,
                    fn_add_inplace,
                    fn_add_bias,
                    fn_sigmoid_mul,
                    fn_gelu_mul,
                    fn_relu2,
                    fn_qk_rope_kv,
                    fn_flash_gqa,
                    fn_moe_router,
                    fn_moe_gu_idx_q4_k,
                    fn_moe_down_idx_q6_k,
                    fn_moe_down_idx_q4_k,
                    fn_q5_0,
                    fn_moe_down_idx_q5_0,
                    fn_moe_down_idx_q8_0,
                    fn_moe_gu_situ_nvfp4,
                    fn_moe_down_nvfp4,
                    fn_moe_gu_situ_q8_0,
                    fn_moe_reduce_add,
                    fn_argmax_p2,
                ),
                (
                    fn_scale_softcap,
                    fn_relu2_clamp,
                    fn_q5_k_dp4a,
                    fn_moe_gu_idx_q5_k,
                    fn_moe_down_idx_q5_k,
                    fn_moe_gu_idx_q6_k,
                    fn_q4_1,
                    fn_q5_1,
                    fn_iq4_nl,
                    fn_iq4_xs,
                    fn_q2_k,
                    fn_q3_k,
                    fn_tq1_0,
                    fn_tq2_0,
                    fn_mxfp4,
                    fn_nvfp4,
                ),
                (
                    fn_q1_0,
                    fn_q2_0,
                    fn_f8_e4m3,
                    fn_fq4_g256,
                    fn_fq4_g256_dp4a,
                    fn_kv_write_nvfp4,
                    fn_flash_gqa_nvfp4,
                    fn_iq2_xxs,
                    fn_iq2_xs,
                    fn_iq3_xxs,
                    fn_iq1_s,
                    fn_iq3_s,
                    fn_iq2_s,
                    fn_iq1_m,
                ),
            ) = match fns_res {
                Ok(v) => v,
                Err(e) => {
                    let _ = (drv.cu_module_unload)(module);
                    let _ = (drv.cu_ctx_destroy_v2)(ctx);
                    return Err(e);
                }
            };

            let mut stream: CuStream = std::ptr::null_mut();
            if (drv.cu_stream_create)(&mut stream, 1 /* CU_STREAM_NON_BLOCKING */) != CUDA_SUCCESS {
                stream = std::ptr::null_mut();
            }
            let mut copy_stream: CuStream = std::ptr::null_mut();
            if (drv.cu_stream_create)(&mut copy_stream, 1 /* CU_STREAM_NON_BLOCKING */) != CUDA_SUCCESS {
                copy_stream = std::ptr::null_mut();
            }
            let mut copy_event: CuEvent = std::ptr::null_mut();
            if let Some(ev_create) = drv.cu_event_create {
                if ev_create(&mut copy_event, 2 /* CU_EVENT_DISABLE_TIMING */) != CUDA_SUCCESS {
                    copy_event = std::ptr::null_mut();
                }
            }
            let mut init_scratch = ScratchBufs::default();
            let pin_cap = 16 * 1_048_576usize;
            let mut pin_raw: *mut c_void = std::ptr::null_mut();
            if (drv.cu_mem_host_alloc)(&mut pin_raw, pin_cap, 0) == CUDA_SUCCESS && !pin_raw.is_null() {
                init_scratch.pinned_stage_ptr = pin_raw as *mut u8;
                init_scratch.pinned_stage_cap = pin_cap;
            }

            // Optional sm_80+ Hardware Tensor Core MMA module (Ampere / Ada / Hopper / Blackwell)
            let mut module_mma: CuModule = std::ptr::null_mut();
            let mut fn_f32_to_f16_pad: CuFunction = std::ptr::null_mut();
            let mut fn_gemm_f16_mma: CuFunction = std::ptr::null_mut();
            let mut fn_gemm_q4_0_marlin: CuFunction = std::ptr::null_mut();
            let mut fn_flash_gqa_prefill: CuFunction = std::ptr::null_mut();
            let mut fn_gemm_q4_int8_mma: CuFunction = std::ptr::null_mut();
            if sm_major >= 8 {
                let mut mma_err = vec![0u8; 2048];
                let mut mma_opts: [i32; 2] = [5, 6];
                let mut mma_vals: [*mut c_void; 2] = [
                    mma_err.as_mut_ptr() as *mut c_void,
                    mma_err.len() as *mut c_void,
                ];
                let mrc = (drv.cu_module_load_data_ex)(
                    &mut module_mma,
                    CUDA_PTX_MMA_SRC.as_ptr() as *const c_void,
                    2,
                    mma_opts.as_mut_ptr(),
                    mma_vals.as_mut_ptr(),
                );
                if mrc == CUDA_SUCCESS && !module_mma.is_null() {
                    let ok1 = (drv.cu_module_get_function)(&mut fn_f32_to_f16_pad, module_mma, b"f32_to_f16_pad\0".as_ptr()) == CUDA_SUCCESS;
                    let ok2 = (drv.cu_module_get_function)(&mut fn_gemm_f16_mma, module_mma, b"gemm_f16_mma_m16n8k16\0".as_ptr()) == CUDA_SUCCESS;
                    let ok3 = (drv.cu_module_get_function)(&mut fn_gemm_q4_0_marlin, module_mma, b"gemm_q4_0_marlin_mma_m16n8k16\0".as_ptr()) == CUDA_SUCCESS;
                    let ok4 = (drv.cu_module_get_function)(&mut fn_flash_gqa_prefill, module_mma, b"flash_gqa_prefill_f16\0".as_ptr()) == CUDA_SUCCESS;
                    let ok5 = (drv.cu_module_get_function)(&mut fn_gemm_q4_int8_mma, module_mma, b"gemm_q4_int8_mma_m16n8k32\0".as_ptr()) == CUDA_SUCCESS;
                    if !ok1 || !ok2 || !ok3 || !ok4 || !ok5 || fn_f32_to_f16_pad.is_null() || fn_gemm_f16_mma.is_null() {
                        let _ = (drv.cu_module_unload)(module_mma);
                        module_mma = std::ptr::null_mut();
                        fn_f32_to_f16_pad = std::ptr::null_mut();
                        fn_gemm_f16_mma = std::ptr::null_mut();
                        fn_gemm_q4_0_marlin = std::ptr::null_mut();
                        fn_flash_gqa_prefill = std::ptr::null_mut();
                        fn_gemm_q4_int8_mma = std::ptr::null_mut();
                    }
                } else {
                    let nul = mma_err.iter().position(|&b| b == 0).unwrap_or(mma_err.len());
                    let msg = String::from_utf8_lossy(&mma_err[..nul]);
                    crate::supervisor::log_warn("cuda", format!("PTX MMA JIT failed rc={}: {}", mrc, msg.trim()));
                    module_mma = std::ptr::null_mut();
                }
            }

            Ok(Self {
                drv,
                ctx,
                module,
                module_mma,
                stream,
                copy_stream,
                copy_event,
                fn_f32,
                fn_f16,
                fn_bf16,
                fn_q4_0,
                fn_q8_0,
                fn_q4_k,
                fn_q5_k,
                fn_q6_k,
                fn_silu_mul,
                fn_axpy,
                fn_argmax_p1,
                fn_moe_gu_q4_k,
                fn_moe_down_q6_k,
                fn_moe_down_q4_k,
                fn_moe_reduce,
                fn_quant_q8_1,
                fn_q4_k_dp4a,
                fn_q4_k_m4_dp4a,
                fn_q8_0_dp4a,
                fn_rms_norm,
                fn_add_inplace,
                fn_add_bias,
                fn_sigmoid_mul,
                fn_gelu_mul,
                fn_relu2,
                fn_qk_rope_kv,
                fn_flash_gqa,
                fn_moe_router,
                fn_moe_gu_idx_q4_k,
                fn_moe_down_idx_q6_k,
                fn_moe_down_idx_q4_k,
                fn_q5_0,
                fn_moe_down_idx_q5_0,
                fn_moe_down_idx_q8_0,
                fn_moe_gu_situ_nvfp4,
                fn_moe_down_nvfp4,
                fn_moe_gu_situ_q8_0,
                fn_moe_reduce_add,
                fn_argmax_p2,
                fn_scale_softcap,
                fn_relu2_clamp,
                fn_q5_k_dp4a,
                fn_moe_gu_idx_q5_k,
                fn_moe_down_idx_q5_k,
                fn_moe_gu_idx_q6_k,
                fn_q4_1,
                fn_q5_1,
                fn_iq4_nl,
                fn_iq4_xs,
                fn_q2_k,
                fn_q3_k,
                fn_tq1_0,
                fn_tq2_0,
                fn_mxfp4,
                fn_nvfp4,
                fn_q1_0,
                fn_q2_0,
                fn_f8_e4m3,
                fn_fq4_g256,
                fn_fq4_g256_dp4a,
                fn_kv_write_nvfp4,
                fn_flash_gqa_nvfp4,
                fn_iq2_xxs,
                fn_iq2_xs,
                fn_iq3_xxs,
                fn_iq1_s,
                fn_iq3_s,
                fn_iq2_s,
                fn_iq1_m,
                fn_f32_to_f16_pad,
                fn_gemm_f16_mma,
                fn_gemm_q4_0_marlin,
                fn_flash_gqa_prefill,
                fn_gemm_q4_int8_mma,
                info: CudaDeviceInfo {
                    name,
                    device_ordinal: ordinal,
                    device_count: detected_count.max(1),
                    is_tcc_driver: tcc_mode != 0,
                    sm_major,
                    sm_minor,
                    mp_count,
                    vram_total_mb: total_b / 1_048_576,
                    vram_free_mb: free_b / 1_048_576,
                    cluster_vram_total_mb: total_b / 1_048_576,
                    cluster_vram_free_mb: free_b / 1_048_576,
                },
                scratch: Mutex::new(init_scratch),
                moe_cache_hits: AtomicU64::new(0),
                moe_cache_misses: AtomicU64::new(0),
                moe_cache_promos: AtomicU64::new(0),
                moe_async_prefetches: AtomicU64::new(0),
            })
        }
    }

    #[inline]
    fn bind_ctx(&self) {
        unsafe {
            let _ = (self.drv.cu_ctx_set_current)(self.ctx);
        }
    }

    pub fn free_vram_bytes(&self) -> usize {
        self.vram_free_total_bytes().0
    }

    /// Returns Windows WDDM commit ceiling ONLY when running under consumer WDDM driver mode.
    /// Data-center TCC GPUs (`is_tcc_driver == true`: H100/H200/B200/A100/RTX PRO 6000) and Linux GPUs
    /// do not consume Windows WDDM virtual commit charge and return `None` (unlocking 100% of 1TB+ VRAM).
    #[inline]
    pub fn avail_wddm_commit_bytes(&self) -> Option<usize> {
        if self.info.is_tcc_driver {
            None
        } else {
            host_avail_commit_bytes()
        }
    }

    /// Live GPU VRAM telemetry: returns `(free_bytes, total_bytes)` directly from `cuMemGetInfo_v2`.
    pub fn vram_free_total_bytes(&self) -> (usize, usize) {
        self.bind_ctx();
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        unsafe {
            if (self.drv.cu_mem_get_info_v2)(&mut free_b, &mut total_b) == CUDA_SUCCESS {
                (free_b, total_b)
            } else {
                (0, 0)
            }
        }
    }

    /// Live MoE Expert Cache hit/miss/promotion/async-prefetch telemetry snapshot.
    pub fn moe_cache_stats(&self) -> CudaMoeCacheStats {
        let hits = self.moe_cache_hits.load(Ordering::Relaxed);
        let misses = self.moe_cache_misses.load(Ordering::Relaxed);
        let promos = self.moe_cache_promos.load(Ordering::Relaxed);
        let async_prefetches = self.moe_async_prefetches.load(Ordering::Relaxed);
        let total = hits.saturating_add(misses);
        let hit_rate = if total > 0 { hits as f64 / total as f64 } else { 0.0 };
        CudaMoeCacheStats {
            hits,
            misses,
            promos,
            async_prefetches,
            hit_rate,
        }
    }

    /// Returns `true` when dedicated async `copy_stream` + `cuEvent` + pinned host staging are active.
    #[inline]
    pub fn has_async_copy(&self) -> bool {
        !self.copy_stream.is_null()
            && !self.copy_event.is_null()
            && self.drv.cu_event_record.is_some()
            && self.drv.cu_stream_wait_event.is_some()
    }

    /// Returns `true` when SM80+/SM86+ INT8 Tensor-Core `mma.sync.aligned.m16n8k32` is compiled & ready.
    #[inline]
    pub fn has_int8_tensor_core_mma(&self) -> bool {
        !self.fn_gemm_q4_int8_mma.is_null()
    }

    fn kernel_for_dtype(&self, dtype: u32) -> Option<CuFunction> {
        match dtype {
            0 => Some(self.fn_f32),
            1 => Some(self.fn_f16),
            2 => Some(self.fn_q4_0),
            3 => Some(self.fn_q4_1),
            6 => Some(self.fn_q5_0),
            7 => Some(self.fn_q5_1),
            8 => Some(self.fn_q8_0),
            10 => Some(self.fn_q2_k),
            11 => Some(self.fn_q3_k),
            12 => Some(self.fn_q4_k),
            13 => Some(self.fn_q5_k),
            14 => Some(self.fn_q6_k),
            16 => Some(self.fn_iq2_xxs),
            17 => Some(self.fn_iq2_xs),
            18 => Some(self.fn_iq3_xxs),
            19 => Some(self.fn_iq1_s),
            20 => Some(self.fn_iq4_nl),
            21 => Some(self.fn_iq3_s),
            22 => Some(self.fn_iq2_s),
            23 => Some(self.fn_iq4_xs),
            29 => Some(self.fn_iq1_m),
            30 => Some(self.fn_bf16),
            34 => Some(self.fn_tq1_0),
            35 => Some(self.fn_tq2_0),
            39 => Some(self.fn_mxfp4),
            40 => Some(self.fn_nvfp4),
            41 => Some(self.fn_q1_0),
            42 => Some(self.fn_q2_0),
            43 => Some(self.fn_f8_e4m3),
            44 => Some(self.fn_fq4_g256),
            _ => None,
        }
    }
}

/// Returns `true` if `dtype` has a native zero-crate CUDA PTX GPU kernel.
#[inline]
pub fn dtype_gpu_supported(dtype: u32) -> bool {
    supports_dtype(dtype)
}

/// Returns `true` if `dtype` and `cols` are supported by native CUDA PTX GPU kernels.
#[inline]
pub fn dtype_cols_gpu_supported(dtype: u32, cols: usize) -> bool {
    supports_dtype(dtype) && CudaRuntime::cols_aligned(dtype, cols)
}

impl CudaRuntime {

    fn ensure_buf(&self, ptr: &mut CuDevicePtr, cap: &mut usize, need: usize) -> Result<CuDevicePtr, String> {
        if *cap >= need && *ptr != 0 {
            return Ok(*ptr);
        }
        unsafe {
            if *ptr != 0 {
                // Synchronize stream before freeing device scratch buffer in case async kernels/copies reference it
                self.sync_stream();
                let _ = (self.drv.cu_mem_free_v2)(*ptr);
                *ptr = 0;
                *cap = 0;
            }
            let alloc_sz = need
                .checked_next_power_of_two()
                .ok_or_else(|| format!("cuMemAlloc_v2({}) size overflow", need))?
                .max(4096);
            let mut p: CuDevicePtr = 0;
            if (self.drv.cu_mem_alloc_v2)(&mut p, alloc_sz) != CUDA_SUCCESS {
                return Err(format!("cuMemAlloc_v2({}) failed", alloc_sz));
            }
            *ptr = p;
            *cap = alloc_sz;
            Ok(p)
        }
    }

    /// Ensure page-locked pinned host staging buffer (eliminates WDDM pageable shadow-copy stalls!).
    fn ensure_host_stage(&self, ptr: &mut *mut u8, cap: &mut usize, need: usize) -> Option<*mut u8> {
        if *cap >= need && !ptr.is_null() {
            return Some(*ptr);
        }
        unsafe {
            if !ptr.is_null() {
                // Synchronize stream BEFORE freeing pinned host staging memory (prevents async H2D/D2H UAF!)
                self.sync_stream();
                let _ = (self.drv.cu_mem_free_host)(*ptr as *mut c_void);
                *ptr = std::ptr::null_mut();
                *cap = 0;
            }
            let alloc_sz = need.checked_next_power_of_two()?.max(65536);
            let mut hp: *mut c_void = std::ptr::null_mut();
            if (self.drv.cu_mem_host_alloc)(&mut hp, alloc_sz, 0) != CUDA_SUCCESS || hp.is_null() {
                return None;
            }
            *ptr = hp as *mut u8;
            *cap = alloc_sz;
            Some(*ptr)
        }
    }

    /// Fast page-locked pinned async upload (stages through 16 MB pinned host buffer -> ~8-10x faster on Windows WDDM!).
    pub fn upload_bytes_async(&self, data: &[u8]) -> Result<CuDevicePtr, String> {
        if data.is_empty() {
            return Err("empty buffer".to_string());
        }
        self.bind_ctx();
        let mut sc_guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sc = &mut *sc_guard;
        let chunk_cap = data.len().min(16 * 1_048_576);
        let h_up = self.ensure_host_stage(&mut sc.h_up, &mut sc.cap_h_up, chunk_cap);
        unsafe {
            let mut p: CuDevicePtr = 0;
            if (self.drv.cu_mem_alloc_v2)(&mut p, data.len()) != CUDA_SUCCESS {
                return Err(format!("cuMemAlloc_v2({}) OOM", data.len()));
            }
            if let Some(hp) = h_up {
                let mut off = 0usize;
                while off < data.len() {
                    let n = (data.len() - off).min(sc.cap_h_up);
                    // Wait for prior staged copy on `h_up` before overwriting pinned host memory
                    if (self.drv.cu_stream_synchronize)(self.stream) != CUDA_SUCCESS {
                        let _ = (self.drv.cu_mem_free_v2)(p);
                        return Err("cuStreamSynchronize failed during staged upload".to_string());
                    }
                    std::ptr::copy_nonoverlapping(data.as_ptr().add(off), hp, n);
                    if (self.drv.cu_memcpy_htod_async_v2)(
                        p + off as u64,
                        hp as *const c_void,
                        n,
                        self.stream,
                    ) != CUDA_SUCCESS
                    {
                        let _ = (self.drv.cu_stream_synchronize)(self.stream);
                        let _ = (self.drv.cu_mem_free_v2)(p);
                        return Err("cuMemcpyHtoDAsync_v2 failed".to_string());
                    }
                    off += n;
                }
            } else {
                if (self.drv.cu_memcpy_htod_v2)(p, data.as_ptr() as *const c_void, data.len()) != CUDA_SUCCESS
                    || (self.drv.cu_stream_synchronize)(std::ptr::null_mut()) != CUDA_SUCCESS
                {
                    let _ = (self.drv.cu_mem_free_v2)(p);
                    return Err("cuMemcpyHtoD_v2 failed".to_string());
                }
            }
            Ok(p)
        }
    }

    pub fn flush_uploads(&self) {
        self.bind_ctx();
        let mut sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        self.sync_stream();
        // Release 16 MB pinned upload staging buffer once weight transfer completes
        if !sc.h_up.is_null() {
            unsafe {
                let _ = (self.drv.cu_mem_free_host)(sc.h_up as *mut c_void);
            }
            sc.h_up = std::ptr::null_mut();
            sc.cap_h_up = 0;
        }
    }

    pub fn upload_bytes(&self, data: &[u8]) -> Result<CuDevicePtr, String> {
        let p = self.upload_bytes_async(data)?;
        self.flush_uploads();
        Ok(p)
    }

    pub fn upload_f32_slice(&self, vals: &[f32]) -> Result<CuDevicePtr, String> {
        if vals.is_empty() {
            return Err("empty f32 slice".to_string());
        }
        let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
        self.upload_bytes_async(bytes)
    }

    #[inline]
    unsafe fn alloc_zeroed_async_nosync(&self, nbytes: usize) -> Result<CuDevicePtr, String> {
        if nbytes == 0 {
            return Ok(0);
        }
        let mut p: CuDevicePtr = 0;
        if (self.drv.cu_mem_alloc_v2)(&mut p, nbytes) != CUDA_SUCCESS {
            return Err(format!("cuMemAlloc_v2({}) OOM", nbytes));
        }
        if (self.drv.cu_memset_d8_async)(p, 0, nbytes, self.stream) != CUDA_SUCCESS {
            self.sync_stream();
            let _ = (self.drv.cu_mem_free_v2)(p);
            return Err("cuMemsetD8Async failed".to_string());
        }
        Ok(p)
    }

    pub fn alloc_zeroed(&self, nbytes: usize) -> Result<CuDevicePtr, String> {
        if nbytes == 0 {
            return Ok(0);
        }
        self.bind_ctx();
        let _sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let p = self.alloc_zeroed_async_nosync(nbytes)?;
            if (self.drv.cu_stream_synchronize)(self.stream) != CUDA_SUCCESS {
                self.sync_stream();
                let _ = (self.drv.cu_mem_free_v2)(p);
                return Err("cuStreamSynchronize after cuMemsetD8Async failed".to_string());
            }
            Ok(p)
        }
    }

    pub fn copy_dtoh_bytes(&self, d_src: CuDevicePtr, dst: &mut [u8]) -> bool {
        if dst.is_empty() || d_src == 0 {
            return true;
        }
        self.bind_ctx();
        let _sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let ok = (self.drv.cu_memcpy_dtoh_async_v2)(
                dst.as_mut_ptr() as *mut c_void,
                d_src,
                dst.len(),
                self.stream,
            ) == CUDA_SUCCESS;
            let sync_ok = (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
            ok && sync_ok
        }
    }

    pub fn copy_htod_bytes(&self, d_dst: CuDevicePtr, src: &[u8]) -> bool {
        if src.is_empty() || d_dst == 0 {
            return true;
        }
        self.bind_ctx();
        let _sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let ok = (self.drv.cu_memcpy_htod_async_v2)(
                d_dst,
                src.as_ptr() as *const c_void,
                src.len(),
                self.stream,
            ) == CUDA_SUCCESS;
            let sync_ok = (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
            ok && sync_ok
        }
    }

    pub fn free_dev_ptr(&self, ptr: CuDevicePtr) {
        if ptr != 0 {
            self.bind_ctx();
            let _sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            self.sync_all_streams();
            unsafe {
                let _ = (self.drv.cu_mem_free_v2)(ptr);
            }
        }
    }

    #[inline]
    fn free_dev_ptr_bound(&self, ptr: CuDevicePtr) {
        if ptr != 0 {
            unsafe {
                let _ = (self.drv.cu_mem_free_v2)(ptr);
            }
        }
    }

    #[inline]
    fn sync_stream(&self) {
        unsafe {
            let _ = (self.drv.cu_stream_synchronize)(self.stream);
        }
    }

    #[inline]
    fn sync_all_streams(&self) {
        unsafe {
            let _ = (self.drv.cu_stream_synchronize)(self.stream);
            if !self.copy_stream.is_null() {
                let _ = (self.drv.cu_stream_synchronize)(self.copy_stream);
            }
        }
    }

    #[inline]
    pub const fn weight_ptr_align_mask(dtype: u32) -> u64 {
        match dtype {
            0 | 12 | 13 | 23 | 44 => 3,
            39 | 40 | 43 => 0,
            1 | 2 | 3 | 6 | 7 | 8 | 10 | 11 | 14 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 29 | 30
            | 34 | 35 | 41 | 42 => 1,
            _ => 3,
        }
    }

    #[inline]
    fn cols_aligned(dtype: u32, cols: usize) -> bool {
        if cols == 0 {
            return false;
        }
        match dtype {
            2 | 3 | 6 | 7 | 8 | 20 | 39 => cols % 32 == 0,
            40 | 42 => cols % 64 == 0,
            41 => cols % 128 == 0,
            10 | 11 | 12 | 13 | 14 | 16 | 17 | 18 | 19 | 21 | 22 | 23 | 29 | 34 | 35 | 44 => {
                cols % 256 == 0
            }
            _ => true,
        }
    }

    unsafe fn launch_gemv_raw(
        &self,
        func: CuFunction,
        d_w: CuDevicePtr,
        d_x: CuDevicePtr,
        d_y: CuDevicePtr,
        rows: u32,
        cols: u32,
        n_tok: u32,
    ) -> Result<(), String> {
        if func.is_null()
            || rows == 0
            || cols == 0
            || n_tok == 0
            || n_tok > 65535
            || d_w == 0
            || d_x == 0
            || d_y == 0
            || (d_x & 3) != 0
            || (d_y & 3) != 0
        {
            return Err("invalid gemv launch parameters or null/misaligned device pointer".to_string());
        }
        let mut p_w = d_w;
        let mut p_x = d_x;
        let mut p_y = d_y;
        let mut p_r = rows;
        let mut p_c = cols;
        let mut args: [*mut c_void; 5] = [
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_r as *mut u32 as *mut c_void,
            &mut p_c as *mut u32 as *mut c_void,
        ];
        let grid_x = (rows + 3) / 4;
        let rc = (self.drv.cu_launch_kernel)(
            func,
            grid_x,
            n_tok,
            1,
            128,
            1,
            1,
            0,
            self.stream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        if rc != CUDA_SUCCESS {
            Err(format!("cuLaunchKernel(gemv) rc={}", rc))
        } else {
            Ok(())
        }
    }

    /// Returns `true` if sm_80+ Hardware Tensor Core MMA (`mma.sync.aligned.m16n8k16`) is loaded.
    pub fn has_tensor_core_mma(&self) -> bool {
        !self.fn_gemm_f16_mma.is_null() && !self.fn_f32_to_f16_pad.is_null()
    }

    /// Returns `true` if the CUDA Driver supports stream-capture CUDA Graphs.
    pub fn has_cuda_graphs(&self) -> bool {
        !self.stream.is_null()
            && self.drv.cu_stream_begin_capture.is_some()
            && self.drv.cu_stream_end_capture.is_some()
            && self.drv.cu_graph_instantiate_with_flags.is_some()
            && self.drv.cu_graph_launch.is_some()
            && self.drv.cu_graph_exec_destroy.is_some()
            && self.drv.cu_graph_destroy.is_some()
    }

    /// Execute `Y[M, N] = X[M, K] @ W_f16[N, K]^T` on hardware Tensor Cores (`mma.sync.aligned.m16n8k16`).
    pub fn matmul_f16_tensor_core(
        &self,
        d_w_f16: CuDevicePtr,
        x_flat: &[f32],
        n_tok: usize,
        rows: usize,
        cols: usize,
        out_flat: &mut [f32],
    ) -> bool {
        if !self.has_tensor_core_mma()
            || d_w_f16 == 0
            || (d_w_f16 & 3) != 0
            || n_tok == 0
            || rows == 0
            || cols == 0
            || rows > u32::MAX as usize
            || cols > u32::MAX as usize
            || rows % 8 != 0
            || cols % 16 != 0
            || n_tok.checked_mul(cols).map_or(true, |n| x_flat.len() < n)
            || n_tok.checked_mul(rows).map_or(true, |n| out_flat.len() < n)
        {
            return false;
        }
        let Some(m_pad) = n_tok.checked_add(15).map(|v| v & !15) else {
            return false;
        };
        if m_pad > 65535 * 16 {
            return false;
        }
        let Some(tot_el_us) = m_pad.checked_mul(cols) else {
            return false;
        };
        if tot_el_us > (u32::MAX - 255) as usize {
            return false;
        }
        let (Some(xb), Some(ab), Some(yb)) = (
            n_tok.checked_mul(cols).and_then(|n| n.checked_mul(4)),
            tot_el_us.checked_mul(2),
            n_tok.checked_mul(rows).and_then(|n| n.checked_mul(4)),
        ) else {
            return false;
        };
        self.bind_ctx();
        let mut sc_guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sc = &mut *sc_guard;
        let Ok(d_x) = self.ensure_buf(&mut sc.d_x, &mut sc.cap_x, xb) else {
            return false;
        };
        let Ok(d_a) = self.ensure_buf(&mut sc.d_mma_a, &mut sc.cap_mma_a, ab) else {
            return false;
        };
        let Ok(d_y) = self.ensure_buf(&mut sc.d_y, &mut sc.cap_y, yb) else {
            return false;
        };
        unsafe {
            if (self.drv.cu_memcpy_htod_async_v2)(d_x, x_flat.as_ptr() as *const c_void, xb, self.stream)
                != CUDA_SUCCESS
            {
                self.sync_stream();
                return false;
            }
            // 1. Convert X_f32[M, K] -> zero-padded A_f16[M_pad, K]
            let mut p_src = d_x;
            let mut p_dst = d_a;
            let mut p_m = n_tok as u32;
            let mut p_mp = m_pad as u32;
            let mut p_k = cols as u32;
            let mut args_p: [*mut c_void; 5] = [
                &mut p_src as *mut u64 as *mut c_void,
                &mut p_dst as *mut u64 as *mut c_void,
                &mut p_m as *mut u32 as *mut c_void,
                &mut p_mp as *mut u32 as *mut c_void,
                &mut p_k as *mut u32 as *mut c_void,
            ];
            let gx_p = tot_el_us.div_ceil(256).clamp(1, 1_048_576) as u32;
            if (self.drv.cu_launch_kernel)(
                self.fn_f32_to_f16_pad,
                gx_p,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                args_p.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                self.sync_stream();
                return false;
            }
            // 2. Launch Tensor Core mma.sync.aligned.m16n8k16 kernel
            let mut p_w = d_w_f16;
            let mut p_a = d_a;
            let mut p_y = d_y;
            let mut p_m2 = n_tok as u32;
            let mut p_n2 = rows as u32;
            let mut p_k2 = cols as u32;
            let mut args_m: [*mut c_void; 6] = [
                &mut p_w as *mut u64 as *mut c_void,
                &mut p_a as *mut u64 as *mut c_void,
                &mut p_y as *mut u64 as *mut c_void,
                &mut p_m2 as *mut u32 as *mut c_void,
                &mut p_n2 as *mut u32 as *mut c_void,
                &mut p_k2 as *mut u32 as *mut c_void,
            ];
            let gx_m = (rows as u32 / 8).div_ceil(4);
            let gy_m = (m_pad as u32) / 16;
            if (self.drv.cu_launch_kernel)(
                self.fn_gemm_f16_mma,
                gx_m,
                gy_m,
                1,
                128,
                1,
                1,
                0,
                self.stream,
                args_m.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                self.sync_stream();
                return false;
            }
            if (self.drv.cu_memcpy_dtoh_async_v2)(
                out_flat.as_mut_ptr() as *mut c_void,
                d_y,
                yb,
                self.stream,
            ) != CUDA_SUCCESS
            {
                self.sync_stream();
                return false;
            }
            (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS
        }
    }

    /// Execute Marlin-style fused `cp.async` + `lop3.b32` register-only Q4_0 -> FP16 Tensor Core MMA GEMM:
    /// `Y[M, N] = X[M, K] @ W_q4_0[N, K]^T` without materializing dequantized weights in VRAM or Shared Memory!
    pub fn gemm_q4_0_marlin_mma(
        &self,
        d_w_q4_0: CuDevicePtr,
        rows: usize,
        cols: usize,
        x_flat: &[f32],
        n_tok: usize,
        out_flat: &mut [f32],
    ) -> bool {
        if self.fn_gemm_q4_0_marlin.is_null()
            || self.fn_f32_to_f16_pad.is_null()
            || d_w_q4_0 == 0
            || (d_w_q4_0 & 1) != 0
            || n_tok == 0
            || rows == 0
            || cols == 0
            || rows % 8 != 0
            || cols % 32 != 0
        {
            return false;
        }
        let Some(m_pad) = n_tok.checked_add(15).map(|v| (v / 16) * 16) else {
            return false;
        };
        if rows > u32::MAX as usize
            || cols > u32::MAX as usize
            || n_tok > u32::MAX as usize
            || m_pad > 65535 * 16
        {
            return false;
        }
        let (Some(x_elems), Some(y_elems), Some(tot_el_us)) = (
            n_tok.checked_mul(cols),
            n_tok.checked_mul(rows),
            m_pad.checked_mul(cols),
        ) else {
            return false;
        };
        let (Some(xb), Some(ab), Some(yb)) = (
            x_elems.checked_mul(4),
            tot_el_us.checked_mul(2),
            y_elems.checked_mul(4),
        ) else {
            return false;
        };
        if tot_el_us > (u32::MAX as usize) - 255
            || x_flat.len() < x_elems
            || out_flat.len() < y_elems
        {
            return false;
        }
        self.bind_ctx();
        let mut sc_guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sc = &mut *sc_guard;
        let Ok(d_x) = self.ensure_buf(&mut sc.d_x, &mut sc.cap_x, xb) else {
            return false;
        };
        let Ok(d_a) = self.ensure_buf(&mut sc.d_mma_a, &mut sc.cap_mma_a, ab) else {
            return false;
        };
        let Ok(d_y) = self.ensure_buf(&mut sc.d_y, &mut sc.cap_y, yb) else {
            return false;
        };
        unsafe {
            if (self.drv.cu_memcpy_htod_async_v2)(d_x, x_flat.as_ptr() as *const c_void, xb, self.stream)
                != CUDA_SUCCESS
            {
                self.sync_stream();
                return false;
            }
            let mut p_src = d_x;
            let mut p_dst = d_a;
            let mut p_m = n_tok as u32;
            let mut p_mp = m_pad as u32;
            let mut p_k = cols as u32;
            let mut args_p: [*mut c_void; 5] = [
                &mut p_src as *mut u64 as *mut c_void,
                &mut p_dst as *mut u64 as *mut c_void,
                &mut p_m as *mut u32 as *mut c_void,
                &mut p_mp as *mut u32 as *mut c_void,
                &mut p_k as *mut u32 as *mut c_void,
            ];
            let gx_p = tot_el_us.div_ceil(256).clamp(1, 1_048_576) as u32;
            if (self.drv.cu_launch_kernel)(
                self.fn_f32_to_f16_pad,
                gx_p,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                args_p.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                self.sync_stream();
                return false;
            }
            let mut p_w = d_w_q4_0;
            let mut p_a = d_a;
            let mut p_y = d_y;
            let mut p_m2 = n_tok as u32;
            let mut p_n2 = rows as u32;
            let mut p_k2 = cols as u32;
            let mut args_m: [*mut c_void; 6] = [
                &mut p_w as *mut u64 as *mut c_void,
                &mut p_a as *mut u64 as *mut c_void,
                &mut p_y as *mut u64 as *mut c_void,
                &mut p_m2 as *mut u32 as *mut c_void,
                &mut p_n2 as *mut u32 as *mut c_void,
                &mut p_k2 as *mut u32 as *mut c_void,
            ];
            let gx_m = (rows as u32 / 8).div_ceil(4);
            let gy_m = (m_pad as u32) / 16;
            if (self.drv.cu_launch_kernel)(
                self.fn_gemm_q4_0_marlin,
                gx_m,
                gy_m,
                1,
                128,
                1,
                1,
                0,
                self.stream,
                args_m.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                self.sync_stream();
                return false;
            }
            if (self.drv.cu_memcpy_dtoh_async_v2)(
                out_flat.as_mut_ptr() as *mut c_void,
                d_y,
                yb,
                self.stream,
            ) != CUDA_SUCCESS
            {
                self.sync_stream();
                return false;
            }
            (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS
        }
    }

    /// Execute SM80+/SM86+ INT8 Tensor-Core `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` GEMM
    /// directly on `Q4_0` (`dtype == 2`) or `FQ4_G256` (`dtype == 44`) weights against dynamically
    /// Q8_1-quantized activation tiles `[n_tok, cols]` with precomputed `(d_x, s_x)` epilogue FMA.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_q4_int8_mma(
        &self,
        dtype: u32,
        d_w: CuDevicePtr,
        rows: usize,
        cols: usize,
        x_flat: &[f32],
        n_tok: usize,
        out_flat: &mut [f32],
    ) -> bool {
        if self.fn_gemm_q4_int8_mma.is_null()
            || d_w == 0
            || (d_w & 1) != 0
            || n_tok == 0
            || n_tok > 65535
            || rows == 0
            || cols == 0
            || rows % 8 != 0
            || !((dtype == 2 && cols % 32 == 0) || (dtype == 44 && cols % 256 == 0))
            || rows > u32::MAX as usize
            || cols > u32::MAX as usize
        {
            return false;
        }
        let Some(m_pad) = n_tok.checked_add(15).map(|v| (v / 16) * 16) else {
            return false;
        };
        if m_pad > 65535 * 16 {
            return false;
        }
        let (Some(x_elems), Some(y_elems)) = (n_tok.checked_mul(cols), n_tok.checked_mul(rows)) else {
            return false;
        };
        if x_flat.len() < x_elems || out_flat.len() < y_elems {
            return false;
        }
        let (Some(xb), Some(yb), Some(q8b)) = (
            x_elems.checked_mul(4),
            y_elems.checked_mul(4),
            n_tok.checked_mul(cols / 32).and_then(|n| n.checked_mul(40)),
        ) else {
            return false;
        };
        self.bind_ctx();
        let mut sc_guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sc = &mut *sc_guard;
        let Ok(d_x) = self.ensure_buf(&mut sc.d_x, &mut sc.cap_x, xb) else {
            return false;
        };
        let Ok(d_q8) = self.ensure_buf(&mut sc.d_q8, &mut sc.cap_q8, q8b) else {
            return false;
        };
        let Ok(d_y) = self.ensure_buf(&mut sc.d_y, &mut sc.cap_y, yb) else {
            return false;
        };
        let stage = self.ensure_host_stage(&mut sc.h_stage, &mut sc.cap_h_stage, xb.max(yb));
        unsafe {
            let src_ptr = if let Some(sp) = stage {
                std::ptr::copy_nonoverlapping(x_flat.as_ptr() as *const u8, sp, xb);
                sp as *const c_void
            } else {
                x_flat.as_ptr() as *const c_void
            };
            if (self.drv.cu_memcpy_htod_async_v2)(d_x, src_ptr, xb, self.stream) != CUDA_SUCCESS {
                self.sync_stream();
                return false;
            }
            if self.launch_quant_q8_1_raw(d_x, d_q8, cols as u32, n_tok as u32).is_err() {
                self.sync_stream();
                return false;
            }
            let mut p_w = d_w;
            let mut p_q8 = d_q8;
            let mut p_y = d_y;
            let mut p_m = n_tok as u32;
            let mut p_n = rows as u32;
            let mut p_k = cols as u32;
            let mut p_dt = dtype;
            let mut args: [*mut c_void; 7] = [
                &mut p_w as *mut u64 as *mut c_void,
                &mut p_q8 as *mut u64 as *mut c_void,
                &mut p_y as *mut u64 as *mut c_void,
                &mut p_m as *mut u32 as *mut c_void,
                &mut p_n as *mut u32 as *mut c_void,
                &mut p_k as *mut u32 as *mut c_void,
                &mut p_dt as *mut u32 as *mut c_void,
            ];
            let gx = (rows as u32 / 8).div_ceil(4);
            let gy = (m_pad as u32) / 16;
            if (self.drv.cu_launch_kernel)(
                self.fn_gemm_q4_int8_mma,
                gx,
                gy,
                1,
                128,
                1,
                1,
                0,
                self.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                self.sync_stream();
                return false;
            }
            let dst_ptr = if let Some(sp) = stage {
                sp as *mut c_void
            } else {
                out_flat.as_mut_ptr() as *mut c_void
            };
            if (self.drv.cu_memcpy_dtoh_async_v2)(dst_ptr, d_y, yb, self.stream) != CUDA_SUCCESS {
                self.sync_stream();
                return false;
            }
            if (self.drv.cu_stream_synchronize)(self.stream) != CUDA_SUCCESS {
                return false;
            }
            if let Some(sp) = stage {
                std::ptr::copy_nonoverlapping(sp, out_flat.as_mut_ptr() as *mut u8, yb);
            }
            true
        }
    }

    /// Launch GPU 4.5-bit NVFP4 KV cache writer (`[hd/2 packed E2M1 | hd/16 E4M3fn scales]`) on device pointers.
    #[allow(clippy::too_many_arguments)]
    pub fn write_kv_nvfp4(
        &self,
        d_k_f32: CuDevicePtr,
        d_v_f32: CuDevicePtr,
        d_kc: CuDevicePtr,
        d_vc: CuDevicePtr,
        pos: usize,
        n_tok: usize,
        kv_heads: usize,
        hd: usize,
    ) -> bool {
        if d_k_f32 == 0
            || d_kc == 0
            || n_tok == 0
            || n_tok > 65535
            || kv_heads == 0
            || hd == 0
            || hd > 512
            || hd % 16 != 0
            || pos.checked_add(n_tok).map_or(true, |e| e > u32::MAX as usize)
        {
            return false;
        }
        let gx = match kv_heads.checked_mul(hd / 16) {
            Some(v) if v > 0 && v <= u32::MAX as usize => v as u32,
            _ => return false,
        };
        self.bind_ctx();
        let _sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let mut p0 = d_k_f32;
        let mut p1 = d_v_f32;
        let mut p2 = d_kc;
        let mut p3 = d_vc;
        let mut p4 = pos as u32;
        let mut p5 = kv_heads as u32;
        let mut p6 = hd as u32;
        let mut args: [*mut c_void; 7] = [
            &mut p0 as *mut u64 as *mut c_void,
            &mut p1 as *mut u64 as *mut c_void,
            &mut p2 as *mut u64 as *mut c_void,
            &mut p3 as *mut u64 as *mut c_void,
            &mut p4 as *mut u32 as *mut c_void,
            &mut p5 as *mut u32 as *mut c_void,
            &mut p6 as *mut u32 as *mut c_void,
        ];
        unsafe {
            (self.drv.cu_launch_kernel)(
                self.fn_kv_write_nvfp4,
                gx,
                n_tok as u32,
                1,
                32,
                1,
                1,
                0,
                self.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            ) == CUDA_SUCCESS
                && (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS
        }
    }

    /// Launch 4-Warp Split-T Online-Softmax Flash-Decoding GQA directly on 4.5-bit NVFP4 GPU KV buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_gqa_decode_nvfp4(
        &self,
        d_q: CuDevicePtr,
        d_kc: CuDevicePtr,
        d_vc: CuDevicePtr,
        d_out: CuDevicePtr,
        d_gate: CuDevicePtr,
        n_heads: usize,
        kv_heads: usize,
        hd: usize,
        n_pos: usize,
        scale: f32,
        t_start: usize,
        softcap: f32,
    ) -> bool {
        if d_q == 0
            || d_kc == 0
            || d_vc == 0
            || d_out == 0
            || n_heads == 0
            || kv_heads == 0
            || n_heads % kv_heads != 0
            || hd == 0
            || hd > 512
            || hd % 16 != 0
            || n_pos == 0
            || t_start >= n_pos
            || !scale.is_finite()
        {
            return false;
        }
        self.bind_ctx();
        let _sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let mut g0 = d_q;
        let mut g1 = d_kc;
        let mut g2 = d_vc;
        let mut g3 = d_out;
        let mut g4 = d_gate;
        let mut g5 = n_heads as u32;
        let mut g6 = kv_heads as u32;
        let mut g7 = hd as u32;
        let mut g8 = n_pos as u32;
        let mut g9 = scale;
        let mut g10 = t_start as u32;
        let mut g11 = softcap;
        let mut args: [*mut c_void; 12] = [
            &mut g0 as *mut u64 as *mut c_void,
            &mut g1 as *mut u64 as *mut c_void,
            &mut g2 as *mut u64 as *mut c_void,
            &mut g3 as *mut u64 as *mut c_void,
            &mut g4 as *mut u64 as *mut c_void,
            &mut g5 as *mut u32 as *mut c_void,
            &mut g6 as *mut u32 as *mut c_void,
            &mut g7 as *mut u32 as *mut c_void,
            &mut g8 as *mut u32 as *mut c_void,
            &mut g9 as *mut f32 as *mut c_void,
            &mut g10 as *mut u32 as *mut c_void,
            &mut g11 as *mut f32 as *mut c_void,
        ];
        unsafe {
            (self.drv.cu_launch_kernel)(
                self.fn_flash_gqa_nvfp4,
                n_heads as u32,
                1,
                1,
                128,
                1,
                1,
                0,
                self.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            ) == CUDA_SUCCESS
                && (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn prefetch_expert_async_locked(
        &self,
        sc: &ScratchBufs,
        d_gate_pool: CuDevicePtr,
        d_up_pool: CuDevicePtr,
        d_down_pool: CuDevicePtr,
        dst_slot: usize,
        gate_stride: usize,
        up_stride: usize,
        down_stride: usize,
        gate_slice: &[u8],
        up_slice: &[u8],
        down_slice: &[u8],
    ) -> bool {
        if d_gate_pool == 0
            || d_up_pool == 0
            || d_down_pool == 0
            || gate_slice.len() > gate_stride
            || up_slice.len() > up_stride
            || down_slice.len() > down_stride
        {
            return false;
        }
        let xfer_stream = if !self.copy_stream.is_null() {
            self.copy_stream
        } else {
            self.stream
        };
        let total_b = gate_slice
            .len()
            .saturating_add(up_slice.len())
            .saturating_add(down_slice.len());
        let d_g = d_gate_pool + (dst_slot * gate_stride) as u64;
        let d_u = d_up_pool + (dst_slot * up_stride) as u64;
        let d_d = d_down_pool + (dst_slot * down_stride) as u64;
        let ok = if !sc.pinned_stage_ptr.is_null() && total_b <= sc.pinned_stage_cap {
            // Ensure previous async DMA from `pinned_stage_ptr` finished before reusing staging memory.
            if (self.drv.cu_stream_synchronize)(xfer_stream) != CUDA_SUCCESS {
                return false;
            }
            let p0 = sc.pinned_stage_ptr;
            let p1 = p0.add(gate_slice.len());
            let p2 = p1.add(up_slice.len());
            std::ptr::copy_nonoverlapping(gate_slice.as_ptr(), p0, gate_slice.len());
            std::ptr::copy_nonoverlapping(up_slice.as_ptr(), p1, up_slice.len());
            std::ptr::copy_nonoverlapping(down_slice.as_ptr(), p2, down_slice.len());
            (self.drv.cu_memcpy_htod_async_v2)(d_g, p0 as *const c_void, gate_slice.len(), xfer_stream) == CUDA_SUCCESS
                && (self.drv.cu_memcpy_htod_async_v2)(d_u, p1 as *const c_void, up_slice.len(), xfer_stream) == CUDA_SUCCESS
                && (self.drv.cu_memcpy_htod_async_v2)(d_d, p2 as *const c_void, down_slice.len(), xfer_stream) == CUDA_SUCCESS
        } else {
            (self.drv.cu_memcpy_htod_async_v2)(d_g, gate_slice.as_ptr() as *const c_void, gate_slice.len(), xfer_stream) == CUDA_SUCCESS
                && (self.drv.cu_memcpy_htod_async_v2)(d_u, up_slice.as_ptr() as *const c_void, up_slice.len(), xfer_stream) == CUDA_SUCCESS
                && (self.drv.cu_memcpy_htod_async_v2)(d_d, down_slice.as_ptr() as *const c_void, down_slice.len(), xfer_stream) == CUDA_SUCCESS
                && (self.drv.cu_stream_synchronize)(xfer_stream) == CUDA_SUCCESS
        };
        if !ok {
            let _ = (self.drv.cu_stream_synchronize)(xfer_stream);
            return false;
        }
        if !self.copy_event.is_null() {
            if let Some(ev_rec) = self.drv.cu_event_record {
                if ev_rec(self.copy_event, xfer_stream) != CUDA_SUCCESS {
                    let _ = (self.drv.cu_stream_synchronize)(xfer_stream);
                    return false;
                }
            }
        }
        self.moe_async_prefetches.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Asynchronously DMA one cold MoE expert `(gate, up, down)` into VRAM pool slot `dst_slot`
    /// on the dedicated non-blocking `copy_stream` (staged via reusable pinned host memory) and
    /// record `copy_event` so compute on `self.stream` can overlap without CPU stalls!
    #[allow(clippy::too_many_arguments)]
    pub fn prefetch_expert_async(
        &self,
        d_gate_pool: CuDevicePtr,
        d_up_pool: CuDevicePtr,
        d_down_pool: CuDevicePtr,
        dst_slot: usize,
        gate_stride: usize,
        up_stride: usize,
        down_stride: usize,
        gate_slice: &[u8],
        up_slice: &[u8],
        down_slice: &[u8],
    ) -> bool {
        self.bind_ctx();
        let sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            self.prefetch_expert_async_locked(
                &sc,
                d_gate_pool,
                d_up_pool,
                d_down_pool,
                dst_slot,
                gate_stride,
                up_stride,
                down_stride,
                gate_slice,
                up_slice,
                down_slice,
            )
        }
    }

    /// Enqueue a GPU-side dependency on `self.stream` waiting for the latest `copy_event` (zero CPU stall).
    pub fn wait_copy_event(&self) -> bool {
        self.bind_ctx();
        let _sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            if !self.copy_event.is_null() {
                if let Some(wait_ev) = self.drv.cu_stream_wait_event {
                    return wait_ev(self.stream, self.copy_event, 0) == CUDA_SUCCESS;
                }
            }
            if !self.copy_stream.is_null() {
                return (self.drv.cu_stream_synchronize)(self.copy_stream) == CUDA_SUCCESS;
            }
            true
        }
    }

    /// Wait on host for all outstanding async DMAs on `copy_stream` to finish.
    pub fn sync_copy_stream(&self) {
        if !self.copy_stream.is_null() {
            self.bind_ctx();
            unsafe {
                let _ = (self.drv.cu_stream_synchronize)(self.copy_stream);
            }
        }
    }

    /// Launch Multi-Query Causal FlashAttention-2 Prefill PTX kernel on FP16 KV caches (`hd <= 256`).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_gqa_prefill_f16(
        &self,
        d_q: CuDevicePtr,
        d_kc: CuDevicePtr,
        d_vc: CuDevicePtr,
        d_out: CuDevicePtr,
        m_tokens: usize,
        n_heads: usize,
        kv_heads: usize,
        hd: usize,
        pos_base: usize,
        swa_win: usize,
        scale: f32,
    ) -> bool {
        if self.fn_flash_gqa_prefill.is_null()
            || d_q == 0
            || d_kc == 0
            || d_vc == 0
            || d_out == 0
            || m_tokens == 0
            || m_tokens > 65535
            || n_heads == 0
            || kv_heads == 0
            || n_heads < kv_heads
            || n_heads % kv_heads != 0
            || n_heads > 65535
            || hd == 0
            || hd > 256
            || n_heads.checked_mul(hd).map_or(true, |qd| qd > u32::MAX as usize)
            || kv_heads.checked_mul(hd).map_or(true, |kd| kd > u32::MAX as usize)
            || swa_win > u32::MAX as usize
            || !scale.is_finite()
            || pos_base.checked_add(m_tokens).map_or(true, |end| end >= u32::MAX as usize)
        {
            return false;
        }
        self.bind_ctx();
        let _sc_lock = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let mut p_q = d_q;
        let mut p_kc = d_kc;
        let mut p_vc = d_vc;
        let mut p_out = d_out;
        let mut p_m = m_tokens as u32;
        let mut p_nh = n_heads as u32;
        let mut p_kvh = kv_heads as u32;
        let mut p_hd = hd as u32;
        let mut p_pb = pos_base as u32;
        let mut p_swa = swa_win as u32;
        let mut p_sc = scale;
        let mut args: [*mut c_void; 11] = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_vc as *mut u64 as *mut c_void,
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_m as *mut u32 as *mut c_void,
            &mut p_nh as *mut u32 as *mut c_void,
            &mut p_kvh as *mut u32 as *mut c_void,
            &mut p_hd as *mut u32 as *mut c_void,
            &mut p_pb as *mut u32 as *mut c_void,
            &mut p_swa as *mut u32 as *mut c_void,
            &mut p_sc as *mut f32 as *mut c_void,
        ];
        unsafe {
            (self.drv.cu_launch_kernel)(
                self.fn_flash_gqa_prefill,
                n_heads as u32,
                m_tokens as u32,
                1,
                32,
                1,
                1,
                0,
                self.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            ) == CUDA_SUCCESS
                && (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS
        }
    }

    /// Capture a sequence of device-only operations enqueued on `self.stream` into an executable CUDA Graph.
    pub fn capture_graph(
        self: &Arc<Self>,
        record: impl FnOnce(&CudaGraphRecorder<'_>) -> Result<(), String>,
    ) -> Result<CudaGraphExec, String> {
        if !self.has_cuda_graphs() || self.stream.is_null() {
            return Err("CUDA Graph driver API unavailable".to_string());
        }
        let begin_fn = self.drv.cu_stream_begin_capture.unwrap();
        let end_fn = self.drv.cu_stream_end_capture.unwrap();
        let inst_fn = self.drv.cu_graph_instantiate_with_flags.unwrap();
        let destroy_g = self.drv.cu_graph_destroy.unwrap();
        self.bind_ctx();
        let _sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        self.sync_stream();
        struct CaptureGuard {
            stream: CuStream,
            end_fn: unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult,
            destroy_g: unsafe extern "C" fn(CuGraph) -> CuResult,
            active: bool,
        }
        impl Drop for CaptureGuard {
            fn drop(&mut self) {
                if self.active {
                    unsafe {
                        let mut g: CuGraph = std::ptr::null_mut();
                        let _ = (self.end_fn)(self.stream, &mut g);
                        if !g.is_null() {
                            let _ = (self.destroy_g)(g);
                        }
                    }
                }
            }
        }
        unsafe {
            // CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1
            let rc = begin_fn(self.stream, 1);
            if rc != CUDA_SUCCESS {
                return Err(format!("cuStreamBeginCapture_v2 rc={}", rc));
            }
            let mut guard = CaptureGuard {
                stream: self.stream,
                end_fn,
                destroy_g,
                active: true,
            };
            let rec = CudaGraphRecorder { rt: self };
            let rec_res = record(&rec);
            guard.active = false;
            let mut graph: CuGraph = std::ptr::null_mut();
            let rc_end = end_fn(self.stream, &mut graph);
            if let Err(e) = rec_res {
                if !graph.is_null() {
                    let _ = destroy_g(graph);
                }
                return Err(e);
            }
            if rc_end != CUDA_SUCCESS || graph.is_null() {
                if !graph.is_null() {
                    let _ = destroy_g(graph);
                }
                return Err(format!("cuStreamEndCapture rc={}", rc_end));
            }
            let mut exec: CuGraphExec = std::ptr::null_mut();
            let rc_inst = inst_fn(&mut exec, graph, 0);
            let _ = destroy_g(graph);
            if rc_inst != CUDA_SUCCESS || exec.is_null() {
                return Err(format!("cuGraphInstantiateWithFlags rc={}", rc_inst));
            }
            Ok(CudaGraphExec {
                rt: Arc::clone(self),
                exec,
            })
        }
    }

    /// Replay a previously captured CUDA Graph on `self.stream` and synchronize.
    pub fn launch_graph(&self, g: &CudaGraphExec) -> Result<(), String> {
        if self.stream.is_null() || self.ctx != g.rt.ctx || g.exec.is_null() {
            return Err("CUDA Graph context/stream mismatch".to_string());
        }
        let launch_fn = self
            .drv
            .cu_graph_launch
            .ok_or_else(|| "cuGraphLaunch unavailable".to_string())?;
        self.bind_ctx();
        let _sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let rc = launch_fn(g.exec, self.stream);
            if rc != CUDA_SUCCESS {
                return Err(format!("cuGraphLaunch rc={}", rc));
            }
            if (self.drv.cu_stream_synchronize)(self.stream) != CUDA_SUCCESS {
                return Err("cuStreamSynchronize after cuGraphLaunch failed".to_string());
            }
            Ok(())
        }
    }

    /// Execute `Y[t, r] = W[r] . X[t]` on GPU for a resident weight matrix `d_w`.
    pub fn matmul_resident(
        &self,
        dtype: u32,
        d_w: CuDevicePtr,
        x_flat: &[f32],
        n_tok: usize,
        rows: usize,
        cols: usize,
        out_flat: &mut [f32],
    ) -> bool {
        let Some(func) = self.kernel_for_dtype(dtype) else {
            return false;
        };
        if d_w == 0
            || (d_w & Self::weight_ptr_align_mask(dtype)) != 0
            || n_tok == 0
            || rows == 0
            || rows > u32::MAX as usize
            || cols > u32::MAX as usize
            || !Self::cols_aligned(dtype, cols)
            || n_tok.checked_mul(cols).map_or(true, |n| x_flat.len() < n)
            || n_tok.checked_mul(rows).map_or(true, |n| out_flat.len() < n)
        {
            return false;
        }
        if dtype == 1
            && !self.fn_gemm_f16_mma.is_null()
            && n_tok >= 16
            && rows % 8 == 0
            && cols % 16 == 0
            && self.matmul_f16_tensor_core(d_w, x_flat, n_tok, rows, cols, out_flat)
        {
            return true;
        }
        if n_tok > 65535 {
            return false;
        }
        let use_q4k_dp4a = dtype == 12 && cols % 256 == 0 && (d_w & 3) == 0;
        let use_q5k_dp4a = dtype == 13 && cols % 256 == 0 && (d_w & 3) == 0;
        let use_q8_dp4a = dtype == 8 && cols % 32 == 0;
        let use_fq4_dp4a = dtype == 44 && cols % 256 == 0 && (d_w & 3) == 0;
        let use_dp4a = use_q4k_dp4a || use_q5k_dp4a || use_q8_dp4a || use_fq4_dp4a;
        let (Some(xb), Some(yb)) = (
            n_tok.checked_mul(cols).and_then(|n| n.checked_mul(4)),
            n_tok.checked_mul(rows).and_then(|n| n.checked_mul(4)),
        ) else {
            return false;
        };
        let q8b = if use_dp4a {
            let Some(b) = n_tok.checked_mul(cols / 32).and_then(|n| n.checked_mul(40)) else {
                return false;
            };
            b
        } else {
            0
        };
        self.bind_ctx();
        let mut sc_guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sc = &mut *sc_guard;
        let Ok(d_x) = self.ensure_buf(&mut sc.d_x, &mut sc.cap_x, xb) else {
            return false;
        };
        let Ok(d_y) = self.ensure_buf(&mut sc.d_y, &mut sc.cap_y, yb) else {
            return false;
        };
        let d_q8 = if use_dp4a {
            let Ok(p) = self.ensure_buf(&mut sc.d_q8, &mut sc.cap_q8, q8b) else {
                return false;
            };
            p
        } else {
            0
        };
        let stage = self.ensure_host_stage(&mut sc.h_stage, &mut sc.cap_h_stage, xb.max(yb));
        unsafe {
            let src_ptr = if let Some(sp) = stage {
                std::ptr::copy_nonoverlapping(x_flat.as_ptr() as *const u8, sp, xb);
                sp as *const c_void
            } else {
                x_flat.as_ptr() as *const c_void
            };
            if (self.drv.cu_memcpy_htod_async_v2)(d_x, src_ptr, xb, self.stream) != CUDA_SUCCESS {
                self.sync_stream();
                return false;
            }
            let launched = if use_q4k_dp4a {
                self.launch_quant_q8_1_raw(d_x, d_q8, cols as u32, n_tok as u32).is_ok()
                    && self.launch_q4k_dp4a_raw(d_w, d_q8, d_y, rows as u32, cols as u32, n_tok as u32).is_ok()
            } else if use_q5k_dp4a {
                self.launch_quant_q8_1_raw(d_x, d_q8, cols as u32, n_tok as u32).is_ok()
                    && self.launch_gemv_raw(self.fn_q5_k_dp4a, d_w, d_q8, d_y, rows as u32, cols as u32, n_tok as u32).is_ok()
            } else if use_q8_dp4a {
                self.launch_quant_q8_1_raw(d_x, d_q8, cols as u32, n_tok as u32).is_ok()
                    && self.launch_gemv_raw(self.fn_q8_0_dp4a, d_w, d_q8, d_y, rows as u32, cols as u32, n_tok as u32).is_ok()
            } else if use_fq4_dp4a {
                self.launch_quant_q8_1_raw(d_x, d_q8, cols as u32, n_tok as u32).is_ok()
                    && self.launch_gemv_raw(self.fn_fq4_g256_dp4a, d_w, d_q8, d_y, rows as u32, cols as u32, n_tok as u32).is_ok()
            } else {
                self.launch_gemv_raw(func, d_w, d_x, d_y, rows as u32, cols as u32, n_tok as u32).is_ok()
            };
            if !launched {
                self.sync_stream();
                return false;
            }
            let dst_ptr = if let Some(sp) = stage {
                sp as *mut c_void
            } else {
                out_flat.as_mut_ptr() as *mut c_void
            };
            if (self.drv.cu_memcpy_dtoh_async_v2)(dst_ptr, d_y, yb, self.stream) != CUDA_SUCCESS {
                self.sync_stream();
                return false;
            }
            if (self.drv.cu_stream_synchronize)(self.stream) != CUDA_SUCCESS {
                return false;
            }
            if let Some(sp) = stage {
                std::ptr::copy_nonoverlapping(sp, out_flat.as_mut_ptr() as *mut u8, yb);
            }
            true
        }
    }

    /// Fused Single-Stream Multi-Projection (`Q+K+V` or `Gate+Up`):
    /// Uploads `x` ONCE via pinned staging, launches all resident projections back-to-back, then 1 sync!
    pub fn matvec_multi_resident(
        &self,
        x: &[f32],
        cols: usize,
        projs: &mut [(u32, CuDevicePtr, usize, &mut [f32])],
    ) -> bool {
        if projs.is_empty() || cols == 0 || cols > u32::MAX as usize || x.len() < cols {
            return false;
        }
        let mut tot_rows = 0usize;
        for (dt, d_w, r, out) in projs.iter() {
            if *d_w == 0
                || (*d_w & Self::weight_ptr_align_mask(*dt)) != 0
                || *r == 0
                || *r > u32::MAX as usize
                || self.kernel_for_dtype(*dt).is_none()
                || !Self::cols_aligned(*dt, cols)
                || out.len() < *r
            {
                return false;
            }
            tot_rows = match tot_rows.checked_add(*r) {
                Some(v) => v,
                None => return false,
            };
        }
        let (Some(xb), Some(yb)) = (cols.checked_mul(4), tot_rows.checked_mul(4)) else {
            return false;
        };
        self.bind_ctx();
        let mut sc_guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sc = &mut *sc_guard;
        let need_dp4a = projs.iter().any(|(dt, _, _, _)| ((*dt == 12 || *dt == 13 || *dt == 44) && cols % 256 == 0) || (*dt == 8 && cols % 32 == 0));
        let Ok(d_x) = self.ensure_buf(&mut sc.d_x, &mut sc.cap_x, xb) else {
            return false;
        };
        let Ok(d_y) = self.ensure_buf(&mut sc.d_y, &mut sc.cap_y, yb) else {
            return false;
        };
        let d_q8 = if need_dp4a {
            let Ok(p) = self.ensure_buf(&mut sc.d_q8, &mut sc.cap_q8, (cols / 32) * 40) else {
                return false;
            };
            p
        } else {
            0
        };
        let stage = self.ensure_host_stage(&mut sc.h_stage, &mut sc.cap_h_stage, xb.max(yb));
        unsafe {
            let src_ptr = if let Some(sp) = stage {
                std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, sp, xb);
                sp as *const c_void
            } else {
                x.as_ptr() as *const c_void
            };
            if (self.drv.cu_memcpy_htod_async_v2)(d_x, src_ptr, xb, self.stream) != CUDA_SUCCESS {
                self.sync_stream();
                return false;
            }
            if need_dp4a && self.launch_quant_q8_1_raw(d_x, d_q8, cols as u32, 1).is_err() {
                self.sync_stream();
                return false;
            }
            let mut off_b = 0u64;
            for (dt, d_w, r, _) in projs.iter() {
                let launched = if *dt == 12 && d_q8 != 0 && cols % 256 == 0 {
                    self.launch_q4k_dp4a_raw(*d_w, d_q8, d_y + off_b, *r as u32, cols as u32, 1).is_ok()
                } else if *dt == 13 && d_q8 != 0 && cols % 256 == 0 {
                    self.launch_gemv_raw(self.fn_q5_k_dp4a, *d_w, d_q8, d_y + off_b, *r as u32, cols as u32, 1).is_ok()
                } else if *dt == 8 && d_q8 != 0 && cols % 32 == 0 {
                    self.launch_gemv_raw(self.fn_q8_0_dp4a, *d_w, d_q8, d_y + off_b, *r as u32, cols as u32, 1).is_ok()
                } else if *dt == 44 && d_q8 != 0 && cols % 256 == 0 {
                    self.launch_gemv_raw(self.fn_fq4_g256_dp4a, *d_w, d_q8, d_y + off_b, *r as u32, cols as u32, 1).is_ok()
                } else {
                    let func = self.kernel_for_dtype(*dt).unwrap();
                    self.launch_gemv_raw(func, *d_w, d_x, d_y + off_b, *r as u32, cols as u32, 1).is_ok()
                };
                if !launched {
                    self.sync_stream();
                    return false;
                }
                off_b += (*r as u64) * 4;
            }
            if let Some(sp) = stage {
                if (self.drv.cu_memcpy_dtoh_async_v2)(sp as *mut c_void, d_y, yb, self.stream) != CUDA_SUCCESS {
                    self.sync_stream();
                    return false;
                }
                if (self.drv.cu_stream_synchronize)(self.stream) != CUDA_SUCCESS {
                    return false;
                }
                let mut byte_off = 0usize;
                for (_, _, r, out) in projs.iter_mut() {
                    let bytes = (*r) * 4;
                    std::ptr::copy_nonoverlapping(sp.add(byte_off), out.as_mut_ptr() as *mut u8, bytes);
                    byte_off += bytes;
                }
                true
            } else {
                let mut off_b = 0u64;
                for (_, _, r, out) in projs.iter_mut() {
                    let bytes = (*r) * 4;
                    if (self.drv.cu_memcpy_dtoh_async_v2)(
                        out.as_mut_ptr() as *mut c_void,
                        d_y + off_b,
                        bytes,
                        self.stream,
                    ) != CUDA_SUCCESS
                    {
                        self.sync_stream();
                        return false;
                    }
                    off_b += bytes as u64;
                }
                (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS
            }
        }
    }

    /// Batched GPU GEMV with *separate* input vectors `(x_i, dt_i, d_w_i, rows_i, out_i)` in ONE sync!
    /// Eliminates 3 of 4 PCIe sync stalls for Inkling-2 Full-Attention / Looped Q+K+V+Gate projections.
    pub fn matvec_multi_x_resident(
        &self,
        cols: usize,
        projs: &mut [(&[f32], u32, CuDevicePtr, usize, &mut [f32])],
    ) -> bool {
        if projs.is_empty() || cols == 0 {
            return true;
        }
        if cols > u32::MAX as usize || projs.len() > 65535 {
            return false;
        }
        let mut tot_rows = 0usize;
        for (x, dt, d_w, r, out) in projs.iter() {
            if *d_w == 0
                || (*d_w & Self::weight_ptr_align_mask(*dt)) != 0
                || *r == 0
                || *r > u32::MAX as usize
                || x.len() < cols
                || out.len() < *r
                || self.kernel_for_dtype(*dt).is_none()
                || !Self::cols_aligned(*dt, cols)
            {
                return false;
            }
            tot_rows = match tot_rows.checked_add(*r) {
                Some(v) => v,
                None => return false,
            };
        }
        self.bind_ctx();
        let mut sc_guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sc = &mut *sc_guard;
        let xb_one = cols * 4;
        let xb_all = xb_one * projs.len();
        let yb_all = tot_rows * 4;
        let need_dp4a = projs.iter().any(|(_, dt, _, _, _)| ((*dt == 12 || *dt == 13 || *dt == 44) && cols % 256 == 0) || (*dt == 8 && cols % 32 == 0));
        let q8_one = (cols / 32) * 40;
        let Ok(d_x) = self.ensure_buf(&mut sc.d_x, &mut sc.cap_x, xb_all) else {
            return false;
        };
        let Ok(d_y) = self.ensure_buf(&mut sc.d_y, &mut sc.cap_y, yb_all) else {
            return false;
        };
        let d_q8 = if need_dp4a {
            let Ok(p) = self.ensure_buf(&mut sc.d_q8, &mut sc.cap_q8, q8_one * projs.len()) else {
                return false;
            };
            p
        } else {
            0
        };
        let stage = self.ensure_host_stage(&mut sc.h_stage, &mut sc.cap_h_stage, xb_all.max(yb_all));
        unsafe {
            if let Some(sp) = stage {
                for (i, (x, _, _, _, _)) in projs.iter().enumerate() {
                    std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, sp.add(i * xb_one), xb_one);
                }
                if (self.drv.cu_memcpy_htod_async_v2)(d_x, sp as *const c_void, xb_all, self.stream) != CUDA_SUCCESS {
                    self.sync_stream();
                    return false;
                }
            } else {
                for (i, (x, _, _, _, _)) in projs.iter().enumerate() {
                    if (self.drv.cu_memcpy_htod_async_v2)(
                        d_x + (i * xb_one) as u64,
                        x.as_ptr() as *const c_void,
                        xb_one,
                        self.stream,
                    ) != CUDA_SUCCESS
                    {
                        self.sync_stream();
                        return false;
                    }
                }
            }
            if need_dp4a && self.launch_quant_q8_1_raw(d_x, d_q8, cols as u32, projs.len() as u32).is_err() {
                self.sync_stream();
                return false;
            }
            let mut off_y = 0u64;
            for (i, (_, dt, d_w, r, _)) in projs.iter().enumerate() {
                let x_ptr = d_x + (i * xb_one) as u64;
                let q8_ptr = d_q8 + (i * q8_one) as u64;
                let launched = if *dt == 12 && d_q8 != 0 && cols % 256 == 0 {
                    self.launch_q4k_dp4a_raw(*d_w, q8_ptr, d_y + off_y, *r as u32, cols as u32, 1).is_ok()
                } else if *dt == 13 && d_q8 != 0 && cols % 256 == 0 {
                    self.launch_gemv_raw(self.fn_q5_k_dp4a, *d_w, q8_ptr, d_y + off_y, *r as u32, cols as u32, 1).is_ok()
                } else if *dt == 8 && d_q8 != 0 && cols % 32 == 0 {
                    self.launch_gemv_raw(self.fn_q8_0_dp4a, *d_w, q8_ptr, d_y + off_y, *r as u32, cols as u32, 1).is_ok()
                } else if *dt == 44 && d_q8 != 0 && cols % 256 == 0 {
                    self.launch_gemv_raw(self.fn_fq4_g256_dp4a, *d_w, q8_ptr, d_y + off_y, *r as u32, cols as u32, 1).is_ok()
                } else {
                    let func = self.kernel_for_dtype(*dt).unwrap();
                    self.launch_gemv_raw(func, *d_w, x_ptr, d_y + off_y, *r as u32, cols as u32, 1).is_ok()
                };
                if !launched {
                    self.sync_stream();
                    return false;
                }
                off_y += (*r as u64) * 4;
            }
            if let Some(sp) = stage {
                if (self.drv.cu_memcpy_dtoh_async_v2)(sp as *mut c_void, d_y, yb_all, self.stream) != CUDA_SUCCESS {
                    self.sync_stream();
                    return false;
                }
                if (self.drv.cu_stream_synchronize)(self.stream) != CUDA_SUCCESS {
                    return false;
                }
                let mut byte_off = 0usize;
                for (_, _, _, r, out) in projs.iter_mut() {
                    let bytes = (*r) * 4;
                    std::ptr::copy_nonoverlapping(sp.add(byte_off), out.as_mut_ptr() as *mut u8, bytes);
                    byte_off += bytes;
                }
                true
            } else {
                let mut off_y = 0u64;
                for (_, _, _, r, out) in projs.iter_mut() {
                    let bytes = (*r) * 4;
                    if (self.drv.cu_memcpy_dtoh_async_v2)(
                        out.as_mut_ptr() as *mut c_void,
                        d_y + off_y,
                        bytes,
                        self.stream,
                    ) != CUDA_SUCCESS
                    {
                        self.sync_stream();
                        return false;
                    }
                    off_y += bytes as u64;
                }
                (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS
            }
        }
    }

    /// 3-Kernel Fused GPU SiTU MoE Burst for Inkling-2 (`NVFP4` dtype 40 or `Q8_0` dtype 8):
    /// 1x `moe_gu_situ_{nvfp4,q8_0}` + 1x `moe_down_{nvfp4,idx_q8_0}` + 1x `moe_reduce_f32` in ONE sync!
    pub fn moe_situ_burst_resident(
        &self,
        h: &[f32],
        d: usize,
        exp_ff: usize,
        dtype: u32,
        d_wgu: CuDevicePtr,
        exp_gu_stride: usize,
        d_wd: CuDevicePtr,
        exp_d_stride: usize,
        top_ids: &[u32],
        wts: &[f32],
        gu_scales: &[f32],
        d_scales: &[f32],
        beta: f32,
        lb: f32,
        out: &mut [f32],
    ) -> bool {
        let k_cnt = top_ids.len();
        if k_cnt == 0
            || k_cnt > 32
            || d == 0
            || exp_ff == 0
            || d > u32::MAX as usize
            || exp_ff > u32::MAX as usize
            || wts.len() < k_cnt
            || gu_scales.len() < k_cnt
            || d_scales.len() < k_cnt
            || h.len() < d
            || out.len() < d
            || d_wgu == 0
            || d_wd == 0
            || (d_wgu & Self::weight_ptr_align_mask(dtype)) != 0
            || (d_wd & Self::weight_ptr_align_mask(dtype)) != 0
            || !(dtype == 40 || dtype == 8)
            || (dtype == 40 && (d % 64 != 0 || exp_ff % 64 != 0))
            || (dtype == 8
                && (d % 32 != 0
                    || exp_ff % 32 != 0
                    || (exp_gu_stride & 1) != 0
                    || (exp_d_stride & 1) != 0
                    || gu_scales[..k_cnt].iter().any(|&s| (s - 1.0).abs() > 1e-6)))
        {
            return false;
        }
        self.bind_ctx();
        let mut sc_guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sc = &mut *sc_guard;
        let db = d * 4;
        // Pack meta: [ids(k*4) | wts(k*4) | gu_sc(k*4) | d_sc(k*4)] = k * 16 bytes
        let meta_bytes = k_cnt * 16;
        let ids_off = 0usize;
        let wts_off = k_cnt * 4;
        let gsc_off = k_cnt * 8;
        let dsc_off = k_cnt * 12;
        let mid_bytes = k_cnt * exp_ff * 4;
        let ytmp_bytes = k_cnt * d * 4;

        let Ok(d_x) = self.ensure_buf(&mut sc.d_x, &mut sc.cap_x, db) else { return false };
        let Ok(d_y) = self.ensure_buf(&mut sc.d_y, &mut sc.cap_y, db) else { return false };
        let Ok(d_mid) = self.ensure_buf(&mut sc.d_g, &mut sc.cap_g, mid_bytes) else { return false };
        let Ok(d_ytmp) = self.ensure_buf(&mut sc.d_tmp, &mut sc.cap_tmp, ytmp_bytes) else { return false };
        let Ok(d_meta) = self.ensure_buf(&mut sc.d_meta, &mut sc.cap_meta, meta_bytes) else { return false };
        let stage = self.ensure_host_stage(&mut sc.h_stage, &mut sc.cap_h_stage, (db + meta_bytes).max(db));

        let mut meta_host = [0u8; 32 * 16];
        for i in 0..k_cnt {
            let w_eff = if dtype == 8 { wts[i] * d_scales[i] } else { wts[i] };
            meta_host[ids_off + i * 4..ids_off + (i + 1) * 4].copy_from_slice(&top_ids[i].to_le_bytes());
            meta_host[wts_off + i * 4..wts_off + (i + 1) * 4].copy_from_slice(&w_eff.to_le_bytes());
            meta_host[gsc_off + i * 4..gsc_off + (i + 1) * 4].copy_from_slice(&gu_scales[i].to_le_bytes());
            meta_host[dsc_off + i * 4..dsc_off + (i + 1) * 4].copy_from_slice(&d_scales[i].to_le_bytes());
        }

        let inv_beta = if beta > 0.0 { 1.0f32 / beta } else { 0.0f32 };
        let inv_lb = if lb > 0.0 { 1.0f32 / lb } else { 0.0f32 };

        unsafe {
            if let Some(sp) = stage {
                std::ptr::copy_nonoverlapping(h.as_ptr() as *const u8, sp, db);
                std::ptr::copy_nonoverlapping(meta_host.as_ptr(), sp.add(db), meta_bytes);
                if (self.drv.cu_memcpy_htod_async_v2)(d_x, sp as *const c_void, db, self.stream) != CUDA_SUCCESS
                    || (self.drv.cu_memcpy_htod_async_v2)(d_meta, sp.add(db) as *const c_void, meta_bytes, self.stream) != CUDA_SUCCESS
                {
                    self.sync_stream();
                    return false;
                }
            } else if (self.drv.cu_memcpy_htod_async_v2)(d_x, h.as_ptr() as *const c_void, db, self.stream) != CUDA_SUCCESS
                || (self.drv.cu_memcpy_htod_async_v2)(d_meta, meta_host.as_ptr() as *const c_void, meta_bytes, self.stream) != CUDA_SUCCESS
            {
                self.sync_stream();
                return false;
            }

            let mut p_wgu = d_wgu;
            let mut p_ids = d_meta + ids_off as u64;
            let mut p_gsc = d_meta + gsc_off as u64;
            let mut p_x = d_x;
            let mut p_mid = d_mid;
            let mut p_ff = exp_ff as u32;
            let mut p_cols = d as u32;
            let mut p_gstride = exp_gu_stride as u64;
            let mut p_beta = beta;
            let mut p_inv_beta = inv_beta;
            let mut p_lb = lb;
            let mut p_inv_lb = inv_lb;

            let rc1 = if dtype == 40 {
                let mut args1: [*mut c_void; 12] = [
                    &mut p_wgu as *mut u64 as *mut c_void,
                    &mut p_ids as *mut u64 as *mut c_void,
                    &mut p_gsc as *mut u64 as *mut c_void,
                    &mut p_x as *mut u64 as *mut c_void,
                    &mut p_mid as *mut u64 as *mut c_void,
                    &mut p_ff as *mut u32 as *mut c_void,
                    &mut p_cols as *mut u32 as *mut c_void,
                    &mut p_gstride as *mut u64 as *mut c_void,
                    &mut p_beta as *mut f32 as *mut c_void,
                    &mut p_inv_beta as *mut f32 as *mut c_void,
                    &mut p_lb as *mut f32 as *mut c_void,
                    &mut p_inv_lb as *mut f32 as *mut c_void,
                ];
                (self.drv.cu_launch_kernel)(
                    self.fn_moe_gu_situ_nvfp4,
                    ((exp_ff as u32) + 3) / 4, k_cnt as u32, 1,
                    128, 1, 1, 0, self.stream,
                    args1.as_mut_ptr(), std::ptr::null_mut(),
                )
            } else {
                let mut args1: [*mut c_void; 11] = [
                    &mut p_wgu as *mut u64 as *mut c_void,
                    &mut p_ids as *mut u64 as *mut c_void,
                    &mut p_x as *mut u64 as *mut c_void,
                    &mut p_mid as *mut u64 as *mut c_void,
                    &mut p_ff as *mut u32 as *mut c_void,
                    &mut p_cols as *mut u32 as *mut c_void,
                    &mut p_gstride as *mut u64 as *mut c_void,
                    &mut p_beta as *mut f32 as *mut c_void,
                    &mut p_inv_beta as *mut f32 as *mut c_void,
                    &mut p_lb as *mut f32 as *mut c_void,
                    &mut p_inv_lb as *mut f32 as *mut c_void,
                ];
                (self.drv.cu_launch_kernel)(
                    self.fn_moe_gu_situ_q8_0,
                    ((exp_ff as u32) + 3) / 4, k_cnt as u32, 1,
                    128, 1, 1, 0, self.stream,
                    args1.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            if rc1 != CUDA_SUCCESS {
                self.sync_stream();
                return false;
            }

            let mut p_wd = d_wd;
            let mut p_ids2 = d_meta + ids_off as u64;
            let mut p_dsc = d_meta + dsc_off as u64;
            let mut p_m2 = d_mid;
            let mut p_yt = d_ytmp;
            let mut p_rd = d as u32;
            let mut p_cd = exp_ff as u32;
            let mut p_dstride = exp_d_stride as u64;

            let rc2 = if dtype == 40 {
                let mut args2: [*mut c_void; 8] = [
                    &mut p_wd as *mut u64 as *mut c_void,
                    &mut p_ids2 as *mut u64 as *mut c_void,
                    &mut p_dsc as *mut u64 as *mut c_void,
                    &mut p_m2 as *mut u64 as *mut c_void,
                    &mut p_yt as *mut u64 as *mut c_void,
                    &mut p_rd as *mut u32 as *mut c_void,
                    &mut p_cd as *mut u32 as *mut c_void,
                    &mut p_dstride as *mut u64 as *mut c_void,
                ];
                (self.drv.cu_launch_kernel)(
                    self.fn_moe_down_nvfp4,
                    ((d as u32) + 3) / 4, k_cnt as u32, 1,
                    128, 1, 1, 0, self.stream,
                    args2.as_mut_ptr(), std::ptr::null_mut(),
                )
            } else {
                let mut args2: [*mut c_void; 7] = [
                    &mut p_wd as *mut u64 as *mut c_void,
                    &mut p_ids2 as *mut u64 as *mut c_void,
                    &mut p_m2 as *mut u64 as *mut c_void,
                    &mut p_yt as *mut u64 as *mut c_void,
                    &mut p_rd as *mut u32 as *mut c_void,
                    &mut p_cd as *mut u32 as *mut c_void,
                    &mut p_dstride as *mut u64 as *mut c_void,
                ];
                (self.drv.cu_launch_kernel)(
                    self.fn_moe_down_idx_q8_0,
                    ((d as u32) + 3) / 4, k_cnt as u32, 1,
                    128, 1, 1, 0, self.stream,
                    args2.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            if rc2 != CUDA_SUCCESS {
                self.sync_stream();
                return false;
            }

            let mut p_yt3 = d_ytmp;
            let mut p_wt3 = d_meta + wts_off as u64;
            let mut p_out3 = d_y;
            let mut p_d3 = d as u32;
            let mut p_k3 = k_cnt as u32;
            let mut args3: [*mut c_void; 5] = [
                &mut p_yt3 as *mut u64 as *mut c_void,
                &mut p_wt3 as *mut u64 as *mut c_void,
                &mut p_out3 as *mut u64 as *mut c_void,
                &mut p_d3 as *mut u32 as *mut c_void,
                &mut p_k3 as *mut u32 as *mut c_void,
            ];
            if (self.drv.cu_launch_kernel)(
                self.fn_moe_reduce,
                ((d as u32) + 255) / 256, 1, 1,
                256, 1, 1, 0, self.stream,
                args3.as_mut_ptr(), std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                self.sync_stream();
                return false;
            }

            let dst_ptr = if let Some(sp) = stage { sp as *mut c_void } else { out.as_mut_ptr() as *mut c_void };
            if (self.drv.cu_memcpy_dtoh_async_v2)(dst_ptr, d_y, db, self.stream) != CUDA_SUCCESS {
                self.sync_stream();
                return false;
            }
            if (self.drv.cu_stream_synchronize)(self.stream) != CUDA_SUCCESS {
                return false;
            }
            if let Some(sp) = stage {
                std::ptr::copy_nonoverlapping(sp, out.as_mut_ptr() as *mut u8, db);
            }
            true
        }
    }

    /// Fused Single-Stream GPU MoE Expert Burst (`n_tok == 1`):
    /// - Fast Path (`Q4_K` Gate/Up + `Q6_K`/`Q4_K` Down): **3 total GPU kernel launches** for ALL `top_k` experts!
    ///   (1x `moe_gu_silu_q4_k` + 1x `moe_down_q6_k/q4_k` + 1x `moe_reduce_f32`, cutting 80 launches -> 3!)
    /// - Generic Path (all other 8 dtypes): back-to-back single-stream GPU burst with 1 upload & 1 download.
    pub fn moe_burst_resident(
        &self,
        h: &[f32],
        d: usize,
        exp_ff: usize,
        gate_dt: u32,
        up_dt: u32,
        down_dt: u32,
        experts: &[(CuDevicePtr, CuDevicePtr, CuDevicePtr, f32)], // (d_gate, d_up, d_down, weight)
        out: &mut [f32],
    ) -> bool {
        let Some(f_g) = self.kernel_for_dtype(gate_dt) else { return false };
        let Some(f_u) = self.kernel_for_dtype(up_dt) else { return false };
        let Some(f_d) = self.kernel_for_dtype(down_dt) else { return false };
        let k_cnt = experts.len();
        let g_mask = Self::weight_ptr_align_mask(gate_dt);
        let u_mask = Self::weight_ptr_align_mask(up_dt);
        let d_mask = Self::weight_ptr_align_mask(down_dt);
        if k_cnt == 0
            || d == 0
            || exp_ff == 0
            || d > u32::MAX as usize
            || exp_ff > u32::MAX as usize
            || !Self::cols_aligned(gate_dt, d)
            || !Self::cols_aligned(up_dt, d)
            || !Self::cols_aligned(down_dt, exp_ff)
            || h.len() < d
            || out.len() < d
            || experts.iter().any(|&(pg, pu, pd, _)| {
                pg == 0
                    || pu == 0
                    || pd == 0
                    || (pg & g_mask) != 0
                    || (pu & u_mask) != 0
                    || (pd & d_mask) != 0
            })
        {
            return false;
        }
        let (Some(db), Some(ffb)) = (d.checked_mul(4), exp_ff.checked_mul(4)) else {
            return false;
        };
        self.bind_ctx();
        let mut sc_guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sc = &mut *sc_guard;

        // ULTRA-FAST 3-KERNEL FUSED MoE PATH (Q4_K Gate+Up + Q6_K/Q4_K Down):
        if gate_dt == 12 && up_dt == 12 && (down_dt == 12 || down_dt == 14) && k_cnt <= 32 {
            let meta_bytes = k_cnt * (8 * 3 + 4);
            let (Some(mid_bytes), Some(ytmp_bytes)) = (
                k_cnt.checked_mul(ffb),
                k_cnt.checked_mul(db),
            ) else {
                return false;
            };
            let Ok(d_x) = self.ensure_buf(&mut sc.d_x, &mut sc.cap_x, db) else { return false };
            let Ok(d_y) = self.ensure_buf(&mut sc.d_y, &mut sc.cap_y, db) else { return false };
            let Ok(d_mid) = self.ensure_buf(&mut sc.d_g, &mut sc.cap_g, mid_bytes) else { return false };
            let Ok(d_ytmp) = self.ensure_buf(&mut sc.d_tmp, &mut sc.cap_tmp, ytmp_bytes) else { return false };
            let Ok(d_meta) = self.ensure_buf(&mut sc.d_meta, &mut sc.cap_meta, meta_bytes) else { return false };
            let stage = self.ensure_host_stage(&mut sc.h_stage, &mut sc.cap_h_stage, (db + meta_bytes).max(db));

            // Pack [g_ptrs(k*8) | u_ptrs(k*8) | d_ptrs(k*8) | wts(k*4)] into one contiguous upload
            let mut meta_host = [0u8; 32 * 28];
            let g_off = 0usize;
            let u_off = k_cnt * 8;
            let d_off = k_cnt * 16;
            let w_off = k_cnt * 24;
            for (i, &(pg, pu, pd, w)) in experts.iter().enumerate() {
                meta_host[g_off + i * 8..g_off + (i + 1) * 8].copy_from_slice(&pg.to_le_bytes());
                meta_host[u_off + i * 8..u_off + (i + 1) * 8].copy_from_slice(&pu.to_le_bytes());
                meta_host[d_off + i * 8..d_off + (i + 1) * 8].copy_from_slice(&pd.to_le_bytes());
                meta_host[w_off + i * 4..w_off + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
            }
            unsafe {
                if let Some(sp) = stage {
                    std::ptr::copy_nonoverlapping(h.as_ptr() as *const u8, sp, db);
                    std::ptr::copy_nonoverlapping(meta_host.as_ptr(), sp.add(db), meta_bytes);
                    if (self.drv.cu_memcpy_htod_async_v2)(d_x, sp as *const c_void, db, self.stream) != CUDA_SUCCESS
                        || (self.drv.cu_memcpy_htod_async_v2)(d_meta, sp.add(db) as *const c_void, meta_bytes, self.stream) != CUDA_SUCCESS
                    {
                        self.sync_stream();
                        return false;
                    }
                } else if (self.drv.cu_memcpy_htod_async_v2)(d_x, h.as_ptr() as *const c_void, db, self.stream) != CUDA_SUCCESS
                    || (self.drv.cu_memcpy_htod_async_v2)(d_meta, meta_host.as_ptr() as *const c_void, meta_bytes, self.stream) != CUDA_SUCCESS
                {
                    self.sync_stream();
                    return false;
                }

                // Kernel 1: Fused Gate + Up + SiLU*Up across ALL k_cnt experts!
                let mut p_gp = d_meta + g_off as u64;
                let mut p_up = d_meta + u_off as u64;
                let mut p_x = d_x;
                let mut p_mid = d_mid;
                let mut p_r = exp_ff as u32;
                let mut p_c = d as u32;
                let mut args1: [*mut c_void; 6] = [
                    &mut p_gp as *mut u64 as *mut c_void,
                    &mut p_up as *mut u64 as *mut c_void,
                    &mut p_x as *mut u64 as *mut c_void,
                    &mut p_mid as *mut u64 as *mut c_void,
                    &mut p_r as *mut u32 as *mut c_void,
                    &mut p_c as *mut u32 as *mut c_void,
                ];
                if (self.drv.cu_launch_kernel)(
                    self.fn_moe_gu_q4_k,
                    ((exp_ff as u32) + 3) / 4, k_cnt as u32, 1,
                    128, 1, 1, 0, self.stream,
                    args1.as_mut_ptr(), std::ptr::null_mut(),
                ) != CUDA_SUCCESS {
                    self.sync_stream();
                    return false;
                }

                // Kernel 2: Batched Down across ALL k_cnt experts!
                let fn_down = if down_dt == 14 { self.fn_moe_down_q6_k } else { self.fn_moe_down_q4_k };
                let mut p_dp = d_meta + d_off as u64;
                let mut p_m2 = d_mid;
                let mut p_yt = d_ytmp;
                let mut p_rd = d as u32;
                let mut p_cd = exp_ff as u32;
                let mut args2: [*mut c_void; 5] = [
                    &mut p_dp as *mut u64 as *mut c_void,
                    &mut p_m2 as *mut u64 as *mut c_void,
                    &mut p_yt as *mut u64 as *mut c_void,
                    &mut p_rd as *mut u32 as *mut c_void,
                    &mut p_cd as *mut u32 as *mut c_void,
                ];
                if (self.drv.cu_launch_kernel)(
                    fn_down,
                    ((d as u32) + 3) / 4, k_cnt as u32, 1,
                    128, 1, 1, 0, self.stream,
                    args2.as_mut_ptr(), std::ptr::null_mut(),
                ) != CUDA_SUCCESS {
                    self.sync_stream();
                    return false;
                }

                // Kernel 3: Weighted Reduction across ALL k_cnt experts -> d_y!
                let mut p_yt3 = d_ytmp;
                let mut p_wt3 = d_meta + w_off as u64;
                let mut p_out3 = d_y;
                let mut p_d3 = d as u32;
                let mut p_k3 = k_cnt as u32;
                let mut args3: [*mut c_void; 5] = [
                    &mut p_yt3 as *mut u64 as *mut c_void,
                    &mut p_wt3 as *mut u64 as *mut c_void,
                    &mut p_out3 as *mut u64 as *mut c_void,
                    &mut p_d3 as *mut u32 as *mut c_void,
                    &mut p_k3 as *mut u32 as *mut c_void,
                ];
                if (self.drv.cu_launch_kernel)(
                    self.fn_moe_reduce,
                    ((d as u32) + 255) / 256, 1, 1,
                    256, 1, 1, 0, self.stream,
                    args3.as_mut_ptr(), std::ptr::null_mut(),
                ) != CUDA_SUCCESS {
                    self.sync_stream();
                    return false;
                }

                let dst_ptr = if let Some(sp) = stage { sp as *mut c_void } else { out.as_mut_ptr() as *mut c_void };
                if (self.drv.cu_memcpy_dtoh_async_v2)(dst_ptr, d_y, db, self.stream) != CUDA_SUCCESS {
                    self.sync_stream();
                    return false;
                }
                if (self.drv.cu_stream_synchronize)(self.stream) != CUDA_SUCCESS {
                    return false;
                }
                if let Some(sp) = stage {
                    std::ptr::copy_nonoverlapping(sp, out.as_mut_ptr() as *mut u8, db);
                }
                return true;
            }
        }

        let Ok(d_x) = self.ensure_buf(&mut sc.d_x, &mut sc.cap_x, db) else { return false };
        let Ok(d_y) = self.ensure_buf(&mut sc.d_y, &mut sc.cap_y, db) else { return false };
        let Ok(d_g) = self.ensure_buf(&mut sc.d_g, &mut sc.cap_g, ffb) else { return false };
        let Ok(d_u) = self.ensure_buf(&mut sc.d_u, &mut sc.cap_u, ffb) else { return false };
        let Ok(d_tmp) = self.ensure_buf(&mut sc.d_tmp, &mut sc.cap_tmp, db) else { return false };

        unsafe {
            let mut ok = (self.drv.cu_memcpy_htod_async_v2)(d_x, h.as_ptr() as *const c_void, db, self.stream) == CUDA_SUCCESS
                && (self.drv.cu_memset_d8_async)(d_y, 0, db, self.stream) == CUDA_SUCCESS;
            let silu_grid = ((exp_ff as u32) + 255) / 256;
            let axpy_grid = ((d as u32) + 255) / 256;
            for &(pg, pu, pd, w) in experts {
                if !ok {
                    break;
                }
                if self.launch_gemv_raw(f_g, pg, d_x, d_g, exp_ff as u32, d as u32, 1).is_err()
                    || self.launch_gemv_raw(f_u, pu, d_x, d_u, exp_ff as u32, d as u32, 1).is_err()
                {
                    ok = false;
                    break;
                }
                let mut a_g = d_g;
                let mut a_u = d_u;
                let mut a_n = exp_ff as u32;
                let mut s_args: [*mut c_void; 3] = [
                    &mut a_g as *mut u64 as *mut c_void,
                    &mut a_u as *mut u64 as *mut c_void,
                    &mut a_n as *mut u32 as *mut c_void,
                ];
                if (self.drv.cu_launch_kernel)(
                    self.fn_silu_mul,
                    silu_grid, 1, 1, 256, 1, 1, 0, self.stream,
                    s_args.as_mut_ptr(), std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                    || self.launch_gemv_raw(f_d, pd, d_g, d_tmp, d as u32, exp_ff as u32, 1).is_err()
                {
                    ok = false;
                    break;
                }
                let mut b_dst = d_y;
                let mut b_src = d_tmp;
                let mut b_alp = w;
                let mut b_n = d as u32;
                let mut x_args: [*mut c_void; 4] = [
                    &mut b_dst as *mut u64 as *mut c_void,
                    &mut b_src as *mut u64 as *mut c_void,
                    &mut b_alp as *mut f32 as *mut c_void,
                    &mut b_n as *mut u32 as *mut c_void,
                ];
                if (self.drv.cu_launch_kernel)(
                    self.fn_axpy,
                    axpy_grid, 1, 1, 256, 1, 1, 0, self.stream,
                    x_args.as_mut_ptr(), std::ptr::null_mut(),
                ) != CUDA_SUCCESS {
                    ok = false;
                    break;
                }
            }
            if ok && (self.drv.cu_memcpy_dtoh_async_v2)(out.as_mut_ptr() as *mut c_void, d_y, db, self.stream) != CUDA_SUCCESS {
                ok = false;
            }
            let sync_ok = (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
            ok && sync_ok
        }
    }

    /// Fused Single-Stream GPU Gate-less ReLU^2 (+ optional `relu_clamp`) MoE Expert Burst (`n_tok == 1`)
    /// for Nemotron-3.5-Lightning, Edama-petit, and NemoChonk-95B (`MXFP4` / `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` / `IQ4_XS` ...):
    pub fn moe_relu2_burst_resident(
        &self,
        h: &[f32],
        d: usize,
        exp_ff: usize,
        up_dt: u32,
        down_dt: u32,
        relu_clamp: f32,
        experts: &[(CuDevicePtr, CuDevicePtr, f32)], // (d_up, d_down, weight)
        out: &mut [f32],
    ) -> bool {
        if self.kernel_for_dtype(up_dt).is_none() || self.kernel_for_dtype(down_dt).is_none() {
            return false;
        }
        let k_cnt = experts.len();
        let u_mask = Self::weight_ptr_align_mask(up_dt);
        let d_mask = Self::weight_ptr_align_mask(down_dt);
        if k_cnt == 0
            || d == 0
            || exp_ff == 0
            || d > u32::MAX as usize
            || exp_ff > u32::MAX as usize
            || !Self::cols_aligned(up_dt, d)
            || !Self::cols_aligned(down_dt, exp_ff)
            || h.len() < d
            || out.len() < d
            || experts.iter().any(|&(pu, pd, _)| {
                pu == 0 || pd == 0 || (pu & u_mask) != 0 || (pd & d_mask) != 0
            })
        {
            return false;
        }
        let (Some(db), Some(ffb)) = (d.checked_mul(4), exp_ff.checked_mul(4)) else {
            return false;
        };
        self.bind_ctx();
        let mut sc_guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sc = &mut *sc_guard;
        let up_dp4a = (up_dt == 8 && d % 32 == 0) || ((up_dt == 12 || up_dt == 13) && d % 256 == 0);
        let down_dp4a = (down_dt == 8 && exp_ff % 32 == 0) || ((down_dt == 12 || down_dt == 13) && exp_ff % 256 == 0);
        let q8_in_b = if up_dp4a { (d / 32) * 40 } else { 0 };
        let q8_dn_off = (q8_in_b + 63) & !63;
        let q8_tot_b = if down_dp4a { q8_dn_off + (exp_ff / 32) * 40 } else { q8_in_b };

        let Ok(d_x) = self.ensure_buf(&mut sc.d_x, &mut sc.cap_x, db) else { return false };
        let Ok(d_y) = self.ensure_buf(&mut sc.d_y, &mut sc.cap_y, db) else { return false };
        let Ok(d_g) = self.ensure_buf(&mut sc.d_g, &mut sc.cap_g, ffb) else { return false };
        let Ok(d_tmp) = self.ensure_buf(&mut sc.d_tmp, &mut sc.cap_tmp, db) else { return false };
        let d_q8 = if q8_tot_b > 0 {
            let Ok(p) = self.ensure_buf(&mut sc.d_q8, &mut sc.cap_q8, q8_tot_b) else { return false };
            p
        } else {
            0
        };
        let stage = self.ensure_host_stage(&mut sc.h_stage, &mut sc.cap_h_stage, db);

        unsafe {
            let src_ptr = if let Some(sp) = stage {
                std::ptr::copy_nonoverlapping(h.as_ptr() as *const u8, sp, db);
                sp as *const c_void
            } else {
                h.as_ptr() as *const c_void
            };
            let mut ok = (self.drv.cu_memcpy_htod_async_v2)(d_x, src_ptr, db, self.stream) == CUDA_SUCCESS
                && (self.drv.cu_memset_d8_async)(d_y, 0, db, self.stream) == CUDA_SUCCESS;
            if ok && up_dp4a {
                ok = self.launch_quant_q8_1_raw(d_x, d_q8, d as u32, 1).is_ok();
            }
            let q8_up = if up_dp4a { d_q8 } else { 0 };
            let q8_dn = if down_dp4a { d_q8 + q8_dn_off as u64 } else { 0 };
            let r2_grid = ((exp_ff as u32) + 255) / 256;
            let axpy_grid = ((d as u32) + 255) / 256;
            for &(pu, pd, w) in experts {
                if !ok {
                    break;
                }
                if !self.launch_proj_res(up_dt, pu, d_x, q8_up, d_g, exp_ff as u32, d as u32) {
                    ok = false;
                    break;
                }
                if relu_clamp > 0.0 {
                    let mut a_g = d_g;
                    let mut a_n = exp_ff as u32;
                    let mut a_c = relu_clamp;
                    let mut r_args: [*mut c_void; 3] = [
                        &mut a_g as *mut u64 as *mut c_void,
                        &mut a_n as *mut u32 as *mut c_void,
                        &mut a_c as *mut f32 as *mut c_void,
                    ];
                    ok = (self.drv.cu_launch_kernel)(
                        self.fn_relu2_clamp,
                        r2_grid, 1, 1, 256, 1, 1, 0, self.stream,
                        r_args.as_mut_ptr(), std::ptr::null_mut(),
                    ) == CUDA_SUCCESS;
                } else {
                    let mut a_g = d_g;
                    let mut a_n = exp_ff as u32;
                    let mut r_args: [*mut c_void; 2] = [
                        &mut a_g as *mut u64 as *mut c_void,
                        &mut a_n as *mut u32 as *mut c_void,
                    ];
                    ok = (self.drv.cu_launch_kernel)(
                        self.fn_relu2,
                        r2_grid, 1, 1, 256, 1, 1, 0, self.stream,
                        r_args.as_mut_ptr(), std::ptr::null_mut(),
                    ) == CUDA_SUCCESS;
                }
                if ok && down_dp4a {
                    ok = self.launch_quant_q8_1_raw(d_g, q8_dn, exp_ff as u32, 1).is_ok();
                }
                if !ok || !self.launch_proj_res(down_dt, pd, d_g, q8_dn, d_tmp, d as u32, exp_ff as u32) {
                    ok = false;
                    break;
                }
                let mut b_dst = d_y;
                let mut b_src = d_tmp;
                let mut b_alp = w;
                let mut b_n = d as u32;
                let mut x_args: [*mut c_void; 4] = [
                    &mut b_dst as *mut u64 as *mut c_void,
                    &mut b_src as *mut u64 as *mut c_void,
                    &mut b_alp as *mut f32 as *mut c_void,
                    &mut b_n as *mut u32 as *mut c_void,
                ];
                if (self.drv.cu_launch_kernel)(
                    self.fn_axpy,
                    axpy_grid, 1, 1, 256, 1, 1, 0, self.stream,
                    x_args.as_mut_ptr(), std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    ok = false;
                    break;
                }
            }
            let dst_ptr = if let Some(sp) = stage { sp as *mut c_void } else { out.as_mut_ptr() as *mut c_void };
            if ok && (self.drv.cu_memcpy_dtoh_async_v2)(dst_ptr, d_y, db, self.stream) != CUDA_SUCCESS {
                ok = false;
            }
            let sync_ok = (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
            if ok && sync_ok {
                if let Some(sp) = stage {
                    std::ptr::copy_nonoverlapping(sp, out.as_mut_ptr() as *mut u8, db);
                }
                true
            } else {
                false
            }
        }
    }

    /// GPU-Resident LM-Head + Parallel Argmax (shrinks 786 KB logit readback -> ~6 KB over PCIe!).
    pub fn head_argmax_resident(
        &self,
        dtype: u32,
        d_w: CuDevicePtr,
        h: &[f32],
        vocab: usize,
        cols: usize,
    ) -> Option<(usize, f32)> {
        let func = self.kernel_for_dtype(dtype)?;
        if d_w == 0
            || (d_w & Self::weight_ptr_align_mask(dtype)) != 0
            || vocab == 0
            || vocab > u32::MAX as usize
            || cols > u32::MAX as usize
            || !Self::cols_aligned(dtype, cols)
            || h.len() < cols
        {
            return None;
        }
        let xb = cols.checked_mul(4)?;
        let yb = vocab.checked_mul(4)?;
        let n_blks = vocab.div_ceil(256);
        let amb = n_blks.checked_mul(4)?;
        let use_q4k_dp4a = dtype == 12 && cols % 256 == 0 && (d_w & 3) == 0;
        let use_q5k_dp4a = dtype == 13 && cols % 256 == 0 && (d_w & 3) == 0;
        let use_q8_dp4a = dtype == 8 && cols % 32 == 0;
        let use_fq4_dp4a = dtype == 44 && cols % 256 == 0 && (d_w & 3) == 0;
        let use_dp4a = use_q4k_dp4a || use_q5k_dp4a || use_q8_dp4a || use_fq4_dp4a;
        self.bind_ctx();
        let mut sc_guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sc = &mut *sc_guard;
        let d_x = self.ensure_buf(&mut sc.d_x, &mut sc.cap_x, xb).ok()?;
        let d_y = self.ensure_buf(&mut sc.d_y, &mut sc.cap_y, yb).ok()?;
        let d_av = self.ensure_buf(&mut sc.d_am_val, &mut sc.cap_am_val, amb).ok()?;
        let d_ai = self.ensure_buf(&mut sc.d_am_idx, &mut sc.cap_am_idx, amb).ok()?;
        let d_am1 = self.ensure_buf(&mut sc.d_ram1, &mut sc.cap_ram1, 16).ok()?;
        let d_q8 = if use_dp4a {
            self.ensure_buf(&mut sc.d_q8, &mut sc.cap_q8, (cols / 32) * 40).ok()?
        } else {
            0
        };
        let stage = self.ensure_host_stage(&mut sc.h_stage, &mut sc.cap_h_stage, xb.max(16));
        let mut pair = [0u8; 8];
        unsafe {
            let src_ptr = if let Some(sp) = stage {
                std::ptr::copy_nonoverlapping(h.as_ptr() as *const u8, sp, xb);
                sp as *const c_void
            } else {
                h.as_ptr() as *const c_void
            };
            let mut ok = (self.drv.cu_memcpy_htod_async_v2)(d_x, src_ptr, xb, self.stream) == CUDA_SUCCESS;
            if ok {
                ok = if use_q4k_dp4a {
                    self.launch_quant_q8_1_raw(d_x, d_q8, cols as u32, 1).is_ok()
                        && self.launch_q4k_dp4a_raw(d_w, d_q8, d_y, vocab as u32, cols as u32, 1).is_ok()
                } else if use_q5k_dp4a {
                    self.launch_quant_q8_1_raw(d_x, d_q8, cols as u32, 1).is_ok()
                        && self.launch_gemv_raw(self.fn_q5_k_dp4a, d_w, d_q8, d_y, vocab as u32, cols as u32, 1).is_ok()
                } else if use_q8_dp4a {
                    self.launch_quant_q8_1_raw(d_x, d_q8, cols as u32, 1).is_ok()
                        && self.launch_gemv_raw(self.fn_q8_0_dp4a, d_w, d_q8, d_y, vocab as u32, cols as u32, 1).is_ok()
                } else if use_fq4_dp4a {
                    self.launch_quant_q8_1_raw(d_x, d_q8, cols as u32, 1).is_ok()
                        && self.launch_gemv_raw(self.fn_fq4_g256_dp4a, d_w, d_q8, d_y, vocab as u32, cols as u32, 1).is_ok()
                } else {
                    self.launch_gemv_raw(func, d_w, d_x, d_y, vocab as u32, cols as u32, 1).is_ok()
                };
            }
            if ok {
                let mut p_x = d_y;
                let mut p_ov = d_av;
                let mut p_oi = d_ai;
                let mut p_n = vocab as u32;
                let mut args1: [*mut c_void; 4] = [
                    &mut p_x as *mut u64 as *mut c_void,
                    &mut p_ov as *mut u64 as *mut c_void,
                    &mut p_oi as *mut u64 as *mut c_void,
                    &mut p_n as *mut u32 as *mut c_void,
                ];
                let mut b0 = d_av;
                let mut b1 = d_ai;
                let mut b2 = d_am1;
                let mut b3 = d_am1 + 4;
                let mut b4 = n_blks as u32;
                let mut args2: [*mut c_void; 5] = [
                    &mut b0 as *mut u64 as *mut c_void,
                    &mut b1 as *mut u64 as *mut c_void,
                    &mut b2 as *mut u64 as *mut c_void,
                    &mut b3 as *mut u64 as *mut c_void,
                    &mut b4 as *mut u32 as *mut c_void,
                ];
                let dst_ptr = if let Some(sp) = stage { sp as *mut c_void } else { pair.as_mut_ptr() as *mut c_void };
                ok = (self.drv.cu_launch_kernel)(
                    self.fn_argmax_p1,
                    n_blks as u32, 1, 1, 256, 1, 1, 0, self.stream,
                    args1.as_mut_ptr(), std::ptr::null_mut(),
                ) == CUDA_SUCCESS
                    && (self.drv.cu_launch_kernel)(
                        self.fn_argmax_p2,
                        1, 1, 1, 256, 1, 1, 0, self.stream,
                        args2.as_mut_ptr(), std::ptr::null_mut(),
                    ) == CUDA_SUCCESS
                    && (self.drv.cu_memcpy_dtoh_async_v2)(dst_ptr, d_am1, 8, self.stream) == CUDA_SUCCESS;
            }
            let sync_ok = (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
            if !ok || !sync_ok {
                return None;
            }
            if let Some(sp) = stage {
                std::ptr::copy_nonoverlapping(sp, pair.as_mut_ptr(), 8);
            }
        }
        let best_v = f32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]);
        let best_i = u32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]) as usize;
        Some((best_i, best_v))
    }

    unsafe fn launch_quant_q8_1_raw(&self, d_x: CuDevicePtr, d_q8: CuDevicePtr, cols: u32, n_tok: u32) -> Result<(), String> {
        if self.fn_quant_q8_1.is_null()
            || cols == 0
            || cols % 32 != 0
            || n_tok == 0
            || n_tok > 65535
            || d_x == 0
            || (d_x & 3) != 0
            || d_q8 == 0
            || (d_q8 & 3) != 0
        {
            return Err("invalid quant_f32_to_q8_1 parameters or null/misaligned pointer".to_string());
        }
        let mut p_x = d_x;
        let mut p_q8 = d_q8;
        let mut p_c = cols;
        let mut args: [*mut c_void; 3] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_q8 as *mut u64 as *mut c_void,
            &mut p_c as *mut u32 as *mut c_void,
        ];
        if (self.drv.cu_launch_kernel)(
            self.fn_quant_q8_1,
            cols / 32, n_tok, 1, 32, 1, 1, 0, self.stream,
            args.as_mut_ptr(), std::ptr::null_mut(),
        ) != CUDA_SUCCESS {
            Err("launch quant_f32_to_q8_1 failed".to_string())
        } else {
            Ok(())
        }
    }

    unsafe fn launch_q4k_dp4a_raw(&self, d_w: CuDevicePtr, d_q8: CuDevicePtr, d_y: CuDevicePtr, rows: u32, cols: u32, n_tok: u32) -> Result<(), String> {
        if rows == 0
            || cols == 0
            || cols % 256 != 0
            || n_tok == 0
            || n_tok > 65535
            || d_w == 0
            || (d_w & 3) != 0
            || d_q8 == 0
            || (d_q8 & 3) != 0
            || d_y == 0
            || (d_y & 3) != 0
        {
            return Err("invalid q4_k dp4a parameters or null/misaligned pointer".to_string());
        }
        if n_tok >= 2 {
            let mut p_w = d_w;
            let mut p_q8 = d_q8;
            let mut p_y = d_y;
            let mut p_r = rows;
            let mut p_c = cols;
            let mut p_nt = n_tok;
            let mut args: [*mut c_void; 6] = [
                &mut p_w as *mut u64 as *mut c_void,
                &mut p_q8 as *mut u64 as *mut c_void,
                &mut p_y as *mut u64 as *mut c_void,
                &mut p_r as *mut u32 as *mut c_void,
                &mut p_c as *mut u32 as *mut c_void,
                &mut p_nt as *mut u32 as *mut c_void,
            ];
            if (self.drv.cu_launch_kernel)(
                self.fn_q4_k_m4_dp4a,
                (rows + 3) / 4, (n_tok + 3) / 4, 1, 128, 1, 1, 0, self.stream,
                args.as_mut_ptr(), std::ptr::null_mut(),
            ) != CUDA_SUCCESS {
                Err("launch gemm_q4_k_m4_dp4a failed".to_string())
            } else {
                Ok(())
            }
        } else {
            self.launch_gemv_raw(self.fn_q4_k_dp4a, d_w, d_q8, d_y, rows, cols, 1)
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_proj_res_batched(
        &self,
        dtype: u32,
        d_w: CuDevicePtr,
        d_x: CuDevicePtr,
        d_q8: CuDevicePtr,
        d_y: CuDevicePtr,
        rows: u32,
        cols: u32,
        n_tok: u32,
    ) -> bool {
        if rows == 0
            || cols == 0
            || n_tok == 0
            || n_tok > 65535
            || !Self::cols_aligned(dtype, cols as usize)
            || d_w == 0
            || (d_w & Self::weight_ptr_align_mask(dtype)) != 0
            || d_x == 0
            || (d_x & 3) != 0
            || d_y == 0
            || (d_y & 3) != 0
        {
            return false;
        }
        let q8_ok = d_q8 != 0 && (d_q8 & 3) == 0;
        if dtype == 12 && q8_ok && cols % 256 == 0 && (d_w & 3) == 0 {
            self.launch_q4k_dp4a_raw(d_w, d_q8, d_y, rows, cols, n_tok).is_ok()
        } else if dtype == 13 && q8_ok && cols % 256 == 0 && (d_w & 3) == 0 {
            self.launch_gemv_raw(self.fn_q5_k_dp4a, d_w, d_q8, d_y, rows, cols, n_tok).is_ok()
        } else if dtype == 8 && q8_ok && cols % 32 == 0 {
            self.launch_gemv_raw(self.fn_q8_0_dp4a, d_w, d_q8, d_y, rows, cols, n_tok).is_ok()
        } else if dtype == 44 && q8_ok && cols % 256 == 0 && (d_w & 3) == 0 {
            self.launch_gemv_raw(self.fn_fq4_g256_dp4a, d_w, d_q8, d_y, rows, cols, n_tok).is_ok()
        } else if let Some(f) = self.kernel_for_dtype(dtype) {
            self.launch_gemv_raw(f, d_w, d_x, d_y, rows, cols, n_tok).is_ok()
        } else {
            false
        }
    }

    /// Launch matrix-vector on GPU-resident pointers using dp4a when `dtype` is `12` (Q4_K), `13` (Q5_K), `44` (FQ4_G256), or `8` (Q8_0) and `d_q8 != 0`.
    #[inline]
    unsafe fn launch_proj_res(
        &self,
        dtype: u32,
        d_w: CuDevicePtr,
        d_x: CuDevicePtr,
        d_q8: CuDevicePtr,
        d_y: CuDevicePtr,
        rows: u32,
        cols: u32,
    ) -> bool {
        self.launch_proj_res_batched(dtype, d_w, d_x, d_q8, d_y, rows, cols, 1)
    }

    /// 100% Zero-PCIe-Sync GPU-Resident Forward Batch across ALL `n_tok` tokens & ALL `L` layers!
    pub fn resident_forward_batch<'a, F, P>(
        &self,
        model: &CudaResModel,
        kv: &CudaKvCache,
        x_flat: &[f32],
        n_tok: usize,
        start_pos: usize,
        out_mode: ResidentOut<'_>,
        on_cpu_moe: F,
        get_exp_slices: P,
    ) -> Result<Option<(usize, f32)>, String>
    where
        F: FnMut(usize, &[f32], &[u32], &[f32], &mut [f32]) -> bool,
        P: Fn(usize, usize) -> Option<(&'a [u8], &'a [u8], &'a [u8])>,
    {
        self.resident_forward_batch_ext(
            model,
            kv,
            x_flat,
            None,
            &[],
            None,
            n_tok,
            start_pos,
            out_mode,
            on_cpu_moe,
            get_exp_slices,
        )
    }

    /// Extended Zero-PCIe-Sync GPU-Resident Forward Batch supporting:
    /// - Heterogeneous per-layer heads / hd / RoPE / SWA / shared KV / tied K=V / V-norm (`Bolt-E4B`, `Muse-Glimmer`)
    /// - Gemma-4 Per-Layer Embeddings (`ple_flat`: `[n_tok * n_layers * ple_dim]`)
    /// - Target layer hidden-state tapping (`tap_layers` -> `tap_out`: `[n_tok * tap_layers.len() * dim]` for `DFlash` drafter!)
    /// - `Q4_K`, `Q5_K`, and `Q6_K` Indirect Fused GPU MoE (`MiniCPM5-15B-Q5_K_M` & `Q4_K_M`)
    /// - `ResidentOut::AllLogits` batched multi-token verification (`DFlash` 8-token block verification in 1 sync!)
    pub fn resident_forward_batch_ext<'a, F, P>(
        &self,
        model: &CudaResModel,
        kv: &CudaKvCache,
        x_flat: &[f32],
        ple_flat: Option<&[f32]>,
        tap_layers: &[usize],
        tap_out: Option<&mut [f32]>,
        n_tok: usize,
        start_pos: usize,
        out_mode: ResidentOut<'_>,
        mut on_cpu_moe: F,
        get_exp_slices: P,
    ) -> Result<Option<(usize, f32)>, String>
    where
        F: FnMut(usize, &[f32], &[u32], &[f32], &mut [f32]) -> bool,
        P: Fn(usize, usize) -> Option<(&'a [u8], &'a [u8], &'a [u8])>,
    {
        let d = model.dim;
        let max_qd = model.max_qd.max(model.heads * model.hd).max(d);
        let max_kvd = model.max_kvd.max(model.kv_heads * model.hd).max(64);
        let n_layers = model.layers.len();
        if kv.format != CudaKvFormat::F16 {
            return Err("resident_forward_batch requires F16 CudaKvCache".to_string());
        }
        let Some(x_need_el) = n_tok.checked_mul(d) else {
            return Err("input element count overflow".to_string());
        };
        if d == 0
            || d > u32::MAX as usize
            || n_tok == 0
            || x_flat.len() < x_need_el
            || start_pos.checked_add(n_tok).map_or(true, |end| end > kv.ctx)
        {
            return Err("invalid input len or pos >= gpu kv ctx".to_string());
        }
        let want_head = !matches!(out_mode, ResidentOut::None | ResidentOut::Hidden(_));
        if want_head
            && (model.vocab == 0
                || model.vocab > u32::MAX as usize
                || model.d_out_norm == 0
                || (model.d_out_norm & 3) != 0
                || model.d_head == 0
                || (model.d_head & Self::weight_ptr_align_mask(model.dt_head)) != 0
                || !Self::cols_aligned(model.dt_head, d)
                || self.kernel_for_dtype(model.dt_head).is_none())
        {
            return Err("invalid or misaligned LM head / out_norm device pointer".to_string());
        }
        match out_mode {
            ResidentOut::Logits(ref lg) if lg.len() < model.vocab => {
                return Err("logits_out buffer too small".to_string());
            }
            ResidentOut::AllLogits(ref lg_all) => {
                let need_el = n_tok
                    .checked_mul(model.vocab)
                    .ok_or_else(|| "logits_all_out size overflow".to_string())?;
                if lg_all.len() < need_el {
                    return Err("logits_all_out buffer too small".to_string());
                }
            }
            ResidentOut::Hidden(ref h_out) if h_out.len() < x_need_el => {
                return Err("hidden_out buffer too small".to_string());
            }
            _ => {}
        }
        let ple_need_el = if model.ple_dim > 0 {
            n_tok
                .checked_mul(n_layers)
                .and_then(|v| v.checked_mul(model.ple_dim))
                .ok_or_else(|| "ple_flat size overflow".to_string())?
        } else {
            0
        };
        if ple_need_el > 0 && ple_flat.map_or(true, |p| p.len() < ple_need_el) {
            return Err("missing or short ple_flat buffer".to_string());
        }
        let tap_cnt = tap_layers.len();
        let tap_need_el = if tap_cnt > 0 && tap_out.is_some() {
            n_tok
                .checked_mul(tap_cnt)
                .and_then(|v| v.checked_mul(d))
                .ok_or_else(|| "tap_out size overflow".to_string())?
        } else {
            0
        };
        let tap_need_b = tap_need_el
            .checked_mul(4)
            .ok_or_else(|| "tap_out byte size overflow".to_string())?;
        if let Some(ref tb) = tap_out {
            if tap_cnt > 0 && tb.len() < tap_need_el {
                return Err("tap_out buffer too small".to_string());
            }
        }
        self.bind_ctx();
        let mut sc_guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sc = &mut *sc_guard;

        let max_q8_cols = d.max(model.max_ff).max(model.max_exp_ff).max(max_qd).max(model.ple_dim);
        let q8_bytes = ((max_q8_cols + 31) / 32) * 40 * model.max_top_k.max(1);
        let x_all_b = x_need_el
            .checked_mul(4)
            .ok_or_else(|| "x_all_b size overflow".to_string())?;
        let d_x_all = self.ensure_buf(&mut sc.d_x, &mut sc.cap_x, x_all_b)?;
        let d_rx = self.ensure_buf(&mut sc.d_rx, &mut sc.cap_rx, d * 4)?;
        let d_rh = self.ensure_buf(&mut sc.d_rh, &mut sc.cap_rh, d * 4)?;
        let d_rq = self.ensure_buf(&mut sc.d_rq, &mut sc.cap_rq, max_qd.max(max_qd + 2 * max_kvd) * 4)?;
        let d_rk = self.ensure_buf(&mut sc.d_rk, &mut sc.cap_rk, max_kvd * 4)?;
        let d_rv = self.ensure_buf(&mut sc.d_rv, &mut sc.cap_rv, max_kvd * 4)?;
        let d_rag = self.ensure_buf(&mut sc.d_rag, &mut sc.cap_rag, max_qd * 4)?;
        let d_ratt = self.ensure_buf(&mut sc.d_ratt, &mut sc.cap_ratt, max_qd.max(d) * 4)?;
        let d_tmp = self.ensure_buf(&mut sc.d_tmp, &mut sc.cap_tmp, d.max(model.max_n_exp).max(model.max_ff * 2) * 4)?;
        let d_g = self.ensure_buf(&mut sc.d_g, &mut sc.cap_g, model.max_ff.max(model.max_sh_ff).max(model.ple_dim).max(64) * 4)?;
        let d_u = self.ensure_buf(&mut sc.d_u, &mut sc.cap_u, model.max_ff.max(model.max_sh_ff).max(64) * 4)?;
        let d_rmid = self.ensure_buf(&mut sc.d_rmid, &mut sc.cap_rmid, (model.max_top_k * model.max_exp_ff).max(64) * 4)?;
        let d_rytmp = self.ensure_buf(&mut sc.d_rytmp, &mut sc.cap_rytmp, (model.max_top_k * d).max(64) * 4)?;
        let d_rsh = self.ensure_buf(&mut sc.d_rsh, &mut sc.cap_rsh, d * 4)?;
        let d_rids = self.ensure_buf(&mut sc.d_rids, &mut sc.cap_rids, model.max_top_k.max(32) * 4)?;
        let d_rwts = self.ensure_buf(&mut sc.d_rwts, &mut sc.cap_rwts, model.max_top_k.max(32) * 4)?;
        let d_q8 = self.ensure_buf(&mut sc.d_q8, &mut sc.cap_q8, q8_bytes.max(4096))?;
        let d_ple = if ple_need_el > 0 {
            self.ensure_buf(&mut sc.d_ple, &mut sc.cap_ple, ple_need_el * 4)?
        } else {
            0
        };
        let d_tap = if tap_need_b > 0 {
            let p = self.ensure_buf(&mut sc.d_tap, &mut sc.cap_tap, tap_need_b)?;
            unsafe {
                if (self.drv.cu_memset_d8_async)(p, 0, tap_need_b, self.stream) != CUDA_SUCCESS {
                    self.sync_stream();
                    return Err("cuMemsetD8Async(d_tap) failed".to_string());
                }
            }
            p
        } else {
            0
        };

        let logits_toks = if matches!(out_mode, ResidentOut::AllLogits(_)) { n_tok } else { 1 };
        let n_am_blks = (model.vocab + 255) / 256;
        let logits_need_b = if want_head {
            logits_toks
                .checked_mul(model.vocab)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| "d_logits byte size overflow".to_string())?
        } else {
            0
        };
        let d_logits = if want_head { self.ensure_buf(&mut sc.d_y, &mut sc.cap_y, logits_need_b)? } else { 0 };
        let d_am_v = if matches!(out_mode, ResidentOut::Argmax) { self.ensure_buf(&mut sc.d_am_val, &mut sc.cap_am_val, n_am_blks * 4)? } else { 0 };
        let d_am_i = if matches!(out_mode, ResidentOut::Argmax) { self.ensure_buf(&mut sc.d_am_idx, &mut sc.cap_am_idx, n_am_blks * 4)? } else { 0 };
        let d_am1 = if matches!(out_mode, ResidentOut::Argmax) { self.ensure_buf(&mut sc.d_ram1, &mut sc.cap_ram1, 16)? } else { 0 };
        let has_split_moe = model.cpu_moe_layers > 0 || model.cached_moe_layers > 0;
        let k_stride_b = (model.max_top_k.max(1) * 4 + 15) & !15;
        let cpu_off_ids = (d * 4 + 15) & !15;
        let cpu_off_wts = cpu_off_ids + k_stride_b;
        let cpu_off_gids = cpu_off_wts + k_stride_b;
        let cpu_off_gwts = cpu_off_gids + k_stride_b;
        let cpu_stage_b = if has_split_moe {
            cpu_off_gwts + k_stride_b
        } else {
            0
        };
        let ple_all_b = ple_need_el * 4;
        let h_stage = self.ensure_host_stage(&mut sc.h_stage, &mut sc.cap_h_stage, (x_all_b + ple_all_b).max(cpu_stage_b).max(64));
        let mut h_cpu = std::mem::take(&mut sc.moe_h_cpu);
        let mut ids_cpu = std::mem::take(&mut sc.moe_ids_cpu);
        let mut wts_cpu = std::mem::take(&mut sc.moe_wts_cpu);
        let mut out_cpu = std::mem::take(&mut sc.moe_out_cpu);
        let mut gpu_slots = std::mem::take(&mut sc.moe_gpu_slots);
        let mut gpu_wts = std::mem::take(&mut sc.moe_gpu_wts);
        let mut cpu_eids = std::mem::take(&mut sc.moe_cpu_eids);
        let mut cpu_wts = std::mem::take(&mut sc.moe_cpu_wts);
        if has_split_moe {
            let max_k = model.max_top_k.max(1);
            if h_cpu.len() < d {
                h_cpu.resize(d, 0.0);
            }
            if ids_cpu.len() < max_k {
                ids_cpu.resize(max_k, 0);
            }
            if wts_cpu.len() < max_k {
                wts_cpu.resize(max_k, 0.0);
            }
            if out_cpu.len() < d {
                out_cpu.resize(d, 0.0);
            }
            if model.cached_moe_layers > 0 {
                gpu_slots.clear();
                gpu_wts.clear();
                cpu_eids.clear();
                cpu_wts.clear();
                if gpu_slots.capacity() < max_k {
                    gpu_slots.reserve(max_k);
                }
                if gpu_wts.capacity() < max_k {
                    gpu_wts.reserve(max_k);
                }
                if cpu_eids.capacity() < max_k {
                    cpu_eids.reserve(max_k);
                }
                if cpu_wts.capacity() < max_k {
                    cpu_wts.reserve(max_k);
                }
            }
        }

        let uses_dp4a = |dt: u32, cols: usize| -> bool {
            (dt == 8 && cols % 32 == 0) || ((dt == 12 || dt == 13 || dt == 44) && cols % 256 == 0)
        };
        let async_copy_active = self.has_async_copy() && !sc.pinned_stage_ptr.is_null();
        let max_promos_per_tok = if async_copy_active { 4usize } else { 2usize };
        let mut copy_event_pending = false;

        let exec_res: Result<Option<(usize, f32)>, String> = (|| unsafe {
            // Upload ALL n_tok input embeddings (+ optional PLE table) ONCE via pinned host staging
            let dst_init = if n_tok == 1 { d_rx } else { d_x_all };
            let mut ok = if let Some(hp) = h_stage {
                std::ptr::copy_nonoverlapping(x_flat.as_ptr() as *const u8, hp, x_all_b);
                let mut uok = (self.drv.cu_memcpy_htod_async_v2)(dst_init, hp as *const c_void, x_all_b, self.stream) == CUDA_SUCCESS;
                if uok && ple_all_b > 0 {
                    if let Some(pf) = ple_flat {
                        std::ptr::copy_nonoverlapping(pf.as_ptr() as *const u8, hp.add(x_all_b), ple_all_b);
                        uok = (self.drv.cu_memcpy_htod_async_v2)(d_ple, hp.add(x_all_b) as *const c_void, ple_all_b, self.stream) == CUDA_SUCCESS;
                    }
                }
                uok
            } else {
                let mut uok = (self.drv.cu_memcpy_htod_async_v2)(dst_init, x_flat.as_ptr() as *const c_void, x_all_b, self.stream) == CUDA_SUCCESS;
                if uok && ple_all_b > 0 {
                    if let Some(pf) = ple_flat {
                        uok = (self.drv.cu_memcpy_htod_async_v2)(d_ple, pf.as_ptr() as *const c_void, ple_all_b, self.stream) == CUDA_SUCCESS;
                    }
                }
                uok
            };

            let launch_rms_eps = |p_in: CuDevicePtr, p_w: CuDevicePtr, p_out: CuDevicePtr, eps_v: f32| -> bool {
                if p_in == 0 || (p_in & 3) != 0 || p_out == 0 || (p_out & 3) != 0 || (p_w != 0 && (p_w & 3) != 0) {
                    return false;
                }
                let mut a0 = p_in;
                let mut a1 = p_w;
                let mut a2 = p_out;
                let mut a3 = d as u32;
                let mut a4 = eps_v;
                let mut args: [*mut c_void; 5] = [
                    &mut a0 as *mut u64 as *mut c_void,
                    &mut a1 as *mut u64 as *mut c_void,
                    &mut a2 as *mut u64 as *mut c_void,
                    &mut a3 as *mut u32 as *mut c_void,
                    &mut a4 as *mut f32 as *mut c_void,
                ];
                (self.drv.cu_launch_kernel)(
                    self.fn_rms_norm, 1, 1, 1, 256, 1, 1, 0, self.stream,
                    args.as_mut_ptr(), std::ptr::null_mut(),
                ) == CUDA_SUCCESS
            };
            let launch_add = |p_dst: CuDevicePtr, p_src: CuDevicePtr, n: u32| -> bool {
                if p_dst == 0 || (p_dst & 3) != 0 || p_src == 0 || (p_src & 3) != 0 || n == 0 {
                    return false;
                }
                let mut a0 = p_dst;
                let mut a1 = p_src;
                let mut a2 = n;
                let mut args: [*mut c_void; 3] = [
                    &mut a0 as *mut u64 as *mut c_void,
                    &mut a1 as *mut u64 as *mut c_void,
                    &mut a2 as *mut u32 as *mut c_void,
                ];
                (self.drv.cu_launch_kernel)(
                    self.fn_add_inplace, (n + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream,
                    args.as_mut_ptr(), std::ptr::null_mut(),
                ) == CUDA_SUCCESS
            };
            let launch_bias = |p_x: CuDevicePtr, p_b: CuDevicePtr, n: u32| -> bool {
                if p_b == 0 {
                    return true;
                }
                if p_x == 0 || (p_x & 3) != 0 || (p_b & 3) != 0 || n == 0 {
                    return false;
                }
                let mut a0 = p_x;
                let mut a1 = p_b;
                let mut a2 = n;
                let mut args: [*mut c_void; 3] = [
                    &mut a0 as *mut u64 as *mut c_void,
                    &mut a1 as *mut u64 as *mut c_void,
                    &mut a2 as *mut u32 as *mut c_void,
                ];
                (self.drv.cu_launch_kernel)(
                    self.fn_add_bias, (n + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream,
                    args.as_mut_ptr(), std::ptr::null_mut(),
                ) == CUDA_SUCCESS
            };
            let launch_act_gated = |act_kind: u32, p_g: CuDevicePtr, p_u: CuDevicePtr, n: u32| -> bool {
                let mut a0 = p_g;
                let mut a1 = p_u;
                let mut a2 = n;
                let mut args: [*mut c_void; 3] = [
                    &mut a0 as *mut u64 as *mut c_void,
                    &mut a1 as *mut u64 as *mut c_void,
                    &mut a2 as *mut u32 as *mut c_void,
                ];
                let f = if act_kind == 1 { self.fn_gelu_mul } else { self.fn_silu_mul };
                (self.drv.cu_launch_kernel)(
                    f, (n + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream,
                    args.as_mut_ptr(), std::ptr::null_mut(),
                ) == CUDA_SUCCESS
            };
            let launch_scale_softcap = |p_x: CuDevicePtr, n: u32, sc_val: f32, cap_val: f32| -> bool {
                if (sc_val - 1.0).abs() <= 1e-6 && cap_val <= 0.0 {
                    return true;
                }
                let mut a0 = p_x;
                let mut a1 = n;
                let mut a2 = sc_val;
                let mut a3 = cap_val;
                let mut args: [*mut c_void; 4] = [
                    &mut a0 as *mut u64 as *mut c_void,
                    &mut a1 as *mut u32 as *mut c_void,
                    &mut a2 as *mut f32 as *mut c_void,
                    &mut a3 as *mut f32 as *mut c_void,
                ];
                (self.drv.cu_launch_kernel)(
                    self.fn_scale_softcap, (n + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream,
                    args.as_mut_ptr(), std::ptr::null_mut(),
                ) == CUDA_SUCCESS
            };
            let launch_moe_gu_idx = |dt_gu: u32, d_gb: CuDevicePtr, d_ub: CuDevicePtr, d_ids_p: CuDevicePtr, d_in_p: CuDevicePtr, d_mid_p: CuDevicePtr, eff: usize, k_launch: usize, gs: usize, us: usize| -> bool {
                let fn_gu = match dt_gu {
                    12 => self.fn_moe_gu_idx_q4_k,
                    13 => self.fn_moe_gu_idx_q5_k,
                    14 => self.fn_moe_gu_idx_q6_k,
                    _ => return false,
                };
                let mut g0 = d_gb;
                let mut g1 = d_ub;
                let mut g2 = d_ids_p;
                let mut g3 = d_in_p;
                let mut g4 = d_mid_p;
                let mut g5 = eff as u32;
                let mut g6 = d as u32;
                let mut g7 = gs as u64;
                let mut g8 = us as u64;
                let mut gargs: [*mut c_void; 9] = [
                    &mut g0 as *mut u64 as *mut c_void,
                    &mut g1 as *mut u64 as *mut c_void,
                    &mut g2 as *mut u64 as *mut c_void,
                    &mut g3 as *mut u64 as *mut c_void,
                    &mut g4 as *mut u64 as *mut c_void,
                    &mut g5 as *mut u32 as *mut c_void,
                    &mut g6 as *mut u32 as *mut c_void,
                    &mut g7 as *mut u64 as *mut c_void,
                    &mut g8 as *mut u64 as *mut c_void,
                ];
                (self.drv.cu_launch_kernel)(
                    fn_gu,
                    ((eff + 3) / 4) as u32, k_launch as u32, 1, 128, 1, 1, 0, self.stream,
                    gargs.as_mut_ptr(), std::ptr::null_mut(),
                ) == CUDA_SUCCESS
            };

            let d_can_q8_256 = d % 256 == 0;
            let want_all_logits = matches!(out_mode, ResidentOut::AllLogits(_));

            for tok_i in 0..n_tok {
                if !ok {
                    break;
                }
                let mut promos_this_tok = 0usize;
                let pos = start_pos + tok_i;
                let n_pos = (pos + 1) as u32;
                if n_tok > 1 {
                    let src_t = d_x_all + (tok_i * d * 4) as u64;
                    ok = (self.drv.cu_memcpy_dtod_async_v2)(d_rx, src_t, d * 4, self.stream) == CUDA_SUCCESS;
                }
                for (l, ly) in model.layers.iter().enumerate() {
                    if !ok {
                        break;
                    }
                    // Optional DFlash target hidden-state tap (device-to-device async copy at layer input!)
                    if d_tap != 0 {
                        for (ti, &tl) in tap_layers.iter().enumerate() {
                            if tl == l {
                                let dst_tap = d_tap + ((tok_i * tap_cnt + ti) * d * 4) as u64;
                                ok = (self.drv.cu_memcpy_dtod_async_v2)(dst_tap, d_rx, d * 4, self.stream) == CUDA_SUCCESS;
                                if !ok {
                                    break;
                                }
                            }
                        }
                        if !ok {
                            break;
                        }
                    }

                    let l_heads = if ly.l_heads > 0 { ly.l_heads } else { model.heads };
                    let l_kvh = if ly.l_kv_heads > 0 { ly.l_kv_heads } else { model.kv_heads };
                    let l_hd = if ly.l_hd > 0 { ly.l_hd } else { model.hd };
                    let qd = l_heads * l_hd;
                    let kvd = l_kvh * l_hd;
                    let post_eps = if ly.post_norm_eps > 0.0 { ly.post_norm_eps } else { model.eps };

                    // ---- Attention Sublayer (100% on GPU, 0 syncs) ----
                    if ly.d_n1 != 0 && ly.d_wo != 0 {
                        ok = launch_rms_eps(d_rx, ly.d_n1, d_rh, model.eps);
                        let attn_dp4a = ly.attn_uses_q4k
                            || (ly.d_attn_gate != 0 && uses_dp4a(ly.dt_attn_gate, d))
                            || match ly.attn {
                                CudaResAttn::None => false,
                                CudaResAttn::Split { dt_q, dt_k, dt_v, d_v, .. } => {
                                    uses_dp4a(dt_q, d)
                                        || (ly.shared_kv_src.is_none()
                                            && (uses_dp4a(dt_k, d) || (d_v != 0 && uses_dp4a(dt_v, d))))
                                }
                                CudaResAttn::Fused { dt_qkv, .. } => uses_dp4a(dt_qkv, d),
                            };
                        if ok && attn_dp4a {
                            ok = self.launch_quant_q8_1_raw(d_rh, d_q8, d as u32, 1).is_ok();
                        }
                        let q8_attn = if attn_dp4a { d_q8 } else { 0 };
                        match ly.attn {
                            CudaResAttn::None => {}
                            CudaResAttn::Split {
                                dt_q, d_q, b_q, dt_k, d_k, b_k, dt_v, d_v, b_v,
                            } => {
                                ok = ok
                                    && self.launch_proj_res(dt_q, d_q, d_rh, q8_attn, d_rq, qd as u32, d as u32)
                                    && launch_bias(d_rq, b_q, qd as u32);
                                if ly.shared_kv_src.is_none() {
                                    ok = ok
                                        && self.launch_proj_res(dt_k, d_k, d_rh, q8_attn, d_rk, kvd as u32, d as u32)
                                        && launch_bias(d_rk, b_k, kvd as u32);
                                    if d_v != 0 {
                                        ok = ok
                                            && self.launch_proj_res(dt_v, d_v, d_rh, q8_attn, d_rv, kvd as u32, d as u32)
                                            && launch_bias(d_rv, b_v, kvd as u32);
                                    }
                                }
                            }
                            CudaResAttn::Fused { dt_qkv, d_qkv, b_qkv } => {
                                let tot = (qd + 2 * kvd) as u32;
                                ok = ok
                                    && self.launch_proj_res(dt_qkv, d_qkv, d_rh, q8_attn, d_rq, tot, d as u32)
                                    && launch_bias(d_rq, b_qkv, tot);
                            }
                        }
                        let (p_k_in, p_v_in) = match ly.attn {
                            CudaResAttn::Fused { .. } => (d_rq + (qd * 4) as u64, d_rq + ((qd + kvd) * 4) as u64),
                            CudaResAttn::Split { d_v, .. } if d_v == 0 => (d_rk, d_rk),
                            _ => (d_rk, d_rv),
                        };
                        if ok && ly.d_attn_gate != 0 {
                            ok = self.launch_proj_res(ly.dt_attn_gate, ly.d_attn_gate, d_rh, q8_attn, d_rag, qd as u32, d as u32);
                        }
                        // QK-Norm (+ optional V-Norm) + RoPE + FP16 GPU KV Write
                        if ok {
                            let kv_src = ly.shared_kv_src.unwrap_or(l);
                            let (kvk, kvv) = kv.layer_ptrs(kv_src);
                            let qkr_blocks = if ly.shared_kv_src.is_some() {
                                l_heads as u32
                            } else {
                                (l_heads + l_kvh) as u32
                            };
                            let mut p0 = d_rq;
                            let mut p1 = p_k_in;
                            let mut p2 = p_v_in;
                            let mut p3 = ly.d_qn;
                            let mut p4 = ly.d_kn;
                            let mut p5 = if ly.d_cos_l != 0 { ly.d_cos_l } else { model.d_cos };
                            let mut p6 = if ly.d_sin_l != 0 { ly.d_sin_l } else { model.d_sin };
                            let mut p7 = kvk;
                            let mut p8 = kvv;
                            let mut p9 = l_heads as u32;
                            let mut p10 = l_kvh as u32;
                            let mut p11 = l_hd as u32;
                            let mut p12 = ly.l_rope_dim as u32;
                            let mut p13 = if model.rope_neox { 1u32 } else { 0u32 };
                            let mut p14 = pos as u32;
                            let mut p15 = model.ctx as u32;
                            let mut p16 = model.eps;
                            let mut p17 = ly.d_vn;
                            let mut p18 = ly.rstride as u32;
                            let mut args: [*mut c_void; 19] = [
                                &mut p0 as *mut u64 as *mut c_void,
                                &mut p1 as *mut u64 as *mut c_void,
                                &mut p2 as *mut u64 as *mut c_void,
                                &mut p3 as *mut u64 as *mut c_void,
                                &mut p4 as *mut u64 as *mut c_void,
                                &mut p5 as *mut u64 as *mut c_void,
                                &mut p6 as *mut u64 as *mut c_void,
                                &mut p7 as *mut u64 as *mut c_void,
                                &mut p8 as *mut u64 as *mut c_void,
                                &mut p9 as *mut u32 as *mut c_void,
                                &mut p10 as *mut u32 as *mut c_void,
                                &mut p11 as *mut u32 as *mut c_void,
                                &mut p12 as *mut u32 as *mut c_void,
                                &mut p13 as *mut u32 as *mut c_void,
                                &mut p14 as *mut u32 as *mut c_void,
                                &mut p15 as *mut u32 as *mut c_void,
                                &mut p16 as *mut f32 as *mut c_void,
                                &mut p17 as *mut u64 as *mut c_void,
                                &mut p18 as *mut u32 as *mut c_void,
                            ];
                            ok = (self.drv.cu_launch_kernel)(
                                self.fn_qk_rope_kv,
                                qkr_blocks, 1, 1, 32, 1, 1, 0, self.stream,
                                args.as_mut_ptr(), std::ptr::null_mut(),
                            ) == CUDA_SUCCESS;

                            // 4-Warp Split-T Online-Softmax Flash-Decoding GQA (+ SWA + Softcap + optional attn_gate!)
                            if ok {
                                let eff_scale = if ly.attn_scale_l > 0.0 {
                                    ly.attn_scale_l
                                } else {
                                    1.0f32 / (l_hd as f32).sqrt()
                                };
                                let t_start = if ly.swa_window > 0 && (n_pos as usize) > ly.swa_window {
                                    ((n_pos as usize) - ly.swa_window) as u32
                                } else {
                                    0u32
                                };
                                let mut g0 = d_rq;
                                let mut g1 = kvk;
                                let mut g2 = kvv;
                                let mut g3 = d_ratt;
                                let mut g4 = if ly.d_attn_gate != 0 { d_rag } else { 0 };
                                let mut g5 = l_heads as u32;
                                let mut g6 = l_kvh as u32;
                                let mut g7 = l_hd as u32;
                                let mut g8 = n_pos;
                                let mut g9 = eff_scale;
                                let mut g10 = t_start;
                                let mut g11 = model.attn_softcap;
                                let mut gargs: [*mut c_void; 12] = [
                                    &mut g0 as *mut u64 as *mut c_void,
                                    &mut g1 as *mut u64 as *mut c_void,
                                    &mut g2 as *mut u64 as *mut c_void,
                                    &mut g3 as *mut u64 as *mut c_void,
                                    &mut g4 as *mut u64 as *mut c_void,
                                    &mut g5 as *mut u32 as *mut c_void,
                                    &mut g6 as *mut u32 as *mut c_void,
                                    &mut g7 as *mut u32 as *mut c_void,
                                    &mut g8 as *mut u32 as *mut c_void,
                                    &mut g9 as *mut f32 as *mut c_void,
                                    &mut g10 as *mut u32 as *mut c_void,
                                    &mut g11 as *mut f32 as *mut c_void,
                                ];
                                ok = (self.drv.cu_launch_kernel)(
                                    self.fn_flash_gqa,
                                    l_heads as u32, 1, 1, 128, 1, 1, 0, self.stream,
                                    gargs.as_mut_ptr(), std::ptr::null_mut(),
                                ) == CUDA_SUCCESS;
                            }
                        }
                        // Attention output projection + optional post_attn_norm + residual add
                        if ok {
                            let q8_wo = if uses_dp4a(ly.dt_wo, qd) {
                                ok = self.launch_quant_q8_1_raw(d_ratt, d_q8, qd as u32, 1).is_ok();
                                d_q8
                            } else {
                                0
                            };
                            ok = ok && self.launch_proj_res(ly.dt_wo, ly.d_wo, d_ratt, q8_wo, d_tmp, d as u32, qd as u32);
                            if ok && ly.d_post_attn_norm != 0 {
                                ok = launch_rms_eps(d_tmp, ly.d_post_attn_norm, d_tmp, post_eps);
                            }
                            ok = ok && launch_add(d_rx, d_tmp, d as u32);
                        }
                    }

                    // ---- FFN / MoE Sublayer (100% on GPU, 0 syncs) ----
                    if ok && ly.d_n2 != 0 {
                        ok = launch_rms_eps(d_rx, ly.d_n2, d_rh, model.eps);
                        match ly.ffn {
                            CudaResFfn::None => {}
                            CudaResFfn::Dense { dt_g, d_g: w_g, dt_u, d_u: w_u, dt_d, d_d: w_d, ff } => {
                                let need_q8 = uses_dp4a(dt_g, d) || uses_dp4a(dt_u, d);
                                if ok && need_q8 {
                                    ok = self.launch_quant_q8_1_raw(d_rh, d_q8, d as u32, 1).is_ok();
                                }
                                let q8_in = if need_q8 { d_q8 } else { 0 };
                                ok = ok
                                    && self.launch_proj_res(dt_g, w_g, d_rh, q8_in, d_g, ff as u32, d as u32)
                                    && self.launch_proj_res(dt_u, w_u, d_rh, q8_in, d_u, ff as u32, d as u32)
                                    && launch_act_gated(model.act_kind, d_g, d_u, ff as u32);
                                let q8_d = if ok && uses_dp4a(dt_d, ff) {
                                    ok = self.launch_quant_q8_1_raw(d_g, d_q8, ff as u32, 1).is_ok();
                                    d_q8
                                } else {
                                    0
                                };
                                ok = ok && self.launch_proj_res(dt_d, w_d, d_g, q8_d, d_tmp, d as u32, ff as u32);
                                if ok && ly.d_post_ffn_norm != 0 {
                                    ok = launch_rms_eps(d_tmp, ly.d_post_ffn_norm, d_tmp, post_eps);
                                }
                                ok = ok && launch_add(d_rx, d_tmp, d as u32);
                            }
                            CudaResFfn::DenseNoGate { dt_u, d_u: w_u, dt_d, d_d: w_d, ff, relu_clamp } => {
                                let q8_in = if ok && uses_dp4a(dt_u, d) {
                                    ok = self.launch_quant_q8_1_raw(d_rh, d_q8, d as u32, 1).is_ok();
                                    d_q8
                                } else {
                                    0
                                };
                                ok = ok && self.launch_proj_res(dt_u, w_u, d_rh, q8_in, d_g, ff as u32, d as u32);
                                if ok {
                                    if relu_clamp > 0.0 {
                                        let mut a0 = d_g;
                                        let mut a1 = ff as u32;
                                        let mut a2 = relu_clamp;
                                        let mut args: [*mut c_void; 3] = [
                                            &mut a0 as *mut u64 as *mut c_void,
                                            &mut a1 as *mut u32 as *mut c_void,
                                            &mut a2 as *mut f32 as *mut c_void,
                                        ];
                                        ok = (self.drv.cu_launch_kernel)(
                                            self.fn_relu2_clamp, (ff as u32 + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream,
                                            args.as_mut_ptr(), std::ptr::null_mut(),
                                        ) == CUDA_SUCCESS;
                                    } else {
                                        let mut a0 = d_g;
                                        let mut a1 = ff as u32;
                                        let mut args: [*mut c_void; 2] = [&mut a0 as *mut u64 as *mut c_void, &mut a1 as *mut u32 as *mut c_void];
                                        ok = (self.drv.cu_launch_kernel)(
                                            self.fn_relu2, (ff as u32 + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream,
                                            args.as_mut_ptr(), std::ptr::null_mut(),
                                        ) == CUDA_SUCCESS;
                                    }
                                }
                                let q8_d = if ok && uses_dp4a(dt_d, ff) {
                                    ok = self.launch_quant_q8_1_raw(d_g, d_q8, ff as u32, 1).is_ok();
                                    d_q8
                                } else {
                                    0
                                };
                                ok = ok && self.launch_proj_res(dt_d, w_d, d_g, q8_d, d_tmp, d as u32, ff as u32);
                                if ok && ly.d_post_ffn_norm != 0 {
                                    ok = launch_rms_eps(d_tmp, ly.d_post_ffn_norm, d_tmp, post_eps);
                                }
                                ok = ok && launch_add(d_rx, d_tmp, d as u32);
                            }
                            CudaResFfn::Moe {
                                dt_router, d_router, d_exp_probs_b,
                                dt_gu, d_gate_base, d_up_base, dt_down, d_down_base,
                                gate_stride, up_stride, down_stride,
                                exp_ff, n_exp, top_k, norm_weights, use_sigmoid, exp_scale,
                                sh_dt_g, sh_d_g, sh_dt_u, sh_d_u, sh_dt_d, sh_d_d, sh_ff,
                            } => {
                                let has_sh = sh_d_g != 0 && sh_d_u != 0 && sh_d_d != 0 && sh_ff > 0;
                                let need_q8 = (d % 32 == 0)
                                    && (uses_dp4a(dt_router, d)
                                        || ((dt_gu == 12 || dt_gu == 13) && d_can_q8_256)
                                        || (has_sh && (uses_dp4a(sh_dt_g, d) || uses_dp4a(sh_dt_u, d))));
                                if ok && need_q8 {
                                    ok = self.launch_quant_q8_1_raw(d_rh, d_q8, d as u32, 1).is_ok();
                                }
                                let q8_h = if need_q8 { d_q8 } else { 0 };
                                // 1. Router GEMV -> d_tmp[0..n_exp]
                                ok = ok && self.launch_proj_res(dt_router, d_router, d_rh, q8_h, d_tmp, n_exp as u32, d as u32);
                                // 2. GPU Top-K Router Selection -> d_rids[0..top_k], d_rwts[0..top_k]
                                if ok {
                                    let mut r0 = d_tmp;
                                    let mut r1 = d_exp_probs_b;
                                    let mut r2 = d_rids;
                                    let mut r3 = d_rwts;
                                    let mut r4 = n_exp as u32;
                                    let mut r5 = top_k as u32;
                                    let mut r6 = if use_sigmoid { 1u32 } else { 0u32 };
                                    let mut r7 = if norm_weights { 1u32 } else { 0u32 };
                                    let mut r8 = exp_scale;
                                    let mut rargs: [*mut c_void; 9] = [
                                        &mut r0 as *mut u64 as *mut c_void,
                                        &mut r1 as *mut u64 as *mut c_void,
                                        &mut r2 as *mut u64 as *mut c_void,
                                        &mut r3 as *mut u64 as *mut c_void,
                                        &mut r4 as *mut u32 as *mut c_void,
                                        &mut r5 as *mut u32 as *mut c_void,
                                        &mut r6 as *mut u32 as *mut c_void,
                                        &mut r7 as *mut u32 as *mut c_void,
                                        &mut r8 as *mut f32 as *mut c_void,
                                    ];
                                    ok = (self.drv.cu_launch_kernel)(
                                        self.fn_moe_router, 1, 1, 1, 256, 1, 1, 0, self.stream,
                                        rargs.as_mut_ptr(), std::ptr::null_mut(),
                                    ) == CUDA_SUCCESS;
                                }
                                // 3. Fused Indirect Q4_K / Q5_K (dp4a) or Q6_K Gate+Up+SiLU for ALL top_k experts!
                                if ok {
                                    let gu_in = if dt_gu == 14 { d_rh } else { d_q8 };
                                    ok = launch_moe_gu_idx(dt_gu, d_gate_base, d_up_base, d_rids, gu_in, d_rmid, exp_ff, top_k, gate_stride, up_stride);
                                }
                                // 4. Optional Shared Expert (reuses d_q8 BEFORE down_q4k/q5k overwrites it!)
                                if ok && has_sh {
                                    ok = self.launch_proj_res(sh_dt_g, sh_d_g, d_rh, q8_h, d_g, sh_ff as u32, d as u32)
                                        && self.launch_proj_res(sh_dt_u, sh_d_u, d_rh, q8_h, d_u, sh_ff as u32, d as u32)
                                        && launch_act_gated(model.act_kind, d_g, d_u, sh_ff as u32);
                                }
                                // 5. Indirect Down Projection for ALL top_k experts (Q6_K / Q5_0 / Q8_0 / dp4a Q4_K / dp4a Q5_K)
                                if ok {
                                    if dt_down == 14 || dt_down == 6 || dt_down == 8 {
                                        let fn_down = match dt_down {
                                            14 => self.fn_moe_down_idx_q6_k,
                                            6 => self.fn_moe_down_idx_q5_0,
                                            _ => self.fn_moe_down_idx_q8_0,
                                        };
                                        let mut d0 = d_down_base;
                                        let mut d1 = d_rids;
                                        let mut d2 = d_rmid;
                                        let mut d3 = d_rytmp;
                                        let mut d4 = d as u32;
                                        let mut d5 = exp_ff as u32;
                                        let mut d6 = down_stride as u64;
                                        let mut dargs: [*mut c_void; 7] = [
                                            &mut d0 as *mut u64 as *mut c_void,
                                            &mut d1 as *mut u64 as *mut c_void,
                                            &mut d2 as *mut u64 as *mut c_void,
                                            &mut d3 as *mut u64 as *mut c_void,
                                            &mut d4 as *mut u32 as *mut c_void,
                                            &mut d5 as *mut u32 as *mut c_void,
                                            &mut d6 as *mut u64 as *mut c_void,
                                        ];
                                        ok = (self.drv.cu_launch_kernel)(
                                            fn_down,
                                            ((d + 3) / 4) as u32, top_k as u32, 1, 128, 1, 1, 0, self.stream,
                                            dargs.as_mut_ptr(), std::ptr::null_mut(),
                                        ) == CUDA_SUCCESS;
                                    } else {
                                        let fn_down = if dt_down == 13 { self.fn_moe_down_idx_q5_k } else { self.fn_moe_down_idx_q4_k };
                                        ok = self.launch_quant_q8_1_raw(d_rmid, d_q8, exp_ff as u32, top_k as u32).is_ok();
                                        if ok {
                                            let mut d0 = d_down_base;
                                            let mut d1 = d_rids;
                                            let mut d2 = d_q8;
                                            let mut d3 = d_rytmp;
                                            let mut d4 = d as u32;
                                            let mut d5 = exp_ff as u32;
                                            let mut d6 = down_stride as u64;
                                            let mut dargs: [*mut c_void; 7] = [
                                                &mut d0 as *mut u64 as *mut c_void,
                                                &mut d1 as *mut u64 as *mut c_void,
                                                &mut d2 as *mut u64 as *mut c_void,
                                                &mut d3 as *mut u64 as *mut c_void,
                                                &mut d4 as *mut u32 as *mut c_void,
                                                &mut d5 as *mut u32 as *mut c_void,
                                                &mut d6 as *mut u64 as *mut c_void,
                                            ];
                                            ok = (self.drv.cu_launch_kernel)(
                                                fn_down,
                                                ((d + 3) / 4) as u32, top_k as u32, 1, 128, 1, 1, 0, self.stream,
                                                dargs.as_mut_ptr(), std::ptr::null_mut(),
                                            ) == CUDA_SUCCESS;
                                        }
                                    }
                                }
                                if ok && has_sh {
                                    let q8_sd = if uses_dp4a(sh_dt_d, sh_ff) {
                                        ok = self.launch_quant_q8_1_raw(d_g, d_q8, sh_ff as u32, 1).is_ok();
                                        d_q8
                                    } else {
                                        0
                                    };
                                    ok = ok && self.launch_proj_res(sh_dt_d, sh_d_d, d_g, q8_sd, d_rsh, d as u32, sh_ff as u32);
                                }
                                // 6. Fused MoE Weighted Reduce + Shared Expert + Residual Add into d_rx!
                                if ok {
                                    let mut m0 = d_rx;
                                    let mut m1 = d_rytmp;
                                    let mut m2 = d_rwts;
                                    let mut m3 = if has_sh { d_rsh } else { 0 };
                                    let mut m4 = d as u32;
                                    let mut m5 = top_k as u32;
                                    let mut margs: [*mut c_void; 6] = [
                                        &mut m0 as *mut u64 as *mut c_void,
                                        &mut m1 as *mut u64 as *mut c_void,
                                        &mut m2 as *mut u64 as *mut c_void,
                                        &mut m3 as *mut u64 as *mut c_void,
                                        &mut m4 as *mut u32 as *mut c_void,
                                        &mut m5 as *mut u32 as *mut c_void,
                                    ];
                                    ok = (self.drv.cu_launch_kernel)(
                                        self.fn_moe_reduce_add,
                                        ((d + 255) / 256) as u32, 1, 1, 256, 1, 1, 0, self.stream,
                                        margs.as_mut_ptr(), std::ptr::null_mut(),
                                    ) == CUDA_SUCCESS;
                                }
                            }
                            CudaResFfn::MoeCpuFallback {
                                layer_idx, dt_router, d_router, d_exp_probs_b,
                                n_exp, top_k, norm_weights, use_sigmoid, exp_scale,
                                sh_dt_g, sh_d_g, sh_dt_u, sh_d_u, sh_dt_d, sh_d_d, sh_ff,
                            } => {
                                let has_sh = sh_d_g != 0 && sh_d_u != 0 && sh_d_d != 0 && sh_ff > 0;
                                let need_q8 = uses_dp4a(dt_router, d) || (has_sh && (uses_dp4a(sh_dt_g, d) || uses_dp4a(sh_dt_u, d)));
                                if ok && need_q8 {
                                    ok = self.launch_quant_q8_1_raw(d_rh, d_q8, d as u32, 1).is_ok();
                                }
                                let q8_h = if need_q8 { d_q8 } else { 0 };
                                ok = ok && self.launch_proj_res(dt_router, d_router, d_rh, q8_h, d_tmp, n_exp as u32, d as u32);
                                if ok {
                                    let mut r0 = d_tmp;
                                    let mut r1 = d_exp_probs_b;
                                    let mut r2 = d_rids;
                                    let mut r3 = d_rwts;
                                    let mut r4 = n_exp as u32;
                                    let mut r5 = top_k as u32;
                                    let mut r6 = if use_sigmoid { 1u32 } else { 0u32 };
                                    let mut r7 = if norm_weights { 1u32 } else { 0u32 };
                                    let mut r8 = exp_scale;
                                    let mut rargs: [*mut c_void; 9] = [
                                        &mut r0 as *mut u64 as *mut c_void,
                                        &mut r1 as *mut u64 as *mut c_void,
                                        &mut r2 as *mut u64 as *mut c_void,
                                        &mut r3 as *mut u64 as *mut c_void,
                                        &mut r4 as *mut u32 as *mut c_void,
                                        &mut r5 as *mut u32 as *mut c_void,
                                        &mut r6 as *mut u32 as *mut c_void,
                                        &mut r7 as *mut u32 as *mut c_void,
                                        &mut r8 as *mut f32 as *mut c_void,
                                    ];
                                    ok = (self.drv.cu_launch_kernel)(
                                        self.fn_moe_router, 1, 1, 1, 256, 1, 1, 0, self.stream,
                                        rargs.as_mut_ptr(), std::ptr::null_mut(),
                                    ) == CUDA_SUCCESS;
                                }
                                if ok {
                                    if let Some(hp) = h_stage {
                                        ok = (self.drv.cu_memcpy_dtoh_async_v2)(hp as *mut c_void, d_rh, d * 4, self.stream) == CUDA_SUCCESS
                                            && (self.drv.cu_memcpy_dtoh_async_v2)(hp.add(cpu_off_ids) as *mut c_void, d_rids, top_k * 4, self.stream) == CUDA_SUCCESS
                                            && (self.drv.cu_memcpy_dtoh_async_v2)(hp.add(cpu_off_wts) as *mut c_void, d_rwts, top_k * 4, self.stream) == CUDA_SUCCESS
                                            && (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
                                        if ok {
                                            std::ptr::copy_nonoverlapping(hp as *const f32, h_cpu.as_mut_ptr(), d);
                                            std::ptr::copy_nonoverlapping(hp.add(cpu_off_ids) as *const u32, ids_cpu.as_mut_ptr(), top_k);
                                            std::ptr::copy_nonoverlapping(hp.add(cpu_off_wts) as *const f32, wts_cpu.as_mut_ptr(), top_k);
                                        }
                                    } else {
                                        ok = (self.drv.cu_memcpy_dtoh_async_v2)(h_cpu.as_mut_ptr() as *mut c_void, d_rh, d * 4, self.stream) == CUDA_SUCCESS
                                            && (self.drv.cu_memcpy_dtoh_async_v2)(ids_cpu.as_mut_ptr() as *mut c_void, d_rids, top_k * 4, self.stream) == CUDA_SUCCESS
                                            && (self.drv.cu_memcpy_dtoh_async_v2)(wts_cpu.as_mut_ptr() as *mut c_void, d_rwts, top_k * 4, self.stream) == CUDA_SUCCESS
                                            && (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
                                    }
                                }
                                if ok && has_sh {
                                    ok = self.launch_proj_res(sh_dt_g, sh_d_g, d_rh, q8_h, d_g, sh_ff as u32, d as u32)
                                        && self.launch_proj_res(sh_dt_u, sh_d_u, d_rh, q8_h, d_u, sh_ff as u32, d as u32)
                                        && launch_act_gated(model.act_kind, d_g, d_u, sh_ff as u32);
                                    if ok {
                                        let q8_sd = if uses_dp4a(sh_dt_d, sh_ff) {
                                            ok = self.launch_quant_q8_1_raw(d_g, d_q8, sh_ff as u32, 1).is_ok();
                                            d_q8
                                        } else {
                                            0
                                        };
                                        ok = ok
                                            && self.launch_proj_res(sh_dt_d, sh_d_d, d_g, q8_sd, d_rsh, d as u32, sh_ff as u32)
                                            && launch_add(d_rx, d_rsh, d as u32);
                                    }
                                }
                                if ok {
                                    out_cpu[..d].fill(0.0);
                                    ok = on_cpu_moe(layer_idx, &h_cpu[..d], &ids_cpu[..top_k], &wts_cpu[..top_k], &mut out_cpu[..d]);
                                }
                                if ok {
                                    if let Some(hp) = h_stage {
                                        std::ptr::copy_nonoverlapping(out_cpu.as_ptr() as *const u8, hp, d * 4);
                                        ok = (self.drv.cu_memcpy_htod_async_v2)(d_tmp, hp as *const c_void, d * 4, self.stream) == CUDA_SUCCESS;
                                    } else {
                                        ok = (self.drv.cu_memcpy_htod_async_v2)(d_tmp, out_cpu.as_ptr() as *const c_void, d * 4, self.stream) == CUDA_SUCCESS;
                                    }
                                    ok = ok && launch_add(d_rx, d_tmp, d as u32);
                                }
                            }
                            CudaResFfn::MoeExpertCache {
                                layer_idx, dt_router, d_router, d_exp_probs_b,
                                dt_gu, d_gate_pool, d_up_pool, dt_down, d_down_pool,
                                gate_stride, up_stride, down_stride,
                                exp_ff, n_exp, top_k, norm_weights, use_sigmoid, exp_scale,
                                sh_dt_g, sh_d_g, sh_dt_u, sh_d_u, sh_dt_d, sh_d_d, sh_ff,
                                ..
                            } => {
                                let has_sh = sh_d_g != 0 && sh_d_u != 0 && sh_d_d != 0 && sh_ff > 0;
                                let need_q8 = (d % 32 == 0)
                                    && (uses_dp4a(dt_router, d)
                                        || ((dt_gu == 12 || dt_gu == 13) && d_can_q8_256)
                                        || (has_sh && (uses_dp4a(sh_dt_g, d) || uses_dp4a(sh_dt_u, d))));
                                if ok && need_q8 {
                                    ok = self.launch_quant_q8_1_raw(d_rh, d_q8, d as u32, 1).is_ok();
                                }
                                let q8_h = if need_q8 { d_q8 } else { 0 };
                                ok = ok && self.launch_proj_res(dt_router, d_router, d_rh, q8_h, d_tmp, n_exp as u32, d as u32);
                                if ok {
                                    let mut r0 = d_tmp;
                                    let mut r1 = d_exp_probs_b;
                                    let mut r2 = d_rids;
                                    let mut r3 = d_rwts;
                                    let mut r4 = n_exp as u32;
                                    let mut r5 = top_k as u32;
                                    let mut r6 = if use_sigmoid { 1u32 } else { 0u32 };
                                    let mut r7 = if norm_weights { 1u32 } else { 0u32 };
                                    let mut r8 = exp_scale;
                                    let mut rargs: [*mut c_void; 9] = [
                                        &mut r0 as *mut u64 as *mut c_void,
                                        &mut r1 as *mut u64 as *mut c_void,
                                        &mut r2 as *mut u64 as *mut c_void,
                                        &mut r3 as *mut u64 as *mut c_void,
                                        &mut r4 as *mut u32 as *mut c_void,
                                        &mut r5 as *mut u32 as *mut c_void,
                                        &mut r6 as *mut u32 as *mut c_void,
                                        &mut r7 as *mut u32 as *mut c_void,
                                        &mut r8 as *mut f32 as *mut c_void,
                                    ];
                                    ok = (self.drv.cu_launch_kernel)(
                                        self.fn_moe_router, 1, 1, 1, 256, 1, 1, 0, self.stream,
                                        rargs.as_mut_ptr(), std::ptr::null_mut(),
                                    ) == CUDA_SUCCESS;
                                }
                                if ok {
                                    if let Some(hp) = h_stage {
                                        ok = (self.drv.cu_memcpy_dtoh_async_v2)(hp as *mut c_void, d_rh, d * 4, self.stream) == CUDA_SUCCESS
                                            && (self.drv.cu_memcpy_dtoh_async_v2)(hp.add(cpu_off_ids) as *mut c_void, d_rids, top_k * 4, self.stream) == CUDA_SUCCESS
                                            && (self.drv.cu_memcpy_dtoh_async_v2)(hp.add(cpu_off_wts) as *mut c_void, d_rwts, top_k * 4, self.stream) == CUDA_SUCCESS
                                            && (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
                                        if ok {
                                            std::ptr::copy_nonoverlapping(hp as *const f32, h_cpu.as_mut_ptr(), d);
                                            std::ptr::copy_nonoverlapping(hp.add(cpu_off_ids) as *const u32, ids_cpu.as_mut_ptr(), top_k);
                                            std::ptr::copy_nonoverlapping(hp.add(cpu_off_wts) as *const f32, wts_cpu.as_mut_ptr(), top_k);
                                        }
                                    } else {
                                        ok = (self.drv.cu_memcpy_dtoh_async_v2)(h_cpu.as_mut_ptr() as *mut c_void, d_rh, d * 4, self.stream) == CUDA_SUCCESS
                                            && (self.drv.cu_memcpy_dtoh_async_v2)(ids_cpu.as_mut_ptr() as *mut c_void, d_rids, top_k * 4, self.stream) == CUDA_SUCCESS
                                            && (self.drv.cu_memcpy_dtoh_async_v2)(wts_cpu.as_mut_ptr() as *mut c_void, d_rwts, top_k * 4, self.stream) == CUDA_SUCCESS
                                            && (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
                                    }
                                }
                                gpu_slots.clear();
                                gpu_wts.clear();
                                cpu_eids.clear();
                                cpu_wts.clear();
                                let mut promo_opt: Option<(usize, usize)> = None;
                                if ok {
                                    if let Some(ref ec_mtx) = model.expert_cache {
                                        let mut ec = ec_mtx.lock().unwrap_or_else(|e| e.into_inner());
                                        let allow_promo = promos_this_tok < max_promos_per_tok;
                                        promo_opt = ec.partition_and_plan_promo(
                                            layer_idx,
                                            &ids_cpu[..top_k],
                                            &wts_cpu[..top_k],
                                            &mut gpu_slots,
                                            &mut gpu_wts,
                                            &mut cpu_eids,
                                            &mut cpu_wts,
                                            allow_promo,
                                        );
                                        self.moe_cache_hits.fetch_add(gpu_slots.len() as u64, Ordering::Relaxed);
                                        self.moe_cache_misses.fetch_add(cpu_eids.len() as u64, Ordering::Relaxed);
                                    } else {
                                        cpu_eids.extend_from_slice(&ids_cpu[..top_k]);
                                        cpu_wts.extend_from_slice(&wts_cpu[..top_k]);
                                    }
                                }
                                let k_gpu = gpu_slots.len();
                                let k_cpu = cpu_eids.len();
                                if ok && k_gpu > 0 && copy_event_pending {
                                    if let Some(wait_ev) = self.drv.cu_stream_wait_event {
                                        if !self.copy_event.is_null() {
                                            ok = wait_ev(self.stream, self.copy_event, 0) == CUDA_SUCCESS;
                                        }
                                    }
                                    copy_event_pending = false;
                                }
                                if ok && k_gpu > 0 {
                                    if let Some(hp) = h_stage {
                                        std::ptr::copy_nonoverlapping(gpu_slots.as_ptr() as *const u8, hp.add(cpu_off_gids), k_gpu * 4);
                                        std::ptr::copy_nonoverlapping(gpu_wts.as_ptr() as *const u8, hp.add(cpu_off_gwts), k_gpu * 4);
                                        ok = (self.drv.cu_memcpy_htod_async_v2)(d_rids, hp.add(cpu_off_gids) as *const c_void, k_gpu * 4, self.stream) == CUDA_SUCCESS
                                            && (self.drv.cu_memcpy_htod_async_v2)(d_rwts, hp.add(cpu_off_gwts) as *const c_void, k_gpu * 4, self.stream) == CUDA_SUCCESS;
                                    } else {
                                        ok = (self.drv.cu_memcpy_htod_async_v2)(d_rids, gpu_slots.as_ptr() as *const c_void, k_gpu * 4, self.stream) == CUDA_SUCCESS
                                            && (self.drv.cu_memcpy_htod_async_v2)(d_rwts, gpu_wts.as_ptr() as *const c_void, k_gpu * 4, self.stream) == CUDA_SUCCESS;
                                    }
                                    if ok {
                                        let gu_in = if dt_gu == 14 { d_rh } else { d_q8 };
                                        ok = launch_moe_gu_idx(dt_gu, d_gate_pool, d_up_pool, d_rids, gu_in, d_rmid, exp_ff, k_gpu, gate_stride, up_stride);
                                    }
                                    if ok && has_sh {
                                        ok = self.launch_proj_res(sh_dt_g, sh_d_g, d_rh, q8_h, d_g, sh_ff as u32, d as u32)
                                            && self.launch_proj_res(sh_dt_u, sh_d_u, d_rh, q8_h, d_u, sh_ff as u32, d as u32)
                                            && launch_act_gated(model.act_kind, d_g, d_u, sh_ff as u32);
                                    }
                                    if ok {
                                        if dt_down == 14 || dt_down == 6 || dt_down == 8 {
                                            let fn_down = match dt_down {
                                                14 => self.fn_moe_down_idx_q6_k,
                                                6 => self.fn_moe_down_idx_q5_0,
                                                _ => self.fn_moe_down_idx_q8_0,
                                            };
                                            let mut d0 = d_down_pool;
                                            let mut d1 = d_rids;
                                            let mut d2 = d_rmid;
                                            let mut d3 = d_rytmp;
                                            let mut d4 = d as u32;
                                            let mut d5 = exp_ff as u32;
                                            let mut d6 = down_stride as u64;
                                            let mut dargs: [*mut c_void; 7] = [
                                                &mut d0 as *mut u64 as *mut c_void,
                                                &mut d1 as *mut u64 as *mut c_void,
                                                &mut d2 as *mut u64 as *mut c_void,
                                                &mut d3 as *mut u64 as *mut c_void,
                                                &mut d4 as *mut u32 as *mut c_void,
                                                &mut d5 as *mut u32 as *mut c_void,
                                                &mut d6 as *mut u64 as *mut c_void,
                                            ];
                                            ok = (self.drv.cu_launch_kernel)(
                                                fn_down,
                                                ((d + 3) / 4) as u32, k_gpu as u32, 1, 128, 1, 1, 0, self.stream,
                                                dargs.as_mut_ptr(), std::ptr::null_mut(),
                                            ) == CUDA_SUCCESS;
                                        } else {
                                            let fn_down = if dt_down == 13 { self.fn_moe_down_idx_q5_k } else { self.fn_moe_down_idx_q4_k };
                                            ok = self.launch_quant_q8_1_raw(d_rmid, d_q8, exp_ff as u32, k_gpu as u32).is_ok();
                                            if ok {
                                                let mut d0 = d_down_pool;
                                                let mut d1 = d_rids;
                                                let mut d2 = d_q8;
                                                let mut d3 = d_rytmp;
                                                let mut d4 = d as u32;
                                                let mut d5 = exp_ff as u32;
                                                let mut d6 = down_stride as u64;
                                                let mut dargs: [*mut c_void; 7] = [
                                                    &mut d0 as *mut u64 as *mut c_void,
                                                    &mut d1 as *mut u64 as *mut c_void,
                                                    &mut d2 as *mut u64 as *mut c_void,
                                                    &mut d3 as *mut u64 as *mut c_void,
                                                    &mut d4 as *mut u32 as *mut c_void,
                                                    &mut d5 as *mut u32 as *mut c_void,
                                                    &mut d6 as *mut u64 as *mut c_void,
                                                ];
                                                ok = (self.drv.cu_launch_kernel)(
                                                    fn_down,
                                                    ((d + 3) / 4) as u32, k_gpu as u32, 1, 128, 1, 1, 0, self.stream,
                                                    dargs.as_mut_ptr(), std::ptr::null_mut(),
                                                ) == CUDA_SUCCESS;
                                            }
                                        }
                                    }
                                    if ok && has_sh {
                                        let q8_sd = if uses_dp4a(sh_dt_d, sh_ff) {
                                            ok = self.launch_quant_q8_1_raw(d_g, d_q8, sh_ff as u32, 1).is_ok();
                                            d_q8
                                        } else {
                                            0
                                        };
                                        ok = ok && self.launch_proj_res(sh_dt_d, sh_d_d, d_g, q8_sd, d_rsh, d as u32, sh_ff as u32);
                                    }
                                    if ok {
                                        let mut m0 = d_rx;
                                        let mut m1 = d_rytmp;
                                        let mut m2 = d_rwts;
                                        let mut m3 = if has_sh { d_rsh } else { 0 };
                                        let mut m4 = d as u32;
                                        let mut m5 = k_gpu as u32;
                                        let mut margs: [*mut c_void; 6] = [
                                            &mut m0 as *mut u64 as *mut c_void,
                                            &mut m1 as *mut u64 as *mut c_void,
                                            &mut m2 as *mut u64 as *mut c_void,
                                            &mut m3 as *mut u64 as *mut c_void,
                                            &mut m4 as *mut u32 as *mut c_void,
                                            &mut m5 as *mut u32 as *mut c_void,
                                        ];
                                        ok = (self.drv.cu_launch_kernel)(
                                            self.fn_moe_reduce_add,
                                            ((d + 255) / 256) as u32, 1, 1, 256, 1, 1, 0, self.stream,
                                            margs.as_mut_ptr(), std::ptr::null_mut(),
                                        ) == CUDA_SUCCESS;
                                    }
                                } else if ok && has_sh {
                                    ok = self.launch_proj_res(sh_dt_g, sh_d_g, d_rh, q8_h, d_g, sh_ff as u32, d as u32)
                                        && self.launch_proj_res(sh_dt_u, sh_d_u, d_rh, q8_h, d_u, sh_ff as u32, d as u32)
                                        && launch_act_gated(model.act_kind, d_g, d_u, sh_ff as u32);
                                    if ok {
                                        let q8_sd = if uses_dp4a(sh_dt_d, sh_ff) {
                                            ok = self.launch_quant_q8_1_raw(d_g, d_q8, sh_ff as u32, 1).is_ok();
                                            d_q8
                                        } else {
                                            0
                                        };
                                        ok = ok
                                            && self.launch_proj_res(sh_dt_d, sh_d_d, d_g, q8_sd, d_rsh, d as u32, sh_ff as u32)
                                            && launch_add(d_rx, d_rsh, d as u32);
                                    }
                                }
                                if ok && k_cpu > 0 {
                                    out_cpu[..d].fill(0.0);
                                    ok = on_cpu_moe(layer_idx, &h_cpu[..d], &cpu_eids[..k_cpu], &cpu_wts[..k_cpu], &mut out_cpu[..d]);
                                    if ok {
                                        if let Some(hp) = h_stage {
                                            std::ptr::copy_nonoverlapping(out_cpu.as_ptr() as *const u8, hp, d * 4);
                                            ok = (self.drv.cu_memcpy_htod_async_v2)(d_tmp, hp as *const c_void, d * 4, self.stream) == CUDA_SUCCESS;
                                        } else {
                                            ok = (self.drv.cu_memcpy_htod_async_v2)(d_tmp, out_cpu.as_ptr() as *const c_void, d * 4, self.stream) == CUDA_SUCCESS;
                                        }
                                        ok = ok && launch_add(d_rx, d_tmp, d as u32);
                                    }
                                }
                                if ok {
                                    if let Some((v_slot, p_eid)) = promo_opt {
                                        if let Some((g_sl, u_sl, d_sl)) = get_exp_slices(layer_idx, p_eid) {
                                            if async_copy_active {
                                                ok = self.prefetch_expert_async_locked(
                                                    sc,
                                                    d_gate_pool,
                                                    d_up_pool,
                                                    d_down_pool,
                                                    v_slot,
                                                    gate_stride,
                                                    up_stride,
                                                    down_stride,
                                                    g_sl,
                                                    u_sl,
                                                    d_sl,
                                                );
                                                if ok {
                                                    copy_event_pending = true;
                                                }
                                            } else if d_gate_pool != 0
                                                && d_up_pool != 0
                                                && d_down_pool != 0
                                                && g_sl.len() <= gate_stride
                                                && u_sl.len() <= up_stride
                                                && d_sl.len() <= down_stride
                                            {
                                                ok = (self.drv.cu_memcpy_htod_async_v2)(
                                                    d_gate_pool + (v_slot * gate_stride) as u64,
                                                    g_sl.as_ptr() as *const c_void,
                                                    g_sl.len(),
                                                    self.stream,
                                                ) == CUDA_SUCCESS
                                                    && (self.drv.cu_memcpy_htod_async_v2)(
                                                        d_up_pool + (v_slot * up_stride) as u64,
                                                        u_sl.as_ptr() as *const c_void,
                                                        u_sl.len(),
                                                        self.stream,
                                                    ) == CUDA_SUCCESS
                                                    && (self.drv.cu_memcpy_htod_async_v2)(
                                                        d_down_pool + (v_slot * down_stride) as u64,
                                                        d_sl.as_ptr() as *const c_void,
                                                        d_sl.len(),
                                                        self.stream,
                                                    ) == CUDA_SUCCESS;
                                            } else {
                                                ok = false;
                                            }
                                            if ok {
                                                if let Some(ref ec_mtx) = model.expert_cache {
                                                    let mut ec = ec_mtx.lock().unwrap_or_else(|e| e.into_inner());
                                                    ec.commit_promo(layer_idx, v_slot, p_eid);
                                                }
                                                promos_this_tok += 1;
                                                self.moe_cache_promos.fetch_add(1, Ordering::Relaxed);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // ---- Gemma-4 Per-Layer Embedding (PLE) Gated Residual (Bolt-E4B, 0 syncs) ----
                    if ok && ly.ple_dim > 0 && ly.d_ple_inp != 0 && ly.d_ple_proj != 0 && d_ple != 0 {
                        let pdim = ly.ple_dim;
                        let ple_l_ptr = d_ple + ((tok_i * n_layers + l) * pdim * 4) as u64;
                        let q8_pi = if uses_dp4a(ly.dt_ple_inp, d) {
                            ok = self.launch_quant_q8_1_raw(d_rx, d_q8, d as u32, 1).is_ok();
                            d_q8
                        } else {
                            0
                        };
                        ok = ok
                            && self.launch_proj_res(ly.dt_ple_inp, ly.d_ple_inp, d_rx, q8_pi, d_g, pdim as u32, d as u32)
                            && launch_act_gated(1, d_g, ple_l_ptr, pdim as u32);
                        let q8_pp = if ok && uses_dp4a(ly.dt_ple_proj, pdim) {
                            ok = self.launch_quant_q8_1_raw(d_g, d_q8, pdim as u32, 1).is_ok();
                            d_q8
                        } else {
                            0
                        };
                        ok = ok && self.launch_proj_res(ly.dt_ple_proj, ly.d_ple_proj, d_g, q8_pp, d_tmp, d as u32, pdim as u32);
                        if ok && ly.d_ple_norm != 0 {
                            ok = launch_rms_eps(d_tmp, ly.d_ple_norm, d_tmp, model.eps);
                        }
                        ok = ok && launch_add(d_rx, d_tmp, d as u32);
                    }

                    // ---- Per-Layer Residual Output Scale (`Bolt-E4B`) ----
                    if ok && (ly.layer_out_scale - 1.0).abs() > 1e-6 {
                        ok = launch_scale_softcap(d_rx, d as u32, ly.layer_out_scale, 0.0);
                    }
                }

                // Multi-token verification (`ResidentOut::AllLogits`): compute logits for EVERY token `tok_i` on GPU!
                if ok && want_all_logits {
                    ok = launch_rms_eps(d_rx, model.d_out_norm, d_rh, model.eps);
                    let q8_hd = if ok && uses_dp4a(model.dt_head, d) {
                        ok = self.launch_quant_q8_1_raw(d_rh, d_q8, d as u32, 1).is_ok();
                        d_q8
                    } else {
                        0
                    };
                    let d_log_t = d_logits + (tok_i * model.vocab * 4) as u64;
                    ok = ok
                        && self.launch_proj_res(model.dt_head, model.d_head, d_rh, q8_hd, d_log_t, model.vocab as u32, d as u32)
                        && launch_scale_softcap(d_log_t, model.vocab as u32, model.logit_scale, model.logit_softcap);
                }
                if ok && n_tok > 1 && matches!(out_mode, ResidentOut::Hidden(_)) {
                    let dst_t = d_x_all + (tok_i * d * 4) as u64;
                    ok = (self.drv.cu_memcpy_dtod_async_v2)(dst_t, d_rx, d * 4, self.stream) == CUDA_SUCCESS;
                }
            } // end tok_i loop

            if ok && d_tap != 0 {
                if let Some(tb) = tap_out {
                    ok = (self.drv.cu_memcpy_dtoh_async_v2)(
                        tb.as_mut_ptr() as *mut c_void,
                        d_tap,
                        tap_need_b,
                        self.stream,
                    ) == CUDA_SUCCESS;
                }
            }

            if (copy_event_pending || !ok) && !self.copy_stream.is_null() {
                let _ = (self.drv.cu_stream_synchronize)(self.copy_stream);
            }
            if !ok {
                let _ = (self.drv.cu_stream_synchronize)(self.stream);
                return Err("resident_forward_batch GPU kernel launch failed".to_string());
            }

            match out_mode {
                ResidentOut::None => {
                    let sync_ok = (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
                    if !sync_ok {
                        return Err("resident batch sync failed".to_string());
                    }
                    Ok(None)
                }
                ResidentOut::Argmax => {
                    ok = launch_rms_eps(d_rx, model.d_out_norm, d_rh, model.eps);
                    let q8_hd = if ok && uses_dp4a(model.dt_head, d) {
                        ok = self.launch_quant_q8_1_raw(d_rh, d_q8, d as u32, 1).is_ok();
                        d_q8
                    } else {
                        0
                    };
                    ok = ok
                        && self.launch_proj_res(model.dt_head, model.d_head, d_rh, q8_hd, d_logits, model.vocab as u32, d as u32)
                        && launch_scale_softcap(d_logits, model.vocab as u32, model.logit_scale, model.logit_softcap);
                    if ok {
                        let mut a0 = d_logits;
                        let mut a1 = d_am_v;
                        let mut a2 = d_am_i;
                        let mut a3 = model.vocab as u32;
                        let mut args1: [*mut c_void; 4] = [
                            &mut a0 as *mut u64 as *mut c_void,
                            &mut a1 as *mut u64 as *mut c_void,
                            &mut a2 as *mut u64 as *mut c_void,
                            &mut a3 as *mut u32 as *mut c_void,
                        ];
                        ok = (self.drv.cu_launch_kernel)(
                            self.fn_argmax_p1, n_am_blks as u32, 1, 1, 256, 1, 1, 0, self.stream,
                            args1.as_mut_ptr(), std::ptr::null_mut(),
                        ) == CUDA_SUCCESS;
                    }
                    if ok {
                        let mut b0 = d_am_v;
                        let mut b1 = d_am_i;
                        let mut b2 = d_am1;
                        let mut b3 = d_am1 + 4;
                        let mut b4 = n_am_blks as u32;
                        let mut args2: [*mut c_void; 5] = [
                            &mut b0 as *mut u64 as *mut c_void,
                            &mut b1 as *mut u64 as *mut c_void,
                            &mut b2 as *mut u64 as *mut c_void,
                            &mut b3 as *mut u64 as *mut c_void,
                            &mut b4 as *mut u32 as *mut c_void,
                        ];
                        ok = (self.drv.cu_launch_kernel)(
                            self.fn_argmax_p2, 1, 1, 1, 256, 1, 1, 0, self.stream,
                            args2.as_mut_ptr(), std::ptr::null_mut(),
                        ) == CUDA_SUCCESS;
                    }
                    let mut pair = [0u8; 8];
                    if ok {
                        if let Some(hp) = h_stage {
                            ok = (self.drv.cu_memcpy_dtoh_async_v2)(hp as *mut c_void, d_am1, 8, self.stream) == CUDA_SUCCESS;
                            let sync_ok = (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
                            if ok && sync_ok {
                                std::ptr::copy_nonoverlapping(hp, pair.as_mut_ptr(), 8);
                            } else {
                                return Err("resident argmax DtoH/sync failed".to_string());
                            }
                        } else {
                            ok = (self.drv.cu_memcpy_dtoh_async_v2)(pair.as_mut_ptr() as *mut c_void, d_am1, 8, self.stream) == CUDA_SUCCESS;
                            let sync_ok = (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
                            if !ok || !sync_ok {
                                return Err("resident argmax DtoH/sync failed".to_string());
                            }
                        }
                    } else {
                        let _ = (self.drv.cu_stream_synchronize)(self.stream);
                        return Err("resident argmax launch failed".to_string());
                    }
                    let best_v = f32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]);
                    let best_i = u32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]) as usize;
                    Ok(Some((best_i, best_v)))
                }
                ResidentOut::Logits(logits_out) => {
                    if logits_out.len() < model.vocab {
                        let _ = (self.drv.cu_stream_synchronize)(self.stream);
                        return Err("logits_out buffer too small".to_string());
                    }
                    ok = launch_rms_eps(d_rx, model.d_out_norm, d_rh, model.eps);
                    let q8_hd = if ok && uses_dp4a(model.dt_head, d) {
                        ok = self.launch_quant_q8_1_raw(d_rh, d_q8, d as u32, 1).is_ok();
                        d_q8
                    } else {
                        0
                    };
                    ok = ok
                        && self.launch_proj_res(model.dt_head, model.d_head, d_rh, q8_hd, d_logits, model.vocab as u32, d as u32)
                        && launch_scale_softcap(d_logits, model.vocab as u32, model.logit_scale, model.logit_softcap);
                    if ok {
                        ok = (self.drv.cu_memcpy_dtoh_async_v2)(
                            logits_out.as_mut_ptr() as *mut c_void,
                            d_logits,
                            model.vocab * 4,
                            self.stream,
                        ) == CUDA_SUCCESS;
                    }
                    let sync_ok = (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
                    if !ok || !sync_ok {
                        return Err("resident logits DtoH/sync failed".to_string());
                    }
                    Ok(None)
                }
                ResidentOut::AllLogits(logits_all_out) => {
                    let need_el = n_tok * model.vocab;
                    if logits_all_out.len() < need_el {
                        let _ = (self.drv.cu_stream_synchronize)(self.stream);
                        return Err("logits_all_out buffer too small".to_string());
                    }
                    ok = (self.drv.cu_memcpy_dtoh_async_v2)(
                        logits_all_out.as_mut_ptr() as *mut c_void,
                        d_logits,
                        need_el * 4,
                        self.stream,
                    ) == CUDA_SUCCESS;
                    let sync_ok = (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
                    if !ok || !sync_ok {
                        return Err("resident all_logits DtoH/sync failed".to_string());
                    }
                    Ok(None)
                }
                ResidentOut::Hidden(hidden_out) => {
                    let need_el = n_tok * d;
                    if hidden_out.len() < need_el {
                        let _ = (self.drv.cu_stream_synchronize)(self.stream);
                        return Err("hidden_out buffer too small".to_string());
                    }
                    let src_h = if n_tok == 1 { d_rx } else { d_x_all };
                    ok = (self.drv.cu_memcpy_dtoh_async_v2)(
                        hidden_out.as_mut_ptr() as *mut c_void,
                        src_h,
                        need_el * 4,
                        self.stream,
                    ) == CUDA_SUCCESS;
                    let sync_ok = (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
                    if !ok || !sync_ok {
                        return Err("resident hidden DtoH/sync failed".to_string());
                    }
                    Ok(None)
                }
            }
        })();
        sc.moe_h_cpu = h_cpu;
        sc.moe_ids_cpu = ids_cpu;
        sc.moe_wts_cpu = wts_cpu;
        sc.moe_out_cpu = out_cpu;
        sc.moe_gpu_slots = gpu_slots;
        sc.moe_gpu_wts = gpu_wts;
        sc.moe_cpu_eids = cpu_eids;
        sc.moe_cpu_wts = cpu_wts;
        exec_res
    }

    /// Execute `out_norm` + `output.weight` + `logit_scale` + `logit_softcap` (+ parallel Argmax / Logits)
    /// on GPU for Partial-Layer Split-Resident execution after CPU evaluates the tail layers.
    pub fn resident_head_only(
        &self,
        model: &CudaResModel,
        hidden_flat: &[f32],
        n_tok: usize,
        out_mode: ResidentOut<'_>,
    ) -> Result<Option<(usize, f32)>, String> {
        let d = model.dim;
        let v = model.vocab;
        if n_tok == 0
            || d == 0
            || v == 0
            || d > u32::MAX as usize
            || v > u32::MAX as usize
            || model.d_out_norm == 0
            || (model.d_out_norm & 3) != 0
            || model.d_head == 0
            || (model.d_head & Self::weight_ptr_align_mask(model.dt_head)) != 0
            || !Self::cols_aligned(model.dt_head, d)
            || self.kernel_for_dtype(model.dt_head).is_none()
        {
            return Err("invalid resident_head_only parameters or null/misaligned device pointer".to_string());
        }
        let total_h_el = n_tok
            .checked_mul(d)
            .ok_or_else(|| "hidden_flat element count overflow".to_string())?;
        if hidden_flat.len() < total_h_el {
            return Err("invalid hidden_flat len".to_string());
        }
        match out_mode {
            ResidentOut::None => return Ok(None),
            ResidentOut::Hidden(h_out) => {
                if h_out.len() < total_h_el {
                    return Err("hidden_out buffer too small".to_string());
                }
                h_out[..total_h_el].copy_from_slice(&hidden_flat[..total_h_el]);
                return Ok(None);
            }
            ResidentOut::Logits(ref lg) => {
                if lg.len() < v {
                    return Err("logits_out buffer too small".to_string());
                }
            }
            ResidentOut::AllLogits(ref lg_all) => {
                let need_el = n_tok
                    .checked_mul(v)
                    .ok_or_else(|| "logits_all_out element count overflow".to_string())?;
                if lg_all.len() < need_el {
                    return Err("logits_all_out buffer too small".to_string());
                }
            }
            ResidentOut::Argmax => {}
        }

        let want_all = matches!(out_mode, ResidentOut::AllLogits(_));
        let in_toks = if want_all { n_tok } else { 1 };
        let d_b = d
            .checked_mul(4)
            .ok_or_else(|| "dim byte size overflow".to_string())?;
        let v_b = v
            .checked_mul(4)
            .ok_or_else(|| "vocab byte size overflow".to_string())?;
        let in_el = in_toks
            .checked_mul(d)
            .ok_or_else(|| "in_toks * dim overflow".to_string())?;
        let in_bytes = in_el
            .checked_mul(4)
            .ok_or_else(|| "in_bytes overflow".to_string())?;
        let out_el = in_toks
            .checked_mul(v)
            .ok_or_else(|| "in_toks * vocab overflow".to_string())?;
        let out_bytes = out_el
            .checked_mul(4)
            .ok_or_else(|| "out_bytes overflow".to_string())?;

        let uses_dp4a = (model.dt_head == 8 && d % 32 == 0)
            || ((model.dt_head == 12 || model.dt_head == 13 || model.dt_head == 44)
                && d % 256 == 0
                && (model.d_head & 3) == 0);
        // Bound per-launch token chunk by 65535 (CUDA gridDim.y limit) AND keep scale_softcap u32 element count <= 2^30.
        let max_softcap_toks = ((1usize << 30) / v.max(1)).max(1);
        let tile_cap = if uses_dp4a { 256usize } else { 65535usize }
            .min(max_softcap_toks)
            .min(in_toks);
        let q8_one = d
            .div_ceil(32)
            .checked_mul(40)
            .ok_or_else(|| "q8_one size overflow".to_string())?;
        let q8_bytes = if uses_dp4a {
            q8_one
                .checked_mul(tile_cap)
                .ok_or_else(|| "q8_bytes size overflow".to_string())?
        } else {
            4096
        };
        let n_am_blks = v.div_ceil(256);
        let am_bytes = n_am_blks
            .checked_mul(4)
            .ok_or_else(|| "am_bytes overflow".to_string())?;

        self.bind_ctx();
        let mut sc_guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sc = &mut *sc_guard;

        let d_x_all = if in_toks > 1 {
            self.ensure_buf(&mut sc.d_x, &mut sc.cap_x, in_bytes)?
        } else {
            0
        };
        let d_rx = self.ensure_buf(&mut sc.d_rx, &mut sc.cap_rx, d_b)?;
        let d_rh = self.ensure_buf(&mut sc.d_rh, &mut sc.cap_rh, d_b)?;
        let d_q8 = if uses_dp4a {
            self.ensure_buf(&mut sc.d_q8, &mut sc.cap_q8, q8_bytes.max(4096))?
        } else {
            0
        };
        let d_logits = self.ensure_buf(&mut sc.d_y, &mut sc.cap_y, out_bytes)?;
        let d_am_v = if matches!(out_mode, ResidentOut::Argmax) {
            self.ensure_buf(&mut sc.d_am_val, &mut sc.cap_am_val, am_bytes)?
        } else {
            0
        };
        let d_am_i = if matches!(out_mode, ResidentOut::Argmax) {
            self.ensure_buf(&mut sc.d_am_idx, &mut sc.cap_am_idx, am_bytes)?
        } else {
            0
        };
        let d_am1 = if matches!(out_mode, ResidentOut::Argmax) {
            self.ensure_buf(&mut sc.d_ram1, &mut sc.cap_ram1, 16)?
        } else {
            0
        };
        let h_stage = self.ensure_host_stage(&mut sc.h_stage, &mut sc.cap_h_stage, in_bytes.max(64));
        let last_off = (n_tok - 1)
            .checked_mul(d)
            .ok_or_else(|| "last token offset overflow".to_string())?;
        let src_slice = if want_all {
            &hidden_flat[..total_h_el]
        } else {
            &hidden_flat[last_off..total_h_el]
        };

        unsafe {
            let dst_init = if in_toks == 1 { d_rx } else { d_x_all };
            let mut ok = if let Some(hp) = h_stage {
                std::ptr::copy_nonoverlapping(src_slice.as_ptr() as *const u8, hp, in_bytes);
                (self.drv.cu_memcpy_htod_async_v2)(dst_init, hp as *const c_void, in_bytes, self.stream) == CUDA_SUCCESS
            } else {
                (self.drv.cu_memcpy_htod_async_v2)(
                    dst_init,
                    src_slice.as_ptr() as *const c_void,
                    in_bytes,
                    self.stream,
                ) == CUDA_SUCCESS
            };

            let launch_rms_eps_batched = |p_in: CuDevicePtr, p_w: CuDevicePtr, p_out: CuDevicePtr, batch_toks: u32, eps_v: f32| -> bool {
                if batch_toks == 0
                    || p_in == 0
                    || (p_in & 3) != 0
                    || p_w == 0
                    || (p_w & 3) != 0
                    || p_out == 0
                    || (p_out & 3) != 0
                {
                    return false;
                }
                let mut a0 = p_in;
                let mut a1 = p_w;
                let mut a2 = p_out;
                let mut a3 = d as u32;
                let mut a4 = eps_v;
                let mut args: [*mut c_void; 5] = [
                    &mut a0 as *mut u64 as *mut c_void,
                    &mut a1 as *mut u64 as *mut c_void,
                    &mut a2 as *mut u64 as *mut c_void,
                    &mut a3 as *mut u32 as *mut c_void,
                    &mut a4 as *mut f32 as *mut c_void,
                ];
                (self.drv.cu_launch_kernel)(
                    self.fn_rms_norm, batch_toks, 1, 1, 256, 1, 1, 0, self.stream,
                    args.as_mut_ptr(), std::ptr::null_mut(),
                ) == CUDA_SUCCESS
            };
            let launch_scale_softcap = |p_x: CuDevicePtr, n: u32, sc_val: f32, cap_val: f32| -> bool {
                if (sc_val - 1.0).abs() <= 1e-6 && cap_val <= 0.0 {
                    return true;
                }
                if p_x == 0 || (p_x & 3) != 0 || n == 0 {
                    return false;
                }
                let mut a0 = p_x;
                let mut a1 = n;
                let mut a2 = sc_val;
                let mut a3 = cap_val;
                let mut args: [*mut c_void; 4] = [
                    &mut a0 as *mut u64 as *mut c_void,
                    &mut a1 as *mut u32 as *mut c_void,
                    &mut a2 as *mut f32 as *mut c_void,
                    &mut a3 as *mut f32 as *mut c_void,
                ];
                (self.drv.cu_launch_kernel)(
                    self.fn_scale_softcap, n.div_ceil(256), 1, 1, 256, 1, 1, 0, self.stream,
                    args.as_mut_ptr(), std::ptr::null_mut(),
                ) == CUDA_SUCCESS
            };

            let mut tok_off = 0usize;
            while tok_off < in_toks {
                if !ok {
                    break;
                }
                let chunk = (in_toks - tok_off).min(tile_cap);
                let (p_in, p_norm) = if in_toks == 1 {
                    (d_rx, d_rh)
                } else {
                    let p = d_x_all + (tok_off * d_b) as u64;
                    (p, p)
                };
                ok = launch_rms_eps_batched(p_in, model.d_out_norm, p_norm, chunk as u32, model.eps);
                let q8_hd = if ok && uses_dp4a {
                    ok = self.launch_quant_q8_1_raw(p_norm, d_q8, d as u32, chunk as u32).is_ok();
                    d_q8
                } else {
                    0
                };
                let d_log_t = d_logits + (tok_off * v_b) as u64;
                ok = ok
                    && self.launch_proj_res_batched(
                        model.dt_head,
                        model.d_head,
                        p_norm,
                        q8_hd,
                        d_log_t,
                        v as u32,
                        d as u32,
                        chunk as u32,
                    )
                    && launch_scale_softcap(
                        d_log_t,
                        (chunk * v) as u32,
                        model.logit_scale,
                        model.logit_softcap,
                    );
                tok_off += chunk;
            }
            if !ok {
                let _ = (self.drv.cu_stream_synchronize)(self.stream);
                return Err("resident_head_only kernel launch failed".to_string());
            }

            match out_mode {
                ResidentOut::None | ResidentOut::Hidden(_) => Ok(None),
                ResidentOut::Argmax => {
                    let mut a0 = d_logits;
                    let mut a1 = d_am_v;
                    let mut a2 = d_am_i;
                    let mut a3 = v as u32;
                    let mut args1: [*mut c_void; 4] = [
                        &mut a0 as *mut u64 as *mut c_void,
                        &mut a1 as *mut u64 as *mut c_void,
                        &mut a2 as *mut u64 as *mut c_void,
                        &mut a3 as *mut u32 as *mut c_void,
                    ];
                    ok = (self.drv.cu_launch_kernel)(
                        self.fn_argmax_p1, n_am_blks as u32, 1, 1, 256, 1, 1, 0, self.stream,
                        args1.as_mut_ptr(), std::ptr::null_mut(),
                    ) == CUDA_SUCCESS;
                    if ok {
                        let mut b0 = d_am_v;
                        let mut b1 = d_am_i;
                        let mut b2 = d_am1;
                        let mut b3 = d_am1 + 4;
                        let mut b4 = n_am_blks as u32;
                        let mut args2: [*mut c_void; 5] = [
                            &mut b0 as *mut u64 as *mut c_void,
                            &mut b1 as *mut u64 as *mut c_void,
                            &mut b2 as *mut u64 as *mut c_void,
                            &mut b3 as *mut u64 as *mut c_void,
                            &mut b4 as *mut u32 as *mut c_void,
                        ];
                        ok = (self.drv.cu_launch_kernel)(
                            self.fn_argmax_p2, 1, 1, 1, 256, 1, 1, 0, self.stream,
                            args2.as_mut_ptr(), std::ptr::null_mut(),
                        ) == CUDA_SUCCESS;
                    }
                    let mut pair = [0u8; 8];
                    if ok {
                        if let Some(hp) = h_stage {
                            ok = (self.drv.cu_memcpy_dtoh_async_v2)(hp as *mut c_void, d_am1, 8, self.stream) == CUDA_SUCCESS;
                            let sync_ok = (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
                            if ok && sync_ok {
                                std::ptr::copy_nonoverlapping(hp, pair.as_mut_ptr(), 8);
                            } else {
                                return Err("resident_head_only argmax DtoH/sync failed".to_string());
                            }
                        } else {
                            ok = (self.drv.cu_memcpy_dtoh_async_v2)(pair.as_mut_ptr() as *mut c_void, d_am1, 8, self.stream) == CUDA_SUCCESS;
                            let sync_ok = (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
                            if !ok || !sync_ok {
                                return Err("resident_head_only argmax DtoH/sync failed".to_string());
                            }
                        }
                    } else {
                        let _ = (self.drv.cu_stream_synchronize)(self.stream);
                        return Err("resident_head_only argmax launch failed".to_string());
                    }
                    let best_v = f32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]);
                    let best_i = u32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]) as usize;
                    Ok(Some((best_i, best_v)))
                }
                ResidentOut::Logits(logits_out) => {
                    ok = (self.drv.cu_memcpy_dtoh_async_v2)(
                        logits_out.as_mut_ptr() as *mut c_void,
                        d_logits,
                        v_b,
                        self.stream,
                    ) == CUDA_SUCCESS;
                    let sync_ok = (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
                    if !ok || !sync_ok {
                        return Err("resident_head_only logits DtoH/sync failed".to_string());
                    }
                    Ok(None)
                }
                ResidentOut::AllLogits(logits_all_out) => {
                    ok = (self.drv.cu_memcpy_dtoh_async_v2)(
                        logits_all_out.as_mut_ptr() as *mut c_void,
                        d_logits,
                        out_bytes,
                        self.stream,
                    ) == CUDA_SUCCESS;
                    let sync_ok = (self.drv.cu_stream_synchronize)(self.stream) == CUDA_SUCCESS;
                    if !ok || !sync_ok {
                        return Err("resident_head_only all_logits DtoH/sync failed".to_string());
                    }
                    Ok(None)
                }
            }
        }
    }
}

pub enum ResidentOut<'a> {
    None,
    Argmax,
    Logits(&'a mut [f32]),
    AllLogits(&'a mut [f32]),
    Hidden(&'a mut [f32]),
}

#[derive(Clone, Copy)]
pub enum CudaResAttn {
    None,
    Split {
        dt_q: u32,
        d_q: CuDevicePtr,
        b_q: CuDevicePtr,
        dt_k: u32,
        d_k: CuDevicePtr,
        b_k: CuDevicePtr,
        dt_v: u32,
        d_v: CuDevicePtr,
        b_v: CuDevicePtr,
    },
    Fused {
        dt_qkv: u32,
        d_qkv: CuDevicePtr,
        b_qkv: CuDevicePtr,
    },
}

#[derive(Clone, Copy)]
pub enum CudaResFfn {
    None,
    Dense {
        dt_g: u32,
        d_g: CuDevicePtr,
        dt_u: u32,
        d_u: CuDevicePtr,
        dt_d: u32,
        d_d: CuDevicePtr,
        ff: usize,
    },
    DenseNoGate {
        dt_u: u32,
        d_u: CuDevicePtr,
        dt_d: u32,
        d_d: CuDevicePtr,
        ff: usize,
        relu_clamp: f32,
    },
    Moe {
        dt_router: u32,
        d_router: CuDevicePtr,
        d_exp_probs_b: CuDevicePtr,
        dt_gu: u32,
        d_gate_base: CuDevicePtr,
        d_up_base: CuDevicePtr,
        dt_down: u32,
        d_down_base: CuDevicePtr,
        gate_stride: usize,
        up_stride: usize,
        down_stride: usize,
        exp_ff: usize,
        n_exp: usize,
        top_k: usize,
        norm_weights: bool,
        use_sigmoid: bool,
        exp_scale: f32,
        sh_dt_g: u32,
        sh_d_g: CuDevicePtr,
        sh_dt_u: u32,
        sh_d_u: CuDevicePtr,
        sh_dt_d: u32,
        sh_d_d: CuDevicePtr,
        sh_ff: usize,
    },
    MoeCpuFallback {
        layer_idx: usize,
        dt_router: u32,
        d_router: CuDevicePtr,
        d_exp_probs_b: CuDevicePtr,
        n_exp: usize,
        top_k: usize,
        norm_weights: bool,
        use_sigmoid: bool,
        exp_scale: f32,
        sh_dt_g: u32,
        sh_d_g: CuDevicePtr,
        sh_dt_u: u32,
        sh_d_u: CuDevicePtr,
        sh_dt_d: u32,
        sh_d_d: CuDevicePtr,
        sh_ff: usize,
    },
    MoeExpertCache {
        layer_idx: usize,
        dt_router: u32,
        d_router: CuDevicePtr,
        d_exp_probs_b: CuDevicePtr,
        dt_gu: u32,
        d_gate_pool: CuDevicePtr,
        d_up_pool: CuDevicePtr,
        dt_down: u32,
        d_down_pool: CuDevicePtr,
        gate_stride: usize,
        up_stride: usize,
        down_stride: usize,
        exp_ff: usize,
        n_exp: usize,
        top_k: usize,
        n_slots: usize,
        norm_weights: bool,
        use_sigmoid: bool,
        exp_scale: f32,
        sh_dt_g: u32,
        sh_d_g: CuDevicePtr,
        sh_dt_u: u32,
        sh_d_u: CuDevicePtr,
        sh_dt_d: u32,
        sh_d_d: CuDevicePtr,
        sh_ff: usize,
    },
}

/// Split Permanent Hot Bank + Dynamic 8-Class Exponential-Decay CRF-LRU Per-Expert VRAM Cache Layer.
pub struct ExpertCacheLayer {
    pub eid_to_slot: Vec<i32>,
    pub slot_to_eid: Vec<i32>,
    pub hits: Vec<u32>,
    pub slot_age: Vec<u64>,
    /// Slots `0..perm_slots` belong to the Permanent Hot Bank and are NEVER evicted once pinned.
    pub perm_slots: usize,
    /// Exponential-decay Combined Recency-Frequency score per expert (`crf * 2^(-dt/128) + 1`).
    pub crf: Vec<f32>,
    /// Last access step per expert.
    pub last_use: Vec<u64>,
    /// Cross-layer routing oracle eviction protection bonus per expert (`>= 0.0`).
    pub evict_bonus: Vec<f32>,
    /// Probationary Tier-1 miss hit counter (`admit_after = 2`).
    pub tier1_hits: Vec<u16>,
    /// Minimum probationary hits before a cold expert is admitted into the dynamic bank.
    pub admit_after: u16,
}

pub struct ExpertCacheState {
    pub layers: Vec<Option<ExpertCacheLayer>>,
    pub step: u64,
    pub total_hits: u64,
    pub total_misses: u64,
    pub total_promos: u64,
}

impl ExpertCacheState {
    pub fn new(n_layers: usize) -> Self {
        let mut layers = Vec::with_capacity(n_layers);
        layers.resize_with(n_layers, || None);
        Self { layers, step: 0, total_hits: 0, total_misses: 0, total_promos: 0 }
    }

    /// Initialize layer `l` with an automatic 25% Permanent Hot Bank / 75% Dynamic CRF-LRU split.
    pub fn init_layer(&mut self, l: usize, n_exp: usize, n_slots: usize) {
        let perm_slots = if n_slots >= 2 {
            (n_slots / 4).min(n_slots.saturating_sub(1))
        } else {
            0
        };
        self.init_layer_split(l, n_exp, perm_slots, n_slots);
    }

    /// Initialize layer `l` with explicit `0..perm_slots` Permanent Hot Bank and `perm_slots..n_slots` Dynamic 8-Class CRF-LRU Bank.
    pub fn init_layer_split(&mut self, l: usize, n_exp: usize, perm_slots: usize, n_slots: usize) {
        if l >= self.layers.len() || n_slots == 0 || n_slots > n_exp {
            return;
        }
        let perm = perm_slots.min(n_slots);
        let mut eid_to_slot = vec![-1i32; n_exp];
        let mut slot_to_eid = vec![-1i32; n_slots];
        for s in 0..n_slots {
            eid_to_slot[s] = s as i32;
            slot_to_eid[s] = s as i32;
        }
        self.layers[l] = Some(ExpertCacheLayer {
            eid_to_slot,
            slot_to_eid,
            hits: vec![0u32; n_exp],
            slot_age: vec![0u64; n_slots],
            perm_slots: perm,
            crf: vec![0.0f32; n_exp],
            last_use: vec![0u64; n_exp],
            evict_bonus: vec![0.0f32; n_exp],
            tier1_hits: vec![0u16; n_exp],
            admit_after: 2,
        });
    }

    /// Set a cross-layer routing oracle eviction protection bonus for expert `eid` on layer `l`.
    #[inline]
    pub fn set_evict_bonus(&mut self, l: usize, eid: usize, bonus: f32) {
        if let Some(Some(ly)) = self.layers.get_mut(l) {
            if eid < ly.evict_bonus.len() {
                ly.evict_bonus[eid] = if bonus.is_finite() && bonus > 0.0 { bonus } else { 0.0 };
            }
        }
    }

    /// Reset all eviction protection bonuses on layer `l` (zero-allocation).
    #[inline]
    pub fn clear_evict_bonuses(&mut self, l: usize) {
        if let Some(Some(ly)) = self.layers.get_mut(l) {
            ly.evict_bonus.fill(0.0);
        }
    }

    /// Pin expert `eid` into permanent slot `slot < perm_slots` (updating mappings cleanly).
    pub fn pin_permanent_slot(&mut self, l: usize, slot: usize, eid: usize) -> bool {
        let Some(Some(ly)) = self.layers.get_mut(l) else {
            return false;
        };
        if slot >= ly.perm_slots || eid >= ly.eid_to_slot.len() {
            return false;
        }
        let prev_slot = ly.eid_to_slot[eid];
        let old_eid = ly.slot_to_eid[slot];
        if prev_slot == slot as i32 {
            return true;
        }
        if prev_slot >= 0 {
            ly.slot_to_eid[prev_slot as usize] = -1;
        }
        if old_eid >= 0 {
            ly.eid_to_slot[old_eid as usize] = -1;
        }
        ly.eid_to_slot[eid] = slot as i32;
        ly.slot_to_eid[slot] = eid as i32;
        ly.tier1_hits[eid] = 0;
        true
    }

    /// Snapshot live cache hit/miss/promotion stats for this model's `ExpertCacheState`.
    #[inline]
    pub fn stats(&self) -> CudaMoeCacheStats {
        let tot = self.total_hits.saturating_add(self.total_misses);
        CudaMoeCacheStats {
            hits: self.total_hits,
            misses: self.total_misses,
            promos: self.total_promos,
            async_prefetches: 0,
            hit_rate: if tot > 0 { self.total_hits as f64 / tot as f64 } else { 0.0 },
        }
    }

    /// Partition `ids[..]` into VRAM-hit slots (`gpu_slots`) and RAM-miss eids (`cpu_eids`),
    /// update 8-class exponential-decay CRF scores + probationary Tier-1 hits, and optionally select
    /// 1 eligible miss to promote into the highest-`victim_score` dynamic slot (`perm_slots..n_slots`).
    pub fn partition_and_plan_promo(
        &mut self,
        l: usize,
        ids: &[u32],
        wts: &[f32],
        gpu_slots: &mut Vec<u32>,
        gpu_wts: &mut Vec<f32>,
        cpu_eids: &mut Vec<u32>,
        cpu_wts: &mut Vec<f32>,
        allow_promo: bool,
    ) -> Option<(usize, usize)> {
        let Some(Some(ly)) = self.layers.get_mut(l) else {
            cpu_eids.extend_from_slice(ids);
            cpu_wts.extend_from_slice(wts);
            return None;
        };
        self.step += 1;
        let cur_step = self.step;
        let n_exp = ly.eid_to_slot.len();
        let mut best_miss: Option<(usize, f32, u32)> = None;

        for (&eid_u, &w) in ids.iter().zip(wts.iter()) {
            let eid = eid_u as usize;
            if eid >= n_exp {
                continue;
            }
            let dt = cur_step.saturating_sub(ly.last_use[eid]) as f32;
            ly.crf[eid] = ly.crf[eid] * (-dt / 128.0f32).exp2() + 1.0;
            ly.last_use[eid] = cur_step;
            ly.hits[eid] = ly.hits[eid].saturating_add(1);
            let slot = ly.eid_to_slot[eid];
            if slot >= 0 {
                gpu_slots.push(slot as u32);
                gpu_wts.push(w);
                ly.slot_age[slot as usize] = cur_step;
                self.total_hits += 1;
            } else {
                cpu_eids.push(eid_u);
                cpu_wts.push(w);
                self.total_misses += 1;
                ly.tier1_hits[eid] = ly.tier1_hits[eid].saturating_add(1);
                if ly.tier1_hits[eid] >= ly.admit_after {
                    let c = ly.crf[eid];
                    let h = ly.hits[eid];
                    if best_miss.map_or(true, |(_, bc, bh)| c > bc || (c == bc && h > bh)) {
                        best_miss = Some((eid, c, h));
                    }
                }
            }
        }

        // Periodic legacy hit-counter aging so saturating u32 counters stay fresh
        if cur_step & 16383 == 0 {
            for h in &mut ly.hits {
                *h >>= 1;
            }
        }

        if !allow_promo || ly.perm_slots >= ly.slot_to_eid.len() {
            return None;
        }
        let (p_eid, _, _) = best_miss?;

        // Scan ONLY Dynamic Bank slots (`perm_slots..n_slots`): Permanent Hot Bank `0..perm_slots` is immune!
        // victim_score = (step - last_use) * 2^(-class) / (1.0 + evict_bonus),
        // where class = min(7, floor(log2(crf))) (8-class exponential-decay CRF-LRU).
        let mut best_victim: Option<(usize, f32)> = None;
        for s in ly.perm_slots..ly.slot_to_eid.len() {
            if ly.slot_age[s] == cur_step {
                continue;
            }
            let old_eid = ly.slot_to_eid[s];
            let score = if old_eid < 0 {
                f32::INFINITY
            } else {
                let oe = old_eid as usize;
                let age = cur_step.saturating_sub(ly.slot_age[s]).max(1) as f32;
                let idle_dt = cur_step.saturating_sub(ly.last_use[oe]) as f32;
                let crf_v = ly.crf[oe] * (-idle_dt / 128.0f32).exp2();
                let class: u32 = if crf_v <= 1.0 {
                    0
                } else {
                    (crf_v.log2().floor() as i32).clamp(0, 7) as u32
                };
                let bonus = ly.evict_bonus[oe].max(0.0);
                age * (-(class as f32)).exp2() / (1.0 + bonus)
            };
            if best_victim.map_or(true, |(_, bs)| score > bs) {
                best_victim = Some((s, score));
            }
        }
        let (v_slot, _) = best_victim?;
        Some((v_slot, p_eid))
    }

    /// Commit a planned MoE expert promotion ONLY after host->GPU DMA has succeeded.
    pub fn commit_promo(&mut self, l: usize, v_slot: usize, p_eid: usize) {
        let Some(Some(ly)) = self.layers.get_mut(l) else {
            return;
        };
        if v_slot < ly.perm_slots || v_slot >= ly.slot_to_eid.len() || p_eid >= ly.eid_to_slot.len() {
            return;
        }
        let prev_slot = ly.eid_to_slot[p_eid];
        if prev_slot >= 0 {
            if prev_slot as usize == v_slot {
                return;
            }
            ly.slot_to_eid[prev_slot as usize] = -1;
        }
        let old_eid = ly.slot_to_eid[v_slot];
        if old_eid >= 0 {
            ly.eid_to_slot[old_eid as usize] = -1;
        }
        ly.eid_to_slot[p_eid] = v_slot as i32;
        ly.slot_to_eid[v_slot] = p_eid as i32;
        ly.slot_age[v_slot] = self.step;
        ly.tier1_hits[p_eid] = 0;
        self.total_promos += 1;
    }
}

#[derive(Clone, Copy)]
pub struct CudaResLayer {
    pub d_n1: CuDevicePtr,
    pub d_qn: CuDevicePtr,
    pub d_kn: CuDevicePtr,
    pub attn: CudaResAttn,
    pub attn_uses_q4k: bool,
    pub dt_attn_gate: u32,
    pub d_attn_gate: CuDevicePtr,
    pub dt_wo: u32,
    pub d_wo: CuDevicePtr,
    pub d_post_attn_norm: CuDevicePtr,
    pub d_n2: CuDevicePtr,
    pub ffn: CudaResFfn,
    pub d_post_ffn_norm: CuDevicePtr,
    pub l_heads: usize,
    pub l_kv_heads: usize,
    pub l_hd: usize,
    pub l_rope_dim: usize,
    pub rstride: usize,
    pub d_cos_l: CuDevicePtr,
    pub d_sin_l: CuDevicePtr,
    pub attn_scale_l: f32,
    pub swa_window: usize,
    pub shared_kv_src: Option<usize>,
    pub d_vn: CuDevicePtr,
    pub post_norm_eps: f32,
    pub layer_out_scale: f32,
    pub dt_ple_inp: u32,
    pub d_ple_inp: CuDevicePtr,
    pub dt_ple_proj: u32,
    pub d_ple_proj: CuDevicePtr,
    pub d_ple_norm: CuDevicePtr,
    pub ple_dim: usize,
}

pub struct CudaResModel {
    pub dim: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub hd: usize,
    pub rope_dim: usize,
    pub rope_neox: bool,
    pub ctx: usize,
    pub gpu_kv_ctx: usize,
    pub gpu_moe_layers: usize,
    pub cpu_moe_layers: usize,
    pub cached_moe_layers: usize,
    pub cached_slots_per_layer: usize,
    pub expert_cache: Option<Mutex<ExpertCacheState>>,
    pub vocab: usize,
    pub eps: f32,
    pub act_kind: u32, // 0=SiLU, 1=GELU, 2=ReLU2
    pub max_ff: usize,
    pub max_exp_ff: usize,
    pub max_sh_ff: usize,
    pub max_top_k: usize,
    pub max_n_exp: usize,
    pub max_qd: usize,
    pub max_kvd: usize,
    pub ple_dim: usize,
    pub attn_softcap: f32,
    pub logit_scale: f32,
    pub logit_softcap: f32,
    pub d_cos: CuDevicePtr,
    pub d_sin: CuDevicePtr,
    pub d_out_norm: CuDevicePtr,
    pub dt_head: u32,
    pub d_head: CuDevicePtr,
    pub total_layers: usize,
    pub layers: Vec<CudaResLayer>,
    /// Owned auxiliary 1D vectors (norms, biases, cos/sin) freed on Drop.
    pub owned_aux: Vec<CuDevicePtr>,
    pub rt: Arc<CudaRuntime>,
}

impl Drop for CudaResModel {
    fn drop(&mut self) {
        if !self.owned_aux.is_empty() {
            self.rt.bind_ctx();
            let _sc = self.rt.scratch.lock().unwrap_or_else(|e| e.into_inner());
            self.rt.sync_all_streams();
            for ptr in self.owned_aux.drain(..) {
                self.rt.free_dev_ptr_bound(ptr);
            }
        }
    }
}

/// Storage format for GPU-resident KV cache (`F16` default for 100% legacy compatibility;
/// `NvFp4` for 4.5-bit `[hd/2 E2M1 | hd/16 E4M3fn]` = 3.55x smaller VRAM KV footprint!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaKvFormat {
    F16,
    NvFp4,
}

/// Per-Session 100% GPU-Resident KV Cache (FP16 or 4.5-bit NVFP4, homogeneous/heterogeneous layers,
/// and lazy 4096-token slab growth up to `max_ctx`!).
pub struct CudaKvCache {
    pub rt: Arc<CudaRuntime>,
    pub d_k: Vec<CuDevicePtr>,
    pub d_v: Vec<CuDevicePtr>,
    pub per_layer_kvd: Vec<usize>,
    pub ctx: usize,
    pub max_ctx: usize,
    pub slab_tokens: usize,
    pub format: CudaKvFormat,
    pub kv_heads: usize,
    pub hd: usize,
    pub layer_bytes: usize,
    pub total_bytes: usize,
}

impl CudaKvCache {
    const DEFAULT_SLAB_TOKENS: usize = 4096;

    #[inline]
    fn bytes_per_tok(format: CudaKvFormat, kvd: usize) -> usize {
        match format {
            CudaKvFormat::F16 => kvd.saturating_mul(2),
            CudaKvFormat::NvFp4 => (kvd.saturating_mul(9)) / 16,
        }
    }

    pub fn alloc(rt: Arc<CudaRuntime>, attn_mask: &[bool], ctx: usize, kv_heads: usize, hd: usize) -> Result<Self, String> {
        let kvd = kv_heads.saturating_mul(hd);
        let per_layer: Vec<usize> = attn_mask.iter().map(|&b| if b { kvd } else { 0 }).collect();
        Self::alloc_hetero(rt, &per_layer, ctx, kv_heads, hd)
    }

    pub fn alloc_hetero(
        rt: Arc<CudaRuntime>,
        per_layer_kvd: &[usize],
        ctx: usize,
        kv_heads: usize,
        hd: usize,
    ) -> Result<Self, String> {
        Self::alloc_with_format(rt, per_layer_kvd, ctx, ctx, CudaKvFormat::F16, kv_heads, hd)
    }

    /// Create a lazy-growing 4.5-bit NVFP4 GPU KV cache (`[hd/2 E2M1 | hd/16 E4M3fn]`, 3.55x smaller than FP16).
    /// Allocates an initial slab of `min(max_ctx, 4096)` tokens and grows lazily via `grow_to(needed_pos)` up to `max_ctx`!
    pub fn new_nvfp4(
        rt: Arc<CudaRuntime>,
        attn_mask: &[bool],
        max_ctx: usize,
        kv_heads: usize,
        hd: usize,
    ) -> Result<Self, String> {
        if hd == 0 || hd > 512 || hd % 16 != 0 || kv_heads == 0 || max_ctx == 0 {
            return Err("NVFP4 KV cache requires kv_heads > 0, max_ctx > 0, and hd in 16..=512 (multiple of 16)".to_string());
        }
        let kvd = kv_heads.saturating_mul(hd);
        let per_layer: Vec<usize> = attn_mask.iter().map(|&b| if b { kvd } else { 0 }).collect();
        let init_ctx = max_ctx.min(Self::DEFAULT_SLAB_TOKENS);
        Self::alloc_with_format(rt, &per_layer, init_ctx, max_ctx, CudaKvFormat::NvFp4, kv_heads, hd)
    }

    fn alloc_with_format(
        rt: Arc<CudaRuntime>,
        per_layer_kvd: &[usize],
        init_ctx: usize,
        max_ctx: usize,
        format: CudaKvFormat,
        kv_heads: usize,
        hd: usize,
    ) -> Result<Self, String> {
        let mut total_bytes = 0usize;
        let mut max_layer_bytes = 0usize;
        for &kvd in per_layer_kvd {
            let lb = init_ctx.saturating_mul(Self::bytes_per_tok(format, kvd));
            max_layer_bytes = max_layer_bytes.max(lb);
            total_bytes = total_bytes.saturating_add(lb.saturating_mul(2));
        }
        // Check physical VRAM safety headroom (>= 512 MB free after KV allocation!)
        let free_b = rt.free_vram_bytes();
        let commit_b = rt.avail_wddm_commit_bytes().unwrap_or(usize::MAX);
        if total_bytes.saturating_add(512 * 1_048_576) > free_b
            || total_bytes.saturating_add(384 * 1_048_576) > commit_b
        {
            return Err(format!(
                "GPU KV cache ({:.1} MB) exceeds safe free VRAM/commit ({:.1} MB)",
                total_bytes as f64 / 1_048_576.0,
                free_b.min(commit_b) as f64 / 1_048_576.0
            ));
        }
        let mut d_k = Vec::with_capacity(per_layer_kvd.len());
        let mut d_v = Vec::with_capacity(per_layer_kvd.len());
        {
            rt.bind_ctx();
            let mut sc = rt.scratch.lock().unwrap_or_else(|e| e.into_inner());
            let mut ok = true;
            for &kvd in per_layer_kvd {
                let lb = init_ctx.saturating_mul(Self::bytes_per_tok(format, kvd));
                if lb > 0 {
                    unsafe {
                        match rt.alloc_zeroed_async_nosync(lb) {
                            Ok(pk) => match rt.alloc_zeroed_async_nosync(lb) {
                                Ok(pv) => {
                                    d_k.push(pk);
                                    d_v.push(pv);
                                }
                                Err(_) => {
                                    rt.sync_stream();
                                    rt.free_dev_ptr_bound(pk);
                                    ok = false;
                                    break;
                                }
                            },
                            Err(_) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                } else {
                    d_k.push(0);
                    d_v.push(0);
                }
            }
            let sync_ok = unsafe { (rt.drv.cu_stream_synchronize)(rt.stream) == CUDA_SUCCESS };
            if !sc.h_up.is_null() {
                unsafe {
                    let _ = (rt.drv.cu_mem_free_host)(sc.h_up as *mut c_void);
                }
                sc.h_up = std::ptr::null_mut();
                sc.cap_h_up = 0;
            }
            if !ok || !sync_ok {
                for p in d_k.into_iter().chain(d_v.into_iter()) {
                    rt.free_dev_ptr_bound(p);
                }
                return Err("GPU KV cache OOM".to_string());
            }
        }
        Ok(Self {
            rt,
            d_k,
            d_v,
            per_layer_kvd: per_layer_kvd.to_vec(),
            ctx: init_ctx,
            max_ctx: max_ctx.max(init_ctx),
            slab_tokens: Self::DEFAULT_SLAB_TOKENS,
            format,
            kv_heads,
            hd,
            layer_bytes: max_layer_bytes,
            total_bytes,
        })
    }

    /// Lazily grow GPU KV buffers in `slab_tokens` (4096-token) slabs up to `max_ctx`,
    /// preserving all existing `[0..self.ctx)` GPU KV entries via device-to-device async copies.
    pub fn grow_to(&mut self, needed_pos: usize) -> Result<(), String> {
        if needed_pos <= self.ctx {
            return Ok(());
        }
        if needed_pos > self.max_ctx {
            return Err(format!(
                "GPU KV grow_to({}) exceeds max_ctx ({})",
                needed_pos, self.max_ctx
            ));
        }
        let slab = self.slab_tokens.max(1);
        let new_ctx = needed_pos
            .div_ceil(slab)
            .saturating_mul(slab)
            .min(self.max_ctx);
        let mut new_total = 0usize;
        let mut new_max_lb = 0usize;
        for &kvd in &self.per_layer_kvd {
            let lb = new_ctx.saturating_mul(Self::bytes_per_tok(self.format, kvd));
            new_max_lb = new_max_lb.max(lb);
            new_total = new_total.saturating_add(lb.saturating_mul(2));
        }
        let free_b = self.rt.free_vram_bytes();
        let commit_b = self.rt.avail_wddm_commit_bytes().unwrap_or(usize::MAX);
        if new_total.saturating_add(256 * 1_048_576) > free_b
            || new_total.saturating_add(384 * 1_048_576) > commit_b
        {
            return Err(format!(
                "GPU KV grow_to({}) requires {:.1} MB > safe free VRAM/commit ({:.1} MB)",
                new_ctx,
                new_total as f64 / 1_048_576.0,
                free_b.min(commit_b) as f64 / 1_048_576.0
            ));
        }
        let mut new_k = Vec::with_capacity(self.d_k.len());
        let mut new_v = Vec::with_capacity(self.d_v.len());
        self.rt.bind_ctx();
        let _sc = self.rt.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let mut ok = true;
        for (l, &kvd) in self.per_layer_kvd.iter().enumerate() {
            let bpt = Self::bytes_per_tok(self.format, kvd);
            let old_lb = self.ctx.saturating_mul(bpt);
            let new_lb = new_ctx.saturating_mul(bpt);
            if new_lb == 0 {
                new_k.push(0);
                new_v.push(0);
                continue;
            }
            unsafe {
                let mut pk: CuDevicePtr = 0;
                let mut pv: CuDevicePtr = 0;
                if (self.rt.drv.cu_mem_alloc_v2)(&mut pk, new_lb) != CUDA_SUCCESS
                    || (self.rt.drv.cu_mem_alloc_v2)(&mut pv, new_lb) != CUDA_SUCCESS
                {
                    if pk != 0 { let _ = (self.rt.drv.cu_mem_free_v2)(pk); }
                    if pv != 0 { let _ = (self.rt.drv.cu_mem_free_v2)(pv); }
                    ok = false;
                    break;
                }
                if (self.rt.drv.cu_memset_d8_async)(pk, 0, new_lb, self.rt.stream) != CUDA_SUCCESS
                    || (self.rt.drv.cu_memset_d8_async)(pv, 0, new_lb, self.rt.stream) != CUDA_SUCCESS
                {
                    let _ = (self.rt.drv.cu_stream_synchronize)(self.rt.stream);
                    let _ = (self.rt.drv.cu_mem_free_v2)(pk);
                    let _ = (self.rt.drv.cu_mem_free_v2)(pv);
                    ok = false;
                    break;
                }
                if old_lb > 0 && self.d_k[l] != 0 && self.d_v[l] != 0 {
                    if (self.rt.drv.cu_memcpy_dtod_async_v2)(pk, self.d_k[l], old_lb, self.rt.stream) != CUDA_SUCCESS
                        || (self.rt.drv.cu_memcpy_dtod_async_v2)(pv, self.d_v[l], old_lb, self.rt.stream) != CUDA_SUCCESS
                    {
                        let _ = (self.rt.drv.cu_stream_synchronize)(self.rt.stream);
                        let _ = (self.rt.drv.cu_mem_free_v2)(pk);
                        let _ = (self.rt.drv.cu_mem_free_v2)(pv);
                        ok = false;
                        break;
                    }
                }
                new_k.push(pk);
                new_v.push(pv);
            }
        }
        let sync_ok = unsafe { (self.rt.drv.cu_stream_synchronize)(self.rt.stream) == CUDA_SUCCESS };
        if !ok || !sync_ok {
            for p in new_k.into_iter().chain(new_v.into_iter()) {
                self.rt.free_dev_ptr_bound(p);
            }
            return Err("GPU KV grow_to allocation/copy failed".to_string());
        }
        let old_k = std::mem::replace(&mut self.d_k, new_k);
        let old_v = std::mem::replace(&mut self.d_v, new_v);
        for p in old_k.into_iter().chain(old_v.into_iter()) {
            self.rt.free_dev_ptr_bound(p);
        }
        self.ctx = new_ctx;
        self.layer_bytes = new_max_lb;
        self.total_bytes = new_total;
        Ok(())
    }

    /// Quantize & write one token's FP32 `(k_f32, v_f32)` into this 4.5-bit NVFP4 GPU KV cache at `pos`
    /// (automatically invoking `grow_to(pos + 1)` if needed!).
    pub fn write_kv_nvfp4(
        &mut self,
        layer: usize,
        pos: usize,
        k_f32: &[f32],
        v_f32: &[f32],
    ) -> Result<(), String> {
        if self.format != CudaKvFormat::NvFp4 {
            return Err("write_kv_nvfp4 called on non-NVFP4 CudaKvCache".to_string());
        }
        if layer >= self.d_k.len() {
            return Err("layer index out of bounds".to_string());
        }
        let kvd = self.kv_heads * self.hd;
        if k_f32.len() < kvd || v_f32.len() < kvd {
            return Err("k_f32 or v_f32 shorter than kv_heads * hd".to_string());
        }
        self.grow_to(pos.saturating_add(1))?;
        let (d_kc, d_vc) = self.layer_ptrs(layer);
        if d_kc == 0 || d_vc == 0 {
            return Err("inactive KV layer".to_string());
        }
        let bytes = kvd * 4;
        self.rt.bind_ctx();
        let mut sc_guard = self.rt.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sc = &mut *sc_guard;
        let d_k_in = self.rt.ensure_buf(&mut sc.d_rk, &mut sc.cap_rk, bytes)?;
        let d_v_in = self.rt.ensure_buf(&mut sc.d_rv, &mut sc.cap_rv, bytes)?;
        let gx = (self.kv_heads * (self.hd / 16)) as u32;
        unsafe {
            if (self.rt.drv.cu_memcpy_htod_async_v2)(d_k_in, k_f32.as_ptr() as *const c_void, bytes, self.rt.stream) != CUDA_SUCCESS
                || (self.rt.drv.cu_memcpy_htod_async_v2)(d_v_in, v_f32.as_ptr() as *const c_void, bytes, self.rt.stream) != CUDA_SUCCESS
            {
                self.rt.sync_stream();
                return Err("write_kv_nvfp4 HtoD failed".to_string());
            }
            let mut p0 = d_k_in;
            let mut p1 = d_v_in;
            let mut p2 = d_kc;
            let mut p3 = d_vc;
            let mut p4 = pos as u32;
            let mut p5 = self.kv_heads as u32;
            let mut p6 = self.hd as u32;
            let mut args: [*mut c_void; 7] = [
                &mut p0 as *mut u64 as *mut c_void,
                &mut p1 as *mut u64 as *mut c_void,
                &mut p2 as *mut u64 as *mut c_void,
                &mut p3 as *mut u64 as *mut c_void,
                &mut p4 as *mut u32 as *mut c_void,
                &mut p5 as *mut u32 as *mut c_void,
                &mut p6 as *mut u32 as *mut c_void,
            ];
            let launch_ok = (self.rt.drv.cu_launch_kernel)(
                self.rt.fn_kv_write_nvfp4,
                gx,
                1,
                1,
                32,
                1,
                1,
                0,
                self.rt.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            ) == CUDA_SUCCESS;
            let sync_ok = (self.rt.drv.cu_stream_synchronize)(self.rt.stream) == CUDA_SUCCESS;
            if launch_ok && sync_ok { Ok(()) } else { Err("kv_write_nvfp4 launch/sync failed".to_string()) }
        }
    }

    /// Execute 4-Warp Online-Softmax Flash-Decoding GQA directly on this 4.5-bit NVFP4 GPU KV cache!
    #[allow(clippy::too_many_arguments)]
    pub fn flash_gqa_decode_nvfp4(
        &self,
        layer: usize,
        q_f32: &[f32],
        n_heads: usize,
        n_pos: usize,
        scale: f32,
        t_start: usize,
        softcap: f32,
        out_f32: &mut [f32],
    ) -> Result<(), String> {
        if self.format != CudaKvFormat::NvFp4 {
            return Err("flash_gqa_decode_nvfp4 called on non-NVFP4 CudaKvCache".to_string());
        }
        if layer >= self.d_k.len() || n_pos == 0 || n_pos > self.ctx || t_start >= n_pos {
            return Err("invalid layer/n_pos/t_start".to_string());
        }
        if n_heads == 0 || n_heads % self.kv_heads != 0 {
            return Err("n_heads must be a positive multiple of kv_heads".to_string());
        }
        let qd = n_heads * self.hd;
        if q_f32.len() < qd || out_f32.len() < qd {
            return Err("q_f32 or out_f32 shorter than n_heads * hd".to_string());
        }
        let (d_kc, d_vc) = self.layer_ptrs(layer);
        if d_kc == 0 || d_vc == 0 {
            return Err("inactive KV layer".to_string());
        }
        let q_bytes = qd * 4;
        self.rt.bind_ctx();
        let mut sc_guard = self.rt.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sc = &mut *sc_guard;
        let d_q = self.rt.ensure_buf(&mut sc.d_rq, &mut sc.cap_rq, q_bytes)?;
        let d_out = self.rt.ensure_buf(&mut sc.d_ratt, &mut sc.cap_ratt, q_bytes)?;
        unsafe {
            if (self.rt.drv.cu_memcpy_htod_async_v2)(d_q, q_f32.as_ptr() as *const c_void, q_bytes, self.rt.stream) != CUDA_SUCCESS {
                self.rt.sync_stream();
                return Err("flash_gqa_decode_nvfp4 HtoD failed".to_string());
            }
            let mut g0 = d_q;
            let mut g1 = d_kc;
            let mut g2 = d_vc;
            let mut g3 = d_out;
            let mut g4 = 0u64;
            let mut g5 = n_heads as u32;
            let mut g6 = self.kv_heads as u32;
            let mut g7 = self.hd as u32;
            let mut g8 = n_pos as u32;
            let mut g9 = scale;
            let mut g10 = t_start as u32;
            let mut g11 = softcap;
            let mut args: [*mut c_void; 12] = [
                &mut g0 as *mut u64 as *mut c_void,
                &mut g1 as *mut u64 as *mut c_void,
                &mut g2 as *mut u64 as *mut c_void,
                &mut g3 as *mut u64 as *mut c_void,
                &mut g4 as *mut u64 as *mut c_void,
                &mut g5 as *mut u32 as *mut c_void,
                &mut g6 as *mut u32 as *mut c_void,
                &mut g7 as *mut u32 as *mut c_void,
                &mut g8 as *mut u32 as *mut c_void,
                &mut g9 as *mut f32 as *mut c_void,
                &mut g10 as *mut u32 as *mut c_void,
                &mut g11 as *mut f32 as *mut c_void,
            ];
            let work_ok = (self.rt.drv.cu_launch_kernel)(
                self.rt.fn_flash_gqa_nvfp4,
                n_heads as u32,
                1,
                1,
                128,
                1,
                1,
                0,
                self.rt.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            ) == CUDA_SUCCESS
                && (self.rt.drv.cu_memcpy_dtoh_async_v2)(out_f32.as_mut_ptr() as *mut c_void, d_out, q_bytes, self.rt.stream) == CUDA_SUCCESS;
            let sync_ok = (self.rt.drv.cu_stream_synchronize)(self.rt.stream) == CUDA_SUCCESS;
            if work_ok && sync_ok { Ok(()) } else { Err("flash_gqa_decode_nvfp4 launch/sync failed".to_string()) }
        }
    }

    #[inline]
    pub fn layer_ptrs(&self, l: usize) -> (CuDevicePtr, CuDevicePtr) {
        (self.d_k[l], self.d_v[l])
    }

    #[inline]
    pub fn layer_kvd(&self, l: usize) -> usize {
        self.per_layer_kvd.get(l).copied().unwrap_or(self.kv_heads * self.hd)
    }

    /// Batched single-sync export of ALL active GPU FP16 KV layers `[0..pos)` (1 cuStreamSynchronize total!).
    pub fn export_all_f16(&self, pos: usize) -> Option<Vec<Option<(Vec<u16>, Vec<u16>)>>> {
        if self.format != CudaKvFormat::F16 {
            return None;
        }
        let n_pos = pos.min(self.ctx);
        let n_layers = self.d_k.len();
        let mut out: Vec<Option<(Vec<u16>, Vec<u16>)>> = Vec::with_capacity(n_layers);
        if n_pos == 0 {
            out.resize_with(n_layers, || None);
            return Some(out);
        }
        self.rt.bind_ctx();
        let _sc = self.rt.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let mut ok = true;
        for l in 0..n_layers {
            let (pk, pv) = (self.d_k[l], self.d_v[l]);
            let kvd_l = self.layer_kvd(l);
            if pk == 0 || pv == 0 || kvd_l == 0 {
                out.push(None);
                continue;
            }
            let n_u16 = n_pos * kvd_l;
            let bytes = n_u16 * 2;
            let mut k = vec![0u16; n_u16];
            let mut v = vec![0u16; n_u16];
            unsafe {
                if ok {
                    ok = (self.rt.drv.cu_memcpy_dtoh_async_v2)(k.as_mut_ptr() as *mut c_void, pk, bytes, self.rt.stream) == CUDA_SUCCESS
                        && (self.rt.drv.cu_memcpy_dtoh_async_v2)(v.as_mut_ptr() as *mut c_void, pv, bytes, self.rt.stream) == CUDA_SUCCESS;
                }
            }
            out.push(Some((k, v)));
        }
        let sync_ok = unsafe { (self.rt.drv.cu_stream_synchronize)(self.rt.stream) == CUDA_SUCCESS };
        if ok && sync_ok { Some(out) } else { None }
    }

    /// Batched single-sync import of ALL active GPU FP16 KV layers `[0..pos)` (1 cuStreamSynchronize total!).
    pub fn import_all_f16(&self, layers: &[Option<(Vec<u16>, Vec<u16>)>]) -> bool {
        if self.format != CudaKvFormat::F16 || layers.len() != self.d_k.len() {
            return false;
        }
        self.rt.bind_ctx();
        let _sc = self.rt.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let mut ok = true;
        for (l, item) in layers.iter().enumerate() {
            let (pk, pv) = (self.d_k[l], self.d_v[l]);
            let Some((ref k, ref v)) = item else { continue; };
            let cap_b = self.ctx.saturating_mul(self.layer_kvd(l)).saturating_mul(2);
            if pk == 0 || pv == 0 || k.len() != v.len() || k.len() * 2 > cap_b {
                ok = false;
                break;
            }
            if k.is_empty() {
                continue;
            }
            unsafe {
                ok = (self.rt.drv.cu_memcpy_htod_async_v2)(pk, k.as_ptr() as *const c_void, k.len() * 2, self.rt.stream) == CUDA_SUCCESS
                    && (self.rt.drv.cu_memcpy_htod_async_v2)(pv, v.as_ptr() as *const c_void, v.len() * 2, self.rt.stream) == CUDA_SUCCESS;
            }
            if !ok {
                break;
            }
        }
        let sync_ok = unsafe { (self.rt.drv.cu_stream_synchronize)(self.rt.stream) == CUDA_SUCCESS };
        ok && sync_ok
    }

    /// Export active `[0..pos)` GPU FP16 KV slices to CPU `f16` (u16) buffers (for NVMe spill / Prefix-Fork!).
    #[allow(dead_code)]
    pub fn export_layer_f16(&self, l: usize, pos: usize) -> Option<(Vec<u16>, Vec<u16>)> {
        if self.format != CudaKvFormat::F16 {
            return None;
        }
        let (pk, pv) = self.layer_ptrs(l);
        let kvd_l = self.layer_kvd(l);
        if pk == 0 || pv == 0 || pos == 0 || kvd_l == 0 {
            return None;
        }
        let n_u16 = pos.min(self.ctx) * kvd_l;
        let mut k = vec![0u16; n_u16];
        let mut v = vec![0u16; n_u16];
        let kb = unsafe { std::slice::from_raw_parts_mut(k.as_mut_ptr() as *mut u8, n_u16 * 2) };
        let vb = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n_u16 * 2) };
        if self.rt.copy_dtoh_bytes(pk, kb) && self.rt.copy_dtoh_bytes(pv, vb) {
            Some((k, v))
        } else {
            None
        }
    }

    /// Import `[0..pos)` `f16` (u16) slices into GPU KV cache (restoring from CPU/NVMe!).
    #[allow(dead_code)]
    pub fn import_layer_f16(&self, l: usize, k: &[u16], v: &[u16]) -> bool {
        if self.format != CudaKvFormat::F16 {
            return false;
        }
        let (pk, pv) = self.layer_ptrs(l);
        let cap_b = self.ctx.saturating_mul(self.layer_kvd(l)).saturating_mul(2);
        if pk == 0 || pv == 0 || k.len() != v.len() || k.len() * 2 > cap_b {
            return false;
        }
        let kb = unsafe { std::slice::from_raw_parts(k.as_ptr() as *const u8, k.len() * 2) };
        let vb = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) };
        self.rt.copy_htod_bytes(pk, kb) && self.rt.copy_htod_bytes(pv, vb)
    }
}

impl Drop for CudaKvCache {
    fn drop(&mut self) {
        self.rt.bind_ctx();
        let _sc = self.rt.scratch.lock().unwrap_or_else(|e| e.into_inner());
        self.rt.sync_stream();
        for ptr in self.d_k.drain(..).chain(self.d_v.drain(..)) {
            self.rt.free_dev_ptr_bound(ptr);
        }
    }
}

/// Query available Windows System Commit Charge (`ullAvailPageFile`) in bytes.
/// On Windows WDDM, every `cuMemAlloc_v2` VRAM allocation also reserves 1:1 Windows commit charge;
/// bounding `CudaModelCache` and `CudaKvCache` by `host_avail_commit_bytes()` prevents WDDM from
/// exhausting host commit down to 0 bytes when background processes hold heavy pagefile commit.
#[inline]
pub fn host_avail_commit_bytes() -> Option<usize> {
    #[cfg(windows)]
    unsafe {
        #[repr(C)]
        #[derive(Default)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buf: *mut MemoryStatusEx) -> i32;
        }
        let mut ms = MemoryStatusEx::default();
        ms.dw_length = std::mem::size_of::<MemoryStatusEx>() as u32;
        if GlobalMemoryStatusEx(&mut ms) != 0 && ms.ull_total_page_file > 0 {
            return Some(usize::try_from(ms.ull_avail_page_file).unwrap_or(usize::MAX));
        }
        None
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Secondary GPU shard inside a Multi-GPU `CudaModelCache` (e.g. GPUs 1..7 on an 8x H200 / B200 1TB+ server).
pub struct CudaPeerShard {
    pub rt: Arc<CudaRuntime>,
    pub map: HashMap<u64, CuDevicePtr>,
    pub used_bytes: usize,
    pub budget_bytes: usize,
}

impl CudaPeerShard {
    pub fn new(rt: Arc<CudaRuntime>, reserve_mb: usize) -> Self {
        let budget = CudaModelCache::compute_device_budget(&rt, reserve_mb);
        Self {
            rt,
            map: HashMap::new(),
            used_bytes: 0,
            budget_bytes: budget,
        }
    }

    pub fn try_pin_key(&mut self, key: u64, bytes: &[u8]) -> bool {
        if self.map.contains_key(&key) {
            return true;
        }
        if bytes.is_empty() || self.used_bytes.saturating_add(bytes.len()) > self.budget_bytes {
            return false;
        }
        if let Some(avail_commit) = self.rt.avail_wddm_commit_bytes() {
            if bytes.len().saturating_add(768 * 1_048_576) > avail_commit {
                return false;
            }
        }
        match self.rt.upload_bytes_async(bytes) {
            Ok(ptr) => {
                self.map.insert(key, ptr);
                self.used_bytes += bytes.len();
                true
            }
            Err(_) => false,
        }
    }

    pub fn unpin_key(&mut self, key: u64, bytes_len: usize) {
        if let Some(ptr) = self.map.remove(&key) {
            self.rt.free_dev_ptr(ptr);
            self.used_bytes = self.used_bytes.saturating_sub(bytes_len);
        }
    }
}

impl Drop for CudaPeerShard {
    fn drop(&mut self) {
        if !self.map.is_empty() {
            self.rt.bind_ctx();
            let _sc = self.rt.scratch.lock().unwrap_or_else(|e| e.into_inner());
            self.rt.sync_all_streams();
            for (_, ptr) in self.map.drain() {
                self.rt.free_dev_ptr_bound(ptr);
            }
        }
    }
}

/// Per-Model VRAM Cache keyed by shard-aware 64-bit `(shard << 48) | off`, with Multi-GPU 1TB+ peer sharding,
/// TCC/WDDM-aware VRAM-budget governance, and deterministic Drop cleanup!
pub struct CudaModelCache {
    pub rt: Arc<CudaRuntime>,
    pub map: HashMap<u64, CuDevicePtr>,
    pub extra_ptrs: Vec<CuDevicePtr>,
    pub used_bytes: usize,
    pub budget_bytes: usize,
    pub peers: Vec<CudaPeerShard>,
    pub resident: Option<CudaResModel>,
}

impl CudaModelCache {
    #[inline]
    pub const fn make_key(shard: u16, off: usize) -> u64 {
        ((shard as u64) << 48) | ((off as u64) & 0x0000_FFFF_FFFF_FFFF)
    }

    pub fn compute_device_budget(rt: &Arc<CudaRuntime>, reserve_mb: usize) -> usize {
        let free_b = rt.free_vram_bytes();
        // On consumer Windows WDDM (`!is_tcc_driver`), leave >= 1280 MB physical VRAM headroom (& <= 88% free VRAM)
        // and respect `ullAvailPageFile` so WDDM never spills into PCIe Shared System Memory or exhausts commit.
        // On data-center Windows TCC (`is_tcc_driver == true`: H100/H200/B200/A100/RTX PRO 6000) and Linux,
        // unlock 100% of dedicated VRAM (minus 512 MB driver/workspace reserve) up to 1 TB+ per GPU!
        #[cfg(windows)]
        let is_wddm = !rt.info.is_tcc_driver;
        #[cfg(not(windows))]
        let is_wddm = false;

        let eff_reserve_mb = if is_wddm {
            reserve_mb.max(1280)
        } else {
            reserve_mb.max(512)
        };
        let reserve_b = eff_reserve_mb.saturating_mul(1_048_576);
        let cap_pct = if is_wddm {
            free_b.saturating_mul(88) / 100
        } else {
            free_b
        };
        let mut budget = free_b.saturating_sub(reserve_b).min(cap_pct);
        if let Some(avail_commit) = rt.avail_wddm_commit_bytes() {
            budget = budget.min(avail_commit.saturating_sub(1024 * 1_048_576));
        }
        budget
    }

    pub fn new(rt: Arc<CudaRuntime>, reserve_mb: usize) -> Self {
        let budget = Self::compute_device_budget(&rt, reserve_mb);
        let mut peers = Vec::new();
        for peer_rt in get_cuda_cluster() {
            if peer_rt.info.device_ordinal != rt.info.device_ordinal {
                let ps = CudaPeerShard::new(Arc::clone(peer_rt), reserve_mb);
                if ps.budget_bytes >= (128 << 20) {
                    peers.push(ps);
                }
            }
        }
        rt.bind_ctx();
        Self {
            rt,
            map: HashMap::new(),
            extra_ptrs: Vec::new(),
            used_bytes: 0,
            budget_bytes: budget,
            peers,
            resident: None,
        }
    }

    #[inline]
    pub fn total_used_bytes(&self) -> usize {
        self.used_bytes
            .saturating_add(self.peers.iter().map(|p| p.used_bytes).sum::<usize>())
    }

    #[inline]
    pub fn total_budget_bytes(&self) -> usize {
        self.budget_bytes
            .saturating_add(self.peers.iter().map(|p| p.budget_bytes).sum::<usize>())
    }

    #[inline]
    pub fn total_pinned_tensors(&self) -> usize {
        self.map.len() + self.peers.iter().map(|p| p.map.len()).sum::<usize>()
    }

    #[inline]
    pub fn active_gpu_count(&self) -> usize {
        1 + self.peers.iter().filter(|p| !p.map.is_empty()).count()
    }

    pub fn flush_all_uploads(&self) {
        self.rt.flush_uploads();
        for p in &self.peers {
            if !p.map.is_empty() {
                p.rt.flush_uploads();
            }
        }
        self.rt.bind_ctx();
    }

    pub fn try_alloc_pool(&mut self, bytes: &[u8]) -> Option<CuDevicePtr> {
        if bytes.is_empty() || self.used_bytes.saturating_add(bytes.len()) > self.budget_bytes {
            return None;
        }
        if let Some(avail_commit) = self.rt.avail_wddm_commit_bytes() {
            if bytes.len().saturating_add(768 * 1_048_576) > avail_commit {
                return None;
            }
        }
        match self.rt.upload_bytes_async(bytes) {
            Ok(ptr) => {
                self.extra_ptrs.push(ptr);
                self.used_bytes += bytes.len();
                Some(ptr)
            }
            Err(_) => None,
        }
    }

    pub fn try_pin_key(&mut self, key: u64, bytes: &[u8]) -> bool {
        if self.map.contains_key(&key) {
            return true;
        }
        if bytes.is_empty() || self.used_bytes.saturating_add(bytes.len()) > self.budget_bytes {
            return false;
        }
        if let Some(avail_commit) = self.rt.avail_wddm_commit_bytes() {
            if bytes.len().saturating_add(768 * 1_048_576) > avail_commit {
                return false;
            }
        }
        match self.rt.upload_bytes_async(bytes) {
            Ok(ptr) => {
                self.map.insert(key, ptr);
                self.used_bytes += bytes.len();
                true
            }
            Err(_) => false,
        }
    }

    /// Pin a group of co-located tensors (e.g. a layer's attention+FFN or MoE `gate_exps + up_exps + down_exps`)
    /// onto ONE secondary peer GPU (`GPU 1 .. GPU K-1`) transactionally so fused multi-matrix / MoE burst kernels
    /// execute 100% inside that peer GPU's VRAM across 1 TB+ Multi-GPU servers!
    pub fn try_pin_group_on_peer(&mut self, items: &[(u64, &[u8])]) -> bool {
        if items.is_empty() || self.peers.is_empty() {
            return false;
        }
        for peer in &mut self.peers {
            let mut need_b = 0usize;
            let mut seen = Vec::with_capacity(items.len());
            for &(k, b) in items {
                if !peer.map.contains_key(&k) && !seen.contains(&k) {
                    seen.push(k);
                    need_b = need_b.saturating_add(b.len());
                }
            }
            if peer.used_bytes.saturating_add(need_b) > peer.budget_bytes {
                continue;
            }
            let mut newly_pinned: Vec<(u64, usize)> = Vec::with_capacity(items.len());
            let mut all_ok = true;
            for &(k, b) in items {
                if peer.map.contains_key(&k) {
                    continue;
                }
                if peer.try_pin_key(k, b) {
                    newly_pinned.push((k, b.len()));
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                self.rt.bind_ctx();
                return true;
            }
            for (k, nb) in newly_pinned {
                peer.unpin_key(k, nb);
            }
        }
        self.rt.bind_ctx();
        false
    }

    pub fn unpin_key(&mut self, key: u64, bytes_len: usize) {
        if let Some(ptr) = self.map.remove(&key) {
            self.rt.free_dev_ptr(ptr);
            self.used_bytes = self.used_bytes.saturating_sub(bytes_len);
            return;
        }
        for p in &mut self.peers {
            if p.map.contains_key(&key) {
                p.unpin_key(key, bytes_len);
                self.rt.bind_ctx();
                return;
            }
        }
    }

    /// Primary-GPU-only lookup (strictly returns pointers inside `self.rt` for `CudaResModel`).
    #[inline]
    pub fn get_key(&self, key: u64) -> Option<CuDevicePtr> {
        self.map.get(&key).copied()
    }

    /// Cluster-wide lookup returning `(owning_runtime, device_ptr)` across `GPU 0 .. GPU K-1`.
    #[inline]
    pub fn get_key_rt(&self, key: u64) -> Option<(&Arc<CudaRuntime>, CuDevicePtr)> {
        if let Some(&ptr) = self.map.get(&key) {
            return Some((&self.rt, ptr));
        }
        for p in &self.peers {
            if let Some(&ptr) = p.map.get(&key) {
                return Some((&p.rt, ptr));
            }
        }
        None
    }

    #[inline]
    pub fn has_key_any(&self, key: u64) -> bool {
        self.map.contains_key(&key) || self.peers.iter().any(|p| p.map.contains_key(&key))
    }

    /// Lookup 2 tensors guaranteed to reside on the SAME GPU (`GPU 0` or a single peer `GPU j`).
    #[inline]
    pub fn get_pair_rt(&self, k1: u64, k2: u64) -> Option<(&Arc<CudaRuntime>, CuDevicePtr, CuDevicePtr)> {
        if let (Some(&p1), Some(&p2)) = (self.map.get(&k1), self.map.get(&k2)) {
            return Some((&self.rt, p1, p2));
        }
        for p in &self.peers {
            if let (Some(&p1), Some(&p2)) = (p.map.get(&k1), p.map.get(&k2)) {
                return Some((&p.rt, p1, p2));
            }
        }
        None
    }

    /// Lookup 3 tensors guaranteed to reside on the SAME GPU (`GPU 0` or a single peer `GPU j`).
    #[inline]
    pub fn get_triple_rt(
        &self,
        k1: u64,
        k2: u64,
        k3: u64,
    ) -> Option<(&Arc<CudaRuntime>, CuDevicePtr, CuDevicePtr, CuDevicePtr)> {
        if let (Some(&p1), Some(&p2), Some(&p3)) = (self.map.get(&k1), self.map.get(&k2), self.map.get(&k3)) {
            return Some((&self.rt, p1, p2, p3));
        }
        for p in &self.peers {
            if let (Some(&p1), Some(&p2), Some(&p3)) = (p.map.get(&k1), p.map.get(&k2), p.map.get(&k3)) {
                return Some((&p.rt, p1, p2, p3));
            }
        }
        None
    }

    #[inline]
    pub fn try_pin(&mut self, off: usize, bytes: &[u8]) -> bool {
        self.try_pin_key(Self::make_key(0, off), bytes)
    }

    #[inline]
    pub fn unpin(&mut self, off: usize, bytes_len: usize) {
        self.unpin_key(Self::make_key(0, off), bytes_len);
    }

    #[inline]
    pub fn get(&self, off: usize) -> Option<CuDevicePtr> {
        self.get_key(Self::make_key(0, off))
    }
}

impl Drop for CudaModelCache {
    fn drop(&mut self) {
        if !self.map.is_empty() || !self.extra_ptrs.is_empty() {
            self.rt.bind_ctx();
            let _sc = self.rt.scratch.lock().unwrap_or_else(|e| e.into_inner());
            self.rt.sync_all_streams();
            for (_, ptr) in self.map.drain() {
                self.rt.free_dev_ptr_bound(ptr);
            }
            for ptr in self.extra_ptrs.drain(..) {
                self.rt.free_dev_ptr_bound(ptr);
            }
        }
    }
}

/// Live NVIDIA CUDA PTX GPU Micro-Benchmark (`--bench-cuda`) across F32, Q4_0, Q4_K, Q5_K, Q6_K, and M=8 Prefill!
pub fn run_cuda_bench_report(rows: usize, cols: usize, iters: usize) -> String {
    let rt = match get_cuda_result() {
        Ok(r) => r,
        Err(e) => return format!("[CUDA] Unavailable: {}", e),
    };
    let r = (rows / 256).max(1) * 256;
    let c = (cols / 256).max(1) * 256;
    let it = iters.clamp(4, 64);

    let x: Vec<f32> = (0..c).map(|i| ((i as f32) * 0.031).sin() * 0.4).collect();
    let x8: Vec<f32> = (0..8 * c).map(|i| ((i as f32) * 0.017).cos() * 0.4).collect();
    let mut y = vec![0.0f32; r];

    let mut lines = Vec::new();
    lines.push(format!(
        "=== Zero-Crate Pure-Rust CUDA PTX GPU Benchmark ({} SM {}.{} {}SM | {} MB free | {}x{} x{}) ===",
        rt.info.name, rt.info.sm_major, rt.info.sm_minor, rt.info.mp_count, rt.info.vram_free_mb, r, c, it
    ));

    for (name, dtype) in [
        ("F32  ", 0u32),
        ("Q4_0 ", 2u32),
        ("Q8_0 ", 8u32),
        ("Q4_K ", 12u32),
        ("Q5_K ", 13u32),
        ("Q6_K ", 14u32),
    ] {
        let Some(rb) = crate::simd_q8::row_byte_size(dtype, c) else { continue };
        let raw: Vec<u8> = (0..r * rb).map(|i| ((i * 37 + 13) & 0xff) as u8).collect();
        let Ok(d_w) = rt.upload_bytes(&raw) else { continue };
        let _ = rt.matmul_resident(dtype, d_w, &x, 1, r, c, &mut y); // warm
        // Steady-state pure GPU kernel stream throughput (back-to-back launches, 1 stream sync)
        let func = rt.kernel_for_dtype(dtype).unwrap();
        let ms = {
            rt.bind_ctx();
            let mut sc_g = rt.scratch.lock().unwrap_or_else(|e| e.into_inner());
            let sc = &mut *sc_g;
            let d_x = rt.ensure_buf(&mut sc.d_x, &mut sc.cap_x, c * 4).unwrap();
            let d_y = rt.ensure_buf(&mut sc.d_y, &mut sc.cap_y, r * 4).unwrap();
            unsafe {
                let _ = (rt.drv.cu_memcpy_htod_async_v2)(d_x, x.as_ptr() as *const c_void, c * 4, rt.stream);
                let _ = rt.launch_gemv_raw(func, d_w, d_x, d_y, r as u32, c as u32, 1);
                let _ = (rt.drv.cu_stream_synchronize)(rt.stream);
                let t0 = Instant::now();
                for _ in 0..it {
                    let _ = rt.launch_gemv_raw(func, d_w, d_x, d_y, r as u32, c as u32, 1);
                }
                let _ = (rt.drv.cu_stream_synchronize)(rt.stream);
                t0.elapsed().as_secs_f64() * 1000.0
            }
        };
        let flops = 2.0 * (r as f64) * (c as f64) * (it as f64);
        let bytes = ((r * rb) as f64) * (it as f64);
        let sec = (ms / 1000.0).max(1e-6);
        lines.push(format!(
            "  {} M=1  : {:6.2} ms | {:7.1} GFLOP/s | {:6.1} GB/s  (CUDA PTX GPU steady-state)",
            name,
            ms,
            flops / sec / 1e9,
            bytes / sec / 1e9
        ));
        if dtype == 12 {
            let ms8 = {
                rt.bind_ctx();
                let mut sc_g = rt.scratch.lock().unwrap_or_else(|e| e.into_inner());
                let sc = &mut *sc_g;
                let d_x = rt.ensure_buf(&mut sc.d_x, &mut sc.cap_x, 8 * c * 4).unwrap();
                let d_y = rt.ensure_buf(&mut sc.d_y, &mut sc.cap_y, 8 * r * 4).unwrap();
                unsafe {
                    let _ = (rt.drv.cu_memcpy_htod_async_v2)(d_x, x8.as_ptr() as *const c_void, 8 * c * 4, rt.stream);
                    let _ = rt.launch_gemv_raw(func, d_w, d_x, d_y, r as u32, c as u32, 8);
                    let _ = (rt.drv.cu_stream_synchronize)(rt.stream);
                    let tb = Instant::now();
                    for _ in 0..it {
                        let _ = rt.launch_gemv_raw(func, d_w, d_x, d_y, r as u32, c as u32, 8);
                    }
                    let _ = (rt.drv.cu_stream_synchronize)(rt.stream);
                    tb.elapsed().as_secs_f64() * 1000.0
                }
            };
            let sec8 = (ms8 / 1000.0).max(1e-6);
            lines.push(format!(
                "  Q4_K  M=8  : {:6.2} ms | {:7.1} GFLOP/s | {:6.1} GB/s  (CUDA Batch-8 FP32)",
                ms8,
                (flops * 8.0) / sec8 / 1e9,
                bytes / sec8 / 1e9
            ));
            // Benchmark PTX 7.0 dp4a Q4_K x Q8_1 (M=1 & M=8 weight-reuse!)
            let (ms_d1, ms_d8) = {
                rt.bind_ctx();
                let mut sc_g = rt.scratch.lock().unwrap_or_else(|e| e.into_inner());
                let sc = &mut *sc_g;
                let d_x = rt.ensure_buf(&mut sc.d_x, &mut sc.cap_x, 8 * c * 4).unwrap();
                let d_q8 = rt.ensure_buf(&mut sc.d_q8, &mut sc.cap_q8, 8 * (c / 32) * 40).unwrap();
                let d_y = rt.ensure_buf(&mut sc.d_y, &mut sc.cap_y, 8 * r * 4).unwrap();
                unsafe {
                    let _ = (rt.drv.cu_memcpy_htod_async_v2)(d_x, x8.as_ptr() as *const c_void, 8 * c * 4, rt.stream);
                    let _ = rt.launch_quant_q8_1_raw(d_x, d_q8, c as u32, 8);
                    let _ = rt.launch_q4k_dp4a_raw(d_w, d_q8, d_y, r as u32, c as u32, 1);
                    let _ = (rt.drv.cu_stream_synchronize)(rt.stream);
                    let t1 = Instant::now();
                    for _ in 0..it {
                        let _ = rt.launch_quant_q8_1_raw(d_x, d_q8, c as u32, 1);
                        let _ = rt.launch_q4k_dp4a_raw(d_w, d_q8, d_y, r as u32, c as u32, 1);
                    }
                    let _ = (rt.drv.cu_stream_synchronize)(rt.stream);
                    let d1 = t1.elapsed().as_secs_f64() * 1000.0;

                    let _ = rt.launch_q4k_dp4a_raw(d_w, d_q8, d_y, r as u32, c as u32, 8);
                    let _ = (rt.drv.cu_stream_synchronize)(rt.stream);
                    let t8 = Instant::now();
                    for _ in 0..it {
                        let _ = rt.launch_quant_q8_1_raw(d_x, d_q8, c as u32, 8);
                        let _ = rt.launch_q4k_dp4a_raw(d_w, d_q8, d_y, r as u32, c as u32, 8);
                    }
                    let _ = (rt.drv.cu_stream_synchronize)(rt.stream);
                    let d8 = t8.elapsed().as_secs_f64() * 1000.0;
                    (d1, d8)
                }
            };
            let sd1 = (ms_d1 / 1000.0).max(1e-6);
            let sd8 = (ms_d8 / 1000.0).max(1e-6);
            lines.push(format!(
                "  Q4_K dp4a1 : {:6.2} ms | {:7.1} GFLOP/s | {:6.1} GB/s  (PTX 7.0 dp4a M=1)",
                ms_d1,
                flops / sd1 / 1e9,
                bytes / sd1 / 1e9
            ));
            lines.push(format!(
                "  Q4_K dp4a8 : {:6.2} ms | {:7.1} GFLOP/s | {:6.1} GB/s  (PTX 7.0 dp4a M-Tile=4 Prefill)",
                ms_d8,
                (flops * 8.0) / sd8 / 1e9,
                bytes / sd8 / 1e9
            ));
        }
        rt.free_dev_ptr(d_w);
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd_q8;

    #[test]
    fn cuda_ptx_all_8_dtypes_and_moe_burst_match_cpu_oracle() {
        let rt = match get_cuda_result() {
            Ok(r) => r,
            Err(e) => {
                if crate::gpu_probe::probe_gpu().has_cuda {
                    panic!("NVIDIA CUDA GPU detected on host, but zero-crate CUDA PTX init failed: {}", e);
                }
                return; // Gracefully skip on CPU-only CI machines
            }
        };
        let rows = 64usize;
        let cols = 256usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.071).sin() * 0.5).collect();

        for dtype in [0u32, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 20, 23, 30, 34, 35, 39, 40] {
            let rb = simd_q8::row_byte_size(dtype, cols).unwrap();
            let mut raw = vec![0u8; rows * rb];
            for r in 0..rows {
                let bo = r * rb;
                match dtype {
                    0 => {
                        for c in 0..cols {
                            let v = (((r * 13 + c) as f32) * 0.05).cos() * 0.3;
                            raw[bo + c * 4..bo + c * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    1 | 30 => {
                        for c in 0..cols {
                            let bits: u16 = if dtype == 1 { 0x3800 } else { 0x3f00 }; // 0.5
                            raw[bo + c * 2..bo + c * 2 + 2].copy_from_slice(&bits.to_le_bytes());
                        }
                    }
                    2 | 20 => {
                        for b in 0..(cols / 32) {
                            let p = bo + b * 18;
                            raw[p] = 0x00;
                            raw[p + 1] = 0x2c; // 0.0625
                            for j in 0..16 {
                                raw[p + 2 + j] = ((r * 7 + b * 3 + j * 5) & 0xff) as u8;
                            }
                        }
                    }
                    3 => {
                        for b in 0..(cols / 32) {
                            let p = bo + b * 20;
                            raw[p] = 0x00; raw[p + 1] = 0x30; // d = 0.125
                            raw[p + 2] = 0x00; raw[p + 3] = 0xac; // m = -0.0625
                            for j in 0..16 {
                                raw[p + 4 + j] = ((r * 9 + b * 5 + j * 3) & 0xff) as u8;
                            }
                        }
                    }
                    6 => {
                        for b in 0..(cols / 32) {
                            let p = bo + b * 22;
                            raw[p] = 0x00;
                            raw[p + 1] = 0x30; // 0.125
                            let qh: u32 = ((r as u32).wrapping_mul(0x9e3779b9)) ^ ((b as u32).wrapping_mul(0x85ebca6b));
                            raw[p + 2..p + 6].copy_from_slice(&qh.to_le_bytes());
                            for j in 0..16 {
                                raw[p + 6 + j] = ((r * 11 + b * 7 + j * 5 + 3) & 0xff) as u8;
                            }
                        }
                    }
                    7 => {
                        for b in 0..(cols / 32) {
                            let p = bo + b * 24;
                            raw[p] = 0x00; raw[p + 1] = 0x2c; // d = 0.0625
                            raw[p + 2] = 0x00; raw[p + 3] = 0xb0; // m = -0.125
                            let qh: u32 = ((r as u32).wrapping_mul(0x85ebca6b)) ^ ((b as u32).wrapping_mul(0xc2b2ae35));
                            raw[p + 4..p + 8].copy_from_slice(&qh.to_le_bytes());
                            for j in 0..16 {
                                raw[p + 8 + j] = ((r * 13 + b * 11 + j * 7 + 1) & 0xff) as u8;
                            }
                        }
                    }
                    8 => {
                        for b in 0..(cols / 32) {
                            let p = bo + b * 34;
                            raw[p] = 0x00;
                            raw[p + 1] = 0x30;
                            for j in 0..32 {
                                raw[p + 2 + j] = (((r + b + j) as i32 % 17) - 8) as i8 as u8;
                            }
                        }
                    }
                    10 => {
                        for j in 0..80 {
                            raw[bo + j] = ((r * 17 + j * 13 + 5) & 0xff) as u8;
                        }
                        raw[bo + 80] = 0x00; raw[bo + 81] = 0x2c;
                        raw[bo + 82] = 0x00; raw[bo + 83] = 0x28;
                    }
                    11 => {
                        for j in 0..108 {
                            raw[bo + j] = ((r * 29 + j * 7 + 9) & 0xff) as u8;
                        }
                        raw[bo + 108] = 0x00; raw[bo + 109] = 0x2c;
                    }
                    12 => {
                        raw[bo] = 0x00;
                        raw[bo + 1] = 0x34; // 0.25
                        raw[bo + 2] = 0x00;
                        raw[bo + 3] = 0x30; // 0.125
                        for j in 4..144 {
                            raw[bo + j] = ((r * 19 + j * 11 + 5) & 0xff) as u8;
                        }
                    }
                    13 => {
                        raw[bo] = 0x00;
                        raw[bo + 1] = 0x30;
                        raw[bo + 2] = 0x00;
                        raw[bo + 3] = 0x2c;
                        for j in 4..176 {
                            raw[bo + j] = ((r * 17 + j * 9 + 3) & 0xff) as u8;
                        }
                    }
                    14 => {
                        for j in 0..208 {
                            raw[bo + j] = ((r * 23 + j * 13 + 7) & 0xff) as u8;
                        }
                        raw[bo + 208] = 0x00;
                        raw[bo + 209] = 0x30;
                    }
                    23 => {
                        raw[bo] = 0x00; raw[bo + 1] = 0x24; // d = 0.015625
                        for j in 2..136 {
                            raw[bo + j] = ((r * 19 + j * 7 + 3) & 0xff) as u8;
                        }
                    }
                    34 => {
                        for j in 0..52 {
                            raw[bo + j] = ((r * 23 + j * 17 + 11) % 243) as u8;
                        }
                        raw[bo + 52] = 0x00; raw[bo + 53] = 0x30;
                    }
                    35 => {
                        for j in 0..64 {
                            let b0 = ((r + j) % 3) as u8;
                            let b1 = ((r * 3 + j * 5) % 3) as u8;
                            let b2 = ((r * 7 + j * 2) % 3) as u8;
                            let b3 = ((r * 11 + j) % 3) as u8;
                            raw[bo + j] = b0 | (b1 << 2) | (b2 << 4) | (b3 << 6);
                        }
                        raw[bo + 64] = 0x00; raw[bo + 65] = 0x30;
                    }
                    39 => {
                        for b in 0..(cols / 32) {
                            let p = bo + b * 17;
                            raw[p] = 123 + ((r + b) % 4) as u8;
                            for j in 0..16 {
                                raw[p + 1 + j] = ((r * 13 + b * 7 + j * 9) & 0xff) as u8;
                            }
                        }
                    }
                    40 => {
                        for b in 0..(cols / 64) {
                            let p = bo + b * 36;
                            for s in 0..4 {
                                raw[p + s] = 0x34 + ((r + b + s) % 6) as u8;
                            }
                            for j in 0..32 {
                                raw[p + 4 + j] = ((r * 17 + b * 11 + j * 5) & 0xff) as u8;
                            }
                        }
                    }
                    _ => {}
                }
            }

            // CPU exact dequant reference oracle (+ L2 norms for Q8_1 dp4a error bound)
            let mut y_ref = vec![0.0f32; rows];
            let mut w_norms = vec![0.0f32; rows];
            let x_norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
            let mut tmp_row = vec![0.0f32; cols];
            for r in 0..rows {
                simd_q8::dequant_row_ext(dtype, &raw, r, cols, &mut tmp_row);
                let mut s = 0.0f32;
                let mut wn2 = 0.0f32;
                for c in 0..cols {
                    s += tmp_row[c] * x[c];
                    wn2 += tmp_row[c] * tmp_row[c];
                }
                y_ref[r] = s;
                w_norms[r] = wn2.sqrt();
            }

            let d_w = rt.upload_bytes(&raw).expect("upload");
            let mut y_gpu = vec![0.0f32; rows];
            assert!(rt.matmul_resident(dtype, d_w, &x, 1, rows, cols, &mut y_gpu));
            for r in 0..rows {
                let err = (y_gpu[r] - y_ref[r]).abs();
                let tol = if matches!(dtype, 8 | 12 | 13) {
                    0.02 + 0.006 * w_norms[r] * x_norm
                } else {
                    1e-2 + y_ref[r].abs() * 1e-4
                };
                assert!(
                    err < tol,
                    "CUDA PTX dtype={} row={} mismatch: gpu={} ref={} err={} tol={}",
                    dtype, r, y_gpu[r], y_ref[r], err, tol
                );
            }

            if dtype == 14 {
                let (best_i, best_v) = rt.head_argmax_resident(dtype, d_w, &x, rows, cols).expect("gpu argmax");
                let ref_i = crate::simd::argmax_f32(&y_ref);
                assert_eq!(best_i, ref_i, "CUDA GPU argmax mismatch");
                assert!((best_v - y_ref[ref_i]).abs() < 1e-2);
            }
            if dtype == 12 {
                // Also verify M=4 batched prefill + fused GPU MoE burst (silu_mul + axpy)
                let x4: Vec<f32> = (0..4 * cols).map(|i| ((i as f32) * 0.043).sin() * 0.4).collect();
                let mut y4 = vec![0.0f32; 4 * rows];
                assert!(rt.matmul_resident(dtype, d_w, &x4, 4, rows, cols, &mut y4));
                let mut y1 = vec![0.0f32; rows];
                assert!(rt.matmul_resident(dtype, d_w, &x4[2 * cols..3 * cols], 1, rows, cols, &mut y1));
                for r in 0..rows {
                    let err = (y4[2 * rows + r] - y1[r]).abs();
                    assert!(
                        err <= 1e-4 + 1e-5 * y1[r].abs(),
                        "M=4 vs M=1 dp4a mismatch row={}: y4={} y1={} err={}",
                        r, y4[2 * rows + r], y1[r], err
                    );
                }
                // Verify fused single-stream GPU MoE burst (Gate + Up + SiLU*Up + Down + AXPY) vs CPU!
                let mut down_raw = vec![0u8; cols * rows * 4];
                for r in 0..cols {
                    for c in 0..rows {
                        let v = (((r + c) as f32) * 0.01).sin() * 0.1;
                        let o = (r * rows + c) * 4;
                        down_raw[o..o + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                let d_down = rt.upload_bytes(&down_raw).unwrap();
                let mut moe_gpu = vec![0.0f32; cols];
                assert!(rt.moe_burst_resident(&x, cols, rows, dtype, dtype, 0, &[(d_w, d_w, d_down, 0.75)], &mut moe_gpu));
                let mut mid = y_ref.clone();
                crate::simd::silu_mul_inplace(&mut mid, &y_ref);
                for r in 0..cols {
                    let mut acc = 0.0f32;
                    for c in 0..rows {
                        let o = (r * rows + c) * 4;
                        let wv = f32::from_le_bytes([down_raw[o], down_raw[o + 1], down_raw[o + 2], down_raw[o + 3]]);
                        acc += wv * mid[c];
                    }
                    let ref_v = acc * 0.75;
                    let tol = 1e-2 + ref_v.abs() * 1e-4;
                    assert!((moe_gpu[r] - ref_v).abs() <= tol, "MoE burst row {} gpu={} ref={}", r, moe_gpu[r], ref_v);
                }
                rt.free_dev_ptr(d_down);

                // Also verify the 3-kernel Fused Q4_K+Q4_K->Q6_K & Q4_K MoE burst path (256x256)!
                let m_dim = 256usize;
                let mut g_q4 = vec![0u8; m_dim * 144];
                let mut d_q6 = vec![0u8; m_dim * 210];
                for r in 0..m_dim {
                    g_q4[r * 144] = 0x00; g_q4[r * 144 + 1] = 0x30;
                    g_q4[r * 144 + 2] = 0x00; g_q4[r * 144 + 3] = 0x2c;
                    for j in 4..144 { g_q4[r * 144 + j] = ((r * 13 + j * 7 + 3) & 0xff) as u8; }
                    for j in 0..208 { d_q6[r * 210 + j] = ((r * 11 + j * 5 + 1) & 0xff) as u8; }
                    d_q6[r * 210 + 208] = 0x00; d_q6[r * 210 + 209] = 0x2c;
                }
                let dg = rt.upload_bytes(&g_q4).unwrap();
                let dd6 = rt.upload_bytes(&d_q6).unwrap();
                let mut mg6 = vec![0.0f32; m_dim];
                assert!(rt.moe_burst_resident(&x, m_dim, m_dim, 12, 12, 14, &[(dg, dg, dd6, 0.6), (dg, dg, dd6, 0.4)], &mut mg6));
                let mut mg4 = vec![0.0f32; m_dim];
                assert!(rt.moe_burst_resident(&x, m_dim, m_dim, 12, 12, 12, &[(dg, dg, dg, 1.0)], &mut mg4));
                // CPU oracle for 3-kernel Q4_K+Q4_K -> Q6_K
                let mut g_cpu = vec![0.0f32; m_dim];
                let mut row_tmp = vec![0.0f32; m_dim];
                for r in 0..m_dim {
                    simd_q8::dequant_row_ext(12, &g_q4, r, m_dim, &mut row_tmp);
                    g_cpu[r] = row_tmp.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                }
                let u_cpu = g_cpu.clone();
                crate::simd::silu_mul_inplace(&mut g_cpu, &u_cpu);
                for r in 0..m_dim {
                    simd_q8::dequant_row_ext(14, &d_q6, r, m_dim, &mut row_tmp);
                    let ref_v: f32 = row_tmp.iter().zip(g_cpu.iter()).map(|(a, b)| a * b).sum();
                    let tol = 2e-2 + ref_v.abs() * 2e-4;
                    assert!((mg6[r] - ref_v).abs() <= tol, "3-kernel MoE Q6_K row {} gpu={} ref={}", r, mg6[r], ref_v);
                }
                rt.free_dev_ptr(dg);
                rt.free_dev_ptr(dd6);
            }
            if dtype == 39 {
                // Verify Gate-less ReLU^2 + relu_clamp=16.0 MXFP4 MoE burst (NemoChonk-95B) vs exact CPU oracle!
                let rb_dn = simd_q8::row_byte_size(39, rows).unwrap();
                let mut dn_raw = vec![0u8; cols * rb_dn];
                for r in 0..cols {
                    for b in 0..(rows / 32) {
                        let p = r * rb_dn + b * 17;
                        dn_raw[p] = 123;
                        for j in 0..16 {
                            dn_raw[p + 1 + j] = ((r * 11 + b * 5 + j * 3) & 0xff) as u8;
                        }
                    }
                }
                let d_dn = rt.upload_bytes(&dn_raw).unwrap();
                let mut out_r2 = vec![0.0f32; cols];
                assert!(rt.moe_relu2_burst_resident(&x, cols, rows, 39, 39, 16.0, &[(d_w, d_dn, 0.85)], &mut out_r2));
                let mut mid_r2 = vec![0.0f32; rows];
                for r in 0..rows {
                    let z = y_ref[r];
                    mid_r2[r] = if z > 0.0 {
                        let t = 16.0 * (z / 16.0).tanh();
                        t * t
                    } else {
                        0.0
                    };
                }
                let mut dn_row = vec![0.0f32; rows];
                for r in 0..cols {
                    simd_q8::dequant_row_ext(39, &dn_raw, r, rows, &mut dn_row);
                    let ref_v = dn_row.iter().zip(mid_r2.iter()).map(|(a, b)| a * b).sum::<f32>() * 0.85;
                    let tol = 1e-2 + ref_v.abs() * 2e-3;
                    assert!(
                        (out_r2[r] - ref_v).abs() <= tol,
                        "moe_relu2_burst MXFP4 row {} gpu={} ref={}",
                        r, out_r2[r], ref_v
                    );
                }
                rt.free_dev_ptr(d_dn);
            }
            rt.free_dev_ptr(d_w);
        }
    }

    #[test]
    fn cuda_ptx_dp4a_q4k_and_m4_match_cpu_oracle() {
        let Ok(rt) = get_cuda_result() else { return; };
        let rows = 64usize;
        let cols = 512usize;
        let rb = simd_q8::row_byte_size(12, cols).unwrap();
        let mut raw = vec![0u8; rows * rb];
        for r in 0..rows {
            for b in 0..(cols / 256) {
                let bo = r * rb + b * 144;
                raw[bo] = 0x00; raw[bo + 1] = 0x30; // d ~ 0.125
                raw[bo + 2] = 0x00; raw[bo + 3] = 0x2c; // dmin
                for j in 4..144 {
                    raw[bo + j] = ((r * 19 + b * 7 + j * 11 + 5) & 0xff) as u8;
                }
            }
        }
        let x4: Vec<f32> = (0..4 * cols).map(|i| ((i as f32) * 0.053).sin() * 0.5).collect();
        let d_w = rt.upload_bytes(&raw).unwrap();
        let mut y_m1 = vec![0.0f32; rows];
        let mut y_m4 = vec![0.0f32; 4 * rows];
        {
            rt.bind_ctx();
            let mut sc_g = rt.scratch.lock().unwrap_or_else(|e| e.into_inner());
            let sc = &mut *sc_g;
            let d_x = rt.ensure_buf(&mut sc.d_x, &mut sc.cap_x, 4 * cols * 4).unwrap();
            let d_q8 = rt.ensure_buf(&mut sc.d_q8, &mut sc.cap_q8, 4 * (cols / 32) * 40).unwrap();
            let d_y = rt.ensure_buf(&mut sc.d_y, &mut sc.cap_y, 4 * rows * 4).unwrap();
            unsafe {
                assert_eq!((rt.drv.cu_memcpy_htod_async_v2)(d_x, x4.as_ptr() as *const c_void, 4 * cols * 4, rt.stream), CUDA_SUCCESS);
                rt.launch_quant_q8_1_raw(d_x, d_q8, cols as u32, 4).unwrap();
                rt.launch_q4k_dp4a_raw(d_w, d_q8, d_y, rows as u32, cols as u32, 1).unwrap();
                assert_eq!((rt.drv.cu_memcpy_dtoh_async_v2)(y_m1.as_mut_ptr() as *mut c_void, d_y, rows * 4, rt.stream), CUDA_SUCCESS);
                assert_eq!((rt.drv.cu_stream_synchronize)(rt.stream), CUDA_SUCCESS);

                rt.launch_q4k_dp4a_raw(d_w, d_q8, d_y, rows as u32, cols as u32, 4).unwrap();
                assert_eq!((rt.drv.cu_memcpy_dtoh_async_v2)(y_m4.as_mut_ptr() as *mut c_void, d_y, 4 * rows * 4, rt.stream), CUDA_SUCCESS);
                assert_eq!((rt.drv.cu_stream_synchronize)(rt.stream), CUDA_SUCCESS);
            }
        }
        let mut row_tmp = vec![0.0f32; cols];
        for r in 0..rows {
            simd_q8::dequant_row_ext(12, &raw, r, cols, &mut row_tmp);
            let w_norm: f32 = row_tmp.iter().map(|a| a * a).sum::<f32>().sqrt();
            for t in 0..4 {
                let xt = &x4[t * cols..(t + 1) * cols];
                let x_norm: f32 = xt.iter().map(|b| b * b).sum::<f32>().sqrt();
                let ref_v: f32 = row_tmp.iter().zip(xt.iter()).map(|(a, b)| a * b).sum();
                let got_v = y_m4[t * rows + r];
                let tol = 0.02 + 0.005 * w_norm * x_norm;
                assert!((got_v - ref_v).abs() <= tol, "dp4a M=4 t={} r={} got={} y_m1={} ref={} tol={}", t, r, got_v, y_m1[r], ref_v, tol);
                if t == 0 {
                    assert!((y_m1[r] - got_v).abs() < 1e-3, "dp4a M=1 vs M=4 mismatch r={}: {} vs {}", r, y_m1[r], got_v);
                }
            }
        }
        rt.free_dev_ptr(d_w);
    }

    #[test]
    fn cuda_ptx_q8_0_dp4a_and_inkling2_situ_moe_match_cpu_oracle() {
        let Ok(rt) = get_cuda_result() else { return; };
        // 1. Verify gemv_q8_0_dp4a (matmul_resident + head_argmax_resident) vs exact CPU oracle
        let rows = 64usize;
        let cols = 256usize;
        let rb_q8 = simd_q8::row_byte_size(8, cols).unwrap();
        let mut w_q8 = vec![0u8; rows * rb_q8];
        for r in 0..rows {
            for b in 0..(cols / 32) {
                let bo = r * rb_q8 + b * 34;
                let sc = crate::simd::f32_to_f16(0.02 + ((r + b) % 5) as f32 * 0.01).to_le_bytes();
                w_q8[bo] = sc[0];
                w_q8[bo + 1] = sc[1];
                for j in 0..32 {
                    let q = (((r * 17 + b * 13 + j * 7) % 200) as i32 - 100) as i8;
                    w_q8[bo + 2 + j] = q as u8;
                }
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.071).cos() * 0.8).collect();
        let d_q8 = rt.upload_bytes(&w_q8).unwrap();
        let mut y_gpu = vec![0.0f32; rows];
        assert!(rt.matmul_resident(8, d_q8, &x, 1, rows, cols, &mut y_gpu));
        let x_norm: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        let mut row_tmp = vec![0.0f32; cols];
        let mut ref_best_i = 0usize;
        let mut ref_best_v = f32::NEG_INFINITY;
        for r in 0..rows {
            simd_q8::dequant_row_ext(8, &w_q8, r, cols, &mut row_tmp);
            let w_norm: f32 = row_tmp.iter().map(|v| v * v).sum::<f32>().sqrt();
            let ref_v: f32 = row_tmp.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            if ref_v > ref_best_v {
                ref_best_v = ref_v;
                ref_best_i = r;
            }
            let tol = 0.02 + 0.005 * w_norm * x_norm;
            assert!((y_gpu[r] - ref_v).abs() <= tol, "q8_0_dp4a row {} gpu={} ref={} tol={}", r, y_gpu[r], ref_v, tol);
        }
        let (am_i, _) = rt.head_argmax_resident(8, d_q8, &x, rows, cols).unwrap();
        assert_eq!(am_i, ref_best_i, "head_argmax_resident Q8_0 dp4a mismatch");
        rt.free_dev_ptr(d_q8);

        // 2. Verify moe_situ_burst_resident for NVFP4 (dtype 40) + Q8_0 (dtype 8) vs exact CPU oracle
        let d = 128usize;
        let exp_ff = 64usize;
        let n_exp = 4usize;
        let beta = 4.0f32;
        let lb = 25.0f32;
        let x_m: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.11).sin() * 0.6).collect();
        let ids = [1u32, 3u32];
        let wts = [0.65f32, 0.35f32];
        let g_sc = [1.2f32, 0.85f32];
        let d_sc = [0.9f32, 1.15f32];

        for &dt in &[40u32, 8u32] {
            let g_sc_dt = if dt == 40 { g_sc } else { [1.0f32, 1.0f32] };
            let gu_rb = simd_q8::row_byte_size(dt, d).unwrap();
            let d_rb = simd_q8::row_byte_size(dt, exp_ff).unwrap();
            let gu_stride = (exp_ff * 2) * gu_rb;
            let d_stride = d * d_rb;
            let mut w_gu = vec![0u8; n_exp * gu_stride];
            let mut w_d = vec![0u8; n_exp * d_stride];
            for e in 0..n_exp {
                for r in 0..(exp_ff * 2) {
                    let ro = e * gu_stride + r * gu_rb;
                    if dt == 40 {
                        for b in 0..(d / 64) {
                            let bo = ro + b * 36;
                            for s in 0..4 { w_gu[bo + s] = 0x38 + ((e + r + s) % 8) as u8; }
                            for j in 0..32 { w_gu[bo + 4 + j] = ((e * 31 + r * 13 + b * 7 + j * 5) & 0xff) as u8; }
                        }
                    } else {
                        for b in 0..(d / 32) {
                            let bo = ro + b * 34;
                            let sc = crate::simd::f32_to_f16(0.015).to_le_bytes();
                            w_gu[bo] = sc[0]; w_gu[bo + 1] = sc[1];
                            for j in 0..32 { w_gu[bo + 2 + j] = (((e * 23 + r * 11 + j * 5) % 160) as i32 - 80) as i8 as u8; }
                        }
                    }
                }
                for r in 0..d {
                    let ro = e * d_stride + r * d_rb;
                    if dt == 40 {
                        for b in 0..(exp_ff / 64) {
                            let bo = ro + b * 36;
                            for s in 0..4 { w_d[bo + s] = 0x38 + ((e + r + s) % 6) as u8; }
                            for j in 0..32 { w_d[bo + 4 + j] = ((e * 29 + r * 17 + b * 3 + j * 9) & 0xff) as u8; }
                        }
                    } else {
                        for b in 0..(exp_ff / 32) {
                            let bo = ro + b * 34;
                            let sc = crate::simd::f32_to_f16(0.015).to_le_bytes();
                            w_d[bo] = sc[0]; w_d[bo + 1] = sc[1];
                            for j in 0..32 { w_d[bo + 2 + j] = (((e * 19 + r * 7 + j * 13) % 160) as i32 - 80) as i8 as u8; }
                        }
                    }
                }
            }
            let d_wgu = rt.upload_bytes(&w_gu).unwrap();
            let d_wd = rt.upload_bytes(&w_d).unwrap();
            let mut out_gpu = vec![0.0f32; d];
            assert!(rt.moe_situ_burst_resident(
                &x_m, d, exp_ff, dt, d_wgu, gu_stride, d_wd, d_stride,
                &ids, &wts, &g_sc_dt, &d_sc, beta, lb, &mut out_gpu,
            ));

            // Exact CPU oracle
            let mut out_ref = vec![0.0f32; d];
            let mut rtmp_d = vec![0.0f32; d];
            let mut rtmp_ff = vec![0.0f32; exp_ff];
            for k in 0..ids.len() {
                let eid = ids[k] as usize;
                let gu_sl = &w_gu[eid * gu_stride..(eid + 1) * gu_stride];
                let d_sl = &w_d[eid * d_stride..(eid + 1) * d_stride];
                let mut mid = vec![0.0f32; exp_ff];
                for j in 0..exp_ff {
                    simd_q8::dequant_row_ext(dt, gu_sl, j, d, &mut rtmp_d);
                    let gv = rtmp_d.iter().zip(x_m.iter()).map(|(a, b)| a * b).sum::<f32>() * g_sc_dt[k];
                    simd_q8::dequant_row_ext(dt, gu_sl, exp_ff + j, d, &mut rtmp_d);
                    let uv = rtmp_d.iter().zip(x_m.iter()).map(|(a, b)| a * b).sum::<f32>() * g_sc_dt[k];
                    let act = beta * (gv / beta).tanh() / (1.0 + (-gv).exp());
                    let u_act = lb * (uv / lb).tanh();
                    mid[j] = act * u_act;
                }
                for r in 0..d {
                    simd_q8::dequant_row_ext(dt, d_sl, r, exp_ff, &mut rtmp_ff);
                    let v = rtmp_ff.iter().zip(mid.iter()).map(|(a, b)| a * b).sum::<f32>() * d_sc[k];
                    out_ref[r] += v * wts[k];
                }
            }
            for r in 0..d {
                let tol = 1e-2 + out_ref[r].abs() * 5e-3;
                assert!(
                    (out_gpu[r] - out_ref[r]).abs() <= tol,
                    "moe_situ_burst dt={} row {} gpu={} ref={}",
                    dt, r, out_gpu[r], out_ref[r]
                );
            }
            rt.free_dev_ptr(d_wgu);
            rt.free_dev_ptr(d_wd);
        }
    }

    #[test]
    fn cuda_ptx_tensor_core_mma_m16n8k16_matches_cpu_oracle() {
        let Ok(rt) = get_cuda_result() else { return; };
        if rt.info.sm_major < 8 {
            return;
        }
        assert!(rt.has_tensor_core_mma(), "SM {}.{} must JIT-compile Tensor Core MMA module", rt.info.sm_major, rt.info.sm_minor);
        // Test both exact multiple (M=32) and non-multiple padded batch (M=19)
        for &m in &[32usize, 19usize] {
            let n = 64usize;
            let k = 128usize;
            let mut w_f16_bytes = Vec::with_capacity(n * k * 2);
            let mut w_f32 = Vec::with_capacity(n * k);
            for r in 0..n {
                for c in 0..k {
                    let v = (((r * 13 + c * 7) as f32) * 0.031).sin() * 0.5;
                    let h = crate::simd::f32_to_f16(v);
                    w_f16_bytes.extend_from_slice(&h.to_le_bytes());
                    w_f32.push(crate::simd::f16_to_f32(h));
                }
            }
            let x_f32: Vec<f32> = (0..m * k)
                .map(|i| crate::simd::f16_to_f32(crate::simd::f32_to_f16(((i as f32) * 0.047).cos() * 0.6)))
                .collect();
            let d_w = rt.upload_bytes(&w_f16_bytes).unwrap();
            let mut y_mma = vec![0.0f32; m * n];
            assert!(rt.matmul_f16_tensor_core(d_w, &x_f32, m, n, k, &mut y_mma));
            for t in 0..m {
                for r in 0..n {
                    let mut acc = 0.0f32;
                    for c in 0..k {
                        acc += x_f32[t * k + c] * w_f32[r * k + c];
                    }
                    let got = y_mma[t * n + r];
                    assert!(
                        (got - acc).abs() < 2e-3,
                        "Tensor Core MMA M={} t={} r={}: got={} ref={}",
                        m, t, r, got, acc
                    );
                }
            }
            rt.free_dev_ptr(d_w);
        }
    }

    #[test]
    fn cuda_graph_capture_and_replay_matches_eager() {
        let Ok(rt) = get_cuda_result() else { return; };
        if !rt.has_cuda_graphs() {
            return;
        }
        let rows = 32usize;
        let cols = 64usize;
        let w: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.09).sin() * 0.25).collect();
        let x1: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.17).cos()).collect();
        let x2: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.23).sin() * 1.5).collect();
        let d_w = rt.upload_f32_slice(&w).unwrap();
        let d_x = rt.upload_f32_slice(&x1).unwrap();
        let d_y = rt.alloc_zeroed(rows * 4).unwrap();
        rt.flush_uploads();

        let graph = rt
            .capture_graph(|r| unsafe {
                r.launch_gemv_dtype(0, d_w, d_x, d_y, rows as u32, cols as u32, 1)
            })
            .expect("capture CUDA graph");

        // Replay 1 with x1
        rt.launch_graph(&graph).expect("launch CUDA graph #1");
        let mut y1 = vec![0.0f32; rows];
        let y1_bytes = unsafe { std::slice::from_raw_parts_mut(y1.as_mut_ptr() as *mut u8, rows * 4) };
        assert!(rt.copy_dtoh_bytes(d_y, y1_bytes));
        for r in 0..rows {
            let ref_v: f32 = (0..cols).map(|c| w[r * cols + c] * x1[c]).sum();
            assert!((y1[r] - ref_v).abs() < 1e-4, "graph #1 r={}: {} vs {}", r, y1[r], ref_v);
        }

        // Update input buffer in-place -> Replay 2 with x2 (ZERO re-capture!)
        let x2_bytes = unsafe { std::slice::from_raw_parts(x2.as_ptr() as *const u8, cols * 4) };
        assert!(rt.copy_htod_bytes(d_x, x2_bytes));
        rt.launch_graph(&graph).expect("launch CUDA graph #2");
        let mut y2 = vec![0.0f32; rows];
        let y2_bytes = unsafe { std::slice::from_raw_parts_mut(y2.as_mut_ptr() as *mut u8, rows * 4) };
        assert!(rt.copy_dtoh_bytes(d_y, y2_bytes));
        for r in 0..rows {
            let ref_v: f32 = (0..cols).map(|c| w[r * cols + c] * x2[c]).sum();
            assert!((y2[r] - ref_v).abs() < 1e-4, "graph #2 r={}: {} vs {}", r, y2[r], ref_v);
        }

        drop(graph);
        rt.free_dev_ptr(d_w);
        rt.free_dev_ptr(d_x);
        rt.free_dev_ptr(d_y);
    }

    #[test]
    fn cuda_marlin_q4_0_lop3_mma_and_flash_gqa_prefill_match_cpu() {
        let Ok(rt) = get_cuda_result() else {
            return;
        };
        if rt.info.sm_major < 8 {
            return;
        }
        assert!(
            !rt.fn_gemm_q4_0_marlin.is_null() && !rt.fn_flash_gqa_prefill.is_null(),
            "SM {}.{} must JIT-compile Marlin Q4_0 MMA & FlashPrefill PTX",
            rt.info.sm_major, rt.info.sm_minor
        );
        // 1. Marlin fused cp.async + lop3.b32 Q4_0 -> FP16 mma.sync.aligned.m16n8k16
        let m = 19usize; // non-multiple of 16 to test M padding!
        let n = 64usize;
        let k = 128usize;
        let nb = k / 32;
        let mut w_q4 = Vec::with_capacity(n * nb * 18);
        for r in 0..n {
            for b in 0..nb {
                w_q4.extend_from_slice(&0x3800u16.to_le_bytes()); // f16 = 0.5
                for j in 0..16 {
                    let lo = ((r + b * 3 + j) % 16) as u8;
                    let hi = ((r * 2 + b + j + 7) % 16) as u8;
                    w_q4.push(lo | (hi << 4));
                }
            }
        }
        let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.053).sin() * 0.5).collect();
        let d_w = rt.upload_bytes(&w_q4).expect("upload Q4_0");
        rt.flush_uploads();
        let mut y_gpu = vec![0.0f32; m * n];
        assert!(rt.gemm_q4_0_marlin_mma(d_w, n, k, &x, m, &mut y_gpu));
        for ti in 0..m {
            for r in 0..n {
                let mut ref_v = 0.0f32;
                for b in 0..nb {
                    let p = (r * nb + b) * 18;
                    let mut s = 0.0f32;
                    for j in 0..16 {
                        let q = w_q4[p + 2 + j];
                        s += ((q & 0x0F) as f32 - 8.0) * x[ti * k + b * 32 + j];
                        s += ((q >> 4) as f32 - 8.0) * x[ti * k + b * 32 + 16 + j];
                    }
                    ref_v += 0.5 * s;
                }
                assert!(
                    (y_gpu[ti * n + r] - ref_v).abs() < 2e-2,
                    "Marlin Q4_0 MMA mismatch ({}, {}): gpu={} ref={}",
                    ti, r, y_gpu[ti * n + r], ref_v
                );
            }
        }
        rt.free_dev_ptr(d_w);

        // 2. Multi-Query Causal FlashAttention-2 Prefill PTX kernel (FP16 KV)
        let m_q = 6usize;
        let pos_base = 4usize;
        let total_t = pos_base + m_q;
        let n_heads = 4usize;
        let kv_heads = 2usize;
        let hd = 64usize;
        let scale = 1.0 / (hd as f32).sqrt();
        let q: Vec<f32> = (0..m_q * n_heads * hd).map(|i| ((i as f32) * 0.07).sin() * 0.4).collect();
        let k_f32: Vec<f32> = (0..total_t * kv_heads * hd).map(|i| ((i as f32) * 0.09).cos() * 0.4).collect();
        let v_f32: Vec<f32> = (0..total_t * kv_heads * hd).map(|i| ((i as f32) * 0.11).sin() * 0.5).collect();
        let to_f16_bytes = |src: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(src.len() * 2);
            for &v in src {
                out.extend_from_slice(&crate::simd::f32_to_f16(v).to_le_bytes());
            }
            out
        };
        let d_q = rt.upload_f32_slice(&q).unwrap();
        let d_kc = rt.upload_bytes(&to_f16_bytes(&k_f32)).unwrap();
        let d_vc = rt.upload_bytes(&to_f16_bytes(&v_f32)).unwrap();
        let d_out = rt.alloc_zeroed(m_q * n_heads * hd * 4).unwrap();
        rt.flush_uploads();
        assert!(rt.flash_gqa_prefill_f16(d_q, d_kc, d_vc, d_out, m_q, n_heads, kv_heads, hd, pos_base, 0, scale));
        let mut out_gpu = vec![0.0f32; m_q * n_heads * hd];
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_gpu.as_mut_ptr() as *mut u8, out_gpu.len() * 4) };
        assert!(rt.copy_dtoh_bytes(d_out, out_bytes));
        let gqa = n_heads / kv_heads;
        for mi in 0..m_q {
            for h in 0..n_heads {
                let kvh = h / gqa;
                let t_end = pos_base + mi;
                let mut scores = vec![0.0f32; t_end + 1];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..=t_end {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q[(mi * n_heads + h) * hd + d] * k_f32[(t * kv_heads + kvh) * hd + d];
                    }
                    scores[t] = dot * scale;
                    if scores[t] > max_s { max_s = scores[t]; }
                }
                let mut lsum = 0.0f32;
                for s in &mut scores { *s = (*s - max_s).exp(); lsum += *s; }
                for d in 0..hd {
                    let mut ref_o = 0.0f32;
                    for t in 0..=t_end {
                        ref_o += (scores[t] / lsum) * v_f32[(t * kv_heads + kvh) * hd + d];
                    }
                    let got = out_gpu[(mi * n_heads + h) * hd + d];
                    assert!((got - ref_o).abs() < 3e-3, "FlashPrefill mismatch m={} h={} d={}: {} vs {}", mi, h, d, got, ref_o);
                }
            }
        }
        rt.free_dev_ptr(d_q);
        rt.free_dev_ptr(d_kc);
        rt.free_dev_ptr(d_vc);
        rt.free_dev_ptr(d_out);
    }

    #[test]
    fn cuda_ptx_betelgeuse_dtypes_41_42_43_44_match_cpu_oracle() {
        let Ok(rt) = get_cuda_result() else {
            return;
        };
        for dt in [41u32, 42, 43, 44] {
            assert!(supports_dtype(dt), "supports_dtype({}) must be true", dt);
            assert!(dtype_gpu_supported(dt));
        }

        let rows = 48usize;
        let cols = 256usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.067).sin() * 0.6).collect();
        let x_norm: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();

        // 1. Q1_0 (dtype 41: 18B/128w, f16 d + 16B packed 1-bit {-1,+1})
        {
            let nb = cols / 128;
            let rb = nb * 18;
            let mut raw = vec![0u8; rows * rb];
            let mut y_ref = vec![0.0f32; rows];
            for r in 0..rows {
                let mut acc = 0.0f32;
                for b in 0..nb {
                    let p = r * rb + b * 18;
                    let d_f16 = crate::simd::f32_to_f16(0.05 + ((r + b) % 5) as f32 * 0.02);
                    let d = crate::simd::f16_to_f32(d_f16);
                    raw[p..p + 2].copy_from_slice(&d_f16.to_le_bytes());
                    for j in 0..16 {
                        let byte = ((r * 31 + b * 17 + j * 13 + 7) & 0xff) as u8;
                        raw[p + 2 + j] = byte;
                        for k in 0..8 {
                            let sgn = if ((byte >> k) & 1) != 0 { 1.0f32 } else { -1.0f32 };
                            acc += (sgn * d) * x[b * 128 + j * 8 + k];
                        }
                    }
                }
                y_ref[r] = acc;
            }
            let d_w = rt.upload_bytes(&raw).expect("upload Q1_0");
            let mut y_gpu = vec![0.0f32; rows];
            assert!(rt.matmul_resident(41, d_w, &x, 1, rows, cols, &mut y_gpu));
            for r in 0..rows {
                assert!(
                    (y_gpu[r] - y_ref[r]).abs() < 1e-3 + y_ref[r].abs() * 1e-4,
                    "Q1_0 (41) row {} mismatch: gpu={} ref={}",
                    r, y_gpu[r], y_ref[r]
                );
            }
            rt.free_dev_ptr(d_w);
        }

        // 2. Q2_0 (dtype 42: 18B/64w, f16 d + 16B packed 2-bit (q - 1))
        {
            let nb = cols / 64;
            let rb = nb * 18;
            let mut raw = vec![0u8; rows * rb];
            let mut y_ref = vec![0.0f32; rows];
            let mut row_tmp = vec![0.0f32; cols];
            for r in 0..rows {
                for b in 0..nb {
                    let p = r * rb + b * 18;
                    let d_f16 = crate::simd::f32_to_f16(0.04 + ((r + b) % 7) as f32 * 0.015);
                    raw[p..p + 2].copy_from_slice(&d_f16.to_le_bytes());
                    for j in 0..16 {
                        raw[p + 2 + j] = ((r * 23 + b * 11 + j * 7 + 3) & 0xff) as u8;
                    }
                }
                simd_q8::dequant_row_ext(42, &raw, r, cols, &mut row_tmp);
                y_ref[r] = row_tmp.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            }
            let d_w = rt.upload_bytes(&raw).expect("upload Q2_0");
            let mut y_gpu = vec![0.0f32; rows];
            assert!(rt.matmul_resident(42, d_w, &x, 1, rows, cols, &mut y_gpu));
            for r in 0..rows {
                assert!(
                    (y_gpu[r] - y_ref[r]).abs() < 1e-3 + y_ref[r].abs() * 1e-4,
                    "Q2_0 (42) row {} mismatch: gpu={} ref={}",
                    r, y_gpu[r], y_ref[r]
                );
            }
            rt.free_dev_ptr(d_w);
        }

        // 3. F8_E4M3 (dtype 43: 1B/elem signed OCP E4M3fn including subnormals + 0x7f/0xff NaN -> 0.0)
        {
            let decode_e4m3fn = |b: u8| -> f32 {
                let ax = b & 0x7f;
                if ax == 0x7f {
                    return 0.0;
                }
                let exp = (ax >> 3) as i32;
                let man = (ax & 7) as f32;
                let mag = if exp == 0 {
                    man * (2.0f32).powi(-9)
                } else {
                    (1.0 + man / 8.0) * (2.0f32).powi(exp - 7)
                };
                if (b & 0x80) != 0 { -mag } else { mag }
            };
            let mut raw = vec![0u8; rows * cols];
            let mut y_ref = vec![0.0f32; rows];
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    // Cover all 256 byte values on row 0 (including subnormals, +-0, 0x7e, 0x7f, 0xff)
                    let b = if r == 0 {
                        (c & 0xff) as u8
                    } else {
                        // Keep magnitudes moderate on other rows while still exercising subnormals & signs
                        let sgn = if (r + c) % 2 == 0 { 0u8 } else { 0x80u8 };
                        let e = ((r * 3 + c * 5) % 10) as u8;
                        let m = ((r + c * 7) & 7) as u8;
                        sgn | (e << 3) | m
                    };
                    raw[r * cols + c] = b;
                    acc += decode_e4m3fn(b) * x[c];
                }
                y_ref[r] = acc;
            }
            let d_w = rt.upload_bytes(&raw).expect("upload F8_E4M3");
            let mut y_gpu = vec![0.0f32; rows];
            assert!(rt.matmul_resident(43, d_w, &x, 1, rows, cols, &mut y_gpu));
            for r in 0..rows {
                assert!(
                    (y_gpu[r] - y_ref[r]).abs() < 2e-3 + y_ref[r].abs() * 1e-4,
                    "F8_E4M3 (43) row {} mismatch: gpu={} ref={}",
                    r, y_gpu[r], y_ref[r]
                );
            }
            rt.free_dev_ptr(d_w);
        }

        // 4. FQ4_G256 (dtype 44: 132B/256w, f16 d, f16 o, 128B consecutive even/odd nibbles + dp4a!)
        {
            let nb = cols / 256;
            let rb = nb * 132;
            let mut raw = vec![0u8; rows * rb];
            let mut y_ref = vec![0.0f32; rows];
            let mut w_norms = vec![0.0f32; rows];
            for r in 0..rows {
                let mut acc = 0.0f32;
                let mut wn2 = 0.0f32;
                for b in 0..nb {
                    let p = r * rb + b * 132;
                    let d_f16 = crate::simd::f32_to_f16(0.03 + ((r + b) % 5) as f32 * 0.01);
                    let o_f16 = crate::simd::f32_to_f16(-7.5 + (r % 3) as f32 * 0.5);
                    let d = crate::simd::f16_to_f32(d_f16);
                    let o = crate::simd::f16_to_f32(o_f16);
                    raw[p..p + 2].copy_from_slice(&d_f16.to_le_bytes());
                    raw[p + 2..p + 4].copy_from_slice(&o_f16.to_le_bytes());
                    for j in 0..128 {
                        let byte = ((r * 19 + b * 7 + j * 11 + 5) & 0xff) as u8;
                        raw[p + 4 + j] = byte;
                        let w_even = d * (((byte & 0x0f) as f32) + o);
                        let w_odd = d * ((((byte >> 4) & 0x0f) as f32) + o);
                        acc += w_even * x[b * 256 + 2 * j] + w_odd * x[b * 256 + 2 * j + 1];
                        wn2 += w_even * w_even + w_odd * w_odd;
                    }
                }
                y_ref[r] = acc;
                w_norms[r] = wn2.sqrt();
            }
            let d_w = rt.upload_bytes(&raw).expect("upload FQ4_G256");
            let mut y_gpu = vec![0.0f32; rows];
            assert!(rt.matmul_resident(44, d_w, &x, 1, rows, cols, &mut y_gpu));
            for r in 0..rows {
                let tol = 0.02 + 0.006 * w_norms[r] * x_norm;
                assert!(
                    (y_gpu[r] - y_ref[r]).abs() <= tol,
                    "FQ4_G256 dp4a (44) row {} mismatch: gpu={} ref={} tol={}",
                    r, y_gpu[r], y_ref[r], tol
                );
            }
            let (am_i, am_v) = rt.head_argmax_resident(44, d_w, &x, rows, cols).expect("FQ4_G256 argmax");
            let ref_i = crate::simd::argmax_f32(&y_ref);
            assert_eq!(am_i, ref_i, "FQ4_G256 head_argmax_resident idx mismatch");
            assert!((am_v - y_ref[ref_i]).abs() <= 0.05 + 0.01 * w_norms[ref_i] * x_norm);
            rt.free_dev_ptr(d_w);

            // Zero-scale (d=0.0) superblock with non-finite offset (+Inf/-Inf/NaN) must produce 0.0, NEVER NaN!
            let mut raw_z = vec![0u8; 2 * 132];
            raw_z[0..2].copy_from_slice(&0x0000u16.to_le_bytes()); // d = +0.0
            raw_z[2..4].copy_from_slice(&0x7C00u16.to_le_bytes()); // o = +Inf
            raw_z[132..134].copy_from_slice(&0x8000u16.to_le_bytes()); // d = -0.0
            raw_z[134..136].copy_from_slice(&0x7E00u16.to_le_bytes()); // o = NaN
            let d_wz = rt.upload_bytes(&raw_z).expect("upload zero FQ4_G256");
            let mut y_z = vec![123.0f32; 2];
            assert!(rt.matmul_resident(44, d_wz, &x[..256], 1, 2, 256, &mut y_z));
            assert!(y_z[0] == 0.0 && y_z[1] == 0.0, "FQ4_G256 dp4a d=0 o=Inf/NaN poisoned: {:?}", y_z);
            rt.free_dev_ptr(d_wz);
        }
    }

    #[test]
    fn cuda_ptx_int8_tensor_core_mma_m16n8k32_matches_cpu_oracle() {
        let Ok(rt) = get_cuda_result() else {
            return;
        };
        if rt.info.sm_major < 8 {
            return;
        }
        assert!(
            rt.has_int8_tensor_core_mma(),
            "SM {}.{} must JIT-compile gemm_q4_int8_mma_m16n8k32",
            rt.info.sm_major, rt.info.sm_minor
        );

        let n = 64usize;
        let k = 256usize;
        for &m in &[32usize, 19usize] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.043).sin() * 0.5).collect();

            // 1. Q4_0 (dtype 2) via mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
            {
                let nb = k / 32;
                let mut w_q4 = Vec::with_capacity(n * nb * 18);
                for r in 0..n {
                    for b in 0..nb {
                        let d_h = crate::simd::f32_to_f16(0.05 + ((r + b) % 4) as f32 * 0.02);
                        w_q4.extend_from_slice(&d_h.to_le_bytes());
                        for j in 0..16 {
                            let lo = ((r * 3 + b * 5 + j) & 0x0f) as u8;
                            let hi = ((r * 7 + b + j * 3 + 5) & 0x0f) as u8;
                            w_q4.push(lo | (hi << 4));
                        }
                    }
                }
                let d_w = rt.upload_bytes(&w_q4).expect("upload Q4_0");
                let mut y_gpu = vec![0.0f32; m * n];
                assert!(rt.matmul_q4_int8_mma(2, d_w, n, k, &x, m, &mut y_gpu));
                let mut row_tmp = vec![0.0f32; k];
                for r in 0..n {
                    simd_q8::dequant_row_ext(2, &w_q4, r, k, &mut row_tmp);
                    let w_norm: f32 = row_tmp.iter().map(|v| v * v).sum::<f32>().sqrt();
                    for t in 0..m {
                        let xt = &x[t * k..(t + 1) * k];
                        let x_norm: f32 = xt.iter().map(|v| v * v).sum::<f32>().sqrt();
                        let ref_v: f32 = row_tmp.iter().zip(xt.iter()).map(|(a, b)| a * b).sum();
                        let tol = 0.02 + 0.006 * w_norm * x_norm;
                        assert!(
                            (y_gpu[t * n + r] - ref_v).abs() <= tol,
                            "INT8 MMA Q4_0 M={} t={} r={} mismatch: gpu={} ref={} tol={}",
                            m, t, r, y_gpu[t * n + r], ref_v, tol
                        );
                    }
                }
                rt.free_dev_ptr(d_w);

                // Zero-scale (dw=0.0) superblocks with non-finite ow (+Inf/NaN) in INT8 Tensor Core MMA must output 0.0!
                let mut w_fq4_z = vec![0u8; 16 * 132];
                for r in 0..16 {
                    let p = r * 132;
                    let d_h: u16 = if (r & 1) == 0 { 0x0000 } else { 0x8000 };
                    let o_h: u16 = if (r & 2) == 0 { 0x7C00 } else { 0x7E00 };
                    w_fq4_z[p..p + 2].copy_from_slice(&d_h.to_le_bytes());
                    w_fq4_z[p + 2..p + 4].copy_from_slice(&o_h.to_le_bytes());
                }
                let d_wz = rt.upload_bytes(&w_fq4_z).expect("upload zero MMA FQ4_G256");
                let mut y_z = vec![99.0f32; m * 16];
                assert!(rt.matmul_q4_int8_mma(44, d_wz, 16, 256, &x, m, &mut y_z));
                assert!(y_z.iter().all(|&v| v == 0.0), "INT8 MMA FQ4_G256 d=0 o=Inf/NaN poisoned!");
                rt.free_dev_ptr(d_wz);
            }

            // 2. FQ4_G256 (dtype 44) via mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
            {
                let nb = k / 256;
                let rb = nb * 132;
                let mut w_fq4 = vec![0u8; n * rb];
                let mut w_deq = vec![0.0f32; n * k];
                for r in 0..n {
                    for b in 0..nb {
                        let p = r * rb + b * 132;
                        let d_h = crate::simd::f32_to_f16(0.04 + ((r + b) % 5) as f32 * 0.015);
                        let o_h = crate::simd::f32_to_f16(-7.25 + (r % 4) as f32 * 0.25);
                        let d = crate::simd::f16_to_f32(d_h);
                        let o = crate::simd::f16_to_f32(o_h);
                        w_fq4[p..p + 2].copy_from_slice(&d_h.to_le_bytes());
                        w_fq4[p + 2..p + 4].copy_from_slice(&o_h.to_le_bytes());
                        for j in 0..128 {
                            let byte = ((r * 13 + b * 11 + j * 7 + 3) & 0xff) as u8;
                            w_fq4[p + 4 + j] = byte;
                            w_deq[r * k + b * 256 + 2 * j] = d * (((byte & 0x0f) as f32) + o);
                            w_deq[r * k + b * 256 + 2 * j + 1] = d * ((((byte >> 4) & 0x0f) as f32) + o);
                        }
                    }
                }
                let d_w = rt.upload_bytes(&w_fq4).expect("upload FQ4_G256");
                let mut y_gpu = vec![0.0f32; m * n];
                assert!(rt.matmul_q4_int8_mma(44, d_w, n, k, &x, m, &mut y_gpu));
                for r in 0..n {
                    let row = &w_deq[r * k..(r + 1) * k];
                    let w_norm: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
                    for t in 0..m {
                        let xt = &x[t * k..(t + 1) * k];
                        let x_norm: f32 = xt.iter().map(|v| v * v).sum::<f32>().sqrt();
                        let ref_v: f32 = row.iter().zip(xt.iter()).map(|(a, b)| a * b).sum();
                        let tol = 0.02 + 0.006 * w_norm * x_norm;
                        assert!(
                            (y_gpu[t * n + r] - ref_v).abs() <= tol,
                            "INT8 MMA FQ4_G256 M={} t={} r={} mismatch: gpu={} ref={} tol={}",
                            m, t, r, y_gpu[t * n + r], ref_v, tol
                        );
                    }
                }
                rt.free_dev_ptr(d_w);

                // Zero-scale (dw=0.0) superblocks with non-finite ow (+Inf/NaN) in INT8 Tensor Core MMA must output 0.0!
                let mut w_fq4_z = vec![0u8; 16 * 132];
                for r in 0..16 {
                    let p = r * 132;
                    let d_h: u16 = if (r & 1) == 0 { 0x0000 } else { 0x8000 };
                    let o_h: u16 = if (r & 2) == 0 { 0x7C00 } else { 0x7E00 };
                    w_fq4_z[p..p + 2].copy_from_slice(&d_h.to_le_bytes());
                    w_fq4_z[p + 2..p + 4].copy_from_slice(&o_h.to_le_bytes());
                }
                let d_wz = rt.upload_bytes(&w_fq4_z).expect("upload zero MMA FQ4_G256");
                let mut y_z = vec![99.0f32; m * 16];
                assert!(rt.matmul_q4_int8_mma(44, d_wz, 16, 256, &x, m, &mut y_z));
                assert!(y_z.iter().all(|&v| v == 0.0), "INT8 MMA FQ4_G256 d=0 o=Inf/NaN poisoned!");
                rt.free_dev_ptr(d_wz);
            }
        }
    }

    #[test]
    fn cuda_nvfp4_kv_cache_lazy_slab_growth_and_flash_gqa_match_cpu_oracle() {
        let Ok(rt) = get_cuda_result() else {
            return;
        };
        let n_heads = 8usize;
        let kv_heads = 2usize;
        let hd = 64usize;
        let scale = 1.0 / (hd as f32).sqrt();
        // Lazy slab growth: request max_ctx = 131072, starts at 4096-token slab!
        let mut kv = CudaKvCache::new_nvfp4(Arc::clone(&rt), &[true], 131_072, kv_heads, hd)
            .expect("new_nvfp4");
        assert_eq!(kv.format, CudaKvFormat::NvFp4);
        assert_eq!(kv.ctx, 4096);
        assert_eq!(kv.max_ctx, 131_072);
        // Verify exact 3.555x VRAM savings vs FP16 (36B/head vs 128B/head)
        let f16_total = 4096 * kv_heads * hd * 2 * 2;
        assert_eq!(kv.total_bytes * 16, f16_total * 9 / 2);

        // Write 12 tokens into slab 0, then trigger lazy slab growth beyond 4096 and verify preservation!
        let n_pos = 12usize;
        let mut k_hist = Vec::with_capacity(n_pos * kv_heads * hd);
        let mut v_hist = Vec::with_capacity(n_pos * kv_heads * hd);
        for t in 0..n_pos {
            let kt: Vec<f32> = (0..kv_heads * hd)
                .map(|i| (((t * 17 + i * 7) as f32) * 0.09).sin() * 1.2)
                .collect();
            let vt: Vec<f32> = (0..kv_heads * hd)
                .map(|i| (((t * 13 + i * 11) as f32) * 0.08).cos() * 1.1)
                .collect();
            kv.write_kv_nvfp4(0, t, &kt, &vt).expect("write_kv_nvfp4");
            k_hist.extend_from_slice(&kt);
            v_hist.extend_from_slice(&vt);
        }

        // Grow lazily past 4096 -> should allocate 8192-token slab and preserve tokens 0..12!
        kv.grow_to(5000).expect("lazy slab grow_to(5000)");
        assert_eq!(kv.ctx, 8192);

        let q: Vec<f32> = (0..n_heads * hd)
            .map(|i| ((i as f32) * 0.073).sin() * 0.8)
            .collect();
        let mut out_gpu = vec![0.0f32; n_heads * hd];
        kv.flash_gqa_decode_nvfp4(0, &q, n_heads, n_pos, scale, 0, 0.0, &mut out_gpu)
            .expect("flash_gqa_decode_nvfp4");

        // Exact CPU FP32 Flash GQA oracle (allowing small 4-bit E2M1 quantization noise)
        let gqa = n_heads / kv_heads;
        let mut max_err = 0.0f32;
        for h in 0..n_heads {
            let kh = h / gqa;
            let mut scores = vec![0.0f32; n_pos];
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..n_pos {
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q[h * hd + d] * k_hist[(t * kv_heads + kh) * hd + d];
                }
                scores[t] = dot * scale;
                if scores[t] > max_s {
                    max_s = scores[t];
                }
            }
            let mut lsum = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                lsum += *s;
            }
            for d in 0..hd {
                let mut ref_o = 0.0f32;
                for t in 0..n_pos {
                    ref_o += (scores[t] / lsum) * v_hist[(t * kv_heads + kh) * hd + d];
                }
                let err = (out_gpu[h * hd + d] - ref_o).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        assert!(
            max_err < 0.12,
            "NVFP4 Flash GQA max_err={} too high vs FP32 oracle",
            max_err
        );
        // Regression: F16 export/import APIs MUST reject NvFp4 KV caches to prevent 3.55x OOB VRAM copies!
        assert!(kv.export_all_f16(n_pos).is_none(), "NvFp4 KV must reject export_all_f16");
        assert!(kv.export_layer_f16(0, n_pos).is_none(), "NvFp4 KV must reject export_layer_f16");
        assert!(!kv.import_all_f16(&[None]), "NvFp4 KV must reject import_all_f16");
        assert!(!kv.import_layer_f16(0, &[], &[]), "NvFp4 KV must reject import_layer_f16");
    }

    #[test]
    fn cuda_expert_cache_perm_bank_crf_lru_evict_bonus_and_async_prefetch() {
        // 1. Unit test Permanent Hot Bank immunity, 8-class CRF-LRU ordering, tier1 probation, and evict_bonus protection
        let mut ec = ExpertCacheState::new(1);
        // 16 experts, 4 slots total: slots 0..1 Permanent Hot Bank (eid 0 pinned), slots 1..4 Dynamic CRF-LRU (eids 1, 2, 3)
        ec.init_layer_split(0, 16, 1, 4);
        let (mut gs, mut gw, mut ce, mut cw) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());

        // Never touch permanent slot 0 (eid 0) so its age is maximally old; warm dynamic experts 1, 2, 3 differently:
        // - eid 1: hit 6 times (high CRF class >= 2)
        // - eid 2: hit 1 time early (low CRF class = 0, older)
        // - eid 3: hit 1 time early (low CRF class = 0, older), then protected via evict_bonus!
        for _ in 0..6 {
            gs.clear(); gw.clear(); ce.clear(); cw.clear();
            ec.partition_and_plan_promo(0, &[1], &[1.0], &mut gs, &mut gw, &mut ce, &mut cw, false);
        }
        gs.clear(); gw.clear(); ce.clear(); cw.clear();
        ec.partition_and_plan_promo(0, &[2], &[1.0], &mut gs, &mut gw, &mut ce, &mut cw, false);
        gs.clear(); gw.clear(); ce.clear(); cw.clear();
        ec.partition_and_plan_promo(0, &[3], &[1.0], &mut gs, &mut gw, &mut ce, &mut cw, false);

        // Advance steps slightly by hitting eid 1 so slots 2 & 3 age
        for _ in 0..4 {
            gs.clear(); gw.clear(); ce.clear(); cw.clear();
            ec.partition_and_plan_promo(0, &[1], &[1.0], &mut gs, &mut gw, &mut ce, &mut cw, false);
        }

        // First miss on cold eid 7 -> tier1_hits[7] = 1 < admit_after (2) -> NO promotion yet!
        gs.clear(); gw.clear(); ce.clear(); cw.clear();
        let p1 = ec.partition_and_plan_promo(0, &[7], &[1.0], &mut gs, &mut gw, &mut ce, &mut cw, true);
        assert!(p1.is_none(), "probationary tier1_hits=1 must not promote yet");

        // Protect eid 2 with a large evict_bonus so eid 3 becomes the victim instead of eid 2 (and eid 0 stays immune!)
        ec.set_evict_bonus(0, 2, 100.0);
        gs.clear(); gw.clear(); ce.clear(); cw.clear();
        let p2 = ec.partition_and_plan_promo(0, &[7], &[1.0], &mut gs, &mut gw, &mut ce, &mut cw, true);
        assert_eq!(
            p2,
            Some((3, 7)),
            "expected slot 3 (eid 3) evicted while perm slot 0, hot slot 1, and bonus-protected slot 2 survive"
        );
        // Regression (Bug 1): planning MUST NOT mutate slot mappings or total_promos before commit_promo!
        assert_eq!(ec.layers[0].as_ref().unwrap().slot_to_eid[3], 3);
        assert_eq!(ec.layers[0].as_ref().unwrap().eid_to_slot[7], -1);
        assert_eq!(ec.total_promos, 0);
        ec.commit_promo(0, 3, 7);
        assert_eq!(ec.total_promos, 1);
        let ly = ec.layers[0].as_ref().unwrap();
        assert_eq!(ly.slot_to_eid[0], 0, "Permanent Hot Bank slot 0 must NEVER be evicted!");
        assert_eq!(ly.slot_to_eid[1], 1, "High-CRF class expert 1 must survive!");
        assert_eq!(ly.slot_to_eid[2], 2, "evict_bonus-protected expert 2 must survive!");
        assert_eq!(ly.slot_to_eid[3], 7);

        // Now clear evict_bonus on eid 2 and promote cold eid 9 twice -> eid 2 (class 0, oldest) should be evicted, NOT slot 0 or slot 1!
        ec.clear_evict_bonuses(0);
        gs.clear(); gw.clear(); ce.clear(); cw.clear();
        assert!(ec.partition_and_plan_promo(0, &[9], &[1.0], &mut gs, &mut gw, &mut ce, &mut cw, true).is_none());
        gs.clear(); gw.clear(); ce.clear(); cw.clear();
        let p3 = ec.partition_and_plan_promo(0, &[9], &[1.0], &mut gs, &mut gw, &mut ce, &mut cw, true);
        assert_eq!(p3, Some((2, 9)), "slot 2 (lowest CRF class & oldest) must be evicted over high-CRF slot 1 and perm slot 0");
        ec.commit_promo(0, 2, 9);
        assert_eq!(ec.layers[0].as_ref().unwrap().slot_to_eid[0], 0);
        assert_eq!(ec.layers[0].as_ref().unwrap().slot_to_eid[2], 9);

        // Regression (Bug 7): old bursty expert CRF MUST decay during idle time so it loses to a fresher expert!
        let mut ec_decay = ExpertCacheState::new(1);
        ec_decay.init_layer_split(0, 16, 1, 3); // slot 0=perm(0), slot 1=dyn(1), slot 2=dyn(2)
        for _ in 0..32 {
            gs.clear(); gw.clear(); ce.clear(); cw.clear();
            ec_decay.partition_and_plan_promo(0, &[1], &[1.0], &mut gs, &mut gw, &mut ce, &mut cw, false);
        }
        // Idle eid 1 for 1024 steps via perm slot 0; touch eid 2 once at step 800 so it is fresher (age ~256 vs ~1024)
        for step_i in 0..1024usize {
            gs.clear(); gw.clear(); ce.clear(); cw.clear();
            let eid = if step_i == 768 { 2u32 } else { 0u32 };
            ec_decay.partition_and_plan_promo(0, &[eid], &[1.0], &mut gs, &mut gw, &mut ce, &mut cw, false);
        }
        gs.clear(); gw.clear(); ce.clear(); cw.clear();
        assert!(ec_decay.partition_and_plan_promo(0, &[5], &[1.0], &mut gs, &mut gw, &mut ce, &mut cw, true).is_none());
        gs.clear(); gw.clear(); ce.clear(); cw.clear();
        let p_decayed = ec_decay.partition_and_plan_promo(0, &[5], &[1.0], &mut gs, &mut gw, &mut ce, &mut cw, true);
        assert_eq!(
            p_decayed,
            Some((1, 5)),
            "stale bursty expert in slot 1 must decay and be evicted before fresher slot 2"
        );

        // 2. Real GPU test of dedicated copy_stream + cuEvent prefetch_expert_async + live telemetry getters
        let Ok(rt) = get_cuda_result() else {
            return;
        };
        let (free_b, total_b) = rt.vram_free_total_bytes();
        assert!(total_b > 0 && free_b <= total_b, "vram_free_total_bytes sanity");
        let stride = 4096usize;
        let d_g = rt.alloc_zeroed(stride * 2).unwrap();
        let d_u = rt.alloc_zeroed(stride * 2).unwrap();
        let d_d = rt.alloc_zeroed(stride * 2).unwrap();
        let g_src: Vec<u8> = (0..stride).map(|i| (i.wrapping_mul(3) & 0xff) as u8).collect();
        let u_src: Vec<u8> = (0..stride).map(|i| (i.wrapping_mul(5).wrapping_add(1) & 0xff) as u8).collect();
        let d_src: Vec<u8> = (0..stride).map(|i| (i.wrapping_mul(7).wrapping_add(2) & 0xff) as u8).collect();
        let before_pf = rt.moe_cache_stats().async_prefetches;
        assert!(rt.prefetch_expert_async(d_g, d_u, d_d, 1, stride, stride, stride, &g_src, &u_src, &d_src));
        assert!(rt.wait_copy_event());
        rt.sync_copy_stream();
        assert!(rt.moe_cache_stats().async_prefetches >= before_pf + 1);
        let mut g_got = vec![0u8; stride];
        let mut u_got = vec![0u8; stride];
        let mut d_got = vec![0u8; stride];
        assert!(rt.copy_dtoh_bytes(d_g + stride as u64, &mut g_got));
        assert!(rt.copy_dtoh_bytes(d_u + stride as u64, &mut u_got));
        assert!(rt.copy_dtoh_bytes(d_d + stride as u64, &mut d_got));
        assert_eq!(g_got, g_src);
        assert_eq!(u_got, u_src);
        assert_eq!(d_got, d_src);
        rt.free_dev_ptr(d_g);
        rt.free_dev_ptr(d_u);
        rt.free_dev_ptr(d_d);

        // 3. Verify scale_softcap_f32 preserves -Inf / +Inf / NaN instead of clamping to +-cap
        let sc_in = [f32::NEG_INFINITY, 0.0f32, 30.0f32, f32::INFINITY];
        let d_sc = rt.alloc_zeroed(16).unwrap();
        {
            rt.bind_ctx();
            let _sc = rt.scratch.lock().unwrap_or_else(|e| e.into_inner());
            rt.sync_stream();
            unsafe {
                assert_eq!(
                    (rt.drv.cu_memcpy_htod_v2)(d_sc, sc_in.as_ptr() as *const c_void, 16),
                    CUDA_SUCCESS
                );
                let mut p0 = d_sc;
                let mut p1 = 4u32;
                let mut p2 = 1.0f32;
                let mut p3 = 30.0f32;
                let mut pargs: [*mut c_void; 4] = [
                    &mut p0 as *mut u64 as *mut c_void,
                    &mut p1 as *mut u32 as *mut c_void,
                    &mut p2 as *mut f32 as *mut c_void,
                    &mut p3 as *mut f32 as *mut c_void,
                ];
                assert_eq!(
                    (rt.drv.cu_launch_kernel)(
                        rt.fn_scale_softcap, 1, 1, 1, 32, 1, 1, 0, rt.stream,
                        pargs.as_mut_ptr(), std::ptr::null_mut(),
                    ),
                    CUDA_SUCCESS
                );
                rt.sync_stream();
            }
        }
        let mut sc_out = [0.0f32; 4];
        let mut sc_bytes = [0u8; 16];
        assert!(rt.copy_dtoh_bytes(d_sc, &mut sc_bytes));
        for i in 0..4 {
            sc_out[i] = f32::from_le_bytes(sc_bytes[i * 4..i * 4 + 4].try_into().unwrap());
        }
        assert!(sc_out[0].is_infinite() && sc_out[0].is_sign_negative(), "scale_softcap_f32 must preserve -Inf");
        assert!(sc_out[1].abs() < 1e-6);
        assert!((sc_out[2] - 30.0f32 * 1.0f32.tanh()).abs() < 1e-3);
        assert!(sc_out[3].is_infinite() && sc_out[3].is_sign_positive(), "scale_softcap_f32 must preserve +Inf");
        rt.free_dev_ptr(d_sc);
    }

    #[test]
    fn cuda_all_7_iq_grid_ptx_kernels_and_resident_head_only_parity() {
        let Ok(rt) = get_cuda_result() else {
            return;
        };
        let rows = 5usize;
        let cols = 512usize; // 2 super-blocks of 256 elements per row
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i.wrapping_mul(29).wrapping_add(7)) % 97) as f32 - 48.0) * 0.03)
            .collect();

        // Test all 7 newly added IQ grid PTX 7.0 warp-cooperative kernels against exact CPU F32 dequantization
        let iq_specs: &[(u32, usize, &str)] = &[
            (16, 66, "IQ2_XXS"),
            (17, 74, "IQ2_XS"),
            (18, 98, "IQ3_XXS"),
            (19, 50, "IQ1_S"),
            (21, 110, "IQ3_S"),
            (22, 82, "IQ2_S"),
            (29, 56, "IQ1_M"),
        ];
        for &(dt, blk_bytes, label) in iq_specs {
            assert!(dtype_cols_gpu_supported(dt, cols), "{label} must be GPU-supported at cols=512");
            assert!(!dtype_cols_gpu_supported(dt, 128), "{label} must reject non-256-multiple cols=128");
            let row_b = (cols / 256) * blk_bytes;
            let mut raw = vec![0u8; rows * row_b];
            for r in 0..rows {
                for b in 0..(cols / 256) {
                    let bo = r * row_b + b * blk_bytes;
                    for j in 0..blk_bytes {
                        raw[bo + j] = ((r * 53 + b * 17 + j * 31 + (dt as usize) * 13) & 0xff) as u8;
                    }
                    if dt == 29 {
                        // IQ1_M packs FP16 `d` across top nibbles of `scales[0..3]` at `bo+48..56`; set `d = 0x3800` (0.5)
                        let sc0 = (u16::from_le_bytes([raw[bo + 48], raw[bo + 49]]) & 0x0fff) | 0x0000;
                        let sc1 = (u16::from_le_bytes([raw[bo + 50], raw[bo + 51]]) & 0x0fff) | 0x0000;
                        let sc2 = (u16::from_le_bytes([raw[bo + 52], raw[bo + 53]]) & 0x0fff) | 0x8000;
                        let sc3 = (u16::from_le_bytes([raw[bo + 54], raw[bo + 55]]) & 0x0fff) | 0x3000;
                        raw[bo + 48..bo + 50].copy_from_slice(&sc0.to_le_bytes());
                        raw[bo + 50..bo + 52].copy_from_slice(&sc1.to_le_bytes());
                        raw[bo + 52..bo + 54].copy_from_slice(&sc2.to_le_bytes());
                        raw[bo + 54..bo + 56].copy_from_slice(&sc3.to_le_bytes());
                    } else {
                        raw[bo..bo + 2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
                    }
                }
            }
            let d_w = rt.alloc_zeroed(raw.len()).expect("alloc IQ weight");
            assert!(rt.copy_htod_bytes(d_w, &raw));
            let mut y_gpu = vec![0.0f32; rows];
            assert!(rt.matmul_resident(dt, d_w, &x, 1, rows, cols, &mut y_gpu), "{label} matmul_resident failed");
            rt.free_dev_ptr(d_w);

            let mut deq = vec![0.0f32; cols];
            for r in 0..rows {
                crate::simd_q8::dequant_row_ext(dt, &raw[r * row_b..(r + 1) * row_b], 0, cols, &mut deq);
                let ref_dot: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                let diff = (y_gpu[r] - ref_dot).abs();
                let tol = 1e-4 * ref_dot.abs().max(1.0);
                assert!(
                    y_gpu[r].is_finite() && diff < tol,
                    "{label} (dtype {dt}) row {r}: gpu={} vs ref={} (diff={diff}, tol={tol})",
                    y_gpu[r],
                    ref_dot
                );
            }
        }

        // Also test `resident_head_only` (Split-Resident GPU LM Head + logit_scale + Argmax)
        let d = 16usize;
        let v = 8usize;
        let norm_w: Vec<f32> = (0..d).map(|i| 0.8 + 0.05 * (i as f32)).collect();
        let head_w: Vec<f32> = (0..v * d).map(|i| (((i * 11 + 3) % 29) as f32 - 14.0) * 0.1).collect();
        let x_in: Vec<f32> = (0..d).map(|i| ((i as f32) - 7.5) * 0.25).collect();
        let norm_bytes: Vec<u8> = norm_w.iter().flat_map(|f| f.to_le_bytes()).collect();
        let head_bytes: Vec<u8> = head_w.iter().flat_map(|f| f.to_le_bytes()).collect();
        let d_norm = rt.alloc_zeroed(norm_bytes.len()).unwrap();
        let d_head = rt.alloc_zeroed(head_bytes.len()).unwrap();
        assert!(rt.copy_htod_bytes(d_norm, &norm_bytes));
        assert!(rt.copy_htod_bytes(d_head, &head_bytes));
        let res_head = CudaResModel {
            dim: d,
            heads: 1,
            kv_heads: 1,
            hd: d,
            rope_dim: d,
            rope_neox: false,
            ctx: 32,
            gpu_kv_ctx: 32,
            gpu_moe_layers: 0,
            cpu_moe_layers: 0,
            cached_moe_layers: 0,
            cached_slots_per_layer: 0,
            expert_cache: None,
            vocab: v,
            eps: 1e-5,
            act_kind: 0,
            max_ff: d,
            max_exp_ff: 0,
            max_sh_ff: 0,
            max_top_k: 0,
            max_n_exp: 0,
            max_qd: d,
            max_kvd: d,
            ple_dim: 0,
            attn_softcap: 0.0,
            logit_scale: 0.196116,
            logit_softcap: 0.0,
            d_cos: 0,
            d_sin: 0,
            d_out_norm: d_norm,
            dt_head: 0,
            d_head,
            total_layers: 2,
            layers: Vec::new(),
            owned_aux: vec![d_norm, d_head],
            rt: Arc::clone(&rt),
        };
        let mut lg_gpu = vec![0.0f32; v];
        rt.resident_head_only(&res_head, &x_in, 1, ResidentOut::Logits(&mut lg_gpu)).expect("resident_head_only logits");
        let (best_gpu, _) = rt
            .resident_head_only(&res_head, &x_in, 1, ResidentOut::Argmax)
            .expect("resident_head_only argmax")
            .expect("argmax some");

        let rms_inv = 1.0 / (x_in.iter().map(|z| z * z).sum::<f32>() / (d as f32) + 1e-5).sqrt();
        let xn: Vec<f32> = (0..d).map(|i| x_in[i] * rms_inv * norm_w[i]).collect();
        let mut best_ref = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for r in 0..v {
            let dot: f32 = (0..d).map(|c| head_w[r * d + c] * xn[c]).sum();
            let scaled = dot * 0.196116;
            assert!((lg_gpu[r] - scaled).abs() < 1e-4, "resident_head_only logit[{r}] gpu={} ref={scaled}", lg_gpu[r]);
            if scaled > best_val {
                best_val = scaled;
                best_ref = r;
            }
        }
        assert_eq!(best_gpu, best_ref, "resident_head_only argmax mismatch");

        // Multi-token `ResidentOut::AllLogits` batched `fn_rms_norm` + `launch_proj_res_batched` parity
        let n_batch = 5usize;
        let mut x_batch = Vec::with_capacity(n_batch * d);
        for t in 0..n_batch {
            for i in 0..d {
                x_batch.push((((t * 7 + i * 3) as f32) - 12.0) * 0.15);
            }
        }
        let mut lg_batch = vec![0.0f32; n_batch * v];
        rt.resident_head_only(&res_head, &x_batch, n_batch, ResidentOut::AllLogits(&mut lg_batch))
            .expect("resident_head_only batched AllLogits");
        for t in 0..n_batch {
            let xt = &x_batch[t * d..(t + 1) * d];
            let inv = 1.0 / (xt.iter().map(|z| z * z).sum::<f32>() / (d as f32) + 1e-5).sqrt();
            for r in 0..v {
                let dot: f32 = (0..d).map(|c| head_w[r * d + c] * (xt[c] * inv * norm_w[c])).sum();
                let exp_v = dot * 0.196116;
                assert!(
                    (lg_batch[t * v + r] - exp_v).abs() < 1e-4,
                    "batched AllLogits[t={t}, r={r}] gpu={} ref={exp_v}",
                    lg_batch[t * v + r]
                );
            }
        }

        // Adversarial NULL / unaligned device pointer rejection WITHOUT poisoning the CUDA context!
        assert_eq!(CudaRuntime::weight_ptr_align_mask(0), 3);
        assert_eq!(CudaRuntime::weight_ptr_align_mask(12), 3);
        assert_eq!(CudaRuntime::weight_ptr_align_mask(13), 3);
        assert_eq!(CudaRuntime::weight_ptr_align_mask(23), 3);
        assert_eq!(CudaRuntime::weight_ptr_align_mask(44), 3);
        assert_eq!(CudaRuntime::weight_ptr_align_mask(1), 1);
        assert_eq!(CudaRuntime::weight_ptr_align_mask(8), 1);
        assert_eq!(CudaRuntime::weight_ptr_align_mask(14), 1);
        assert_eq!(CudaRuntime::weight_ptr_align_mask(16), 1);
        assert_eq!(CudaRuntime::weight_ptr_align_mask(30), 1);
        assert_eq!(CudaRuntime::weight_ptr_align_mask(39), 0);
        assert_eq!(CudaRuntime::weight_ptr_align_mask(40), 0);
        assert_eq!(CudaRuntime::weight_ptr_align_mask(43), 0);

        let mut dummy_out = vec![0.0f32; v];
        let x256 = vec![0.25f32; 256];
        let mut out256 = vec![0.0f32; 256];
        assert!(!rt.matmul_resident(0, 0, &x_in, 1, v, d, &mut dummy_out), "NULL F32 d_w must be rejected");
        assert!(!rt.matmul_resident(0, d_head + 1, &x_in, 1, v, d, &mut dummy_out), "1B-misaligned F32 d_w must be rejected");
        assert!(!rt.matmul_resident(0, d_head + 2, &x_in, 1, v, d, &mut dummy_out), "2B-misaligned F32 d_w must be rejected");
        assert!(!rt.matmul_resident(12, d_head + 2, &x256, 1, 4, 256, &mut dummy_out), "2B-misaligned Q4_K d_w must be rejected");
        assert!(!rt.matmul_resident(44, d_head + 2, &x256, 1, 4, 256, &mut dummy_out), "2B-misaligned FQ4_G256 d_w must be rejected");
        assert!(!rt.matmul_resident(1, d_head + 1, &x_in, 1, v, d, &mut dummy_out), "1B-misaligned F16 d_w must be rejected");
        assert!(!rt.matmul_resident(8, d_head + 1, &x256, 1, 4, 256, &mut dummy_out), "1B-misaligned Q8_0 d_w must be rejected");
        assert!(rt.head_argmax_resident(0, 0, &x_in, v, d).is_none(), "NULL head_argmax_resident must be rejected");
        assert!(rt.head_argmax_resident(0, d_head + 2, &x_in, v, d).is_none(), "unaligned head_argmax_resident must be rejected");
        assert!(
            !rt.matvec_multi_resident(&x_in, d, &mut [(0, d_head + 2, v, &mut dummy_out)]),
            "unaligned matvec_multi_resident must be rejected"
        );
        assert!(
            !rt.moe_burst_resident(&x256, 256, 256, 12, 12, 14, &[(0, d_head, d_head, 1.0)], &mut out256),
            "NULL moe_burst_resident expert ptr must be rejected"
        );
        assert!(
            !rt.moe_burst_resident(&x256, 256, 256, 12, 12, 14, &[(d_head + 2, d_head, d_head, 1.0)], &mut out256),
            "unaligned moe_burst_resident Q4_K ptr must be rejected"
        );
        assert!(
            !rt.moe_relu2_burst_resident(&x256, 256, 256, 8, 8, 0.0, &[(d_head + 1, d_head, 1.0)], &mut out256),
            "unaligned moe_relu2_burst_resident Q8_0 ptr must be rejected"
        );
        if rt.has_cuda_graphs() {
            assert!(
                rt.capture_graph(|rec| unsafe { rec.launch_gemv_dtype(0, d_head + 2, d_norm, d_norm, 1, d as u32, 1) }).is_err(),
                "unaligned CudaGraphRecorder::launch_gemv_dtype must fail cleanly"
            );
        }

        let make_bad_head = |bad_norm: CuDevicePtr, bad_head: CuDevicePtr| CudaResModel {
            dim: d,
            heads: 1,
            kv_heads: 1,
            hd: d,
            rope_dim: d,
            rope_neox: false,
            ctx: 32,
            gpu_kv_ctx: 32,
            gpu_moe_layers: 0,
            cpu_moe_layers: 0,
            cached_moe_layers: 0,
            cached_slots_per_layer: 0,
            expert_cache: None,
            vocab: v,
            eps: 1e-5,
            act_kind: 0,
            max_ff: d,
            max_exp_ff: 0,
            max_sh_ff: 0,
            max_top_k: 0,
            max_n_exp: 0,
            max_qd: d,
            max_kvd: d,
            ple_dim: 0,
            attn_softcap: 0.0,
            logit_scale: 1.0,
            logit_softcap: 0.0,
            d_cos: 0,
            d_sin: 0,
            d_out_norm: bad_norm,
            dt_head: 0,
            d_head: bad_head,
            total_layers: 0,
            layers: Vec::new(),
            owned_aux: Vec::new(),
            rt: Arc::clone(&rt),
        };
        assert!(rt.resident_head_only(&make_bad_head(0, d_head), &x_in, 1, ResidentOut::Argmax).is_err());
        assert!(rt.resident_head_only(&make_bad_head(d_norm + 2, d_head), &x_in, 1, ResidentOut::Argmax).is_err());
        assert!(rt.resident_head_only(&make_bad_head(d_norm, 0), &x_in, 1, ResidentOut::Argmax).is_err());
        assert!(rt.resident_head_only(&make_bad_head(d_norm, d_head + 2), &x_in, 1, ResidentOut::Argmax).is_err());
        assert!(rt.resident_head_only(&res_head, &x_in, usize::MAX, ResidentOut::Argmax).is_err());

        // Verify out-of-range tap_layers zero-fills tap_out (never leaks stale VRAM!) and NULL d_head fails cleanly in resident_forward_batch_ext
        let kv_tiny = CudaKvCache::alloc_hetero(Arc::clone(&rt), &[d], 8, 1, d).expect("alloc tiny F16 KV");
        assert!(
            rt.resident_forward_batch_ext(
                &make_bad_head(d_norm, 0),
                &kv_tiny,
                &x_in,
                None,
                &[],
                None,
                1,
                0,
                ResidentOut::Argmax,
                |_, _, _, _, _| false,
                |_, _| None,
            )
            .is_err(),
            "resident_forward_batch_ext must reject NULL d_head when logits/argmax requested"
        );
        let mut tap_buf = vec![42.0f32; d];
        rt.resident_forward_batch_ext(
            &res_head,
            &kv_tiny,
            &x_in,
            None,
            &[99],
            Some(&mut tap_buf),
            1,
            0,
            ResidentOut::None,
            |_, _, _, _, _| false,
            |_, _| None,
        )
        .expect("out-of-range tap_layers forward");
        assert!(tap_buf.iter().all(|&z| z == 0.0), "out-of-range tap_layers must be zeroed, got {:?}", &tap_buf[..4]);

        // Prove CUDA context is completely healthy & unpoisoned after all rejections above!
        let (post_best, _) = rt
            .resident_head_only(&res_head, &x_in, 1, ResidentOut::Argmax)
            .expect("post-adversarial resident_head_only must still succeed")
            .expect("argmax some");
        assert_eq!(post_best, best_ref, "CUDA context remained healthy after adversarial rejections");
    }
}
