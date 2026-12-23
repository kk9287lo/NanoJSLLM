//! Zero-dependency native OS GPU hardware probe, Dynamic NVML 2s Background Sampler,
//! Zero-Alloc Atomic Live Inference Telemetry Registry (Betelgeuse schema v1),
//! and PID-Port Local Endpoint Discovery.

use std::ffi::c_void;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

static ENDPOINT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub name: String,
    pub vram_total_mb: u64,
    pub vram_used_mb: u64,
    pub vram_free_mb: u64,
    pub util_pct: u32,
    pub has_cuda: bool,
    pub has_vulkan: bool,
    pub has_dx12: bool,
}

static GPU_CACHE: OnceLock<Mutex<Option<(Instant, GpuInfo)>>> = OnceLock::new();

pub fn probe_gpu_cached() -> Option<GpuInfo> {
    let cache = GPU_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(g) = cache.try_lock() {
        if let Some((_, ref info)) = *g {
            return Some(info.clone());
        }
    }
    None
}

pub fn probe_gpu() -> GpuInfo {
    let cache = GPU_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(g) = cache.lock() {
        if let Some((ts, ref info)) = *g {
            if ts.elapsed() < Duration::from_secs(5) {
                return info.clone();
            }
        }
    }
    let info = probe_gpu_uncached();
    if let Ok(mut g) = cache.lock() {
        *g = Some((Instant::now(), info.clone()));
    }
    info
}

fn detect_gpu_runtime_flags() -> (bool, bool, bool) {
    #[cfg(windows)]
    {
        let sys = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".to_string());
        let s32 = Path::new(&sys).join("System32");
        (
            s32.join("nvcuda.dll").is_file(),
            s32.join("vulkan-1.dll").is_file(),
            s32.join("d3d12.dll").is_file(),
        )
    }
    #[cfg(not(windows))]
    {
        let cuda_paths = [
            "/usr/lib/wsl/lib/libcuda.so.1",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
            "/usr/lib64/libcuda.so.1",
            "/usr/lib/libcuda.so.1",
            "/run/opengl-driver/lib/libcuda.so.1",
        ];
        let vk_paths = [
            "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
            "/usr/lib/aarch64-linux-gnu/libvulkan.so.1",
            "/usr/lib64/libvulkan.so.1",
            "/usr/lib/libvulkan.so.1",
            "/run/opengl-driver/lib/libvulkan.so.1",
            "/usr/local/lib/libvulkan.1.dylib",
            "/opt/homebrew/lib/libvulkan.1.dylib",
        ];
        (
            cuda_paths.iter().any(|p| Path::new(p).exists()),
            vk_paths.iter().any(|p| Path::new(p).exists()),
            false,
        )
    }
}

fn probe_gpu_uncached() -> GpuInfo {
    let (has_cuda, has_vulkan, has_dx12) = detect_gpu_runtime_flags();
    let live = live_hardware_snapshot();
    if live.available && live.vram_total_bytes > 0 {
        return GpuInfo {
            name: live.name,
            vram_total_mb: live.vram_total_bytes / (1024 * 1024),
            vram_used_mb: live.vram_used_bytes / (1024 * 1024),
            vram_free_mb: live.vram_free_bytes / (1024 * 1024),
            util_pct: live.gpu_util_pct,
            has_cuda,
            has_vulkan,
            has_dx12,
        };
    }

    GpuInfo {
        name: if has_vulkan || has_dx12 {
            "Native OS GPU".to_string()
        } else {
            "CPU Only".to_string()
        },
        vram_total_mb: 0,
        vram_used_mb: 0,
        vram_free_mb: 0,
        util_pct: 0,
        has_cuda,
        has_vulkan,
        has_dx12,
    }
}

// ============================================================================
// 1. Zero-Crate Dynamic NVML Loader & 2s Lock-Free Background Hardware Sampler
// ============================================================================

const NVML_SUCCESS: i32 = 0;
const NVML_TEMPERATURE_GPU: u32 = 0;
const NVML_PCIE_UTIL_TX_BYTES: u32 = 0;
const NVML_PCIE_UTIL_RX_BYTES: u32 = 1;

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct NvmlUtilization {
    gpu: u32,
    memory: u32,
}

#[derive(Clone, Debug, Default)]
pub struct LiveHardwareSnapshot {
    pub available: bool,
    pub name: String,
    pub backend: String,
    pub vram_total_bytes: u64,
    pub vram_used_bytes: u64,
    pub vram_free_bytes: u64,
    pub gpu_util_pct: u32,
    pub gpu_mem_util_pct: u32,
    pub temperature_c: u32,
    pub power_w: f32,
    pub pcie_tx_kib_s: u32,
    pub pcie_rx_kib_s: u32,
    pub cpu_util_pct: f32,
    pub ram_total_bytes: u64,
    pub ram_used_bytes: u64,
    pub ram_avail_bytes: u64,
    pub swap_total_bytes: u64,
    pub swap_used_bytes: u64,
}

struct NvmlHandle {
    devices: Vec<*mut c_void>,
    initialized: bool,
    nvml_shutdown: unsafe extern "C" fn() -> i32,
    nvml_device_get_name: unsafe extern "C" fn(*mut c_void, *mut u8, u32) -> i32,
    nvml_device_get_memory_info: unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> i32,
    nvml_device_get_utilization_rates:
        Option<unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> i32>,
    nvml_device_get_temperature:
        Option<unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> i32>,
    nvml_device_get_power_usage: Option<unsafe extern "C" fn(*mut c_void, *mut u32) -> i32>,
    nvml_device_get_pcie_throughput:
        Option<unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> i32>,
}

// Safety: NVML device handles and function pointers are process-global and thread-safe per NVIDIA NVML docs.
unsafe impl Send for NvmlHandle {}
unsafe impl Sync for NvmlHandle {}

impl Drop for NvmlHandle {
    fn drop(&mut self) {
        if self.initialized {
            unsafe {
                let _ = (self.nvml_shutdown)();
            }
            self.initialized = false;
        }
    }
}

impl NvmlHandle {
    #[cfg(windows)]
    fn load() -> Option<Self> {
        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryA(name: *const u8) -> *mut c_void;
            fn GetProcAddress(h: *mut c_void, name: *const u8) -> *const c_void;
        }
        unsafe {
            let mut candidates: Vec<Vec<u8>> = Vec::with_capacity(3);
            if let Ok(sr) = std::env::var("SystemRoot") {
                let mut p = format!("{}\\System32\\nvml.dll", sr).into_bytes();
                p.push(0);
                candidates.push(p);
            }
            if let Ok(pf) = std::env::var("ProgramFiles") {
                let mut p = format!("{}\\NVIDIA Corporation\\NVSMI\\nvml.dll", pf).into_bytes();
                p.push(0);
                candidates.push(p);
            }
            candidates.push(b"nvml.dll\0".to_vec());

            let mut lib: *mut c_void = std::ptr::null_mut();
            for cand in &candidates {
                lib = LoadLibraryA(cand.as_ptr());
                if !lib.is_null() {
                    break;
                }
            }
            if lib.is_null() {
                return None;
            }

            let sym = |name: &[u8]| -> Option<*const c_void> {
                let p = GetProcAddress(lib, name.as_ptr());
                if p.is_null() {
                    None
                } else {
                    Some(p)
                }
            };
            Self::from_resolver(sym)
        }
    }

    #[cfg(unix)]
    fn load() -> Option<Self> {
        use core::ffi::c_char;
        extern "C" {
            fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *const c_void;
        }
        unsafe {
            let candidates: &[&[u8]] = &[
                b"libnvidia-ml.so.1\0",
                b"libnvidia-ml.so\0",
                b"/usr/lib/wsl/lib/libnvidia-ml.so.1\0",
                b"/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1\0",
                b"/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1\0",
                b"/usr/lib64/libnvidia-ml.so.1\0",
                b"/usr/lib/libnvidia-ml.so.1\0",
                b"/run/opengl-driver/lib/libnvidia-ml.so.1\0",
            ];
            let mut lib: *mut c_void = std::ptr::null_mut();
            for cand in candidates {
                lib = dlopen(cand.as_ptr() as *const c_char, 1 /* RTLD_LAZY */);
                if !lib.is_null() {
                    break;
                }
            }
            if lib.is_null() {
                return None;
            }
            let sym = |name: &[u8]| -> Option<*const c_void> {
                let p = dlsym(lib, name.as_ptr() as *const c_char);
                if p.is_null() {
                    None
                } else {
                    Some(p)
                }
            };
            Self::from_resolver(sym)
        }
    }

    #[cfg(not(any(windows, unix)))]
    fn load() -> Option<Self> {
        None
    }

    #[cfg(any(windows, unix))]
    unsafe fn from_resolver<F>(sym: F) -> Option<Self>
    where
        F: Fn(&[u8]) -> Option<*const c_void>,
    {
        let init_ptr = sym(b"nvmlInit_v2\0").or_else(|| sym(b"nvmlInit\0"))?;
        let shutdown_ptr = sym(b"nvmlShutdown\0")?;
        let handle_ptr = sym(b"nvmlDeviceGetHandleByIndex_v2\0")
            .or_else(|| sym(b"nvmlDeviceGetHandleByIndex\0"))?;
        let name_ptr = sym(b"nvmlDeviceGetName\0")?;
        let mem_ptr = sym(b"nvmlDeviceGetMemoryInfo\0")?;

        let nvml_init: unsafe extern "C" fn() -> i32 = std::mem::transmute(init_ptr);
        let nvml_shutdown: unsafe extern "C" fn() -> i32 = std::mem::transmute(shutdown_ptr);
        let nvml_get_handle: unsafe extern "C" fn(u32, *mut *mut c_void) -> i32 =
            std::mem::transmute(handle_ptr);
        let nvml_device_get_name: unsafe extern "C" fn(*mut c_void, *mut u8, u32) -> i32 =
            std::mem::transmute(name_ptr);
        let nvml_device_get_memory_info: unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> i32 =
            std::mem::transmute(mem_ptr);

        let nvml_device_get_utilization_rates = sym(b"nvmlDeviceGetUtilizationRates\0")
            .map(|p| std::mem::transmute(p));
        let nvml_device_get_temperature =
            sym(b"nvmlDeviceGetTemperature\0").map(|p| std::mem::transmute(p));
        let nvml_device_get_power_usage =
            sym(b"nvmlDeviceGetPowerUsage\0").map(|p| std::mem::transmute(p));
        let nvml_device_get_pcie_throughput =
            sym(b"nvmlDeviceGetPcieThroughput\0").map(|p| std::mem::transmute(p));

        if nvml_init() != NVML_SUCCESS {
            return None;
        }
        let count_fn: Option<unsafe extern "C" fn(*mut u32) -> i32> = sym(b"nvmlDeviceGetCount_v2\0")
            .or_else(|| sym(b"nvmlDeviceGetCount\0"))
            .map(|p| std::mem::transmute(p));
        let mut dev_count = 1u32;
        if let Some(cf) = count_fn {
            let mut c = 0u32;
            if cf(&mut c) == NVML_SUCCESS && c >= 1 {
                dev_count = c.min(64);
            }
        }
        let mut devices = Vec::with_capacity(dev_count as usize);
        for idx in 0..dev_count {
            let mut dev: *mut c_void = std::ptr::null_mut();
            if nvml_get_handle(idx, &mut dev) == NVML_SUCCESS && !dev.is_null() {
                devices.push(dev);
            }
        }
        if devices.is_empty() {
            let _ = nvml_shutdown();
            return None;
        }

        Some(Self {
            devices,
            initialized: true,
            nvml_shutdown,
            nvml_device_get_name,
            nvml_device_get_memory_info,
            nvml_device_get_utilization_rates,
            nvml_device_get_temperature,
            nvml_device_get_power_usage,
            nvml_device_get_pcie_throughput,
        })
    }

    fn poll(&self, snap: &mut LiveHardwareSnapshot) -> bool {
        unsafe {
            let mut sum_total = 0u64;
            let mut sum_used = 0u64;
            let mut sum_free = 0u64;
            let mut max_util_gpu = 0u32;
            let mut max_util_mem = 0u32;
            let mut max_temp_c = 0u32;
            let mut sum_power_w = 0.0f32;
            let mut sum_pcie_tx = 0u32;
            let mut sum_pcie_rx = 0u32;
            let mut lead_name: Option<String> = None;
            let mut lead_vram = 0u64;
            let mut valid_cnt = 0usize;

            for &dev in &self.devices {
                let mut mem = NvmlMemory::default();
                if (self.nvml_device_get_memory_info)(dev, &mut mem) != NVML_SUCCESS {
                    continue;
                }
                valid_cnt += 1;
                sum_total = sum_total.saturating_add(mem.total);
                sum_used = sum_used.saturating_add(mem.used);
                sum_free = sum_free.saturating_add(mem.free);

                if lead_name.is_none() || mem.total > lead_vram {
                    lead_vram = mem.total;
                    let mut name_buf = [0u8; 96];
                    if (self.nvml_device_get_name)(
                        dev,
                        name_buf.as_mut_ptr(),
                        name_buf.len() as u32,
                    ) == NVML_SUCCESS
                    {
                        let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
                        lead_name = Some(String::from_utf8_lossy(&name_buf[..nul]).trim().to_string());
                    }
                }

                let mut util = NvmlUtilization::default();
                if let Some(f) = self.nvml_device_get_utilization_rates {
                    if f(dev, &mut util) == NVML_SUCCESS {
                        max_util_gpu = max_util_gpu.max(util.gpu);
                        max_util_mem = max_util_mem.max(util.memory);
                    }
                }

                let mut temp_c = 0u32;
                if let Some(f) = self.nvml_device_get_temperature {
                    if f(dev, NVML_TEMPERATURE_GPU, &mut temp_c) == NVML_SUCCESS {
                        max_temp_c = max_temp_c.max(temp_c);
                    }
                }

                let mut power_mw = 0u32;
                if let Some(f) = self.nvml_device_get_power_usage {
                    if f(dev, &mut power_mw) == NVML_SUCCESS {
                        sum_power_w += power_mw as f32 / 1000.0;
                    }
                }

                let mut pcie_tx_kib_s = 0u32;
                let mut pcie_rx_kib_s = 0u32;
                if let Some(f) = self.nvml_device_get_pcie_throughput {
                    let _ = f(dev, NVML_PCIE_UTIL_TX_BYTES, &mut pcie_tx_kib_s);
                    let _ = f(dev, NVML_PCIE_UTIL_RX_BYTES, &mut pcie_rx_kib_s);
                    sum_pcie_tx = sum_pcie_tx.saturating_add(pcie_tx_kib_s);
                    sum_pcie_rx = sum_pcie_rx.saturating_add(pcie_rx_kib_s);
                }
            }
            if valid_cnt == 0 {
                return false;
            }
            let base_name = lead_name.unwrap_or_else(|| "NVIDIA GPU".to_string());
            let name = if valid_cnt > 1 {
                format!("{}x {}", valid_cnt, base_name)
            } else {
                base_name
            };

            snap.available = true;
            snap.name = name;
            snap.backend = "nvml".to_string();
            snap.vram_total_bytes = sum_total;
            snap.vram_used_bytes = sum_used;
            snap.vram_free_bytes = sum_free;
            snap.gpu_util_pct = max_util_gpu;
            snap.gpu_mem_util_pct = max_util_mem;
            snap.temperature_c = max_temp_c;
            snap.power_w = sum_power_w;
            snap.pcie_tx_kib_s = sum_pcie_tx;
            snap.pcie_rx_kib_s = sum_pcie_rx;
            true
        }
    }
}

struct CpuSampler {
    prev: Option<(u64, u64)>, // (total_ticks, idle_ticks)
}

impl CpuSampler {
    fn new() -> Self {
        Self {
            prev: read_os_cpu_ticks(),
        }
    }

    fn sample_pct(&mut self) -> f32 {
        let Some((cur_total, cur_idle)) = read_os_cpu_ticks() else {
            return 0.0;
        };
        let pct = if let Some((prev_total, prev_idle)) = self.prev {
            let dt = cur_total.saturating_sub(prev_total);
            let di = cur_idle.saturating_sub(prev_idle);
            if dt > 0 {
                let busy = dt.saturating_sub(di);
                ((busy as f64) * 100.0 / (dt as f64)).clamp(0.0, 100.0) as f32
            } else {
                0.0
            }
        } else {
            0.0
        };
        self.prev = Some((cur_total, cur_idle));
        pct
    }
}

fn read_os_cpu_ticks() -> Option<(u64, u64)> {
    #[cfg(windows)]
    unsafe {
        #[repr(C)]
        #[derive(Default, Copy, Clone)]
        struct FileTime {
            dw_low_date_time: u32,
            dw_high_date_time: u32,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetSystemTimes(
                lp_idle_time: *mut FileTime,
                lp_kernel_time: *mut FileTime,
                lp_user_time: *mut FileTime,
            ) -> i32;
        }
        let mut idle = FileTime::default();
        let mut kernel = FileTime::default();
        let mut user = FileTime::default();
        if GetSystemTimes(&mut idle, &mut kernel, &mut user) == 0 {
            return None;
        }
        let to_u64 = |ft: FileTime| ((ft.dw_high_date_time as u64) << 32) | (ft.dw_low_date_time as u64);
        let idle_t = to_u64(idle);
        // On Win32, kernel time includes idle time.
        let total_t = to_u64(kernel).saturating_add(to_u64(user));
        Some((total_t, idle_t))
    }
    #[cfg(target_os = "linux")]
    {
        let s = fs::read_to_string("/proc/stat").ok()?;
        let first = s.lines().next()?;
        let rest = first.strip_prefix("cpu")?.trim();
        let vals: Vec<u64> = rest
            .split_whitespace()
            .filter_map(|t| t.parse::<u64>().ok())
            .collect();
        if vals.len() < 4 {
            return None;
        }
        let idle = vals[3].saturating_add(*vals.get(4).unwrap_or(&0));
        let total = vals.iter().copied().fold(0u64, |a, b| a.saturating_add(b));
        Some((total, idle))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

/// Returns `(ram_total, ram_used, ram_avail, swap_total, swap_used)` in bytes.
fn read_host_memory_bytes() -> (u64, u64, u64, u64, u64) {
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
        if GlobalMemoryStatusEx(&mut ms) != 0 {
            let ram_total = ms.ull_total_phys;
            let ram_avail = ms.ull_avail_phys.min(ram_total);
            let ram_used = ram_total.saturating_sub(ram_avail);
            let swap_total = ms.ull_total_page_file.saturating_sub(ram_total);
            let commit_used = ms
                .ull_total_page_file
                .saturating_sub(ms.ull_avail_page_file);
            let swap_used = commit_used.saturating_sub(ram_used).min(swap_total);
            return (ram_total, ram_used, ram_avail, swap_total, swap_used);
        }
        (0, 0, 0, 0, 0)
    }
    #[cfg(target_os = "linux")]
    {
        let mut mem_total_kb = 0u64;
        let mut mem_avail_kb = 0u64;
        let mut mem_free_cache_kb = 0u64;
        let mut swap_total_kb = 0u64;
        let mut swap_free_kb = 0u64;
        if let Ok(txt) = fs::read_to_string("/proc/meminfo") {
            let parse_kb = |rhs: &str| {
                rhs.split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(0)
            };
            for line in txt.lines() {
                if let Some(v) = line.strip_prefix("MemTotal:") {
                    mem_total_kb = parse_kb(v);
                } else if let Some(v) = line.strip_prefix("MemAvailable:") {
                    mem_avail_kb = parse_kb(v);
                } else if line.starts_with("MemFree:")
                    || line.starts_with("Buffers:")
                    || line.starts_with("Cached:")
                {
                    if let Some((_, rhs)) = line.split_once(':') {
                        mem_free_cache_kb = mem_free_cache_kb.saturating_add(parse_kb(rhs));
                    }
                } else if let Some(v) = line.strip_prefix("SwapTotal:") {
                    swap_total_kb = parse_kb(v);
                } else if let Some(v) = line.strip_prefix("SwapFree:") {
                    swap_free_kb = parse_kb(v);
                }
            }
        }
        let ram_total = mem_total_kb.saturating_mul(1024);
        let eff_avail_kb = if mem_avail_kb > 0 {
            mem_avail_kb
        } else {
            mem_free_cache_kb
        };
        let ram_avail = eff_avail_kb.saturating_mul(1024).min(ram_total);
        let ram_used = ram_total.saturating_sub(ram_avail);
        let swap_total = swap_total_kb.saturating_mul(1024);
        let swap_free = swap_free_kb.saturating_mul(1024).min(swap_total);
        let swap_used = swap_total.saturating_sub(swap_free);
        (ram_total, ram_used, ram_avail, swap_total, swap_used)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let (tot_mb, avail_mb) = crate::supervisor::system_ram_mb();
        let ram_total = tot_mb.saturating_mul(1024 * 1024);
        let ram_avail = avail_mb.saturating_mul(1024 * 1024).min(ram_total);
        let ram_used = ram_total.saturating_sub(ram_avail);
        (ram_total, ram_used, ram_avail, 0, 0)
    }
}

/// Subprocess / OS sysfs fallback ONLY invoked when dynamic NVML loading is unavailable.
fn poll_gpu_fallback(snap: &mut LiveHardwareSnapshot, allow_nvidia_smi: &mut bool) {
    if *allow_nvidia_smi {
        let mut cmd = Command::new("nvidia-smi");
        cmd.args([
            "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ]);
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);
        match cmd.output() {
            Ok(out) if out.status.success() => {
                let txt = String::from_utf8_lossy(&out.stdout);
                if let Some(line) = txt.lines().next() {
                    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                    if parts.len() >= 5 {
                        snap.available = true;
                        snap.name = parts[0].to_string();
                        snap.backend = "nvidia-smi".to_string();
                        snap.vram_total_bytes =
                            parts[1].parse::<u64>().unwrap_or(0).saturating_mul(1024 * 1024);
                        snap.vram_used_bytes =
                            parts[2].parse::<u64>().unwrap_or(0).saturating_mul(1024 * 1024);
                        snap.vram_free_bytes =
                            parts[3].parse::<u64>().unwrap_or(0).saturating_mul(1024 * 1024);
                        snap.gpu_util_pct = parts[4].parse().unwrap_or(0);
                        snap.gpu_mem_util_pct =
                            parts.get(5).and_then(|v| v.parse().ok()).unwrap_or(0);
                        snap.temperature_c =
                            parts.get(6).and_then(|v| v.parse().ok()).unwrap_or(0);
                        snap.power_w =
                            parts.get(7).and_then(|v| v.parse().ok()).unwrap_or(0.0);
                        return;
                    }
                }
            }
            _ => {
                // Disable future subprocess retries when nvidia-smi is absent.
                *allow_nvidia_smi = false;
            }
        }
    }

    // Linux AMD / Intel DRM sysfs telemetry (zero subprocesses)
    #[cfg(target_os = "linux")]
    if let Ok(rd) = fs::read_dir("/sys/class/drm") {
        for ent in rd.flatten() {
            let fname = ent.file_name();
            let sname = fname.to_string_lossy();
            if !sname.starts_with("card") || sname.contains('-') {
                continue;
            }
            let dev = ent.path().join("device");
            let vram_tot = fs::read_to_string(dev.join("mem_info_vram_total"))
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(0);
            if vram_tot == 0 {
                continue;
            }
            let vram_used = fs::read_to_string(dev.join("mem_info_vram_used"))
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(0);
            let util_pct = fs::read_to_string(dev.join("gpu_busy_percent"))
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(0);
            let vendor = fs::read_to_string(dev.join("vendor"))
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            let name = fs::read_to_string(dev.join("product_name"))
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| match vendor.as_str() {
                    "0x1002" => "AMD Radeon GPU (Linux DRM)".to_string(),
                    "0x8086" => "Intel Arc/Xe GPU (Linux DRM)".to_string(),
                    "0x10de" => "NVIDIA GPU (Linux DRM)".to_string(),
                    _ => format!("Linux DRM GPU ({})", sname),
                });
            snap.available = true;
            snap.name = name;
            snap.backend = "drm".to_string();
            snap.vram_total_bytes = vram_tot;
            snap.vram_used_bytes = vram_used;
            snap.vram_free_bytes = vram_tot.saturating_sub(vram_used);
            snap.gpu_util_pct = util_pct;
            return;
        }
    }

    // macOS Apple Silicon / Metal GPU probe
    #[cfg(target_os = "macos")]
    if let Ok(out) = Command::new("system_profiler")
        .arg("SPDisplaysDataType")
        .output()
    {
        if out.status.success() {
            let txt = String::from_utf8_lossy(&out.stdout);
            let mut gpu_name = String::new();
            for line in txt.lines() {
                let t = line.trim();
                if let Some(v) = t.strip_prefix("Chipset Model:") {
                    gpu_name = v.trim().to_string();
                    break;
                }
            }
            if !gpu_name.is_empty() {
                let (tot_ram, avail_ram) = crate::supervisor::system_ram_mb();
                let is_apple_silicon = gpu_name.contains("Apple");
                let vram_tot = if is_apple_silicon {
                    (tot_ram.saturating_mul(75) / 100).saturating_mul(1024 * 1024)
                } else {
                    0
                };
                let vram_free = if is_apple_silicon {
                    avail_ram.saturating_mul(1024 * 1024).min(vram_tot)
                } else {
                    0
                };
                snap.available = true;
                snap.name = format!("{} (Metal)", gpu_name);
                snap.backend = "metal".to_string();
                snap.vram_total_bytes = vram_tot;
                snap.vram_used_bytes = vram_tot.saturating_sub(vram_free);
                snap.vram_free_bytes = vram_free;
                return;
            }
        }
    }

    snap.available = false;
    snap.name = "CPU Only".to_string();
    snap.backend = "none".to_string();
}

fn sample_hardware_once(
    nvml: Option<&NvmlHandle>,
    cpu_sampler: &mut CpuSampler,
    allow_nvidia_smi: &mut bool,
) -> LiveHardwareSnapshot {
    let mut snap = LiveHardwareSnapshot::default();
    let (ram_total, ram_used, ram_avail, swap_total, swap_used) = read_host_memory_bytes();
    snap.ram_total_bytes = ram_total;
    snap.ram_used_bytes = ram_used;
    snap.ram_avail_bytes = ram_avail;
    snap.swap_total_bytes = swap_total;
    snap.swap_used_bytes = swap_used;
    snap.cpu_util_pct = cpu_sampler.sample_pct();

    let nvml_ok = nvml.map(|h| h.poll(&mut snap)).unwrap_or(false);
    if !nvml_ok {
        poll_gpu_fallback(&mut snap, allow_nvidia_smi);
    }
    snap
}

static HW_SAMPLER: OnceLock<Arc<RwLock<LiveHardwareSnapshot>>> = OnceLock::new();

fn hw_sampler_store() -> &'static Arc<RwLock<LiveHardwareSnapshot>> {
    HW_SAMPLER.get_or_init(|| {
        let nvml = NvmlHandle::load();
        let mut cpu_sampler = CpuSampler::new();
        let mut allow_nvidia_smi = nvml.is_none();
        let initial = sample_hardware_once(nvml.as_ref(), &mut cpu_sampler, &mut allow_nvidia_smi);
        let store = Arc::new(RwLock::new(initial));
        let store_bg = Arc::clone(&store);
        let _ = std::thread::Builder::new()
            .name("nano-hw-sampler".to_string())
            .spawn(move || loop {
                std::thread::sleep(Duration::from_millis(2000));
                let snap =
                    sample_hardware_once(nvml.as_ref(), &mut cpu_sampler, &mut allow_nvidia_smi);
                if let Ok(mut w) = store_bg.write() {
                    *w = snap;
                }
            });
        store
    })
}

/// O(1) non-blocking read of the latest hardware telemetry snapshot sampled every 2000 ms
/// by the lazy-started background NVML/OS daemon thread (zero subprocess spawns on callers).
pub fn live_hardware_snapshot() -> LiveHardwareSnapshot {
    hw_sampler_store()
        .read()
        .map(|g| g.clone())
        .unwrap_or_default()
}

// ============================================================================
// 2. Zero-Alloc Atomic Live Inference Telemetry Registry (Betelgeuse Schema v1)
// ============================================================================

#[derive(Clone, Debug)]
pub struct RecentRequestMetric {
    pub id: u64,
    pub finished_at_unix_s: u64,
    pub prompt_tokens: u64,
    pub cached_prompt_tokens: u64,
    pub generated_tokens: u64,
    pub prompt_ms: u64,
    pub gen_ms: u64,
    pub prompt_tps: f64,
    pub gen_tps: f64,
    pub speculative: bool,
    pub finish_reason: String,
}

struct RecentRequestRing {
    slots: [Option<RecentRequestMetric>; 16],
    next: usize,
    count: usize,
}

impl RecentRequestRing {
    fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
            next: 0,
            count: 0,
        }
    }

    fn push(&mut self, item: RecentRequestMetric) {
        self.slots[self.next] = Some(item);
        self.next = (self.next + 1) % 16;
        if self.count < 16 {
            self.count += 1;
        }
    }

    fn update_last_finish_reason(&mut self, finish_reason: &str) {
        if self.count > 0 {
            let last_idx = (self.next + 15) % 16;
            if let Some(ref mut m) = self.slots[last_idx] {
                m.finish_reason.clear();
                m.finish_reason.push_str(finish_reason);
            }
        }
    }

    fn snapshot(&self) -> Vec<RecentRequestMetric> {
        let mut out = Vec::with_capacity(self.count);
        let start = (self.next + 16 - self.count) % 16;
        for i in 0..self.count {
            if let Some(ref m) = self.slots[(start + i) % 16] {
                out.push(m.clone());
            }
        }
        out
    }
}

#[derive(Clone, Debug)]
struct TelemetryMeta {
    model_name: String,
    model_arch: String,
    is_moe: bool,
    context_capacity: u32,
    kv_format: String,
    spec_method: String,
}

impl Default for TelemetryMeta {
    fn default() -> Self {
        Self {
            model_name: String::new(),
            model_arch: String::new(),
            is_moe: false,
            context_capacity: 0,
            kv_format: "k8v4".to_string(),
            spec_method: "none".to_string(),
        }
    }
}

pub struct LiveInferenceTelemetry {
    started_at: Instant,
    server_port: AtomicU32,
    active_requests: AtomicU32,
    queued_requests: AtomicU32,
    total_requests: AtomicU64,
    meta: RwLock<TelemetryMeta>,

    // Performance counters
    prompt_tokens_total: AtomicU64,
    prompt_tokens_cached_total: AtomicU64,
    generated_tokens_total: AtomicU64,
    prompt_ms_total: AtomicU64,
    gen_ms_total: AtomicU64,
    last_prompt_tps_bits: AtomicU64,
    last_gen_tps_bits: AtomicU64,
    rolling_gen_tps_bits: AtomicU64,
    ordinary_decode_tps_bits: AtomicU64,
    speculative_decode_tps_bits: AtomicU64,

    // KV cache tiers
    kv_gpu_bytes: AtomicU64,
    kv_host_bytes: AtomicU64,
    kv_basin_cold_bytes: AtomicU64,
    kv_active_tokens: AtomicU64,

    // MoE experts
    moe_resident_slots: AtomicU32,
    moe_total_experts: AtomicU32,
    moe_perm_slots: AtomicU32,
    moe_hits: AtomicU64,
    moe_misses: AtomicU64,
    moe_oracle_prefetches: AtomicU64,

    // Speculative decoding
    spec_last_width: AtomicU32,
    spec_drafted_tokens: AtomicU64,
    spec_accepted_tokens: AtomicU64,
    spec_rounds: AtomicU64,
    spec_proposal_ms_total: AtomicU64,
    spec_verify_ms_total: AtomicU64,
    ngram_cache_bytes: AtomicU64,

    recent: Mutex<RecentRequestRing>,
}

static GLOBAL_TELEMETRY: OnceLock<LiveInferenceTelemetry> = OnceLock::new();

pub fn global_telemetry() -> &'static LiveInferenceTelemetry {
    GLOBAL_TELEMETRY.get_or_init(LiveInferenceTelemetry::new)
}

#[inline]
fn store_f64(atom: &AtomicU64, val: f64) {
    let clean = if val.is_finite() { val } else { 0.0 };
    atom.store(clean.to_bits(), Ordering::Relaxed);
}

#[inline]
fn load_f64(atom: &AtomicU64) -> f64 {
    let v = f64::from_bits(atom.load(Ordering::Relaxed));
    if v.is_finite() { v } else { 0.0 }
}

impl Default for LiveInferenceTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveInferenceTelemetry {
    pub fn new() -> Self {
        Self {
            started_at: Instant::now(),
            server_port: AtomicU32::new(0),
            active_requests: AtomicU32::new(0),
            queued_requests: AtomicU32::new(0),
            total_requests: AtomicU64::new(0),
            meta: RwLock::new(TelemetryMeta::default()),
            prompt_tokens_total: AtomicU64::new(0),
            prompt_tokens_cached_total: AtomicU64::new(0),
            generated_tokens_total: AtomicU64::new(0),
            prompt_ms_total: AtomicU64::new(0),
            gen_ms_total: AtomicU64::new(0),
            last_prompt_tps_bits: AtomicU64::new(0.0f64.to_bits()),
            last_gen_tps_bits: AtomicU64::new(0.0f64.to_bits()),
            rolling_gen_tps_bits: AtomicU64::new(0.0f64.to_bits()),
            ordinary_decode_tps_bits: AtomicU64::new(0.0f64.to_bits()),
            speculative_decode_tps_bits: AtomicU64::new(0.0f64.to_bits()),
            kv_gpu_bytes: AtomicU64::new(0),
            kv_host_bytes: AtomicU64::new(0),
            kv_basin_cold_bytes: AtomicU64::new(0),
            kv_active_tokens: AtomicU64::new(0),
            moe_resident_slots: AtomicU32::new(0),
            moe_total_experts: AtomicU32::new(0),
            moe_perm_slots: AtomicU32::new(0),
            moe_hits: AtomicU64::new(0),
            moe_misses: AtomicU64::new(0),
            moe_oracle_prefetches: AtomicU64::new(0),
            spec_last_width: AtomicU32::new(0),
            spec_drafted_tokens: AtomicU64::new(0),
            spec_accepted_tokens: AtomicU64::new(0),
            spec_rounds: AtomicU64::new(0),
            spec_proposal_ms_total: AtomicU64::new(0),
            spec_verify_ms_total: AtomicU64::new(0),
            ngram_cache_bytes: AtomicU64::new(0),
            recent: Mutex::new(RecentRequestRing::new()),
        }
    }

    pub fn set_server_port(&self, port: u16) {
        self.server_port.store(port as u32, Ordering::Relaxed);
    }

    pub fn set_model_info(&self, name: &str, arch: &str, is_moe: bool, context_capacity: u32) {
        if let Ok(mut m) = self.meta.write() {
            m.model_name = name.to_string();
            m.model_arch = arch.to_string();
            m.is_moe = is_moe;
            m.context_capacity = context_capacity;
        }
    }

    pub fn set_kv_format(&self, format: &str) {
        if let Ok(mut m) = self.meta.write() {
            m.kv_format = format.to_string();
        }
    }

    pub fn set_spec_method(&self, method: &str) {
        if let Ok(mut m) = self.meta.write() {
            m.spec_method = method.to_string();
        }
    }

    pub fn spec_method(&self) -> String {
        self.meta
            .read()
            .map(|m| m.spec_method.clone())
            .unwrap_or_else(|_| "none".to_string())
    }

    pub fn request_started(&self) {
        self.active_requests.fetch_add(1, Ordering::AcqRel);
    }

    pub fn request_finished(&self) {
        let mut cur = self.active_requests.load(Ordering::Acquire);
        loop {
            let next = cur.saturating_sub(1);
            match self.active_requests.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn set_queued_requests(&self, queued: u32) {
        self.queued_requests.store(queued, Ordering::Relaxed);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_request(
        &self,
        prompt_tokens: u64,
        cached_prompt_tokens: u64,
        generated_tokens: u64,
        prompt_ms: u64,
        gen_ms: u64,
        speculative: bool,
        finish_reason: &str,
    ) {
        let req_id = self.total_requests.fetch_add(1, Ordering::Relaxed) + 1;
        self.prompt_tokens_total
            .fetch_add(prompt_tokens, Ordering::Relaxed);
        self.prompt_tokens_cached_total
            .fetch_add(cached_prompt_tokens, Ordering::Relaxed);
        self.generated_tokens_total
            .fetch_add(generated_tokens, Ordering::Relaxed);
        self.prompt_ms_total.fetch_add(prompt_ms, Ordering::Relaxed);
        self.gen_ms_total.fetch_add(gen_ms, Ordering::Relaxed);

        let prompt_tps = if prompt_ms > 0 {
            (prompt_tokens as f64) * 1000.0 / (prompt_ms as f64)
        } else {
            0.0
        };
        let gen_tps = if gen_ms > 0 {
            (generated_tokens as f64) * 1000.0 / (gen_ms as f64)
        } else {
            0.0
        };

        if prompt_tps > 0.0 {
            store_f64(&self.last_prompt_tps_bits, prompt_tps);
        }
        if gen_tps > 0.0 {
            store_f64(&self.last_gen_tps_bits, gen_tps);
            let prev_rolling = load_f64(&self.rolling_gen_tps_bits);
            let next_rolling = if prev_rolling > 0.0 {
                prev_rolling * 0.7 + gen_tps * 0.3
            } else {
                gen_tps
            };
            store_f64(&self.rolling_gen_tps_bits, next_rolling);

            if speculative {
                let prev_spec = load_f64(&self.speculative_decode_tps_bits);
                let next_spec = if prev_spec > 0.0 {
                    prev_spec * 0.7 + gen_tps * 0.3
                } else {
                    gen_tps
                };
                store_f64(&self.speculative_decode_tps_bits, next_spec);
            } else {
                let prev_ord = load_f64(&self.ordinary_decode_tps_bits);
                let next_ord = if prev_ord > 0.0 {
                    prev_ord * 0.7 + gen_tps * 0.3
                } else {
                    gen_tps
                };
                store_f64(&self.ordinary_decode_tps_bits, next_ord);
            }
        }

        let finished_at_unix_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        if let Ok(mut ring) = self.recent.lock() {
            ring.push(RecentRequestMetric {
                id: req_id,
                finished_at_unix_s,
                prompt_tokens,
                cached_prompt_tokens,
                generated_tokens,
                prompt_ms,
                gen_ms,
                prompt_tps,
                gen_tps,
                speculative,
                finish_reason: finish_reason.to_string(),
            });
        }
    }

    pub fn override_last_finish_reason(&self, finish_reason: &str) {
        if let Ok(mut ring) = self.recent.lock() {
            ring.update_last_finish_reason(finish_reason);
        }
    }

    pub fn set_decode_tps_baselines(&self, ordinary_tps: f64, speculative_tps: f64) {
        store_f64(&self.ordinary_decode_tps_bits, ordinary_tps);
        store_f64(&self.speculative_decode_tps_bits, speculative_tps);
    }

    pub fn update_kv_cache(
        &self,
        gpu_bytes: u64,
        host_bytes: u64,
        basin_cold_bytes: u64,
        active_tokens: u64,
    ) {
        self.kv_gpu_bytes.store(gpu_bytes, Ordering::Relaxed);
        self.kv_host_bytes.store(host_bytes, Ordering::Relaxed);
        self.kv_basin_cold_bytes
            .store(basin_cold_bytes, Ordering::Relaxed);
        self.kv_active_tokens
            .store(active_tokens, Ordering::Relaxed);
    }

    pub fn update_moe_config(&self, resident_slots: u32, total_experts: u32, perm_slots: u32) {
        self.moe_resident_slots
            .store(resident_slots, Ordering::Relaxed);
        self.moe_total_experts
            .store(total_experts, Ordering::Relaxed);
        self.moe_perm_slots.store(perm_slots, Ordering::Relaxed);
    }

    pub fn record_moe_stats(
        &self,
        hits_delta: u64,
        misses_delta: u64,
        oracle_prefetches_delta: u64,
    ) {
        if hits_delta > 0 {
            self.moe_hits.fetch_add(hits_delta, Ordering::Relaxed);
        }
        if misses_delta > 0 {
            self.moe_misses.fetch_add(misses_delta, Ordering::Relaxed);
        }
        if oracle_prefetches_delta > 0 {
            self.moe_oracle_prefetches
                .fetch_add(oracle_prefetches_delta, Ordering::Relaxed);
        }
    }

    pub fn record_speculative_round(
        &self,
        width: u32,
        drafted: u64,
        accepted: u64,
        proposal_ms: u64,
        verify_ms: u64,
    ) {
        self.spec_last_width.store(width, Ordering::Relaxed);
        self.spec_drafted_tokens
            .fetch_add(drafted, Ordering::Relaxed);
        self.spec_accepted_tokens
            .fetch_add(accepted, Ordering::Relaxed);
        self.spec_rounds.fetch_add(1, Ordering::Relaxed);
        self.spec_proposal_ms_total
            .fetch_add(proposal_ms, Ordering::Relaxed);
        self.spec_verify_ms_total
            .fetch_add(verify_ms, Ordering::Relaxed);
    }

    pub fn set_ngram_cache_bytes(&self, bytes: u64) {
        self.ngram_cache_bytes.store(bytes, Ordering::Relaxed);
    }

    /// Emits Betelgeuse `schema_version: 1` JSON telemetry payload using the lock-free
    /// cached hardware snapshot (zero subprocess spawns, non-blocking even during long prefills).
    pub fn to_betelgeuse_json(&self) -> String {
        let hw = live_hardware_snapshot();
        self.to_betelgeuse_json_with_hw(&hw)
    }

    pub fn to_betelgeuse_json_with_hw(&self, hw: &LiveHardwareSnapshot) -> String {
        let meta = self
            .meta
            .read()
            .map(|m| m.clone())
            .unwrap_or_default();

        let active_reqs = self.active_requests.load(Ordering::Relaxed);
        let queued_reqs = self.queued_requests.load(Ordering::Relaxed);
        let total_reqs = self.total_requests.load(Ordering::Relaxed);
        let state_str = if active_reqs > 0 { "processing" } else { "idle" };
        let uptime_s = self.started_at.elapsed().as_secs();
        let port = self.server_port.load(Ordering::Relaxed);
        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        let prompt_toks = self.prompt_tokens_total.load(Ordering::Relaxed);
        let prompt_cached = self.prompt_tokens_cached_total.load(Ordering::Relaxed);
        let gen_toks = self.generated_tokens_total.load(Ordering::Relaxed);
        let prompt_ms = self.prompt_ms_total.load(Ordering::Relaxed);
        let gen_ms = self.gen_ms_total.load(Ordering::Relaxed);
        let last_prompt_tps = load_f64(&self.last_prompt_tps_bits);
        let last_gen_tps = load_f64(&self.last_gen_tps_bits);
        let rolling_gen_tps = load_f64(&self.rolling_gen_tps_bits);
        let ordinary_tps = load_f64(&self.ordinary_decode_tps_bits);
        let spec_tps = load_f64(&self.speculative_decode_tps_bits);

        let kv_gpu = self.kv_gpu_bytes.load(Ordering::Relaxed);
        let kv_host = self.kv_host_bytes.load(Ordering::Relaxed);
        let kv_cold = self.kv_basin_cold_bytes.load(Ordering::Relaxed);
        let kv_total = kv_gpu.saturating_add(kv_host).saturating_add(kv_cold);
        let kv_active = self.kv_active_tokens.load(Ordering::Relaxed);

        let ctx_util = if meta.context_capacity > 0 {
            ((kv_active as f64) * 100.0 / (meta.context_capacity as f64)).clamp(0.0, 100.0)
        } else {
            0.0
        };

        let vram_util = if hw.vram_total_bytes > 0 {
            ((hw.vram_used_bytes as f64) * 100.0 / (hw.vram_total_bytes as f64)).clamp(0.0, 100.0)
        } else {
            0.0
        };
        let ram_util = if hw.ram_total_bytes > 0 {
            ((hw.ram_used_bytes as f64) * 100.0 / (hw.ram_total_bytes as f64)).clamp(0.0, 100.0)
        } else {
            0.0
        };

        let moe_res = self.moe_resident_slots.load(Ordering::Relaxed);
        let moe_tot = self.moe_total_experts.load(Ordering::Relaxed);
        let moe_perm = self.moe_perm_slots.load(Ordering::Relaxed);
        let moe_hits = self.moe_hits.load(Ordering::Relaxed);
        let moe_misses = self.moe_misses.load(Ordering::Relaxed);
        let moe_oracle = self.moe_oracle_prefetches.load(Ordering::Relaxed);
        let moe_lookups = moe_hits.saturating_add(moe_misses);
        let moe_hit_rate = if moe_lookups > 0 {
            (moe_hits as f64) / (moe_lookups as f64)
        } else {
            0.0
        };

        let spec_width = self.spec_last_width.load(Ordering::Relaxed);
        let spec_drafted = self.spec_drafted_tokens.load(Ordering::Relaxed);
        let spec_accepted = self.spec_accepted_tokens.load(Ordering::Relaxed);
        let spec_rounds = self.spec_rounds.load(Ordering::Relaxed);
        let spec_prop_ms = self.spec_proposal_ms_total.load(Ordering::Relaxed);
        let spec_ver_ms = self.spec_verify_ms_total.load(Ordering::Relaxed);
        let ngram_bytes = self.ngram_cache_bytes.load(Ordering::Relaxed);
        let spec_active = !meta.spec_method.eq_ignore_ascii_case("none") && !meta.spec_method.is_empty();
        let acceptance_rate = if spec_drafted > 0 {
            ((spec_accepted as f64) / (spec_drafted as f64)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let speedup_over_ordinary = if ordinary_tps > 0.0 && spec_tps > 0.0 {
            spec_tps / ordinary_tps
        } else {
            1.0
        };

        let power_w = if hw.power_w.is_finite() { hw.power_w } else { 0.0 };
        let cpu_util = if hw.cpu_util_pct.is_finite() {
            hw.cpu_util_pct
        } else {
            0.0
        };

        let recent_list = self
            .recent
            .lock()
            .map(|r| r.snapshot())
            .unwrap_or_default();
        let mut recent_json = String::from("[");
        for (i, r) in recent_list.iter().enumerate() {
            if i > 0 {
                recent_json.push(',');
            }
            recent_json.push_str(&format!(
                "{{\"id\":{},\"finished_at_unix_s\":{},\"prompt_tokens\":{},\"cached_prompt_tokens\":{},\"generated_tokens\":{},\"prompt_ms\":{},\"gen_ms\":{},\"prompt_tps\":{:.2},\"gen_tps\":{:.2},\"speculative\":{},\"finish_reason\":{}}}",
                r.id,
                r.finished_at_unix_s,
                r.prompt_tokens,
                r.cached_prompt_tokens,
                r.generated_tokens,
                r.prompt_ms,
                r.gen_ms,
                if r.prompt_tps.is_finite() { r.prompt_tps } else { 0.0 },
                if r.gen_tps.is_finite() { r.gen_tps } else { 0.0 },
                r.speculative,
                json_escape_str(&r.finish_reason),
            ));
        }
        recent_json.push(']');

        format!(
            "{{\"schema_version\":1,\"timestamp_unix_ms\":{},\
\"server\":{{\"state\":{},\"uptime_seconds\":{},\"pid\":{},\"port\":{},\"version\":{},\"active_requests\":{},\"queued_requests\":{},\"total_requests\":{}}},\
\"model\":{{\"name\":{},\"arch\":{},\"is_moe\":{},\"context_capacity\":{}}},\
\"performance\":{{\"prompt_tokens_total\":{},\"prompt_tokens_cached_total\":{},\"generated_tokens_total\":{},\"prompt_ms_total\":{},\"gen_ms_total\":{},\"last_prompt_tps\":{:.2},\"last_gen_tps\":{:.2},\"rolling_gen_tps\":{:.2},\"ordinary_decode_tps\":{:.2},\"speculative_decode_tps\":{:.2}}},\
\"context\":{{\"active_tokens\":{},\"capacity\":{},\"utilization_percent\":{:.2}}},\
\"memory\":{{\
\"vram\":{{\"total_bytes\":{},\"used_bytes\":{},\"free_bytes\":{},\"utilization_percent\":{:.2}}},\
\"system_ram\":{{\"total_bytes\":{},\"used_bytes\":{},\"available_bytes\":{},\"swap_total_bytes\":{},\"swap_used_bytes\":{},\"utilization_percent\":{:.2}}},\
\"kv_cache\":{{\"format\":{},\"gpu_bytes\":{},\"host_bytes\":{},\"basin_cold_bytes\":{},\"total_bytes\":{},\"active_tokens\":{}}}\
}},\
\"experts\":{{\"resident_slots\":{},\"total_experts\":{},\"perm_slots\":{},\"hits\":{},\"misses\":{},\"hit_rate\":{:.4},\"oracle_prefetches\":{}}},\
\"hardware\":{{\
\"gpu\":{{\"available\":{},\"name\":{},\"backend\":{},\"vram_total_bytes\":{},\"vram_used_bytes\":{},\"vram_free_bytes\":{},\"utilization_percent\":{},\"memory_utilization_percent\":{},\"temperature_c\":{},\"power_w\":{:.2},\"pcie_tx_kib_s\":{},\"pcie_rx_kib_s\":{}}},\
\"cpu_utilization_percent\":{:.2}\
}},\
\"speculative\":{{\"method\":{},\"active\":{},\"last_width\":{},\"drafted_tokens\":{},\"accepted_tokens\":{},\"rounds\":{},\"acceptance_rate\":{:.4},\"speedup_over_ordinary\":{:.4},\"proposal_ms_total\":{},\"verify_ms_total\":{},\"ngram_cache_bytes\":{}}},\
\"recent_requests\":{}\
}}",
            ts_ms,
            // server
            json_escape_str(state_str),
            uptime_s,
            std::process::id(),
            port,
            json_escape_str(env!("CARGO_PKG_VERSION")),
            active_reqs,
            queued_reqs,
            total_reqs,
            // model
            json_escape_str(&meta.model_name),
            json_escape_str(&meta.model_arch),
            meta.is_moe,
            meta.context_capacity,
            // performance
            prompt_toks,
            prompt_cached,
            gen_toks,
            prompt_ms,
            gen_ms,
            last_prompt_tps,
            last_gen_tps,
            rolling_gen_tps,
            ordinary_tps,
            spec_tps,
            // context
            kv_active,
            meta.context_capacity,
            ctx_util,
            // memory.vram
            hw.vram_total_bytes,
            hw.vram_used_bytes,
            hw.vram_free_bytes,
            vram_util,
            // memory.system_ram
            hw.ram_total_bytes,
            hw.ram_used_bytes,
            hw.ram_avail_bytes,
            hw.swap_total_bytes,
            hw.swap_used_bytes,
            ram_util,
            // memory.kv_cache
            json_escape_str(&meta.kv_format),
            kv_gpu,
            kv_host,
            kv_cold,
            kv_total,
            kv_active,
            // experts
            moe_res,
            moe_tot,
            moe_perm,
            moe_hits,
            moe_misses,
            moe_hit_rate,
            moe_oracle,
            // hardware
            hw.available,
            json_escape_str(&hw.name),
            json_escape_str(&hw.backend),
            hw.vram_total_bytes,
            hw.vram_used_bytes,
            hw.vram_free_bytes,
            hw.gpu_util_pct,
            hw.gpu_mem_util_pct,
            hw.temperature_c,
            power_w,
            hw.pcie_tx_kib_s,
            hw.pcie_rx_kib_s,
            cpu_util,
            // speculative
            json_escape_str(&meta.spec_method),
            spec_active,
            spec_width,
            spec_drafted,
            spec_accepted,
            spec_rounds,
            acceptance_rate,
            speedup_over_ordinary,
            spec_prop_ms,
            spec_ver_ms,
            ngram_bytes,
            // recent_requests
            recent_json,
        )
    }
}

fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// ============================================================================
// 3. PID-Port Local Endpoint Discovery (`EndpointRegistryGuard`)
// ============================================================================

pub fn endpoints_dir() -> PathBuf {
    #[cfg(unix)]
    {
        if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("nanojsllm").join("endpoints");
            }
        }
        extern "C" {
            fn geteuid() -> u32;
        }
        let uid = unsafe { geteuid() };
        std::env::temp_dir()
            .join(format!("nanojsllm-u{}", uid))
            .join("endpoints")
    }
    #[cfg(not(unix))]
    {
        std::env::temp_dir().join("nanojsllm").join("endpoints")
    }
}

/// RAII guard that atomically registers `<endpoints_dir>/<pid>-<port>.url`
/// on server start and unlinks it cleanly on `Drop`.
#[derive(Debug)]
pub struct EndpointRegistryGuard {
    path: PathBuf,
    url: String,
    port: u16,
}

impl EndpointRegistryGuard {
    pub fn register(port: u16) -> io::Result<Self> {
        Self::register_in(&endpoints_dir(), std::process::id(), port)
    }

    pub fn register_in(dir: &Path, pid: u32, port: u16) -> io::Result<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
            if let Some(parent) = dir.parent() {
                if parent.file_name().and_then(|s| s.to_str()).map_or(false, |n| n.starts_with("nanojsllm")) {
                    let _ = fs::DirBuilder::new().recursive(true).mode(0o700).create(parent);
                    let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
                }
            }
            fs::DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
            let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
        }
        #[cfg(not(unix))]
        {
            fs::create_dir_all(dir)?;
        }
        let target = dir.join(format!("{}-{}.url", pid, port));
        let seq = ENDPOINT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(".{}-{}.{}.tmp", pid, port, seq));
        let url = format!("http://127.0.0.1:{}", port);
        let payload = format!("{}\n", url);
        {
            use std::io::Write;
            let mut opts = fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut f = opts.open(&tmp)?;
            f.write_all(payload.as_bytes())?;
        }
        if let Err(e) = crate::supervisor::atomic_replace(&tmp, &target) {
            let _ = fs::remove_file(&tmp);
            return Err(io::Error::new(io::ErrorKind::Other, e));
        }
        Ok(Self {
            path: target,
            url,
            port,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    pub fn port(&self) -> u16 {
        self.port
    }
}

impl Drop for EndpointRegistryGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Discovers live local NanoJSLLM HTTP endpoints from `<temp_dir>/nanojsllm/endpoints/*.url`,
/// automatically pruning stale files whose owning PID is no longer alive.
pub fn discover_local_endpoints() -> Vec<String> {
    discover_local_endpoints_in(&endpoints_dir())
}

pub fn discover_local_endpoints_in(dir: &Path) -> Vec<String> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for ent in rd.flatten() {
        let is_regular = ent.file_type().map(|t| t.is_file()).unwrap_or(false);
        if !is_regular {
            continue;
        }
        let path = ent.path();
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname.starts_with('.') {
            continue;
        }
        let Some(stem) = fname.strip_suffix(".url") else {
            continue;
        };
        let Some((pid_s, port_s)) = stem.split_once('-') else {
            continue;
        };
        let (Ok(pid), Ok(port)) = (pid_s.parse::<u32>(), port_s.parse::<u16>()) else {
            continue;
        };
        if port == 0 || !is_pid_alive(pid) {
            let _ = fs::remove_file(&path);
            continue;
        }
        if let Ok(f) = fs::File::open(&path) {
            use std::io::Read;
            let mut buf = Vec::with_capacity(64);
            if f.take(256).read_to_end(&mut buf).is_ok() {
                if let Ok(raw) = String::from_utf8(buf) {
                    let url = raw.trim().to_string();
                    if url.starts_with("http://127.0.0.1:") || url.starts_with("http://localhost:") {
                        found.push(url);
                    }
                }
            }
        }
    }
    found.sort();
    found.dedup();
    found
}

#[cfg(windows)]
fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 || pid > i32::MAX as u32 {
        return false;
    }
    if pid == std::process::id() {
        return true;
    }
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const STILL_ACTIVE: u32 = 259;
    const ERROR_ACCESS_DENIED: u32 = 5;
    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(desired_access: u32, inherit_handle: i32, process_id: u32) -> *mut c_void;
        fn GetExitCodeProcess(h_process: *mut c_void, exit_code: *mut u32) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return GetLastError() == ERROR_ACCESS_DENIED;
        }
        let mut code: u32 = 0;
        let ok = GetExitCodeProcess(h, &mut code);
        CloseHandle(h);
        ok != 0 && code == STILL_ACTIVE
    }
}

#[cfg(unix)]
fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 || pid > i32::MAX as u32 {
        return false;
    }
    if pid == std::process::id() {
        return true;
    }
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    let rc = unsafe { kill(pid as i32, 0) };
    if rc == 0 {
        return true;
    }
    matches!(io::Error::last_os_error().raw_os_error(), Some(1))
}

#[cfg(not(any(windows, unix)))]
fn is_pid_alive(pid: u32) -> bool {
    pid == std::process::id()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_hardware_snapshot_reports_host_ram_and_nvml_gpu() {
        let snap = live_hardware_snapshot();
        assert!(
            snap.ram_total_bytes > 0,
            "expected non-zero host RAM bytes, got {:?}",
            snap
        );
        assert!(snap.ram_avail_bytes <= snap.ram_total_bytes);
        // On hosts with NVIDIA driver / RTX GPU, NVML should report available == true & VRAM > 0.
        let (has_cuda, _, _) = detect_gpu_runtime_flags();
        if has_cuda {
            assert!(
                snap.available && snap.vram_total_bytes > 0,
                "expected NVML GPU info on CUDA-capable host, got {:?}",
                snap
            );
            assert_eq!(snap.backend, "nvml");
            assert!(!snap.name.is_empty());
        }
    }

    #[test]
    fn live_inference_telemetry_atomics_and_betelgeuse_schema_v1() {
        let tel = LiveInferenceTelemetry::new();
        tel.set_server_port(18080);
        tel.set_model_info("Qwen3-30B-A3B", "qwen3moe", true, 32768);
        tel.set_kv_format("k8v4");
        tel.set_spec_method("dflash2");

        tel.request_started();
        tel.set_queued_requests(2);
        tel.update_kv_cache(512 * 1024 * 1024, 128 * 1024 * 1024, 64 * 1024 * 1024, 4096);
        tel.update_moe_config(32, 128, 8);
        tel.record_moe_stats(90, 10, 24);
        tel.record_speculative_round(4, 20, 15, 12, 35);
        tel.set_ngram_cache_bytes(2 * 1024 * 1024);
        tel.record_request(1024, 512, 100, 250, 2000, false, "stop"); // ordinary 50 tok/s
        tel.record_request(256, 128, 120, 100, 1000, true, "stop"); // speculative 120 tok/s
        tel.request_finished();

        let hw = LiveHardwareSnapshot {
            available: true,
            name: "NVIDIA GeForce RTX 4070 SUPER".to_string(),
            backend: "nvml".to_string(),
            vram_total_bytes: 12 * 1024 * 1024 * 1024,
            vram_used_bytes: 4 * 1024 * 1024 * 1024,
            vram_free_bytes: 8 * 1024 * 1024 * 1024,
            gpu_util_pct: 84,
            gpu_mem_util_pct: 61,
            temperature_c: 64,
            power_w: 185.5,
            pcie_tx_kib_s: 42000,
            pcie_rx_kib_s: 128000,
            cpu_util_pct: 23.5,
            ram_total_bytes: 32 * 1024 * 1024 * 1024,
            ram_used_bytes: 16 * 1024 * 1024 * 1024,
            ram_avail_bytes: 16 * 1024 * 1024 * 1024,
            swap_total_bytes: 4 * 1024 * 1024 * 1024,
            swap_used_bytes: 1024 * 1024,
        };

        let json = tel.to_betelgeuse_json_with_hw(&hw);
        assert!(json.contains("\"schema_version\":1"));
        assert!(json.contains("\"state\":\"idle\""));
        assert!(json.contains("\"port\":18080"));
        assert!(json.contains("\"name\":\"Qwen3-30B-A3B\""));
        assert!(json.contains("\"is_moe\":true"));
        assert!(json.contains("\"pcie_tx_kib_s\":42000"));
        assert!(json.contains("\"pcie_rx_kib_s\":128000"));
        assert!(json.contains("\"acceptance_rate\":0.7500"));
        assert!(json.contains("\"speedup_over_ordinary\":2.4000"));
        assert!(json.contains("\"kv_cache\":{\"format\":\"k8v4\""));
        assert!(json.contains("\"experts\":{\"resident_slots\":32,\"total_experts\":128,\"perm_slots\":8,\"hits\":90,\"misses\":10,\"hit_rate\":0.9000,\"oracle_prefetches\":24}"));
        assert!(json.contains("\"method\":\"dflash2\""));
        assert!(json.contains("\"active\":true"));
        assert!(json.contains("\"recent_requests\":[{\"id\":1,"));

        // Verify ring buffer caps at 16 entries cleanly and supports tool_calls finish_reason override
        for _ in 0..20 {
            tel.record_request(10, 0, 5, 10, 50, true, "length");
        }
        tel.override_last_finish_reason("tool_calls");
        let snap16 = tel.recent.lock().unwrap().snapshot();
        assert_eq!(snap16.len(), 16);
        assert_eq!(snap16.last().unwrap().finish_reason, "tool_calls");

        // Smoke test global_telemetry().to_betelgeuse_json()
        let global_json = global_telemetry().to_betelgeuse_json();
        assert!(global_json.contains("\"schema_version\":1"));
    }

    #[test]
    fn endpoint_registry_guard_atomic_create_discover_prune_and_drop() {
        let dir = std::env::temp_dir().join(format!(
            "nano_ep_test_{}_{}",
            std::process::id(),
            ENDPOINT_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // Plant a stale dead-PID endpoint file to verify automatic pruning
        let dead_file = dir.join("99999996-45555.url");
        fs::write(&dead_file, b"http://127.0.0.1:45555\n").unwrap();
        assert!(dead_file.exists());

        let guard = EndpointRegistryGuard::register_in(&dir, std::process::id(), 48123).unwrap();
        assert!(guard.path().exists());
        assert_eq!(guard.port(), 48123);
        assert_eq!(guard.url(), "http://127.0.0.1:48123");
        let content = fs::read_to_string(guard.path()).unwrap();
        assert_eq!(content, "http://127.0.0.1:48123\n");

        let discovered = discover_local_endpoints_in(&dir);
        assert_eq!(discovered, vec!["http://127.0.0.1:48123".to_string()]);
        assert!(
            !dead_file.exists(),
            "stale dead-PID endpoint file should have been pruned"
        );

        let guard_path = guard.path().to_path_buf();
        drop(guard);
        assert!(
            !guard_path.exists(),
            "endpoint file should be unlinked on Drop"
        );
        assert!(discover_local_endpoints_in(&dir).is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn is_pid_alive_rejects_zero_and_sign_wrap_u32_max() {
        assert!(!is_pid_alive(0));
        assert!(!is_pid_alive(u32::MAX));
        assert!(!is_pid_alive((i32::MAX as u32) + 1));
        assert!(is_pid_alive(std::process::id()));
    }
}
