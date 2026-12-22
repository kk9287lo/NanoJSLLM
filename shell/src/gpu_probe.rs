//! Zero-dependency native OS GPU hardware probe (CUDA / Vulkan DLL availability + real VRAM telemetry).

use std::path::Path;
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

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

fn probe_gpu_uncached() -> GpuInfo {
    #[cfg(windows)]
    let (has_cuda, has_vulkan, has_dx12) = {
        let sys = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".to_string());
        let s32 = Path::new(&sys).join("System32");
        (
            s32.join("nvcuda.dll").is_file(),
            s32.join("vulkan-1.dll").is_file(),
            s32.join("d3d12.dll").is_file(),
        )
    };
    #[cfg(not(windows))]
    let (has_cuda, has_vulkan, has_dx12) = {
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
    };

    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    if let Ok(out) = cmd.output() {
        if out.status.success() {
            let txt = String::from_utf8_lossy(&out.stdout);
            if let Some(line) = txt.lines().next() {
                let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                if parts.len() >= 5 {
                    return GpuInfo {
                        name: parts[0].to_string(),
                        vram_total_mb: parts[1].parse().unwrap_or(0),
                        vram_used_mb: parts[2].parse().unwrap_or(0),
                        vram_free_mb: parts[3].parse().unwrap_or(0),
                        util_pct: parts[4].parse().unwrap_or(0),
                        has_cuda,
                        has_vulkan,
                        has_dx12,
                    };
                }
            }
        }
    }

    // Linux AMD / Intel DRM sysfs telemetry (zero external tools required)
    #[cfg(target_os = "linux")]
    if let Ok(rd) = std::fs::read_dir("/sys/class/drm") {
        for ent in rd.flatten() {
            let fname = ent.file_name();
            let sname = fname.to_string_lossy();
            if !sname.starts_with("card") || sname.contains('-') {
                continue;
            }
            let dev = ent.path().join("device");
            let vram_tot = std::fs::read_to_string(dev.join("mem_info_vram_total"))
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .map(|b| b / (1024 * 1024))
                .unwrap_or(0);
            if vram_tot == 0 {
                continue;
            }
            let vram_used = std::fs::read_to_string(dev.join("mem_info_vram_used"))
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .map(|b| b / (1024 * 1024))
                .unwrap_or(0);
            let util_pct = std::fs::read_to_string(dev.join("gpu_busy_percent"))
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(0);
            let vendor = std::fs::read_to_string(dev.join("vendor"))
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            let name = std::fs::read_to_string(dev.join("product_name"))
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| match vendor.as_str() {
                    "0x1002" => "AMD Radeon GPU (Linux DRM)".to_string(),
                    "0x8086" => "Intel Arc/Xe GPU (Linux DRM)".to_string(),
                    "0x10de" => "NVIDIA GPU (Linux DRM)".to_string(),
                    _ => format!("Linux DRM GPU ({})", sname),
                });
            return GpuInfo {
                name,
                vram_total_mb: vram_tot,
                vram_used_mb: vram_used,
                vram_free_mb: vram_tot.saturating_sub(vram_used),
                util_pct,
                has_cuda,
                has_vulkan,
                has_dx12,
            };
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
                    tot_ram.saturating_mul(75) / 100
                } else {
                    0
                };
                let vram_free = if is_apple_silicon {
                    avail_ram.min(vram_tot)
                } else {
                    0
                };
                return GpuInfo {
                    name: format!("{} (Metal)", gpu_name),
                    vram_total_mb: vram_tot,
                    vram_used_mb: vram_tot.saturating_sub(vram_free),
                    vram_free_mb: vram_free,
                    util_pct: 0,
                    has_cuda: false,
                    has_vulkan,
                    has_dx12: false,
                };
            }
        }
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
