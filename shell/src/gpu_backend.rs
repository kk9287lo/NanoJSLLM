//! Unified Multi-Backend GPU Compute Selector (`Cuda` -> `Metal` -> `Vulkan` -> `Cpu`).
//!
//! Zero external crates. Automatically probes and ranks available native GPU compute runtimes.

use crate::cuda_gpu;
use crate::metal_gpu;
use crate::simd;
use crate::vulkan_gpu;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuBackendKind {
    Cuda,
    Metal,
    Vulkan,
    Cpu,
}

impl GpuBackendKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Metal => "metal",
            Self::Vulkan => "vulkan",
            Self::Cpu => "cpu",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cuda" | "nvidia" => Some(Self::Cuda),
            "metal" | "apple" => Some(Self::Metal),
            "vulkan" | "vk" | "amd" | "intel" => Some(Self::Vulkan),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BackendSummary {
    pub kind: GpuBackendKind,
    pub device_name: String,
    pub vram_mb: usize,
    pub features: String,
}

/// Enumerate every available native compute backend on this host in priority order.
pub fn list_available_backends() -> Vec<BackendSummary> {
    let mut out = Vec::new();
    if let Some(rt) = cuda_gpu::get_cuda() {
        let mut feats = vec![format!("SM {}.{}", rt.info.sm_major, rt.info.sm_minor)];
        if rt.has_tensor_core_mma() {
            feats.push("TensorCore-MMA-m16n8k16".to_string());
        }
        if rt.has_cuda_graphs() {
            feats.push("CUDA-Graphs".to_string());
        }
        out.push(BackendSummary {
            kind: GpuBackendKind::Cuda,
            device_name: rt.info.name.clone(),
            vram_mb: rt.info.vram_total_mb,
            features: feats.join(", "),
        });
    }
    if let Some(mt) = metal_gpu::get_metal() {
        out.push(BackendSummary {
            kind: GpuBackendKind::Metal,
            device_name: mt.info.name.clone(),
            vram_mb: mt.info.unified_memory_mb,
            features: if mt.info.has_unified_memory {
                "UnifiedMemory, MSL".to_string()
            } else {
                "MSL".to_string()
            },
        });
    }
    if let Some(vk) = vulkan_gpu::get_vulkan() {
        out.push(BackendSummary {
            kind: GpuBackendKind::Vulkan,
            device_name: vk.info.name.clone(),
            vram_mb: vk.info.vram_mb,
            features: format!("Vulkan {}.{}, SPIR-V 1.3 Compute", vk.info.api_major, vk.info.api_minor),
        });
    }
    let caps = simd::cpu_caps();
    out.push(BackendSummary {
        kind: GpuBackendKind::Cpu,
        device_name: format!("{} ({}T)", caps.isa, caps.threads),
        vram_mb: 0,
        features: caps.isa.to_string(),
    });
    out
}

/// Select the highest-performance available compute backend (`Cuda` -> `Metal` -> `Vulkan` -> `Cpu`).
/// Short-circuits on the first available accelerator to avoid unnecessary driver initialization.
pub fn detect_best_gpu_backend() -> BackendSummary {
    if let Some(rt) = cuda_gpu::get_cuda() {
        let mut feats = vec![format!("SM {}.{}", rt.info.sm_major, rt.info.sm_minor)];
        if rt.has_tensor_core_mma() {
            feats.push("TensorCore-MMA-m16n8k16".to_string());
        }
        if rt.has_cuda_graphs() {
            feats.push("CUDA-Graphs".to_string());
        }
        return BackendSummary {
            kind: GpuBackendKind::Cuda,
            device_name: rt.info.name.clone(),
            vram_mb: rt.info.vram_total_mb,
            features: feats.join(", "),
        };
    }
    if let Some(mt) = metal_gpu::get_metal() {
        return BackendSummary {
            kind: GpuBackendKind::Metal,
            device_name: mt.info.name.clone(),
            vram_mb: mt.info.unified_memory_mb,
            features: if mt.info.has_unified_memory {
                "UnifiedMemory, MSL".to_string()
            } else {
                "MSL".to_string()
            },
        };
    }
    if let Some(vk) = vulkan_gpu::get_vulkan() {
        return BackendSummary {
            kind: GpuBackendKind::Vulkan,
            device_name: vk.info.name.clone(),
            vram_mb: vk.info.vram_mb,
            features: format!("Vulkan {}.{}, SPIR-V 1.3 Compute", vk.info.api_major, vk.info.api_minor),
        };
    }
    let caps = simd::cpu_caps();
    BackendSummary {
        kind: GpuBackendKind::Cpu,
        device_name: format!("{} ({}T)", caps.isa, caps.threads),
        vram_mb: 0,
        features: caps.isa.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_backend_lists_all_available_accelerators() {
        let list = list_available_backends();
        assert!(!list.is_empty());
        assert!(list.iter().any(|b| b.kind == GpuBackendKind::Cpu));
        let best = detect_best_gpu_backend();
        assert_eq!(best.kind, list[0].kind);
    }
}
