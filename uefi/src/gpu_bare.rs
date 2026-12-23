//! Universal Self-Adapting Bare-Metal Multi-Vendor UEFI GPU Accelerator (`gpu_bare.rs`).
//!
//! Supports ALL GPU classes (`0x03` VGA / XGA / 3D / Display & `0x12` Processing Accelerators)
//! and ALL GPU vendors on bare-metal UEFI with zero Linux, zero Windows, and zero external crates:
//!   - NVIDIA (Kepler, Maxwell, Pascal, Volta, Turing, Ampere, Hopper, Ada Lovelace, Blackwell)
//!   - AMD / ATI (GCN, Polaris, Vega, RDNA 1/2/3/3.5/4, CDNA Instinct MI100/MI200/MI300)
//!   - Intel (HD/UHD Gen9..Gen11, Iris Xe Gen12, Arc Alchemist Xe-HPG, Core Ultra Xe-LPG, Battlemage Xe2, Ponte Vecchio)
//!   - Virtual & Cloud GPUs (VirtIO-GPU 2D/3D, QEMU/Bochs StdVGA DISPI, RedHat QXL, VMware SVGA-II/3, VirtualBox VMSVGA, Hyper-V)
//!   - Server BMC & SoC GPUs (ASPEED AST2400/2500/2600, Matrox G200e, Moore Threads MUSA, Qualcomm Adreno, ARM Mali, Apple, Generic PCIe)
//!
//! Key bare-metal capabilities:
//!   1. Full 6-BAR (`BAR0..BAR5`) discovery via UEFI `GetBarAttributes` ACPI 2.0 QWORD (`0x8A`),
//!      DWORD (`0x87`), Memory32 (`0x85`), and Fixed32 (`0x86`) descriptors with sequential EDK2
//!      logical `BarIndex` tracking (never writes `0xFFFF_FFFF` to live BARs).
//!   2. Cycle-safe PCI Capability walker (PCIe Gen1..Gen6 link speed & `x1..x32` width with PCIe v1
//!      Root-Complex Integrated Endpoint guard, `D0..D3` power state, MSI/MSI-X, VirtIO capability
//!      count, Resizable BAR classification, and VBIOS Option ROM product tag).
//!   3. Multi-GOP Framebuffer Enumeration (`GUID_GRAPHICS_OUTPUT_PROTOCOL` across all handles,
//!      protecting physical framebuffers behind `ConSplitterDxe` and multi-monitor GPUs) + Largest
//!      Disjoint Sub-Window Carve-Out + Non-Destructive Dual-Endpoint Anti-Aliasing Canary Verifier.
//!   4. Pluggable UEFI Hardware GPU Compute Protocol (`EFI_NANOJSLLM_GPU_COMPUTE_PROTOCOL`, revision-checked
//!      & hot-loadable via `/hotload`) + Multi-GPU Physical VRAM Tensor Staging Pool + 8-byte aligned
//!      4 KiB Bounce-Buffered 64-bit Burst PCIe DMA Engine + Tiled Batch-4 GEMM.

#![allow(dead_code)]

extern crate alloc;

use crate::efi::{
    BootServices, EFI_PCI_IO_ATTR_OP_ENABLE, EFI_PCI_IO_ATTRIBUTE_MEMORY,
    EFI_PCI_IO_ATTRIBUTE_MEMORY_WRITE_COMBINE, EfiGpuComputeProtocol,
    GUID_GRAPHICS_OUTPUT_PROTOCOL, GUID_NANOJSLLM_GPU_COMPUTE_PROTOCOL, GUID_PCI_IO_PROTOCOL,
    GraphicsOutputProtocol, Handle, LOCATE_BY_PROTOCOL, PCI_IO_WIDTH_UINT16, PCI_IO_WIDTH_UINT32,
    PCI_IO_WIDTH_UINT64, PciIoProtocol, is_err,
};
use crate::hw::{MpPool, decode_nvidia_pmc_boot0, decode_pci_bar, rdtsc, tsc_to_ms};
use crate::simd_bare::{PreparedAct, matmul_batch_bare, matvec_bare, row_bytes};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::ffi::c_void;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    VirtIo,
    QemuBochs,
    RedHatQxl,
    Vmware,
    VirtualBox,
    HyperV,
    Aspeed,
    Matrox,
    MooreThreads,
    Qualcomm,
    Arm,
    Apple,
    Other(u16),
}

impl GpuVendor {
    pub fn from_id(vid: u16) -> Self {
        match vid {
            0x10DE => GpuVendor::Nvidia,
            0x1002 => GpuVendor::Amd,
            0x8086 => GpuVendor::Intel,
            0x1AF4 => GpuVendor::VirtIo,
            0x1234 => GpuVendor::QemuBochs,
            0x1B36 => GpuVendor::RedHatQxl,
            0x15AD => GpuVendor::Vmware,
            0x80EE => GpuVendor::VirtualBox,
            0x1414 => GpuVendor::HyperV,
            0x1A03 => GpuVendor::Aspeed,
            0x102B => GpuVendor::Matrox,
            0x1D94 => GpuVendor::MooreThreads,
            0x5143 => GpuVendor::Qualcomm,
            0x13B5 => GpuVendor::Arm,
            0x106B => GpuVendor::Apple,
            other => GpuVendor::Other(other),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            GpuVendor::Nvidia => "NVIDIA",
            GpuVendor::Amd => "AMD",
            GpuVendor::Intel => "Intel",
            GpuVendor::VirtIo => "VirtIO-GPU",
            GpuVendor::QemuBochs => "QEMU/Bochs",
            GpuVendor::RedHatQxl => "RedHat-QXL",
            GpuVendor::Vmware => "VMware-SVGA",
            GpuVendor::VirtualBox => "VirtualBox-VMSVGA",
            GpuVendor::HyperV => "Hyper-V-SynthGPU",
            GpuVendor::Aspeed => "ASPEED-BMC",
            GpuVendor::Matrox => "Matrox",
            GpuVendor::MooreThreads => "MooreThreads-MUSA",
            GpuVendor::Qualcomm => "Qualcomm-Adreno",
            GpuVendor::Arm => "ARM-Mali",
            GpuVendor::Apple => "Apple-GPU",
            GpuVendor::Other(_) => "Generic-PCIe-GPU",
        }
    }

    /// Returns `true` for paravirtual / server-BMC display controllers whose linear framebuffer BAR
    /// may be marked non-prefetchable in PCI config while still exposing safe linear video RAM.
    #[inline]
    pub fn allows_non_prefetchable_vram(self) -> bool {
        matches!(
            self,
            GpuVendor::QemuBochs
                | GpuVendor::RedHatQxl
                | GpuVendor::Vmware
                | GpuVendor::VirtualBox
                | GpuVendor::HyperV
                | GpuVendor::VirtIo
                | GpuVendor::Aspeed
                | GpuVendor::Matrox
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GpuMode {
    /// Auto-adapt: dispatch `EfiGpuComputeProtocol` when loaded; stage weights into verified physical
    /// GPU VRAM pool as an overflow swap cache while keeping zero-stall cached-RAM + SMP M=8 SIMD active.
    Auto,
    /// VRAM Swap Cache mode: stage tensors in verified physical GPU VRAM and swap them in only when
    /// evicted from main RAM (NEVER performs slow per-token PCIe BAR0 MMIO readbacks on RAM-resident weights).
    Vram,
    /// Disable GPU acceleration & VRAM staging (pure CPU SMP baseline).
    Off,
}

impl GpuMode {
    pub fn try_from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" => Some(GpuMode::Auto),
            "vram" | "swap" | "vram-swap" | "dma" | "force" | "on" | "1" | "true" => Some(GpuMode::Vram),
            "off" | "disable" | "disabled" | "cpu" | "0" | "false" => Some(GpuMode::Off),
            _ => None,
        }
    }

    pub fn from_name(s: &str) -> Self {
        Self::try_from_name(s).unwrap_or(GpuMode::Auto)
    }

    pub fn name(self) -> &'static str {
        match self {
            GpuMode::Auto => "auto",
            GpuMode::Vram => "vram-swap",
            GpuMode::Off => "off",
        }
    }
}

/// Minimal Ring-0 Intel Gen9-Xe GPU Command Streamer (RCS0) Batch Buffer Encoder.
/// Builds 64-byte aligned GPGPU batch commands per Intel PRM (MI_NOOP, PIPELINE_SELECT,
/// STATE_BASE_ADDRESS, GPGPU_WALKER, PIPE_CONTROL, MI_BATCH_BUFFER_END) without any OS driver.
#[derive(Clone, Debug, Default)]
pub struct IntelGenXeBatchEncoder {
    pub words: Vec<u32>,
}

impl IntelGenXeBatchEncoder {
    pub const MI_NOOP: u32 = 0x0000_0000;
    pub const MI_BATCH_BUFFER_END: u32 = 0x0500_0000;
    // Intel Gen9-Gen11 PRM: Pipeline Selection [1:0] = 0x02 (GPGPU), mask bits [9:8] = 0x03
    pub const PIPELINE_SELECT_GPGPU: u32 = (0x3 << 29) | (0x1 << 27) | (0x1 << 24) | (0x04 << 16) | (0x3 << 8) | 0x02;
    pub const PIPE_CONTROL_HDR: u32 = (0x3 << 29) | (0x3 << 27) | (0x2 << 24) | (0x00 << 16) | 4;
    pub const GPGPU_WALKER_HDR: u32 = (0x3 << 29) | (0x2 << 27) | (0x1 << 24) | (0x05 << 16) | 13;

    pub fn new() -> Self {
        Self { words: Vec::with_capacity(64) }
    }

    pub fn select_gpgpu_pipeline(&mut self) {
        self.words.push(Self::PIPELINE_SELECT_GPGPU);
    }

    pub fn emit_gpgpu_walker(&mut self, groups_x: u32, groups_y: u32, simd_size: u32) {
        let simd_bits = match simd_size {
            8 => 0u32,
            16 => 1u32 << 30,
            _ => 2u32 << 30, // SIMD32
        };
        // Exact Intel Gen9-Xe PRM 15-DWORD GPGPU_WALKER layout (DW0..DW14)
        self.words.push(Self::GPGPU_WALKER_HDR); // DW0: Header (len=13 => 15 DWORDs total)
        self.words.push(0);                      // DW1: Interface Descriptor Offset
        self.words.push(0);                      // DW2: Indirect Data Length
        self.words.push(0);                      // DW3: Indirect Data Start Address
        self.words.push(simd_bits);              // DW4: SIMD Size & Thread Width Counter Max
        self.words.push(0);                      // DW5: Thread Group ID Starting X
        self.words.push(0);                      // DW6: Reserved
        self.words.push(groups_x.max(1));        // DW7: Thread Group ID X Dimension
        self.words.push(0);                      // DW8: Thread Group ID Starting Y
        self.words.push(0);                      // DW9: Reserved
        self.words.push(groups_y.max(1));        // DW10: Thread Group ID Y Dimension
        self.words.push(0);                      // DW11: Thread Group ID Starting Z
        self.words.push(1);                      // DW12: Thread Group ID Z Dimension
        self.words.push(0xFFFF_FFFF);            // DW13: Right Execution Mask
        self.words.push(0xFFFF_FFFF);            // DW14: Bottom Execution Mask
    }

    pub fn emit_pipe_control_flush(&mut self) {
        self.words.push(Self::PIPE_CONTROL_HDR);
        // CS Stall (bit 20) + DC Flush (bit 5) + Command Cache Invalidate (bit 10)
        self.words.push((1 << 20) | (1 << 10) | (1 << 5));
        self.words.push(0);
        self.words.push(0);
        self.words.push(0);
        self.words.push(0);
    }

    pub fn finish(&mut self) -> &[u32] {
        self.words.push(Self::MI_BATCH_BUFFER_END);
        while self.words.len() % 2 != 0 {
            self.words.push(Self::MI_NOOP);
        }
        &self.words
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VramTier {
    /// Physical GPU VRAM BAR passed non-destructive dual-endpoint anti-aliasing canary verification.
    VerifiedAperture,
    /// MMIO / VRAM BAR is unmapped, in D3 power-down, or protected behind uninitialized GPU MMU/GSP.
    ProtectedCoAdapt,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct GpuBarInfo {
    pub index: u8,
    pub cfg_offset: u8, // PCI config offset (0x10..=0x24, 0 if unpopulated)
    pub base: u64,
    pub size: u64,
    pub is_mmio: bool,
    pub is_prefetchable: bool,
    pub is_64bit: bool,
    pub wc_supported: bool,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct PcieLinkInfo {
    pub pcie_gen: u8, // 1..=6 (0 = root-integrated / virtual)
    pub width: u8,    // 1..=32
    pub power_d: u8,  // 0 = D0, 1 = D1, 2 = D2, 3 = D3hot
    pub has_msi: bool,
    pub has_msix: bool,
    pub virtio_caps: u8,
}

impl PcieLinkInfo {
    /// Approximate unidirectional PCIe link bandwidth in GB/s (x10 fixed-point -> e.g. 320 = 32.0 GB/s).
    pub fn bandwidth_gbps_x10(&self) -> u32 {
        let per_lane_x10: u32 = match self.pcie_gen {
            1 => 2,  // 0.25 GB/s
            2 => 5,  // 0.50 GB/s
            3 => 10, // 0.985 GB/s
            4 => 20, // 1.969 GB/s
            5 => 39, // 3.938 GB/s
            6 => 79, // 7.877 GB/s
            _ => return 0,
        };
        per_lane_x10 * (self.width as u32)
    }

    pub fn summary(&self) -> String {
        if self.pcie_gen == 0 || self.width == 0 {
            format!("Root/Virtual D{}", self.power_d)
        } else {
            let bw = self.bandwidth_gbps_x10();
            format!(
                "PCIe Gen{} x{} ({}.{} GB/s, D{})",
                self.pcie_gen,
                self.width,
                bw / 10,
                bw % 10,
                self.power_d
            )
        }
    }
}

/// Decode architecture generation across ALL GPU vendors using silicon registers & PCI IDs.
pub fn decode_gpu_architecture(
    vendor_id: u16,
    device_id: u16,
    pci_class: u8,
    pci_subclass: u8,
    pmc_boot0: u32,
) -> &'static str {
    match GpuVendor::from_id(vendor_id) {
        GpuVendor::Nvidia => {
            if pmc_boot0 != 0 && pmc_boot0 != 0xFFFF_FFFF {
                let by_pmc = decode_nvidia_pmc_boot0(pmc_boot0);
                if by_pmc != "NVIDIA GPU" {
                    return by_pmc;
                }
            }
            match device_id {
                0x2900..=0x2FFF => "Blackwell",
                0x2680..=0x28FF => "Ada Lovelace",
                0x2300..=0x23FF => "Hopper",
                0x1E00..=0x1FFF | 0x2180..=0x21FF => "Turing",
                0x2000..=0x217F | 0x2200..=0x22FF | 0x2400..=0x267F => "Ampere",
                0x1D80..=0x1DFF => "Volta",
                0x1300..=0x14FF | 0x1700..=0x17FF => "Maxwell",
                0x1500..=0x16FF | 0x1800..=0x1D7F => "Pascal",
                0x0F00..=0x12FF => "Kepler",
                _ => "GeForce/RTX/Tesla",
            }
        }
        GpuVendor::Amd => match device_id {
            0x74A0..=0x74BF => "CDNA 3 (Instinct MI300)",
            0x7400..=0x741F => "CDNA 2 (Instinct MI200)",
            0x7380..=0x739F => "CDNA 1 (Instinct MI100)",
            0x7550..=0x75FF => "RDNA 4 (Radeon RX 9000)",
            0x7440..=0x754F | 0x15BF | 0x15C8 | 0x1900 => "RDNA 3/3.5 (Radeon 7000/800M)",
            0x73A0..=0x73FF | 0x7420..=0x743F | 0x163F | 0x164D | 0x1681 => "RDNA 2 (Radeon 6000)",
            0x7310..=0x736F => "RDNA 1 (Radeon 5000)",
            0x6860..=0x687F | 0x69A0..=0x69AF | 0x15D8 | 0x15DD | 0x1636 | 0x1638 => "GCN 5 (Vega)",
            0x67C0..=0x67FF | 0x6980..=0x699F => "GCN 4 (Polaris)",
            _ => "Radeon/Instinct",
        },
        GpuVendor::Intel => match device_id {
            0x6400..=0x64FF | 0xE200..=0xE2FF => "Xe2 (Arc Battlemage / Lunar Lake)",
            0x7D40..=0x7DFF | 0xAD00..=0xADFF => "Xe-LPG (Core Ultra Arc)",
            0x5690..=0x56FF => "Xe-HPG (Arc Alchemist)",
            0x0BD0..=0x0BFF => "Xe-HPC (Data Center Max)",
            0x4600..=0x46FF | 0x4C80..=0x4C9F | 0x9A40..=0x9A7F | 0xA720..=0xA7AF => "Gen12 (Iris Xe / UHD)",
            0x8A50..=0x8A7F => "Gen11 (Iris Plus)",
            0x1900..=0x193F | 0x3E90..=0x3EA9 | 0x5900..=0x593F | 0x9B20..=0x9BCA => "Gen9/9.5 (HD/UHD)",
            _ if pci_class == 0x12 => "Intel NPU/Xe Accelerator",
            _ => "Intel UHD/Iris/Arc",
        },
        GpuVendor::VirtIo => "VirtIO-GPU (2D/Virgl/Venus)",
        GpuVendor::QemuBochs => "Bochs VBE DISPI Linear VRAM",
        GpuVendor::RedHatQxl => "SPICE QXL Paravirt GPU",
        GpuVendor::Vmware => "VMware SVGA-II/3 FIFO GPU",
        GpuVendor::VirtualBox => "VirtualBox VMSVGA GPU",
        GpuVendor::HyperV => "Hyper-V Synthetic Display/Compute",
        GpuVendor::Aspeed => "ASPEED AST2x00 Server Display",
        GpuVendor::Matrox => "Matrox G200e Server Display",
        GpuVendor::MooreThreads => "Moore Threads MUSA GPU",
        GpuVendor::Qualcomm => "Qualcomm Adreno/NPU PCIe",
        GpuVendor::Arm => "ARM Mali/Immortalis GPU",
        GpuVendor::Apple => "Apple Paravirt/PCIe GPU",
        GpuVendor::Other(_) => match (pci_class, pci_subclass) {
            (0x03, 0x02) => "PCIe 3D Compute Controller",
            (0x12, _) => "PCIe AI/Processing Accelerator",
            _ => "Universal PCIe Display/GPU",
        },
    }
}

/// Parse an ACPI 2.0 BAR resource descriptor returned by `EFI_PCI_IO_PROTOCOL.GetBarAttributes`.
/// Supports `0x8A` (QWORD), `0x87` (DWORD), `0x86` (Fixed32), and `0x85` (Memory32), including
/// `_TRA` (`AddrTranslationOffset`) host bridge translation.
/// Returns `Some((cpu_phys_base, byte_len, is_mmio, is_prefetchable))`.
pub fn parse_acpi_bar_descriptor(bytes: &[u8]) -> Option<(u64, u64, bool, bool)> {
    parse_acpi_bar_descriptor_ext(bytes).map(|(b, s, m, p, _)| (b, s, m, p))
}

pub fn parse_acpi_bar_descriptor_ext(bytes: &[u8]) -> Option<(u64, u64, bool, bool, bool)> {
    if bytes.len() < 3 {
        return None;
    }
    let body_len = u16::from_le_bytes([bytes[1], bytes[2]]) as usize;
    match bytes[0] {
        // ACPI 2.0 QWORD Address Space Descriptor (0x8A): 3-byte header + 43-byte body = 46 bytes
        0x8A => {
            if body_len < 43 || bytes.len() < 46 {
                return None;
            }
            let res_type = bytes[3]; // 0 = Memory, 1 = I/O
            if res_type > 1 {
                return None;
            }
            let is_mmio = res_type == 0;
            let tflags = bytes[5];
            let is_prefetchable = is_mmio && ((tflags & 0x06) != 0);
            let mut gran_b = [0u8; 8];
            let mut min_b = [0u8; 8];
            let mut tra_b = [0u8; 8];
            let mut len_b = [0u8; 8];
            gran_b.copy_from_slice(&bytes[6..14]);
            min_b.copy_from_slice(&bytes[14..22]);
            tra_b.copy_from_slice(&bytes[30..38]);
            len_b.copy_from_slice(&bytes[38..46]);
            let gran = u64::from_le_bytes(gran_b);
            let base = u64::from_le_bytes(min_b).wrapping_add(u64::from_le_bytes(tra_b));
            let size = u64::from_le_bytes(len_b);
            if size == 0 {
                return None;
            }
            Some((base, size, is_mmio, is_prefetchable, gran == 64 || base > 0xFFFF_FFFF))
        }
        // ACPI 2.0 DWORD Address Space Descriptor (0x87): 3-byte header + 23-byte body = 26 bytes
        0x87 => {
            if body_len < 23 || bytes.len() < 26 {
                return None;
            }
            let res_type = bytes[3];
            if res_type > 1 {
                return None;
            }
            let is_mmio = res_type == 0;
            let tflags = bytes[5];
            let is_prefetchable = is_mmio && ((tflags & 0x06) != 0);
            let min_v = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as u64;
            let tra_v = u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]) as u64;
            let size = u32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]) as u64;
            if size == 0 {
                return None;
            }
            Some((min_v.wrapping_add(tra_v), size, is_mmio, is_prefetchable, false))
        }
        // ACPI 32-bit Fixed Memory Range Descriptor (0x86): 3-byte header + 9-byte body = 12 bytes
        0x86 => {
            if body_len < 9 || bytes.len() < 12 {
                return None;
            }
            let base = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as u64;
            let size = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as u64;
            if size == 0 {
                return None;
            }
            Some((base, size, true, false, false))
        }
        // ACPI 32-bit Memory Range Descriptor (0x85): 3-byte header + 17-byte body = 20 bytes
        0x85 => {
            if body_len < 17 || bytes.len() < 20 {
                return None;
            }
            let base = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as u64;
            let size = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as u64;
            if size == 0 {
                return None;
            }
            Some((base, size, true, false, false))
        }
        _ => None,
    }
}

/// Walk the standard 256-byte PCI configuration space capability list (`0x34`) with cycle protection.
pub fn parse_pci_capabilities(cfg_bytes: &[u8], vendor_id: u16) -> PcieLinkInfo {
    let mut info = PcieLinkInfo::default();
    if cfg_bytes.len() < 64 {
        return info;
    }
    // Only Type 0 and Type 1 PCI headers place CapPtr at 0x34 (Type 2 CardBus uses 0x14)
    if (cfg_bytes[0x0E] & 0x7F) > 1 {
        return info;
    }
    let status = u16::from_le_bytes([cfg_bytes[6], cfg_bytes[7]]);
    if (status & 0x0010) == 0 {
        return info;
    }
    let mut ptr = (cfg_bytes[0x34] & !0x03) as usize;
    let mut visited = [false; 64];
    for _ in 0..48 {
        if ptr < 0x40 || ptr + 4 > cfg_bytes.len() {
            break;
        }
        let slot = ptr >> 2;
        if slot >= visited.len() || visited[slot] {
            break;
        }
        visited[slot] = true;
        let cap_id = cfg_bytes[ptr];
        let next_ptr = (cfg_bytes[ptr + 1] & !0x03) as usize;
        match cap_id {
            // PCI Power Management
            0x01 if ptr + 6 <= cfg_bytes.len() => {
                let pmcsr = u16::from_le_bytes([cfg_bytes[ptr + 4], cfg_bytes[ptr + 5]]);
                info.power_d = (pmcsr & 0x03) as u8;
            }
            // MSI
            0x05 => info.has_msi = true,
            // Vendor-Specific (VirtIO-PCI capabilities)
            0x09 if vendor_id == 0x1AF4 => {
                info.virtio_caps = info.virtio_caps.saturating_add(1);
            }
            // PCI Express Capability (PCIe Base Spec §7.5.3: v1 RC Integrated Endpoints 0x9/0xA omit Link regs)
            0x10 if ptr + 4 <= cfg_bytes.len() => {
                let pcie_caps = u16::from_le_bytes([cfg_bytes[ptr + 2], cfg_bytes[ptr + 3]]);
                let cap_ver = pcie_caps & 0x000F;
                let dev_type = (pcie_caps >> 4) & 0x000F;
                let has_link = cap_ver >= 2 || !matches!(dev_type, 0x9 | 0xA);
                if has_link && ptr + 0x14 <= cfg_bytes.len() {
                    let link_sts = u16::from_le_bytes([cfg_bytes[ptr + 0x12], cfg_bytes[ptr + 0x13]]);
                    let speed = (link_sts & 0x000F) as u8;
                    let width = ((link_sts >> 4) & 0x003F) as u8;
                    if speed <= 6 {
                        info.pcie_gen = speed;
                    }
                    if width <= 32 {
                        info.width = width;
                    }
                }
            }
            // MSI-X
            0x11 => info.has_msix = true,
            _ => {}
        }
        if next_ptr == 0 {
            break;
        }
        ptr = next_ptr;
    }
    info
}

/// Extract a clean printable VBIOS / GOP Option ROM identification tag from `0x55AA` ROM header.
pub fn extract_option_rom_tag(rom: &[u8]) -> Option<String> {
    if rom.len() < 64 || rom[0] != 0x55 || rom[1] != 0xAA {
        return None;
    }
    let consider = |candidate: &str, best: &mut String| {
        let t = candidate.trim();
        if t.len() >= 8
            && (t.contains("VGA")
                || t.contains("NVIDIA")
                || t.contains("GeForce")
                || t.contains("RTX")
                || t.contains("AMD")
                || t.contains("Radeon")
                || t.contains("ATOMBIOS")
                || t.contains("Intel")
                || t.contains("GOP")
                || t.contains("Bochs")
                || t.contains("QEMU")
                || t.contains("VirtIO")
                || t.contains("BIOS"))
            && t.len() > best.len()
        {
            *best = String::from(t);
        }
    };
    let scan_len = rom.len().min(8192);
    let mut best = String::new();
    let mut cur = String::new();
    for &b in &rom[2..scan_len] {
        if (0x20..=0x7E).contains(&b) {
            if cur.len() < 72 {
                cur.push(b as char);
            }
        } else {
            consider(&cur, &mut best);
            cur.clear();
        }
    }
    consider(&cur, &mut best);
    if best.is_empty() { None } else { Some(best) }
}

/// Enumerate ALL `GUID_GRAPHICS_OUTPUT_PROTOCOL` handles in UEFI firmware (including physical
/// GPU GOP handles hidden behind `ConSplitterDxe` `BltOnly` and secondary monitor GPUs).
pub unsafe fn collect_all_gop_framebuffers(
    bs: *mut BootServices,
    primary_fb: Option<(u64, u64)>,
) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    let mut push_unique = |base: u64, size: u64| {
        if base == 0 || size == 0 {
            return;
        }
        if let Some(existing) = out.iter_mut().find(|(b, _)| *b == base) {
            if size > existing.1 {
                existing.1 = size;
            }
        } else {
            out.push((base, size));
        }
    };
    if let Some((b, s)) = primary_fb {
        push_unique(b, s);
    }
    if bs.is_null() {
        return out;
    }
    let mut count: usize = 0;
    let mut handles: *mut Handle = core::ptr::null_mut();
    let st = unsafe {
        ((*bs).locate_handle_buffer)(
            LOCATE_BY_PROTOCOL,
            &GUID_GRAPHICS_OUTPUT_PROTOCOL,
            core::ptr::null(),
            &mut count,
            &mut handles,
        )
    };
    if !is_err(st) && !handles.is_null() {
        for i in 0..count {
            let h = unsafe { *handles.add(i) };
            let mut iface: *mut c_void = core::ptr::null_mut();
            if !is_err(unsafe {
                ((*bs).handle_protocol)(h, &GUID_GRAPHICS_OUTPUT_PROTOCOL, &mut iface)
            }) && !iface.is_null()
            {
                let gop = iface as *mut GraphicsOutputProtocol;
                let mode_ptr = unsafe { (*gop).mode };
                if !mode_ptr.is_null() {
                    let mode = unsafe { &*mode_ptr };
                    let mut calc = 0u64;
                    if !mode.info.is_null() {
                        let info = unsafe { *mode.info };
                        calc = (info.pixels_per_scan_line as u64)
                            .saturating_mul(info.vertical_resolution as u64)
                            .saturating_mul(4);
                    }
                    let sz = (mode.frame_buffer_size as u64).max(calc);
                    push_unique(mode.frame_buffer_base, sz);
                }
            }
        }
        let _ = unsafe { ((*bs).free_pool)(handles as *mut u8) };
    }
    out
}

pub struct BareGpuDevice {
    pub index: usize,
    pub seg: usize,
    pub bus: usize,
    pub dev: usize,
    pub func: usize,
    pub vendor_id: u16,
    pub device_id: u16,
    pub pci_class: u8,
    pub pci_subclass: u8,
    pub vendor: GpuVendor,
    pub arch: &'static str,
    pub link: PcieLinkInfo,
    pub bars: [GpuBarInfo; 6],
    pub vram_bar_idx: Option<u8>,
    pub vram_total_bytes: u64,
    pub vram_safe_start: u64,
    pub vram_safe_end: u64,
    pub vram_alloc_cursor: u64,
    pub tier: VramTier,
    pub rebar_label: &'static str,
    pub rom_tag: Option<String>,
    pub pmc_boot0: u32,
    pub bochs_vram_bytes: u64,
    pub wc_enabled: bool,
    pub pci_handle: *mut PciIoProtocol,
    /// Host unit-test / simulated physical BAR backing memory (None on real UEFI hardware).
    sw_vram: Option<Vec<u8>>,
}

impl BareGpuDevice {
    /// Construct a deterministic software-backed PCIe GPU device (for host unit & red-team testing).
    pub fn simulated(
        index: usize,
        vendor_id: u16,
        device_id: u16,
        vram_bytes: usize,
        bar_base: u64,
        gop_fb: Option<(u64, u64)>,
    ) -> Self {
        let vendor = GpuVendor::from_id(vendor_id);
        let arch = decode_gpu_architecture(vendor_id, device_id, 0x03, 0x00, 0);
        let mut bars = [GpuBarInfo::default(); 6];
        bars[0] = GpuBarInfo {
            index: 0,
            cfg_offset: 0x10,
            base: bar_base,
            size: vram_bytes as u64,
            is_mmio: true,
            is_prefetchable: true,
            is_64bit: true,
            wc_supported: true,
        };
        let mut dev = Self {
            index,
            seg: 0,
            bus: index + 1,
            dev: 0,
            func: 0,
            vendor_id,
            device_id,
            pci_class: 0x03,
            pci_subclass: 0x00,
            vendor,
            arch,
            link: PcieLinkInfo {
                pcie_gen: 4,
                width: 16,
                power_d: 0,
                has_msi: true,
                has_msix: true,
                virtio_caps: if vendor_id == 0x1AF4 { 4 } else { 0 },
            },
            bars,
            vram_bar_idx: Some(0),
            vram_total_bytes: vram_bytes as u64,
            vram_safe_start: 0,
            vram_safe_end: 0,
            vram_alloc_cursor: 0,
            tier: VramTier::ProtectedCoAdapt,
            rebar_label: classify_rebar_label(vram_bytes as u64),
            rom_tag: None,
            pmc_boot0: 0,
            bochs_vram_bytes: 0,
            wc_enabled: true,
            pci_handle: core::ptr::null_mut(),
            sw_vram: Some(vec![0u8; vram_bytes]),
        };
        let fbs: Vec<(u64, u64)> = gop_fb.into_iter().collect();
        dev.recompute_and_verify_apertures(&fbs);
        dev
    }

    #[inline]
    pub fn usable_vram_bytes(&self) -> u64 {
        if self.tier == VramTier::VerifiedAperture && self.vram_safe_end > self.vram_safe_start {
            self.vram_safe_end - self.vram_safe_start
        } else {
            0
        }
    }

    #[inline]
    pub fn free_vram_bytes(&self) -> u64 {
        if self.tier == VramTier::VerifiedAperture && self.vram_safe_end > self.vram_alloc_cursor {
            self.vram_safe_end - self.vram_alloc_cursor
        } else {
            0
        }
    }

    #[inline]
    pub fn used_vram_bytes(&self) -> u64 {
        if self.tier == VramTier::VerifiedAperture && self.vram_alloc_cursor > self.vram_safe_start {
            self.vram_alloc_cursor - self.vram_safe_start
        } else {
            0
        }
    }

    /// Low-level BAR read via `EFI_PCI_IO_PROTOCOL.Mem.Read` (8-byte bounce-buffered 64-bit burst)
    /// or simulated software BAR in host tests.
    pub fn bar_read(&self, bar_idx: u8, offset: u64, dst: &mut [u8]) -> bool {
        if dst.is_empty() {
            return true;
        }
        let Some(binfo) = self.bars.get(bar_idx as usize) else {
            return false;
        };
        let Some(end) = offset.checked_add(dst.len() as u64) else {
            return false;
        };
        if !binfo.is_mmio || end > binfo.size {
            return false;
        }
        if let Some(ref sw) = self.sw_vram {
            if bar_idx != 0 || (end as usize) > sw.len() {
                return false;
            }
            dst.copy_from_slice(&sw[offset as usize..end as usize]);
            return true;
        }
        if self.pci_handle.is_null() {
            return false;
        }
        unsafe { pci_bar_mem_read(self.pci_handle, bar_idx, offset, dst) }
    }

    /// Low-level BAR write via `EFI_PCI_IO_PROTOCOL.Mem.Write` (8-byte bounce-buffered 64-bit burst)
    /// or simulated software BAR in host tests.
    pub fn bar_write(&mut self, bar_idx: u8, offset: u64, src: &[u8]) -> bool {
        if src.is_empty() {
            return true;
        }
        let Some(binfo) = self.bars.get(bar_idx as usize) else {
            return false;
        };
        let Some(end) = offset.checked_add(src.len() as u64) else {
            return false;
        };
        if !binfo.is_mmio || end > binfo.size {
            return false;
        }
        if let Some(ref mut sw) = self.sw_vram {
            if bar_idx != 0 || (end as usize) > sw.len() {
                return false;
            }
            sw[offset as usize..end as usize].copy_from_slice(src);
            return true;
        }
        if self.pci_handle.is_null() {
            return false;
        }
        unsafe { pci_bar_mem_write(self.pci_handle, bar_idx, offset, src) }
    }

    pub fn recompute_and_verify_aperture(&mut self, gop_fb: Option<(u64, u64)>) {
        let fbs: Vec<(u64, u64)> = gop_fb.into_iter().collect();
        self.recompute_and_verify_apertures(&fbs);
    }

    /// Carve out ALL active GOP display framebuffers + guard bands (picking the largest disjoint
    /// sub-window either below or above any framebuffer) and run a non-destructive dual-endpoint
    /// anti-aliasing 64-byte canary verification on the candidate VRAM region.
    pub fn recompute_and_verify_apertures(&mut self, gop_fbs: &[(u64, u64)]) {
        self.tier = VramTier::ProtectedCoAdapt;
        self.vram_safe_start = 0;
        self.vram_safe_end = 0;
        self.vram_alloc_cursor = 0;

        if self.link.power_d != 0 {
            return;
        }
        let Some(bar_idx) = self.vram_bar_idx else {
            return;
        };
        let bar = self.bars[bar_idx as usize];
        let phys_limit = if self.bochs_vram_bytes >= (2 << 20) && self.bochs_vram_bytes < bar.size {
            self.bochs_vram_bytes
        } else {
            bar.size
        };
        if !bar.is_mmio || phys_limit < (4 << 20) {
            return;
        }

        let head_guard: u64 = if phys_limit <= (64 << 20) {
            1 << 20 // 1 MiB guard on compact 16..64 MiB VM BARs
        } else {
            16 << 20 // 16 MiB guard on >=128 MiB discrete/integrated GPUs
        };
        let tail_guard: u64 = if phys_limit <= (64 << 20) {
            512 << 10 // 512 KiB tail guard on compact VM BARs
        } else {
            8 << 20 // 8 MiB tail guard on large BARs (VBIOS/GSP scratch at top of aperture)
        };

        let init_end = phys_limit.saturating_sub(tail_guard) & !0xFFFu64;
        if init_end <= head_guard {
            return;
        }

        // Subtract every overlapping GOP framebuffer (+ guard band on both sides) from [head_guard, init_end)
        let mut windows: Vec<(u64, u64)> = vec![(head_guard, init_end)];
        let bar_end = bar.base.saturating_add(phys_limit);
        for &(fb_base, fb_size) in gop_fbs {
            if fb_base == 0 || fb_size == 0 {
                continue;
            }
            let fb_end = fb_base.saturating_add(fb_size);
            if fb_end <= bar.base || fb_base >= bar_end {
                continue;
            }
            let cut_lo = fb_base
                .saturating_sub(bar.base)
                .saturating_sub(head_guard)
                & !0xFFFu64;
            let cut_hi = align_up_u64(
                fb_end.saturating_sub(bar.base).saturating_add(head_guard),
                1 << 20,
            );
            let mut next_win = Vec::with_capacity(windows.len() + 1);
            for (w0, w1) in windows {
                if cut_hi <= w0 || cut_lo >= w1 {
                    next_win.push((w0, w1));
                } else {
                    if cut_lo > w0 {
                        next_win.push((w0, cut_lo));
                    }
                    if cut_hi < w1 {
                        next_win.push((cut_hi, w1));
                    }
                }
            }
            windows = next_win;
        }

        // Pick the largest remaining contiguous VRAM window (>= 1 MiB)
        let Some((start_off, end_off)) = windows
            .into_iter()
            .filter(|&(w0, w1)| w1 > w0 && (w1 - w0) >= (1 << 20))
            .max_by_key(|&(w0, w1)| w1 - w0)
        else {
            return;
        };

        // Non-destructive dual-endpoint anti-aliasing canary check:
        // Write distinct patterns A (at start_off) and B (at end_off - 64) simultaneously BEFORE
        // reading back, so wrapped/aliased dummy MMIO decode windows fail immediately!
        let off_a = start_off;
        let off_b = end_off - 64;
        let mut orig_a = [0u8; 64];
        let mut orig_b = [0u8; 64];
        if !self.bar_read(bar_idx, off_a, &mut orig_a) || !self.bar_read(bar_idx, off_b, &mut orig_b) {
            return;
        }

        let mut pat_a = [0u8; 64];
        let mut pat_b = [0u8; 64];
        for i in 0..16usize {
            let wa = 0x4E4A_5641u32
                ^ ((i as u32).wrapping_mul(0x9E37_79B9))
                ^ (off_a as u32);
            let wb = 0x4750_5542u32
                ^ ((i as u32).wrapping_mul(0x85EB_CA6B))
                ^ (off_b as u32);
            pat_a[i * 4..i * 4 + 4].copy_from_slice(&wa.to_le_bytes());
            pat_b[i * 4..i * 4 + 4].copy_from_slice(&wb.to_le_bytes());
        }

        let write_ok = self.bar_write(bar_idx, off_a, &pat_a) && self.bar_write(bar_idx, off_b, &pat_b);
        let mut chk_a = [0u8; 64];
        let mut chk_b = [0u8; 64];
        let read_ok = write_ok
            && self.bar_read(bar_idx, off_a, &mut chk_a)
            && self.bar_read(bar_idx, off_b, &mut chk_b);

        // Always restore original bytes regardless of match outcome!
        let _ = self.bar_write(bar_idx, off_b, &orig_b);
        let _ = self.bar_write(bar_idx, off_a, &orig_a);

        if !read_ok || chk_a != pat_a || chk_b != pat_b {
            return;
        }

        // Best-effort Write-Combining request on real UEFI firmware for fast burst uploads
        if !self.pci_handle.is_null() && bar.wc_supported {
            let mut wc_off = start_off;
            let mut wc_len = end_off - start_off;
            let st = unsafe {
                ((*self.pci_handle).set_bar_attributes)(
                    self.pci_handle,
                    EFI_PCI_IO_ATTRIBUTE_MEMORY_WRITE_COMBINE,
                    bar_idx,
                    &mut wc_off,
                    &mut wc_len,
                )
            };
            self.wc_enabled = !is_err(st);
        }

        self.vram_safe_start = start_off;
        self.vram_safe_end = end_off;
        self.vram_alloc_cursor = start_off;
        self.tier = VramTier::VerifiedAperture;
    }
}

#[inline]
fn align_up_u64(v: u64, align: u64) -> u64 {
    if align <= 1 {
        return v;
    }
    let mask = align - 1;
    v.saturating_add(mask) & !mask
}

pub fn classify_rebar_label(vram_bar_bytes: u64) -> &'static str {
    if vram_bar_bytes >= (512 << 30) {
        "ReBAR-Terascale"
    } else if vram_bar_bytes >= (64 << 30) {
        "ReBAR-64bit-HBM"
    } else if vram_bar_bytes >= (512 << 20) {
        "ReBAR-Full"
    } else if vram_bar_bytes >= (256 << 20) {
        "256MB-Aperture"
    } else if vram_bar_bytes > 0 {
        "Compact-BAR"
    } else {
        "No-BAR"
    }
}

/// Fast 64-bit / 32-bit burst PCIe BAR read with an 8-byte-aligned 4 KiB stack bounce buffer
/// so unaligned host buffers (`.photon` slices, `[u8; 64]` stack buffers) never degrade to 1-dword loops.
unsafe fn pci_bar_mem_read(pci: *mut PciIoProtocol, bar_idx: u8, offset: u64, dst: &mut [u8]) -> bool {
    let mut pos = 0usize;
    let len = dst.len();

    // Direct zero-copy 64-bit / 32-bit burst when both host pointer and BAR offset are aligned
    if (dst.as_ptr() as usize) % 8 == 0 && (offset % 8 == 0) && len >= 8 {
        let qwords = len / 8;
        let st = unsafe {
            ((*pci).mem.read)(
                pci,
                PCI_IO_WIDTH_UINT64,
                bar_idx,
                offset,
                qwords,
                dst.as_mut_ptr() as *mut c_void,
            )
        };
        if !is_err(st) {
            pos = qwords * 8;
        }
    }
    if pos < len && (dst.as_ptr().wrapping_add(pos) as usize) % 4 == 0 && ((offset + pos as u64) % 4 == 0) {
        let rem_dwords = (len - pos) / 4;
        if rem_dwords > 0 {
            let st = unsafe {
                ((*pci).mem.read)(
                    pci,
                    PCI_IO_WIDTH_UINT32,
                    bar_idx,
                    offset + pos as u64,
                    rem_dwords,
                    dst.as_mut_ptr().add(pos) as *mut c_void,
                )
            };
            if is_err(st) {
                return false;
            }
            pos += rem_dwords * 4;
        }
    }

    // 4 KiB 8-byte-aligned bounce burst when host slice is unaligned while BAR offset is 4/8-byte aligned
    if pos + 8 <= len && ((offset + pos as u64) % 4 == 0) {
        let mut bounce = [0u64; 512]; // 4096 bytes, guaranteed 8-byte aligned
        while pos + 8 <= len {
            let chunk_bytes = (len - pos).min(4096) & !7usize;
            if chunk_bytes == 0 {
                break;
            }
            let cur_off = offset + pos as u64;
            let mut ok = false;
            if cur_off % 8 == 0 {
                let st = unsafe {
                    ((*pci).mem.read)(
                        pci,
                        PCI_IO_WIDTH_UINT64,
                        bar_idx,
                        cur_off,
                        chunk_bytes / 8,
                        bounce.as_mut_ptr() as *mut c_void,
                    )
                };
                ok = !is_err(st);
            }
            if !ok {
                let st = unsafe {
                    ((*pci).mem.read)(
                        pci,
                        PCI_IO_WIDTH_UINT32,
                        bar_idx,
                        cur_off,
                        chunk_bytes / 4,
                        bounce.as_mut_ptr() as *mut c_void,
                    )
                };
                if is_err(st) {
                    return false;
                }
            }
            let bbytes =
                unsafe { core::slice::from_raw_parts(bounce.as_ptr() as *const u8, chunk_bytes) };
            dst[pos..pos + chunk_bytes].copy_from_slice(bbytes);
            pos += chunk_bytes;
        }
    }

    // Sub-8-byte / unaligned-offset tail read
    while pos < len {
        let chunk = (len - pos).min(4);
        let aligned_off = (offset + pos as u64) & !3u64;
        let intra = ((offset + pos as u64) & 3) as usize;
        let take = chunk.min(4 - intra);
        let mut word = 0u32;
        if is_err(unsafe {
            ((*pci).mem.read)(
                pci,
                PCI_IO_WIDTH_UINT32,
                bar_idx,
                aligned_off,
                1,
                &mut word as *mut u32 as *mut c_void,
            )
        }) {
            return false;
        }
        let wb = word.to_le_bytes();
        dst[pos..pos + take].copy_from_slice(&wb[intra..intra + take]);
        pos += take;
    }
    true
}

/// Fast 64-bit / 32-bit burst PCIe BAR write with an 8-byte-aligned 4 KiB stack bounce buffer.
unsafe fn pci_bar_mem_write(pci: *mut PciIoProtocol, bar_idx: u8, offset: u64, src: &[u8]) -> bool {
    let mut pos = 0usize;
    let len = src.len();

    if (src.as_ptr() as usize) % 8 == 0 && (offset % 8 == 0) && len >= 8 {
        let qwords = len / 8;
        let st = unsafe {
            ((*pci).mem.write)(
                pci,
                PCI_IO_WIDTH_UINT64,
                bar_idx,
                offset,
                qwords,
                src.as_ptr() as *const c_void,
            )
        };
        if !is_err(st) {
            pos = qwords * 8;
        }
    }
    if pos < len && (src.as_ptr().wrapping_add(pos) as usize) % 4 == 0 && ((offset + pos as u64) % 4 == 0) {
        let rem_dwords = (len - pos) / 4;
        if rem_dwords > 0 {
            let st = unsafe {
                ((*pci).mem.write)(
                    pci,
                    PCI_IO_WIDTH_UINT32,
                    bar_idx,
                    offset + pos as u64,
                    rem_dwords,
                    src.as_ptr().add(pos) as *const c_void,
                )
            };
            if is_err(st) {
                return false;
            }
            pos += rem_dwords * 4;
        }
    }

    if pos + 8 <= len && ((offset + pos as u64) % 4 == 0) {
        let mut bounce = [0u64; 512];
        while pos + 8 <= len {
            let chunk_bytes = (len - pos).min(4096) & !7usize;
            if chunk_bytes == 0 {
                break;
            }
            let bbytes =
                unsafe { core::slice::from_raw_parts_mut(bounce.as_mut_ptr() as *mut u8, chunk_bytes) };
            bbytes.copy_from_slice(&src[pos..pos + chunk_bytes]);
            let cur_off = offset + pos as u64;
            let mut ok = false;
            if cur_off % 8 == 0 {
                let st = unsafe {
                    ((*pci).mem.write)(
                        pci,
                        PCI_IO_WIDTH_UINT64,
                        bar_idx,
                        cur_off,
                        chunk_bytes / 8,
                        bounce.as_ptr() as *const c_void,
                    )
                };
                ok = !is_err(st);
            }
            if !ok {
                let st = unsafe {
                    ((*pci).mem.write)(
                        pci,
                        PCI_IO_WIDTH_UINT32,
                        bar_idx,
                        cur_off,
                        chunk_bytes / 4,
                        bounce.as_ptr() as *const c_void,
                    )
                };
                if is_err(st) {
                    return false;
                }
            }
            pos += chunk_bytes;
        }
    }

    while pos < len {
        let aligned_off = (offset + pos as u64) & !3u64;
        let intra = ((offset + pos as u64) & 3) as usize;
        let take = (len - pos).min(4 - intra);
        let mut word = 0u32;
        if take < 4 {
            if is_err(unsafe {
                ((*pci).mem.read)(
                    pci,
                    PCI_IO_WIDTH_UINT32,
                    bar_idx,
                    aligned_off,
                    1,
                    &mut word as *mut u32 as *mut c_void,
                )
            }) {
                return false;
            }
        }
        let mut wb = word.to_le_bytes();
        wb[intra..intra + take].copy_from_slice(&src[pos..pos + take]);
        word = u32::from_le_bytes(wb);
        if is_err(unsafe {
            ((*pci).mem.write)(
                pci,
                PCI_IO_WIDTH_UINT32,
                bar_idx,
                aligned_off,
                1,
                &word as *const u32 as *const c_void,
            )
        }) {
            return false;
        }
        pos += take;
    }
    true
}

#[derive(Clone, Copy, Debug)]
struct StagedTensor {
    raw_offset: usize,
    nbytes: usize,
    dtype: u32,
    rows: usize,
    cols: usize,
    gpu_idx: usize,
    bar_idx: u8,
    vram_offset: u64,
    row0_fnv64: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct ProtoTensor {
    raw_offset: usize,
    nbytes: usize,
    dtype: u32,
    rows: usize,
    cols: usize,
}

#[inline]
fn fnv1a_64_exact(data: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h ^ (data.len() as u64)
}

/// Multi-GPU Bare-Metal Accelerator Manager (`BareGpuManager`).
pub struct BareGpuManager {
    pub gpus: Vec<BareGpuDevice>,
    pub mode: GpuMode,
    pub compute_proto: *mut EfiGpuComputeProtocol,
    pub compute_proto_name: String,
    staged: Vec<StagedTensor>,
    proto_uploaded: Vec<ProtoTensor>,
    dma_scratch: Vec<u8>,
    batch_acts: Vec<PreparedAct>,
    pub staged_model_name: String,
    /// Last prefetched VRAM swap tensor `(raw_offset, nbytes, gpu_idx, vram_offset, row0_fnv64)` cached in `dma_scratch`.
    cached_vram_tensor: Option<(usize, usize, usize, u64, u64)>,
    pub dma_calls: u64,
    pub dma_bytes_read: u64,
    pub dram_fast_hits: u64,
    pub proto_calls: u64,
    pub fallback_calls: u64,
}

impl BareGpuManager {
    pub fn empty(mode: GpuMode) -> Self {
        Self {
            gpus: Vec::new(),
            mode,
            compute_proto: core::ptr::null_mut(),
            compute_proto_name: String::new(),
            staged: Vec::new(),
            proto_uploaded: Vec::new(),
            dma_scratch: Vec::new(),
            batch_acts: Vec::new(),
            staged_model_name: String::new(),
            cached_vram_tensor: None,
            dma_calls: 0,
            dma_bytes_read: 0,
            dram_fast_hits: 0,
            proto_calls: 0,
            fallback_calls: 0,
        }
    }

    pub fn from_simulated(gpus: Vec<BareGpuDevice>, mode: GpuMode) -> Self {
        let mut mgr = Self::empty(mode);
        mgr.gpus = gpus;
        mgr
    }

    /// Attach or replace a pluggable `EFI_NANOJSLLM_GPU_COMPUTE_PROTOCOL` driver instance.
    /// Validates `revision == 1` and evicts any prior protocol state cleanly.
    pub unsafe fn attach_compute_protocol(&mut self, proto: *mut EfiGpuComputeProtocol) -> bool {
        if !self.compute_proto.is_null() && self.compute_proto != proto {
            let _ = unsafe { ((*self.compute_proto).evict_all)(self.compute_proto) };
        }
        self.proto_uploaded.clear();
        self.compute_proto = core::ptr::null_mut();
        self.compute_proto_name.clear();
        if proto.is_null() {
            return false;
        }
        if unsafe { (*proto).revision } != 1 {
            return false;
        }
        let _ = unsafe { ((*proto).evict_all)(proto) };
        let mut nbuf = [0u8; 96];
        let n = unsafe { ((*proto).device_name)(proto, nbuf.as_mut_ptr(), nbuf.len()) }.min(nbuf.len());
        if let Ok(s) = core::str::from_utf8(&nbuf[..n]) {
            self.compute_proto_name = String::from(s.trim());
        }
        if self.compute_proto_name.is_empty() {
            self.compute_proto_name = String::from("EFI-GPU-Compute");
        }
        self.compute_proto = proto;
        true
    }

    /// Probe UEFI handle database for any installed `EFI_NANOJSLLM_GPU_COMPUTE_PROTOCOL` (revision 1).
    pub unsafe fn probe_compute_protocol(&mut self, bs: *mut BootServices) -> bool {
        if bs.is_null() {
            return false;
        }
        let mut iface: *mut c_void = core::ptr::null_mut();
        if !is_err(unsafe {
            ((*bs).locate_protocol)(
                &GUID_NANOJSLLM_GPU_COMPUTE_PROTOCOL,
                core::ptr::null(),
                &mut iface,
            )
        }) && !iface.is_null()
        {
            return unsafe { self.attach_compute_protocol(iface as *mut EfiGpuComputeProtocol) };
        }
        false
    }

    /// Discover ALL PCIe Display/3D/Accelerator GPUs across all vendors, decode all 6 BARs + PCIe
    /// link capabilities + Option ROMs, carve out ALL active GOP framebuffers across all handles,
    /// and canary-verify physical VRAM apertures.
    pub unsafe fn discover(
        bs: *mut BootServices,
        primary_gop_fb: Option<(u64, u64)>,
        mode: GpuMode,
    ) -> Self {
        let mut mgr = Self::empty(mode);
        if bs.is_null() {
            return mgr;
        }

        let _ = unsafe { mgr.probe_compute_protocol(bs) };
        let gop_fbs = unsafe { collect_all_gop_framebuffers(bs, primary_gop_fb) };

        let mut count: usize = 0;
        let mut handles: *mut Handle = core::ptr::null_mut();
        let st = unsafe {
            ((*bs).locate_handle_buffer)(
                LOCATE_BY_PROTOCOL,
                &GUID_PCI_IO_PROTOCOL,
                core::ptr::null(),
                &mut count,
                &mut handles,
            )
        };
        if is_err(st) || handles.is_null() || count == 0 {
            if !handles.is_null() {
                let _ = unsafe { ((*bs).free_pool)(handles as *mut u8) };
            }
            return mgr;
        }

        for i in 0..count {
            let h = unsafe { *handles.add(i) };
            let mut iface: *mut c_void = core::ptr::null_mut();
            if is_err(unsafe { ((*bs).handle_protocol)(h, &GUID_PCI_IO_PROTOCOL, &mut iface) })
                || iface.is_null()
            {
                continue;
            }
            let pci = iface as *mut PciIoProtocol;

            // Read full 256-byte standard PCI config header + capability space (64 dwords)
            let mut cfg_u32 = [0u32; 64];
            let mut cfg_words = 64usize;
            if is_err(unsafe {
                ((*pci).pci.read)(
                    pci,
                    PCI_IO_WIDTH_UINT32,
                    0,
                    64,
                    cfg_u32.as_mut_ptr() as *mut c_void,
                )
            }) {
                cfg_words = 16;
                if is_err(unsafe {
                    ((*pci).pci.read)(
                        pci,
                        PCI_IO_WIDTH_UINT32,
                        0,
                        16,
                        cfg_u32.as_mut_ptr() as *mut c_void,
                    )
                }) {
                    continue;
                }
            }

            let vendor_id = (cfg_u32[0] & 0xFFFF) as u16;
            let device_id = ((cfg_u32[0] >> 16) & 0xFFFF) as u16;
            if vendor_id == 0xFFFF || vendor_id == 0x0000 {
                continue;
            }
            let pci_class = ((cfg_u32[2] >> 24) & 0xFF) as u8;
            let pci_subclass = ((cfg_u32[2] >> 16) & 0xFF) as u8;
            if pci_class != 0x03 && pci_class != 0x12 {
                continue;
            }

            let mut cfg_bytes = [0u8; 256];
            for w in 0..cfg_words {
                cfg_bytes[w * 4..w * 4 + 4].copy_from_slice(&cfg_u32[w].to_le_bytes());
            }
            let link = parse_pci_capabilities(&cfg_bytes[..cfg_words * 4], vendor_id);

            let mut seg = 0usize;
            let mut bus = 0usize;
            let mut dev = 0usize;
            let mut func = 0usize;
            let _ = unsafe { ((*pci).get_location)(pci, &mut seg, &mut bus, &mut dev, &mut func) };

            // 1. Decode raw BAR addresses & PCI config offsets using EDK2's sequential logical BarIndex
            let mut bars = [GpuBarInfo::default(); 6];
            let mut cfg10 = [0u32; 10];
            cfg10.copy_from_slice(&cfg_u32[..10]);
            let hdr_type = ((cfg_u32[3] >> 16) & 0x7F) as u8;
            let max_bar_cfg = match hdr_type {
                0 => 10,
                1 => 6,
                _ => 4,
            };
            let mut raw_idx = 4usize;
            let mut logical_bi = 0usize;
            while raw_idx < max_bar_cfg && logical_bi < 6 {
                let lo = cfg10[raw_idx];
                let is_64 = (lo & 1) == 0 && (lo & 0x6) == 0x4;
                let is_pref_cfg = (lo & 1) == 0 && (lo & 0x8) != 0;
                let cfg_off = (raw_idx * 4) as u8;
                let (addr, is_mmio, next_i) = decode_pci_bar(&cfg10, raw_idx, max_bar_cfg);
                bars[logical_bi] = GpuBarInfo {
                    index: logical_bi as u8,
                    cfg_offset: cfg_off,
                    base: addr,
                    size: 0,
                    is_mmio,
                    is_prefetchable: is_pref_cfg,
                    is_64bit: is_64,
                    wc_supported: false,
                };
                raw_idx = next_i;
                logical_bi += 1;
            }

            // 2. Enrich with exact ACPI QWORD/DWORD BAR sizes from UEFI GetBarAttributes (header-checked!)
            for bi in 0..6u8 {
                let mut supports: u64 = 0;
                let mut res_ptr: *mut c_void = core::ptr::null_mut();
                let gst = unsafe { ((*pci).get_bar_attributes)(pci, bi, &mut supports, &mut res_ptr) };
                if !res_ptr.is_null() {
                    if !is_err(gst) {
                        let tag = unsafe { *(res_ptr as *const u8) };
                        if tag == 0x79 {
                            // End Tag: unused logical BarIndex in EDK2 -> clear any stale slot
                            bars[bi as usize] = GpuBarInfo {
                                index: bi,
                                ..GpuBarInfo::default()
                            };
                        } else {
                            let min_body = match tag {
                                0x8A => Some(43usize),
                                0x87 => Some(23usize),
                                0x85 => Some(17usize),
                                0x86 => Some(9usize),
                                _ => None,
                            };
                            if let Some(mb) = min_body {
                                let hdr = unsafe { core::slice::from_raw_parts(res_ptr as *const u8, 3) };
                                let body_len = u16::from_le_bytes([hdr[1], hdr[2]]) as usize;
                                if body_len >= mb {
                                    let slice = unsafe {
                                        core::slice::from_raw_parts(res_ptr as *const u8, 3 + mb)
                                    };
                                    if let Some((base, size, is_mmio, is_pref, is_64)) =
                                        parse_acpi_bar_descriptor_ext(slice)
                                    {
                                        let b = &mut bars[bi as usize];
                                        b.index = bi;
                                        if base != 0 {
                                            b.base = base;
                                        }
                                        b.size = size;
                                        b.is_mmio = is_mmio;
                                        b.is_prefetchable = is_mmio && is_pref;
                                        b.is_64bit = b.is_64bit || is_64;
                                        b.wc_supported =
                                            (supports & EFI_PCI_IO_ATTRIBUTE_MEMORY_WRITE_COMBINE) != 0;
                                    }
                                }
                            }
                        }
                    }
                    let _ = unsafe { ((*bs).free_pool)(res_ptr as *mut u8) };
                }
            }

            // 3. Only request PCI Memory Space Enable if device is in D0 AND has an assigned non-zero MMIO BAR
            let mut cmd_reg = (cfg_u32[1] & 0xFFFF) as u16;
            let has_assigned_mmio = bars.iter().any(|b| b.is_mmio && b.base != 0);
            if (cmd_reg & 0x02) == 0 && link.power_d == 0 && has_assigned_mmio {
                let _ = unsafe {
                    ((*pci).attributes)(
                        pci,
                        EFI_PCI_IO_ATTR_OP_ENABLE,
                        EFI_PCI_IO_ATTRIBUTE_MEMORY,
                        core::ptr::null_mut(),
                    )
                };
                let mut w1 = 0u32;
                if !is_err(unsafe {
                    ((*pci).pci.read)(
                        pci,
                        PCI_IO_WIDTH_UINT32,
                        4,
                        1,
                        &mut w1 as *mut u32 as *mut c_void,
                    )
                }) {
                    cmd_reg = (w1 & 0xFFFF) as u16;
                }
            }

            let mem_on = (cmd_reg & 0x02) != 0 && link.power_d == 0;
            let mut pmc_boot0 = 0u32;
            if mem_on && vendor_id == 0x10DE && bars[0].is_mmio && bars[0].base != 0 {
                let mut v = 0u32;
                if !is_err(unsafe {
                    ((*pci).mem.read)(
                        pci,
                        PCI_IO_WIDTH_UINT32,
                        0,
                        0,
                        1,
                        &mut v as *mut u32 as *mut c_void,
                    )
                }) && v != 0xFFFF_FFFF
                {
                    pmc_boot0 = v;
                }
            }

            // Locate QEMU/Bochs/QXL DISPI MMIO BAR by hardware PCI config offset 0x18 (handles 32-bit & 64-bit BAR0!)
            let mut bochs_vram_bytes = 0u64;
            if mem_on && (vendor_id == 0x1234 || (vendor_id == 0x1B36 && device_id == 0x0100)) {
                if let Some(mmio_bar) = bars
                    .iter()
                    .copied()
                    .find(|b| b.cfg_offset == 0x18 && b.is_mmio && b.base != 0 && (b.size == 0 || b.size >= 0x1000))
                {
                    let mut dispi_id = 0u16;
                    let mut vmem_64k = 0u16;
                    let ok_id = !is_err(unsafe {
                        ((*pci).mem.read)(
                            pci,
                            PCI_IO_WIDTH_UINT16,
                            mmio_bar.index,
                            0x0500,
                            1,
                            &mut dispi_id as *mut u16 as *mut c_void,
                        )
                    });
                    let ok_vm = !is_err(unsafe {
                        ((*pci).mem.read)(
                            pci,
                            PCI_IO_WIDTH_UINT16,
                            mmio_bar.index,
                            0x0500 + (0x0Au64 << 1),
                            1,
                            &mut vmem_64k as *mut u16 as *mut c_void,
                        )
                    });
                    if ok_id && ok_vm && (0xB0C0..=0xB0C5).contains(&dispi_id) && vmem_64k > 0 {
                        bochs_vram_bytes = (vmem_64k as u64) * 65536;
                        if bars[0].size == 0 && bars[0].is_mmio && bars[0].base != 0 {
                            bars[0].size = bochs_vram_bytes;
                        }
                    }
                }
            }

            // Select best physical VRAM aperture BAR:
            // On physical silicon GPUs & Class 0x12 accelerators, STRICTLY require `b.is_prefetchable || contains_gop`
            // so non-prefetchable MMIO CSR / Global GTT register BARs are NEVER canary-probed!
            let vendor = GpuVendor::from_id(vendor_id);
            let allow_nonpref = pci_class == 0x03 && vendor.allows_non_prefetchable_vram();
            let mut best_bar: Option<u8> = None;
            let mut best_key = (false, false, 0u64);
            for b in &bars {
                if !b.is_mmio || b.base == 0 || b.size < (4 << 20) {
                    continue;
                }
                let contains_gop = gop_fbs
                    .iter()
                    .any(|&(fb, fsz)| fb >= b.base && fb < b.base.saturating_add(b.size) && fsz > 0);
                if !b.is_prefetchable && !contains_gop && !(allow_nonpref && b.size >= (8 << 20)) {
                    continue;
                }
                let key = (b.is_prefetchable, contains_gop, b.size);
                if best_bar.is_none() || key > best_key {
                    best_key = key;
                    best_bar = Some(b.index);
                }
            }

            let vram_total = best_bar.map(|bi| bars[bi as usize].size).unwrap_or(0);
            let rom_tag = if !unsafe { (*pci).rom_image }.is_null() && unsafe { (*pci).rom_size } >= 64 {
                let rlen = (unsafe { (*pci).rom_size } as usize).min(16384);
                let rslice = unsafe { core::slice::from_raw_parts((*pci).rom_image as *const u8, rlen) };
                extract_option_rom_tag(rslice)
            } else {
                None
            };

            let arch = decode_gpu_architecture(vendor_id, device_id, pci_class, pci_subclass, pmc_boot0);
            let gpu_idx = mgr.gpus.len();
            let mut gdev = BareGpuDevice {
                index: gpu_idx,
                seg,
                bus,
                dev,
                func,
                vendor_id,
                device_id,
                pci_class,
                pci_subclass,
                vendor,
                arch,
                link,
                bars,
                vram_bar_idx: best_bar,
                vram_total_bytes: vram_total,
                vram_safe_start: 0,
                vram_safe_end: 0,
                vram_alloc_cursor: 0,
                tier: VramTier::ProtectedCoAdapt,
                rebar_label: classify_rebar_label(vram_total),
                rom_tag,
                pmc_boot0,
                bochs_vram_bytes,
                wc_enabled: false,
                pci_handle: pci,
                sw_vram: None,
            };
            if mem_on {
                gdev.recompute_and_verify_apertures(&gop_fbs);
            }
            mgr.gpus.push(gdev);
        }

        let _ = unsafe { ((*bs).free_pool)(handles as *mut u8) };
        mgr
    }

    #[inline]
    pub fn gpu_count(&self) -> usize {
        self.gpus.len()
    }

    #[inline]
    pub fn verified_gpu_count(&self) -> usize {
        self.gpus
            .iter()
            .filter(|g| g.tier == VramTier::VerifiedAperture)
            .count()
    }

    pub fn total_usable_vram_bytes(&self) -> u64 {
        self.gpus.iter().map(|g| g.usable_vram_bytes()).sum()
    }

    pub fn total_used_vram_bytes(&self) -> u64 {
        self.gpus.iter().map(|g| g.used_vram_bytes()).sum()
    }

    pub fn staged_tensor_count(&self) -> usize {
        self.staged.len().max(self.proto_uploaded.len())
    }

    /// Short HUD badge string accurately reflecting active verified GPU(s) & heterogeneous multi-GPU setups.
    pub fn hud_badge(&self) -> String {
        if self.mode == GpuMode::Off {
            return String::from("GPU:OFF");
        }
        if !self.compute_proto.is_null() {
            return format!("GPU:{}", self.compute_proto_name);
        }
        let lead = self
            .gpus
            .iter()
            .find(|g| g.tier == VramTier::VerifiedAperture)
            .or_else(|| self.gpus.first());
        if let Some(g_lead) = lead {
            let suffix = match (self.mode, g_lead.tier) {
                (GpuMode::Vram, VramTier::VerifiedAperture) => "VRAM-DMA",
                (GpuMode::Auto, VramTier::VerifiedAperture) => "VRAM+SIMD",
                _ => "CoAdapt",
            };
            if self.gpus.len() > 1 {
                let same_vendor = self.gpus.iter().all(|g| g.vendor_id == g_lead.vendor_id);
                let vlabel = if same_vendor { g_lead.vendor.name() } else { "Multi" };
                format!("GPU:{}x{}({})", self.gpus.len(), vlabel, suffix)
            } else {
                format!("GPU:{}({})", g_lead.vendor.name(), suffix)
            }
        } else {
            String::from("GPU:None")
        }
    }

    /// Evict all staged VRAM / Compute-Protocol tensors and reset GPU allocators.
    pub fn evict_all(&mut self) {
        self.staged.clear();
        self.proto_uploaded.clear();
        self.staged_model_name.clear();
        self.cached_vram_tensor = None;
        for g in &mut self.gpus {
            g.vram_alloc_cursor = g.vram_safe_start;
        }
        if !self.compute_proto.is_null() {
            let _ = unsafe { ((*self.compute_proto).evict_all)(self.compute_proto) };
        }
    }

    /// Safe live GOP resolution switch handler (single-GOP test helper).
    pub fn on_gop_changed(&mut self, new_gop_fb: Option<(u64, u64)>) {
        let fbs: Vec<(u64, u64)> = new_gop_fb.into_iter().collect();
        self.on_gop_list_changed(&fbs);
    }

    /// Safe live GOP resolution switch handler across all system GOP framebuffers.
    pub fn on_gop_list_changed(&mut self, gop_fbs: &[(u64, u64)]) {
        self.evict_all();
        for g in &mut self.gpus {
            g.recompute_and_verify_apertures(gop_fbs);
        }
    }

    fn quarantine_gpu(&mut self, gpu_idx: usize) {
        if let Some(g) = self.gpus.get_mut(gpu_idx) {
            g.tier = VramTier::ProtectedCoAdapt;
            g.vram_alloc_cursor = g.vram_safe_start;
        }
        self.staged.retain(|s| s.gpu_idx != gpu_idx);
        if self.cached_vram_tensor.map(|c| c.2 == gpu_idx).unwrap_or(false) {
            self.cached_vram_tensor = None;
        }
    }

    /// Stage prioritized weight slices `[(raw_offset, nbytes, dtype, rows, cols)]` across
    /// `EfiGpuComputeProtocol` and all `VerifiedAperture` GPUs (64-byte aligned, head+tail verified).
    pub fn stage_tensors(
        &mut self,
        model_name: &str,
        raw: &[u8],
        tensors: &[(usize, usize, u32, usize, usize)],
    ) {
        self.evict_all();
        if self.mode == GpuMode::Off {
            return;
        }
        self.staged_model_name = String::from(model_name);

        let mut max_tensor_bytes = 0usize;
        let has_proto = !self.compute_proto.is_null();
        let has_vram = self.verified_gpu_count() > 0;
        if !has_proto && !has_vram {
            return;
        }

        let mut next_gpu_rr = 0usize;
        let ngpu = self.gpus.len();

        for &(off, nbytes, dtype, rows, cols) in tensors {
            let rb = row_bytes(dtype, cols);
            if nbytes == 0
                || rb == 0
                || rows.checked_mul(rb) != Some(nbytes)
                || off.checked_add(nbytes).map_or(true, |e| e > raw.len())
            {
                continue;
            }
            let slice = &raw[off..off + nbytes];

            // 1. Upload to hardware EfiGpuComputeProtocol if installed
            if has_proto && self.proto_uploaded.binary_search_by_key(&off, |p| p.raw_offset).is_err() {
                let st = unsafe {
                    ((*self.compute_proto).upload_tensor)(
                        self.compute_proto,
                        off as u64,
                        dtype,
                        rows,
                        cols,
                        slice.as_ptr(),
                        nbytes,
                    )
                };
                if !is_err(st) {
                    let pos = self
                        .proto_uploaded
                        .binary_search_by_key(&off, |p| p.raw_offset)
                        .unwrap_or_else(|e| e);
                    self.proto_uploaded.insert(
                        pos,
                        ProtoTensor {
                            raw_offset: off,
                            nbytes,
                            dtype,
                            rows,
                            cols,
                        },
                    );
                }
            }

            // 2. Stage across verified physical GPU VRAM BAR pool (multi-GPU round-robin with spillover)
            if self.verified_gpu_count() > 0
                && self.staged.binary_search_by_key(&off, |s| s.raw_offset).is_err()
            {
                for attempt in 0..ngpu {
                    let gi = (next_gpu_rr + attempt) % ngpu;
                    if self.gpus[gi].tier != VramTier::VerifiedAperture {
                        continue;
                    }
                    let Some(bar_idx) = self.gpus[gi].vram_bar_idx else {
                        continue;
                    };
                    let aligned_cur = align_up_u64(self.gpus[gi].vram_alloc_cursor, 64);
                    let Some(end_cur) = aligned_cur.checked_add(nbytes as u64) else {
                        continue;
                    };
                    if end_cur > self.gpus[gi].vram_safe_end {
                        continue;
                    }
                    if self.gpus[gi].bar_write(bar_idx, aligned_cur, slice) {
                        // Spot-check BOTH first AND last 16 bytes on upload to catch partial/tail drops
                        let chk_len = nbytes.min(16);
                        let tail_off = aligned_cur + (nbytes - chk_len) as u64;
                        let mut head_chk = [0u8; 16];
                        let mut tail_chk = [0u8; 16];
                        let h_ok = self.gpus[gi].bar_read(bar_idx, aligned_cur, &mut head_chk[..chk_len])
                            && head_chk[..chk_len] == slice[..chk_len];
                        let t_ok = self.gpus[gi].bar_read(bar_idx, tail_off, &mut tail_chk[..chk_len])
                            && tail_chk[..chk_len] == slice[nbytes - chk_len..];
                        if !h_ok || !t_ok {
                            // Hardware dropped burst write -> quarantine gi AND purge all its staged tensors!
                            self.quarantine_gpu(gi);
                            continue;
                        }
                        self.gpus[gi].vram_alloc_cursor = end_cur;
                        let entry = StagedTensor {
                            raw_offset: off,
                            nbytes,
                            dtype,
                            rows,
                            cols,
                            gpu_idx: gi,
                            bar_idx,
                            vram_offset: aligned_cur,
                            row0_fnv64: fnv1a_64_exact(&slice[..rb]),
                        };
                        let pos = self
                            .staged
                            .binary_search_by_key(&off, |s| s.raw_offset)
                            .unwrap_or_else(|e| e);
                        self.staged.insert(pos, entry);
                        if nbytes > max_tensor_bytes {
                            max_tensor_bytes = nbytes;
                        }
                        next_gpu_rr = (gi + 1) % ngpu;
                        break;
                    } else {
                        self.quarantine_gpu(gi);
                    }
                }
            }
        }

        if !self.staged.is_empty() {
            let cap = max_tensor_bytes.min(256 * 1024);
            if self.dma_scratch.len() < cap {
                let mut buf = Vec::new();
                if buf.try_reserve_exact(cap).is_ok() {
                    buf.resize(cap, 0u8);
                    self.dma_scratch = buf;
                    self.cached_vram_tensor = None;
                }
            }
        }
    }

    fn ensure_dma_scratch(&mut self, min_row_bytes: usize) -> bool {
        if self.dma_scratch.len() >= min_row_bytes {
            return true;
        }
        let need = min_row_bytes.max(64 * 1024);
        let mut b = Vec::new();
        if b.try_reserve_exact(need).is_ok() {
            b.resize(need, 0u8);
            self.dma_scratch = b;
            self.cached_vram_tensor = None;
            true
        } else {
            false
        }
    }

    /// Execute Matrix-Vector multiply (`out[rows] = W[rows, cols] * x[cols]`) through the active
    /// universal GPU hierarchy (`EfiGpuComputeProtocol` -> `Vram` PCIe Burst DMA -> `SMP 2-Row AVX2`).
    #[allow(clippy::too_many_arguments)]
    pub fn matvec(
        &mut self,
        pool: &MpPool,
        raw_model: &[u8],
        raw_offset: usize,
        nbytes: usize,
        dtype: u32,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
        act: &mut PreparedAct,
        use_avx2: bool,
        use_f16c: bool,
    ) {
        let rb = row_bytes(dtype, cols);
        let Some(raw_end) = raw_offset.checked_add(nbytes) else {
            for v in out.iter_mut().take(rows) {
                *v = 0.0;
            }
            return;
        };
        if rb == 0
            || rows.checked_mul(rb) != Some(nbytes)
            || x.len() < cols
            || out.len() < rows
        {
            for v in out.iter_mut().take(rows) {
                *v = 0.0;
            }
            return;
        }

        if self.mode != GpuMode::Off {
            // 1. Hardware EFI GPU Compute Protocol fast path (exact 5-tuple shape verification!)
            if !self.compute_proto.is_null() {
                if let Ok(pidx) = self.proto_uploaded.binary_search_by_key(&raw_offset, |p| p.raw_offset) {
                    let pt = self.proto_uploaded[pidx];
                    if pt == (ProtoTensor { raw_offset, nbytes, dtype, rows, cols }) {
                        let st = unsafe {
                            ((*self.compute_proto).matvec)(
                                self.compute_proto,
                                raw_offset as u64,
                                dtype,
                                rows,
                                cols,
                                x.as_ptr(),
                                out.as_mut_ptr(),
                            )
                        };
                        if !is_err(st) {
                            self.proto_calls += 1;
                            return;
                        }
                        self.fallback_calls += 1;
                    }
                }
            }

            // 2. VRAM Swap Cache path (both `Auto` and `Vram` modes):
            // NEVER perform slow per-token PCIe BAR0 MMIO readbacks when weights are already resident in cached DRAM!
            // When a tensor is evicted from main RAM (`raw_end > raw_model.len()`), fetch ONCE into `dma_scratch`,
            // verify `row0_fnv64` on miss, and reuse cleanly across subsequent tokens.
            if self.mode == GpuMode::Vram && raw_end <= raw_model.len() {
                self.dram_fast_hits += 1;
            } else if raw_end > raw_model.len() {
                if let Ok(sidx) = self.staged.binary_search_by_key(&raw_offset, |s| s.raw_offset) {
                    let st = self.staged[sidx];
                    if st.nbytes == nbytes
                        && st.dtype == dtype
                        && st.rows == rows
                        && st.cols == cols
                        && self.gpus.get(st.gpu_idx).map(|g| g.tier == VramTier::VerifiedAperture).unwrap_or(false)
                        && self.ensure_dma_scratch(nbytes)
                    {
                        let cache_key = (raw_offset, nbytes, st.gpu_idx, st.vram_offset, st.row0_fnv64);
                        let hit = self.cached_vram_tensor == Some(cache_key);
                        let ok = if hit {
                            true
                        } else if self.gpus[st.gpu_idx].bar_read(st.bar_idx, st.vram_offset, &mut self.dma_scratch[..nbytes])
                            && fnv1a_64_exact(&self.dma_scratch[..rb]) == st.row0_fnv64
                        {
                            self.cached_vram_tensor = Some(cache_key);
                            self.dma_calls += 1;
                            self.dma_bytes_read += nbytes as u64;
                            true
                        } else {
                            self.cached_vram_tensor = None;
                            false
                        };
                        if ok {
                            matvec_bare(
                                pool,
                                dtype,
                                &self.dma_scratch[..nbytes],
                                rows,
                                cols,
                                &x[..cols],
                                &mut out[..rows],
                                act,
                                use_avx2,
                                use_f16c,
                            );
                            return;
                        }
                        self.quarantine_gpu(st.gpu_idx);
                        self.fallback_calls += 1;
                    }
                }
                for v in out.iter_mut().take(rows) {
                    *v = 0.0;
                }
                return;
            }
        }

        if raw_end > raw_model.len() {
            for v in out.iter_mut().take(rows) {
                *v = 0.0;
            }
            return;
        }

        // 3. Zero-copy SMP 2-row AVX2+FMA+F16C path (directly from cached DRAM)
        matvec_bare(
            pool,
            dtype,
            &raw_model[raw_offset..raw_end],
            rows,
            cols,
            &x[..cols],
            &mut out[..rows],
            act,
            use_avx2,
            use_f16c,
        );
    }

    /// Execute Multi-Token Batched GEMM (`out[batch, rows] = x[batch, cols] * W[rows, cols]^T`)
    /// with full FFI bounds checking, cached DRAM M=8 tiled SIMD, and VRAM Swap Cache fallback for evicted tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_batch(
        &mut self,
        pool: &MpPool,
        raw_model: &[u8],
        raw_offset: usize,
        nbytes: usize,
        dtype: u32,
        rows: usize,
        cols: usize,
        batch: usize,
        x_batch: &[f32],
        out_batch: &mut [f32],
        use_avx2: bool,
        use_f16c: bool,
    ) {
        if batch == 0 {
            return;
        }
        let rb = row_bytes(dtype, cols);
        let need_x = batch.checked_mul(cols);
        let need_o = batch.checked_mul(rows);
        let raw_end = raw_offset.checked_add(nbytes);
        if rb == 0
            || rows.checked_mul(rb) != Some(nbytes)
            || raw_end.is_none()
            || need_x.map_or(true, |nx| x_batch.len() < nx)
            || need_o.map_or(true, |no| out_batch.len() < no)
        {
            let lim = need_o.unwrap_or(out_batch.len()).min(out_batch.len());
            for v in out_batch.iter_mut().take(lim) {
                *v = 0.0;
            }
            return;
        }
        let raw_end = raw_end.unwrap();

        if self.mode != GpuMode::Off {
            // 1. Hardware EFI GPU Compute Protocol batched GEMM fast path
            if !self.compute_proto.is_null() {
                if let Ok(pidx) = self.proto_uploaded.binary_search_by_key(&raw_offset, |p| p.raw_offset) {
                    let pt = self.proto_uploaded[pidx];
                    if pt == (ProtoTensor { raw_offset, nbytes, dtype, rows, cols }) {
                        let st = unsafe {
                            ((*self.compute_proto).matmul_batch)(
                                self.compute_proto,
                                raw_offset as u64,
                                dtype,
                                rows,
                                cols,
                                batch,
                                x_batch.as_ptr(),
                                out_batch.as_mut_ptr(),
                            )
                        };
                        if !is_err(st) {
                            self.proto_calls += 1;
                            return;
                        }
                        self.fallback_calls += 1;
                    }
                }
            }

            // 2. VRAM Swap Cache fallback ONLY for evicted tensors (`raw_end > raw_model.len()`, both `Auto` & `Vram`).
            if self.mode == GpuMode::Vram && raw_end <= raw_model.len() {
                self.dram_fast_hits += 1;
            } else if raw_end > raw_model.len() {
                if let Ok(sidx) = self.staged.binary_search_by_key(&raw_offset, |s| s.raw_offset) {
                    let st = self.staged[sidx];
                    if st.nbytes == nbytes
                        && st.dtype == dtype
                        && st.rows == rows
                        && st.cols == cols
                        && self.gpus.get(st.gpu_idx).map(|g| g.tier == VramTier::VerifiedAperture).unwrap_or(false)
                        && self.ensure_dma_scratch(nbytes)
                    {
                        let cache_key = (raw_offset, nbytes, st.gpu_idx, st.vram_offset, st.row0_fnv64);
                        let hit = self.cached_vram_tensor == Some(cache_key);
                        let ok = if hit {
                            true
                        } else if self.gpus[st.gpu_idx].bar_read(st.bar_idx, st.vram_offset, &mut self.dma_scratch[..nbytes])
                            && fnv1a_64_exact(&self.dma_scratch[..rb]) == st.row0_fnv64
                        {
                            self.cached_vram_tensor = Some(cache_key);
                            self.dma_calls += 1;
                            self.dma_bytes_read += nbytes as u64;
                            true
                        } else {
                            self.cached_vram_tensor = None;
                            false
                        };
                        if ok {
                            matmul_batch_bare(
                                pool,
                                dtype,
                                &self.dma_scratch[..nbytes],
                                rows,
                                cols,
                                batch,
                                &x_batch[..batch * cols],
                                &mut out_batch[..batch * rows],
                                &mut self.batch_acts,
                                use_avx2,
                                use_f16c,
                            );
                            return;
                        }
                        self.quarantine_gpu(st.gpu_idx);
                        self.fallback_calls += 1;
                    }
                }
                for v in out_batch.iter_mut().take(batch * rows) {
                    *v = 0.0;
                }
                return;
            }
        }

        if raw_end > raw_model.len() {
            for v in out_batch.iter_mut().take(batch * rows) {
                *v = 0.0;
            }
            return;
        }

        matmul_batch_bare(
            pool,
            dtype,
            &raw_model[raw_offset..raw_end],
            rows,
            cols,
            batch,
            x_batch,
            out_batch,
            &mut self.batch_acts,
            use_avx2,
            use_f16c,
        );
    }

    /// Detailed multi-GPU hardware & VRAM status report for `/gpu` and `[TOOL:gpu]`.
    pub fn status_report(&self) -> String {
        let mut s = format!(
            "Universal Bare-Metal GPU Engine: mode={} | GPUs={} (verified_vram={}) | Usable VRAM={:.2} MB (staged {:.2} MB, {} tensors)\n",
            self.mode.name(),
            self.gpus.len(),
            self.verified_gpu_count(),
            (self.total_usable_vram_bytes() as f64) / 1_048_576.0,
            (self.total_used_vram_bytes() as f64) / 1_048_576.0,
            self.staged_tensor_count()
        );
        if !self.compute_proto.is_null() {
            let pv = unsafe { ((*self.compute_proto).vram_bytes)(self.compute_proto) };
            s.push_str(&format!(
                "  [EFI Compute Driver] {} (VRAM={:.1} MB, calls={})\n",
                self.compute_proto_name,
                (pv as f64) / 1_048_576.0,
                self.proto_calls
            ));
        }
        if self.gpus.is_empty() {
            s.push_str("  (No PCIe class 0x03/0x12 GPU endpoints detected)\n");
        }
        for g in &self.gpus {
            let tier_s = match g.tier {
                VramTier::VerifiedAperture => "Verified-VRAM-DMA",
                VramTier::ProtectedCoAdapt => "Protected-CoAdapt",
            };
            s.push_str(&format!(
                "  GPU#{} {:04X}:{:02X}:{:02X}.{} {} {} [{:04X}:{:04X}] | {} | {} | {}\n",
                g.index,
                g.seg,
                g.bus,
                g.dev,
                g.func,
                g.vendor.name(),
                g.arch,
                g.vendor_id,
                g.device_id,
                g.link.summary(),
                g.rebar_label,
                tier_s
            ));
            for b in &g.bars {
                if b.base != 0 || b.size != 0 {
                    let mark = if g.vram_bar_idx == Some(b.index) { "*" } else { " " };
                    s.push_str(&format!(
                        "    {}BAR{}: base=0x{:X} size={:.2} MB {} {}{}\n",
                        mark,
                        b.index,
                        b.base,
                        (b.size as f64) / 1_048_576.0,
                        if b.is_mmio { "MMIO" } else { "IO" },
                        if b.is_prefetchable { "Prefetchable" } else { "NonPref" },
                        if g.vram_bar_idx == Some(b.index) && g.wc_enabled { " [WC]" } else { "" }
                    ));
                }
            }
            if g.tier == VramTier::VerifiedAperture {
                s.push_str(&format!(
                    "     Safe VRAM Window: [0x{:X}..0x{:X}) = {:.2} MB usable ({:.2} MB used)\n",
                    g.vram_safe_start,
                    g.vram_safe_end,
                    (g.usable_vram_bytes() as f64) / 1_048_576.0,
                    (g.used_vram_bytes() as f64) / 1_048_576.0
                ));
            }
            if let Some(ref rt) = g.rom_tag {
                s.push_str(&format!("     VBIOS/GOP ROM: {}\n", rt));
            }
        }
        if self.dma_calls > 0 || self.proto_calls > 0 || self.fallback_calls > 0 {
            s.push_str(&format!(
                "  Telemetry: vram_dma_calls={} ({:.2} MB) | efi_compute_calls={} | fallbacks={}",
                self.dma_calls,
                (self.dma_bytes_read as f64) / 1_048_576.0,
                self.proto_calls,
                self.fallback_calls
            ));
        }
        while s.ends_with('\n') {
            s.pop();
        }
        s
    }

    /// Run a live bare-metal GPU VRAM DMA roundtrip + Tiled Batch-4 GEMM benchmark (`/gpu bench`).
    pub fn run_benchmark(&mut self, pool: &MpPool, use_avx2: bool, use_f16c: bool) -> String {
        let mut rep = String::new();
        // 1. Live Physical GPU VRAM BAR Write/Read Bandwidth + Bit-Exact Integrity Check
        if let Some(g) = self.gpus.iter_mut().find(|d| d.tier == VramTier::VerifiedAperture) {
            if let Some(bi) = g.vram_bar_idx {
                let test_off = align_up_u64(g.vram_alloc_cursor, 64);
                let avail = g.vram_safe_end.saturating_sub(test_off).min(256 * 1024) as usize;
                if avail >= 4096 {
                    let mut tx = vec![0u8; avail];
                    let mut rx = vec![0u8; avail];
                    for (i, b) in tx.iter_mut().enumerate() {
                        *b = ((i.wrapping_mul(131) ^ 0x5A) & 0xFF) as u8;
                    }
                    let t0 = rdtsc();
                    let wok = g.bar_write(bi, test_off, &tx);
                    let t1 = rdtsc();
                    let rok = wok && g.bar_read(bi, test_off, &mut rx);
                    let t2 = rdtsc();
                    let w_ms = tsc_to_ms(t1.saturating_sub(t0)).max(0.001);
                    let r_ms = tsc_to_ms(t2.saturating_sub(ts_mid_or(t1, t0))).max(0.001);
                    let exact = rok && tx == rx;
                    let mb = (avail as f64) / 1_048_576.0;
                    rep.push_str(&format!(
                        "GPU#{} {} VRAM DMA ({:.0} KB): write={:.1} MB/s ({:.2} ms) | read={:.1} MB/s ({:.2} ms) | bit_exact={}\n",
                        g.index,
                        g.vendor.name(),
                        (avail as f64) / 1024.0,
                        mb / (w_ms / 1000.0),
                        w_ms,
                        mb / (r_ms / 1000.0),
                        r_ms,
                        exact
                    ));
                }
            }
        }

        // 2. Tiled Batch-4 Q8_0 GEMM vs 4x Single-Token GEMV speedup & parity
        let rows = 512usize;
        let cols = 512usize;
        let batch = 4usize;
        let rb = 16 * 34;
        let mut weights = vec![0u8; rows * rb];
        for r in 0..rows {
            for b in 0..cols / 32 {
                let p = r * rb + b * 34;
                weights[p..p + 2].copy_from_slice(&0x3400u16.to_le_bytes());
                for j in 0..32 {
                    weights[p + 2 + j] = (((r * 7 + b * 13 + j * 3) % 97) as i8 - 48) as u8;
                }
            }
        }
        let mut xb = vec![0.0f32; batch * cols];
        for i in 0..xb.len() {
            xb[i] = (((i * 29) % 101) as f32 - 50.0) * 0.05;
        }
        let mut out_single = vec![0.0f32; batch * rows];
        let mut out_batch = vec![0.0f32; batch * rows];
        let mut act = PreparedAct::new();

        let iters = 16usize;
        let ts0 = rdtsc();
        for _ in 0..iters {
            for t in 0..batch {
                matvec_bare(
                    pool,
                    8,
                    &weights,
                    rows,
                    cols,
                    &xb[t * cols..(t + 1) * cols],
                    &mut out_single[t * rows..(t + 1) * rows],
                    &mut act,
                    use_avx2,
                    use_f16c,
                );
            }
        }
        let ts1 = rdtsc();
        for _ in 0..iters {
            matmul_batch_bare(
                pool,
                8,
                &weights,
                rows,
                cols,
                batch,
                &xb,
                &mut out_batch,
                &mut self.batch_acts,
                use_avx2,
                use_f16c,
            );
        }
        let ts2 = rdtsc();
        let single_ms = tsc_to_ms(ts1.saturating_sub(ts0)).max(0.001);
        let batch_ms = tsc_to_ms(ts2.saturating_sub(ts1)).max(0.001);
        let ops = (2 * rows * cols * batch * iters) as f64;
        let gops_single = ops / (single_ms * 1e6);
        let gops_batch = ops / (batch_ms * 1e6);
        let mut max_diff = 0.0f32;
        for i in 0..out_batch.len() {
            let d = (out_batch[i] - out_single[i]).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
        rep.push_str(&format!(
            "Q8_0 [512x512 x B=4]: Single-GEMV={:.2} GOPS ({:.2} ms) | Tiled-Batch4={:.2} GOPS ({:.2} ms, {:.2}x) | max_err={:.2e}",
            gops_single,
            single_ms,
            gops_batch,
            batch_ms,
            single_ms / batch_ms,
            max_diff
        ));
        rep
    }
}

#[inline(always)]
fn ts_mid_or(t1: u64, t0: u64) -> u64 {
    if t1 > 0 { t1 } else { t0 }
}
