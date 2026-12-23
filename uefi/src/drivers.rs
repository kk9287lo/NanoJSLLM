//! Self-Adapting Universal Bare-Metal Device Driver Manager (`DeviceHub`).
//!
//! Automatically enumerates ALL PCIe classes (GPU, NVMe, AHCI SATA, VirtIO, Intel HDA / AC'97
//! Audio, xHCI/EHCI USB, Ethernet NICs), UEFI Pointer (Mouse/Touchpad), and UEFI SimpleNetwork
//! interfaces at Ring-0, then synthesizes a hardware-adapted `AdaptiveProfile` (optimal KV
//! quantization, context ceiling, SMP thread budget, UI DPI scale, audio backend, graphics mode).

#![allow(dead_code)]

extern crate alloc;

use crate::efi::{
    BootServices, EfiTime, GUID_PCI_IO_PROTOCOL, GUID_SIMPLE_NETWORK_PROTOCOL, Handle,
    LOCATE_BY_PROTOCOL, PCI_IO_WIDTH_UINT32, PciIoProtocol, RuntimeServices, SimpleNetworkProtocol,
    is_err,
};
use crate::engine::KvQuant;
use crate::gpu_bare::decode_gpu_architecture;
use crate::hw::{CpuCaps, MpPool, decode_pci_bar, pci_device_in_d0};
pub use crate::input_bare::UnifiedPointer as PointerDriver;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ffi::c_void;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DeviceClass {
    Gpu,
    StorageNvme,
    StorageSata,
    AudioHda,
    AudioAc97,
    UsbHost,
    NetworkNic,
    VirtIo,
    Other,
}

impl DeviceClass {
    pub fn tag(self) -> &'static str {
        match self {
            DeviceClass::Gpu => "GPU",
            DeviceClass::StorageNvme => "NVMe",
            DeviceClass::StorageSata => "AHCI",
            DeviceClass::AudioHda => "HDA-Audio",
            DeviceClass::AudioAc97 => "AC97-Audio",
            DeviceClass::UsbHost => "USB-Host",
            DeviceClass::NetworkNic => "NIC",
            DeviceClass::VirtIo => "VirtIO",
            DeviceClass::Other => "PCIe",
        }
    }
}

#[derive(Clone, Debug)]
pub struct UniversalDevice {
    pub class: DeviceClass,
    pub seg: usize,
    pub bus: usize,
    pub dev: usize,
    pub func: usize,
    pub vendor_id: u16,
    pub device_id: u16,
    pub pci_class: u8,
    pub pci_subclass: u8,
    pub prog_if: u8,
    pub bar0: u64,
    pub bar1: u64,
    pub cmd_reg: u16,
    pub pmc_boot0: u32,
    pub vendor_name: &'static str,
    pub summary: String,
    pub pci_handle: *mut PciIoProtocol,
}

#[derive(Clone, Debug)]
pub struct NicInfo {
    pub mac: [u8; 6],
    pub link_up: bool,
    pub max_packet_size: u32,
}

/// Hardware-adapted execution parameters inferred automatically from bare-metal silicon.
#[derive(Clone, Debug)]
pub struct AdaptiveProfile {
    pub recommended_kv: KvQuant,
    pub recommended_ctx: usize,
    pub recommended_ui_scale: usize,
    pub use_avx2: bool,
    pub use_f16c: bool,
    pub smp_cores: usize,
    pub has_hda_audio: bool,
    pub has_pointer: bool,
    pub has_gpu_accel_candidate: bool,
    pub tier_label: String,
}

// Unified Multi-Handle SimplePointer + AbsolutePointer + PS/2 i8042 Driver is re-exported
// as `PointerDriver` from `crate::input_bare::UnifiedPointer`.

pub fn vendor_name_from_id(vid: u16) -> &'static str {
    match vid {
        0x10DE => "NVIDIA",
        0x1002 => "AMD",
        0x1022 => "AMD-FCH",
        0x8086 => "Intel",
        0x10EC => "Realtek",
        0x14E4 => "Broadcom",
        0x144D => "Samsung",
        0x15B7 => "WD/SanDisk",
        0x1987 => "Phison",
        0x1E0F => "Kioxia",
        0xC0A9 => "Micron",
        0x1B36 => "QEMU",
        0x1AF4 => "VirtIO",
        0x1234 => "Bochs/QEMU",
        0x15AD => "VMware",
        0x80EE => "VirtualBox",
        0x1414 => "Hyper-V",
        0x1A03 => "ASPEED",
        0x102B => "Matrox",
        0x1D94 => "MooreThreads",
        0x5143 => "Qualcomm",
        0x13B5 => "ARM",
        0x106B => "Apple",
        _ => "PCIe",
    }
}

pub fn classify_pci_device(
    vendor_id: u16,
    class_code: u8,
    subclass: u8,
    prog_if: u8,
) -> DeviceClass {
    if class_code == 0x03 || class_code == 0x12 {
        DeviceClass::Gpu
    } else if class_code == 0x01 && subclass == 0x08 && prog_if == 0x02 {
        DeviceClass::StorageNvme
    } else if class_code == 0x01 && subclass == 0x06 {
        DeviceClass::StorageSata
    } else if class_code == 0x04 && subclass == 0x03 {
        DeviceClass::AudioHda
    } else if class_code == 0x04 && subclass == 0x01 {
        DeviceClass::AudioAc97
    } else if class_code == 0x0C && subclass == 0x03 {
        DeviceClass::UsbHost
    } else if class_code == 0x02 {
        DeviceClass::NetworkNic
    } else if vendor_id == 0x1AF4 {
        DeviceClass::VirtIo
    } else {
        DeviceClass::Other
    }
}

pub struct DeviceHub {
    pub devices: Vec<UniversalDevice>,
    pub nics: Vec<NicInfo>,
    pub pointer: PointerDriver,
    pub profile: AdaptiveProfile,
}

impl DeviceHub {
    /// Scan all bare-metal PCIe devices, NICs, and Pointer devices, and compute `AdaptiveProfile`.
    pub unsafe fn discover(
        bs: *mut BootServices,
        caps: &CpuCaps,
        pool: &MpPool,
        ram_mb: u64,
        screen_w: usize,
        screen_h: usize,
    ) -> Self {
        let mut devices = Vec::new();
        let mut nics = Vec::new();

        if !bs.is_null() {
            // 1. Enumerate ALL PCIe endpoints via EFI_PCI_IO_PROTOCOL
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
            if !is_err(st) && !handles.is_null() {
                for i in 0..count {
                    let h = unsafe { *handles.add(i) };
                    let mut iface: *mut c_void = core::ptr::null_mut();
                    if is_err(unsafe { ((*bs).handle_protocol)(h, &GUID_PCI_IO_PROTOCOL, &mut iface) })
                        || iface.is_null()
                    {
                        continue;
                    }
                    let pci = iface as *mut PciIoProtocol;
                    let mut cfg = [0u32; 10];
                    if is_err(unsafe {
                        ((*pci).pci.read)(
                            pci,
                            PCI_IO_WIDTH_UINT32,
                            0,
                            cfg.len(),
                            cfg.as_mut_ptr() as *mut c_void,
                        )
                    }) {
                        continue;
                    }
                    let vendor_id = (cfg[0] & 0xFFFF) as u16;
                    let device_id = ((cfg[0] >> 16) & 0xFFFF) as u16;
                    if vendor_id == 0xFFFF || vendor_id == 0x0000 {
                        continue;
                    }
                    let cmd_reg = (cfg[1] & 0xFFFF) as u16;
                    let pci_class = ((cfg[2] >> 24) & 0xFF) as u8;
                    let pci_subclass = ((cfg[2] >> 16) & 0xFF) as u8;
                    let prog_if = ((cfg[2] >> 8) & 0xFF) as u8;

                    let class = classify_pci_device(vendor_id, pci_class, pci_subclass, prog_if);
                    if class == DeviceClass::Other {
                        continue;
                    }
                    let mut seg = 0;
                    let mut bus = 0;
                    let mut dev = 0;
                    let mut func = 0;
                    let _ = unsafe { ((*pci).get_location)(pci, &mut seg, &mut bus, &mut dev, &mut func) };

                    let hdr_type = ((cfg[3] >> 16) & 0x7F) as u8;
                    let max_bar = match hdr_type {
                        0 => 10,
                        1 => 6,
                        _ => 4,
                    };
                    let (bar0, bar0_mmio, next_i) = decode_pci_bar(&cfg, 4, max_bar);
                    let (bar1, _, _) = decode_pci_bar(&cfg, next_i, max_bar);

                    let mut pmc_boot0 = 0u32;
                    if class == DeviceClass::Gpu
                        && vendor_id == 0x10DE
                        && (cmd_reg & 0x2) != 0
                        && bar0_mmio
                        && bar0 != 0
                        && unsafe { pci_device_in_d0(pci) }
                    {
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

                    let vendor_name = vendor_name_from_id(vendor_id);
                    let usb_tag = if class == DeviceClass::UsbHost {
                        match prog_if {
                            0x40 => " USB4",
                            0x30 => " xHCI",
                            0x20 => " EHCI",
                            0x10 => " OHCI",
                            0x00 => " UHCI",
                            _ => "",
                        }
                    } else {
                        ""
                    };
                    let summary = if class == DeviceClass::Gpu {
                        let garch = decode_gpu_architecture(
                            vendor_id,
                            device_id,
                            pci_class,
                            pci_subclass,
                            pmc_boot0,
                        );
                        if pmc_boot0 != 0 {
                            format!(
                                "{} {} [{:04X}:{:04X}] BAR0=0x{:X} PMC=0x{:08X}",
                                vendor_name, garch, vendor_id, device_id, bar0, pmc_boot0
                            )
                        } else {
                            format!(
                                "{} {} [{:04X}:{:04X}] BAR0=0x{:X}",
                                vendor_name, garch, vendor_id, device_id, bar0
                            )
                        }
                    } else {
                        format!(
                            "{} {}{} [{:04X}:{:04X}] BAR0=0x{:X}",
                            vendor_name,
                            class.tag(),
                            usb_tag,
                            vendor_id,
                            device_id,
                            bar0
                        )
                    };
                    devices.push(UniversalDevice {
                        class,
                        seg,
                        bus,
                        dev,
                        func,
                        vendor_id,
                        device_id,
                        pci_class,
                        pci_subclass,
                        prog_if,
                        bar0,
                        bar1,
                        cmd_reg,
                        pmc_boot0,
                        vendor_name,
                        summary,
                        pci_handle: pci,
                    });
                }
                let _ = unsafe { ((*bs).free_pool)(handles as *mut u8) };
            }

            // 2. Enumerate UEFI SimpleNetworkProtocol NICs (MAC & link state)
            let mut ncount = 0usize;
            let mut nhandles: *mut Handle = core::ptr::null_mut();
            let nst = unsafe {
                ((*bs).locate_handle_buffer)(
                    LOCATE_BY_PROTOCOL,
                    &GUID_SIMPLE_NETWORK_PROTOCOL,
                    core::ptr::null(),
                    &mut ncount,
                    &mut nhandles,
                )
            };
            if !is_err(nst) && !nhandles.is_null() {
                for i in 0..ncount {
                    let h = unsafe { *nhandles.add(i) };
                    let mut iface: *mut c_void = core::ptr::null_mut();
                    if !is_err(unsafe { ((*bs).handle_protocol)(h, &GUID_SIMPLE_NETWORK_PROTOCOL, &mut iface) })
                        && !iface.is_null()
                    {
                        let snp = iface as *mut SimpleNetworkProtocol;
                        let mode_ptr = unsafe { (*snp).mode };
                        if !mode_ptr.is_null() {
                            let m = unsafe { &*mode_ptr };
                            let mut mac = [0u8; 6];
                            if m.current_address[..6].iter().any(|&b| b != 0) {
                                mac.copy_from_slice(&m.current_address[..6]);
                            } else {
                                mac.copy_from_slice(&m.permanent_address[..6]);
                            }
                            nics.push(NicInfo {
                                mac,
                                link_up: m.media_present_supported != 0 && m.media_present != 0,
                                max_packet_size: m.max_packet_size,
                            });
                        }
                    }
                }
                let _ = unsafe { ((*bs).free_pool)(nhandles as *mut u8) };
            }
        }

        let pointer = unsafe { PointerDriver::probe(bs, screen_w, screen_h) };
        let profile = Self::compute_adaptive_profile(&devices, caps, pool, ram_mb, screen_w, pointer.available);
        Self {
            devices,
            nics,
            pointer,
            profile,
        }
    }

    /// Pure deterministic profile adaptation (also directly unit-testable on host!).
    pub fn compute_adaptive_profile(
        devices: &[UniversalDevice],
        caps: &CpuCaps,
        pool: &MpPool,
        ram_mb: u64,
        screen_w: usize,
        has_pointer: bool,
    ) -> AdaptiveProfile {
        let has_hda_audio = devices.iter().any(|d| d.class == DeviceClass::AudioHda);
        let has_gpu_accel_candidate = devices.iter().any(|d| d.class == DeviceClass::Gpu);
        let recommended_kv = if ram_mb < 8192 {
            KvQuant::Q8
        } else {
            KvQuant::F32
        };
        let recommended_ctx = if ram_mb >= 524_288 {
            32768
        } else if ram_mb >= 131_072 {
            16384
        } else if ram_mb >= 24_576 {
            8192
        } else if ram_mb >= 8192 {
            4096
        } else if ram_mb >= 2048 {
            2048
        } else {
            1024
        };
        let recommended_ui_scale = if screen_w >= 2560 { 2 } else { 1 };
        let use_avx2 = caps.avx2 && caps.fma && caps.ring0_avx_enabled;
        let tier_label = if ram_mb >= 983_040 && pool.enabled_cpus >= 8 && use_avx2 {
            String::from("Terascale-Ring0 (1TB+ High-RAM SMP+AVX2)")
        } else if ram_mb >= 131_072 && pool.enabled_cpus >= 8 && use_avx2 {
            String::from("Server-Ring0 (128GB+ High-RAM SMP+AVX2)")
        } else if ram_mb >= 24_576 && pool.enabled_cpus >= 8 && use_avx2 {
            String::from("Workstation-Ring0 (High-RAM SMP+AVX2)")
        } else if ram_mb >= 4096 && use_avx2 {
            String::from("Standard-Ring0 (AVX2)")
        } else {
            String::from("Compact-Ring0 (Low-RAM Q8-KV)")
        };
        AdaptiveProfile {
            recommended_kv,
            recommended_ctx,
            recommended_ui_scale,
            use_avx2,
            use_f16c: caps.f16c,
            smp_cores: pool.enabled_cpus,
            has_hda_audio,
            has_pointer,
            has_gpu_accel_candidate,
            tier_label,
        }
    }

    pub fn first_hda(&self) -> Option<&UniversalDevice> {
        self.devices.iter().find(|d| d.class == DeviceClass::AudioHda)
    }

    pub fn count_class(&self, cls: DeviceClass) -> usize {
        self.devices.iter().filter(|d| d.class == cls).count()
    }
}

/// Read RTC hardware wall-clock time via UEFI RuntimeServices (`YYYY-MM-DD HH:MM:SS`).
pub unsafe fn read_rtc_string(rs: *mut RuntimeServices) -> String {
    if rs.is_null() {
        return String::from("0000-00-00 00:00:00");
    }
    let mut t = EfiTime::default();
    if is_err(unsafe { ((*rs).get_time)(&mut t, core::ptr::null_mut()) }) || t.year < 1990 {
        return String::from("RTC-N/A");
    }
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
        t.year, t.month, t.day, t.hour, t.minute, t.second
    )
}
