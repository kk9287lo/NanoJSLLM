//! Ring-0 Bare-Metal Hardware Control:
//! - CPUID detection (vendor, brand, AVX2, FMA, F16C, AVX-512, POPCNT)
//! - Ring-0 CR0/CR4/XCR0 SIMD unlock (enables 256-bit AVX2+FMA+F16C even when UEFI leaves XCR0 off!)
//! - Calibrated RDTSC high-resolution monotonic timer
//! - COM1 (0x3F8) UART serial dual-console for headless servers & QEMU
//! - Direct PCIe GPU & NVMe discovery via `EFI_PCI_IO_PROTOCOL` (including NVIDIA `PMC_BOOT_0` arch decode)
//! - Bare-Metal SMP Multi-Core Parallel Dispatcher via `EFI_MP_SERVICES_PROTOCOL`

#![allow(dead_code)]

extern crate alloc;

use crate::efi::{
    BootServices, GUID_MP_SERVICES_PROTOCOL, GUID_PCI_IO_PROTOCOL, Handle, LOCATE_BY_PROTOCOL,
    MpServicesProtocol, PCI_IO_WIDTH_UINT32, PciIoProtocol, is_err,
};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

#[derive(Clone, Debug)]
pub struct CpuCaps {
    pub vendor: String,
    pub brand: String,
    pub sse42: bool,
    pub popcnt: bool,
    pub avx: bool,
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub avx512f: bool,
    pub avx512vnni: bool,
    pub xsave: bool,
    pub os_xsave: bool,
    pub ring0_avx_enabled: bool,
}

impl Default for CpuCaps {
    fn default() -> Self {
        Self {
            vendor: String::from("Unknown"),
            brand: String::from("x86_64 Bare-Metal CPU"),
            sse42: false,
            popcnt: false,
            avx: false,
            avx2: false,
            fma: false,
            f16c: false,
            avx512f: false,
            avx512vnni: false,
            xsave: false,
            os_xsave: false,
            ring0_avx_enabled: false,
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn cpuid(leaf: u32, subleaf: u32) -> (u32, u32, u32, u32) {
    let r = core::arch::x86_64::__cpuid_count(leaf, subleaf);
    (r.eax, r.ebx, r.ecx, r.edx)
}

pub fn detect_cpu() -> CpuCaps {
    let mut c = CpuCaps::default();
    #[cfg(target_arch = "x86_64")]
    {
        let (max_leaf, b0, c0, d0) = cpuid(0, 0);
        let mut vend = [0u8; 12];
        vend[0..4].copy_from_slice(&b0.to_le_bytes());
        vend[4..8].copy_from_slice(&d0.to_le_bytes());
        vend[8..12].copy_from_slice(&c0.to_le_bytes());
        if let Ok(s) = core::str::from_utf8(&vend) {
            c.vendor = String::from(s.trim());
        }

        if max_leaf >= 1 {
            let (_, _, ecx1, _) = cpuid(1, 0);
            c.sse42 = (ecx1 & (1 << 20)) != 0;
            c.popcnt = (ecx1 & (1 << 23)) != 0;
            c.xsave = (ecx1 & (1 << 26)) != 0;
            c.os_xsave = (ecx1 & (1 << 27)) != 0;
            c.avx = (ecx1 & (1 << 28)) != 0;
            c.f16c = (ecx1 & (1 << 29)) != 0;
            c.fma = (ecx1 & (1 << 12)) != 0;
        }
        if max_leaf >= 7 {
            let (_, ebx7, ecx7, _) = cpuid(7, 0);
            c.avx2 = (ebx7 & (1 << 5)) != 0;
            c.avx512f = (ebx7 & (1 << 16)) != 0;
            c.avx512vnni = (ecx7 & (1 << 11)) != 0;
        }

        let (max_ext, _, _, _) = cpuid(0x8000_0000, 0);
        if max_ext >= 0x8000_0004 {
            let mut brand_bytes = [0u8; 48];
            for i in 0..3u32 {
                let (ea, eb, ec, ed) = cpuid(0x8000_0002 + i, 0);
                let off = (i as usize) * 16;
                brand_bytes[off..off + 4].copy_from_slice(&ea.to_le_bytes());
                brand_bytes[off + 4..off + 8].copy_from_slice(&eb.to_le_bytes());
                brand_bytes[off + 8..off + 12].copy_from_slice(&ec.to_le_bytes());
                brand_bytes[off + 12..off + 16].copy_from_slice(&ed.to_le_bytes());
            }
            let end = brand_bytes.iter().position(|&b| b == 0).unwrap_or(48);
            if let Ok(s) = core::str::from_utf8(&brand_bytes[..end]) {
                let t = s.trim();
                if !t.is_empty() {
                    c.brand = String::from(t);
                }
            }
        }

        // Check XCR0 via safe inline xgetbv if OSXSAVE is already enabled
        if c.os_xsave {
            let xcr0 = unsafe { read_xcr0() };
            c.ring0_avx_enabled = c.avx && ((xcr0 & 0x6) == 0x6);
        }
    }
    c
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn read_xcr0() -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        core::arch::asm!(
            "xgetbv",
            in("ecx") 0u32,
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack)
        );
    }
    ((hi as u64) << 32) | (lo as u64)
}

/// Zero-allocation Ring-0 SIMD unlock safe for BOTH BSP and SMP AP cores!
/// Queries `CPUID(0xD, 0)` supported XCR0 bitmask BEFORE `xsetbv` to prevent `#GP(0)` on VMs/BIOSes.
/// Returns `(os_xsave_on, avx_enabled)`.
#[cfg(all(target_arch = "x86_64", feature = "uefi-entry"))]
pub unsafe fn unlock_current_core_simd_noalloc() -> (bool, bool) {
    let (max_leaf, _, _, _) = cpuid(0, 0);
    let mut has_xsave = false;
    let mut has_avx = false;
    if max_leaf >= 1 {
        let (_, _, ecx1, _) = cpuid(1, 0);
        has_xsave = (ecx1 & (1 << 26)) != 0;
        has_avx = (ecx1 & (1 << 28)) != 0;
    }
    unsafe {
        // 1. CR0: clear EM (bit 2) and TS (bit 3), set MP (bit 1)
        let mut cr0: u64;
        core::arch::asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack));
        cr0 = (cr0 & !((1 << 2) | (1 << 3))) | (1 << 1);
        core::arch::asm!("mov cr0, {}", in(reg) cr0, options(nomem, nostack));

        // 2. CR4: set OSFXSR (bit 9) and OSXMMEXCPT (bit 10); if XSAVE supported, set OSXSAVE (bit 18)
        let mut cr4: u64;
        core::arch::asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack));
        cr4 |= (1 << 9) | (1 << 10);
        if has_xsave {
            cr4 |= 1 << 18;
        }
        core::arch::asm!("mov cr4, {}", in(reg) cr4, options(nomem, nostack));

        // 3. XCR0: query CPUID(0xD, 0) supported mask BEFORE xsetbv so hypervisors never #GP(0)!
        if has_xsave && has_avx && max_leaf >= 0xD {
            let (xmask_lo, _, _, xmask_hi) = cpuid(0xD, 0);
            let supported = ((xmask_hi as u64) << 32) | (xmask_lo as u64);
            if (supported & 0x7) == 0x7 {
                let mut xcr0 = read_xcr0();
                xcr0 |= 0x7; // X87 | SSE | AVX (only bits we actually use; never blind-set AVX-512)
                let lo = xcr0 as u32;
                let hi = (xcr0 >> 32) as u32;
                core::arch::asm!(
                    "xsetbv",
                    in("ecx") 0u32,
                    in("eax") lo,
                    in("edx") hi,
                    options(nomem, nostack)
                );
                return (true, true);
            }
            return (true, false);
        }
        (has_xsave, false)
    }
}

/// Ring-0 Bare-Metal SIMD Unlock on BSP.
#[cfg(all(target_arch = "x86_64", feature = "uefi-entry"))]
pub unsafe fn unlock_ring0_simd(caps: &mut CpuCaps) {
    let (os_xsave, avx_on) = unsafe { unlock_current_core_simd_noalloc() };
    caps.os_xsave = os_xsave;
    caps.ring0_avx_enabled = avx_on;
}

#[cfg(not(all(target_arch = "x86_64", feature = "uefi-entry")))]
pub unsafe fn unlock_ring0_simd(_caps: &mut CpuCaps) {}

/// Zero-allocation AP core SIMD unlock (strictly NEVER calls BootServices/allocator!).
#[cfg(all(target_arch = "x86_64", feature = "uefi-entry"))]
pub unsafe fn unlock_current_core_avx_fast() {
    let _ = unsafe { unlock_current_core_simd_noalloc() };
}

// ── High-Resolution RDTSC Timer ──

static TSC_PER_US: AtomicU64 = AtomicU64::new(3000); // default 3.0 GHz until calibrated

#[inline(always)]
pub fn rdtsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// Calibrate RDTSC against UEFI `BootServices.Stall(10_000)` (10 ms) for exact tok/s & TTFT.
pub unsafe fn calibrate_tsc(bs: *mut BootServices) -> u64 {
    if bs.is_null() {
        return 3000;
    }
    let t0 = rdtsc();
    let _ = unsafe { ((*bs).stall)(10_000) };
    let t1 = rdtsc();
    let delta = t1.saturating_sub(t0);
    let per_us = (delta / 10_000).max(100);
    TSC_PER_US.store(per_us, Ordering::Relaxed);
    per_us
}

#[inline(always)]
pub fn tsc_to_ms(delta_cycles: u64) -> f64 {
    let per_us = TSC_PER_US.load(Ordering::Relaxed).max(1) as f64;
    (delta_cycles as f64) / (per_us * 1000.0)
}

#[inline(always)]
pub fn tsc_ghz_x100() -> u64 {
    // per_us == MHz; GHz*100 == MHz / 10
    TSC_PER_US.load(Ordering::Relaxed) / 10
}

// ── COM1 Serial Port (0x3F8) for Headless Bare-Metal / QEMU Dual Console ──

#[cfg(all(target_arch = "x86_64", feature = "uefi-entry"))]
#[inline(always)]
unsafe fn outb(port: u16, val: u8) {
    unsafe {
        core::arch::asm!("out dx, al", in("dx") port, in("al") val, options(nomem, nostack));
    }
}

#[cfg(all(target_arch = "x86_64", feature = "uefi-entry"))]
#[inline(always)]
unsafe fn inb(port: u16) -> u8 {
    let val: u8;
    unsafe {
        core::arch::asm!("in al, dx", out("al") val, in("dx") port, options(nomem, nostack));
    }
    val
}

static SERIAL_READY: AtomicBool = AtomicBool::new(false);

pub fn serial_init() {
    #[cfg(all(target_arch = "x86_64", feature = "uefi-entry"))]
    unsafe {
        let base: u16 = 0x3F8;
        // 0. Floating-bus & 16550 Scratch Register (offset +7) presence guard:
        // Prevents capacitive bus-hold false positives or infinite RX drains on legacy-free boards.
        if inb(base + 5) == 0xFF {
            SERIAL_READY.store(false, Ordering::Release);
            return;
        }
        outb(base + 7, 0x5A);
        let s1 = inb(base + 7);
        outb(base + 7, 0xA5);
        let s2 = inb(base + 7);
        if s1 != 0x5A || s2 != 0xA5 {
            SERIAL_READY.store(false, Ordering::Release);
            return;
        }

        outb(base + 1, 0x00); // Disable interrupts
        outb(base + 3, 0x80); // Enable DLAB
        outb(base + 0, 0x01); // 115200 baud lo
        outb(base + 1, 0x00); // 115200 baud hi
        outb(base + 3, 0x03); // 8N1
        outb(base + 2, 0xC7); // Enable & clear 14-byte FIFO
        // 16550 loopback presence probe with bounded LSR Data-Ready poll (safe on real 115200 baud UARTs)
        outb(base + 4, 0x1E); // Loopback mode
        outb(base + 0, 0xAE);
        let mut ready = false;
        for _ in 0..100_000u32 {
            let lsr = inb(base + 5);
            if lsr == 0xFF {
                break;
            }
            if (lsr & 0x01) != 0 {
                ready = true;
                break;
            }
            core::hint::spin_loop();
        }
        if ready && inb(base + 0) == 0xAE {
            // Bounded FIFO drain (max 32 bytes; never hangs on disconnected/spacing RS-232 RX line)
            for _ in 0..32u8 {
                let lsr = inb(base + 5);
                if lsr == 0xFF || (lsr & 0x01) == 0 {
                    break;
                }
                let _ = inb(base + 0);
            }
            outb(base + 4, 0x0B); // Normal operation (OUT2 | RTS | DTR)
            SERIAL_READY.store(true, Ordering::Release);
        } else {
            outb(base + 4, 0x00);
            SERIAL_READY.store(false, Ordering::Release);
        }
    }
}

pub fn serial_is_ready() -> bool {
    SERIAL_READY.load(Ordering::Acquire)
}

/// Non-blocking COM1 UART (0x3F8) RX poll; returns `Some(byte)` when LSR Data-Ready (bit 0) is set.
pub fn serial_try_read_byte() -> Option<u8> {
    #[cfg(all(target_arch = "x86_64", feature = "uefi-entry"))]
    unsafe {
        if !SERIAL_READY.load(Ordering::Acquire) {
            return None;
        }
        let base: u16 = 0x3F8;
        let lsr = inb(base + 5);
        if lsr != 0xFF && (lsr & 0x01) != 0 {
            Some(inb(base))
        } else {
            None
        }
    }
    #[cfg(not(all(target_arch = "x86_64", feature = "uefi-entry")))]
    {
        None
    }
}

/// Safe Ring-0 port `inb` wrapper (returns `0xFF` in non-UEFI host unit tests).
#[inline(always)]
pub unsafe fn port_inb(port: u16) -> u8 {
    #[cfg(all(target_arch = "x86_64", feature = "uefi-entry"))]
    unsafe {
        inb(port)
    }
    #[cfg(not(all(target_arch = "x86_64", feature = "uefi-entry")))]
    {
        let _ = port;
        0xFF
    }
}

/// Safe Ring-0 port `outb` wrapper (no-op in non-UEFI host unit tests).
#[inline(always)]
pub unsafe fn port_outb(port: u16, val: u8) {
    #[cfg(all(target_arch = "x86_64", feature = "uefi-entry"))]
    unsafe {
        outb(port, val);
    }
    #[cfg(not(all(target_arch = "x86_64", feature = "uefi-entry")))]
    {
        let _ = (port, val);
    }
}

pub fn serial_write_byte(b: u8) {
    #[cfg(all(target_arch = "x86_64", feature = "uefi-entry"))]
    unsafe {
        if !SERIAL_READY.load(Ordering::Acquire) {
            return;
        }
        let base: u16 = 0x3F8;
        let mut guard = 0u32;
        while (inb(base + 5) & 0x20) == 0 && guard < 10_000 {
            guard += 1;
        }
        outb(base, b);
    }
    #[cfg(not(all(target_arch = "x86_64", feature = "uefi-entry")))]
    let _ = b;
}

pub fn serial_write_str(s: &str) {
    for &b in s.as_bytes() {
        if b == b'\n' {
            serial_write_byte(b'\r');
        }
        serial_write_byte(b);
    }
}

pub fn serial_write_u64(mut n: u64) {
    if n == 0 {
        serial_write_byte(b'0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut i = 0;
    while n > 0 {
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        i += 1;
    }
    while i > 0 {
        i -= 1;
        serial_write_byte(buf[i]);
    }
}

// ── Bare-Metal PCIe GPU & NVMe Silicon Scanner ──

#[derive(Clone, Debug)]
pub struct PciDeviceInfo {
    pub seg: usize,
    pub bus: usize,
    pub dev: usize,
    pub func: usize,
    pub vendor_id: u16,
    pub device_id: u16,
    pub class_code: u8,
    pub subclass: u8,
    pub prog_if: u8,
    pub bar0: u64,
    pub bar1: u64,
    pub pmc_boot0: u32, // NVIDIA BAR0+0x0 GPU architecture ID when readable
    pub kind: &'static str,
    pub label: String,
}

/// Properly decode a PCI BAR at `cfg[idx]` (handles I/O BARs bit0=1, 32-bit MMIO, and 64-bit MMIO).
/// Returns `(decoded_base_addr, is_mmio, next_cfg_idx)`.
#[inline]
pub fn decode_pci_bar(cfg: &[u32; 10], idx: usize, max_bar_idx: usize) -> (u64, bool, usize) {
    if idx >= max_bar_idx || idx >= cfg.len() {
        return (0, false, idx);
    }
    let lo = cfg[idx];
    if (lo & 1) != 0 {
        // PCI I/O space BAR: bits [31:2]
        ((lo & !0x3) as u64, false, idx + 1)
    } else if (lo & 0x6) == 0x4 && idx + 1 < max_bar_idx && idx + 1 < cfg.len() {
        // 64-bit MMIO BAR: spans cfg[idx] (low) and cfg[idx+1] (high)
        let addr = ((cfg[idx + 1] as u64) << 32) | ((lo & !0xF) as u64);
        (addr, true, idx + 2)
    } else {
        // 32-bit MMIO BAR
        ((lo & !0xF) as u64, true, idx + 1)
    }
}

pub fn decode_nvidia_pmc_boot0(boot0: u32) -> &'static str {
    let arch = (boot0 >> 20) & 0x1FF;
    match arch {
        0x140..=0x14F => "Volta",
        0x160..=0x16F => "Turing",
        0x170..=0x17F => "Ampere",
        0x180..=0x18F => "Hopper",
        0x190..=0x19F => "Ada Lovelace",
        0x1A0..=0x1BF => "Blackwell",
        _ => "NVIDIA GPU",
    }
}

/// Safely verify via PCI Power Management capability (`0x01`) that an endpoint is in `D0`
/// before issuing any MMIO BAR read (prevents SERR#/NMI/#MC on `D3hot` Optimus/secondary GPUs).
pub unsafe fn pci_device_in_d0(pci: *mut PciIoProtocol) -> bool {
    if pci.is_null() {
        return false;
    }
    let mut cfg = [0u32; 64];
    let mut words = 64usize;
    if is_err(unsafe {
        ((*pci).pci.read)(pci, PCI_IO_WIDTH_UINT32, 0, 64, cfg.as_mut_ptr() as *mut c_void)
    }) {
        words = 16;
        if is_err(unsafe {
            ((*pci).pci.read)(pci, PCI_IO_WIDTH_UINT32, 0, 16, cfg.as_mut_ptr() as *mut c_void)
        }) {
            return false;
        }
    }
    let hdr_type = ((cfg[3] >> 16) & 0x7F) as u8;
    if hdr_type > 1 {
        return false;
    }
    let status = ((cfg[1] >> 16) & 0xFFFF) as u16;
    if (status & 0x0010) == 0 {
        return true; // No capability list -> legacy D0
    }
    let mut bytes = [0u8; 256];
    for i in 0..words {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&cfg[i].to_le_bytes());
    }
    let len = words * 4;
    let mut ptr = (bytes[0x34] & !0x03) as usize;
    let mut visited = [false; 64];
    for _ in 0..48 {
        if ptr < 0x40 || ptr + 4 > len {
            break;
        }
        let slot = ptr >> 2;
        if slot >= visited.len() || visited[slot] {
            break;
        }
        visited[slot] = true;
        let cap_id = bytes[ptr];
        let next_ptr = (bytes[ptr + 1] & !0x03) as usize;
        if cap_id == 0x01 && ptr + 6 <= len {
            let pmcsr = u16::from_le_bytes([bytes[ptr + 4], bytes[ptr + 5]]);
            return (pmcsr & 0x03) == 0;
        }
        if next_ptr == 0 {
            break;
        }
        ptr = next_ptr;
    }
    true
}

/// Enumerate PCIe GPUs and NVMe storage controllers directly via `EFI_PCI_IO_PROTOCOL`.
pub unsafe fn scan_pcie_devices(bs: *mut BootServices) -> Vec<PciDeviceInfo> {
    let mut out = Vec::new();
    if bs.is_null() {
        return out;
    }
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
        return out;
    }
    for i in 0..count {
        let h = unsafe { *handles.add(i) };
        let mut iface: *mut c_void = core::ptr::null_mut();
        if is_err(unsafe { ((*bs).handle_protocol)(h, &GUID_PCI_IO_PROTOCOL, &mut iface) }) || iface.is_null() {
            continue;
        }
        let pci = iface as *mut PciIoProtocol;
        let mut cfg = [0u32; 10]; // offsets 0x00..0x24 (Vendor/Dev, Cmd/Status, Class, BAR0..BAR5)
        if is_err(unsafe {
            ((*pci).pci.read)(pci, PCI_IO_WIDTH_UINT32, 0, cfg.len(), cfg.as_mut_ptr() as *mut c_void)
        }) {
            continue;
        }
        let vendor_id = (cfg[0] & 0xFFFF) as u16;
        let device_id = ((cfg[0] >> 16) & 0xFFFF) as u16;
        if vendor_id == 0xFFFF || vendor_id == 0x0000 {
            continue;
        }
        let class_code = ((cfg[2] >> 24) & 0xFF) as u8;
        let subclass = ((cfg[2] >> 16) & 0xFF) as u8;
        let prog_if = ((cfg[2] >> 8) & 0xFF) as u8;

        let is_gpu = class_code == 0x03;
        let is_nvme = class_code == 0x01 && subclass == 0x08 && prog_if == 0x02;
        if !is_gpu && !is_nvme {
            continue;
        }

        let mut seg = 0usize;
        let mut bus = 0usize;
        let mut dev = 0usize;
        let mut func = 0usize;
        let _ = unsafe { ((*pci).get_location)(pci, &mut seg, &mut bus, &mut dev, &mut func) };

        let hdr_type = ((cfg[3] >> 16) & 0x7F) as u8;
        let max_bar = match hdr_type {
            0 => 10,
            1 => 6,
            _ => 4,
        };
        let (bar0, bar0_mmio, next_i) = decode_pci_bar(&cfg, 4, max_bar);
        let (bar1, _, _) = decode_pci_bar(&cfg, next_i, max_bar);

        // Read-only PMC_BOOT_0 probe on NVIDIA GPUs ONLY when in D0 and Memory Space Enable is active
        let mut pmc_boot0 = 0u32;
        if is_gpu
            && vendor_id == 0x10DE
            && (cfg[1] & 0x2) != 0
            && bar0_mmio
            && bar0 != 0
            && unsafe { pci_device_in_d0(pci) }
        {
            let mut v = 0u32;
            if !is_err(unsafe {
                ((*pci).mem.read)(pci, PCI_IO_WIDTH_UINT32, 0, 0, 1, &mut v as *mut u32 as *mut c_void)
            }) && v != 0xFFFF_FFFF
            {
                pmc_boot0 = v;
            }
        }

        let vname = match vendor_id {
            0x10DE => "NVIDIA",
            0x1002 => "AMD",
            0x8086 => "Intel",
            0x144D => "Samsung",
            0x15B7 => "WD/SanDisk",
            0x1987 => "Phison",
            0x1E0F => "Kioxia",
            0xC0A9 => "Micron/Crucial",
            0x1B36 => "QEMU",
            _ => "PCIe",
        };
        let kind = if is_gpu { "GPU" } else { "NVMe" };
        let label = if is_gpu && vendor_id == 0x10DE && pmc_boot0 != 0 {
            format!(
                "{} {} [{:04X}:{:04X}] BAR0=0x{:X} PMC=0x{:08X}",
                vname,
                decode_nvidia_pmc_boot0(pmc_boot0),
                vendor_id,
                device_id,
                bar0,
                pmc_boot0
            )
        } else {
            format!("{} {} [{:04X}:{:04X}] BAR0=0x{:X}", vname, kind, vendor_id, device_id, bar0)
        };
        out.push(PciDeviceInfo {
            seg,
            bus,
            dev,
            func,
            vendor_id,
            device_id,
            class_code,
            subclass,
            prog_if,
            bar0,
            bar1,
            pmc_boot0,
            kind,
            label,
        });
    }
    let _ = unsafe { ((*bs).free_pool)(handles as *mut u8) };
    out
}

// ── Bare-Metal SMP Multi-Core Parallel Dispatcher (`EFI_MP_SERVICES_PROTOCOL`) ──

pub struct MpPool {
    mp: *mut MpServicesProtocol,
    pub total_cpus: usize,
    pub enabled_cpus: usize,
}

#[repr(C)]
struct MpJob {
    work_fn: fn(usize, usize, *const c_void),
    ctx: *const c_void,
    total_items: usize,
    chunk: usize,
    next_item: AtomicUsize,
}

extern "efiapi" fn ap_worker_trampoline(arg: *mut c_void) {
    #[cfg(all(target_arch = "x86_64", feature = "uefi-entry"))]
    unsafe {
        unlock_current_core_avx_fast();
    }
    let job = unsafe { &*(arg as *const MpJob) };
    loop {
        let start = job.next_item.fetch_add(job.chunk, Ordering::AcqRel);
        if start >= job.total_items {
            break;
        }
        let end = (start + job.chunk).min(job.total_items);
        (job.work_fn)(start, end, job.ctx);
    }
}

impl MpPool {
    pub fn single_core() -> Self {
        Self {
            mp: core::ptr::null_mut(),
            total_cpus: 1,
            enabled_cpus: 1,
        }
    }

    pub unsafe fn init(bs: *mut BootServices) -> Self {
        if bs.is_null() {
            return Self::single_core();
        }
        let mut iface: *mut c_void = core::ptr::null_mut();
        let st = unsafe { ((*bs).locate_protocol)(&GUID_MP_SERVICES_PROTOCOL, core::ptr::null(), &mut iface) };
        if is_err(st) || iface.is_null() {
            return Self::single_core();
        }
        let mp = iface as *mut MpServicesProtocol;
        let mut total = 1usize;
        let mut enabled = 1usize;
        if is_err(unsafe { ((*mp).get_number_of_processors)(mp, &mut total, &mut enabled) }) {
            return Self::single_core();
        }
        Self {
            mp,
            total_cpus: total.max(1),
            enabled_cpus: enabled.max(1),
        }
    }

    /// Execute `work_fn(start, end, ctx)` across all enabled bare-metal CPU cores using
    /// guided chunk work-stealing via UEFI `EFI_MP_SERVICES_PROTOCOL`.
    pub fn parallel_for(&self, total_items: usize, min_chunk: usize, work_fn: fn(usize, usize, *const c_void), ctx: *const c_void) {
        if total_items == 0 {
            return;
        }
        if self.mp.is_null() || self.enabled_cpus < 3 || total_items <= min_chunk * 2 {
            work_fn(0, total_items, ctx);
            return;
        }
        // Note: `StartupAllAPs` runs all APs in parallel and blocks BSP until they complete.
        // For maximum portability across UEFI firmware implementations, APs steal from `next_item`
        // (while if StartupAllAPs fails/returns error, BSP finishes any remaining work!).
        let chunk = ((total_items + self.enabled_cpus * 4 - 1) / (self.enabled_cpus * 4)).max(min_chunk);
        let mut job = MpJob {
            work_fn,
            ctx,
            total_items,
            chunk,
            next_item: AtomicUsize::new(0),
        };
        let _ = unsafe {
            ((*self.mp).startup_all_aps)(
                self.mp,
                ap_worker_trampoline,
                false, // parallel across all APs!
                core::ptr::null_mut(),
                0,
                &mut job as *mut MpJob as *mut c_void,
                core::ptr::null_mut(),
            )
        };
        // Finish any remaining items on BSP (guarantees 100% completion even if firmware APs declined)
        loop {
            let start = job.next_item.fetch_add(job.chunk, Ordering::AcqRel);
            if start >= job.total_items {
                break;
            }
            let end = (start + job.chunk).min(job.total_items);
            work_fn(start, end, ctx);
        }
    }
}
