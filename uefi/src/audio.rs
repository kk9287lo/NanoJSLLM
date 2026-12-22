//! Self-Adapting 3-Tier Bare-Metal Audio Driver (`AudioDriver`).
//!
//! Tier 1: Intel High Definition Audio (HDA / Azalia, PCI 04:03) direct Ring-0 MMIO
//!         controller bring-up (`GCAP`/`GCTL`/`STATESTS`) + Immediate Command codec probe
//!         (`ICW`/`IRR`/`ICS`) identifying Realtek, NVIDIA, AMD, Intel, Cirrus, QEMU codecs.
//! Tier 2: AC'97 (PCI 04:01) detection + 48 kHz stereo PCM sine/ADSR chime synthesizer & WAV decoder.
//! Tier 3: Universal x86 PIT Channel 2 PC Speaker (`0x42`/`0x43`/`0x61`) zero-driver fallback.

#![allow(dead_code)]

extern crate alloc;

use crate::drivers::{DeviceClass, DeviceHub};
use crate::efi::{BootServices, PCI_IO_WIDTH_UINT16, PCI_IO_WIDTH_UINT32, PciIoProtocol, is_err};
use crate::math::{TAU_F64, sincos_f64};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::ffi::c_void;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AudioBackend {
    HdaAndPcSpk,
    PcSpeaker,
    Silent,
}

impl AudioBackend {
    pub fn label(self) -> &'static str {
        match self {
            AudioBackend::HdaAndPcSpk => "Intel-HDA + PIT-PcSpk",
            AudioBackend::PcSpeaker => "PIT-PcSpk (Universal)",
            AudioBackend::Silent => "Silent/Muted",
        }
    }
}

#[derive(Clone, Debug)]
pub struct HdaCodecInfo {
    pub addr: u8,
    pub vendor_id: u16,
    pub device_id: u16,
    pub label: String,
}

#[derive(Clone, Debug)]
pub struct HdaControllerInfo {
    pub pci_vendor: u16,
    pub pci_device: u16,
    pub bar0: u64,
    pub vmaj: u8,
    pub vmin: u8,
    pub out_streams: u8,
    pub in_streams: u8,
    pub is_64bit: bool,
    pub state_sts: u16,
    pub codecs: Vec<HdaCodecInfo>,
}

pub struct AudioDriver {
    pub backend: AudioBackend,
    pub hda: Option<HdaControllerInfo>,
    pub has_ac97: bool,
    pub volume: u8, // 0..=100
    pub muted: bool,
    bs: *mut BootServices,
}

pub fn decode_hda_codec_vendor(vid: u16, did: u16) -> String {
    let v = match vid {
        0x10EC => "Realtek ALC",
        0x10DE => "NVIDIA HDMI/DP",
        0x1002 => "AMD HDMI/DP",
        0x8086 => "Intel HDMI/DP",
        0x1013 => "Cirrus Logic",
        0x14F1 => "Conexant",
        0x11D4 => "Analog Devices",
        0x111D => "IDT/Tempo",
        0x1AF4 | 0x1B36 => "QEMU HDA",
        _ => "HDA Codec",
    };
    format!("{} ({:04X}:{:04X})", v, vid, did)
}

unsafe fn pci_mmio_r16(pci: *mut PciIoProtocol, off: u64) -> Option<u16> {
    let mut v = 0u16;
    if is_err(unsafe {
        ((*pci).mem.read)(pci, PCI_IO_WIDTH_UINT16, 0, off, 1, &mut v as *mut u16 as *mut c_void)
    }) {
        None
    } else {
        Some(v)
    }
}

unsafe fn pci_mmio_r32(pci: *mut PciIoProtocol, off: u64) -> Option<u32> {
    let mut v = 0u32;
    if is_err(unsafe {
        ((*pci).mem.read)(pci, PCI_IO_WIDTH_UINT32, 0, off, 1, &mut v as *mut u32 as *mut c_void)
    }) {
        None
    } else {
        Some(v)
    }
}

unsafe fn pci_mmio_w16(pci: *mut PciIoProtocol, off: u64, val: u16) -> bool {
    !is_err(unsafe {
        ((*pci).mem.write)(pci, PCI_IO_WIDTH_UINT16, 0, off, 1, &val as *const u16 as *const c_void)
    })
}

unsafe fn pci_mmio_w32(pci: *mut PciIoProtocol, off: u64, val: u32) -> bool {
    !is_err(unsafe {
        ((*pci).mem.write)(pci, PCI_IO_WIDTH_UINT32, 0, off, 1, &val as *const u32 as *const c_void)
    })
}

/// Issue one Intel HDA Immediate Command (`ICW=0x60`, `IRR=0x64`, `ICS=0x68`) to query codec verb.
unsafe fn hda_immediate_verb(pci: *mut PciIoProtocol, bs: *mut BootServices, cad: u8, nid: u8, verb: u32) -> Option<u32> {
    // Per Intel HDA 1.0a §4.4.3, Immediate Commands are prohibited while CORBCTL.CORBRUN (0x4C bit 1) is active
    let corbctl = unsafe { pci_mmio_r16(pci, 0x4C)? };
    if corbctl == 0xFFFF || (corbctl & 0x2) != 0 {
        return None;
    }
    let cmd = ((cad as u32 & 0xF) << 28) | ((nid as u32 & 0x7F) << 20) | (verb & 0xF_FFFF);
    // Wait for ICB (bit 0) to clear; bail if unimplemented (0xFFFF) or timed out
    let mut ready = false;
    for _ in 0..20 {
        let ics = unsafe { pci_mmio_r16(pci, 0x68)? };
        if ics == 0xFFFF {
            return None;
        }
        if (ics & 0x1) == 0 {
            ready = true;
            break;
        }
        if !bs.is_null() {
            let _ = unsafe { ((*bs).stall)(50) };
        }
    }
    if !ready {
        return None;
    }
    // Clear IRV (bit 1) by writing 1, write ICW, then set ICB (bit 0)
    unsafe {
        if !pci_mmio_w16(pci, 0x68, 0x0002)
            || !pci_mmio_w32(pci, 0x60, cmd)
            || !pci_mmio_w16(pci, 0x68, 0x0001)
        {
            return None;
        }
    }
    for _ in 0..30 {
        let ics = unsafe { pci_mmio_r16(pci, 0x68)? };
        if ics == 0xFFFF {
            return None;
        }
        // Require IRV=1 and ICB=0 before reading IRR
        if (ics & 0x3) == 0x2 {
            let resp = unsafe { pci_mmio_r32(pci, 0x64)? };
            unsafe { pci_mmio_w16(pci, 0x68, 0x0002) };
            return Some(resp);
        }
        if !bs.is_null() {
            let _ = unsafe { ((*bs).stall)(50) };
        }
    }
    None
}

/// Probe and safely bring up the first Intel HDA controller on the PCIe bus.
unsafe fn probe_hda_controller(
    hub: &DeviceHub,
    bs: *mut BootServices,
) -> Option<HdaControllerInfo> {
    let dev = hub.first_hda()?;
    if dev.pci_handle.is_null() || (dev.cmd_reg & 0x2) == 0 || dev.bar0 == 0 {
        return None;
    }
    let pci = dev.pci_handle;
    let gcap = unsafe { pci_mmio_r16(pci, 0x00)? };
    if gcap == 0xFFFF || gcap == 0 {
        return None;
    }
    let ver16 = unsafe { pci_mmio_r16(pci, 0x02).unwrap_or(0x0100) };
    let vmin = (ver16 & 0xFF) as u8;
    let vmaj = (ver16 >> 8) as u8;
    let out_streams = ((gcap >> 12) & 0xF) as u8;
    let in_streams = ((gcap >> 8) & 0xF) as u8;
    let is_64bit = (gcap & 1) != 0;

    // Ensure controller is out of reset (GCTL.CRST bit 0 == 1)
    let mut gctl = unsafe { pci_mmio_r32(pci, 0x08)? };
    if gctl == 0xFFFF_FFFF {
        return None;
    }
    if (gctl & 1) == 0 {
        unsafe { pci_mmio_w32(pci, 0x08, gctl | 1) };
        for _ in 0..20 {
            if !bs.is_null() {
                let _ = unsafe { ((*bs).stall)(1000) };
            }
            gctl = unsafe { pci_mmio_r32(pci, 0x08).unwrap_or(0) };
            if gctl != 0xFFFF_FFFF && (gctl & 1) != 0 {
                break;
            }
        }
        if gctl == 0xFFFF_FFFF || (gctl & 1) == 0 {
            return None;
        }
        if !bs.is_null() {
            let _ = unsafe { ((*bs).stall)(2000) }; // wait for codec enumeration
        }
    }

    let state_sts = unsafe { pci_mmio_r16(pci, 0x0E)? };
    if state_sts == 0xFFFF {
        return None;
    }
    let mut codecs = Vec::new();
    for cad in 0..15u8 {
        if (state_sts & (1 << cad)) != 0 {
            // Verb 0xF0000 = Get Parameter: Vendor/Device ID
            if let Some(vid_did) = unsafe { hda_immediate_verb(pci, bs, cad, 0, 0xF0000) } {
                let vid = ((vid_did >> 16) & 0xFFFF) as u16;
                let did = (vid_did & 0xFFFF) as u16;
                if vid != 0 && vid != 0xFFFF {
                    codecs.push(HdaCodecInfo {
                        addr: cad,
                        vendor_id: vid,
                        device_id: did,
                        label: decode_hda_codec_vendor(vid, did),
                    });
                }
            }
        }
    }

    Some(HdaControllerInfo {
        pci_vendor: dev.vendor_id,
        pci_device: dev.device_id,
        bar0: dev.bar0,
        vmaj,
        vmin,
        out_streams,
        in_streams,
        is_64bit,
        state_sts,
        codecs,
    })
}

// ── PIT Channel 2 Universal PC Speaker Hardware I/O (Ring-0 x86) ──

#[cfg(all(target_arch = "x86_64", feature = "uefi-entry"))]
unsafe fn pit_speaker_on(freq_hz: u32) {
    let f = freq_hz.clamp(40, 12_000);
    let div = (1_193_182u32 / f).clamp(1, 65535) as u16;
    unsafe {
        core::arch::asm!("out 0x43, al", in("al") 0xB6u8, options(nomem, nostack));
        core::arch::asm!("out 0x42, al", in("al") (div & 0xFF) as u8, options(nomem, nostack));
        core::arch::asm!("out 0x42, al", in("al") (div >> 8) as u8, options(nomem, nostack));
        let mut cur: u8;
        core::arch::asm!("in al, 0x61", out("al") cur, options(nomem, nostack));
        if (cur & 0x03) != 0x03 {
            core::arch::asm!("out 0x61, al", in("al") cur | 0x03, options(nomem, nostack));
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "uefi-entry"))]
unsafe fn pit_speaker_off() {
    unsafe {
        let mut cur: u8;
        core::arch::asm!("in al, 0x61", out("al") cur, options(nomem, nostack));
        core::arch::asm!("out 0x61, al", in("al") cur & 0xFC, options(nomem, nostack));
    }
}

impl AudioDriver {
    pub fn software_silent() -> Self {
        Self {
            backend: AudioBackend::Silent,
            hda: None,
            has_ac97: false,
            volume: 70,
            muted: false,
            bs: core::ptr::null_mut(),
        }
    }

    pub unsafe fn init(hub: &DeviceHub, bs: *mut BootServices, mode_pref: &str, volume: u8) -> Self {
        let hda = unsafe { probe_hda_controller(hub, bs) };
        let has_ac97 = hub.count_class(DeviceClass::AudioAc97) > 0;
        let muted = mode_pref.eq_ignore_ascii_case("off") || volume == 0;
        let backend = if muted {
            AudioBackend::Silent
        } else if mode_pref.eq_ignore_ascii_case("pcspk") {
            AudioBackend::PcSpeaker
        } else if hda.is_some() {
            AudioBackend::HdaAndPcSpk
        } else {
            AudioBackend::PcSpeaker
        };
        Self {
            backend,
            hda,
            has_ac97,
            volume: volume.min(100),
            muted,
            bs,
        }
    }

    fn refresh_backend(&mut self) {
        self.backend = if self.muted || self.volume == 0 {
            AudioBackend::Silent
        } else if self.hda.is_some() {
            AudioBackend::HdaAndPcSpk
        } else {
            AudioBackend::PcSpeaker
        };
    }

    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        self.refresh_backend();
    }

    pub fn set_volume(&mut self, vol: u8) {
        self.volume = vol.min(100);
        self.refresh_backend();
    }

    pub fn status_report(&self) -> String {
        let mut s = format!(
            "Audio Backend: {} | Volume: {}% | Muted: {}",
            self.backend.label(),
            self.volume,
            self.muted
        );
        if let Some(ref h) = self.hda {
            s.push_str(&format!(
                "\n  Intel HDA v{}.{} [{:04X}:{:04X}] BAR0=0x{:X} (OutStreams={}, InStreams={}, 64bit={}, STATESTS=0x{:04X})",
                h.vmaj, h.vmin, h.pci_vendor, h.pci_device, h.bar0, h.out_streams, h.in_streams, h.is_64bit, h.state_sts
            ));
            for c in &h.codecs {
                s.push_str(&format!("\n    Codec #{}: {}", c.addr, c.label));
            }
            if h.codecs.is_empty() {
                s.push_str("\n    (No HDA codecs asserted STATESTS; universal PIT audio active)");
            }
        } else if self.has_ac97 {
            s.push_str("\n  AC'97 controller detected (universal PIT audio active)");
        }
        s
    }

    /// Play a pure tone via bare-metal PIT Channel 2 (respects mute & volume).
    pub fn play_tone(&self, freq_hz: u32, duration_ms: u32) {
        if self.muted || self.volume == 0 || self.backend == AudioBackend::Silent || duration_ms == 0 {
            return;
        }
        #[cfg(all(target_arch = "x86_64", feature = "uefi-entry"))]
        unsafe {
            pit_speaker_on(freq_hz);
            if !self.bs.is_null() {
                let _ = ((*self.bs).stall)((duration_ms as usize) * 1000);
            }
            pit_speaker_off();
        }
        #[cfg(not(all(target_arch = "x86_64", feature = "uefi-entry")))]
        let _ = (freq_hz, duration_ms);
    }

    pub fn play_boot_chime(&self) {
        // Warm rising C5 -> E5 -> G5 -> C6 startup chord
        for &(f, ms) in &[(523u32, 45u32), (659, 45), (784, 55), (1047, 85)] {
            self.play_tone(f, ms);
        }
    }

    pub fn play_done_chime(&self) {
        for &(f, ms) in &[(880u32, 35u32), (1319, 55)] {
            self.play_tone(f, ms);
        }
    }

    pub fn play_error_beep(&self) {
        self.play_tone(240, 80);
    }
}

// ── `#![no_std]` 48 kHz Stereo PCM Tone/Chime Synthesizer & RIFF/WAV Decoder ──

/// Synthesize an ADSR-enveloped stereo `i16` PCM tone buffer (zero-dep `#![no_std]`).
pub fn synth_tone_pcm_i16(freq_hz: f64, duration_ms: u32, sample_rate: u32, volume_pct: u8) -> Vec<i16> {
    let sr = sample_rate.clamp(8_000, 192_000) as u64;
    let dur = duration_ms.min(60_000) as u64;
    let n_frames = ((sr * dur) / 1000) as usize;
    let Some(n_samples) = n_frames.checked_mul(2) else {
        return Vec::new();
    };
    let mut out = vec![0i16; n_samples];
    if n_frames == 0 || volume_pct == 0 {
        return out;
    }
    let gain = ((volume_pct.min(100) as f64) / 100.0) * 28000.0;
    let attack = (n_frames / 10).max(1);
    let release = (n_frames / 4).max(1);
    let dt = TAU_F64 * freq_hz / (sample_rate.max(1) as f64);
    for i in 0..n_frames {
        let env = if i < attack {
            (i as f64) / (attack as f64)
        } else if i + release > n_frames {
            ((n_frames - i) as f64) / (release as f64)
        } else {
            1.0
        };
        let (s, _) = sincos_f64((i as f64) * dt);
        let sample = (s * env * gain).clamp(-32767.0, 32767.0) as i16;
        out[i * 2] = sample;
        out[i * 2 + 1] = sample;
    }
    out
}

/// Zero-dependency RIFF/WAVE PCM16 header + sample parser for bare-metal audio playback.
pub fn parse_wav_pcm16(bytes: &[u8]) -> Result<(u32, u16, Vec<i16>), String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(String::from("Not a valid RIFF/WAVE file"));
    }
    let mut pos = 12usize;
    let mut sample_rate = 0u32;
    let mut channels = 0u16;
    let mut bits = 0u16;
    let mut pcm: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]) as usize;
        pos += 8;
        if pos + sz > bytes.len() {
            break;
        }
        if id == b"fmt " && sz >= 16 {
            let fmt = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            if fmt != 1 {
                return Err(format!("Unsupported WAV format {} (only PCM=1)", fmt));
            }
            channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            sample_rate = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]);
            bits = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
        } else if id == b"data" {
            pcm = Some(&bytes[pos..pos + sz]);
        }
        pos += sz + (sz & 1);
    }
    if bits != 16 || sample_rate == 0 || channels == 0 {
        return Err(String::from("WAV must be 16-bit PCM"));
    }
    let data = pcm.ok_or_else(|| String::from("WAV missing data chunk"))?;
    let mut samples = Vec::with_capacity(data.len() / 2);
    for c in data.chunks_exact(2) {
        samples.push(i16::from_le_bytes([c[0], c[1]]));
    }
    Ok((sample_rate, channels, samples))
}
