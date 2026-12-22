//! Dual-Backend Bare-Metal Persistent Settings & RAMFS Snapshot Storage (`config.rs`).
//!
//! Persists NanoJSLLM-UEFI configuration and live RAMFS files across reboots with ZERO OS:
//!   1. FAT32 EFI System Partition file: `\EFI\nanojsllm\config.ini` & `\EFI\nanojsllm\ramfs.pak`
//!      (human-editable on any PC when plugging in the USB stick!)
//!   2. UEFI Runtime Services NVRAM (`GetVariable`/`SetVariable` under `GUID_NANOJSLLM_CONFIG`)
//!      with IEEE CRC32 integrity envelope (persists in motherboard SPI Flash even on read-only media!).

#![allow(dead_code)]

extern crate alloc;

use crate::drivers::AdaptiveProfile;
use crate::efi::{
    EFI_BUFFER_TOO_SMALL, EFI_FILE_DIRECTORY, EFI_FILE_MODE_CREATE, EFI_FILE_MODE_READ,
    EFI_FILE_MODE_WRITE, EFI_SUCCESS, EFI_VARIABLE_NV_BS_RT, FileInfoHeader, FileProtocol,
    GUID_FILE_INFO, GUID_NANOJSLLM_CONFIG, RuntimeServices, SimpleFileSystemProtocol, is_err,
    str_to_utf16,
};
use crate::engine::{GenConfig, KvQuant};
use crate::gfx::ThemeId;
use crate::gpu_bare::GpuMode;
use crate::ring0_vm::RamFs;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

pub const CONFIG_ESP_DIR: &str = "EFI\\nanojsllm";
pub const CONFIG_ESP_PATH: &str = "EFI\\nanojsllm\\config.ini";
pub const RAMFS_ESP_PATH: &str = "EFI\\nanojsllm\\ramfs.pak";
pub const NVRAM_VAR_NAME: &str = "NanoJsllmConfig";

/// Standard IEEE 802.3 CRC32 (zero LUT memory overhead, deterministic `#![no_std]`).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

#[derive(Clone, Debug)]
pub struct PersistentConfig {
    pub default_model: String,
    pub kv_quant: KvQuant,
    pub ctx_limit: usize, // 0 = auto from hardware profile
    pub max_tokens: usize,
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub gfx_mode: Option<u32>, // None = auto-adapt
    pub theme: ThemeId,
    pub ui_scale: usize, // 0 = auto, 1 or 2 explicit
    pub audio_mode: String, // "auto" | "hda" | "pcspk" | "off"
    pub audio_volume: u8,
    pub boot_chime: bool,
    pub smp_enabled: bool,
    pub gpu_mode: GpuMode,
    pub system_prompt: String,
    pub source_label: String,
}

impl PersistentConfig {
    pub fn from_adaptive_profile(p: &AdaptiveProfile) -> Self {
        Self {
            default_model: String::new(),
            kv_quant: p.recommended_kv,
            ctx_limit: 0,
            max_tokens: 128,
            temp: 0.0,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.05,
            gfx_mode: None,
            theme: ThemeId::Obsidian,
            ui_scale: 0,
            audio_mode: String::from("auto"),
            audio_volume: 70,
            boot_chime: true,
            smp_enabled: true,
            gpu_mode: GpuMode::Auto,
            system_prompt: String::new(),
            source_label: String::from("auto-adapted"),
        }
    }

    pub fn effective_ctx(&self, p: &AdaptiveProfile) -> usize {
        if self.ctx_limit > 0 {
            self.ctx_limit.clamp(256, 32768)
        } else {
            p.recommended_ctx
        }
    }

    pub fn effective_ui_scale(&self, p: &AdaptiveProfile) -> usize {
        if self.ui_scale == 1 || self.ui_scale == 2 {
            self.ui_scale
        } else {
            p.recommended_ui_scale
        }
    }

    pub fn to_gen_config(&self) -> GenConfig {
        GenConfig {
            max_tokens: self.max_tokens.clamp(1, 4096),
            temp: self.temp.clamp(0.0, 2.0),
            top_k: self.top_k.clamp(1, 256),
            top_p: self.top_p.clamp(0.05, 1.0),
            repeat_penalty: self.repeat_penalty.clamp(1.0, 2.0),
        }
    }

    pub fn serialize_ini(&self) -> String {
        let kv = match self.kv_quant {
            KvQuant::F32 => "f32",
            KvQuant::Q8 => "q8",
        };
        let gm = match self.gfx_mode {
            Some(m) => format!("{}", m),
            None => String::from("auto"),
        };
        let mut out = String::new();
        out.push_str("# NanoJSLLM-UEFI v2.0.0 Persistent Configuration\n");
        out.push_str(&format!("default_model={}\n", sanitize_val(&self.default_model)));
        out.push_str(&format!("kv_quant={}\n", kv));
        out.push_str(&format!("ctx_limit={}\n", self.ctx_limit));
        out.push_str(&format!("max_tokens={}\n", self.max_tokens));
        out.push_str(&format!("temp={:.3}\n", self.temp));
        out.push_str(&format!("top_k={}\n", self.top_k));
        out.push_str(&format!("top_p={:.3}\n", self.top_p));
        out.push_str(&format!("repeat_penalty={:.3}\n", self.repeat_penalty));
        out.push_str(&format!("gfx_mode={}\n", gm));
        out.push_str(&format!("theme={}\n", self.theme.name()));
        out.push_str(&format!("ui_scale={}\n", self.ui_scale));
        out.push_str(&format!("audio_mode={}\n", sanitize_val(&self.audio_mode)));
        out.push_str(&format!("audio_volume={}\n", self.audio_volume));
        out.push_str(&format!("boot_chime={}\n", if self.boot_chime { 1 } else { 0 }));
        out.push_str(&format!("smp_enabled={}\n", if self.smp_enabled { 1 } else { 0 }));
        out.push_str(&format!("gpu_mode={}\n", self.gpu_mode.name()));
        out.push_str(&format!("system_prompt={}\n", sanitize_val(&self.system_prompt)));
        out
    }

    pub fn parse_ini_into(&mut self, text: &str) {
        let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
                continue;
            }
            let Some(eq) = line.find('=') else {
                continue;
            };
            let k = line[..eq].trim().to_ascii_lowercase();
            let v = line[eq + 1..].trim();
            match k.as_str() {
                "default_model" => self.default_model = String::from(v),
                "kv_quant" => {
                    if v.eq_ignore_ascii_case("q8") {
                        self.kv_quant = KvQuant::Q8;
                    } else if v.eq_ignore_ascii_case("f32") {
                        self.kv_quant = KvQuant::F32;
                    }
                }
                "ctx_limit" => {
                    if let Ok(n) = v.parse::<usize>() {
                        self.ctx_limit = n.min(32768);
                    }
                }
                "max_tokens" => {
                    if let Ok(n) = v.parse::<usize>() {
                        self.max_tokens = n.clamp(1, 4096);
                    }
                }
                "temp" => {
                    if let Ok(f) = v.parse::<f32>() {
                        if f.is_finite() {
                            self.temp = f.clamp(0.0, 2.0);
                        }
                    }
                }
                "top_k" => {
                    if let Ok(n) = v.parse::<usize>() {
                        self.top_k = n.clamp(1, 256);
                    }
                }
                "top_p" => {
                    if let Ok(f) = v.parse::<f32>() {
                        if f.is_finite() {
                            self.top_p = f.clamp(0.05, 1.0);
                        }
                    }
                }
                "repeat_penalty" => {
                    if let Ok(f) = v.parse::<f32>() {
                        if f.is_finite() {
                            self.repeat_penalty = f.clamp(1.0, 2.0);
                        }
                    }
                }
                "gfx_mode" => {
                    if v.eq_ignore_ascii_case("auto") || v.is_empty() {
                        self.gfx_mode = None;
                    } else if let Ok(m) = v.parse::<u32>() {
                        self.gfx_mode = Some(m);
                    }
                }
                "theme" => self.theme = ThemeId::from_name(v),
                "ui_scale" => {
                    if v.eq_ignore_ascii_case("auto") {
                        self.ui_scale = 0;
                    } else if let Ok(sc) = v.parse::<usize>() {
                        self.ui_scale = sc.min(2);
                    }
                }
                "audio_mode" => {
                    let al = v.to_ascii_lowercase();
                    if matches!(al.as_str(), "auto" | "hda" | "pcspk" | "off") {
                        self.audio_mode = al;
                    }
                }
                "audio_volume" => {
                    if let Ok(vol) = v.parse::<u8>() {
                        self.audio_volume = vol.min(100);
                    }
                }
                "boot_chime" => {
                    self.boot_chime = matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes");
                }
                "smp_enabled" => {
                    self.smp_enabled = matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes");
                }
                "gpu_mode" => {
                    if let Some(gm) = GpuMode::try_from_name(v) {
                        self.gpu_mode = gm;
                    }
                }
                "system_prompt" => self.system_prompt = String::from(v),
                _ => {}
            }
        }
    }

    /// Encode with CRC32 envelope `[NJCF, ver=1, crc32, ini_bytes]` for UEFI NVRAM.
    pub fn encode_nvram_blob(&self) -> Vec<u8> {
        let ini = self.serialize_ini();
        let payload = ini.as_bytes();
        let crc = crc32_ieee(payload);
        let mut out = Vec::with_capacity(12 + payload.len());
        out.extend_from_slice(b"NJCF");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    /// Decode & CRC32-verify NVRAM blob.
    pub fn decode_nvram_blob_into(&mut self, blob: &[u8]) -> Result<(), String> {
        if blob.len() < 12 || &blob[0..4] != b"NJCF" {
            return Err(String::from("Invalid NJCF NVRAM magic"));
        }
        let ver = u32::from_le_bytes([blob[4], blob[5], blob[6], blob[7]]);
        if ver != 1 {
            return Err(format!("Unsupported NJCF version {}", ver));
        }
        let expect_crc = u32::from_le_bytes([blob[8], blob[9], blob[10], blob[11]]);
        let payload = &blob[12..];
        if crc32_ieee(payload) != expect_crc {
            return Err(String::from("NJCF NVRAM CRC32 mismatch"));
        }
        let text = core::str::from_utf8(payload).map_err(|_| String::from("Invalid UTF-8 in NVRAM"))?;
        self.parse_ini_into(text);
        Ok(())
    }

    /// Load config from ESP `\EFI\nanojsllm\config.ini`, falling back to UEFI NVRAM, else auto-adapted.
    pub unsafe fn load_from_uefi(
        &mut self,
        sfs: Option<*mut SimpleFileSystemProtocol>,
        rs: *mut RuntimeServices,
    ) {
        if let Some(vol) = sfs {
            if let Ok(bytes) = unsafe { esp_read_file(vol, CONFIG_ESP_PATH) } {
                if let Ok(txt) = core::str::from_utf8(&bytes) {
                    self.parse_ini_into(txt);
                    self.source_label = String::from("ESP:\\EFI\\nanojsllm\\config.ini");
                    return;
                }
            }
        }
        if !rs.is_null() {
            let name = str_to_utf16(NVRAM_VAR_NAME);
            let mut buf = vec![0u8; 8192];
            let mut sz = buf.len();
            let mut attrs = 0u32;
            let mut st = unsafe {
                ((*rs).get_variable)(
                    name.as_ptr(),
                    &GUID_NANOJSLLM_CONFIG,
                    &mut attrs,
                    &mut sz,
                    buf.as_mut_ptr(),
                )
            };
            if st == EFI_BUFFER_TOO_SMALL && (12..=65536).contains(&sz) {
                buf.resize(sz, 0);
                st = unsafe {
                    ((*rs).get_variable)(
                        name.as_ptr(),
                        &GUID_NANOJSLLM_CONFIG,
                        &mut attrs,
                        &mut sz,
                        buf.as_mut_ptr(),
                    )
                };
            }
            if !is_err(st) && sz >= 12 && sz <= buf.len() {
                if self.decode_nvram_blob_into(&buf[..sz]).is_ok() {
                    self.source_label = String::from("UEFI-NVRAM");
                    return;
                }
            }
        }
        self.source_label = String::from("auto-adapted");
    }

    /// Save config to BOTH FAT32 ESP (`\EFI\nanojsllm\config.ini`) AND UEFI NVRAM (`SetVariable`).
    pub unsafe fn save_to_uefi(
        &self,
        sfs: Option<*mut SimpleFileSystemProtocol>,
        rs: *mut RuntimeServices,
    ) -> (bool, bool) {
        let mut esp_ok = false;
        let mut nvram_ok = false;

        if let Some(vol) = sfs {
            let ini = self.serialize_ini();
            esp_ok = unsafe { esp_write_file(vol, CONFIG_ESP_PATH, ini.as_bytes()) }.is_ok();
        }
        if !rs.is_null() {
            let name = str_to_utf16(NVRAM_VAR_NAME);
            let blob = self.encode_nvram_blob();
            let st = unsafe {
                ((*rs).set_variable)(
                    name.as_ptr(),
                    &GUID_NANOJSLLM_CONFIG,
                    EFI_VARIABLE_NV_BS_RT,
                    blob.len(),
                    blob.as_ptr(),
                )
            };
            nvram_ok = !is_err(st);
        }
        (esp_ok, nvram_ok)
    }

    /// Erase saved config from ESP & NVRAM (factory reset).
    pub unsafe fn clear_uefi(
        sfs: Option<*mut SimpleFileSystemProtocol>,
        rs: *mut RuntimeServices,
    ) {
        if let Some(vol) = sfs {
            let _ = unsafe { esp_delete_file(vol, CONFIG_ESP_PATH) };
            let _ = unsafe { esp_delete_file(vol, RAMFS_ESP_PATH) };
        }
        if !rs.is_null() {
            let name = str_to_utf16(NVRAM_VAR_NAME);
            let _ = unsafe {
                ((*rs).set_variable)(
                    name.as_ptr(),
                    &GUID_NANOJSLLM_CONFIG,
                    0,
                    0,
                    core::ptr::null(),
                )
            };
        }
    }
}

fn sanitize_val(s: &str) -> String {
    s.chars().filter(|&c| c != '\r' && c != '\n').collect()
}

// ── Persistent RAMFS Snapshot Packing (`NJRFS1` with IEEE CRC32) ──

pub fn pack_ramfs(fs: &RamFs) -> Vec<u8> {
    let entries = fs.list();
    let mut body = Vec::new();
    let mut written: u32 = 0;
    for (name, _) in &entries {
        if let Some(data) = fs.read(name) {
            let nb = name.as_bytes();
            if nb.is_empty() || nb.len() > 255 || data.len() > (u32::MAX as usize) {
                continue;
            }
            body.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            body.extend_from_slice(&(data.len() as u32).to_le_bytes());
            body.extend_from_slice(nb);
            body.extend_from_slice(data);
            written = written.saturating_add(1);
        }
    }
    let crc = crc32_ieee(&body);
    let mut out = Vec::with_capacity(16 + body.len());
    out.extend_from_slice(b"NJRFS1\0\0");
    out.extend_from_slice(&written.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&body);
    out
}

pub fn unpack_ramfs(blob: &[u8], fs: &mut RamFs) -> Result<usize, String> {
    if blob.len() < 16 || &blob[0..8] != b"NJRFS1\0\0" {
        return Err(String::from("Invalid NJRFS1 magic"));
    }
    let count = u32::from_le_bytes([blob[8], blob[9], blob[10], blob[11]]) as usize;
    if count > 4096 {
        return Err(String::from("NJRFS1 entry count exceeds cap"));
    }
    let expect_crc = u32::from_le_bytes([blob[12], blob[13], blob[14], blob[15]]);
    let body = &blob[16..];
    if crc32_ieee(body) != expect_crc {
        return Err(String::from("NJRFS1 CRC32 mismatch"));
    }
    // Two-phase atomic validation before mutating RamFs
    let mut parsed: Vec<(&str, &[u8])> = Vec::with_capacity(count.min(256));
    let mut off = 0usize;
    for _ in 0..count {
        let hdr_end = off.checked_add(6).ok_or_else(|| String::from("NJRFS1 offset overflow"))?;
        if hdr_end > body.len() {
            return Err(String::from("Truncated NJRFS1 entry header"));
        }
        let nlen = u16::from_le_bytes([body[off], body[off + 1]]) as usize;
        let dlen = u32::from_le_bytes([body[off + 2], body[off + 3], body[off + 4], body[off + 5]]) as usize;
        off = hdr_end;
        if nlen == 0 || nlen > 255 {
            return Err(String::from("Invalid NJRFS1 filename length"));
        }
        let name_end = off.checked_add(nlen).ok_or_else(|| String::from("NJRFS1 name overflow"))?;
        let data_end = name_end.checked_add(dlen).ok_or_else(|| String::from("NJRFS1 payload overflow"))?;
        if data_end > body.len() {
            return Err(String::from("Truncated NJRFS1 entry payload"));
        }
        let name = core::str::from_utf8(&body[off..name_end])
            .map_err(|_| String::from("Invalid UTF-8 filename in NJRFS1"))?;
        if name.trim_start_matches('/').is_empty() {
            return Err(String::from("Empty filename in NJRFS1"));
        }
        parsed.push((name, &body[name_end..data_end]));
        off = data_end;
    }
    for (name, data) in &parsed {
        fs.write(name, data);
    }
    Ok(parsed.len())
}

// ── UEFI FAT32 ESP File Helpers (Create Dirs, Clean Truncate-Write, Read, Delete) ──

unsafe fn ensure_esp_dir(root: *mut FileProtocol, dir: &str) {
    let w = str_to_utf16(dir);
    let mut h: *mut FileProtocol = core::ptr::null_mut();
    let st = unsafe {
        ((*root).open)(
            root,
            &mut h,
            w.as_ptr(),
            EFI_FILE_MODE_READ | EFI_FILE_MODE_WRITE | EFI_FILE_MODE_CREATE,
            EFI_FILE_DIRECTORY,
        )
    };
    if !is_err(st) && !h.is_null() {
        let _ = unsafe { ((*h).close)(h) };
    }
}

pub unsafe fn esp_read_file(sfs: *mut SimpleFileSystemProtocol, path: &str) -> Result<Vec<u8>, String> {
    if sfs.is_null() {
        return Err(String::from("Null ESP volume"));
    }
    let mut root: *mut FileProtocol = core::ptr::null_mut();
    if is_err(unsafe { ((*sfs).open_volume)(sfs, &mut root) }) || root.is_null() {
        return Err(String::from("Failed to open ESP volume"));
    }
    let w = str_to_utf16(path);
    let mut f: *mut FileProtocol = core::ptr::null_mut();
    if is_err(unsafe { ((*root).open)(root, &mut f, w.as_ptr(), EFI_FILE_MODE_READ, 0) }) || f.is_null() {
        let _ = unsafe { ((*root).close)(root) };
        return Err(format!("Not found: {}", path));
    }
    let mut info_buf = vec![0u8; 512];
    let mut info_sz = info_buf.len();
    let mut ist = unsafe { ((*f).get_info)(f, &GUID_FILE_INFO, &mut info_sz, info_buf.as_mut_ptr()) };
    if ist == EFI_BUFFER_TOO_SMALL && info_sz <= 65536 {
        info_buf.resize(info_sz, 0);
        ist = unsafe { ((*f).get_info)(f, &GUID_FILE_INFO, &mut info_sz, info_buf.as_mut_ptr()) };
    }
    if is_err(ist) || info_sz < core::mem::size_of::<FileInfoHeader>() {
        let _ = unsafe { ((*f).close)(f) };
        let _ = unsafe { ((*root).close)(root) };
        return Err(String::from("Failed get_info"));
    }
    let hdr = unsafe { core::ptr::read_unaligned(info_buf.as_ptr() as *const FileInfoHeader) };
    if (hdr.attribute & EFI_FILE_DIRECTORY) != 0 {
        let _ = unsafe { ((*f).close)(f) };
        let _ = unsafe { ((*root).close)(root) };
        return Err(String::from("Target ESP path is a directory"));
    }
    if hdr.file_size > 16 * 1024 * 1024 {
        let _ = unsafe { ((*f).close)(f) };
        let _ = unsafe { ((*root).close)(root) };
        return Err(String::from("ESP config/snapshot exceeds 16 MB cap"));
    }
    let file_size = hdr.file_size as usize;
    let mut data = Vec::new();
    if data.try_reserve_exact(file_size).is_err() {
        let _ = unsafe { ((*f).close)(f) };
        let _ = unsafe { ((*root).close)(root) };
        return Err(String::from("Out of memory reading ESP file"));
    }
    data.resize(file_size, 0);
    let mut got = 0usize;
    while got < file_size {
        let mut chunk = (file_size - got).min(1024 * 1024);
        let rst = unsafe { ((*f).read)(f, &mut chunk, data.as_mut_ptr().add(got)) };
        if is_err(rst) || chunk == 0 {
            let _ = unsafe { ((*f).close)(f) };
            let _ = unsafe { ((*root).close)(root) };
            return Err(String::from("Truncated or failed ESP read"));
        }
        got += chunk;
    }
    let _ = unsafe { ((*f).close)(f) };
    let _ = unsafe { ((*root).close)(root) };
    Ok(data)
}

pub unsafe fn esp_delete_file(sfs: *mut SimpleFileSystemProtocol, path: &str) -> Result<(), String> {
    if sfs.is_null() {
        return Err(String::from("Null ESP volume"));
    }
    let mut root: *mut FileProtocol = core::ptr::null_mut();
    if is_err(unsafe { ((*sfs).open_volume)(sfs, &mut root) }) || root.is_null() {
        return Err(String::from("Failed to open ESP volume"));
    }
    let w = str_to_utf16(path);
    let mut f: *mut FileProtocol = core::ptr::null_mut();
    let ost = unsafe { ((*root).open)(root, &mut f, w.as_ptr(), EFI_FILE_MODE_READ | EFI_FILE_MODE_WRITE, 0) };
    if ost == crate::efi::EFI_NOT_FOUND {
        let _ = unsafe { ((*root).close)(root) };
        return Ok(());
    }
    if is_err(ost) || f.is_null() {
        let _ = unsafe { ((*root).close)(root) };
        return Err(format!("Failed to open ESP file for delete (status=0x{:X})", ost));
    }
    // Per UEFI 2.10 §13.5, Delete() returns EFI_WARN_DELETE_FAILURE (non-error!) on failure
    let dst = unsafe { ((*f).delete)(f) };
    let _ = unsafe { ((*root).close)(root) };
    if dst != EFI_SUCCESS {
        return Err(format!("Failed to delete ESP file (status=0x{:X})", dst));
    }
    Ok(())
}

pub unsafe fn esp_write_file(sfs: *mut SimpleFileSystemProtocol, path: &str, data: &[u8]) -> Result<(), String> {
    if sfs.is_null() {
        return Err(String::from("Null ESP volume"));
    }
    let mut root: *mut FileProtocol = core::ptr::null_mut();
    if is_err(unsafe { ((*sfs).open_volume)(sfs, &mut root) }) || root.is_null() {
        return Err(String::from("Failed to open ESP volume"));
    }
    unsafe {
        ensure_esp_dir(root, "EFI");
        ensure_esp_dir(root, CONFIG_ESP_DIR);
    }
    // Delete old file first and verify EFI_SUCCESS (reject EFI_WARN_DELETE_FAILURE to prevent stale trailing bytes)
    let w = str_to_utf16(path);
    let mut old: *mut FileProtocol = core::ptr::null_mut();
    if !is_err(unsafe { ((*root).open)(root, &mut old, w.as_ptr(), EFI_FILE_MODE_READ | EFI_FILE_MODE_WRITE, 0) })
        && !old.is_null()
    {
        let dst = unsafe { ((*old).delete)(old) };
        if dst != EFI_SUCCESS {
            let _ = unsafe { ((*root).close)(root) };
            return Err(format!("Cannot replace read-only ESP file {} (status=0x{:X})", path, dst));
        }
    }

    let mut f: *mut FileProtocol = core::ptr::null_mut();
    let st = unsafe {
        ((*root).open)(
            root,
            &mut f,
            w.as_ptr(),
            EFI_FILE_MODE_READ | EFI_FILE_MODE_WRITE | EFI_FILE_MODE_CREATE,
            0,
        )
    };
    if is_err(st) || f.is_null() {
        let _ = unsafe { ((*root).close)(root) };
        return Err(format!("Failed to create ESP file {}", path));
    }
    let mut written = 0usize;
    while written < data.len() {
        let mut chunk = data.len() - written;
        let wst = unsafe { ((*f).write)(f, &mut chunk, data.as_ptr().add(written)) };
        if is_err(wst) || chunk == 0 {
            let _ = unsafe { ((*f).close)(f) };
            let _ = unsafe { ((*root).close)(root) };
            return Err(String::from("ESP write failed"));
        }
        written += chunk;
    }
    let fst = unsafe { ((*f).flush)(f) };
    let _ = unsafe { ((*f).close)(f) };
    let _ = unsafe { ((*root).close)(root) };
    if is_err(fst) {
        return Err(String::from("ESP flush failed"));
    }
    Ok(())
}
