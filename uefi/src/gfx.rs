//! Self-Adapting Multi-Mode Bare-Metal Graphics Driver (`GfxDriver`).
//!
//! Features:
//! - Enumerates ALL UEFI GOP display modes via `QueryMode` and auto-selects optimal native
//!   resolution (`choose_best_mode`, upgrading away from low-res 640x480/800x600 boot defaults!).
//! - Supports ALL 4 UEFI GOP pixel formats: `BGRX`, `RGBX`, arbitrary `Bitmask` (dynamic shift/mask),
//!   and `BltOnly` (`GOP.blt` `EfiBltBufferToVideo` fallback!).
//! - Double-buffered RAM compositor with Dirty-Rect damage tracking & `u64` 2-pixel burst VRAM flushes
//!   (ZERO screen tearing and ZERO flicker on uncached MMIO GOP framebuffers!).
//! - Runtime mode switching (`/gfx mode <idx>`), 1x/2x HiDPI font scaling, 3 clean built-in themes
//!   (`obsidian`, `warm`, `amber`), progress bars, and bare-metal mouse cursor overlay.

#![allow(dead_code)]

extern crate alloc;

use crate::efi::{
    BltPixel, BootServices, EFI_BLT_BUFFER_TO_VIDEO, GUID_GRAPHICS_OUTPUT_PROTOCOL,
    GraphicsOutputModeInfo, GraphicsOutputProtocol, PIXEL_BGRX_8BIT, PIXEL_BITMASK,
    PIXEL_BLT_ONLY, PIXEL_RGBX_8BIT, PixelBitmask, is_err,
};
use alloc::vec;
use alloc::vec::Vec;
use core::ffi::c_void;

pub const MASCOT_W: usize = 32;
pub const MASCOT_H: usize = 32;
/// 48-color pixel-art palette (+ index 0 = transparent) extracted from `shell/assets/nanojsllm.ico`.
pub const MASCOT_PALETTE: [u32; 49] = [
    0x000000, 0x7EA1BF, 0x361A1B, 0xE8F7FC, 0xD38345, 0x586066, 0xE7CD8F, 0x7D551B,
    0xBBC4E0, 0xA0877A, 0xF5AB5D, 0x503E3D, 0x6683A6, 0x9F6D56, 0xC0B9B4, 0x8DC1D4,
    0xBDA885, 0xE7D8BA, 0x9E7328, 0xD2E4EE, 0x74583B, 0x9F9590, 0xDCBC77, 0xB0DAEA,
    0xB89147, 0x9DB1C8, 0x45312D, 0xAF805F, 0xDD914E, 0x7293B2, 0xCDAC67, 0xC3CED5,
    0x99CADB, 0xD3BD91, 0x86B2CA, 0x94818C, 0x61452D, 0xB06D46, 0xA5BAD9, 0xF7BB72,
    0xC8B49E, 0xCBD5E3, 0xE0EEF3, 0x422410, 0xD6CDC0, 0x675A5A, 0xE6A45D, 0xDFCCAC,
    0xADACB0,
];
pub const MASCOT_PIXELS: [u8; 1024] = [
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,15,32,23,23,32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,34,32, 0, 0,25,23,23,32,32,32,23, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,23,15,12,25,19,32,32,32,32,32,15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0, 0, 1,23,32, 1, 1,23,23,32,32,32,32,15,29, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0, 0,34,23,15, 1,32,23,23,32,32,32,15, 1,29,34,32,32,15,34, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0, 0,34,23,34, 1,32,32,15,32,32,15, 1,34,23,23,32,32,32,23,34, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0,12,15,32, 1,34,32,15,15,15,15,15,15,15,32,23,32,32,32,32, 1, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 1, 1, 1,15,34,34,15,34,15,15,34,34,34,15,15,15,15,34, 1,29, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0,25,25,32,34, 1,15,15,34,34,34,15,34, 1,15,34,34,15, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0,
     0, 0, 0, 0,29,23,32,15,15,15,15,15,15,34,34,15, 1,15,15,34,15,15,15,34,15,15,32,34, 0, 0, 0, 0,
     0, 0, 0, 0, 1,23,32,15,15,15,15,15,32,15,15,15,15,32,15,32,32,15,15,15,15,34, 1,15, 1, 0, 0, 0,
     0, 0, 0, 0, 1,32,15,15,15,15,15,32,32,32,32,15,32,32,32,32,32,15,15,15,15,15, 1,12, 0, 0, 0, 0,
     0, 0, 0, 0,34,15,15,15,15,32,32,32,32,32,32,32,32,32,32,32,32,32,15,15,15,15,15, 1, 0, 0, 0, 0,
     0, 0, 0, 1,32,15,15,15,15,32,32,32,32,32,32,32,32,32,32,32,32,32,32,15,15,15,15,32,29, 0, 0, 0,
     0, 0, 0,34,32,15,15,15,15,34,29,34,32,32,32,32,32,32,32,32,34, 1,15,15,15,15,15,32,29, 0, 0, 0,
     0, 0, 0, 1,15,15,15,32,19,42, 8, 1,34,32,32,32,32,32,32,34, 1, 8,42,19,32,15,15,15, 1, 0, 0, 0,
     0, 0, 0, 1,15,15,32, 3,19,31, 3,19,15,32,32,32,32,32,32,15,42, 3,31,42, 3,32,15,15, 1, 0, 0, 0,
     0, 0, 0,29,15,34, 1,21,11, 2,11,31,19,32,32,32,32,32,15,19,48,11,26,11,21, 1,34,15, 1, 0, 0, 0,
     0, 0,29, 1,15,32, 5, 2,21,44,36,26,41,32,32,32,32,32,32,31,45,36,20,35, 2, 5,32,15,34, 1, 0, 0,
     0, 0,29,15,15,15,25,35,40,16,20,43,48,23,15,32,32,15,23,21,21,20, 7,40,35,25,15,34,15,29, 0, 0,
     0,29, 1,34,15,15,38,14,47,18,36,20, 9,23,15,34,34,15,23, 9,36,36,24,17,14,38,15,15,34, 1,29, 0,
     0,29,32,15,15,32,19,14,44,22,30,22,14,23,21,46,46,21,23,14,30,30, 6,44,14,19,15,15,15,32,29, 0,
     0, 0, 1,15,15,41, 3,31,48,14,33,44, 3,40,28,39,39,28,40, 3,44,33,14,48,41, 3,41,15,15, 1, 0, 0,
     0, 0,12,34,15,42,42,42,42,19,19,19,40,46,10,39,39,10,46,14,19,19,19,42,42,42,42,15,34,12, 0, 0,
     0, 0, 0,29, 1,38,42,42,42, 3,42,27, 4,10,10,10,10,10,10, 4,27,42, 3,42,42,42,15, 1,29, 0, 0, 0,
     0, 0, 0,12, 1, 1, 8,42,42,42,42,14,13,37,28,10,10,28,37,13,14,42,42,42,19, 8, 1, 1, 0, 0, 0, 0,
     0, 0, 0, 0,12,29,38, 8,41,19,19, 3,41, 9,37, 4, 4,37, 9,41, 3,19,19,41, 8,34,29,12, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0,29, 1,38, 8, 8,41,19, 8,21,13,13,21, 8,19,41, 8, 8,38, 1,29, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0,12, 1,38, 8, 8, 8, 8,25,25, 8, 8, 8, 8,38, 1,12, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0,29, 1,25,25,38, 8, 8,38,25,25, 1,12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ThemeId {
    Obsidian,
    WarmStone,
    Amber,
}

impl ThemeId {
    pub fn from_name(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "warm" | "light" | "stone" => ThemeId::WarmStone,
            "amber" | "retro" => ThemeId::Amber,
            _ => ThemeId::Obsidian,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            ThemeId::Obsidian => "obsidian",
            ThemeId::WarmStone => "warm",
            ThemeId::Amber => "amber",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ThemePalette {
    pub bg: u32,
    pub hud_bg: u32,
    pub hud_border: u32,
    pub bar_bg: u32,
    pub text: u32,
    pub muted: u32,
    pub accent: u32,
    pub ok: u32,
    pub warn: u32,
    pub err: u32,
}

impl ThemePalette {
    pub fn of(id: ThemeId) -> Self {
        match id {
            ThemeId::Obsidian => Self {
                bg: 0x131418,
                hud_bg: 0x1D1F27,
                hud_border: 0x333747,
                bar_bg: 0x262936,
                text: 0xEAE8E3,
                muted: 0x989A9F,
                accent: 0x5EA2FF,
                ok: 0x4EC98B,
                warn: 0xE5B567,
                err: 0xE06C75,
            },
            ThemeId::WarmStone => Self {
                bg: 0xF5F3EE,
                hud_bg: 0xEAE6DD,
                hud_border: 0xCFC9BC,
                bar_bg: 0xDCD7CA,
                text: 0x1F2024,
                muted: 0x62656D,
                accent: 0x2563EB,
                ok: 0x15803D,
                warn: 0xB45309,
                err: 0xB91C1C,
            },
            ThemeId::Amber => Self {
                bg: 0x110D08,
                hud_bg: 0x1E160C,
                hud_border: 0x4A3519,
                bar_bg: 0x2C2010,
                text: 0xFFB84D,
                muted: 0xA87A38,
                accent: 0xFFD27D,
                ok: 0x9AD95A,
                warn: 0xFF9F1C,
                err: 0xFF5A5F,
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GfxModeDesc {
    pub index: u32,
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub pixel_format: u32,
    pub bitmask: PixelBitmask,
}

impl GfxModeDesc {
    pub fn format_name(&self) -> &'static str {
        match self.pixel_format {
            PIXEL_RGBX_8BIT => "RGBX",
            PIXEL_BGRX_8BIT => "BGRX",
            PIXEL_BITMASK => "Bitmask",
            PIXEL_BLT_ONLY => "BltOnly",
            _ => "Unknown",
        }
    }
}

/// Score available GOP modes to automatically select the best crisp desktop resolution.
pub fn choose_best_mode(modes: &[GfxModeDesc], current_mode: u32) -> Option<u32> {
    if modes.is_empty() {
        return None;
    }
    // Keep firmware's native mode if it is already >= 1280x720 and direct linear BGRX/RGBX
    if let Some(cur) = modes.iter().find(|m| m.index == current_mode) {
        if cur.width >= 1280
            && cur.height >= 720
            && cur.width <= 3840
            && matches!(cur.pixel_format, PIXEL_BGRX_8BIT | PIXEL_RGBX_8BIT)
        {
            return Some(cur.index);
        }
    }
    let mut best_idx = None;
    let mut best_score: i64 = i64::MIN;
    for m in modes {
        if m.width < 640 || m.height < 400 || m.width > 3840 || m.height > 2160 {
            continue;
        }
        let fmt_bonus: i64 = match m.pixel_format {
            PIXEL_BGRX_8BIT | PIXEL_RGBX_8BIT => 10_000_000,
            PIXEL_BITMASK => 5_000_000,
            PIXEL_BLT_ONLY => 1_000_000,
            _ => -10_000_000,
        };
        // Prefer 1080p / 1440p sweet spot (crisp without massive software blit bandwidth)
        let pixels = (m.width * m.height) as i64;
        let sweet_bonus = if m.width >= 1280 && m.width <= 2560 && m.height >= 720 && m.height <= 1440 {
            2_000_000
        } else {
            0
        };
        let score = fmt_bonus + sweet_bonus + pixels.min(1920 * 1080);
        if score > best_score {
            best_score = score;
            best_idx = Some(m.index);
        }
    }
    best_idx
}

#[inline(always)]
fn pack_channel(val8: u8, mask: u32) -> u32 {
    if mask == 0 {
        return 0;
    }
    let shift = mask.trailing_zeros();
    let width = (mask >> shift).trailing_ones();
    if width >= 8 {
        ((val8 as u32) << (shift + (width - 8))) & mask
    } else {
        (((val8 as u32) >> (8 - width)) << shift) & mask
    }
}

/// Convert RGB `0x00RRGGBB` into target GOP pixel word (supports BGRX, RGBX, and arbitrary Bitmask).
#[inline(always)]
pub fn pack_pixel(rgb: u32, pixel_format: u32, bm: PixelBitmask) -> u32 {
    match pixel_format {
        PIXEL_BGRX_8BIT | PIXEL_BLT_ONLY => rgb & 0x00FF_FFFF,
        PIXEL_RGBX_8BIT => {
            let r = (rgb >> 16) & 0xFF;
            let g = (rgb >> 8) & 0xFF;
            let b = rgb & 0xFF;
            (b << 16) | (g << 8) | r
        }
        PIXEL_BITMASK => {
            let r = ((rgb >> 16) & 0xFF) as u8;
            let g = ((rgb >> 8) & 0xFF) as u8;
            let b = (rgb & 0xFF) as u8;
            pack_channel(r, bm.red) | pack_channel(g, bm.green) | pack_channel(b, bm.blue)
        }
        _ => rgb & 0x00FF_FFFF,
    }
}

/// Double-buffered self-adapting GOP graphics driver with dirty-rect VRAM presentation.
pub struct GfxDriver {
    gop: *mut GraphicsOutputProtocol,
    bs: *mut BootServices,
    pub modes: Vec<GfxModeDesc>,
    pub active_mode: u32,
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub pixel_format: u32,
    pub bitmask: PixelBitmask,
    fb_base: *mut u32,
    /// Double-buffered RAM backbuffer (stores packed native pixels for fast burst VRAM copy).
    pub backbuf: Vec<u32>,
    dirty: Option<(usize, usize, usize, usize)>,
    cursor_saved: Option<(usize, usize, [u32; 64])>,
    cursor_active: Option<(i32, i32, u32)>,
}

impl GfxDriver {
    pub fn software(width: usize, height: usize) -> Self {
        let mode = GfxModeDesc {
            index: 0,
            width,
            height,
            stride: width,
            pixel_format: PIXEL_BGRX_8BIT,
            bitmask: PixelBitmask {
                red: 0x00FF0000,
                green: 0x0000FF00,
                blue: 0x000000FF,
                reserved: 0,
            },
        };
        Self {
            gop: core::ptr::null_mut(),
            bs: core::ptr::null_mut(),
            modes: vec![mode],
            active_mode: 0,
            width,
            height,
            stride: width,
            pixel_format: PIXEL_BGRX_8BIT,
            bitmask: mode.bitmask,
            fb_base: core::ptr::null_mut(),
            backbuf: vec![0u32; width * height],
            dirty: None,
            cursor_saved: None,
            cursor_active: None,
        }
    }

    pub unsafe fn init(bs: *mut BootServices, preferred_mode: Option<u32>) -> Option<Self> {
        if bs.is_null() {
            return None;
        }
        let mut iface: *mut c_void = core::ptr::null_mut();
        if is_err(unsafe {
            ((*bs).locate_protocol)(&GUID_GRAPHICS_OUTPUT_PROTOCOL, core::ptr::null(), &mut iface)
        }) || iface.is_null()
        {
            return None;
        }
        let gop = iface as *mut GraphicsOutputProtocol;
        let mode_ptr = unsafe { (*gop).mode };
        if mode_ptr.is_null() {
            return None;
        }
        let max_mode = unsafe { (*mode_ptr).max_mode }.min(64);
        let cur_mode = unsafe { (*mode_ptr).mode };

        let mut modes = Vec::new();
        for idx in 0..max_mode {
            let mut sz = 0usize;
            let mut info: *mut GraphicsOutputModeInfo = core::ptr::null_mut();
            if !is_err(unsafe { ((*gop).query_mode)(gop, idx, &mut sz, &mut info) }) && !info.is_null() {
                let inf = unsafe { *info };
                modes.push(GfxModeDesc {
                    index: idx,
                    width: inf.horizontal_resolution as usize,
                    height: inf.vertical_resolution as usize,
                    stride: inf.pixels_per_scan_line as usize,
                    pixel_format: inf.pixel_format,
                    bitmask: inf.pixel_information,
                });
                let _ = unsafe { ((*bs).free_pool)(info as *mut u8) };
            }
        }

        let target = preferred_mode
            .filter(|&pm| modes.iter().any(|m| m.index == pm))
            .or_else(|| choose_best_mode(&modes, cur_mode))
            .unwrap_or(cur_mode);

        if target != cur_mode {
            let _ = unsafe { ((*gop).set_mode)(gop, target) };
        }

        let mut drv = Self {
            gop,
            bs,
            modes,
            active_mode: 0,
            width: 0,
            height: 0,
            stride: 0,
            pixel_format: PIXEL_BGRX_8BIT,
            bitmask: PixelBitmask {
                red: 0,
                green: 0,
                blue: 0,
                reserved: 0,
            },
            fb_base: core::ptr::null_mut(),
            backbuf: Vec::new(),
            dirty: None,
            cursor_saved: None,
            cursor_active: None,
        };
        unsafe { drv.sync_from_gop() }?;
        Some(drv)
    }

    unsafe fn sync_from_gop(&mut self) -> Option<()> {
        if self.gop.is_null() {
            return None;
        }
        let mode = unsafe { &*(*self.gop).mode };
        if mode.info.is_null() {
            return None;
        }
        let info = unsafe { *mode.info };
        if info.horizontal_resolution < 320 || info.vertical_resolution < 200 {
            return None;
        }
        let w = info.horizontal_resolution as usize;
        let h = info.vertical_resolution as usize;
        let stride = info.pixels_per_scan_line as usize;
        let need_bytes = h.checked_mul(stride).and_then(|v| v.checked_mul(4));
        let is_32bit_bitmask = info.pixel_format == PIXEL_BITMASK && {
            let all = info.pixel_information.red
                | info.pixel_information.green
                | info.pixel_information.blue
                | info.pixel_information.reserved;
            all > 0x00FF_FFFF || (info.pixel_information.red | info.pixel_information.green | info.pixel_information.blue) >= 0x0080_0000
        };
        let can_direct_mmio = mode.frame_buffer_base != 0
            && stride >= w
            && matches!(info.pixel_format, PIXEL_BGRX_8BIT | PIXEL_RGBX_8BIT)
                .then_some(true)
                .or_else(|| is_32bit_bitmask.then_some(true))
                .unwrap_or(false)
            && need_bytes.map_or(false, |nb| mode.frame_buffer_size >= nb);

        self.active_mode = mode.mode;
        self.width = w;
        self.height = h;
        self.stride = stride.max(w);
        self.bitmask = info.pixel_information;
        if can_direct_mmio {
            self.pixel_format = info.pixel_format;
            self.fb_base = mode.frame_buffer_base as *mut u32;
        } else {
            // Safe fallback to GOP.blt for 16/24-bit Bitmask, BltOnly, or unmapped VRAM
            self.pixel_format = PIXEL_BLT_ONLY;
            self.fb_base = core::ptr::null_mut();
        }
        // Release old backbuffer before allocating new one (avoids 2x peak RAM on 4K switches)
        self.backbuf = Vec::new();
        let npix = w.checked_mul(h)?;
        let mut new_buf = Vec::new();
        if new_buf.try_reserve_exact(npix).is_err() {
            return None;
        }
        new_buf.resize(npix, 0u32);
        self.backbuf = new_buf;
        self.cursor_saved = None;
        self.cursor_active = None;
        self.dirty = Some((0, 0, self.width, self.height));
        Some(())
    }

    /// Return the physical `[base, byte_size)` of the active UEFI GOP framebuffer so
    /// bare-metal GPU VRAM allocators strictly exclude the live display region.
    pub fn active_framebuffer_range(&self) -> Option<(u64, u64)> {
        if self.gop.is_null() {
            return None;
        }
        let mode_ptr = unsafe { (*self.gop).mode };
        if mode_ptr.is_null() {
            return None;
        }
        let mode = unsafe { &*mode_ptr };
        let calc = (self.stride as u64)
            .saturating_mul(self.height as u64)
            .saturating_mul(4);
        let sz = (mode.frame_buffer_size as u64).max(calc);
        if mode.frame_buffer_base == 0 || sz == 0 {
            return None;
        }
        Some((mode.frame_buffer_base, sz))
    }

    /// Re-synchronize cached resolution/stride/backbuffer with firmware GOP state (e.g. after `/hotload`).
    pub unsafe fn resync_from_firmware(&mut self) -> bool {
        unsafe { self.sync_from_gop() }.is_some()
    }

    /// Live runtime GOP resolution switch without rebooting!
    pub unsafe fn set_mode(&mut self, mode_idx: u32) -> bool {
        if self.gop.is_null() || !self.modes.iter().any(|m| m.index == mode_idx) {
            return false;
        }
        if is_err(unsafe { ((*self.gop).set_mode)(self.gop, mode_idx) }) {
            return false;
        }
        unsafe { self.sync_from_gop() }.is_some()
    }

    #[inline]
    fn mark_dirty(&mut self, x0: usize, y0: usize, x1: usize, y1: usize) {
        let cx0 = x0.min(self.width);
        let cy0 = y0.min(self.height);
        let cx1 = x1.min(self.width);
        let cy1 = y1.min(self.height);
        if cx0 >= cx1 || cy0 >= cy1 {
            return;
        }
        self.dirty = match self.dirty {
            None => Some((cx0, cy0, cx1, cy1)),
            Some((dx0, dy0, dx1, dy1)) => Some((dx0.min(cx0), dy0.min(cy0), dx1.max(cx1), dy1.max(cy1))),
        };
    }

    pub fn fill_rect(&mut self, x: usize, y: usize, w: usize, h: usize, rgb: u32) {
        let x1 = x.saturating_add(w).min(self.width);
        let y1 = y.saturating_add(h).min(self.height);
        if x >= x1 || y >= y1 {
            return;
        }
        let px = pack_pixel(rgb, self.pixel_format, self.bitmask);
        let width = self.width;
        for yy in y..y1 {
            let row = &mut self.backbuf[yy * width + x..yy * width + x1];
            for p in row.iter_mut() {
                *p = px;
            }
        }
        self.mark_dirty(x, y, x1, y1);
    }

    pub fn draw_progress_bar(
        &mut self,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        pct: usize,
        fg_rgb: u32,
        bg_rgb: u32,
    ) {
        self.fill_rect(x, y, w, h, bg_rgb);
        let fill_w = (w * pct.min(100)) / 100;
        if fill_w > 0 {
            self.fill_rect(x, y, fill_w, h, fg_rgb);
        }
    }

    pub fn draw_bitmap_glyph(
        &mut self,
        x: usize,
        y: usize,
        glyph: &[u8; 8],
        fg_rgb: u32,
        bg_rgb: u32,
        scale_x: usize,
        scale_y: usize,
    ) {
        let fg = pack_pixel(fg_rgb, self.pixel_format, self.bitmask);
        let bg = pack_pixel(bg_rgb, self.pixel_format, self.bitmask);
        let width = self.width;
        let height = self.height;
        if x >= width || y >= height || scale_x == 0 || scale_y == 0 {
            return;
        }
        let gw = 8usize.saturating_mul(scale_x);
        let gh = 8usize.saturating_mul(scale_y);
        for row_i in 0..8 {
            let bits = glyph[row_i];
            for sy in 0..scale_y {
                let yy = y.saturating_add(row_i.saturating_mul(scale_y)).saturating_add(sy);
                if yy >= height {
                    break;
                }
                let row_off = yy * width;
                for col_i in 0..8usize {
                    let on = (bits & (0x80 >> col_i)) != 0;
                    let px = if on { fg } else { bg };
                    for sx in 0..scale_x {
                        let xx = x.saturating_add(col_i.saturating_mul(scale_x)).saturating_add(sx);
                        if xx < width {
                            self.backbuf[row_off + xx] = px;
                        }
                    }
                }
            }
        }
        self.mark_dirty(x, y, x.saturating_add(gw), y.saturating_add(gh));
    }

    /// Render a 16x16 full-width bitmap glyph (CJK / Kana / Unicode) at `(x, y)` with integer scale.
    pub fn draw_bitmap_glyph_16x16(
        &mut self,
        x: usize,
        y: usize,
        rows: &[u16; 16],
        fg_rgb: u32,
        bg_rgb: u32,
        scale: usize,
    ) {
        let sc = scale.max(1);
        let width = self.width;
        let height = self.height;
        if x >= width || y >= height {
            return;
        }
        let fg = pack_pixel(fg_rgb, self.pixel_format, self.bitmask);
        let bg = pack_pixel(bg_rgb, self.pixel_format, self.bitmask);
        let gw = 16usize.saturating_mul(sc);
        let gh = 16usize.saturating_mul(sc);
        for row_i in 0..16 {
            let bits = rows[row_i];
            for sy in 0..sc {
                let yy = y.saturating_add(row_i.saturating_mul(sc)).saturating_add(sy);
                if yy >= height {
                    break;
                }
                let row_off = yy * width;
                for col_i in 0..16usize {
                    let on = (bits & (0x8000 >> col_i)) != 0;
                    let px = if on { fg } else { bg };
                    for sx in 0..sc {
                        let xx = x.saturating_add(col_i.saturating_mul(sc)).saturating_add(sx);
                        if xx < width {
                            self.backbuf[row_off + xx] = px;
                        }
                    }
                }
            }
        }
        self.mark_dirty(x, y, x.saturating_add(gw), y.saturating_add(gh));
    }

    /// Render the built-in 32x32 48-color blue bird pixel-art mascot at `(x, y)` with integer zoom `scale`
    /// and transparent background (`index == 0` leaves existing framebuffer pixels untouched, zero heap allocs).
    pub fn draw_mascot(&mut self, x: usize, y: usize, scale: usize) {
        if scale == 0 || x >= self.width || y >= self.height {
            return;
        }
        let mut packed = [0u32; 49];
        let fmt = self.pixel_format;
        let bm = self.bitmask;
        for i in 1..49 {
            packed[i] = pack_pixel(MASCOT_PALETTE[i], fmt, bm);
        }
        let width = self.width;
        let height = self.height;
        for sy_i in 0..MASCOT_H {
            let row_base = sy_i * MASCOT_W;
            let py0 = y.saturating_add(sy_i.saturating_mul(scale));
            if py0 >= height {
                break;
            }
            let py1 = py0.saturating_add(scale).min(height);
            for sx_i in 0..MASCOT_W {
                let cidx = MASCOT_PIXELS[row_base + sx_i] as usize;
                if cidx == 0 || cidx >= packed.len() {
                    continue;
                }
                let px0 = x.saturating_add(sx_i.saturating_mul(scale));
                if px0 >= width {
                    break;
                }
                let px1 = px0.saturating_add(scale).min(width);
                let px_val = packed[cidx];
                for yy in py0..py1 {
                    let dst = &mut self.backbuf[yy * width + px0..yy * width + px1];
                    for cell in dst.iter_mut() {
                        *cell = px_val;
                    }
                }
            }
        }
        let sw = MASCOT_W.saturating_mul(scale);
        let sh = MASCOT_H.saturating_mul(scale);
        self.mark_dirty(x, y, x.saturating_add(sw), y.saturating_add(sh));
    }

    /// Flush ONLY the dirty bounding rectangle from fast RAM backbuffer to GOP VRAM
    /// (zero tearing, burst `u64` 2-pixel writes, or `GOP.blt` for `BltOnly` displays!).
    pub fn present(&mut self) {
        if self.dirty.is_some() && self.cursor_saved.is_none() {
            if let Some((cx, cy, col)) = self.cursor_active {
                self.apply_pointer_patch(cx, cy, col);
            }
        }
        let Some((x0, y0, x1, y1)) = self.dirty.take() else {
            return;
        };
        let w = x1 - x0;
        let h = y1 - y0;
        if w == 0 || h == 0 {
            return;
        }
        if !self.fb_base.is_null() {
            let stride = self.stride;
            let bw = self.width;
            for yy in y0..y1 {
                let src_row = &self.backbuf[yy * bw + x0..yy * bw + x1];
                let dst_row = unsafe { self.fb_base.add(yy * stride + x0) };
                let mut i = 0;
                // Align to 8-byte boundary before 64-bit 2-pixel burst writes (zero UB!)
                if ((dst_row as usize) & 7) != 0 && i < w {
                    unsafe { dst_row.write_volatile(src_row[0]) };
                    i = 1;
                }
                while i + 2 <= w {
                    let pair = (src_row[i] as u64) | ((src_row[i + 1] as u64) << 32);
                    unsafe { (dst_row.add(i) as *mut u64).write_volatile(pair) };
                    i += 2;
                }
                if i < w {
                    unsafe { dst_row.add(i).write_volatile(src_row[i]) };
                }
            }
        } else if !self.gop.is_null() && self.pixel_format == PIXEL_BLT_ONLY {
            let _ = unsafe {
                ((*self.gop).blt)(
                    self.gop,
                    self.backbuf.as_mut_ptr() as *mut BltPixel,
                    EFI_BLT_BUFFER_TO_VIDEO,
                    x0,
                    y0,
                    x0,
                    y0,
                    w,
                    h,
                    self.width * 4,
                )
            };
        }
    }

    /// Restore the saved 8x8 background patch underneath the previous pointer cursor.
    pub fn restore_pointer_cursor(&mut self) {
        let Some((ox, oy, saved)) = self.cursor_saved.take() else {
            return;
        };
        let bw = self.width;
        let bh = self.height;
        for row_i in 0..8 {
            let yy = oy + row_i;
            if yy >= bh {
                break;
            }
            for col_i in 0..8 {
                let xx = ox + col_i;
                if xx < bw {
                    self.backbuf[yy * bw + xx] = saved[row_i * 8 + col_i];
                }
            }
        }
        self.mark_dirty(ox, oy, ox + 8, oy + 8);
    }

    fn apply_pointer_patch(&mut self, cx: i32, cy: i32, color_rgb: u32) {
        let x = cx.max(0) as usize;
        let y = cy.max(0) as usize;
        const ARROW: [u8; 8] = [0x80, 0xC0, 0xE0, 0xF0, 0xF8, 0xFC, 0xD8, 0x8C];
        let px = pack_pixel(color_rgb, self.pixel_format, self.bitmask);
        let bw = self.width;
        let bh = self.height;
        let mut saved = [0u32; 64];
        for row_i in 0..8 {
            let yy = y + row_i;
            if yy >= bh {
                break;
            }
            for col_i in 0..8 {
                let xx = x + col_i;
                if xx < bw {
                    saved[row_i * 8 + col_i] = self.backbuf[yy * bw + xx];
                    if (ARROW[row_i] & (0x80 >> col_i)) != 0 {
                        self.backbuf[yy * bw + xx] = px;
                    }
                }
            }
        }
        self.cursor_saved = Some((x, y, saved));
        self.mark_dirty(x, y, x + 8, y + 8);
    }

    /// Non-destructive pointer cursor: restores old 8x8 patch, saves new 8x8 background, draws arrow.
    pub fn draw_pointer_cursor(&mut self, cx: i32, cy: i32, color_rgb: u32) {
        self.cursor_active = Some((cx, cy, color_rgb));
        self.restore_pointer_cursor();
        self.apply_pointer_patch(cx, cy, color_rgb);
    }
}

/// External lazy-loaded RLE-compressed 16x16 Unicode / CJK bitmap font atlas (`\EFI\nanojsllm\font.bin`).
/// Binary format `NF16` (little-endian):
/// - `[0..4]`: magic `b"NF16"`
/// - `[4..8]`: `u32` glyph count `N` (sorted ascending by Unicode codepoint)
/// - `[8..12]`: `u32` flags (`0` = raw 32B/glyph, `1` = row-RLE encoded payload)
/// - Index table: `N` entries of `(u32 codepoint, u32 data_offset)` (8 bytes each)
/// - Glyph payload: for raw (`flags==0`) 16 x `u16` BE/LE rows; for RLE (`flags==1`) stream of
///   `(u8 run_len_1_to_16, u16 row_bits)` pairs summing to 16 rows.
pub struct CjkFontAtlas {
    entries: Vec<(u32, u32)>,
    payload: Vec<u8>,
    is_rle: bool,
}

impl CjkFontAtlas {
    pub fn empty() -> Self {
        Self {
            entries: Vec::new(),
            payload: Vec::new(),
            is_rle: false,
        }
    }

    pub fn glyph_count(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn has_glyph(&self, ch: char) -> bool {
        let cp = ch as u32;
        self.entries.binary_search_by_key(&cp, |e| e.0).is_ok()
    }

    pub fn from_bytes(raw: &[u8]) -> Option<Self> {
        if raw.len() < 12 || &raw[0..4] != b"NF16" {
            return None;
        }
        let count = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
        let flags = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        let idx_bytes = count.checked_mul(8)?;
        let payload_start = 12usize.checked_add(idx_bytes)?;
        if payload_start > raw.len() {
            return None;
        }
        let mut entries = Vec::new();
        entries.try_reserve_exact(count).ok()?;
        let mut prev_cp = 0u32;
        for i in 0..count {
            let p = 12 + i * 8;
            let cp = u32::from_le_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]);
            let off = u32::from_le_bytes([raw[p + 4], raw[p + 5], raw[p + 6], raw[p + 7]]);
            if i > 0 && cp < prev_cp {
                return None;
            }
            prev_cp = cp;
            entries.push((cp, off));
        }
        let mut payload = Vec::new();
        let plen = raw.len() - payload_start;
        payload.try_reserve_exact(plen).ok()?;
        payload.extend_from_slice(&raw[payload_start..]);
        Some(Self {
            entries,
            payload,
            is_rle: (flags & 1) != 0,
        })
    }

    /// Encode a list of `(codepoint, [u16; 16])` glyphs into compact row-RLE `NF16` binary bytes.
    pub fn encode_rle(glyphs: &[(u32, [u16; 16])]) -> Vec<u8> {
        let mut sorted: Vec<(u32, [u16; 16])> = glyphs.to_vec();
        sorted.sort_by_key(|g| g.0);
        sorted.dedup_by_key(|g| g.0);
        let mut payload = Vec::new();
        let mut index = Vec::with_capacity(sorted.len());
        for (cp, rows) in &sorted {
            let off = payload.len() as u32;
            index.push((*cp, off));
            let mut r = 0usize;
            while r < 16 {
                let val = rows[r];
                let mut run = 1u8;
                while r + (run as usize) < 16 && rows[r + (run as usize)] == val && run < 16 {
                    run += 1;
                }
                payload.push(run);
                payload.extend_from_slice(&val.to_le_bytes());
                r += run as usize;
            }
        }
        let mut out = Vec::with_capacity(12 + index.len() * 8 + payload.len());
        out.extend_from_slice(b"NF16");
        out.extend_from_slice(&(index.len() as u32).to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // flags = RLE
        for (cp, off) in index {
            out.extend_from_slice(&cp.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }
        out.extend_from_slice(&payload);
        out
    }

    pub fn lookup(&self, ch: char) -> Option<[u16; 16]> {
        let cp = ch as u32;
        let idx = self.entries.binary_search_by_key(&cp, |e| e.0).ok()?;
        let mut off = self.entries[idx].1 as usize;
        let mut out = [0u16; 16];
        if !self.is_rle {
            if off.checked_add(32)? > self.payload.len() {
                return None;
            }
            for r in 0..16 {
                let p = off + r * 2;
                out[r] = u16::from_le_bytes([self.payload[p], self.payload[p + 1]]);
            }
            return Some(out);
        }
        let mut row = 0usize;
        while row < 16 {
            if off.checked_add(3)? > self.payload.len() {
                return None;
            }
            let run = self.payload[off] as usize;
            if run == 0 || run > 16 - row {
                return None;
            }
            let bits = u16::from_le_bytes([self.payload[off + 1], self.payload[off + 2]]);
            off += 3;
            for _ in 0..run {
                out[row] = bits;
                row += 1;
            }
        }
        Some(out)
    }
}
