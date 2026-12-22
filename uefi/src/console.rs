//! Bare-Metal Composited Console built on `GfxDriver` (Double-Buffered Dirty-Rect GOP)
//! with 1x/2x HiDPI scaling, live telemetry meters, 3 themes, SimpleTextOutput fallback,
//! and COM1 serial mirror.

#![allow(dead_code)]

extern crate alloc;

use crate::efi::{SimpleTextOutputProtocol, str_to_utf16};
use crate::gfx::{CjkFontAtlas, GfxDriver, MASCOT_H, MASCOT_W, ThemeId, ThemePalette};
use crate::hw::serial_write_str;
use alloc::string::String;
use alloc::vec::Vec;

const FONT8X8: [[u8; 8]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    [0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x00],
    [0x6C, 0x6C, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00],
    [0x6C, 0xFE, 0x6C, 0x6C, 0xFE, 0x6C, 0x00, 0x00],
    [0x18, 0x7E, 0xC0, 0x7C, 0x06, 0xFC, 0x18, 0x00],
    [0xC6, 0xCC, 0x18, 0x30, 0x66, 0xC6, 0x00, 0x00],
    [0x38, 0x6C, 0x38, 0x76, 0xDC, 0xCC, 0x76, 0x00],
    [0x18, 0x18, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00],
    [0x0C, 0x18, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00],
    [0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00],
    [0x00, 0x66, 0x3C, 0xFF, 0x3C, 0x66, 0x00, 0x00],
    [0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00],
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30],
    [0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00],
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00],
    [0x06, 0x0C, 0x18, 0x30, 0x60, 0xC0, 0x80, 0x00],
    [0x7C, 0xC6, 0xCE, 0xDE, 0xF6, 0xE6, 0x7C, 0x00],
    [0x18, 0x38, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00],
    [0x7C, 0xC6, 0x06, 0x1C, 0x30, 0x60, 0xFE, 0x00],
    [0x7C, 0xC6, 0x06, 0x3C, 0x06, 0xC6, 0x7C, 0x00],
    [0x0C, 0x1C, 0x3C, 0x6C, 0xFE, 0x0C, 0x0C, 0x00],
    [0xFE, 0xC0, 0xFC, 0x06, 0x06, 0xC6, 0x7C, 0x00],
    [0x3C, 0x60, 0xC0, 0xFC, 0xC6, 0xC6, 0x7C, 0x00],
    [0xFE, 0xC6, 0x0C, 0x18, 0x30, 0x30, 0x30, 0x00],
    [0x7C, 0xC6, 0xC6, 0x7C, 0xC6, 0xC6, 0x7C, 0x00],
    [0x7C, 0xC6, 0xC6, 0x7E, 0x06, 0x0C, 0x78, 0x00],
    [0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x00],
    [0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x30],
    [0x0C, 0x18, 0x30, 0x60, 0x30, 0x18, 0x0C, 0x00],
    [0x00, 0x00, 0x7E, 0x00, 0x7E, 0x00, 0x00, 0x00],
    [0x60, 0x30, 0x18, 0x0C, 0x18, 0x30, 0x60, 0x00],
    [0x7C, 0xC6, 0x0C, 0x18, 0x18, 0x00, 0x18, 0x00],
    [0x7C, 0xC6, 0xDE, 0xDE, 0xDC, 0xC0, 0x7C, 0x00],
    [0x38, 0x6C, 0xC6, 0xFE, 0xC6, 0xC6, 0xC6, 0x00],
    [0xFC, 0xC6, 0xC6, 0xFC, 0xC6, 0xC6, 0xFC, 0x00],
    [0x7C, 0xC6, 0xC0, 0xC0, 0xC0, 0xC6, 0x7C, 0x00],
    [0xF8, 0xCC, 0xC6, 0xC6, 0xC6, 0xCC, 0xF8, 0x00],
    [0xFE, 0xC0, 0xC0, 0xF8, 0xC0, 0xC0, 0xFE, 0x00],
    [0xFE, 0xC0, 0xC0, 0xF8, 0xC0, 0xC0, 0xC0, 0x00],
    [0x7C, 0xC6, 0xC0, 0xCE, 0xC6, 0xC6, 0x7E, 0x00],
    [0xC6, 0xC6, 0xC6, 0xFE, 0xC6, 0xC6, 0xC6, 0x00],
    [0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00],
    [0x1E, 0x0C, 0x0C, 0x0C, 0xCC, 0xCC, 0x78, 0x00],
    [0xC6, 0xCC, 0xD8, 0xF0, 0xD8, 0xCC, 0xC6, 0x00],
    [0xC0, 0xC0, 0xC0, 0xC0, 0xC0, 0xC0, 0xFE, 0x00],
    [0xC6, 0xEE, 0xFE, 0xD6, 0xC6, 0xC6, 0xC6, 0x00],
    [0xC6, 0xE6, 0xF6, 0xDE, 0xCE, 0xC6, 0xC6, 0x00],
    [0x7C, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C, 0x00],
    [0xFC, 0xC6, 0xC6, 0xFC, 0xC0, 0xC0, 0xC0, 0x00],
    [0x7C, 0xC6, 0xC6, 0xC6, 0xD6, 0xDE, 0x7C, 0x06],
    [0xFC, 0xC6, 0xC6, 0xFC, 0xD8, 0xCC, 0xC6, 0x00],
    [0x7C, 0xC6, 0xC0, 0x7C, 0x06, 0xC6, 0x7C, 0x00],
    [0x7E, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00],
    [0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C, 0x00],
    [0xC6, 0xC6, 0xC6, 0xC6, 0x6C, 0x38, 0x10, 0x00],
    [0xC6, 0xC6, 0xC6, 0xD6, 0xFE, 0xEE, 0xC6, 0x00],
    [0xC6, 0x6C, 0x38, 0x38, 0x6C, 0xC6, 0xC6, 0x00],
    [0x66, 0x66, 0x3C, 0x18, 0x18, 0x18, 0x18, 0x00],
    [0xFE, 0x0C, 0x18, 0x30, 0x60, 0xC0, 0xFE, 0x00],
    [0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00],
    [0xC0, 0x60, 0x30, 0x18, 0x0C, 0x06, 0x02, 0x00],
    [0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00],
    [0x10, 0x38, 0x6C, 0xC6, 0x00, 0x00, 0x00, 0x00],
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFE, 0x00],
    [0x30, 0x18, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00],
    [0x00, 0x00, 0x7C, 0x06, 0x7E, 0xC6, 0x7E, 0x00],
    [0xC0, 0xC0, 0xFC, 0xC6, 0xC6, 0xC6, 0xFC, 0x00],
    [0x00, 0x00, 0x7C, 0xC6, 0xC0, 0xC6, 0x7C, 0x00],
    [0x06, 0x06, 0x7E, 0xC6, 0xC6, 0xC6, 0x7E, 0x00],
    [0x00, 0x00, 0x7C, 0xC6, 0xFE, 0xC0, 0x7C, 0x00],
    [0x1C, 0x30, 0x7C, 0x30, 0x30, 0x30, 0x30, 0x00],
    [0x00, 0x00, 0x7E, 0xC6, 0xC6, 0x7E, 0x06, 0x7C],
    [0xC0, 0xC0, 0xFC, 0xC6, 0xC6, 0xC6, 0xC6, 0x00],
    [0x18, 0x00, 0x38, 0x18, 0x18, 0x18, 0x3C, 0x00],
    [0x0C, 0x00, 0x1C, 0x0C, 0x0C, 0xCC, 0xCC, 0x78],
    [0xC0, 0xC0, 0xCC, 0xD8, 0xF0, 0xD8, 0xCC, 0x00],
    [0x38, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00],
    [0x00, 0x00, 0xEC, 0xFE, 0xD6, 0xC6, 0xC6, 0x00],
    [0x00, 0x00, 0xFC, 0xC6, 0xC6, 0xC6, 0xC6, 0x00],
    [0x00, 0x00, 0x7C, 0xC6, 0xC6, 0xC6, 0x7C, 0x00],
    [0x00, 0x00, 0xFC, 0xC6, 0xC6, 0xFC, 0xC0, 0xC0],
    [0x00, 0x00, 0x7E, 0xC6, 0xC6, 0x7E, 0x06, 0x06],
    [0x00, 0x00, 0xDC, 0xE6, 0xC0, 0xC0, 0xC0, 0x00],
    [0x00, 0x00, 0x7E, 0xC0, 0x7C, 0x06, 0xFC, 0x00],
    [0x30, 0x30, 0x7C, 0x30, 0x30, 0x34, 0x18, 0x00],
    [0x00, 0x00, 0xC6, 0xC6, 0xC6, 0xC6, 0x7E, 0x00],
    [0x00, 0x00, 0xC6, 0xC6, 0xC6, 0x6C, 0x38, 0x00],
    [0x00, 0x00, 0xC6, 0xC6, 0xD6, 0xFE, 0x6C, 0x00],
    [0x00, 0x00, 0xC6, 0x6C, 0x38, 0x6C, 0xC6, 0x00],
    [0x00, 0x00, 0xC6, 0xC6, 0xC6, 0x7E, 0x06, 0x7C],
    [0x00, 0x00, 0xFE, 0x0C, 0x38, 0x60, 0xFE, 0x00],
    [0x0E, 0x18, 0x18, 0x70, 0x18, 0x18, 0x0E, 0x00],
    [0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00],
    [0x70, 0x18, 0x18, 0x0E, 0x18, 0x18, 0x70, 0x00],
    [0x76, 0xDC, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TextRole {
    Normal,
    Muted,
    Accent,
    Ok,
    Warn,
    Err,
}

pub const MAX_SCROLLBACK_LINES: usize = 512;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HudAction {
    Mascot,
    Models,
    UsbRescan,
    GpuStatus,
    InputStatus,
    CycleTheme,
    ResetKv,
    Help,
    SnapLiveBottom,
}

impl HudAction {
    pub fn command_str(self) -> Option<&'static str> {
        match self {
            HudAction::Mascot => Some("/mascot"),
            HudAction::Models => Some("/models"),
            HudAction::UsbRescan => Some("/usb rescan"),
            HudAction::GpuStatus => Some("/gpu status"),
            HudAction::InputStatus => Some("/input status"),
            HudAction::CycleTheme => None,
            HudAction::ResetKv => Some("/reset"),
            HudAction::Help => Some("/help"),
            HudAction::SnapLiveBottom => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct HudButtonRect {
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    action: HudAction,
}

pub struct BareConsole {
    pub gfx: Option<GfxDriver>,
    pub cjk_font: CjkFontAtlas,
    con_out: *mut SimpleTextOutputProtocol,
    pub theme: ThemeId,
    pub palette: ThemePalette,
    pub scale: usize, // 1 (8x16) or 2 (16x32 HiDPI)
    hud_title: String,
    hud_status: String,
    ram_pct: usize,
    kv_pct: usize,
    lines: Vec<(String, TextRole)>,
    cur_line: String,
    cur_role: TextRole,
    pub scroll_offset: usize,
    cursor_col: Option<usize>,
    edit_prompt_cols: usize,
    edit_active: bool,
    edit_prev_buf_len: usize,
    edit_prev_win_start: usize,
    edit_prev_cursor: usize,
    hud_buttons: Vec<HudButtonRect>,
    splash_active: bool,
    last_serial_line_len: usize,
    pad_x: usize,
    hud_h: usize,
    cell_w: usize,
    cell_h: usize,
    max_cols: usize,
    max_rows: usize,
}

impl BareConsole {
    pub fn new(
        gfx: Option<GfxDriver>,
        con_out: *mut SimpleTextOutputProtocol,
        theme: ThemeId,
        scale: usize,
    ) -> Self {
        let mut c = Self {
            gfx,
            cjk_font: CjkFontAtlas::empty(),
            con_out,
            theme,
            palette: ThemePalette::of(theme),
            scale: scale.clamp(1, 2),
            hud_title: String::from("NanoJSLLM-UEFI v2.0.0 | Zero-OS Bare-Metal AI Computer"),
            hud_status: String::from("Booting self-adapting bare-metal drivers..."),
            ram_pct: 0,
            kv_pct: 0,
            lines: Vec::new(),
            cur_line: String::new(),
            cur_role: TextRole::Normal,
            scroll_offset: 0,
            cursor_col: None,
            edit_prompt_cols: 0,
            edit_active: false,
            edit_prev_buf_len: 0,
            edit_prev_win_start: 0,
            edit_prev_cursor: 0,
            hud_buttons: Vec::with_capacity(10),
            splash_active: false,
            last_serial_line_len: 0,
            pad_x: 16,
            hud_h: 76,
            cell_w: 8,
            cell_h: 18,
            max_cols: 80,
            max_rows: 24,
        };
        c.recalc_layout();
        c.clear();
        c
    }

    pub fn recalc_layout(&mut self) {
        let sc = self.scale.clamp(1, 2);
        self.cell_w = 8 * sc;
        self.cell_h = 18 * sc;
        self.hud_h = 76 * sc;
        self.pad_x = 16 * sc;
        if let Some(ref g) = self.gfx {
            self.max_cols = (g.width.saturating_sub(self.pad_x * 2 + 10 * sc) / self.cell_w).max(1);
            self.max_rows = (g.height.saturating_sub(self.hud_h + 10 * sc) / self.cell_h).max(1);
        } else {
            self.max_cols = 80;
            self.max_rows = 24;
        }
        while self.lines.len() > MAX_SCROLLBACK_LINES {
            self.lines.remove(0);
        }
        let max_off = self.max_scroll_offset();
        if self.scroll_offset > max_off {
            self.scroll_offset = max_off;
        }
    }

    #[inline]
    pub fn max_scroll_offset(&self) -> usize {
        let vis_hist = self.max_rows.saturating_sub(1);
        self.lines.len().saturating_sub(vis_hist)
    }

    pub fn scroll_by(&mut self, delta_lines: isize) {
        let max_off = self.max_scroll_offset();
        let next = if delta_lines >= 0 {
            self.scroll_offset.saturating_add(delta_lines as usize).min(max_off)
        } else {
            self.scroll_offset.saturating_sub((-delta_lines) as usize)
        };
        if next != self.scroll_offset || self.splash_active {
            self.splash_active = false;
            self.scroll_offset = next;
            self.redraw_hud();
            self.redraw_body();
            if let Some(ref mut g) = self.gfx {
                g.present();
            }
        }
    }

    #[inline]
    pub fn is_splash_active(&self) -> bool {
        self.splash_active
    }

    pub fn hit_test_hud(&self, x: i32, y: i32) -> Option<HudAction> {
        for b in &self.hud_buttons {
            if x >= b.x0 && x <= b.x1 && y >= b.y0 && y <= b.y1 {
                return Some(b.action);
            }
        }
        if (self.scroll_offset > 0 || self.splash_active) && y >= self.hud_h as i32 {
            return Some(HudAction::SnapLiveBottom);
        }
        None
    }

    pub fn set_theme(&mut self, theme: ThemeId) {
        self.theme = theme;
        self.palette = ThemePalette::of(theme);
        self.full_redraw();
    }

    pub fn set_scale(&mut self, scale: usize) {
        self.scale = scale.clamp(1, 2);
        self.recalc_layout();
        self.full_redraw();
    }

    #[inline]
    fn role_color(&self, role: TextRole) -> u32 {
        match role {
            TextRole::Normal => self.palette.text,
            TextRole::Muted => self.palette.muted,
            TextRole::Accent => self.palette.accent,
            TextRole::Ok => self.palette.ok,
            TextRole::Warn => self.palette.warn,
            TextRole::Err => self.palette.err,
        }
    }

    #[inline]
    fn fold_unicode_glyph_ascii(ch: char) -> u8 {
        let code = ch as u32;
        if (0x20..=0x7E).contains(&code) {
            return code as u8;
        }
        match code {
            0x00A0 => b' ',
            0x00C0..=0x00C5 => b'A',
            0x00C6 => b'A',
            0x00C7 => b'C',
            0x00C8..=0x00CB => b'E',
            0x00CC..=0x00CF => b'I',
            0x00D1 => b'N',
            0x00D2..=0x00D6 | 0x00D8 => b'O',
            0x00D9..=0x00DC => b'U',
            0x00DD => b'Y',
            0x00DF => b's',
            0x00E0..=0x00E5 => b'a',
            0x00E6 => b'a',
            0x00E7 => b'c',
            0x00E8..=0x00EB => b'e',
            0x00EC..=0x00EF => b'i',
            0x00F1 => b'n',
            0x00F2..=0x00F6 | 0x00F8 => b'o',
            0x00F9..=0x00FC => b'u',
            0x00FD | 0x00FF => b'y',
            0x2010..=0x2015 | 0x2212 => b'-',
            0x2018..=0x201B => b'\'',
            0x201C..=0x201F => b'"',
            0x3000 => b' ',
            0x3001 => b',',
            0x3002 => b'.',
            0xFF01..=0xFF5E => ((code - 0xFEE0) as u8).clamp(0x21, 0x7E),
            _ => b'?',
        }
    }

    /// Display column width of `ch` (2 for loaded 16x16 full-width CJK glyphs, 1 for ASCII/half-width).
    #[inline]
    fn char_cols(&self, ch: char) -> usize {
        if (ch as u32) >= 0x80 && self.cjk_font.has_glyph(ch) {
            2
        } else {
            1
        }
    }

    #[inline]
    fn str_display_cols(&self, s: &str) -> usize {
        s.chars().map(|ch| self.char_cols(ch)).sum()
    }

    /// Load an external RLE-compressed 16x16 CJK bitmap font (`\EFI\nanojsllm\font.bin`).
    pub fn load_cjk_font(&mut self, bytes: &[u8]) -> usize {
        if let Some(atlas) = CjkFontAtlas::from_bytes(bytes) {
            let n = atlas.glyph_count();
            self.cjk_font = atlas;
            return n;
        }
        0
    }

    fn draw_str_gfx(&mut self, x: usize, y: usize, s: &str, fg: u32, bg: u32, max_x_limit: usize) {
        let sc = self.scale;
        let cw = self.cell_w;
        if let Some(ref mut g) = self.gfx {
            let lim = g.width.min(max_x_limit);
            let mut cx = x;
            for ch in s.chars() {
                if (ch as u32) >= 0x80 {
                    if let Some(glyph16) = self.cjk_font.lookup(ch) {
                        let fw = cw * 2;
                        if cx + fw > lim {
                            break;
                        }
                        g.draw_bitmap_glyph_16x16(cx, y, &glyph16, fg, bg, sc);
                        cx += fw;
                        continue;
                    }
                }
                if cx + cw > lim {
                    break;
                }
                let idx = (Self::fold_unicode_glyph_ascii(ch) - 0x20) as usize;
                let glyph = &FONT8X8[idx];
                g.draw_bitmap_glyph(cx, y, glyph, fg, bg, sc, sc * 2);
                cx += cw;
            }
        }
    }

    pub fn set_hud(&mut self, title: &str, status: &str, ram_pct: usize, kv_pct: usize) {
        self.hud_title.clear();
        self.hud_title.push_str(title);
        self.hud_status.clear();
        self.hud_status.push_str(status);
        self.ram_pct = ram_pct.min(100);
        self.kv_pct = kv_pct.min(100);
        self.redraw_hud();
        if let Some(ref mut g) = self.gfx {
            g.present();
        }
    }

    pub fn redraw_hud(&mut self) {
        let sc = self.scale;
        let pal = self.palette;
        let hud_h = self.hud_h;
        let pad_x = self.pad_x;
        let ram_pct = self.ram_pct;
        let kv_pct = self.kv_pct;
        let cw = self.cell_w;
        let mut title_max_x = usize::MAX;
        let mut full_max_x = usize::MAX;
        let mut screen_w = 0usize;
        let mut text_x = pad_x;
        let mut mascot_rect: Option<HudButtonRect> = None;
        if let Some(ref mut g) = self.gfx {
            g.restore_pointer_cursor();
            let w = g.width;
            screen_w = w;
            full_max_x = w.saturating_sub(pad_x);
            g.fill_rect(0, 0, w, hud_h, pal.hud_bg);
            g.fill_rect(0, hud_h - 2, w, 2, pal.hud_border);
            // Draw built-in 32x32 pixel-art blue bird mascot in the top-left HUD bar
            if w >= 320 * sc {
                let mx = pad_x;
                let my = 7 * sc;
                g.draw_mascot(mx, my, sc);
                text_x = pad_x + (MASCOT_W + 6) * sc;
                mascot_rect = Some(HudButtonRect {
                    x0: mx as i32,
                    y0: my as i32,
                    x1: (mx + MASCOT_W * sc).saturating_sub(1) as i32,
                    y1: (my + MASCOT_H * sc).saturating_sub(1) as i32,
                    action: HudAction::Mascot,
                });
            }
            // Live RAM & KV progress bars on the right side of the HUD
            let bar_w = (120 * sc).min(w / 6);
            if w > bar_w * 2 + pad_x * 4 {
                let bx1 = w - pad_x - bar_w;
                let bx2 = bx1 - bar_w - 16 * sc;
                title_max_x = bx2.saturating_sub(12 * sc);
                g.draw_progress_bar(bx2, 10 * sc, bar_w, 8 * sc, ram_pct, pal.ok, pal.bar_bg);
                g.draw_progress_bar(bx1, 10 * sc, bar_w, 8 * sc, kv_pct, pal.accent, pal.bar_bg);
            }
        }
        let title = self.hud_title.clone();
        let status = self.hud_status.clone();
        if text_x < title_max_x {
            self.draw_str_gfx(text_x, 6 * sc, &title, pal.accent, pal.hud_bg, title_max_x);
        }
        if text_x < full_max_x {
            self.draw_str_gfx(text_x, 27 * sc, &status, pal.muted, pal.hud_bg, full_max_x);
        }

        // Row 3: Interactive Mouse/Touch Quick-Action Toolbar Pills
        self.hud_buttons.clear();
        if let Some(mr) = mascot_rect {
            self.hud_buttons.push(mr);
        }
        if screen_w > 0 {
            let pills: &[(&str, HudAction)] = &[
                ("Models", HudAction::Models),
                ("USB+", HudAction::UsbRescan),
                ("GPU", HudAction::GpuStatus),
                ("Input", HudAction::InputStatus),
                ("Theme", HudAction::CycleTheme),
                ("Reset", HudAction::ResetKv),
                ("Help", HudAction::Help),
            ];
            let btn_y = 49 * sc;
            let btn_h = 20 * sc;
            let mut bx = pad_x;
            for &(label, action) in pills {
                let btn_w = (label.len() + 2) * cw;
                if bx + btn_w > full_max_x {
                    break;
                }
                if let Some(ref mut g) = self.gfx {
                    g.fill_rect(bx, btn_y, btn_w, btn_h, pal.bar_bg);
                    g.fill_rect(bx, btn_y + btn_h - sc, btn_w, sc, pal.hud_border);
                }
                self.draw_str_gfx(
                    bx + cw,
                    btn_y + 2 * sc,
                    label,
                    pal.text,
                    pal.bar_bg,
                    bx + btn_w,
                );
                self.hud_buttons.push(HudButtonRect {
                    x0: bx as i32,
                    y0: btn_y as i32,
                    x1: (bx + btn_w - 1) as i32,
                    y1: (btn_y + btn_h - 1) as i32,
                    action,
                });
                bx += btn_w + 8 * sc;
            }
            if self.scroll_offset > 0 {
                let badge = alloc::format!("SCROLL -{} (Click=Live)", self.scroll_offset);
                let bw = (badge.len() + 2) * cw;
                if bx + bw <= full_max_x {
                    if let Some(ref mut g) = self.gfx {
                        g.fill_rect(bx, btn_y, bw, btn_h, pal.warn);
                    }
                    self.draw_str_gfx(
                        bx + cw,
                        btn_y + 2 * sc,
                        &badge,
                        pal.bg,
                        pal.warn,
                        bx + bw,
                    );
                    self.hud_buttons.push(HudButtonRect {
                        x0: bx as i32,
                        y0: btn_y as i32,
                        x1: (bx + bw - 1) as i32,
                        y1: (btn_y + btn_h - 1) as i32,
                        action: HudAction::SnapLiveBottom,
                    });
                }
            }
        }
    }

    pub fn clear(&mut self) {
        self.lines.clear();
        self.cur_line.clear();
        self.scroll_offset = 0;
        self.splash_active = false;
        self.cursor_col = None;
        self.edit_prompt_cols = 0;
        self.edit_active = false;
        self.edit_prev_buf_len = 0;
        self.edit_prev_win_start = 0;
        self.edit_prev_cursor = 0;
        self.last_serial_line_len = 0;
        if !self.con_out.is_null() && self.gfx.is_none() {
            let _ = unsafe { ((*self.con_out).clear_screen)(self.con_out) };
        }
        self.full_redraw();
    }

    pub fn full_redraw(&mut self) {
        self.splash_active = false;
        let pal = self.palette;
        if let Some(ref mut g) = self.gfx {
            g.restore_pointer_cursor();
            let w = g.width;
            let h = g.height;
            g.fill_rect(0, 0, w, h, pal.bg);
        }
        self.redraw_hud();
        self.redraw_body();
        if let Some(ref mut g) = self.gfx {
            g.present();
        }
    }

    /// Render a centered pixel-art blue bird mascot showcase / boot splash card onto the GOP screen.
    /// Automatically dismissed with zero ghost artifacts on the next console print, scroll, or key edit.
    pub fn present_mascot_splash(&mut self, subtitle: &str) {
        let sc = self.scale.clamp(1, 2);
        let pal = self.palette;
        let cw = self.cell_w.max(8);
        let ch = self.cell_h.max(16);
        let hud_h = self.hud_h;
        let title = "NanoJSLLM-UEFI v2.0.0";
        let title_cols = self.str_display_cols(title);
        let sub_cols = self.str_display_cols(subtitle);
        let (card_x, card_y, card_w, title_x, title_y, sub_x, sub_y) = {
            let Some(ref mut g) = self.gfx else {
                return;
            };
            let w = g.width;
            let h = g.height;
            let body_top = hud_h;
            let body_bottom = h.saturating_sub(ch + 12 * sc);
            let max_card_w = w.saturating_sub(16);
            let avail_h = body_bottom.saturating_sub(body_top);
            let max_card_h = avail_h.saturating_sub(8);
            let mut sp_sc = 0usize;
            for cand in [if sc >= 2 { 6 } else { 4 }, 4, 3, 2, 1] {
                let need_h = MASCOT_H * cand + ch + 44 * sc;
                let need_w = MASCOT_W * cand + 24 * sc;
                if max_card_h >= need_h && max_card_w >= need_w {
                    sp_sc = cand;
                    break;
                }
            }
            if w < 240 || sp_sc == 0 {
                return;
            }
            g.restore_pointer_cursor();
            let bird_w = MASCOT_W * sp_sc;
            let bird_h = MASCOT_H * sp_sc;
            let text_cols = title_cols.max(sub_cols).saturating_add(4);
            let card_w = (text_cols * cw).max(bird_w + 48 * sc).min(max_card_w);
            let card_h = (bird_h + ch + 44 * sc).min(max_card_h);
            let card_x = (w - card_w) / 2;
            let card_y = body_top + (avail_h - card_h) / 2;
            let brd = 2 * sc;
            g.fill_rect(card_x, card_y, card_w, card_h, pal.hud_border);
            g.fill_rect(
                card_x + brd,
                card_y + brd,
                card_w.saturating_sub(brd * 2),
                card_h.saturating_sub(brd * 2),
                pal.hud_bg,
            );
            g.fill_rect(
                card_x + brd,
                card_y + brd,
                card_w.saturating_sub(brd * 2),
                3 * sc,
                pal.accent,
            );
            let bird_x = card_x + (card_w.saturating_sub(bird_w)) / 2;
            let bird_y = card_y + 12 * sc;
            g.draw_mascot(bird_x, bird_y, sp_sc);
            let inner_pad = 6 * sc;
            let inner_w = card_w.saturating_sub(inner_pad * 2);
            let t_w = (title_cols * cw).min(inner_w);
            let s_w = (sub_cols * cw).min(inner_w);
            let title_x = card_x + inner_pad + (inner_w - t_w) / 2;
            let sub_x = card_x + inner_pad + (inner_w - s_w) / 2;
            let title_y = bird_y + bird_h + 8 * sc;
            let sub_y = title_y + ch + 2 * sc;
            (card_x, card_y, card_w, title_x, title_y, sub_x, sub_y)
        };
        let max_x = card_x + card_w.saturating_sub(6 * sc);
        self.draw_str_gfx(title_x, title_y, title, pal.accent, pal.hud_bg, max_x);
        self.draw_str_gfx(sub_x, sub_y, subtitle, pal.ok, pal.hud_bg, max_x);
        self.splash_active = true;
        if let Some(ref mut g) = self.gfx {
            g.present();
        }
        let _ = card_y;
    }

    /// Current soft-wrap column width of the framebuffer text console.
    pub fn max_cols(&self) -> usize {
        self.max_cols
    }

    /// Clean interactive backspace that never erases past the prompt, visually erases on Serial/ConOut,
    /// and unwraps across soft-wrapped lines cleanly.
    pub fn backspace(&mut self, min_col_if_single_line: usize) {
        if self.gfx.is_some() || self.con_out.is_null() {
            serial_write_str("\x08 \x08");
        }
        if self.gfx.is_none() && !self.con_out.is_null() {
            let u = str_to_utf16("\x08 \x08");
            let _ = unsafe { ((*self.con_out).output_string)(self.con_out, u.as_ptr()) };
        }
        if let Some(ref mut g) = self.gfx {
            g.restore_pointer_cursor();
        }
        if self.cur_line.chars().count() > min_col_if_single_line {
            self.cur_line.pop();
        } else if self.cur_line.is_empty() && !self.lines.is_empty() {
            if let Some((prev, role)) = self.lines.pop() {
                self.cur_line = prev;
                self.cur_role = role;
                self.cur_line.pop();
            }
        }
        if self.gfx.is_some() {
            self.splash_active = false;
            self.redraw_body();
            if let Some(ref mut g) = self.gfx {
                g.present();
            }
        }
    }

    pub fn write_role(&mut self, s: &str, role: TextRole) {
        if self.gfx.is_some() || self.con_out.is_null() {
            serial_write_str(s);
        }
        if self.gfx.is_none() && !self.con_out.is_null() {
            let mut u16buf = Vec::with_capacity(s.len() + 8);
            for ch in s.chars() {
                if ch == '\n' {
                    u16buf.push(b'\r' as u16);
                }
                let mut tmp = [0u16; 2];
                for u in ch.encode_utf16(&mut tmp) {
                    u16buf.push(*u);
                }
            }
            u16buf.push(0);
            let _ = unsafe { ((*self.con_out).output_string)(self.con_out, u16buf.as_ptr()) };
        }

        if let Some(ref mut g) = self.gfx {
            g.restore_pointer_cursor();
        }

        self.cur_role = role;
        self.cursor_col = None;
        let was_scrolled = self.scroll_offset > 0 || core::mem::replace(&mut self.splash_active, false);
        self.scroll_offset = 0;
        let mut need_full = was_scrolled;
        for ch in s.chars() {
            if ch == '\r' {
                continue;
            }
            if ch == '\n' {
                let done = core::mem::take(&mut self.cur_line);
                self.lines.push((done, role));
                while self.lines.len() > MAX_SCROLLBACK_LINES {
                    self.lines.remove(0);
                }
                self.last_serial_line_len = 0;
                need_full = true;
            } else if ch == '\x08' {
                self.cur_line.pop();
                need_full = true;
            } else {
                let cw_ch = self.char_cols(ch);
                if self.str_display_cols(&self.cur_line) + cw_ch > self.max_cols && !self.cur_line.is_empty() {
                    let done = core::mem::take(&mut self.cur_line);
                    self.lines.push((done, role));
                    while self.lines.len() > MAX_SCROLLBACK_LINES {
                        self.lines.remove(0);
                    }
                    need_full = true;
                }
                self.cur_line.push(ch);
                if self.str_display_cols(&self.cur_line) >= self.max_cols {
                    let done = core::mem::take(&mut self.cur_line);
                    self.lines.push((done, role));
                    while self.lines.len() > MAX_SCROLLBACK_LINES {
                        self.lines.remove(0);
                    }
                    need_full = true;
                }
            }
        }
        if self.gfx.is_some() {
            if was_scrolled {
                self.redraw_hud();
            }
            if need_full {
                self.redraw_body();
            } else {
                self.redraw_current_line();
            }
            if let Some(ref mut g) = self.gfx {
                g.present();
            }
        }
    }

    /// Start a live interactive prompt line (e.g. `"nano-uefi> "`), tracking exact Serial/ConOut
    /// column width and displaying the GOP edit cursor at column `prompt.chars().count()`.
    pub fn begin_edit_line(&mut self, prompt: &str) {
        if !self.cur_line.is_empty() || !self.lines.is_empty() {
            if self.splash_active {
                let done = core::mem::take(&mut self.cur_line);
                self.lines.push((done, TextRole::Normal));
                while self.lines.len() > MAX_SCROLLBACK_LINES {
                    self.lines.remove(0);
                }
                self.last_serial_line_len = 0;
                if self.gfx.is_some() || self.con_out.is_null() {
                    serial_write_str("\n");
                }
                if self.gfx.is_none() && !self.con_out.is_null() {
                    let u = str_to_utf16("\r\n");
                    let _ = unsafe { ((*self.con_out).output_string)(self.con_out, u.as_ptr()) };
                }
            } else {
                self.write_role("\n", TextRole::Normal);
            }
        }
        let plen = prompt.chars().count();
        let serial_cols: usize = prompt.chars().map(|c| if (c as u32) >= 0x80 { 2 } else { 1 }).sum();
        self.cur_line = String::from(prompt);
        self.cur_role = TextRole::Normal;
        self.edit_prompt_cols = plen;
        self.edit_active = true;
        self.edit_prev_buf_len = 0;
        self.edit_prev_win_start = 0;
        self.edit_prev_cursor = 0;
        self.last_serial_line_len = serial_cols;
        self.cursor_col = Some(plen);

        if self.gfx.is_some() || self.con_out.is_null() {
            serial_write_str(prompt);
        }
        if self.gfx.is_none() && !self.con_out.is_null() {
            let u = str_to_utf16(prompt);
            let _ = unsafe { ((*self.con_out).output_string)(self.con_out, u.as_ptr()) };
        }
        if self.gfx.is_some() && !self.splash_active {
            self.redraw_current_line();
            if let Some(ref mut g) = self.gfx {
                g.present();
            }
        }
    }

    /// Replace & render the live editable prompt line with horizontal viewporting and inverted cursor highlight.
    /// Uses single-char append/backspace fast paths on Serial/`ConOut` when editing at the end of an unwindowed line.
    pub fn render_edit_line(&mut self, prompt: &str, buf: &[char], cursor: usize) {
        let plen = prompt.chars().count();
        let p_disp_cols = self.str_display_cols(prompt);
        let max_line_cols = self.max_cols.max(p_disp_cols + 4);
        let cur = cursor.min(buf.len());
        let cursor_cell_cols = buf.get(cur).copied().map(|c| self.char_cols(c)).unwrap_or(1);

        // Display-column-aware horizontal viewport so double-width CJK glyphs and 2-cell cursors never clip at right edge!
        let mut win_start = cur;
        let mut used_to_cur = p_disp_cols.saturating_add(cursor_cell_cols);
        while win_start > 0 {
            let w = self.char_cols(buf[win_start - 1]);
            if used_to_cur.saturating_add(w) > max_line_cols {
                break;
            }
            used_to_cur += w;
            win_start -= 1;
        }
        let mut win_end = win_start;
        let mut used_vis = p_disp_cols;
        while win_end < buf.len() {
            let w = self.char_cols(buf[win_end]);
            if used_vis.saturating_add(w) > max_line_cols {
                break;
            }
            used_vis += w;
            win_end += 1;
        }

        let mut composed = String::with_capacity(prompt.len() + (win_end - win_start) * 3 + 2);
        composed.push_str(prompt);
        for &ch in &buf[win_start..win_end] {
            composed.push(ch);
        }

        let vis_cursor_col = plen + (cur - win_start);
        let was_scrolled = self.scroll_offset > 0 || core::mem::replace(&mut self.splash_active, false);
        self.scroll_offset = 0;
        self.cur_line = composed.clone();
        self.cur_role = TextRole::Normal;
        self.edit_prompt_cols = plen;
        self.cursor_col = Some(vis_cursor_col);
        let vis_len: usize = composed.chars().map(|c| if (c as u32) >= 0x80 { 2 } else { 1 }).sum();

        let fast_append = self.edit_active
            && win_start == 0
            && self.edit_prev_win_start == 0
            && cur == buf.len()
            && buf.len() == self.edit_prev_buf_len + 1
            && self.edit_prev_cursor == self.edit_prev_buf_len;

        let has_wide = buf.iter().any(|&c| (c as u32) >= 0x80);
        let fast_backspace = self.edit_active
            && !has_wide
            && win_start == 0
            && self.edit_prev_win_start == 0
            && cur == buf.len()
            && buf.len() + 1 == self.edit_prev_buf_len
            && self.edit_prev_cursor == self.edit_prev_buf_len
            && self.last_serial_line_len == vis_len + 1;

        if fast_append {
            let ch = buf[buf.len() - 1];
            let mut tmp = [0u8; 4];
            let s = ch.encode_utf8(&mut tmp);
            if self.gfx.is_some() || self.con_out.is_null() {
                serial_write_str(s);
            }
            if self.gfx.is_none() && !self.con_out.is_null() {
                let u = str_to_utf16(s);
                let _ = unsafe { ((*self.con_out).output_string)(self.con_out, u.as_ptr()) };
            }
            self.last_serial_line_len = vis_len;
        } else if fast_backspace {
            if self.gfx.is_some() || self.con_out.is_null() {
                serial_write_str("\x08 \x08");
            }
            if self.gfx.is_none() && !self.con_out.is_null() {
                let u = str_to_utf16("\x08 \x08");
                let _ = unsafe { ((*self.con_out).output_string)(self.con_out, u.as_ptr()) };
            }
            self.last_serial_line_len = vis_len;
        } else {
            let wipe_extra = self.last_serial_line_len.saturating_sub(vis_len);
            self.last_serial_line_len = vis_len;
            let mut prefix_to_cursor = String::with_capacity(prompt.len() + (cur - win_start));
            prefix_to_cursor.push_str(prompt);
            for &ch in &buf[win_start..cur] {
                prefix_to_cursor.push(ch);
            }

            if self.gfx.is_some() || self.con_out.is_null() {
                serial_write_str("\r");
                serial_write_str(&composed);
                for _ in 0..wipe_extra {
                    serial_write_str(" ");
                }
                if cur < win_end || wipe_extra > 0 {
                    serial_write_str("\r");
                    serial_write_str(&prefix_to_cursor);
                }
            }
            if self.gfx.is_none() && !self.con_out.is_null() {
                let mut full_s = String::from("\r");
                full_s.push_str(&composed);
                for _ in 0..wipe_extra {
                    full_s.push(' ');
                }
                if cur < win_end || wipe_extra > 0 {
                    full_s.push('\r');
                    full_s.push_str(&prefix_to_cursor);
                }
                let u = str_to_utf16(&full_s);
                let _ = unsafe { ((*self.con_out).output_string)(self.con_out, u.as_ptr()) };
            }
        }

        self.edit_active = true;
        self.edit_prev_buf_len = buf.len();
        self.edit_prev_win_start = win_start;
        self.edit_prev_cursor = cur;

        if self.gfx.is_some() {
            if let Some(ref mut g) = self.gfx {
                g.restore_pointer_cursor();
            }
            if was_scrolled {
                self.redraw_hud();
                self.redraw_body();
            } else {
                self.redraw_current_line();
            }
            if let Some(ref mut g) = self.gfx {
                g.present();
            }
        }
    }

    /// Finalize & commit the edited prompt line into permanent scrollback history (`self.lines`)
    /// without truncation, cleanly replacing any partial draft when triggered by `F1..F6` or HUD clicks.
    pub fn commit_edit_line(&mut self, prompt: &str, submitted: &str, force_replace_echo: bool) {
        let need_replace = force_replace_echo || self.edit_prev_win_start > 0;
        let full_text = alloc::format!("{}{}", prompt, submitted);
        let full_cols: usize = full_text.chars().map(|c| if (c as u32) >= 0x80 { 2 } else { 1 }).sum();
        let wipe_extra = self.last_serial_line_len.saturating_sub(full_cols);

        self.cursor_col = None;
        self.edit_prompt_cols = 0;
        self.edit_active = false;
        self.edit_prev_buf_len = 0;
        self.edit_prev_win_start = 0;
        self.edit_prev_cursor = 0;
        self.last_serial_line_len = 0;
        self.scroll_offset = 0;
        self.splash_active = false;

        if need_replace {
            if self.gfx.is_some() || self.con_out.is_null() {
                serial_write_str("\r");
                serial_write_str(&full_text);
                for _ in 0..wipe_extra {
                    serial_write_str(" ");
                }
                serial_write_str("\n");
            }
            if self.gfx.is_none() && !self.con_out.is_null() {
                let mut out_s = String::from("\r");
                out_s.push_str(&full_text);
                for _ in 0..wipe_extra {
                    out_s.push(' ');
                }
                out_s.push_str("\r\n");
                let u = str_to_utf16(&out_s);
                let _ = unsafe { ((*self.con_out).output_string)(self.con_out, u.as_ptr()) };
            }
        } else {
            if self.gfx.is_some() || self.con_out.is_null() {
                serial_write_str("\n");
            }
            if self.gfx.is_none() && !self.con_out.is_null() {
                let u = str_to_utf16("\r\n");
                let _ = unsafe { ((*self.con_out).output_string)(self.con_out, u.as_ptr()) };
            }
        }

        // Soft-wrap full committed prompt + command cleanly into `self.lines` scrollback using display column width
        self.cur_line.clear();
        let max_c = self.max_cols.max(1);
        let mut chunk = String::new();
        let mut ccount = 0usize;
        for ch in full_text.chars() {
            let cw_ch = self.char_cols(ch);
            if ccount + cw_ch > max_c && !chunk.is_empty() {
                self.lines.push((core::mem::take(&mut chunk), TextRole::Normal));
                while self.lines.len() > MAX_SCROLLBACK_LINES {
                    self.lines.remove(0);
                }
                ccount = 0;
            }
            chunk.push(ch);
            ccount += cw_ch;
            if ccount >= max_c {
                self.lines.push((core::mem::take(&mut chunk), TextRole::Normal));
                while self.lines.len() > MAX_SCROLLBACK_LINES {
                    self.lines.remove(0);
                }
                ccount = 0;
            }
        }
        self.lines.push((chunk, TextRole::Normal));
        while self.lines.len() > MAX_SCROLLBACK_LINES {
            self.lines.remove(0);
        }

        if self.gfx.is_some() {
            self.redraw_hud();
            self.redraw_body();
            if let Some(ref mut g) = self.gfx {
                g.present();
            }
        }
    }

    pub fn clear_edit_cursor(&mut self) {
        self.edit_active = false;
        self.edit_prompt_cols = 0;
        if self.cursor_col.take().is_some() && self.gfx.is_some() {
            self.redraw_current_line();
            if let Some(ref mut g) = self.gfx {
                g.present();
            }
        }
        self.last_serial_line_len = 0;
    }

    pub fn writeln(&mut self, s: &str, role: TextRole) {
        self.write_role(s, role);
        self.write_role("\n", role);
    }

    pub fn write(&mut self, s: &str) {
        self.write_role(s, TextRole::Normal);
    }

    fn visible_history_range(&self) -> (usize, usize) {
        let total = self.lines.len();
        if self.scroll_offset == 0 {
            let cap = self.max_rows.saturating_sub(1);
            let start = total.saturating_sub(cap);
            (start, total)
        } else {
            let cap = self.max_rows;
            let end = total.saturating_sub(self.scroll_offset);
            let start = end.saturating_sub(cap);
            (start, end)
        }
    }

    fn draw_cur_line_styled(&mut self, px: usize, y: usize, bg: u32, max_x: usize) {
        let line = self.cur_line.clone();
        let pcols = self.edit_prompt_cols;
        if self.edit_active && pcols > 0 {
            let mut split_byte = line.len();
            for (ci, (bi, _)) in line.char_indices().enumerate() {
                if ci == pcols {
                    split_byte = bi;
                    break;
                }
            }
            let p_part = &line[..split_byte];
            let rest_part = &line[split_byte..];
            let p_disp_cols = self.str_display_cols(p_part);
            let accent = self.palette.accent;
            let text_fg = self.palette.text;
            let cw = self.cell_w;
            self.draw_str_gfx(px, y, p_part, accent, bg, max_x);
            self.draw_str_gfx(px + p_disp_cols * cw, y, rest_part, text_fg, bg, max_x);
        } else {
            let fg = self.role_color(self.cur_role);
            self.draw_str_gfx(px, y, &line, fg, bg, max_x);
        }
    }

    fn redraw_current_line(&mut self) {
        if self.scroll_offset > 0 {
            return;
        }
        let (start, end) = self.visible_history_range();
        let row = (end - start).min(self.max_rows.saturating_sub(1));
        let y = self.hud_h + 10 * self.scale + row * self.cell_h;
        let ch = self.cell_h;
        let cw = self.cell_w;
        let sc = self.scale;
        let bg = self.palette.bg;
        let accent = self.palette.accent;
        let mut max_x = usize::MAX;
        if let Some(ref mut g) = self.gfx {
            if y + ch > g.height {
                return;
            }
            g.restore_pointer_cursor();
            let w = g.width;
            max_x = w.saturating_sub(self.pad_x + 8 * sc);
            g.fill_rect(0, y, max_x, ch, bg);
        }
        let px = self.pad_x;
        self.draw_cur_line_styled(px, y, bg, max_x);

        if let Some(ccol) = self.cursor_col {
            let disp_before: usize = self.cur_line.chars().take(ccol).map(|c| self.char_cols(c)).sum();
            let under_ch = self.cur_line.chars().nth(ccol).unwrap_or(' ');
            let under_w = self.char_cols(under_ch) * cw;
            let cx = px + disp_before * cw;
            if cx + under_w <= max_x {
                if let Some(ref mut g) = self.gfx {
                    g.fill_rect(cx, y, under_w, 16 * sc, accent);
                }
                let mut tmp = [0u8; 4];
                let s = under_ch.encode_utf8(&mut tmp);
                self.draw_str_gfx(cx, y, s, bg, accent, cx + under_w);
            }
        }
    }

    pub fn redraw_body(&mut self) {
        let bg = self.palette.bg;
        let hud_h = self.hud_h;
        let sc = self.scale;
        let bar_bg = self.palette.bar_bg;
        let accent = self.palette.accent;
        let warn = self.palette.warn;
        let mut max_x = usize::MAX;
        let mut screen_w = 0usize;
        let mut screen_h = 0usize;
        if let Some(ref mut g) = self.gfx {
            g.restore_pointer_cursor();
            let w = g.width;
            let h = g.height;
            screen_w = w;
            screen_h = h;
            max_x = w.saturating_sub(self.pad_x + 8 * sc);
            g.fill_rect(0, hud_h, w, h.saturating_sub(hud_h), bg);
        }
        let (start, end) = self.visible_history_range();
        let lines_snap: Vec<(String, TextRole)> = self.lines[start..end].to_vec();
        let px = self.pad_x;
        let ch = self.cell_h;
        let top_y = hud_h + 10 * sc;
        let max_h = screen_h;
        for (idx, (line, role)) in lines_snap.iter().enumerate() {
            let y = top_y + idx * ch;
            if y + ch > max_h {
                break;
            }
            let fg = self.role_color(*role);
            self.draw_str_gfx(px, y, line, fg, bg, max_x);
        }
        if self.scroll_offset == 0 {
            let row = lines_snap.len();
            let y = top_y + row * ch;
            if y + ch <= max_h {
                self.draw_cur_line_styled(px, y, bg, max_x);
                if let Some(ccol) = self.cursor_col {
                    let cw = self.cell_w;
                    let disp_before: usize = self.cur_line.chars().take(ccol).map(|c| self.char_cols(c)).sum();
                    let under_ch = self.cur_line.chars().nth(ccol).unwrap_or(' ');
                    let under_w = self.char_cols(under_ch) * cw;
                    let cx = px + disp_before * cw;
                    if cx + under_w <= max_x {
                        if let Some(ref mut g) = self.gfx {
                            g.fill_rect(cx, y, under_w, 16 * sc, accent);
                        }
                        let mut tmp = [0u8; 4];
                        let s = under_ch.encode_utf8(&mut tmp);
                        self.draw_str_gfx(cx, y, s, bg, accent, cx + under_w);
                    }
                }
            }
        }

        // Draw proportional right-edge scrollbar track & thumb when history exceeds 1 screen
        let total = self.lines.len();
        let vis = self.max_rows.max(1);
        if screen_w > 16 * sc && screen_h > hud_h + 24 * sc && total > vis {
            let track_x = screen_w - 8 * sc;
            let track_y = hud_h + 4 * sc;
            let track_h = screen_h.saturating_sub(track_y + 4 * sc);
            let thumb_h = ((track_h * vis) / total.max(1)).clamp(12 * sc, track_h);
            let max_off = self.max_scroll_offset().max(1);
            let avail_travel = track_h.saturating_sub(thumb_h);
            let from_top = avail_travel.saturating_sub((avail_travel * self.scroll_offset) / max_off);
            let thumb_col = if self.scroll_offset > 0 { warn } else { accent };
            if let Some(ref mut g) = self.gfx {
                g.fill_rect(track_x, track_y, 4 * sc, track_h, bar_bg);
                g.fill_rect(track_x, track_y + from_top, 4 * sc, thumb_h, thumb_col);
            }
        }
    }

    pub fn draw_pointer(&mut self, x: i32, y: i32) {
        let col = self.palette.accent;
        if let Some(ref mut g) = self.gfx {
            g.draw_pointer_cursor(x, y, col);
            g.present();
        }
    }

    pub fn print_u16_raw(&mut self, s: &str) {
        if !self.con_out.is_null() {
            let u = str_to_utf16(s);
            let _ = unsafe { ((*self.con_out).output_string)(self.con_out, u.as_ptr()) };
        }
    }
}
