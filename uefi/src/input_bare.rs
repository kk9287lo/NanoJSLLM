//! Extreme Bare-Metal Unified Input & USB/PS2 Subsystem (`input_bare.rs`).
//!
//! Zero-crate `#![no_std]` bare-metal Ring-0 implementation covering:
//! 1. **Keyboard**:
//!    - `EFI_SIMPLE_TEXT_INPUT_EX_PROTOCOL` (Ctrl/Alt/Shift modifiers, Caps/Num/Scroll LED control,
//!      F1..F12 hotkeys, full BMP/surrogate UTF-16 -> UTF-8 international character support)
//!    - Legacy `EFI_SIMPLE_TEXT_INPUT_PROTOCOL` seamless fallback
//!    - Direct Ring-0 COM1 UART (`0x3F8`) RX with full UTF-8 multi-byte & ANSI/VT100 CSI/SS3 parser
//!      (cooperative with UEFI `TerminalDxe` via `EFI_SERIAL_IO_PROTOCOL` detection)
//!    - Interactive `LineEditor` with Left/Right inline cursor editing, Home/End/Delete, PageUp/Down
//!      console scrollback, Ctrl+A/E/U/K/W/L/C shortcuts, 64-entry persistent `CommandHistory`,
//!      and cycling `Tab` auto-completion for commands, subcommands, model indices, and RAMFS files.
//! 2. **Mouse, Touchpad & Touchscreen (`UnifiedPointer`)**:
//!    - Multi-handle `EFI_SIMPLE_POINTER_PROTOCOL` aggregator (polls all handles so ConSplitter or
//!      inactive PS/2 stubs never mask real USB HID mice)
//!    - Multi-handle `EFI_ABSOLUTE_POINTER_PROTOCOL` aggregator (`QEMU usb-tablet`, VMware/VBox/Hyper-V
//!      absolute mice, Precision Touchpads, and UEFI Touchscreens with 128-bit overflow-safe scaling)
//!    - Full Left/Right/Middle click edge detection + Z-wheel console scrollback + HUD hit-testing.
//! 3. **USB Live Enumeration & Post-Boot Hot-Plug (`UsbManager`)**:
//!    - `EFI_USB_IO_PROTOCOL` live device tree (`VID:PID`, USB 1.1/2.0/3.x generation, HID Keyboard/
//!      Mouse/Tablet, Mass Storage, Hub, Audio DAC, Manufacturer/Product UTF-16 string descriptors)
//!    - Live USB Hot-Plug Rescan via `BootServices::connect_controller` on PCIe `0x0C:0x03` USB host
//!      controllers (`xHCI`/`EHCI`/`OHCI`/`UHCI`) to mount newly inserted USB sticks & HID devices
//!      after boot without touching GOP/GPU handles or rebooting.
//! 4. **PS/2 Bare-Metal `i8042` Controller (`Ps2Controller`)**:
//!    - Floating-bus safe (`0xFF` guard) Ring-0 port `0x60`/`0x64` probe, cooperative `FirmwareBridged`
//!      mode when UEFI `ConIn`/`SimplePointer` are active, and live `Direct` Ring-0 hardware fallback
//!      decoding Scancode Set 1 (`0xE0` extended keys, modifiers, F1..F12) + 3/4-byte PS/2 Aux
//!      IntelliMouse packets (including scroll wheel).

#![allow(dead_code)]

extern crate alloc;

use crate::efi::{
    AbsolutePointerProtocol, AbsolutePointerState, BootServices, EFI_ABS_ALT_ACTIVE,
    EFI_ABSP_TOUCH_ACTIVE, EFI_CAPS_LOCK_ACTIVE, EFI_KEY_STATE_EXPOSED, EFI_LEFT_ALT_PRESSED,
    EFI_LEFT_CONTROL_PRESSED, EFI_LEFT_SHIFT_PRESSED, EFI_NUM_LOCK_ACTIVE,
    EFI_RIGHT_ALT_PRESSED, EFI_RIGHT_CONTROL_PRESSED, EFI_RIGHT_SHIFT_PRESSED,
    EFI_SCROLL_LOCK_ACTIVE, EFI_SHIFT_STATE_VALID, EFI_TOGGLE_STATE_VALID, EfiKeyData,
    GUID_ABSOLUTE_POINTER_PROTOCOL, GUID_PCI_IO_PROTOCOL, GUID_SERIAL_IO_PROTOCOL,
    GUID_SIMPLE_POINTER_PROTOCOL, GUID_SIMPLE_TEXT_INPUT_EX_PROTOCOL, GUID_USB_IO_PROTOCOL,
    Handle, InputKey, LOCATE_BY_PROTOCOL, PCI_IO_WIDTH_UINT32, PciIoProtocol,
    SimplePointerProtocol, SimplePointerState, SimpleTextInputExProtocol, SimpleTextInputProtocol,
    SystemTable, UsbDeviceDescriptor, UsbInterfaceDescriptor, UsbIoProtocol, is_err,
    utf16_to_string,
};
use crate::hw::{port_inb, port_outb, serial_is_ready, serial_try_read_byte};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ffi::c_void;

// ─────────────────────────────────────────────────────────────────────────────
// 1. KEYBOARD EVENTS, UTF-8 / VT100 PARSER & UEFI KEY DECODER
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum KeyAction {
    Char(char),
    Enter,
    Backspace,
    Delete,
    Tab,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    PageUp,
    PageDown,
    CtrlA,
    CtrlE,
    CtrlU,
    CtrlK,
    CtrlW,
    CtrlL,
    CtrlC,
    Escape,
    FnKey(u8),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InputSource {
    UefiInputEx,
    UefiSimpleInput,
    SerialVt100,
    Ps2Direct,
}

impl InputSource {
    pub fn label(self) -> &'static str {
        match self {
            InputSource::UefiInputEx => "UEFI-SimpleTextInputEx",
            InputSource::UefiSimpleInput => "UEFI-SimpleTextInput",
            InputSource::SerialVt100 => "COM1-UART-VT100",
            InputSource::Ps2Direct => "Ring0-PS2-i8042",
        }
    }
}

/// Decode a UEFI `InputKey` + optional `SimpleTextInputEx` modifier state into a `KeyAction`.
pub fn decode_uefi_key(
    key: InputKey,
    shift_state: u32,
    high_surrogate: &mut Option<u16>,
) -> Option<KeyAction> {
    let shift_valid = (shift_state & EFI_SHIFT_STATE_VALID) != 0;
    let ctrl_held = shift_valid
        && (shift_state & (EFI_LEFT_CONTROL_PRESSED | EFI_RIGHT_CONTROL_PRESSED)) != 0;

    // 1. Check UEFI Scan Codes first (UEFI 2.10 Table 12.1)
    match key.scan_code {
        0x0001 => {
            *high_surrogate = None;
            return Some(KeyAction::Up);
        }
        0x0002 => {
            *high_surrogate = None;
            return Some(KeyAction::Down);
        }
        0x0003 => {
            *high_surrogate = None;
            return Some(KeyAction::Right);
        }
        0x0004 => {
            *high_surrogate = None;
            return Some(KeyAction::Left);
        }
        0x0005 => {
            *high_surrogate = None;
            return Some(KeyAction::Home);
        }
        0x0006 => {
            *high_surrogate = None;
            return Some(KeyAction::End);
        }
        0x0008 => {
            *high_surrogate = None;
            return Some(KeyAction::Delete);
        }
        0x0009 => {
            *high_surrogate = None;
            return Some(KeyAction::PageUp);
        }
        0x000A => {
            *high_surrogate = None;
            return Some(KeyAction::PageDown);
        }
        0x000B..=0x0016 => {
            *high_surrogate = None;
            return Some(KeyAction::FnKey((key.scan_code - 0x000A) as u8));
        }
        0x0017 => {
            *high_surrogate = None;
            return Some(KeyAction::Escape);
        }
        _ => {}
    }

    let u = key.unicode_char;
    if u == 0 {
        return None;
    }

    // 2. If Ctrl modifier is reported via SimpleTextInputEx with an alphabetic char ('a'..'z' / 'A'..'Z')
    if ctrl_held {
        let lower = if (0x41..=0x5A).contains(&u) {
            (u as u8) + 32
        } else if (0x61..=0x7A).contains(&u) {
            u as u8
        } else {
            0
        };
        if lower != 0 {
            *high_surrogate = None;
            return match lower {
                b'a' => Some(KeyAction::CtrlA),
                b'b' => Some(KeyAction::Left),
                b'c' => Some(KeyAction::CtrlC),
                b'd' => Some(KeyAction::Delete),
                b'e' => Some(KeyAction::CtrlE),
                b'f' => Some(KeyAction::Right),
                b'h' => Some(KeyAction::Backspace),
                b'k' => Some(KeyAction::CtrlK),
                b'l' => Some(KeyAction::CtrlL),
                b'n' => Some(KeyAction::Down),
                b'p' => Some(KeyAction::Up),
                b'u' => Some(KeyAction::CtrlU),
                b'w' => Some(KeyAction::CtrlW),
                _ => None,
            };
        }
    }

    // 3. Control characters (0x01..0x1F and 0x7F)
    match u {
        0x0001 => {
            *high_surrogate = None;
            return Some(KeyAction::CtrlA);
        }
        0x0002 => {
            *high_surrogate = None;
            return Some(KeyAction::Left);
        }
        0x0003 => {
            *high_surrogate = None;
            return Some(KeyAction::CtrlC);
        }
        0x0004 => {
            *high_surrogate = None;
            return Some(KeyAction::Delete);
        }
        0x0005 => {
            *high_surrogate = None;
            return Some(KeyAction::CtrlE);
        }
        0x0006 => {
            *high_surrogate = None;
            return Some(KeyAction::Right);
        }
        0x0008 | 0x007F => {
            *high_surrogate = None;
            return Some(KeyAction::Backspace);
        }
        0x0009 => {
            *high_surrogate = None;
            return Some(KeyAction::Tab);
        }
        0x000A | 0x000D => {
            *high_surrogate = None;
            return Some(KeyAction::Enter);
        }
        0x000B => {
            *high_surrogate = None;
            return Some(KeyAction::CtrlK);
        }
        0x000C => {
            *high_surrogate = None;
            return Some(KeyAction::CtrlL);
        }
        0x000E => {
            *high_surrogate = None;
            return Some(KeyAction::Down);
        }
        0x0010 => {
            *high_surrogate = None;
            return Some(KeyAction::Up);
        }
        0x0015 => {
            *high_surrogate = None;
            return Some(KeyAction::CtrlU);
        }
        0x0017 => {
            *high_surrogate = None;
            return Some(KeyAction::CtrlW);
        }
        0x001B => {
            *high_surrogate = None;
            return Some(KeyAction::Escape);
        }
        0x0000..=0x001F => {
            *high_surrogate = None;
            return None;
        }
        _ => {}
    }

    // 4. UTF-16 Surrogate Pair & Full BMP Unicode Handling
    if (0xD800..=0xDBFF).contains(&u) {
        *high_surrogate = Some(u);
        return None;
    }
    if (0xDC00..=0xDFFF).contains(&u) {
        if let Some(hi) = high_surrogate.take() {
            let cp = 0x10000u32 + (((hi - 0xD800) as u32) << 10) + ((u - 0xDC00) as u32);
            return core::char::from_u32(cp).map(KeyAction::Char);
        }
        return None;
    }
    *high_surrogate = None;
    if u == 0xFFFE || u == 0xFFFF {
        return None;
    }
    core::char::from_u32(u as u32).map(KeyAction::Char)
}

/// Zero-allocation UTF-8 + ANSI/VT100 Escape Sequence State Machine for direct COM1 UART RX.
#[derive(Clone, Debug)]
pub struct Vt100Parser {
    esc_state: u8, // 0=normal, 1=after ESC, 2=CSI ('ESC ['), 3=SS3 ('ESC O')
    csi_buf: [u8; 16],
    csi_len: usize,
    esc_idle_polls: u8,
    utf8_buf: [u8; 4],
    utf8_len: usize,
    utf8_need: usize,
    skip_lf_after_cr: bool,
}

impl Default for Vt100Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl Vt100Parser {
    pub const fn new() -> Self {
        Self {
            esc_state: 0,
            csi_buf: [0; 16],
            csi_len: 0,
            esc_idle_polls: 0,
            utf8_buf: [0; 4],
            utf8_len: 0,
            utf8_need: 0,
            skip_lf_after_cr: false,
        }
    }

    #[inline]
    pub fn has_pending_esc(&self) -> bool {
        self.esc_state == 1
    }

    /// Call when no new UART byte arrived on a poll tick; emits standalone `Escape` if `0x1B` was pressed alone.
    pub fn on_idle_tick(&mut self) -> Option<KeyAction> {
        if self.esc_state == 1 {
            self.esc_idle_polls = self.esc_idle_polls.saturating_add(1);
            if self.esc_idle_polls >= 3 {
                self.esc_state = 0;
                self.esc_idle_polls = 0;
                return Some(KeyAction::Escape);
            }
        }
        None
    }

    pub fn feed_byte(&mut self, b: u8) -> Option<KeyAction> {
        // Collapse CRLF ("\r\n") on raw UART terminals into a single Enter
        if self.skip_lf_after_cr {
            self.skip_lf_after_cr = false;
            if b == b'\n' {
                return None;
            }
        }

        // Escape sequence state machine
        match self.esc_state {
            1 => {
                self.esc_idle_polls = 0;
                if b == b'[' {
                    self.esc_state = 2;
                    self.csi_len = 0;
                    return None;
                } else if b == b'O' {
                    self.esc_state = 3;
                    return None;
                } else if b == 0x1B {
                    // Keep esc_state = 1 so double-ESC or Alt+CSI (`ESC ESC [ A`) parses the following CSI cleanly!
                    return Some(KeyAction::Escape);
                } else {
                    self.esc_state = 0;
                    // Fall through for Alt+<key> or stray ESC
                }
            }
            2 => {
                if b == 0x1B {
                    self.esc_state = 1;
                    self.csi_len = 0;
                    self.esc_idle_polls = 0;
                    return None;
                } else if b == 0x03 {
                    self.esc_state = 0;
                    self.csi_len = 0;
                    return Some(KeyAction::CtrlC);
                } else if b < 0x20 {
                    self.esc_state = 0;
                    self.csi_len = 0;
                    return None;
                } else if (0x40..=0x7E).contains(&b) {
                    let action = self.finish_csi(b);
                    self.esc_state = 0;
                    self.csi_len = 0;
                    return action;
                } else if self.csi_len < self.csi_buf.len() {
                    self.csi_buf[self.csi_len] = b;
                    self.csi_len += 1;
                    return None;
                } else {
                    // Malformed overly-long CSI: abort cleanly
                    self.esc_state = 0;
                    self.csi_len = 0;
                    return None;
                }
            }
            3 => {
                self.esc_state = 0;
                return match b {
                    b'A' => Some(KeyAction::Up),
                    b'B' => Some(KeyAction::Down),
                    b'C' => Some(KeyAction::Right),
                    b'D' => Some(KeyAction::Left),
                    b'H' => Some(KeyAction::Home),
                    b'F' => Some(KeyAction::End),
                    b'P' => Some(KeyAction::FnKey(1)),
                    b'Q' => Some(KeyAction::FnKey(2)),
                    b'R' => Some(KeyAction::FnKey(3)),
                    b'S' => Some(KeyAction::FnKey(4)),
                    _ => None,
                };
            }
            _ => {}
        }

        // Multi-byte UTF-8 continuation assembly
        if self.utf8_need > 0 {
            if (b & 0xC0) == 0x80 {
                self.utf8_buf[self.utf8_len] = b;
                self.utf8_len += 1;
                if self.utf8_len == self.utf8_need {
                    let len = self.utf8_len;
                    self.utf8_len = 0;
                    self.utf8_need = 0;
                    if let Ok(s) = core::str::from_utf8(&self.utf8_buf[..len]) {
                        if let Some(ch) = s.chars().next() {
                            return Some(KeyAction::Char(ch));
                        }
                    }
                }
                return None;
            } else {
                // Invalid continuation: reset UTF-8 accumulator and process `b` fresh
                self.utf8_len = 0;
                self.utf8_need = 0;
            }
        }

        // Single-byte control / ASCII / UTF-8 lead byte
        match b {
            0x01 => Some(KeyAction::CtrlA),
            0x02 => Some(KeyAction::Left),
            0x03 => Some(KeyAction::CtrlC),
            0x04 => Some(KeyAction::Delete),
            0x05 => Some(KeyAction::CtrlE),
            0x06 => Some(KeyAction::Right),
            0x08 | 0x7F => Some(KeyAction::Backspace),
            0x09 => Some(KeyAction::Tab),
            0x0D => {
                self.skip_lf_after_cr = true;
                Some(KeyAction::Enter)
            }
            0x0A => Some(KeyAction::Enter),
            0x0B => Some(KeyAction::CtrlK),
            0x0C => Some(KeyAction::CtrlL),
            0x0E => Some(KeyAction::Down),
            0x10 => Some(KeyAction::Up),
            0x15 => Some(KeyAction::CtrlU),
            0x17 => Some(KeyAction::CtrlW),
            0x1B => {
                self.esc_state = 1;
                self.esc_idle_polls = 0;
                None
            }
            0x20..=0x7E => Some(KeyAction::Char(b as char)),
            0xC2..=0xDF => {
                self.utf8_buf[0] = b;
                self.utf8_len = 1;
                self.utf8_need = 2;
                None
            }
            0xE0..=0xEF => {
                self.utf8_buf[0] = b;
                self.utf8_len = 1;
                self.utf8_need = 3;
                None
            }
            0xF0..=0xF4 => {
                self.utf8_buf[0] = b;
                self.utf8_len = 1;
                self.utf8_need = 4;
                None
            }
            _ => None,
        }
    }

    fn finish_csi(&self, final_b: u8) -> Option<KeyAction> {
        match final_b {
            b'A' => Some(KeyAction::Up),
            b'B' => Some(KeyAction::Down),
            b'C' => Some(KeyAction::Right),
            b'D' => Some(KeyAction::Left),
            b'H' => Some(KeyAction::Home),
            b'F' => Some(KeyAction::End),
            b'~' => {
                // Parse leading integer parameter before ';' or end
                let mut param: u32 = 0;
                for &c in &self.csi_buf[..self.csi_len] {
                    if c.is_ascii_digit() {
                        param = param.saturating_mul(10).saturating_add((c - b'0') as u32);
                    } else {
                        break;
                    }
                }
                match param {
                    1 | 7 => Some(KeyAction::Home),
                    3 => Some(KeyAction::Delete),
                    4 | 8 => Some(KeyAction::End),
                    5 => Some(KeyAction::PageUp),
                    6 => Some(KeyAction::PageDown),
                    11 => Some(KeyAction::FnKey(1)),
                    12 => Some(KeyAction::FnKey(2)),
                    13 => Some(KeyAction::FnKey(3)),
                    14 => Some(KeyAction::FnKey(4)),
                    15 => Some(KeyAction::FnKey(5)),
                    17 => Some(KeyAction::FnKey(6)),
                    18 => Some(KeyAction::FnKey(7)),
                    19 => Some(KeyAction::FnKey(8)),
                    20 => Some(KeyAction::FnKey(9)),
                    21 => Some(KeyAction::FnKey(10)),
                    23 => Some(KeyAction::FnKey(11)),
                    24 => Some(KeyAction::FnKey(12)),
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. BARE-METAL PS/2 i8042 CONTROLLER (SCANCODE SET 1 + INTELLIMOUSE)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ps2Mode {
    /// Cooperative: passive when UEFI `ConIn`/`SimplePointer` are active; auto-activates direct
    /// Ring-0 port `0x60`/`0x64` polling if UEFI `ConIn` is absent.
    Auto,
    /// Force direct Ring-0 `i8042` polling (`0x60`/`0x64`) for both PS/2 Keyboard & Aux Mouse.
    Direct,
    /// Disable direct PS/2 port access completely.
    Off,
}

impl Ps2Mode {
    pub fn name(self) -> &'static str {
        match self {
            Ps2Mode::Auto => "auto",
            Ps2Mode::Direct => "direct",
            Ps2Mode::Off => "off",
        }
    }
}

/// Complete IBM AT / PS/2 Scancode Set 1 state-machine decoder.
#[derive(Clone, Debug, Default)]
pub struct Ps2ScancodeDecoder {
    ext_e0: bool,
    skip_bytes: u8,
    pub lshift: bool,
    pub rshift: bool,
    pub lctrl: bool,
    pub rctrl: bool,
    pub lalt: bool,
    pub ralt: bool,
    pub caps_lock: bool,
}

impl Ps2ScancodeDecoder {
    pub const fn new() -> Self {
        Self {
            ext_e0: false,
            skip_bytes: 0,
            lshift: false,
            rshift: false,
            lctrl: false,
            rctrl: false,
            lalt: false,
            ralt: false,
            caps_lock: false,
        }
    }

    pub fn feed_scancode(&mut self, sc: u8) -> Option<KeyAction> {
        if self.skip_bytes > 0 {
            self.skip_bytes -= 1;
            return None;
        }
        // Note: 0xAA is Left-Shift break (0x2A | 0x80) in Set 1 (and harmlessly sets lshift=false on BAT 0xAA)!
        if sc == 0x00 || sc == 0xFA || sc == 0xFE || sc == 0xEE {
            return None;
        }
        if sc == 0xE1 {
            // Pause/Break 6-byte sequence (E1 1D 45 E1 9D C5)
            self.skip_bytes = 5;
            return None;
        }
        if sc == 0xE0 {
            self.ext_e0 = true;
            return None;
        }

        let ext = self.ext_e0;
        self.ext_e0 = false;
        let released = (sc & 0x80) != 0;
        let code = sc & 0x7F;

        // Modifier make/break tracking
        if ext {
            match code {
                0x1D => {
                    self.rctrl = !released;
                    return None;
                }
                0x38 => {
                    self.ralt = !released;
                    return None;
                }
                _ => {}
            }
            if released {
                return None;
            }
            return match code {
                0x48 => Some(KeyAction::Up),
                0x50 => Some(KeyAction::Down),
                0x4B => Some(KeyAction::Left),
                0x4D => Some(KeyAction::Right),
                0x47 => Some(KeyAction::Home),
                0x4F => Some(KeyAction::End),
                0x49 => Some(KeyAction::PageUp),
                0x51 => Some(KeyAction::PageDown),
                0x53 => Some(KeyAction::Delete),
                0x1C => Some(KeyAction::Enter),
                0x35 => Some(KeyAction::Char('/')),
                _ => None,
            };
        }

        match code {
            0x2A => {
                self.lshift = !released;
                return None;
            }
            0x36 => {
                self.rshift = !released;
                return None;
            }
            0x1D => {
                self.lctrl = !released;
                return None;
            }
            0x38 => {
                self.lalt = !released;
                return None;
            }
            0x3A => {
                if !released {
                    self.caps_lock = !self.caps_lock;
                }
                return None;
            }
            _ => {}
        }

        if released {
            return None;
        }

        // Special & Function keys (Set 1 make codes)
        match code {
            0x01 => return Some(KeyAction::Escape),
            0x0E => return Some(KeyAction::Backspace),
            0x0F => return Some(KeyAction::Tab),
            0x1C => return Some(KeyAction::Enter),
            0x3B..=0x44 => return Some(KeyAction::FnKey(code - 0x3A)), // F1..F10
            0x57 => return Some(KeyAction::FnKey(11)),
            0x58 => return Some(KeyAction::FnKey(12)),
            _ => {}
        }

        let shift = self.lshift || self.rshift;
        let ctrl = self.lctrl || self.rctrl;

        let (normal, shifted) = match code {
            0x02 => ('1', '!'),
            0x03 => ('2', '@'),
            0x04 => ('3', '#'),
            0x05 => ('4', '$'),
            0x06 => ('5', '%'),
            0x07 => ('6', '^'),
            0x08 => ('7', '&'),
            0x09 => ('8', '*'),
            0x0A => ('9', '('),
            0x0B => ('0', ')'),
            0x0C => ('-', '_'),
            0x0D => ('=', '+'),
            0x10 => ('q', 'Q'),
            0x11 => ('w', 'W'),
            0x12 => ('e', 'E'),
            0x13 => ('r', 'R'),
            0x14 => ('t', 'T'),
            0x15 => ('y', 'Y'),
            0x16 => ('u', 'U'),
            0x17 => ('i', 'I'),
            0x18 => ('o', 'O'),
            0x19 => ('p', 'P'),
            0x1A => ('[', '{'),
            0x1B => (']', '}'),
            0x1E => ('a', 'A'),
            0x1F => ('s', 'S'),
            0x20 => ('d', 'D'),
            0x21 => ('f', 'F'),
            0x22 => ('g', 'G'),
            0x23 => ('h', 'H'),
            0x24 => ('j', 'J'),
            0x25 => ('k', 'K'),
            0x26 => ('l', 'L'),
            0x27 => (';', ':'),
            0x28 => ('\'', '"'),
            0x29 => ('`', '~'),
            0x2B => ('\\', '|'),
            0x2C => ('z', 'Z'),
            0x2D => ('x', 'X'),
            0x2E => ('c', 'C'),
            0x2F => ('v', 'V'),
            0x30 => ('b', 'B'),
            0x31 => ('n', 'N'),
            0x32 => ('m', 'M'),
            0x33 => (',', '<'),
            0x34 => ('.', '>'),
            0x35 => ('/', '?'),
            0x37 => ('*', '*'),
            0x39 => (' ', ' '),
            0x4A => ('-', '-'),
            0x4E => ('+', '+'),
            _ => return None,
        };

        if ctrl && normal.is_ascii_alphabetic() {
            return match normal {
                'a' => Some(KeyAction::CtrlA),
                'b' => Some(KeyAction::Left),
                'c' => Some(KeyAction::CtrlC),
                'd' => Some(KeyAction::Delete),
                'e' => Some(KeyAction::CtrlE),
                'f' => Some(KeyAction::Right),
                'h' => Some(KeyAction::Backspace),
                'k' => Some(KeyAction::CtrlK),
                'l' => Some(KeyAction::CtrlL),
                'n' => Some(KeyAction::Down),
                'p' => Some(KeyAction::Up),
                'u' => Some(KeyAction::CtrlU),
                'w' => Some(KeyAction::CtrlW),
                _ => None,
            };
        }

        let is_alpha = normal.is_ascii_alphabetic();
        let use_upper = if is_alpha {
            shift ^ self.caps_lock
        } else {
            shift
        };
        Some(KeyAction::Char(if use_upper { shifted } else { normal }))
    }
}

/// Raw decoded PS/2 mouse packet (`screen_dy` already inverted to screen Y+ down coordinates).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Ps2MousePacket {
    pub dx: i32,
    pub dy: i32,
    pub dz: i32,
    pub left: bool,
    pub right: bool,
    pub middle: bool,
}

/// 3-byte Standard PS/2 + 4-byte Microsoft IntelliMouse (Z-wheel) packet decoder.
#[derive(Clone, Debug)]
pub struct Ps2MouseDecoder {
    pub packet_size: usize, // 3 (standard) or 4 (IntelliMouse wheel)
    buf: [u8; 4],
    idx: usize,
}

impl Default for Ps2MouseDecoder {
    fn default() -> Self {
        Self::new(false)
    }
}

impl Ps2MouseDecoder {
    pub const fn new(intellimouse_4byte: bool) -> Self {
        Self {
            packet_size: if intellimouse_4byte { 4 } else { 3 },
            buf: [0; 4],
            idx: 0,
        }
    }

    pub fn feed_byte(&mut self, b: u8) -> Option<Ps2MousePacket> {
        if self.idx == 0 {
            // Enforce PS/2 Byte-0 sync bit (0x08). Note: full 3/4-byte overflow frames
            // (including Byte-0 == 0xFA/0xFC/0xFE during fast negative flicks) MUST be consumed
            // in-frame and discarded at packet end so Byte-1/2 never desync packet framing!
            if (b & 0x08) == 0 {
                return None;
            }
            self.buf[0] = b;
            self.idx = 1;
            return None;
        }
        self.buf[self.idx] = b;
        self.idx += 1;
        // Hot-plugged PS/2 mice emit 2-byte BAT self-test completion `0xAA 0x00`: resync cleanly!
        if self.idx == 2 && self.buf[0] == 0xAA && b == 0x00 {
            self.idx = 0;
            return None;
        }
        if self.idx < self.packet_size {
            return None;
        }
        self.idx = 0;

        let b0 = self.buf[0];
        // Discard corrupted overflow packets (X overflow bit 6, Y overflow bit 7)
        if (b0 & 0xC0) != 0 {
            return None;
        }
        let raw_x = (self.buf[1] as i32) - if (b0 & 0x10) != 0 { 256 } else { 0 };
        let raw_y = (self.buf[2] as i32) - if (b0 & 0x20) != 0 { 256 } else { 0 };
        let dz = if self.packet_size == 4 {
            // Low nibble is signed 4-bit Z wheel delta (-8..+7) on IntelliMouse & Explorer 5-button
            let z4 = self.buf[3] & 0x0F;
            if (z4 & 0x08) != 0 {
                (z4 as i32) - 16
            } else {
                z4 as i32
            }
        } else {
            0
        };
        Some(Ps2MousePacket {
            dx: raw_x,
            dy: -raw_y, // PS/2 Y+ is up; GOP framebuffer Y+ is down!
            dz: -dz,    // Wheel up -> positive scrollback
            left: (b0 & 0x01) != 0,
            right: (b0 & 0x02) != 0,
            middle: (b0 & 0x04) != 0,
        })
    }
}

/// Non-destructive Ring-0 `i8042` PS/2 Controller driver (`0x60`/`0x64`).
pub struct Ps2Controller {
    pub present: bool,
    pub initial_status: u8,
    pub mode: Ps2Mode,
    pub uefi_conin_present: bool,
    pub kbd_decoder: Ps2ScancodeDecoder,
    pub mouse_decoder: Ps2MouseDecoder,
    pub kbd_events: u64,
    pub mouse_events: u64,
    pending_mouse: Option<Ps2MousePacket>,
}

impl Ps2Controller {
    /// Safe non-destructive probe: checks `inb(0x64) != 0xFF` without draining `0x60` or writing `0x64`.
    pub unsafe fn probe(uefi_conin_present: bool) -> Self {
        let st = unsafe { port_inb(0x64) };
        // 0xFF indicates floating I/O bus (legacy-free motherboard without i8042 silicon)
        let present = st != 0xFF;
        Self {
            present,
            initial_status: st,
            mode: Ps2Mode::Auto,
            uefi_conin_present,
            kbd_decoder: Ps2ScancodeDecoder::new(),
            mouse_decoder: Ps2MouseDecoder::new(false),
            kbd_events: 0,
            mouse_events: 0,
            pending_mouse: None,
        }
    }

    #[inline]
    pub fn is_direct_active(&self) -> bool {
        self.present
            && match self.mode {
                Ps2Mode::Direct => true,
                Ps2Mode::Auto => !self.uefi_conin_present,
                Ps2Mode::Off => false,
            }
    }

    fn wait_ibf_clear() -> bool {
        for _ in 0..20_000u32 {
            let st = unsafe { port_inb(0x64) };
            if st == 0xFF {
                return false;
            }
            if (st & 0x02) == 0 {
                return true;
            }
            core::hint::spin_loop();
        }
        false
    }

    /// Wait specifically for an Aux PS/2 Mouse byte (`AUXB` bit 5 == 1), feeding any interleaved
    /// keyboard make/break scancodes (such as releasing the `Enter` key `0x9C` right after submitting
    /// `/input ps2 init-mouse`) to `kbd_decoder` so Aux ACKs (`0xFA`) are never misread!
    fn wait_aux_obf_read(kbd_decoder: &mut Ps2ScancodeDecoder) -> Option<u8> {
        for _ in 0..80_000u32 {
            let st = unsafe { port_inb(0x64) };
            if st == 0xFF {
                return None;
            }
            if (st & 0x01) != 0 {
                let b = unsafe { port_inb(0x60) };
                if (st & 0xC0) != 0 {
                    continue;
                }
                if (st & 0x20) != 0 {
                    return Some(b);
                }
                let _ = kbd_decoder.feed_scancode(b);
            }
            core::hint::spin_loop();
        }
        None
    }

    fn write_aux_cmd(byte: u8, kbd_decoder: &mut Ps2ScancodeDecoder) -> Option<u8> {
        if !Self::wait_ibf_clear() {
            return None;
        }
        unsafe { port_outb(0x64, 0xD4) };
        if !Self::wait_ibf_clear() {
            return None;
        }
        unsafe { port_outb(0x60, byte) };
        Self::wait_aux_obf_read(kbd_decoder)
    }

    /// Explicitly enable PS/2 Aux Mouse port + Microsoft IntelliMouse 4-byte wheel knock sequence
    /// (`Set Sample Rate 200 -> 100 -> 80`, then `Get Device ID 0xF2` == `0x03`).
    pub unsafe fn init_direct_aux_mouse(&mut self) -> Result<&'static str, &'static str> {
        if !self.present {
            return Err("No i8042 PS/2 controller present on I/O port 0x64 (0xFF floating bus)");
        }
        // Drain up to 16 stale bytes
        for _ in 0..16 {
            let st = unsafe { port_inb(0x64) };
            if st == 0xFF || (st & 0x01) == 0 {
                break;
            }
            let b = unsafe { port_inb(0x60) };
            if (st & 0xE0) == 0 {
                let _ = self.kbd_decoder.feed_scancode(b);
            }
        }
        // Enable Aux PS/2 port (0xA8)
        if !Self::wait_ibf_clear() {
            return Err("i8042 input buffer timeout on 0xA8");
        }
        unsafe { port_outb(0x64, 0xA8) };
        // Set defaults (0xF6) — bail immediately if no Aux PS/2 mouse ACKs!
        if Self::write_aux_cmd(0xF6, &mut self.kbd_decoder) != Some(0xFA) {
            return Err("PS/2 Aux mouse did not ACK 0xF6 (no PS/2 mouse attached)");
        }
        // Microsoft IntelliMouse magic knock: F3 C8 (200), F3 64 (100), F3 50 (80)
        for &rate in &[200u8, 100, 80] {
            let _ = Self::write_aux_cmd(0xF3, &mut self.kbd_decoder);
            let _ = Self::write_aux_cmd(rate, &mut self.kbd_decoder);
        }
        let mut has_wheel = false;
        if Self::write_aux_cmd(0xF2, &mut self.kbd_decoder) == Some(0xFA) {
            if let Some(dev_id) = Self::wait_aux_obf_read(&mut self.kbd_decoder) {
                has_wheel = dev_id == 0x03 || dev_id == 0x04;
            }
        }
        self.mouse_decoder = Ps2MouseDecoder::new(has_wheel);
        // Enable packet streaming (0xF4)
        if Self::write_aux_cmd(0xF4, &mut self.kbd_decoder) != Some(0xFA) {
            return Err("PS/2 Aux mouse did not ACK 0xF4");
        }
        self.mouse_decoder.idx = 0;
        self.mode = Ps2Mode::Direct;
        Ok(if has_wheel {
            "PS/2 IntelliMouse (4-byte + Z-wheel) active"
        } else {
            "PS/2 Standard Mouse (3-byte) active"
        })
    }

    /// Bounded non-blocking poll of `0x64`/`0x60` when `is_direct_active()` is true.
    pub unsafe fn poll_step(&mut self) -> Option<KeyAction> {
        if !self.is_direct_active() {
            return None;
        }
        for _ in 0..16 {
            let st = unsafe { port_inb(0x64) };
            if st == 0xFF {
                self.present = false;
                return None;
            }
            if (st & 0x01) == 0 {
                break;
            }
            let data = unsafe { port_inb(0x60) };
            // Skip parity (0x80) or timeout (0x40) hardware errors
            if (st & 0xC0) != 0 {
                continue;
            }
            if (st & 0x20) != 0 {
                // Bit 5 (AUXB): byte came from PS/2 Aux Mouse port
                if let Some(pkt) = self.mouse_decoder.feed_byte(data) {
                    self.mouse_events += 1;
                    self.pending_mouse = Some(match self.pending_mouse.take() {
                        Some(prev) => Ps2MousePacket {
                            dx: prev.dx.saturating_add(pkt.dx),
                            dy: prev.dy.saturating_add(pkt.dy),
                            dz: prev.dz.saturating_add(pkt.dz),
                            left: pkt.left || prev.left,
                            right: pkt.right || prev.right,
                            middle: pkt.middle || prev.middle,
                        },
                        None => pkt,
                    });
                }
            } else if let Some(act) = self.kbd_decoder.feed_scancode(data) {
                self.kbd_events += 1;
                return Some(act);
            }
        }
        None
    }

    pub fn take_mouse_packet(&mut self) -> Option<Ps2MousePacket> {
        self.pending_mouse.take()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. UNIFIED KEYBOARD + SERIAL VT100 + PS/2 & INTERACTIVE LINE EDITOR
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SerialRxMode {
    Auto,
    On,
    Off,
}

impl SerialRxMode {
    pub fn name(self) -> &'static str {
        match self {
            SerialRxMode::Auto => "auto",
            SerialRxMode::On => "on",
            SerialRxMode::Off => "off",
        }
    }
}

pub struct BareKeyboard {
    bs: *mut BootServices,
    con_in: *mut SimpleTextInputProtocol,
    con_in_ex_handle: Handle,
    con_in_ex_on_conin: bool,
    pub has_input_ex: bool,
    pub uefi_serial_io_present: bool,
    pub serial_mode: SerialRxMode,
    pub vt100: Vt100Parser,
    high_surrogate: Option<u16>,
    pub last_shift_state: u32,
    pub last_toggle_state: u8,
    pub last_source: InputSource,
    pub total_keys: u64,
}

impl BareKeyboard {
    pub unsafe fn probe(st: *mut SystemTable) -> Self {
        let mut kbd = Self {
            bs: core::ptr::null_mut(),
            con_in: core::ptr::null_mut(),
            con_in_ex_handle: core::ptr::null_mut(),
            con_in_ex_on_conin: false,
            has_input_ex: false,
            uefi_serial_io_present: false,
            serial_mode: SerialRxMode::Auto,
            vt100: Vt100Parser::new(),
            high_surrogate: None,
            last_shift_state: 0,
            last_toggle_state: 0,
            last_source: InputSource::UefiSimpleInput,
            total_keys: 0,
        };
        unsafe { kbd.rescan(st) };
        kbd
    }

    /// Re-discover `SimpleTextInputEx` & `SimpleTextInput` handles safely (called at boot and after `/usb rescan`).
    pub unsafe fn rescan(&mut self, st: *mut SystemTable) {
        self.con_in = core::ptr::null_mut();
        self.con_in_ex_handle = core::ptr::null_mut();
        self.con_in_ex_on_conin = false;
        self.has_input_ex = false;
        self.uefi_serial_io_present = false;

        if st.is_null() {
            return;
        }
        self.con_in = unsafe { (*st).con_in };
        let bs = unsafe { (*st).boot_services };
        self.bs = bs;
        let cin_handle = unsafe { (*st).console_in_handle };
        if bs.is_null() {
            return;
        }

        // 1. Prefer SimpleTextInputEx on SystemTable.console_in_handle (ConSplitter multiplexes all keyboards!)
        let mut ex_ptr: *mut c_void = core::ptr::null_mut();
        if !cin_handle.is_null()
            && !is_err(unsafe {
                ((*bs).handle_protocol)(
                    cin_handle,
                    &GUID_SIMPLE_TEXT_INPUT_EX_PROTOCOL,
                    &mut ex_ptr,
                )
            })
            && !ex_ptr.is_null()
        {
            self.con_in_ex_handle = cin_handle;
            self.con_in_ex_on_conin = true;
            self.has_input_ex = true;
        } else {
            // Fallback: locate a physical SimpleTextInputEx handle (validated via handle_protocol on every poll!)
            let mut count = 0usize;
            let mut handles: *mut Handle = core::ptr::null_mut();
            let lst = unsafe {
                ((*bs).locate_handle_buffer)(
                    LOCATE_BY_PROTOCOL,
                    &GUID_SIMPLE_TEXT_INPUT_EX_PROTOCOL,
                    core::ptr::null(),
                    &mut count,
                    &mut handles,
                )
            };
            if !is_err(lst) && !handles.is_null() {
                for i in 0..count {
                    let h = unsafe { *handles.add(i) };
                    let mut p: *mut c_void = core::ptr::null_mut();
                    if !is_err(unsafe {
                        ((*bs).handle_protocol)(h, &GUID_SIMPLE_TEXT_INPUT_EX_PROTOCOL, &mut p)
                    }) && !p.is_null()
                    {
                        self.con_in_ex_handle = h;
                        self.con_in_ex_on_conin = h == cin_handle;
                        self.has_input_ex = true;
                        break;
                    }
                }
            }
            if !handles.is_null() {
                let _ = unsafe { ((*bs).free_pool)(handles as *mut u8) };
            }
        }

        // 2. Check if UEFI firmware has SerialIo installed (so TerminalDxe already bridges UART -> ConIn)
        let mut sio_ptr: *mut c_void = core::ptr::null_mut();
        if !is_err(unsafe {
            ((*bs).locate_protocol)(&GUID_SERIAL_IO_PROTOCOL, core::ptr::null(), &mut sio_ptr)
        }) && !sio_ptr.is_null()
        {
            self.uefi_serial_io_present = true;
        }

        if self.total_keys == 0 {
            self.last_source = if self.has_input_ex {
                InputSource::UefiInputEx
            } else {
                InputSource::UefiSimpleInput
            };
        }
    }

    /// Validate `con_in_ex_handle` via `handle_protocol` so live USB keyboard unplug NEVER dereferences freed pool memory!
    unsafe fn resolve_input_ex(&mut self) -> Option<*mut SimpleTextInputExProtocol> {
        if self.bs.is_null() || self.con_in_ex_handle.is_null() {
            return None;
        }
        let mut iface: *mut c_void = core::ptr::null_mut();
        if is_err(unsafe {
            ((*self.bs).handle_protocol)(
                self.con_in_ex_handle,
                &GUID_SIMPLE_TEXT_INPUT_EX_PROTOCOL,
                &mut iface,
            )
        }) || iface.is_null()
        {
            self.con_in_ex_handle = core::ptr::null_mut();
            self.con_in_ex_on_conin = false;
            self.has_input_ex = false;
            return None;
        }
        Some(iface as *mut SimpleTextInputExProtocol)
    }

    /// Return up to 2 deduplicated UEFI `Event` handles (`wait_for_key_ex` + `wait_for_key`) for blocking `WaitForEvent`.
    pub unsafe fn wait_events(&mut self) -> ([crate::efi::Event; 2], usize) {
        let mut evs: [crate::efi::Event; 2] = [core::ptr::null_mut(); 2];
        let mut n = 0usize;
        if let Some(ex) = unsafe { self.resolve_input_ex() } {
            let ev_ex = unsafe { (*ex).wait_for_key_ex };
            if !ev_ex.is_null() {
                evs[n] = ev_ex;
                n += 1;
            }
        }
        if !self.con_in.is_null() {
            let ev = unsafe { (*self.con_in).wait_for_key };
            if !ev.is_null() && (n == 0 || evs[0] != ev) {
                evs[n] = ev;
                n += 1;
            }
        }
        (evs, n)
    }

    #[inline]
    pub fn has_uefi_conin(&self) -> bool {
        self.has_input_ex || !self.con_in.is_null()
    }

    #[inline]
    pub fn is_direct_serial_active(&self) -> bool {
        serial_is_ready()
            && match self.serial_mode {
                SerialRxMode::On => true,
                SerialRxMode::Auto => !self.uefi_serial_io_present || !self.has_uefi_conin(),
                SerialRxMode::Off => false,
            }
    }

    /// Set CapsLock / NumLock / ScrollLock keyboard LEDs via `EFI_SIMPLE_TEXT_INPUT_EX_PROTOCOL`.
    pub unsafe fn set_leds(&mut self, caps: bool, num: bool, scroll: bool) -> bool {
        let Some(ex) = (unsafe { self.resolve_input_ex() }) else {
            return false;
        };
        let mut state: u8 = EFI_TOGGLE_STATE_VALID;
        if scroll {
            state |= EFI_SCROLL_LOCK_ACTIVE;
        }
        if num {
            state |= EFI_NUM_LOCK_ACTIVE;
        }
        if caps {
            state |= EFI_CAPS_LOCK_ACTIVE;
        }
        let ok = !is_err(unsafe { ((*ex).set_state)(ex, &state) });
        if ok {
            self.last_toggle_state = state;
        }
        ok
    }

    /// Non-blocking unified key poll across UEFI InputEx -> UEFI SimpleTextInput -> COM1 VT100 -> PS/2 i8042.
    pub unsafe fn poll(&mut self, ps2: &mut Ps2Controller) -> Option<KeyAction> {
        // 1. Primary: EFI_SIMPLE_TEXT_INPUT_EX_PROTOCOL (handle-validated against live USB unplug!)
        if let Some(ex) = unsafe { self.resolve_input_ex() } {
            for _ in 0..4 {
                let mut kd = EfiKeyData::default();
                let st = unsafe { ((*ex).read_key_stroke_ex)(ex, &mut kd) };
                if is_err(st) {
                    break;
                }
                self.last_shift_state = kd.key_state.key_shift_state;
                self.last_toggle_state = kd.key_state.key_toggle_state;
                if let Some(act) =
                    decode_uefi_key(kd.key, kd.key_state.key_shift_state, &mut self.high_surrogate)
                {
                    self.last_source = InputSource::UefiInputEx;
                    self.total_keys += 1;
                    return Some(act);
                }
                if (kd.key_state.key_toggle_state & EFI_KEY_STATE_EXPOSED) == 0 {
                    break;
                }
            }
        }

        // 2. Secondary: Legacy EFI_SIMPLE_TEXT_INPUT_PROTOCOL
        // Always polled if InputEx is unavailable OR if InputEx was bound to a non-ConIn handle!
        if (!self.has_input_ex || !self.con_in_ex_on_conin) && !self.con_in.is_null() {
            let mut key = InputKey {
                scan_code: 0,
                unicode_char: 0,
            };
            if !is_err(unsafe { ((*self.con_in).read_key_stroke)(self.con_in, &mut key) }) {
                if let Some(act) = decode_uefi_key(key, 0, &mut self.high_surrogate) {
                    self.last_source = InputSource::UefiSimpleInput;
                    self.total_keys += 1;
                    return Some(act);
                }
            }
        }

        // 3. Tertiary: Direct Ring-0 COM1 UART (0x3F8) RX + UTF-8/VT100 State Machine
        if self.is_direct_serial_active() {
            let mut got_byte = false;
            for _ in 0..8 {
                if let Some(b) = serial_try_read_byte() {
                    got_byte = true;
                    if let Some(act) = self.vt100.feed_byte(b) {
                        self.last_source = InputSource::SerialVt100;
                        self.total_keys += 1;
                        return Some(act);
                    }
                } else {
                    break;
                }
            }
            if !got_byte {
                if let Some(act) = self.vt100.on_idle_tick() {
                    self.last_source = InputSource::SerialVt100;
                    self.total_keys += 1;
                    return Some(act);
                }
            }
        }

        // 4. Quaternary: Direct Ring-0 PS/2 i8042 Hardware Fallback
        if let Some(act) = unsafe { ps2.poll_step() } {
            self.last_source = InputSource::Ps2Direct;
            self.total_keys += 1;
            return Some(act);
        }

        None
    }

    /// Check if `Esc` or `Ctrl+C` was pressed during streaming token generation across ALL active input backends.
    pub unsafe fn poll_abort(&mut self, ps2: &mut Ps2Controller) -> bool {
        while let Some(act) = unsafe { self.poll(ps2) } {
            if matches!(act, KeyAction::Escape | KeyAction::CtrlC) {
                return true;
            }
        }
        // If a bare `0x1B` ESC just arrived on direct COM1 UART, spin ~1.5 byte frames at 115200 baud
        // so standalone ESC flushes via `on_idle_tick()` immediately without waiting 3 generated tokens!
        if self.is_direct_serial_active() && self.vt100.has_pending_esc() {
            for _ in 0..3 {
                for _ in 0..1_200u32 {
                    let _ = unsafe { port_inb(0x3FD) };
                    core::hint::spin_loop();
                }
                if let Some(act) = unsafe { self.poll(ps2) } {
                    if matches!(act, KeyAction::Escape | KeyAction::CtrlC) {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub fn modifier_summary(&self) -> String {
        let mut parts = Vec::new();
        if (self.last_shift_state & EFI_SHIFT_STATE_VALID) != 0 {
            if (self.last_shift_state & (EFI_LEFT_SHIFT_PRESSED | EFI_RIGHT_SHIFT_PRESSED)) != 0 {
                parts.push("SHIFT");
            }
            if (self.last_shift_state & (EFI_LEFT_CONTROL_PRESSED | EFI_RIGHT_CONTROL_PRESSED)) != 0
            {
                parts.push("CTRL");
            }
            if (self.last_shift_state & (EFI_LEFT_ALT_PRESSED | EFI_RIGHT_ALT_PRESSED)) != 0 {
                parts.push("ALT");
            }
        }
        if (self.last_toggle_state & EFI_TOGGLE_STATE_VALID) != 0 {
            if (self.last_toggle_state & EFI_CAPS_LOCK_ACTIVE) != 0 {
                parts.push("CAPS");
            }
            if (self.last_toggle_state & EFI_NUM_LOCK_ACTIVE) != 0 {
                parts.push("NUM");
            }
            if (self.last_toggle_state & EFI_SCROLL_LOCK_ACTIVE) != 0 {
                parts.push("SCRL");
            }
        }
        if parts.is_empty() {
            String::from("none")
        } else {
            parts.join("+")
        }
    }
}

/// Persistent 64-entry deduplicated command & prompt history with draft preservation.
#[derive(Clone, Debug, Default)]
pub struct CommandHistory {
    entries: Vec<String>,
    max_entries: usize,
}

impl CommandHistory {
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_entries: max_entries.max(8),
        }
    }

    pub fn push(&mut self, line: &str) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.entries.last().map(|s| s.as_str()) == Some(trimmed) {
            return;
        }
        if self.entries.len() >= self.max_entries {
            self.entries.remove(0);
        }
        self.entries.push(String::from(trimmed));
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&self, idx: usize) -> Option<&str> {
        self.entries.get(idx).map(|s| s.as_str())
    }

    pub fn last(&self) -> Option<&str> {
        self.entries.last().map(|s| s.as_str())
    }
}

pub const SLASH_COMPLETIONS: &[&str] = &[
    "/help",
    "/mascot",
    "/sys",
    "/devices",
    "/time",
    "/gpu ",
    "/gpu status",
    "/gpu auto",
    "/gpu vram",
    "/gpu off",
    "/gpu bench",
    "/usb ",
    "/usb status",
    "/usb tree",
    "/usb rescan",
    "/input ",
    "/input status",
    "/input ps2 auto",
    "/input ps2 direct",
    "/input ps2 off",
    "/input ps2 init-mouse",
    "/input serial auto",
    "/input serial on",
    "/input serial off",
    "/input leds ",
    "/gfx ",
    "/gfx modes",
    "/gfx mode ",
    "/gfx theme obsidian",
    "/gfx theme warm",
    "/gfx theme amber",
    "/gfx theme next",
    "/gfx scale 1",
    "/gfx scale 2",
    "/audio ",
    "/audio status",
    "/audio test",
    "/audio mute",
    "/audio unmute",
    "/audio vol ",
    "/config",
    "/save",
    "/reload",
    "/factory-reset",
    "/models",
    "/models rescan",
    "/load ",
    "/kv f32",
    "/kv q8",
    "/temp ",
    "/max ",
    "/smp on",
    "/smp off",
    "/reset",
    "/bench",
    "/ls",
    "/cat ",
    "/write ",
    "/rm ",
    "/eval ",
    "/run ",
    "/agent ",
    "/hotload ",
    "/clear",
    "/reboot",
    "/shutdown",
];

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum EditOutcome {
    /// Nothing visible changed.
    NoChange,
    /// Single char was appended at the very end of the line (fast path: emit just `ch`).
    AppendedEnd(char),
    /// Single char was erased from the very end of the line (fast path: single backspace).
    PoppedEnd,
    /// Inline cursor move or mid-line edit / history / completion changed the line: full prompt line redraw.
    RedrawLine,
    /// Clear entire console screen and redraw prompt + current line (`Ctrl+L`).
    ClearAndRedraw,
    /// Scroll console history (`+N` = scroll up into history, `-N` = scroll down toward live bottom).
    ScrollHistory(isize),
    /// Line submitted (`Enter` or function-key shortcut).
    Submit(String),
}

/// Interactive Unicode Line Editor with cursor movement, history recall, Ctrl shortcuts, and cycling Tab completion.
pub struct LineEditor {
    pub buf: Vec<char>,
    pub cursor: usize,
    hist_idx: Option<usize>,
    draft_line: Vec<char>,
    tab_prefix: Option<String>,
    tab_matches: Vec<String>,
    tab_cycle: usize,
}

impl Default for LineEditor {
    fn default() -> Self {
        Self::new()
    }
}

impl LineEditor {
    pub fn new() -> Self {
        Self {
            buf: Vec::new(),
            cursor: 0,
            hist_idx: None,
            draft_line: Vec::new(),
            tab_prefix: None,
            tab_matches: Vec::new(),
            tab_cycle: 0,
        }
    }

    pub fn clear_reset(&mut self) {
        self.buf.clear();
        self.cursor = 0;
        self.hist_idx = None;
        self.draft_line.clear();
        self.reset_tab();
    }

    fn reset_tab(&mut self) {
        self.tab_prefix = None;
        self.tab_matches.clear();
        self.tab_cycle = 0;
    }

    pub fn as_string(&self) -> String {
        self.buf.iter().collect()
    }

    pub fn set_text(&mut self, s: &str) {
        self.buf = s.chars().collect();
        self.cursor = self.buf.len();
        self.reset_tab();
    }

    pub fn apply(
        &mut self,
        act: KeyAction,
        history: &mut CommandHistory,
        model_count: usize,
        ramfs_files: &[String],
    ) -> EditOutcome {
        if act != KeyAction::Tab {
            self.reset_tab();
        }
        match act {
            KeyAction::Enter => {
                let s = self.as_string();
                history.push(&s);
                self.clear_reset();
                EditOutcome::Submit(s)
            }
            KeyAction::Char(ch) => {
                if self.cursor == self.buf.len() {
                    self.buf.push(ch);
                    self.cursor += 1;
                    EditOutcome::AppendedEnd(ch)
                } else {
                    self.buf.insert(self.cursor, ch);
                    self.cursor += 1;
                    EditOutcome::RedrawLine
                }
            }
            KeyAction::Backspace => {
                if self.cursor == 0 {
                    EditOutcome::NoChange
                } else if self.cursor == self.buf.len() {
                    self.buf.pop();
                    self.cursor -= 1;
                    EditOutcome::PoppedEnd
                } else {
                    self.cursor -= 1;
                    self.buf.remove(self.cursor);
                    EditOutcome::RedrawLine
                }
            }
            KeyAction::Delete => {
                if self.cursor < self.buf.len() {
                    self.buf.remove(self.cursor);
                    EditOutcome::RedrawLine
                } else {
                    EditOutcome::NoChange
                }
            }
            KeyAction::Left => {
                if self.cursor > 0 {
                    self.cursor -= 1;
                    EditOutcome::RedrawLine
                } else {
                    EditOutcome::NoChange
                }
            }
            KeyAction::Right => {
                if self.cursor < self.buf.len() {
                    self.cursor += 1;
                    EditOutcome::RedrawLine
                } else {
                    EditOutcome::NoChange
                }
            }
            KeyAction::Home | KeyAction::CtrlA => {
                if self.cursor != 0 {
                    self.cursor = 0;
                    EditOutcome::RedrawLine
                } else {
                    EditOutcome::NoChange
                }
            }
            KeyAction::End | KeyAction::CtrlE => {
                if self.cursor != self.buf.len() {
                    self.cursor = self.buf.len();
                    EditOutcome::RedrawLine
                } else {
                    EditOutcome::NoChange
                }
            }
            KeyAction::CtrlU => {
                if self.cursor > 0 {
                    self.buf.drain(0..self.cursor);
                    self.cursor = 0;
                    EditOutcome::RedrawLine
                } else {
                    EditOutcome::NoChange
                }
            }
            KeyAction::CtrlK => {
                if self.cursor < self.buf.len() {
                    self.buf.truncate(self.cursor);
                    EditOutcome::RedrawLine
                } else {
                    EditOutcome::NoChange
                }
            }
            KeyAction::CtrlW => {
                if self.cursor == 0 {
                    return EditOutcome::NoChange;
                }
                let end = self.cursor;
                let mut start = end;
                while start > 0 && self.buf[start - 1].is_whitespace() {
                    start -= 1;
                }
                while start > 0 && !self.buf[start - 1].is_whitespace() {
                    start -= 1;
                }
                self.buf.drain(start..end);
                self.cursor = start;
                EditOutcome::RedrawLine
            }
            KeyAction::CtrlL => EditOutcome::ClearAndRedraw,
            KeyAction::CtrlC | KeyAction::Escape => {
                if !self.buf.is_empty() {
                    self.buf.clear();
                    self.cursor = 0;
                    self.hist_idx = None;
                    EditOutcome::RedrawLine
                } else {
                    // If line is empty, Escape also snaps scrollback to live bottom
                    EditOutcome::ScrollHistory(-10_000)
                }
            }
            KeyAction::Up => {
                if history.is_empty() {
                    return EditOutcome::NoChange;
                }
                let next_idx = match self.hist_idx {
                    None => {
                        self.draft_line = self.buf.clone();
                        history.len() - 1
                    }
                    Some(0) => return EditOutcome::NoChange,
                    Some(i) => i - 1,
                };
                self.hist_idx = Some(next_idx);
                if let Some(entry) = history.get(next_idx) {
                    self.buf = entry.chars().collect();
                    self.cursor = self.buf.len();
                }
                EditOutcome::RedrawLine
            }
            KeyAction::Down => {
                let Some(cur) = self.hist_idx else {
                    return EditOutcome::NoChange;
                };
                if cur + 1 < history.len() {
                    let next_idx = cur + 1;
                    self.hist_idx = Some(next_idx);
                    if let Some(entry) = history.get(next_idx) {
                        self.buf = entry.chars().collect();
                        self.cursor = self.buf.len();
                    }
                } else {
                    self.hist_idx = None;
                    self.buf = self.draft_line.clone();
                    self.cursor = self.buf.len();
                }
                EditOutcome::RedrawLine
            }
            KeyAction::PageUp => EditOutcome::ScrollHistory(8),
            KeyAction::PageDown => EditOutcome::ScrollHistory(-8),
            KeyAction::FnKey(n) => {
                let quick = match n {
                    1 => Some("/help"),
                    2 => Some("/sys"),
                    3 => Some("/gpu status"),
                    4 => Some("/usb status"),
                    5 => Some("/usb rescan"),
                    6 => Some("/input status"),
                    _ => None,
                };
                if let Some(cmd) = quick {
                    self.clear_reset();
                    EditOutcome::Submit(String::from(cmd))
                } else {
                    EditOutcome::NoChange
                }
            }
            KeyAction::Tab => {
                if self.complete_tab(model_count, ramfs_files) {
                    EditOutcome::RedrawLine
                } else {
                    EditOutcome::NoChange
                }
            }
        }
    }

    fn complete_tab(&mut self, model_count: usize, ramfs_files: &[String]) -> bool {
        if self.tab_prefix.is_none() {
            let cur_str = self.as_string();
            if !cur_str.starts_with('/') {
                return false;
            }
            let low = cur_str.to_ascii_lowercase();
            let mut cands: Vec<String> = Vec::new();

            if let Some(rest) = low.strip_prefix("/load ") {
                for idx in 0..model_count {
                    let s = format!("/load {}", idx);
                    if s.starts_with(&format!("/load {}", rest.trim())) {
                        cands.push(s);
                    }
                }
            } else if low.starts_with("/cat ") || low.starts_with("/run ") || low.starts_with("/rm ")
            {
                let sp = cur_str.find(' ').unwrap_or(4);
                let verb = &cur_str[..=sp];
                let arg = cur_str[sp + 1..].trim().to_ascii_lowercase();
                for f in ramfs_files {
                    if f.to_ascii_lowercase().starts_with(&arg) {
                        cands.push(format!("{}{}", verb, f));
                    }
                }
            } else {
                for &cmd in SLASH_COMPLETIONS {
                    if cmd.to_ascii_lowercase().starts_with(&low) && cmd != low {
                        cands.push(String::from(cmd));
                    }
                }
                if cands.is_empty() {
                    for &cmd in SLASH_COMPLETIONS {
                        if cmd.to_ascii_lowercase().starts_with(&low) {
                            cands.push(String::from(cmd));
                        }
                    }
                }
            }

            if cands.is_empty() {
                return false;
            }
            self.tab_prefix = Some(cur_str);
            self.tab_matches = cands;
            self.tab_cycle = 0;
        } else if !self.tab_matches.is_empty() {
            self.tab_cycle = (self.tab_cycle + 1) % self.tab_matches.len();
        } else {
            return false;
        }

        let chosen = &self.tab_matches[self.tab_cycle];
        self.buf = chosen.chars().collect();
        self.cursor = self.buf.len();
        true
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 4. MULTI-HANDLE MOUSE, TOUCHPAD & TOUCHSCREEN (`UnifiedPointer`)
// ─────────────────────────────────────────────────────────────────────────────

const MAX_POINTER_HANDLES: usize = 16;

#[derive(Clone, Copy)]
struct SimpleSlot {
    handle: Handle,
    left_down: bool,
    right_down: bool,
}

#[derive(Clone, Copy)]
struct AbsSlot {
    handle: Handle,
    last_raw_x: u64,
    last_raw_y: u64,
    last_buttons: u32,
    left_down: bool,
    right_down: bool,
    has_baseline: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PointerEvent {
    pub x: i32,
    pub y: i32,
    pub dx: i32,
    pub dy: i32,
    pub wheel_dz: i32,
    pub left_click: bool,
    pub right_click: bool,
    pub middle_click: bool,
    pub moved: bool,
}

/// Unified Multi-Handle Relative (`SimplePointer`) + Absolute (`AbsolutePointer` / Touchscreen /
/// `usb-tablet`) + Bare-Metal PS/2 `i8042` Pointer Driver.
/// Validates every `EFI_HANDLE` via `handle_protocol` on each poll so live USB mouse/tablet hot-unplug
/// NEVER dereferences a freed protocol interface pointer!
pub struct UnifiedPointer {
    bs: *mut BootServices,
    simple_slots: [SimpleSlot; MAX_POINTER_HANDLES],
    pub simple_count: usize,
    abs_slots: [AbsSlot; MAX_POINTER_HANDLES],
    pub abs_count: usize,
    ps2_left: bool,
    ps2_right: bool,
    ps2_middle: bool,
    pub x: i32,
    pub y: i32,
    pub max_x: i32,
    pub max_y: i32,
    pub left_down: bool,
    pub right_down: bool,
    pub middle_down: bool,
    pub available: bool,
    pub total_events: u64,
}

impl UnifiedPointer {
    pub fn none() -> Self {
        Self {
            bs: core::ptr::null_mut(),
            simple_slots: [SimpleSlot {
                handle: core::ptr::null_mut(),
                left_down: false,
                right_down: false,
            }; MAX_POINTER_HANDLES],
            simple_count: 0,
            abs_slots: [AbsSlot {
                handle: core::ptr::null_mut(),
                last_raw_x: 0,
                last_raw_y: 0,
                last_buttons: 0,
                left_down: false,
                right_down: false,
                has_baseline: false,
            }; MAX_POINTER_HANDLES],
            abs_count: 0,
            ps2_left: false,
            ps2_right: false,
            ps2_middle: false,
            x: 0,
            y: 0,
            max_x: 799,
            max_y: 599,
            left_down: false,
            right_down: false,
            middle_down: false,
            available: false,
            total_events: 0,
        }
    }

    pub unsafe fn probe(bs: *mut BootServices, width: usize, height: usize) -> Self {
        let mut p = Self::none();
        p.max_x = (width.saturating_sub(1)) as i32;
        p.max_y = (height.saturating_sub(1)) as i32;
        p.x = (width / 2) as i32;
        p.y = (height / 2) as i32;
        unsafe { p.rescan_handles(bs) };
        p
    }

    /// Re-discover all `SimplePointer` and `AbsolutePointer` handles (safe to call after USB hot-plug!).
    pub unsafe fn rescan_handles(&mut self, bs: *mut BootServices) {
        self.bs = bs;
        self.simple_count = 0;
        self.abs_count = 0;
        if bs.is_null() {
            self.available = false;
            return;
        }

        // 1. All EFI_SIMPLE_POINTER_PROTOCOL handles (USB HID Mice, TrackPoints, PS/2 Mice)
        let mut count: usize = 0;
        let mut handles: *mut Handle = core::ptr::null_mut();
        let st1 = unsafe {
            ((*bs).locate_handle_buffer)(
                LOCATE_BY_PROTOCOL,
                &GUID_SIMPLE_POINTER_PROTOCOL,
                core::ptr::null(),
                &mut count,
                &mut handles,
            )
        };
        if !is_err(st1) && !handles.is_null() {
            for i in 0..count {
                if self.simple_count >= MAX_POINTER_HANDLES {
                    break;
                }
                let h = unsafe { *handles.add(i) };
                if h.is_null()
                    || self.simple_slots[..self.simple_count]
                        .iter()
                        .any(|s| s.handle == h)
                {
                    continue;
                }
                let mut iface: *mut c_void = core::ptr::null_mut();
                if !is_err(unsafe {
                    ((*bs).handle_protocol)(h, &GUID_SIMPLE_POINTER_PROTOCOL, &mut iface)
                }) && !iface.is_null()
                {
                    let proto = iface as *mut SimplePointerProtocol;
                    let _ = unsafe { ((*proto).reset)(proto, false) };
                    self.simple_slots[self.simple_count] = SimpleSlot {
                        handle: h,
                        left_down: false,
                        right_down: false,
                    };
                    self.simple_count += 1;
                }
            }
        }
        if !handles.is_null() {
            let _ = unsafe { ((*bs).free_pool)(handles as *mut u8) };
        }

        // 2. All EFI_ABSOLUTE_POINTER_PROTOCOL handles (Touchscreens, usb-tablet, VMware/VBox, Touchpads)
        let mut acount: usize = 0;
        let mut ahandles: *mut Handle = core::ptr::null_mut();
        let st2 = unsafe {
            ((*bs).locate_handle_buffer)(
                LOCATE_BY_PROTOCOL,
                &GUID_ABSOLUTE_POINTER_PROTOCOL,
                core::ptr::null(),
                &mut acount,
                &mut ahandles,
            )
        };
        if !is_err(st2) && !ahandles.is_null() {
            for i in 0..acount {
                if self.abs_count >= MAX_POINTER_HANDLES {
                    break;
                }
                let h = unsafe { *ahandles.add(i) };
                if h.is_null()
                    || self.abs_slots[..self.abs_count]
                        .iter()
                        .any(|s| s.handle == h)
                {
                    continue;
                }
                let mut iface: *mut c_void = core::ptr::null_mut();
                if !is_err(unsafe {
                    ((*bs).handle_protocol)(h, &GUID_ABSOLUTE_POINTER_PROTOCOL, &mut iface)
                }) && !iface.is_null()
                {
                    let proto = iface as *mut AbsolutePointerProtocol;
                    let _ = unsafe { ((*proto).reset)(proto, false) };
                    self.abs_slots[self.abs_count] = AbsSlot {
                        handle: h,
                        last_raw_x: 0,
                        last_raw_y: 0,
                        last_buttons: 0,
                        left_down: false,
                        right_down: false,
                        has_baseline: false,
                    };
                    self.abs_count += 1;
                }
            }
        }
        if !ahandles.is_null() {
            let _ = unsafe { ((*bs).free_pool)(ahandles as *mut u8) };
        }

        self.available = self.simple_count > 0 || self.abs_count > 0;
    }

    pub fn set_bounds(&mut self, width: usize, height: usize) {
        self.max_x = (width.saturating_sub(1)) as i32;
        self.max_y = (height.saturating_sub(1)) as i32;
        self.x = self.x.clamp(0, self.max_x);
        self.y = self.y.clamp(0, self.max_y);
    }

    /// Map 64-bit absolute digitizer coordinate `[min_v .. max_v]` into `[0 .. screen_max]` with 128-bit precision.
    #[inline]
    pub fn scale_abs_coord(cur: u64, min_v: u64, max_v: u64, screen_max: i32) -> i32 {
        if max_v <= min_v || screen_max <= 0 {
            return 0;
        }
        let clamped = cur.clamp(min_v, max_v);
        let span = (max_v - min_v) as u128;
        let num = ((clamped - min_v) as u128).saturating_mul(screen_max as u128);
        ((num + span / 2) / span).min(screen_max as u128) as i32
    }

    /// Proportional 64-bit UEFI `SimplePointer` counts-per-mm axis scaling (~4 px/mm):
    /// Handles both EDK2 `Resolution = 8` and high-res VMware/Hyper-V/VirtIO `Resolution = 65536` without cursor teleports!
    #[inline]
    pub fn scale_rel_axis(mv: i32, res: u64) -> i32 {
        if mv == 0 {
            return 0;
        }
        if res == 0 {
            return mv.saturating_mul(2).clamp(-2048, 2048);
        }
        let px = ((mv as i64) * 4) / (res.max(2) as i64);
        if px == 0 {
            mv.signum()
        } else {
            px.clamp(-2048, 2048) as i32
        }
    }

    #[inline]
    pub fn scale_rel_wheel(mv: i32, res: u64) -> i32 {
        if mv == 0 {
            return 0;
        }
        if res <= 1 {
            return mv.signum();
        }
        let steps = (mv as i64) / (res as i64);
        if steps == 0 {
            mv.signum()
        } else {
            steps.clamp(-32, 32) as i32
        }
    }

    /// Non-blocking unified pointer poll across all `SimplePointer` + `AbsolutePointer` + direct PS/2 mice.
    pub unsafe fn poll(&mut self, ps2: &mut Ps2Controller) -> Option<PointerEvent> {
        let prev_x = self.x;
        let prev_y = self.y;
        let prev_l = self.left_down;
        let prev_r = self.right_down;
        let prev_m = self.middle_down;

        let mut any_sample = false;
        let mut acc_dx: i32 = 0;
        let mut acc_dy: i32 = 0;
        let mut acc_dz: i32 = 0;
        let mut abs_target: Option<(i32, i32)> = None;

        // 1. Poll all EFI_SIMPLE_POINTER_PROTOCOL handles (validated via handle_protocol against hot-unplug!)
        if !self.bs.is_null() {
            for i in 0..self.simple_count {
                let h = self.simple_slots[i].handle;
                if h.is_null() {
                    continue;
                }
                let mut iface: *mut c_void = core::ptr::null_mut();
                if is_err(unsafe {
                    ((*self.bs).handle_protocol)(h, &GUID_SIMPLE_POINTER_PROTOCOL, &mut iface)
                }) || iface.is_null()
                {
                    // Device was hot-unplugged: retire slot safely without UAF!
                    self.simple_slots[i].handle = core::ptr::null_mut();
                    self.simple_slots[i].left_down = false;
                    self.simple_slots[i].right_down = false;
                    continue;
                }
                let proto = iface as *mut SimplePointerProtocol;
                let mut st = SimplePointerState::default();
                if is_err(unsafe { ((*proto).get_state)(proto, &mut st) }) {
                    continue;
                }
                let (dx, dy, dz) = unsafe {
                    if !(*proto).mode.is_null() {
                        let m = &*(*proto).mode;
                        (
                            Self::scale_rel_axis(st.relative_movement_x, m.resolution_x),
                            Self::scale_rel_axis(st.relative_movement_y, m.resolution_y),
                            Self::scale_rel_wheel(st.relative_movement_z, m.resolution_z),
                        )
                    } else {
                        (
                            st.relative_movement_x.saturating_mul(2),
                            st.relative_movement_y.saturating_mul(2),
                            st.relative_movement_z.signum(),
                        )
                    }
                };
                let new_l = st.left_button != 0;
                let new_r = st.right_button != 0;
                let btn_changed =
                    new_l != self.simple_slots[i].left_down || new_r != self.simple_slots[i].right_down;
                self.simple_slots[i].left_down = new_l;
                self.simple_slots[i].right_down = new_r;
                if dx != 0 || dy != 0 || dz != 0 || btn_changed {
                    any_sample = true;
                    acc_dx = acc_dx.saturating_add(dx);
                    acc_dy = acc_dy.saturating_add(dy);
                    acc_dz = acc_dz.saturating_add(dz);
                }
            }

            // 2. Poll all EFI_ABSOLUTE_POINTER_PROTOCOL handles (usb-tablet / touchscreen / touchpad)
            for i in 0..self.abs_count {
                let h = self.abs_slots[i].handle;
                if h.is_null() {
                    continue;
                }
                let mut iface: *mut c_void = core::ptr::null_mut();
                if is_err(unsafe {
                    ((*self.bs).handle_protocol)(h, &GUID_ABSOLUTE_POINTER_PROTOCOL, &mut iface)
                }) || iface.is_null()
                {
                    self.abs_slots[i].handle = core::ptr::null_mut();
                    self.abs_slots[i].left_down = false;
                    self.abs_slots[i].right_down = false;
                    continue;
                }
                let proto = iface as *mut AbsolutePointerProtocol;
                let mut st = AbsolutePointerState::default();
                if is_err(unsafe { ((*proto).get_state)(proto, &mut st) }) {
                    continue;
                }
                let slot = &mut self.abs_slots[i];
                let was_first = !slot.has_baseline;
                let changed = was_first
                    || st.current_x != slot.last_raw_x
                    || st.current_y != slot.last_raw_y
                    || st.active_buttons != slot.last_buttons;
                slot.last_raw_x = st.current_x;
                slot.last_raw_y = st.current_y;
                slot.last_buttons = st.active_buttons;
                slot.has_baseline = true;
                slot.left_down = (st.active_buttons & EFI_ABSP_TOUCH_ACTIVE) != 0;
                slot.right_down = (st.active_buttons & EFI_ABS_ALT_ACTIVE) != 0;
                // Avoid warping cursor from screen center to (0,0) on first idle sample of an untouched digitizer
                if !changed
                    || (was_first
                        && st.active_buttons == 0
                        && st.current_x == 0
                        && st.current_y == 0)
                {
                    continue;
                }
                let mode_ptr = unsafe { (*proto).mode };
                if !mode_ptr.is_null() {
                    let m = unsafe { &*mode_ptr };
                    let sx = Self::scale_abs_coord(
                        st.current_x,
                        m.absolute_min_x,
                        m.absolute_max_x,
                        self.max_x,
                    );
                    let sy = Self::scale_abs_coord(
                        st.current_y,
                        m.absolute_min_y,
                        m.absolute_max_y,
                        self.max_y,
                    );
                    any_sample = true;
                    abs_target = Some((sx, sy));
                }
            }
        }

        // 3. Direct Ring-0 PS/2 Aux Mouse / IntelliMouse fallback packets
        if let Some(pkt) = ps2.take_mouse_packet() {
            any_sample = true;
            acc_dx = acc_dx.saturating_add(pkt.dx);
            acc_dy = acc_dy.saturating_add(pkt.dy);
            acc_dz = acc_dz.saturating_add(pkt.dz);
            self.ps2_left = pkt.left;
            self.ps2_right = pkt.right;
            self.ps2_middle = pkt.middle;
            self.available = true;
        }

        if !any_sample {
            return None;
        }

        if let Some((ax, ay)) = abs_target {
            self.x = ax.clamp(0, self.max_x);
            self.y = ay.clamp(0, self.max_y);
        } else {
            self.x = self.x.saturating_add(acc_dx).clamp(0, self.max_x);
            self.y = self.y.saturating_add(acc_dy).clamp(0, self.max_y);
        }

        // Aggregate buttons as logical OR across all active SimplePointer + AbsolutePointer + PS/2 devices
        // so an idle stub handle never clobbers an active mouse drag or click!
        let mut next_l = self.ps2_left;
        let mut next_r = self.ps2_right;
        let next_m = self.ps2_middle;
        for s in &self.simple_slots[..self.simple_count] {
            if !s.handle.is_null() {
                next_l |= s.left_down;
                next_r |= s.right_down;
            }
        }
        for s in &self.abs_slots[..self.abs_count] {
            if !s.handle.is_null() {
                next_l |= s.left_down;
                next_r |= s.right_down;
            }
        }
        self.left_down = next_l;
        self.right_down = next_r;
        self.middle_down = next_m;

        let l_click = self.left_down && !prev_l;
        let r_click = self.right_down && !prev_r;
        let m_click = self.middle_down && !prev_m;
        let real_dx = self.x - prev_x;
        let real_dy = self.y - prev_y;
        let moved = real_dx != 0 || real_dy != 0;

        if moved || acc_dz != 0 || l_click || r_click || m_click {
            self.total_events += 1;
            Some(PointerEvent {
                x: self.x,
                y: self.y,
                dx: real_dx,
                dy: real_dy,
                wheel_dz: acc_dz,
                left_click: l_click,
                right_click: r_click,
                middle_click: m_click,
                moved,
            })
        } else {
            None
        }
    }

    pub fn summary_badge(&self) -> String {
        if !self.available {
            String::from("None")
        } else {
            format!("Rel={} Abs={}", self.simple_count, self.abs_count)
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 5. USB DEVICE TREE ENUMERATOR & POST-BOOT HOT-PLUG RESCANNER (`UsbManager`)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum UsbDeviceRole {
    HidKeyboard,
    HidMouse,
    HidTabletOrGeneric,
    MassStorage,
    Hub,
    Audio,
    NetworkOrSerial,
    Video,
    Other,
}

impl UsbDeviceRole {
    pub fn tag(self) -> &'static str {
        match self {
            UsbDeviceRole::HidKeyboard => "HID-Keyboard",
            UsbDeviceRole::HidMouse => "HID-Mouse",
            UsbDeviceRole::HidTabletOrGeneric => "HID-Tablet/Input",
            UsbDeviceRole::MassStorage => "USB-MassStorage",
            UsbDeviceRole::Hub => "USB-Hub",
            UsbDeviceRole::Audio => "USB-Audio",
            UsbDeviceRole::NetworkOrSerial => "USB-CDC/Net",
            UsbDeviceRole::Video => "USB-Video",
            UsbDeviceRole::Other => "USB-Device",
        }
    }
}

pub fn classify_usb_role(
    dev_class: u8,
    ifc_class: u8,
    ifc_subclass: u8,
    ifc_protocol: u8,
) -> UsbDeviceRole {
    let c = if ifc_class != 0 { ifc_class } else { dev_class };
    match c {
        0x03 => match (ifc_subclass, ifc_protocol) {
            (0x01, 0x01) => UsbDeviceRole::HidKeyboard,
            (0x01, 0x02) => UsbDeviceRole::HidMouse,
            (_, 0x01) => UsbDeviceRole::HidKeyboard,
            (_, 0x02) => UsbDeviceRole::HidMouse,
            _ => UsbDeviceRole::HidTabletOrGeneric,
        },
        0x08 => UsbDeviceRole::MassStorage,
        0x09 => UsbDeviceRole::Hub,
        0x01 => UsbDeviceRole::Audio,
        0x02 | 0x0A | 0xE0 => UsbDeviceRole::NetworkOrSerial,
        0x0E => UsbDeviceRole::Video,
        _ => UsbDeviceRole::Other,
    }
}

pub fn usb_vendor_from_id(vid: u16) -> &'static str {
    match vid {
        0x046D => "Logitech",
        0x1532 => "Razer",
        0x1B1C => "Corsair",
        0x045E => "Microsoft",
        0x05AC => "Apple",
        0x054C => "Sony",
        0x0781 => "SanDisk",
        0x0951 => "Kingston",
        0x04E8 => "Samsung",
        0x1058 => "WesternDigital",
        0x0930 => "Toshiba/Kioxia",
        0x8564 => "Transcend",
        0x125F => "ADATA",
        0x090C => "SiliconMotion",
        0x13FE => "Phison",
        0x174C => "ASMedia",
        0x2109 => "VIA-Labs",
        0x8086 | 0x8087 => "Intel",
        0x0BDA => "Realtek",
        0x04B4 => "Cypress",
        0x04F2 => "Chicony",
        0x04F3 => "ELAN",
        0x06CB => "Synaptics",
        0x056A => "Wacom",
        0x0627 => "QEMU",
        0x1AF4 | 0x1B36 => "RedHat/QEMU",
        0x1D6B => "USB-RootHub",
        0x46F4 => "QEMU-USB-Storage",
        _ => "USB",
    }
}

pub fn format_bcd_usb(bcd: u16) -> String {
    let maj = (bcd >> 8) & 0xFF;
    let min_hi = (bcd >> 4) & 0x0F;
    let min_lo = bcd & 0x0F;
    if min_lo == 0 {
        format!("{}.{}", maj, min_hi)
    } else {
        format!("{}.{}{}", maj, min_hi, min_lo)
    }
}

#[derive(Clone, Debug)]
pub struct UsbDeviceInfo {
    pub index: usize,
    pub vid: u16,
    pub pid: u16,
    pub bcd_usb: u16,
    pub dev_class: u8,
    pub ifc_num: u8,
    pub ifc_class: u8,
    pub ifc_subclass: u8,
    pub ifc_protocol: u8,
    pub num_endpoints: u8,
    pub role: UsbDeviceRole,
    pub manufacturer: String,
    pub product: String,
}

pub struct UsbManager {
    pub devices: Vec<UsbDeviceInfo>,
    pub rescan_count: u64,
}

impl UsbManager {
    pub unsafe fn discover(bs: *mut BootServices) -> Self {
        let mut mgr = Self {
            devices: Vec::new(),
            rescan_count: 0,
        };
        unsafe { mgr.enumerate(bs) };
        mgr
    }

    unsafe fn read_usb_string(
        bs: *mut BootServices,
        usb: *mut UsbIoProtocol,
        lang_id: u16,
        str_idx: u8,
    ) -> String {
        if bs.is_null() || usb.is_null() || str_idx == 0 {
            return String::new();
        }
        let mut ptr: *mut u16 = core::ptr::null_mut();
        let st = unsafe { ((*usb).usb_get_string_descriptor)(usb, lang_id, str_idx, &mut ptr) };
        if is_err(st) || ptr.is_null() {
            return String::new();
        }
        // Bounded unaligned UTF-16 scan (max 128 code units; safe on packed OEM descriptors) before FreePool
        let mut tmp = Vec::with_capacity(64);
        for i in 0..128usize {
            let c = unsafe { ptr.add(i).read_unaligned() };
            if c == 0 {
                break;
            }
            tmp.push(c);
        }
        let _ = unsafe { ((*bs).free_pool)(ptr as *mut u8) };
        let s = utf16_to_string(&tmp);
        String::from(s.trim())
    }

    pub unsafe fn enumerate(&mut self, bs: *mut BootServices) {
        self.devices.clear();
        if bs.is_null() {
            return;
        }
        let mut count: usize = 0;
        let mut handles: *mut Handle = core::ptr::null_mut();
        let lst = unsafe {
            ((*bs).locate_handle_buffer)(
                LOCATE_BY_PROTOCOL,
                &GUID_USB_IO_PROTOCOL,
                core::ptr::null(),
                &mut count,
                &mut handles,
            )
        };
        if is_err(lst) || handles.is_null() {
            if !handles.is_null() {
                let _ = unsafe { ((*bs).free_pool)(handles as *mut u8) };
            }
            return;
        }

        for i in 0..count {
            let h = unsafe { *handles.add(i) };
            let mut iface: *mut c_void = core::ptr::null_mut();
            if is_err(unsafe { ((*bs).handle_protocol)(h, &GUID_USB_IO_PROTOCOL, &mut iface) })
                || iface.is_null()
            {
                continue;
            }
            let usb = iface as *mut UsbIoProtocol;
            let mut ddesc = UsbDeviceDescriptor::default();
            if is_err(unsafe { ((*usb).usb_get_device_descriptor)(usb, &mut ddesc) }) {
                continue;
            }
            let mut idesc = UsbInterfaceDescriptor::default();
            let _ = unsafe { ((*usb).usb_get_interface_descriptor)(usb, &mut idesc) };

            // Determine preferred USB String Language ID (default 0x0409 US English; do NOT FreePool LangIDTable!)
            let mut lang_id: u16 = 0x0409;
            let mut lang_tbl: *mut u16 = core::ptr::null_mut();
            let mut lang_bytes: u16 = 0;
            if !is_err(unsafe {
                ((*usb).usb_get_supported_languages)(usb, &mut lang_tbl, &mut lang_bytes)
            }) && !lang_tbl.is_null()
                && lang_bytes >= 2
            {
                let count_langs = (lang_bytes as usize) / 2;
                let mut found_en = false;
                for k in 0..count_langs.min(16) {
                    let lid = unsafe { lang_tbl.add(k).read_unaligned() };
                    if lid == 0x0409 {
                        found_en = true;
                        break;
                    }
                }
                if !found_en {
                    let first = unsafe { lang_tbl.read_unaligned() };
                    if first != 0 {
                        lang_id = first;
                    }
                }
            }

            let mut mfg = unsafe { Self::read_usb_string(bs, usb, lang_id, ddesc.str_manufacturer) };
            if mfg.is_empty() {
                mfg = String::from(usb_vendor_from_id(ddesc.id_vendor));
            }
            let prod = unsafe { Self::read_usb_string(bs, usb, lang_id, ddesc.str_product) };
            let role = classify_usb_role(
                ddesc.device_class,
                idesc.interface_class,
                idesc.interface_sub_class,
                idesc.interface_protocol,
            );

            self.devices.push(UsbDeviceInfo {
                index: self.devices.len(),
                vid: ddesc.id_vendor,
                pid: ddesc.id_product,
                bcd_usb: ddesc.bcd_usb,
                dev_class: ddesc.device_class,
                ifc_num: idesc.interface_number,
                ifc_class: idesc.interface_class,
                ifc_subclass: idesc.interface_sub_class,
                ifc_protocol: idesc.interface_protocol,
                num_endpoints: idesc.num_endpoints,
                role,
                manufacturer: mfg,
                product: prod,
            });
        }

        let _ = unsafe { ((*bs).free_pool)(handles as *mut u8) };
    }

    /// Recursively reconnect ALL PCIe USB Host Controllers (`0x0C:0x03`: UHCI/OHCI/EHCI/xHCI/USB4)
    /// via `BootServices::connect_controller`, without touching GOP/GPU handles!
    /// Returns `(usb_controllers_reconnected, prev_usb_devs, new_usb_devs)`.
    pub unsafe fn hotplug_rescan(&mut self, bs: *mut BootServices) -> (usize, usize, usize) {
        let prev_devs = self.devices.len();
        if bs.is_null() {
            return (0, prev_devs, prev_devs);
        }
        let mut reconnected = 0usize;
        let mut count: usize = 0;
        let mut handles: *mut Handle = core::ptr::null_mut();
        let pst = unsafe {
            ((*bs).locate_handle_buffer)(
                LOCATE_BY_PROTOCOL,
                &GUID_PCI_IO_PROTOCOL,
                core::ptr::null(),
                &mut count,
                &mut handles,
            )
        };
        if !is_err(pst) && !handles.is_null() {
            for i in 0..count {
                let h = unsafe { *handles.add(i) };
                let mut iface: *mut c_void = core::ptr::null_mut();
                if is_err(unsafe { ((*bs).handle_protocol)(h, &GUID_PCI_IO_PROTOCOL, &mut iface) })
                    || iface.is_null()
                {
                    continue;
                }
                let pci = iface as *mut PciIoProtocol;
                let mut hdr = [0u32; 3];
                if is_err(unsafe {
                    ((*pci).pci.read)(
                        pci,
                        PCI_IO_WIDTH_UINT32,
                        0,
                        hdr.len(),
                        hdr.as_mut_ptr() as *mut c_void,
                    )
                }) {
                    continue;
                }
                let vid = (hdr[0] & 0xFFFF) as u16;
                if vid == 0xFFFF || vid == 0x0000 {
                    continue;
                }
                let pci_class = ((hdr[2] >> 24) & 0xFF) as u8;
                let pci_sub = ((hdr[2] >> 16) & 0xFF) as u8;
                // Strictly filter to PCIe Serial Bus -> USB Host Controllers (0x0C : 0x03)
                if pci_class == 0x0C && pci_sub == 0x03 {
                    let _ = unsafe {
                        ((*bs).connect_controller)(h, core::ptr::null(), core::ptr::null(), true)
                    };
                    reconnected += 1;
                }
            }
        }
        if !handles.is_null() {
            let _ = unsafe { ((*bs).free_pool)(handles as *mut u8) };
        }

        // Also connect any orphaned UsbIo handles so newly enumerated mass-storage/HID interfaces bind drivers
        let mut ucount: usize = 0;
        let mut uhandles: *mut Handle = core::ptr::null_mut();
        let ust = unsafe {
            ((*bs).locate_handle_buffer)(
                LOCATE_BY_PROTOCOL,
                &GUID_USB_IO_PROTOCOL,
                core::ptr::null(),
                &mut ucount,
                &mut uhandles,
            )
        };
        if !is_err(ust) && !uhandles.is_null() {
            for i in 0..ucount {
                let uh = unsafe { *uhandles.add(i) };
                let _ = unsafe {
                    ((*bs).connect_controller)(uh, core::ptr::null(), core::ptr::null(), true)
                };
            }
        }
        if !uhandles.is_null() {
            let _ = unsafe { ((*bs).free_pool)(uhandles as *mut u8) };
        }

        self.rescan_count += 1;
        unsafe { self.enumerate(bs) };
        (reconnected, prev_devs, self.devices.len())
    }

    pub fn count_role(&self, role: UsbDeviceRole) -> usize {
        self.devices.iter().filter(|d| d.role == role).count()
    }

    pub fn status_report(&self, usb_host_controllers: usize) -> String {
        let mut out = format!(
            "USB Stack: {} PCIe Host Controller(s) | {} USB Interface(s) via EFI_USB_IO_PROTOCOL (rescans={})\n  Summary: Keyboards={} Mice={} Tablets/HID={} MassStorage={} Hubs={} Audio={}",
            usb_host_controllers,
            self.devices.len(),
            self.rescan_count,
            self.count_role(UsbDeviceRole::HidKeyboard),
            self.count_role(UsbDeviceRole::HidMouse),
            self.count_role(UsbDeviceRole::HidTabletOrGeneric),
            self.count_role(UsbDeviceRole::MassStorage),
            self.count_role(UsbDeviceRole::Hub),
            self.count_role(UsbDeviceRole::Audio),
        );
        if self.devices.is_empty() {
            out.push_str("\n  (No USB devices currently attached; plug in USB drive/HID and run /usb rescan)");
        } else {
            for d in &self.devices {
                let name = if d.product.is_empty() {
                    d.manufacturer.clone()
                } else if d.product.starts_with(&d.manufacturer) {
                    d.product.clone()
                } else {
                    format!("{} {}", d.manufacturer, d.product)
                };
                out.push_str(&format!(
                    "\n  [USB #{}] {:04X}:{:04X} USB {} [{}] ifc={} ep={} | {}",
                    d.index,
                    d.vid,
                    d.pid,
                    format_bcd_usb(d.bcd_usb),
                    d.role.tag(),
                    d.ifc_num,
                    d.num_endpoints,
                    name
                ));
            }
        }
        out
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 6. TOP-LEVEL `InputSubsystem` AGGREGATOR
// ─────────────────────────────────────────────────────────────────────────────

pub struct InputSubsystem {
    pub kbd: BareKeyboard,
    pub ps2: Ps2Controller,
    pub usb: UsbManager,
    pub history: CommandHistory,
    pub editor: LineEditor,
}

impl InputSubsystem {
    pub unsafe fn init(st: *mut SystemTable) -> Self {
        let bs = if st.is_null() {
            core::ptr::null_mut()
        } else {
            unsafe { (*st).boot_services }
        };
        let kbd = unsafe { BareKeyboard::probe(st) };
        let ps2 = unsafe { Ps2Controller::probe(kbd.has_uefi_conin()) };
        let usb = unsafe { UsbManager::discover(bs) };
        Self {
            kbd,
            ps2,
            usb,
            history: CommandHistory::new(64),
            editor: LineEditor::new(),
        }
    }

    pub fn status_report(&self, pointer: &UnifiedPointer, usb_host_controllers: usize) -> String {
        format!(
            "Unified Bare-Metal Input & USB/PS2 Status:\n  Keyboard: {} (InputEx={}, ConIn={}, Modifiers={}, Keys={})\n  Serial RX (COM1 0x3F8): mode={} active={} (16550={}, UEFI-SerialIo={})\n  PS/2 i8042 (0x60/0x64): controller={} status=0x{:02X} mode={} direct_active={} (kbd_ev={}, mouse_ev={}, pkt={}B)\n  Pointer / Touch: available={} SimplePointer={} AbsolutePointer={} pos=({}, {}) bounds={}x{} events={}\n  History: {} command(s) | Tab-Completion: {} built-in commands + dynamic models/RAMFS\n{}",
            self.kbd.last_source.label(),
            self.kbd.has_input_ex,
            self.kbd.has_uefi_conin(),
            self.kbd.modifier_summary(),
            self.kbd.total_keys,
            self.kbd.serial_mode.name(),
            self.kbd.is_direct_serial_active(),
            serial_is_ready(),
            self.kbd.uefi_serial_io_present,
            if self.ps2.present { "PRESENT" } else { "ABSENT (legacy-free)" },
            self.ps2.initial_status,
            self.ps2.mode.name(),
            self.ps2.is_direct_active(),
            self.ps2.kbd_events,
            self.ps2.mouse_events,
            self.ps2.mouse_decoder.packet_size,
            pointer.available,
            pointer.simple_count,
            pointer.abs_count,
            pointer.x,
            pointer.y,
            pointer.max_x + 1,
            pointer.max_y + 1,
            pointer.total_events,
            self.history.len(),
            SLASH_COMPLETIONS.len(),
            self.usb.status_report(usb_host_controllers),
        )
    }
}
