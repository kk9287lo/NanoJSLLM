//! Lightweight Zero-Crate Zero-Alloc Ring-0 FSM Grammar Logit Mask (`Ring0ToolGrammar`).
//!
//! Constrains bare-metal `/agent` generation whenever `[TOOL:` is opened so that even
//! 1B-3B quantized models can ONLY emit valid Ring-0 tool names (`sysinfo`, `devices`,
//! `pci`, `gpu`, `usb`, `input`, `audio`, `time`, `bench`, `ls`, `eval <expr>`) and
//! properly close the bracket `]` without syntax corruption, EOS truncation, or heap churn.

#![allow(dead_code)]

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;

pub const RING0_TOOLS: &[&str] = &[
    "sysinfo",
    "devices",
    "pci",
    "gpu",
    "usb",
    "input",
    "audio",
    "time",
    "bench",
    "ls",
    "eval",
];

#[derive(Clone, Debug)]
pub struct Ring0ToolGrammar {
    /// Pre-decoded UTF-8 strings per vocabulary token ID.
    vocab_pieces: Vec<String>,
    /// Tokens forbidden inside `[TOOL:...]` (EOS, control/special tokens, invalid UTF-8 bytes).
    forbidden: Vec<bool>,
}

impl Ring0ToolGrammar {
    pub fn from_vocab<F>(vocab_size: usize, decode_fn: F) -> Self
    where
        F: FnMut(u32) -> Vec<u8>,
    {
        Self::from_vocab_checked(vocab_size, decode_fn, |_| false)
    }

    pub fn from_vocab_checked<F, E>(vocab_size: usize, mut decode_fn: F, mut is_eos_fn: E) -> Self
    where
        F: FnMut(u32) -> Vec<u8>,
        E: FnMut(u32) -> bool,
    {
        let mut vocab_pieces = Vec::with_capacity(vocab_size);
        let mut forbidden = Vec::with_capacity(vocab_size);
        for id in 0..vocab_size {
            let bytes = decode_fn(id as u32);
            let eos = is_eos_fn(id as u32);
            match core::str::from_utf8(&bytes) {
                Ok(s) if !s.is_empty() && !eos => {
                    vocab_pieces.push(String::from(s));
                    forbidden.push(false);
                }
                _ => {
                    vocab_pieces.push(String::new());
                    forbidden.push(true);
                }
            }
        }
        Self { vocab_pieces, forbidden }
    }

    /// Check if `generated` currently has an unclosed `[TOOL:` prefix and return the partial
    /// suffix after `[TOOL:`.
    pub fn active_tool_tail(generated: &str) -> Option<&str> {
        let idx = generated.rfind("[TOOL:")?;
        let tail = &generated[idx + 6..];
        if tail.contains(']') {
            return None;
        }
        Some(tail)
    }

    /// Zero-allocation stack-buffered check whether appending `piece` to an active `[TOOL:<tail>`
    /// keeps the tool invocation syntactically valid.
    pub fn piece_allowed(tail: &str, piece: &str) -> bool {
        if piece.is_empty() {
            return false;
        }
        // Stack buffer avoids ~300K heap allocs/token on 152K-vocab models!
        const MAX_BUF: usize = 256;
        let pre_close = match piece.find(']') {
            Some(ci) => &piece[..=ci],
            None => piece,
        };
        let total_len = tail.len().saturating_add(pre_close.len());
        if total_len > MAX_BUF {
            return false;
        }
        // Reject newlines/control chars/nested `[` strictly BEFORE `]` (allows `"]\n"` closing tokens!)
        let check_part = pre_close.strip_suffix(']').unwrap_or(pre_close);
        for &b in check_part.as_bytes() {
            if b < 0x20 || b > 0x7E || b == b'[' {
                return false;
            }
        }

        let mut buf = [0u8; MAX_BUF];
        buf[..tail.len()].copy_from_slice(tail.as_bytes());
        buf[tail.len()..total_len].copy_from_slice(pre_close.as_bytes());
        let Ok(combined) = core::str::from_utf8(&buf[..total_len]) else {
            return false;
        };

        let is_valid_eval_arg = |arg: &str| -> bool {
            arg.as_bytes().iter().all(|&b| {
                b.is_ascii_alphanumeric()
                    || matches!(
                        b,
                        b'_' | b' ' | b'+' | b'-' | b'*' | b'/' | b'%' | b'(' | b')' | b'{' | b'}' | b'=' | b';' | b','
                    )
            })
        };

        // If `]` closes the tag, verify the inside is a complete valid tool invocation
        if let Some(inside_raw) = combined.strip_suffix(']') {
            let inside = inside_raw.trim();
            if inside.is_empty() {
                return false;
            }
            if let Some((name, arg)) = inside.split_once(' ') {
                // `eval` requires a non-empty valid NanoScript expression
                return name == "eval" && !arg.trim().is_empty() && is_valid_eval_arg(arg);
            }
            // Disallow bare `[TOOL:eval]` with no expression
            if inside == "eval" {
                return false;
            }
            return RING0_TOOLS.iter().any(|&t| t == inside);
        }

        // Still inside `[TOOL:<combined>` (no `]` yet)
        if let Some((name, arg)) = combined.split_once(' ') {
            return name == "eval" && combined.len() <= 160 && is_valid_eval_arg(arg);
        }

        RING0_TOOLS.iter().any(|&t| t.starts_with(combined))
    }

    /// Apply zero-alloc FSM logit mask in-place whenever `generated` is inside an unclosed `[TOOL:...` tag.
    /// Masks any trailing logits past `vocab_pieces.len()` as well, and falls back untouched if 0 tokens match.
    pub fn apply_mask(&self, logits: &mut [f32], generated: &str) -> bool {
        let Some(tail) = Self::active_tool_tail(generated) else {
            return false;
        };
        let n = logits.len().min(self.vocab_pieces.len());
        let mut any_allowed = false;
        for i in 0..n {
            if !self.forbidden[i] && Self::piece_allowed(tail, &self.vocab_pieces[i]) {
                any_allowed = true;
                break;
            }
        }
        if !any_allowed {
            return false;
        }
        for i in 0..n {
            if self.forbidden[i] || !Self::piece_allowed(tail, &self.vocab_pieces[i]) {
                logits[i] = f32::NEG_INFINITY;
            }
        }
        for v in logits.iter_mut().skip(n) {
            *v = f32::NEG_INFINITY;
        }
        true
    }
}
