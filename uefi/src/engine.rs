//! Full `#![no_std]` Architecture-Agnostic Bare-Metal GGUF v2/v3 & PHOTON v1 Inference Engine.
//! Runs directly on UEFI Ring-0 physical RAM (zero OS, zero libc, zero external crates).
//! Supports Dense & Sparse MoE, 17 native GGUF dtypes, AVX2+FMA+F16C + SMP multi-core matvec,
//! LayerNorm/RMSNorm, Parallel Attn+FFN, Dual FFN, QK/V-Norm, NoPE, SWA, tied K=V, all linear biases,
//! F32/Q8 KV cache with FlashAttention-2, and SentencePiece/GPT-2 BPE + special-token tokenizer.

#![allow(dead_code)]

extern crate alloc;

use crate::gpu_bare::BareGpuManager;
use crate::hw::MpPool;
use crate::math::{
    Philox4x32, abs_f32, exp_f32, gelu_tanh_f32, pow_f64, quick_gelu_f32, relu2_f32, round_f32,
    silu_f32, sincos_f64, sqrt_f32, tanh_f32,
};
use crate::simd_bare::{
    PreparedAct, axpy_alpha_f32_fast, axpy_alpha_i8_fast, dequant_row, dot_f32_fast,
    dot_f32_i8_fast, dtype_layout, matmul_batch_bare, matvec_bare, row_bytes,
};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ActKind {
    Silu,
    Gelu,
    Relu2,
    QuickGelu,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum KvQuant {
    F32,
    Q8,
}

#[derive(Clone, Copy, Debug)]
pub struct TensorRef {
    pub offset: usize,
    pub nbytes: usize,
    pub dtype: u32,
    pub rows: usize,
    pub cols: usize,
    pub depth: usize, // >1 for 3D stacked MoE expert tensors [cols, rows, experts]
}

#[derive(Clone, Debug)]
enum MetaVal {
    Uint(u64),
    Int(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    StrArr(Vec<String>),
    F32Arr(Vec<f32>),
    U32Arr(Vec<u32>),
}

impl MetaVal {
    fn as_usize(&self) -> Option<usize> {
        match *self {
            MetaVal::Uint(v) => Some(v as usize),
            MetaVal::Int(v) if v >= 0 => Some(v as usize),
            MetaVal::F32(v) if v >= 0.0 => Some(v as usize),
            MetaVal::F64(v) if v >= 0.0 => Some(v as usize),
            _ => None,
        }
    }
    fn as_f32(&self) -> Option<f32> {
        match *self {
            MetaVal::F32(v) => Some(v),
            MetaVal::F64(v) => Some(v as f32),
            MetaVal::Uint(v) => Some(v as f32),
            MetaVal::Int(v) => Some(v as f32),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match *self {
            MetaVal::F64(v) => Some(v),
            MetaVal::F32(v) => Some(v as f64),
            MetaVal::Uint(v) => Some(v as f64),
            MetaVal::Int(v) => Some(v as f64),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            MetaVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8], pos: usize) -> Self {
        Self { buf, pos }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or_else(|| String::from("GGUF offset overflow"))?;
        if end > self.buf.len() {
            return Err(String::from("Unexpected EOF in GGUF"));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(self.u32()? as i32)
    }
    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn string(&mut self) -> Result<String, String> {
        let len = self.u64()? as usize;
        if len > 16 * 1024 * 1024 {
            return Err(String::from("GGUF string too large"));
        }
        let bytes = self.take(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
    fn skip_val(&mut self, ty: u32, depth: usize) -> Result<(), String> {
        if depth > 6 {
            return Err(String::from("GGUF nested array too deep"));
        }
        match ty {
            0 | 1 | 7 => {
                self.take(1)?;
            }
            2 | 3 => {
                self.take(2)?;
            }
            4 | 5 | 6 => {
                self.take(4)?;
            }
            10 | 11 | 12 => {
                self.take(8)?;
            }
            8 => {
                let len = self.u64()? as usize;
                self.take(len)?;
            }
            9 => {
                let ety = self.u32()?;
                let len = self.u64()? as usize;
                let fixed = match ety {
                    0 | 1 | 7 => Some(1usize),
                    2 | 3 => Some(2),
                    4 | 5 | 6 => Some(4),
                    10 | 11 | 12 => Some(8),
                    _ => None,
                };
                if let Some(sz) = fixed {
                    let bytes = len.checked_mul(sz).ok_or_else(|| String::from("Array overflow"))?;
                    self.take(bytes)?;
                } else {
                    for _ in 0..len {
                        self.skip_val(ety, depth + 1)?;
                    }
                }
            }
            _ => return Err(format!("Unknown GGUF metadata type {}", ty)),
        }
        Ok(())
    }
    fn read_val(&mut self, ty: u32, key: &str) -> Result<Option<MetaVal>, String> {
        match ty {
            0 => Ok(Some(MetaVal::Uint(self.u8()? as u64))),
            1 => Ok(Some(MetaVal::Int((self.u8()? as i8) as i64))),
            2 => Ok(Some(MetaVal::Uint(self.u16()? as u64))),
            3 => Ok(Some(MetaVal::Int((self.u16()? as i16) as i64))),
            4 => Ok(Some(MetaVal::Uint(self.u32()? as u64))),
            5 => Ok(Some(MetaVal::Int(self.i32()? as i64))),
            6 => Ok(Some(MetaVal::F32(self.f32()?))),
            7 => Ok(Some(MetaVal::Bool(self.u8()? != 0))),
            8 => Ok(Some(MetaVal::Str(self.string()?))),
            10 => Ok(Some(MetaVal::Uint(self.u64()?))),
            11 => Ok(Some(MetaVal::Int(self.u64()? as i64))),
            12 => Ok(Some(MetaVal::F64(self.f64()?))),
            9 => {
                let ety = self.u32()?;
                let len = self.u64()? as usize;
                if len > 4_194_304 {
                    return Err(String::from("GGUF array length exceeds limit"));
                }
                let rem = self.buf.len().saturating_sub(self.pos);
                if (key == "tokenizer.ggml.tokens"
                    || key == "tokenizer.ggml.merges"
                    || key == "tokenizer.ggml.specials")
                    && ety == 8
                {
                    let mut v = Vec::with_capacity(len.min(rem / 8));
                    for _ in 0..len {
                        v.push(self.string()?);
                    }
                    Ok(Some(MetaVal::StrArr(v)))
                } else if key == "tokenizer.ggml.scores" && ety == 6 {
                    let mut v = Vec::with_capacity(len.min(rem / 4));
                    for _ in 0..len {
                        v.push(self.f32()?);
                    }
                    Ok(Some(MetaVal::F32Arr(v)))
                } else if (key == "tokenizer.ggml.token_type"
                    || key == "tokenizer.ggml.merges"
                    || key.ends_with(".rope.dimension_count")
                    || key.ends_with(".rope.dimension_count_swa")
                    || key.ends_with(".attention.key_length")
                    || key.ends_with(".attention.value_length")
                    || key.ends_with(".attention.head_count_kv")
                    || key.ends_with(".attention.head_count")
                    || key.ends_with(".attention.sliding_window_pattern"))
                    && matches!(ety, 0 | 1 | 2 | 3 | 4 | 5 | 7 | 10 | 11)
                {
                    let min_sz = match ety {
                        0 | 1 | 7 => 1,
                        2 | 3 => 2,
                        10 | 11 => 8,
                        _ => 4,
                    };
                    let mut v = Vec::with_capacity(len.min(rem / min_sz));
                    for _ in 0..len {
                        let val = match ety {
                            0 | 7 => self.u8()? as u32,
                            1 => (self.u8()? as i8).max(0) as u32,
                            2 => self.u16()? as u32,
                            3 => (self.u16()? as i16).max(0) as u32,
                            5 => self.i32()?.max(0) as u32,
                            10 => self.u64()? as u32,
                            11 => (self.u64()? as i64).max(0) as u32,
                            _ => self.u32()?,
                        };
                        v.push(val);
                    }
                    Ok(Some(MetaVal::U32Arr(v)))
                } else {
                    for _ in 0..len {
                        self.skip_val(ety, 1)?;
                    }
                    Ok(None)
                }
            }
            _ => {
                self.skip_val(ty, 0)?;
                Ok(None)
            }
        }
    }
}

/// Locate embedded GGUF payload inside a PHOTON v1 container (`PHOTON1\n`), or offset 0 for raw GGUF.
fn detect_gguf_base(data: &[u8]) -> Result<usize, String> {
    if data.len() < 24 {
        return Err(String::from("File too small for GGUF/PHOTON"));
    }
    if &data[0..4] == b"GGUF" {
        return Ok(0);
    }
    if data.starts_with(b"PHOTON1\n") {
        // Scan first 64 KB for embedded GGUF magic
        let lim = data.len().min(65536);
        for i in 8..lim.saturating_sub(4) {
            if &data[i..i + 4] == b"GGUF" {
                return Ok(i);
            }
        }
        return Err(String::from("PHOTON1 container has no embedded GGUF"));
    }
    Err(String::from("Not a valid GGUF v2/v3 or PHOTON v1 file"))
}

// ── `#![no_std]` Tokenizer ──

pub struct BareTokenizer {
    pub tokens: Vec<String>,
    pub scores: Vec<f32>,
    pub token_to_id: BTreeMap<String, u32>,
    pub merges: BTreeMap<(String, String), u32>,
    pub special_tokens: Vec<(String, u32)>,
    pub compact_nb: usize,
    pub compact_bytes: Vec<Vec<u8>>,
    pub compact_rank: BTreeMap<u64, u32>,
    pub bos_id: u32,
    pub eos_id: u32,
    pub extra_eos: Vec<u32>,
    pub is_gpt2_bpe: bool,
    pub tok_pre: String,
    pub ignore_merges: bool,
    pub is_gpt4o_pre: bool,
    pub num3_mode: bool,
    pub byte_fallback_ids: [Option<u32>; 256],
    pub add_bos: bool,
    pub add_space_prefix: bool,
    pub chat_template: String,
    pub arch: String,
    byte_to_unicode: [char; 256],
    unicode_to_byte: BTreeMap<char, u8>,
}

/// O(1) reverse lookup from GPT-2 byte-level BPE Unicode char back to raw byte `0x00..=0xFF`.
pub fn gpt2_char_to_byte(ch: char) -> Option<u8> {
    let u = ch as u32;
    if (0x21..=0x7E).contains(&u) || (0xA1..=0xAC).contains(&u) || (0xAE..=0xFF).contains(&u) {
        Some(u as u8)
    } else if (256..256 + 33).contains(&u) {
        Some((u - 256) as u8)
    } else if (256 + 33..256 + 67).contains(&u) {
        Some((u - 256 - 33 + 0x7F) as u8)
    } else if u == 256 + 67 {
        Some(0xAD)
    } else {
        None
    }
}

#[inline]
fn is_unicode_mark(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0711
            | 0x0730..=0x074A
            | 0x07A6..=0x07B0
            | 0x07EB..=0x07F3
            | 0x0816..=0x082D
            | 0x0859..=0x085B
            | 0x08D3..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x0981..=0x0983
            | 0x09BC..=0x09CD
            | 0x09D7
            | 0x09E2..=0x09E3
            | 0x0A01..=0x0A83
            | 0x0ABC..=0x0ACD
            | 0x0AE2..=0x0AE3
            | 0x0B01..=0x0B57
            | 0x0B62..=0x0B63
            | 0x0B82..=0x0BD7
            | 0x0C00..=0x0C63
            | 0x0C81..=0x0CE3
            | 0x0D00..=0x0DF3
            | 0x0E31
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            | 0x0EB1
            | 0x0EB4..=0x0ECD
            | 0x0F18..=0x0F19
            | 0x0F35..=0x0F39
            | 0x0F3E..=0x0F3F
            | 0x0F71..=0x0FBC
            | 0x0FC6
            | 0x102B..=0x103E
            | 0x1056..=0x109D
            | 0x1712..=0x17D3
            | 0x17DD
            | 0x180B..=0x180F
            | 0x1885..=0x1886
            | 0x18A9
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0x302A..=0x302F
            | 0x3099..=0x309A
            | 0xA66F..=0xA67D
            | 0xA69E..=0xA69F
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
    )
}

#[inline]
fn is_bpe_nl(c: char) -> bool {
    c == '\r' || c == '\n'
}

#[inline]
fn is_bpe_num(c: char) -> bool {
    c.is_numeric()
}

#[inline]
fn is_bpe_letter(c: char) -> bool {
    !c.is_numeric() && (c.is_alphabetic() || is_unicode_mark(c))
}

#[inline]
fn match_contraction_chars(chars: &[(usize, char)], idx: usize) -> Option<usize> {
    if idx + 1 >= chars.len() || chars[idx].1 != '\'' {
        return None;
    }
    let c1 = chars[idx + 1].1.to_ascii_lowercase();
    if idx + 2 < chars.len() {
        let c2 = chars[idx + 2].1.to_ascii_lowercase();
        if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
            return Some(3);
        }
    }
    if matches!(c1, 's' | 't' | 'm' | 'd') {
        return Some(2);
    }
    None
}

/// `#![no_std]` GPT-4o / Llama-4 / JoyAI / Llama-3 / Qwen2 / GPT-2 BPE pre-tokenizer.
fn pretokenize_bpe<'a>(
    text: &'a str,
    is_gpt4o_pre: bool,
    num3_mode: bool,
    allow_space_num: bool,
) -> Vec<&'a str> {
    if text.is_empty() {
        return Vec::new();
    }
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let byte_at = |idx: usize| -> usize {
        if idx < n { chars[idx].0 } else { text.len() }
    };
    let is_punct = |c: char| !c.is_whitespace() && !is_bpe_letter(c) && !is_bpe_num(c);

    let mut out: Vec<&'a str> = Vec::new();
    let mut i = 0usize;
    while i < n {
        let (b_i, c0) = chars[i];
        if is_gpt4o_pre {
            // 1. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)? (with o200k camelCase split)
            let w_start = if is_bpe_letter(c0) {
                Some(i)
            } else if !is_bpe_nl(c0)
                && !is_bpe_letter(c0)
                && !is_bpe_num(c0)
                && i + 1 < n
                && is_bpe_letter(chars[i + 1].1)
            {
                Some(i + 1)
            } else {
                None
            };
            if let Some(ws) = w_start {
                let mut j = ws;
                while j < n && is_bpe_letter(chars[j].1) && chars[j].1.is_uppercase() {
                    j += 1;
                }
                let lower_start = j;
                while j < n && is_bpe_letter(chars[j].1) && !chars[j].1.is_uppercase() {
                    j += 1;
                }
                if j == lower_start {
                    j = ws;
                    while j < n && is_bpe_letter(chars[j].1) && chars[j].1.is_uppercase() {
                        j += 1;
                    }
                    while j < n && is_bpe_letter(chars[j].1) && !chars[j].1.is_uppercase() {
                        j += 1;
                    }
                }
                if let Some(clen) = match_contraction_chars(&chars, j) {
                    j += clen;
                }
                out.push(&text[b_i..byte_at(j)]);
                i = j;
                continue;
            }
        } else {
            // 1. Standalone ASCII contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if let Some(clen) = match_contraction_chars(&chars, i) {
                let j = i + clen;
                out.push(&text[b_i..byte_at(j)]);
                i = j;
                continue;
            }
            // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            let w_start = if is_bpe_letter(c0) {
                Some(i)
            } else if !is_bpe_nl(c0)
                && !is_bpe_letter(c0)
                && !is_bpe_num(c0)
                && i + 1 < n
                && is_bpe_letter(chars[i + 1].1)
            {
                Some(i + 1)
            } else {
                None
            };
            if let Some(ws) = w_start {
                let mut j = ws + 1;
                while j < n && is_bpe_letter(chars[j].1) {
                    j += 1;
                }
                out.push(&text[b_i..byte_at(j)]);
                i = j;
                continue;
            }
        }

        // Digits: \p{N}{1,3} when num3_mode, else  ?\p{N}+ (classic GPT-2) or \p{N}+ (Qwen2)
        let d_start = if is_bpe_num(c0) {
            Some(i)
        } else if allow_space_num && c0 == ' ' && i + 1 < n && is_bpe_num(chars[i + 1].1) {
            Some(i + 1)
        } else {
            None
        };
        if let Some(ds) = d_start {
            let mut j = ds + 1;
            let max_j = if num3_mode { (ds + 3).min(n) } else { n };
            while j < max_j && is_bpe_num(chars[j].1) {
                j += 1;
            }
            out.push(&text[b_i..byte_at(j)]);
            i = j;
            continue;
        }

        // Punctuation:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        let p_start = if is_punct(c0) {
            Some(i)
        } else if c0 == ' ' && i + 1 < n && is_punct(chars[i + 1].1) {
            Some(i + 1)
        } else {
            None
        };
        if let Some(ps) = p_start {
            let mut j = ps + 1;
            while j < n && is_punct(chars[j].1) {
                j += 1;
            }
            while j < n && (is_bpe_nl(chars[j].1) || (is_gpt4o_pre && chars[j].1 == '/')) {
                j += 1;
            }
            out.push(&text[b_i..byte_at(j)]);
            i = j;
            continue;
        }

        // Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
        if c0.is_whitespace() {
            let mut ws_end = i + 1;
            while ws_end < n && chars[ws_end].1.is_whitespace() {
                ws_end += 1;
            }
            let mut last_nl = None;
            for (k, &(_, ch)) in chars.iter().enumerate().take(ws_end).skip(i) {
                if is_bpe_nl(ch) {
                    last_nl = Some(k);
                }
            }
            let j = if let Some(lnl) = last_nl {
                lnl + 1
            } else if ws_end == n {
                n
            } else if ws_end - i > 1 {
                ws_end - 1
            } else {
                ws_end
            };
            out.push(&text[b_i..byte_at(j)]);
            i = j;
            continue;
        }

        // Safety progress guarantee
        out.push(&text[b_i..byte_at(i + 1)]);
        i += 1;
    }
    out
}

fn build_gpt2_byte_maps() -> ([char; 256], BTreeMap<char, u8>) {
    let mut b2u = ['\0'; 256];
    let mut u2b = BTreeMap::new();
    let mut bs: Vec<u8> = Vec::new();
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xAC {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFF {
        bs.push(b);
    }
    let mut used = [false; 256];
    for &b in &bs {
        used[b as usize] = true;
        let ch = b as char;
        b2u[b as usize] = ch;
        u2b.insert(ch, b);
    }
    let mut n = 0u32;
    for b in 0u16..256 {
        if !used[b as usize] {
            let ch = char::from_u32(256 + n).unwrap_or('?');
            b2u[b as usize] = ch;
            u2b.insert(ch, b as u8);
            n += 1;
        }
    }
    (b2u, u2b)
}

impl BareTokenizer {
    fn from_meta(meta: &BTreeMap<String, MetaVal>, arch: &str, vocab: usize) -> Self {
        let mut compact_nb = 0usize;
        let mut compact_bytes: Vec<Vec<u8>> = Vec::new();
        let mut compact_rank: BTreeMap<u64, u32> = BTreeMap::new();
        let mut special_tokens = Vec::new();

        let tokens = match meta.get("tokenizer.ggml.tokens") {
            Some(MetaVal::StrArr(v)) if !v.is_empty() => v.clone(),
            _ => {
                if let Some(MetaVal::U32Arr(mv)) = meta.get("tokenizer.ggml.merges") {
                    let specials: Vec<String> = match meta.get("tokenizer.ggml.specials") {
                        Some(MetaVal::StrArr(sp)) if !sp.is_empty() => sp.clone(),
                        _ => vec![
                            String::from("<|pad|>"),
                            String::from("<|bos|>"),
                            String::from("<|eos|>"),
                            String::from("<|user|>"),
                            String::from("<|assistant|>"),
                            String::from("<|system|>"),
                            String::from("<|tool|>"),
                            String::from("<|result|>"),
                        ],
                    };
                    compact_nb = specials.len().max(16);
                    let mut toks = Vec::with_capacity(vocab);
                    for i in 0..compact_nb {
                        let s = specials.get(i).cloned().unwrap_or_else(|| format!("<|sp{}|>", i));
                        if s.len() >= 2 {
                            special_tokens.push((s.clone(), i as u32));
                        }
                        toks.push(s);
                        compact_bytes.push(Vec::new());
                    }
                    for b in 0..256u16 {
                        toks.push(format!("<0x{:02X}>", b));
                        compact_bytes.push(vec![b as u8]);
                    }
                    let pairs = mv.len() / 2;
                    for rank in 0..pairs {
                        let a = mv[rank * 2] as usize;
                        let b = mv[rank * 2 + 1] as usize;
                        compact_rank.insert(((a as u64) << 32) | (b as u64), rank as u32);
                        let mut combined = compact_bytes.get(a).cloned().unwrap_or_default();
                        if let Some(bb) = compact_bytes.get(b) {
                            combined.extend_from_slice(bb);
                        }
                        toks.push(String::from_utf8_lossy(&combined).into_owned());
                        compact_bytes.push(combined);
                    }
                    while toks.len() < vocab {
                        toks.push(format!("<t{}>", toks.len()));
                        compact_bytes.push(Vec::new());
                    }
                    toks
                } else {
                    Vec::new()
                }
            }
        };
        let scores = match meta.get("tokenizer.ggml.scores") {
            Some(MetaVal::F32Arr(v)) => v.clone(),
            _ => Vec::new(),
        };
        let ttypes = match meta.get("tokenizer.ggml.token_type") {
            Some(MetaVal::U32Arr(v)) => v.clone(),
            _ => Vec::new(),
        };
        let mut token_to_id = BTreeMap::new();
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
            let tt = ttypes.get(i).copied().unwrap_or(1);
            let is_hex_byte = t.len() == 6 && t.starts_with("<0x") && t.ends_with('>');
            if compact_nb == 0 && !is_hex_byte && (tt == 3 || tt == 4) && t.len() >= 2 && t.len() <= 48 {
                let tl = t.to_ascii_lowercase();
                let is_placeholder = tl.contains("unused")
                    || tl.contains("reserved")
                    || tl.contains("extra_id")
                    || tl.contains("dummy")
                    || t.bytes().all(|b| b.is_ascii_whitespace());
                if !is_placeholder {
                    special_tokens.push((t.clone(), i as u32));
                }
            }
        }
        let mut byte_fallback_ids = [None; 256];
        for b in 0..256usize {
            let hex_up = format!("<0x{:02X}>", b);
            if let Some(&id) = token_to_id.get(&hex_up) {
                byte_fallback_ids[b] = Some(id);
            } else {
                let hex_lo = format!("<0x{:02x}>", b);
                if let Some(&id) = token_to_id.get(&hex_lo) {
                    byte_fallback_ids[b] = Some(id);
                }
            }
        }
        // Always preserve critical chat/control special tokens even without token_type or >256 cap
        let mut core_specials: Vec<(String, u32)> = Vec::new();
        for ctl in [
            "<|im_start|>",
            "<|im_end|>",
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|eot|>",
            "<|eom|>",
            "<|start|>",
            "<|message|>",
            "<|thought|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
            "<|turn>",
            "<turn|>",
            "<start_of_turn>",
            "<end_of_turn>",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
            "<|end|>",
            "<|eos|>",
            "<|bos|>",
            "<|endoftext|>",
            "<s>",
            "</s>",
            "[INST]",
            "[/INST]",
            "<think>",
            "</think>",
        ] {
            if let Some(&id) = token_to_id.get(ctl) {
                if !core_specials.iter().any(|(_, eid)| *eid == id) {
                    core_specials.push((String::from(ctl), id));
                }
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        if special_tokens.len() > 256 {
            special_tokens.truncate(256);
        }
        for (s, id) in core_specials {
            if !special_tokens.iter().any(|(_, eid)| *eid == id) {
                special_tokens.push((s, id));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = BTreeMap::new();
        if let Some(MetaVal::StrArr(m)) = meta.get("tokenizer.ggml.merges") {
            for (rank, line) in m.iter().enumerate() {
                if let Some(sp) = line.find(' ') {
                    merges.insert(
                        (String::from(&line[..sp]), String::from(&line[sp + 1..])),
                        rank as u32,
                    );
                }
            }
        }

        let tok_pre = meta
            .get("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let model_kind_opt = meta.get("tokenizer.ggml.model").and_then(|v| v.as_str());
        let is_gpt2_bpe = match model_kind_opt {
            Some(mk) => {
                mk.eq_ignore_ascii_case("gpt2")
                    || (!merges.is_empty() && !mk.eq_ignore_ascii_case("llama"))
            }
            None => !merges.is_empty() || !tok_pre.is_empty(),
        };
        let is_gpt4o_pre = matches!(
            tok_pre.as_str(),
            "llama4" | "joyai-llm" | "inkling2" | "gpt4o" | "o200k" | "minimax-m2" | "tekken-num3" | "pixtral"
        );
        let num3_mode = matches!(
            tok_pre.as_str(),
            "llama4"
                | "joyai-llm"
                | "inkling2"
                | "gpt4o"
                | "o200k"
                | "minimax-m2"
                | "llama3"
                | "llama-v3"
                | "llama-bpe"
                | "deepseek-v3"
                | "deepseek-r1"
                | "tekken-num3"
                | "pixtral"
                | "minicpm5"
                | "qwen3"
                | "qwen35"
                | "qwen4"
        );
        let ignore_merges = match meta.get("tokenizer.ggml.ignore_merges") {
            Some(MetaVal::Bool(b)) => *b,
            Some(v) if v.as_usize().is_some() => v.as_usize() != Some(0),
            _ => matches!(
                tok_pre.as_str(),
                "inkling2"
                    | "gpt4o"
                    | "llama4"
                    | "joyai-llm"
                    | "minimax-m2"
                    | "o200k"
                    | "llama3"
                    | "llama-v3"
                    | "llama-bpe"
                    | "lfm2"
                    | "qwen4"
                    | "minicpm5"
                    | "tekken"
                    | "tekken-num3"
                    | "pixtral"
            ),
        };
        let bos_id = meta.get("tokenizer.ggml.bos_token_id").and_then(|v| v.as_usize()).unwrap_or(1) as u32;
        let eos_id = meta.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_usize()).unwrap_or(2) as u32;
        let add_bos = match meta.get("tokenizer.ggml.add_bos_token") {
            Some(MetaVal::Bool(b)) => *b,
            _ => !is_gpt2_bpe,
        };
        let add_space_prefix = match meta.get("tokenizer.ggml.add_space_prefix") {
            Some(MetaVal::Bool(b)) => *b,
            _ => !arch.starts_with("gemma"),
        };
        let chat_template = meta
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .into();

        let mut extra_eos = Vec::new();
        for stop_tok in [
            "<|im_end|>",
            "<|eot_id|>",
            "<|eot|>",
            "<|end_of_text|>",
            "<end_of_turn>",
            "<turn|>",
            "<|end|>",
            "<|eos|>",
            "<|endoftext|>",
            "</s>",
        ] {
            if let Some(&id) = token_to_id.get(stop_tok) {
                if id != eos_id && !extra_eos.contains(&id) {
                    extra_eos.push(id);
                }
            }
        }
        let (byte_to_unicode, unicode_to_byte) = build_gpt2_byte_maps();
        Self {
            tokens,
            scores,
            token_to_id,
            merges,
            special_tokens,
            compact_nb,
            compact_bytes,
            compact_rank,
            bos_id,
            eos_id,
            extra_eos,
            is_gpt2_bpe,
            tok_pre,
            ignore_merges,
            is_gpt4o_pre,
            num3_mode,
            byte_fallback_ids,
            add_bos,
            add_space_prefix,
            chat_template,
            arch: String::from(arch),
            byte_to_unicode,
            unicode_to_byte,
        }
    }

    pub fn is_eos(&self, id: u32) -> bool {
        id == self.eos_id || self.extra_eos.contains(&id)
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.is_eos(id)
            || (self.add_bos && id == self.bos_id)
            || self.special_tokens.iter().any(|&(_, sid)| sid == id)
    }

    pub fn format_chat(&self, system: &str, user: &str) -> String {
        self.format_chat_turns(system, &[], user)
    }

    pub fn format_chat_turns(&self, system: &str, history: &[(&str, &str)], user: &str) -> String {
        let tpl = self.chat_template.as_str();
        let is_muse = self.arch == "muse-glimmer"
            || self.arch == "muse_glimmer"
            || tpl.contains("Valid recipients")
            || (tpl.contains("<|message|>") && tpl.contains("<|eot|>"));
        if is_muse {
            if tpl.contains("<|thought|>") {
                let mut out = String::new();
                if !system.is_empty() {
                    out.push_str(&format!("<|start|>system<|message|>{}<|eot|>", system));
                }
                for &(role, msg) in history {
                    if role == "assistant" {
                        out.push_str(&format!(
                            "<|start|>assistant<|message|><|thought|>\n\n<|message|>{}<|eot|>",
                            msg
                        ));
                    } else {
                        out.push_str(&format!("<|start|>user<|message|>{}<|eot|>", msg));
                    }
                }
                out.push_str(&format!(
                    "<|start|>user<|message|>{}<|eot|><|start|>assistant<|message|><|thought|>\n\n<|message|>",
                    user
                ));
                return out;
            }
            let strength = if self.token_to_id.contains_key("<|eom|>") { 8u32 } else { 0u32 };
            let sys_body = if system.is_empty() {
                format!(
                    "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: {}.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".",
                    strength
                )
            } else {
                format!(
                    "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n{}\n\nReasoning strength: {}.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".",
                    system, strength
                )
            };
            let mut out = format!("<|start|>system<|message|>{}<|eot|>", sys_body);
            for &(role, msg) in history {
                if role == "assistant" {
                    let clean = if let Some(idx) = msg.rfind("<|start|>assistant to=user<|message|>") {
                        &msg[idx + "<|start|>assistant to=user<|message|>".len()..]
                    } else if msg.trim_start().starts_with("<think>") {
                        if let Some(cp) = msg.find("</think>") {
                            let after = msg[cp + "</think>".len()..].trim_start();
                            if !after.is_empty() { after } else { msg }
                        } else {
                            msg
                        }
                    } else {
                        msg
                    };
                    out.push_str(&format!("<|start|>assistant to=user<|message|>{}<|eot|>", clean));
                } else {
                    out.push_str(&format!("<|start|>user<|message|>{}<|eot|>", msg));
                }
            }
            if self.token_to_id.contains_key("<|eom|>") {
                out.push_str(&format!(
                    "<|start|>user<|message|>{}<|eot|><|start|>assistant",
                    user
                ));
            } else {
                out.push_str(&format!(
                    "<|start|>user<|message|>{}<|eot|><|start|>assistant to=user<|message|>",
                    user
                ));
            }
            return out;
        }
        if tpl.contains("<|im_start|>") || self.token_to_id.contains_key("<|im_start|>") {
            if system.is_empty() {
                return format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", user);
            }
            return format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                system, user
            );
        }
        if tpl.contains("<|start_header_id|>") || self.token_to_id.contains_key("<|start_header_id|>") {
            if system.is_empty() {
                return format!(
                    "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                    user
                );
            }
            return format!(
                "<|start_header_id|>system<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                system, user
            );
        }
        if tpl.contains("<|turn>") || self.token_to_id.contains_key("<|turn>") {
            if system.is_empty() {
                return format!("<|turn>user\n{}<turn|>\n<|turn>model\n", user);
            }
            return format!("<|turn>system\n{}<turn|>\n<|turn>user\n{}<turn|>\n<|turn>model\n", system, user);
        }
        if tpl.contains("<start_of_turn>") || self.token_to_id.contains_key("<start_of_turn>") {
            if system.is_empty() {
                return format!("<start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n", user);
            }
            return format!("<start_of_turn>user\n{}\n\n{}<end_of_turn>\n<start_of_turn>model\n", system, user);
        }
        if tpl.contains("<|user|>") && tpl.contains("<|assistant|>") {
            if system.is_empty() {
                return format!("<|user|>\n{}<|end|>\n<|assistant|>\n", user);
            }
            return format!("<|system|>\n{}<|end|>\n<|user|>\n{}<|end|>\n<|assistant|>\n", system, user);
        }
        if self.compact_nb > 0 && self.token_to_id.contains_key("<|user|>") && self.token_to_id.contains_key("<|assistant|>") {
            if system.is_empty() {
                return format!("<|user|>{}<|assistant|>", user);
            }
            return format!("<|system|>{}<|user|>{}<|assistant|>", system, user);
        }
        if tpl.contains("[INST]") {
            if system.is_empty() {
                return format!("[INST] {} [/INST]", user);
            }
            return format!("[INST] {}\n\n{} [/INST]", system, user);
        }
        // Clean plain fallback (works great for js-nano and raw completion models)
        if system.is_empty() {
            format!("User: {}\nAssistant:", user)
        } else {
            format!("{}\nUser: {}\nAssistant:", system, user)
        }
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos && self.add_bos && (self.bos_id as usize) < self.tokens.len() {
            out.push(self.bos_id);
        }
        if text.is_empty() || self.tokens.is_empty() {
            return out;
        }
        // Split around atomic special tokens first
        let mut pos = 0usize;
        let mut plain_start = 0usize;
        let bytes = text.as_bytes();
        while pos < bytes.len() {
            let mut matched: Option<(usize, u32)> = None;
            for (st, id) in &self.special_tokens {
                if text[pos..].starts_with(st.as_str()) {
                    matched = Some((st.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched {
                if pos > plain_start {
                    self.encode_plain(&text[plain_start..pos], plain_start == 0, &mut out);
                }
                out.push(id);
                pos += len;
                plain_start = pos;
            } else {
                let ch_len = text[pos..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                pos += ch_len;
            }
        }
        if plain_start < bytes.len() {
            self.encode_plain(&text[plain_start..], plain_start == 0, &mut out);
        }
        out
    }

    fn encode_plain(&self, text: &str, is_start: bool, out: &mut Vec<u32>) {
        if self.compact_nb > 0 {
            let mut ids: Vec<u32> = text.as_bytes().iter().map(|&b| (self.compact_nb + b as usize) as u32).collect();
            while ids.len() >= 2 {
                let mut best_rank = u32::MAX;
                let mut best_i = usize::MAX;
                for i in 0..ids.len() - 1 {
                    let key = ((ids[i] as u64) << 32) | (ids[i + 1] as u64);
                    if let Some(&r) = self.compact_rank.get(&key) {
                        if r < best_rank {
                            best_rank = r;
                            best_i = i;
                        }
                    }
                }
                if best_i == usize::MAX {
                    break;
                }
                ids[best_i] = (self.compact_nb + 256 + best_rank as usize) as u32;
                ids.remove(best_i + 1);
            }
            out.extend_from_slice(&ids);
            return;
        }
        if self.is_gpt2_bpe {
            let allow_space_num = !self.is_gpt4o_pre
                && !self.num3_mode
                && (self.tok_pre.is_empty() || self.tok_pre == "gpt2" || self.tok_pre == "default");
            for piece in pretokenize_bpe(text, self.is_gpt4o_pre, self.num3_mode, allow_space_num) {
                if self.ignore_merges {
                    let mut whole = String::with_capacity(piece.len() * 2);
                    for &b in piece.as_bytes() {
                        whole.push(self.byte_to_unicode[b as usize]);
                    }
                    if let Some(&id) = self.token_to_id.get(&whole) {
                        out.push(id);
                        continue;
                    }
                }
                let mut syms: Vec<String> = Vec::with_capacity(piece.len());
                for &b in piece.as_bytes() {
                    let mut s = String::new();
                    s.push(self.byte_to_unicode[b as usize]);
                    syms.push(s);
                }
                while syms.len() >= 2 {
                    let mut best_rank = u32::MAX;
                    let mut best_i = usize::MAX;
                    for i in 0..syms.len() - 1 {
                        if let Some(&r) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone())) {
                            if r < best_rank {
                                best_rank = r;
                                best_i = i;
                            }
                        }
                    }
                    if best_i == usize::MAX {
                        break;
                    }
                    let next = syms.remove(best_i + 1);
                    syms[best_i].push_str(&next);
                }
                for s in syms {
                    if let Some(&id) = self.token_to_id.get(&s) {
                        out.push(id);
                    } else {
                        for ch in s.chars() {
                            if let Some(b) = gpt2_char_to_byte(ch)
                                .or_else(|| self.unicode_to_byte.get(&ch).copied())
                            {
                                if let Some(fb_id) = self.byte_fallback_ids[b as usize] {
                                    out.push(fb_id);
                                }
                            }
                        }
                    }
                }
            }
            return;
        }
        // SentencePiece / plain-char style: only map spaces to ▁ when vocab actually uses ▁!
        let uses_sp_space = self.token_to_id.contains_key("\u{2581}")
            || self.tokens.iter().take(2048).any(|t| t.starts_with('\u{2581}'));
        let mut sp = String::with_capacity(text.len() + 8);
        if uses_sp_space && self.add_space_prefix && is_start && !text.starts_with(' ') && self.token_to_id.contains_key("\u{2581}") {
            sp.push('\u{2581}');
        }
        for ch in text.chars() {
            if uses_sp_space && ch == ' ' {
                sp.push('\u{2581}');
            } else {
                sp.push(ch);
            }
        }
        let mut syms: Vec<String> = Vec::new();
        for ch in sp.chars() {
            let mut s = String::new();
            s.push(ch);
            if self.token_to_id.contains_key(&s) {
                syms.push(s);
            } else {
                let mut bbuf = [0u8; 4];
                for &b in ch.encode_utf8(&mut bbuf).as_bytes() {
                    let hex = format!("<0x{:02X}>", b);
                    if self.token_to_id.contains_key(&hex) {
                        syms.push(hex);
                    } else if let Some(&id) = self.token_to_id.get(&String::from(self.byte_to_unicode[b as usize])) {
                        let _ = id;
                        syms.push(String::from(self.byte_to_unicode[b as usize]));
                    }
                }
            }
        }
        while syms.len() >= 2 {
            let mut best_score = f32::NEG_INFINITY;
            let mut best_i = usize::MAX;
            for i in 0..syms.len() - 1 {
                let mut cand = String::with_capacity(syms[i].len() + syms[i + 1].len());
                cand.push_str(&syms[i]);
                cand.push_str(&syms[i + 1]);
                if let Some(&id) = self.token_to_id.get(&cand) {
                    let sc = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    if sc > best_score {
                        best_score = sc;
                        best_i = i;
                    }
                }
            }
            if best_i == usize::MAX {
                break;
            }
            let next = syms.remove(best_i + 1);
            syms[best_i].push_str(&next);
        }
        for s in syms {
            if let Some(&id) = self.token_to_id.get(&s) {
                out.push(id);
            }
        }
    }

    /// Return raw decoded UTF-8 bytes for streaming boundary-safe multi-byte decoding (CJK/emoji).
    pub fn decode_token_bytes(&self, id: u32) -> Vec<u8> {
        if self.compact_nb > 0 {
            return self.compact_bytes.get(id as usize).cloned().unwrap_or_default();
        }
        let Some(tok) = self.tokens.get(id as usize) else {
            return Vec::new();
        };
        if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
            if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                return vec![b];
            }
        }
        if self.is_gpt2_bpe {
            let mut bytes = Vec::with_capacity(tok.len());
            for ch in tok.chars() {
                if let Some(&b) = self.unicode_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut tmp = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
            return bytes;
        }
        tok.replace('\u{2581}', " ").into_bytes()
    }

    pub fn decode_token(&self, id: u32) -> String {
        String::from_utf8_lossy(&self.decode_token_bytes(id)).into_owned()
    }
}

/// Drain complete valid UTF-8 prefix from a streaming byte buffer, preserving incomplete trailing bytes.
fn drain_valid_utf8(pending: &mut Vec<u8>) -> String {
    let mut out = String::new();
    while !pending.is_empty() {
        match core::str::from_utf8(pending) {
            Ok(s) => {
                out.push_str(s);
                pending.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    if let Ok(s) = core::str::from_utf8(&pending[..valid]) {
                        out.push_str(s);
                    }
                    pending.drain(..valid);
                }
                if let Some(bad_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    pending.drain(..bad_len.min(pending.len()));
                } else {
                    // Incomplete multi-byte UTF-8 sequence at end; wait for next token!
                    break;
                }
            }
        }
    }
    out
}

// ── Bare-Metal Transformer Layer & Model ──

pub struct BareLayer {
    pub n1: Option<Vec<f32>>,
    pub n1_b: Option<Vec<f32>>,
    pub n2: Option<Vec<f32>>,
    pub n2_b: Option<Vec<f32>>,
    pub post_attn_n: Option<Vec<f32>>,
    pub post_ffn_n: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub v_norm: Option<Vec<f32>>,
    pub wqkv: Option<TensorRef>,
    pub wq: Option<TensorRef>,
    pub wk: Option<TensorRef>,
    pub wv: Option<TensorRef>,
    pub w_attn_gate: Option<TensorRef>,
    pub wo: Option<TensorRef>,
    pub bqkv: Option<Vec<f32>>,
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
    pub bo: Option<Vec<f32>>,
    pub w_gate: Option<TensorRef>,
    pub w_up: Option<TensorRef>,
    pub w_down: Option<TensorRef>,
    pub w_gate_up: Option<TensorRef>,
    pub b_gate: Option<Vec<f32>>,
    pub b_up: Option<Vec<f32>>,
    pub b_down: Option<Vec<f32>>,
    // Sparse MoE
    pub moe_router: Option<TensorRef>,
    pub moe_router_b: Option<Vec<f32>>,
    pub moe_probs_b: Option<Vec<f32>>,
    pub moe_gate_exps: Option<TensorRef>,
    pub moe_up_exps: Option<TensorRef>,
    pub moe_down_exps: Option<TensorRef>,
    pub moe_gate_up_exps: Option<TensorRef>,
    pub sh_gate: Option<TensorRef>,
    pub sh_up: Option<TensorRef>,
    pub sh_down: Option<TensorRef>,
    pub sh_shexp_gate: Option<Vec<f32>>,
    // Geometry & structural flags
    pub no_attn: bool,
    pub no_ffn: bool,
    pub is_parallel: bool,
    pub no_rope: bool,
    pub is_swa: bool,
    pub rope_dim: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub hd: usize,
    pub attn_scale: f32,
    pub swa_window: usize,
}

pub struct BareModel {
    pub raw: Vec<u8>,
    pub name: String,
    pub arch: String,
    pub dim: usize,
    pub ff_dim: usize,
    pub n_layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub hd: usize,
    pub vocab: usize,
    pub ctx_limit: usize,
    pub eps: f32,
    pub post_norm_eps: f32,
    pub embd_norm: bool,
    pub embd_norm_w: Option<Vec<f32>>,
    pub embd_norm_b: Option<Vec<f32>>,
    pub rope_base: f64,
    pub rope_dim: usize,
    pub rope_base_swa: f64,
    pub rope_dim_swa: usize,
    pub rope_neox: bool,
    pub act: ActKind,
    pub expert_count: usize,
    pub expert_used: usize,
    pub expert_gating_sigmoid: bool,
    pub expert_weights_scale: f32,
    pub unweighted_v_norm: bool,
    pub emb_scale: f32,
    pub attn_scale: f32,
    pub logit_scale: f32,
    pub logit_softcap: f32,
    pub final_logit_softcap: f32,
    pub emb: TensorRef,
    pub out_norm: Vec<f32>,
    pub out_norm_b: Option<Vec<f32>>,
    pub lm_head: TensorRef,
    pub out_bias: Option<Vec<f32>>,
    pub layers: Vec<BareLayer>,
    pub tok: BareTokenizer,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
    pub rope_cos_swa: Vec<f32>,
    pub rope_sin_swa: Vec<f32>,
}

fn read_f32_tensor(raw: &[u8], tr: TensorRef) -> Vec<f32> {
    let n = tr.rows * tr.cols;
    let mut out = vec![0.0f32; n];
    let slice = &raw[tr.offset..tr.offset + tr.nbytes];
    let rb = row_bytes(tr.dtype, tr.cols);
    for r in 0..tr.rows {
        dequant_row(tr.dtype, &slice[r * rb..(r + 1) * rb], tr.cols, &mut out[r * tr.cols..(r + 1) * tr.cols]);
    }
    out
}

/// Detect multi-shard GGUF filename suffix (`-001-of-004.gguf` up to `-008192-of-008192.gguf`, 3..=6 digits),
/// returning `(prefix_without_shard, sep_char, shard_1based, total_shards, digit_width, ext_str)`.
/// Safe for arbitrary UTF-8 filenames and case-insensitive FAT32 names (`-00001-OF-00512.GGUF`).
pub fn parse_shard_pattern_ext(path: &str) -> Option<(String, char, usize, usize, usize, String)> {
    let pb = path.as_bytes();
    if pb.len() < 16 || !pb[pb.len() - 5..].eq_ignore_ascii_case(b".gguf") {
        return None;
    }
    let stem_len = pb.len() - 5;
    let ext = String::from(&path[stem_len..]);
    for pad in [5usize, 4, 6, 3] {
        let need_tail = 1 + pad + 4 + pad;
        let Some(tail_start) = stem_len.checked_sub(need_tail) else {
            continue;
        };
        if tail_start == 0 || !path.is_char_boundary(tail_start) {
            continue;
        }
        let tail = &pb[tail_start..stem_len];
        let sep = tail[0];
        if (sep != b'-' && sep != b'_')
            || !tail[1 + pad..1 + pad + 4].eq_ignore_ascii_case(b"-of-")
            || !tail[1..1 + pad].iter().all(|b| b.is_ascii_digit())
            || !tail[1 + pad + 4..need_tail].iter().all(|b| b.is_ascii_digit())
        {
            continue;
        }
        let idx: usize = core::str::from_utf8(&tail[1..1 + pad]).ok()?.parse().ok()?;
        let tot: usize = core::str::from_utf8(&tail[1 + pad + 4..need_tail]).ok()?.parse().ok()?;
        if idx == 0 || tot < 2 || tot > 8192 || idx > tot {
            continue;
        }
        return Some((String::from(&path[..tail_start]), sep as char, idx, tot, pad, ext));
    }
    None
}

/// Detect standard multi-shard GGUF filename suffix (`-00001-of-00003.gguf` .. `-000001-of-008192.gguf`),
/// returning `(prefix_without_shard, shard_1based, total_shards)`.
pub fn parse_shard_pattern(path: &str) -> Option<(String, usize, usize)> {
    parse_shard_pattern_ext(path).map(|(pfx, _sep, idx, tot, _pad, _ext)| (pfx, idx, tot))
}

impl BareModel {
    /// Zero-duplication direct multi-shard GGUF loader for up to 1TB+ physical RAM (`1..=8192` shards).
    /// Allocates ONE single 32-byte-aligned contiguous buffer of `sum(shard_sizes)` (`1.0x` model size peak RAM,
    /// eliminating the 2.0x RAM spike of holding `Vec<Vec<u8>>` alongside `merged: Vec<u8>`) and invokes
    /// `read_shard_into(shard_idx, &mut merged[base..base+len])` directly into the final slice!
    pub fn from_shard_stream<F>(
        shard_sizes: &[usize],
        mut read_shard_into: F,
        max_ctx: usize,
    ) -> Result<Self, String>
    where
        F: FnMut(usize, &mut [u8]) -> Result<(), String>,
    {
        if shard_sizes.is_empty() {
            return Err(String::from("No GGUF shards provided"));
        }
        if shard_sizes.len() == 1 {
            let sz = shard_sizes[0];
            let mut single = Vec::new();
            single
                .try_reserve_exact(sz)
                .map_err(|_| format!("Out of physical RAM allocating {} bytes", sz))?;
            single.resize(sz, 0u8);
            read_shard_into(0, &mut single)?;
            return Self::from_bytes(single, max_ctx);
        }

        let mut bases: Vec<(usize, usize)> = Vec::with_capacity(shard_sizes.len());
        let mut total_bytes = 0usize;
        for (si, &sz) in shard_sizes.iter().enumerate() {
            if sz < 24 {
                return Err(format!("Shard {} is too small ({} bytes)", si + 1, sz));
            }
            let base_in_merged = total_bytes
                .checked_add(31)
                .map(|v| v & !31)
                .ok_or_else(|| String::from("Multi-shard alignment overflow"))?;
            total_bytes = base_in_merged
                .checked_add(sz)
                .ok_or_else(|| String::from("Multi-shard total size overflow"))?;
            bases.push((base_in_merged, sz));
        }

        let mut merged = Vec::new();
        merged
            .try_reserve_exact(total_bytes)
            .map_err(|_| {
                format!(
                    "Out of physical RAM allocating {} shards ({} bytes)",
                    shard_sizes.len(),
                    total_bytes
                )
            })?;
        merged.resize(total_bytes, 0u8);
        for (si, &(base_in_merged, sz)) in bases.iter().enumerate() {
            read_shard_into(si, &mut merged[base_in_merged..base_in_merged + sz])?;
        }

        Self::parse_merged_shards(merged, &bases, max_ctx)
    }

    fn parse_merged_shards(
        merged: Vec<u8>,
        bases: &[(usize, usize)],
        max_ctx: usize,
    ) -> Result<Self, String> {
        struct ShardDir {
            base_in_merged: usize,
            shard_len: usize,
            data_start_rel: usize,
            tensors: Vec<(String, u32, usize, usize, usize, usize, usize)>,
        }
        let mut meta: BTreeMap<String, MetaVal> = BTreeMap::new();
        let mut dirs: Vec<ShardDir> = Vec::with_capacity(bases.len());

        for (si, &(base_in_merged, shard_len)) in bases.iter().enumerate() {
            let sh = &merged[base_in_merged..base_in_merged + shard_len];
            let base = detect_gguf_base(sh)?;
            let mut r = Reader::new(sh, base);
            if r.take(4)? != b"GGUF" {
                return Err(format!("Shard {} has invalid GGUF magic", si + 1));
            }
            let ver = r.u32()?;
            if !(2..=3).contains(&ver) {
                return Err(format!("Shard {} unsupported GGUF version {}", si + 1, ver));
            }
            let n_tensors = r.u64()? as usize;
            let n_kv = r.u64()? as usize;
            if n_tensors > 262_144 {
                return Err(format!("Shard {} invalid tensor count {}", si + 1, n_tensors));
            }
            let mut local_align = 32usize;
            for _ in 0..n_kv {
                let key = r.string()?;
                let ty = r.u32()?;
                if let Some(val) = r.read_val(ty, &key)? {
                    if key == "general.alignment" {
                        if let Some(a) = val.as_usize().filter(|&a| a >= 1 && a <= 65536 && a.is_power_of_two()) {
                            local_align = a;
                        }
                    }
                    if si == 0 || !meta.contains_key(&key) {
                        meta.insert(key, val);
                    }
                }
            }
            let mut raw_tensors = Vec::with_capacity(n_tensors.min(sh.len() / 24 + 1));
            for _ in 0..n_tensors {
                let name = r.string()?;
                let ndim = r.u32()? as usize;
                if ndim == 0 || ndim > 4 {
                    return Err(format!("Shard {} unsupported ndim={} in {}", si + 1, ndim, name));
                }
                let mut dims = [1usize; 4];
                for d in 0..ndim {
                    dims[d] = usize::try_from(r.u64()?)
                        .map_err(|_| format!("Tensor dim overflow in {}", name))?;
                }
                let dtype = r.u32()?;
                let rel_off = usize::try_from(r.u64()?)
                    .map_err(|_| format!("Tensor offset overflow in {}", name))?;
                raw_tensors.push((
                    name,
                    dtype,
                    dims[0],
                    if ndim >= 2 { dims[1] } else { 1 },
                    if ndim >= 3 { dims[2] } else { 1 },
                    if ndim >= 4 { dims[3] } else { 1 },
                    rel_off,
                ));
            }
            let rel_hdr = r.pos.saturating_sub(base);
            let data_start_rel = base
                .checked_add(
                    rel_hdr
                        .div_ceil(local_align)
                        .checked_mul(local_align)
                        .ok_or_else(|| String::from("GGUF alignment overflow"))?,
                )
                .ok_or_else(|| String::from("GGUF data_start overflow"))?;
            if data_start_rel > sh.len() {
                return Err(format!("Shard {} truncated before tensor data", si + 1));
            }
            dirs.push(ShardDir {
                base_in_merged,
                shard_len,
                data_start_rel,
                tensors: raw_tensors,
            });
        }

        let mut tensors: BTreeMap<String, TensorRef> = BTreeMap::new();
        for sd in dirs {
            let shard_end = sd.base_in_merged.saturating_add(sd.shard_len);
            for (name, dtype, cols, rows, depth, d3, rel_off) in sd.tensors {
                let is_core_tensor = name.starts_with("blk.")
                    || name.starts_with("token_embd")
                    || name.starts_with("tok_embeddings")
                    || name.starts_with("output");
                let Some((be, bb)) = dtype_layout(dtype) else {
                    if is_core_tensor {
                        return Err(format!("Unsupported GGUF dtype {} in tensor {}", dtype, name));
                    }
                    continue;
                };
                if cols == 0 || rows == 0 || depth == 0 || d3 == 0 || cols % be != 0 {
                    if is_core_tensor {
                        return Err(format!("Invalid tensor shape in {}", name));
                    }
                    continue;
                }
                let Some(nelem) = cols
                    .checked_mul(rows)
                    .and_then(|v| v.checked_mul(depth))
                    .and_then(|v| v.checked_mul(d3))
                else {
                    return Err(format!("Tensor element overflow in {}", name));
                };
                let Some(nbytes) = (nelem / be).checked_mul(bb) else {
                    return Err(format!("Tensor byte size overflow in {}", name));
                };
                let Some(offset) = sd
                    .base_in_merged
                    .checked_add(sd.data_start_rel)
                    .and_then(|o| o.checked_add(rel_off))
                else {
                    return Err(format!("Tensor offset overflow in {}", name));
                };
                let Some(end) = offset.checked_add(nbytes) else {
                    return Err(format!("Tensor extent overflow in {}", name));
                };
                // Enforce strict per-shard bounds so a truncated tensor can NEVER read into the next shard!
                if end > shard_end || end > merged.len() {
                    if is_core_tensor {
                        return Err(format!("Truncated multi-shard tensor {} ({} > shard_end {})", name, end, shard_end));
                    }
                    continue;
                }
                if is_core_tensor && tensors.contains_key(&name) {
                    return Err(format!("Duplicate core tensor '{}' across GGUF shards", name));
                }
                tensors.insert(name, TensorRef { offset, nbytes, dtype, rows, cols, depth });
            }
        }
        Self::build_from_parsed(merged, meta, tensors, max_ctx)
    }

    /// Load a multi-shard GGUF model from in-memory shard buffers (`Vec<Vec<u8>>`).
    pub fn from_shards(shards: Vec<Vec<u8>>, max_ctx: usize) -> Result<Self, String> {
        if shards.is_empty() {
            return Err(String::from("No GGUF shards provided"));
        }
        if shards.len() == 1 {
            return Self::from_bytes(shards.into_iter().next().unwrap(), max_ctx);
        }
        let sizes: Vec<usize> = shards.iter().map(|s| s.len()).collect();
        let mut iter = shards.into_iter();
        Self::from_shard_stream(
            &sizes,
            |si, dst| {
                let sh = iter
                    .next()
                    .ok_or_else(|| format!("Missing shard {}", si + 1))?;
                if sh.len() != dst.len() {
                    return Err(format!("Shard {} size mismatch", si + 1));
                }
                dst.copy_from_slice(&sh);
                drop(sh);
                Ok(())
            },
            max_ctx,
        )
    }

    /// Load any GGUF v2/v3 or PHOTON v1 model directly from raw physical memory (`Vec<u8>`).
    pub fn from_bytes(raw: Vec<u8>, max_ctx: usize) -> Result<Self, String> {
        let base = detect_gguf_base(&raw)?;
        let mut r = Reader::new(&raw, base);
        let magic = r.take(4)?;
        if magic != b"GGUF" {
            return Err(String::from("Invalid GGUF magic"));
        }
        let ver = r.u32()?;
        if ver < 2 || ver > 3 {
            return Err(format!("Unsupported GGUF version {}", ver));
        }
        let n_tensors = r.u64()? as usize;
        let n_kv = r.u64()? as usize;
        if n_tensors == 0 || n_tensors > 262_144 {
            return Err(format!("Invalid tensor count {}", n_tensors));
        }

        let mut meta: BTreeMap<String, MetaVal> = BTreeMap::new();
        for _ in 0..n_kv {
            let key = r.string()?;
            let ty = r.u32()?;
            if let Some(val) = r.read_val(ty, &key)? {
                meta.insert(key, val);
            }
        }

        let align = meta
            .get("general.alignment")
            .and_then(|v| v.as_usize())
            .filter(|&a| a >= 1 && a <= 65536 && a.is_power_of_two())
            .unwrap_or(32);

        let rem_tensor_bytes = raw.len().saturating_sub(r.pos);
        let mut raw_tensors: Vec<(String, u32, usize, usize, usize, usize, usize)> =
            Vec::with_capacity(n_tensors.min(rem_tensor_bytes / 24));
        for _ in 0..n_tensors {
            let name = r.string()?;
            let ndim = r.u32()? as usize;
            if ndim == 0 || ndim > 4 {
                return Err(format!("Unsupported tensor ndim={} in {}", ndim, name));
            }
            let mut dims = [1usize; 4];
            for d in 0..ndim {
                dims[d] = usize::try_from(r.u64()?)
                    .map_err(|_| format!("Tensor dim overflow in {}", name))?;
            }
            let dtype = r.u32()?;
            let rel_off = usize::try_from(r.u64()?)
                .map_err(|_| format!("Tensor offset overflow in {}", name))?;
            let cols = dims[0];
            let rows = if ndim >= 2 { dims[1] } else { 1 };
            let depth = if ndim >= 3 { dims[2] } else { 1 };
            let d3 = if ndim >= 4 { dims[3] } else { 1 };
            raw_tensors.push((name, dtype, cols, rows, depth, d3, rel_off));
        }

        let rel_hdr = r.pos.saturating_sub(base);
        let data_start = base
            .checked_add(rel_hdr.div_ceil(align).checked_mul(align).ok_or_else(|| String::from("GGUF alignment overflow"))?)
            .ok_or_else(|| String::from("GGUF data_start overflow"))?;
        let mut tensors: BTreeMap<String, TensorRef> = BTreeMap::new();
        for (name, dtype, cols, rows, depth, d3, rel_off) in raw_tensors {
            let is_core_tensor = name.starts_with("blk.")
                || name.starts_with("token_embd")
                || name.starts_with("tok_embeddings")
                || name.starts_with("output");
            let Some((be, bb)) = dtype_layout(dtype) else {
                if is_core_tensor {
                    return Err(format!("Unsupported GGUF dtype {} in tensor {}", dtype, name));
                }
                continue;
            };
            if cols == 0 || rows == 0 || depth == 0 || d3 == 0 || cols % be != 0 {
                if is_core_tensor {
                    return Err(format!("Invalid tensor shape [{}x{}x{}x{}] for dtype {} in {}", cols, rows, depth, d3, dtype, name));
                }
                continue;
            }
            let Some(nelem) = cols
                .checked_mul(rows)
                .and_then(|v| v.checked_mul(depth))
                .and_then(|v| v.checked_mul(d3))
            else {
                return Err(format!("Tensor element overflow in {}", name));
            };
            let Some(nbytes) = (nelem / be).checked_mul(bb) else {
                return Err(format!("Tensor byte size overflow in {}", name));
            };
            let Some(offset) = data_start.checked_add(rel_off) else {
                return Err(format!("Tensor offset overflow in {}", name));
            };
            let Some(end) = offset.checked_add(nbytes) else {
                return Err(format!("Tensor extent overflow in {}", name));
            };
            if end > raw.len() {
                if is_core_tensor {
                    return Err(format!("Truncated tensor {} ({} > {})", name, end, raw.len()));
                }
                continue;
            }
            tensors.insert(
                name,
                TensorRef {
                    offset,
                    nbytes,
                    dtype,
                    rows,
                    cols,
                    depth,
                },
            );
        }

        Self::build_from_parsed(raw, meta, tensors, max_ctx)
    }

    fn build_from_parsed(
        raw: Vec<u8>,
        meta: BTreeMap<String, MetaVal>,
        tensors: BTreeMap<String, TensorRef>,
        max_ctx: usize,
    ) -> Result<Self, String> {
        let arch = meta
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
            .to_ascii_lowercase();
        let name = meta
            .get("general.name")
            .and_then(|v| v.as_str())
            .unwrap_or(&arch)
            .into();

        // Deterministic suffix lookup excluding vision/audio/mmproj/mtp keys
        let get_meta = |suffix: &str| -> Option<&MetaVal> {
            let exact = format!("{}.{}", arch, suffix);
            if let Some(v) = meta.get(&exact) {
                return Some(v);
            }
            let dot_suf = format!(".{}", suffix);
            for (k, v) in &meta {
                if k.ends_with(&dot_suf)
                    && !k.contains(".vision.")
                    && !k.contains(".audio.")
                    && !k.contains(".mmproj.")
                    && !k.contains(".mtp.")
                    && !k.contains(".nextn.")
                {
                    return Some(v);
                }
            }
            None
        };

        let emb = *tensors
            .get("token_embd.weight")
            .or_else(|| tensors.get("tok_embeddings.weight"))
            .ok_or_else(|| String::from("Missing token_embd.weight"))?;
        let dim = get_meta("embedding_length")
            .and_then(|v| v.as_usize())
            .filter(|&v| v > 0)
            .unwrap_or(emb.cols);
        let vocab = emb.rows;
        if dim == 0 || vocab == 0 || emb.cols != dim {
            return Err(format!("Invalid model embedding geometry dim={} vocab={} emb.cols={}", dim, vocab, emb.cols));
        }

        // Infer block count from metadata or highest blk.{l}.* tensor
        let mut inferred_layers = 0usize;
        for k in tensors.keys() {
            if let Some(rest) = k.strip_prefix("blk.") {
                if let Some(dot) = rest.find('.') {
                    if let Ok(idx) = rest[..dot].parse::<usize>() {
                        inferred_layers = inferred_layers.max(idx + 1);
                    }
                }
            }
        }
        let n_layers = get_meta("block_count")
            .and_then(|v| v.as_usize())
            .filter(|&v| v > 0)
            .unwrap_or(inferred_layers);
        if n_layers == 0 || n_layers > 1024 {
            return Err(format!("Invalid transformer layer count: {}", n_layers));
        }

        let heads_arr = match get_meta("attention.head_count") {
            Some(MetaVal::U32Arr(a)) => Some(a.clone()),
            _ => None,
        };
        let kv_heads_arr = match get_meta("attention.head_count_kv") {
            Some(MetaVal::U32Arr(a)) => Some(a.clone()),
            _ => None,
        };
        let heads = get_meta("attention.head_count")
            .and_then(|v| v.as_usize())
            .filter(|&v| v > 0)
            .or_else(|| {
                heads_arr
                    .as_ref()
                    .and_then(|a| a.iter().copied().filter(|&v| v > 0).max().map(|v| v as usize))
            })
            .unwrap_or((dim / 64).max(1));
        let kv_heads = get_meta("attention.head_count_kv")
            .and_then(|v| v.as_usize())
            .filter(|&v| v > 0)
            .or_else(|| {
                kv_heads_arr
                    .as_ref()
                    .and_then(|a| a.iter().copied().filter(|&v| v > 0).max().map(|v| v as usize))
            })
            .unwrap_or(heads);
        let key_len_arr = match get_meta("attention.key_length") {
            Some(MetaVal::U32Arr(a)) => Some(a.clone()),
            _ => None,
        };
        let mut inferred_hd: Option<usize> = None;
        for l in 0..n_layers {
            let lh = heads_arr
                .as_ref()
                .and_then(|a| a.get(l).copied())
                .map(|v| v as usize)
                .filter(|&v| v > 0)
                .unwrap_or(heads);
            if let Some(tr) = tensors.get(&format!("blk.{}.attn_q.weight", l)) {
                if lh > 0 && tr.rows % lh == 0 && tr.rows / lh > 0 {
                    inferred_hd = Some(tr.rows / lh);
                    break;
                }
            }
        }
        let hd = get_meta("attention.key_length")
            .and_then(|v| v.as_usize())
            .filter(|&v| v > 0)
            .or_else(|| {
                key_len_arr
                    .as_ref()
                    .and_then(|a| a.iter().copied().filter(|&v| v > 0).max().map(|v| v as usize))
            })
            .or(inferred_hd)
            .unwrap_or((dim / heads).max(1));
        let ff_dim = get_meta("feed_forward_length")
            .and_then(|v| v.as_usize())
            .filter(|&v| v > 0)
            .unwrap_or(dim * 4);
        let model_ctx = get_meta("context_length")
            .and_then(|v| v.as_usize())
            .filter(|&v| v > 0)
            .unwrap_or(2048);
        let ctx_limit = model_ctx.min(max_ctx.max(256)).max(16);
        let eps = get_meta("attention.layer_norm_rms_epsilon")
            .or_else(|| get_meta("attention.layer_norm_epsilon"))
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-5);
        let rope_base = get_meta("rope.freq_base").and_then(|v| v.as_f64()).unwrap_or(10000.0);
        let rope_base_swa_opt = get_meta("rope.freq_base_swa")
            .and_then(|v| v.as_f64())
            .filter(|&v| v.is_finite() && v > 0.0);
        let rope_dim_swa_meta = get_meta("rope.dimension_count_swa")
            .and_then(|v| v.as_usize())
            .unwrap_or(0);
        let no_rope_interval = get_meta("rope.no_rope_layer_interval")
            .and_then(|v| v.as_usize())
            .unwrap_or(0);
        let rope_dim_arr = match get_meta("rope.dimension_count") {
            Some(MetaVal::U32Arr(a)) => Some(a.clone()),
            _ => None,
        };
        let rope_dim_meta = get_meta("rope.dimension_count").and_then(|v| v.as_usize());
        let rope_dim = rope_dim_meta
            .filter(|&v| v > 0)
            .or_else(|| {
                rope_dim_arr
                    .as_ref()
                    .and_then(|a| a.iter().copied().filter(|&v| v > 0).max().map(|v| v as usize))
            })
            .unwrap_or(hd)
            .min(hd);

        let rope_type_str = get_meta("rope.type")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let global_no_rope = rope_type_str == "none"
            || rope_type_str == "nope"
            || (rope_dim_meta == Some(0) && rope_dim_arr.is_none());
        let rope_neox = if let Some(MetaVal::Bool(b)) = get_meta("rope.neox") {
            *b
        } else if rope_type_str == "neox" {
            true
        } else if rope_type_str == "norm" || rope_type_str == "normal" {
            false
        } else {
            !matches!(
                arch.as_str(),
                "llama"
                    | "llama4"
                    | "mistral"
                    | "mistral3"
                    | "muse-glimmer"
                    | "muse_glimmer"
                    | "nemochonk"
                    | "deepseek"
                    | "deepseek2"
                    | "deepseek41"
                    | "granite"
                    | "granitehybrid"
                    | "baichuan"
                    | "internlm2"
                    | "command-r"
                    | "cohere2"
                    | "exaone"
                    | "minicpm"
                    | "minicpm3"
                    | "mixtral"
                    | "olmo"
            )
        };

        let act_str = get_meta("feed_forward_activation")
            .or_else(|| get_meta("activation"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let act = if act_str.contains("relu2") || act_str.contains("relu_sq") || arch.contains("nemotron") {
            ActKind::Relu2
        } else if act_str.contains("quick") {
            ActKind::QuickGelu
        } else if act_str.contains("gelu") || arch.starts_with("gemma") || arch == "gpt2" {
            ActKind::Gelu
        } else {
            ActKind::Silu
        };

        let expert_count = get_meta("expert_count").and_then(|v| v.as_usize()).unwrap_or(0);
        let expert_used = get_meta("expert_used_count").and_then(|v| v.as_usize()).unwrap_or(0);
        let expert_gating_func = get_meta("expert_gating_func").and_then(|v| v.as_usize()).unwrap_or(0);
        let expert_gating_sigmoid = expert_gating_func == 2
            || get_meta("expert_gating_func")
                .and_then(|v| v.as_str())
                .map(|s| s.eq_ignore_ascii_case("sigmoid"))
                .unwrap_or(false);
        let expert_weights_scale = get_meta("expert_weights_scale").and_then(|v| v.as_f32()).unwrap_or(1.0);
        let is_muse_glimmer = arch == "muse-glimmer" || arch == "muse_glimmer";
        let embd_norm_w = tensors
            .get("token_embd_norm.weight")
            .filter(|tr| tr.rows * tr.cols == dim)
            .map(|&tr| read_f32_tensor(&raw, tr));
        let embd_norm_b = tensors
            .get("token_embd_norm.bias")
            .filter(|tr| tr.rows * tr.cols == dim)
            .map(|&tr| read_f32_tensor(&raw, tr));
        let embd_norm = is_muse_glimmer || embd_norm_w.is_some();
        let post_norm_eps = if is_muse_glimmer { 1e-8f32 } else { eps };
        let unweighted_v_norm = matches!(get_meta("attention.value_norm"), Some(MetaVal::Bool(true)))
            || arch.starts_with("gemma4");
        let parallel_meta = matches!(get_meta("parallel_residual"), Some(MetaVal::Bool(true)));
        let swa_pattern = get_meta("attention.sliding_window_pattern")
            .and_then(|v| v.as_usize())
            .unwrap_or(0);
        let swa_pattern_arr = match get_meta("attention.sliding_window_pattern") {
            Some(MetaVal::U32Arr(a)) => Some(a.clone()),
            _ => None,
        };
        let emb_scale = if arch.starts_with("gemma") {
            sqrt_f32(dim as f32)
        } else {
            1.0
        };
        let attn_scale_override = get_meta("attention.scale")
            .and_then(|v| v.as_f32())
            .filter(|&v| v.is_finite() && v > 0.0);
        let attn_scale = attn_scale_override.unwrap_or_else(|| 1.0 / sqrt_f32(hd as f32));
        let raw_logit_scale = get_meta("logit_scale").and_then(|v| v.as_f32()).unwrap_or(1.0);
        let logit_scale = if arch.starts_with("granite") && raw_logit_scale > 0.0 && raw_logit_scale != 1.0 {
            1.0 / raw_logit_scale
        } else {
            raw_logit_scale
        };
        let logit_softcap = get_meta("attn_logit_softcapping")
            .or_else(|| get_meta("attention.logit_softcapping"))
            .and_then(|v| v.as_f32())
            .unwrap_or(0.0);
        let final_logit_softcap = get_meta("final_logit_softcapping")
            .and_then(|v| v.as_f32())
            .unwrap_or(0.0);
        let swa_window_default = get_meta("attention.sliding_window")
            .and_then(|v| v.as_usize())
            .unwrap_or(0);

        let out_norm = tensors
            .get("output_norm.weight")
            .map(|&tr| read_f32_tensor(&raw, tr))
            .unwrap_or_else(|| vec![1.0f32; dim]);
        let out_norm_b = tensors
            .get("output_norm.bias")
            .map(|&tr| read_f32_tensor(&raw, tr));
        let lm_head = *tensors.get("output.weight").unwrap_or(&emb);
        if lm_head.cols != dim || lm_head.rows != vocab {
            return Err(format!(
                "Invalid lm_head shape [{}x{}] (expected [{}x{}])",
                lm_head.cols, lm_head.rows, dim, vocab
            ));
        }
        let out_bias = tensors.get("output.bias").map(|&tr| read_f32_tensor(&raw, tr));

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let p = format!("blk.{}", l);
            let get_t = |s: &str| tensors.get(&format!("{}.{}", p, s)).copied();
            let get_v = |s: &str| get_t(s).map(|tr| read_f32_tensor(&raw, tr));

            let wqkv = get_t("attn_qkv.weight");
            let wq = get_t("attn_q.weight");
            let wk = get_t("attn_k.weight");
            let wv = get_t("attn_v.weight");
            let wo = get_t("attn_output.weight");
            let no_attn = wqkv.is_none() && wq.is_none();

            let w_gate = get_t("ffn_gate.weight");
            let w_up = get_t("ffn_up.weight");
            let w_down = get_t("ffn_down.weight");
            let w_gate_up = get_t("ffn_gate_up.weight");
            let moe_router = get_t("ffn_gate_inp.weight");
            let no_ffn = w_up.is_none() && w_gate_up.is_none() && moe_router.is_none();

            let n1 = get_v("attn_norm.weight");
            let n1_b = get_v("attn_norm.bias");
            let mut n2 = get_v("ffn_norm.weight");
            let mut n2_b = get_v("ffn_norm.bias");
            let mut post_attn_n = get_v("post_attention_norm.weight");
            let post_ffn_n = get_v("post_ffw_norm.weight").or_else(|| get_v("post_ffn_norm.weight"));

            // Only treat as Parallel Attn+FFN when BOTH branches exist and (parallel_meta or shared n1 without n2/post_attn_norm)
            let is_parallel = !no_attn
                && !no_ffn
                && (parallel_meta || (n2.is_none() && post_attn_n.is_none() && n1.is_some()));
            // Sequential models using `post_attention_norm` as pre-FFN norm (no `ffn_norm` and NOT post-norm OLMo-2)
            if !no_ffn && n1.is_some() && n2.is_none() && post_ffn_n.is_none() && !is_parallel && post_attn_n.is_some() {
                n2 = post_attn_n.take();
                n2_b = get_v("post_attention_norm.bias");
            }
            let l_heads = heads_arr
                .as_ref()
                .and_then(|a| a.get(l).copied())
                .map(|v| v as usize)
                .filter(|&v| v > 0)
                .unwrap_or(heads);
            let l_kv_heads = kv_heads_arr
                .as_ref()
                .and_then(|a| a.get(l).copied())
                .map(|v| v as usize)
                .filter(|&v| v > 0)
                .unwrap_or(kv_heads)
                .min(l_heads);
            let l_hd = key_len_arr
                .as_ref()
                .and_then(|a| a.get(l).copied())
                .map(|v| v as usize)
                .filter(|&v| v > 0)
                .or_else(|| {
                    wq.filter(|tr| l_heads > 0 && tr.rows % l_heads == 0 && tr.rows / l_heads > 0)
                        .map(|tr| tr.rows / l_heads)
                })
                .or_else(|| {
                    wk.filter(|tr| l_kv_heads > 0 && tr.rows % l_kv_heads == 0 && tr.rows / l_kv_heads > 0)
                        .map(|tr| tr.rows / l_kv_heads)
                })
                .or_else(|| {
                    let tot_h = l_heads + 2 * l_kv_heads;
                    wqkv.filter(|tr| tot_h > 0 && tr.rows % tot_h == 0 && tr.rows / tot_h > 0)
                        .map(|tr| tr.rows / tot_h)
                })
                .unwrap_or(hd);
            let l_is_swa = if let Some(ref arr) = swa_pattern_arr {
                arr.get(l).copied().unwrap_or(0) != 0
            } else if is_muse_glimmer {
                (l % 4) != 3
            } else if swa_pattern > 1 {
                (l + 1) % swa_pattern != 0
            } else if arch.starts_with("gemma2") {
                l % 2 == 0
            } else {
                swa_window_default > 0 && !(no_rope_interval > 0 && (l + 1) % no_rope_interval == 0)
            };
            let l_swa_window = if l_is_swa && swa_window_default > 0 {
                swa_window_default
            } else {
                0
            };
            let l_rope_explicit = rope_dim_arr
                .as_ref()
                .and_then(|a| a.get(l).copied())
                .map(|v| v as usize);
            let l_no_rope = global_no_rope
                || (no_rope_interval > 0 && (l + 1) % no_rope_interval == 0)
                || (is_muse_glimmer && !l_is_swa)
                || l_rope_explicit == Some(0);
            let l_rope_dim = if l_no_rope {
                0
            } else if let Some(rd) = l_rope_explicit.filter(|&v| v > 0) {
                rd.min(l_hd) & !1
            } else if l_is_swa && rope_dim_swa_meta > 0 {
                rope_dim_swa_meta.min(l_hd) & !1
            } else if let Some(rd) = rope_dim_meta.filter(|&v| v > 0) {
                rd.min(l_hd) & !1
            } else {
                l_hd & !1
            };
            let l_attn_scale = attn_scale_override
                .unwrap_or_else(|| 1.0 / sqrt_f32(l_hd.max(1) as f32));
            let w_attn_gate = get_t("attn_gate.weight")
                .filter(|tr| tr.rows == l_heads * l_hd && tr.cols == dim);

            layers.push(BareLayer {
                n1,
                n1_b,
                n2,
                n2_b,
                post_attn_n,
                post_ffn_n,
                q_norm: get_v("attn_q_norm.weight"),
                k_norm: get_v("attn_k_norm.weight"),
                v_norm: get_v("attn_v_norm.weight"),
                wqkv,
                wq,
                wk,
                wv,
                w_attn_gate,
                wo,
                bqkv: get_v("attn_qkv.bias"),
                bq: get_v("attn_q.bias"),
                bk: get_v("attn_k.bias"),
                bv: get_v("attn_v.bias"),
                bo: get_v("attn_output.bias"),
                w_gate,
                w_up,
                w_down,
                w_gate_up,
                b_gate: get_v("ffn_gate.bias"),
                b_up: get_v("ffn_up.bias"),
                b_down: get_v("ffn_down.bias"),
                moe_router,
                moe_router_b: get_v("ffn_gate_inp.bias"),
                moe_probs_b: get_v("exp_probs_b.bias"),
                moe_gate_exps: get_t("ffn_gate_exps.weight"),
                moe_up_exps: get_t("ffn_up_exps.weight"),
                moe_down_exps: get_t("ffn_down_exps.weight"),
                moe_gate_up_exps: get_t("ffn_gate_up_exps.weight"),
                sh_gate: get_t("ffn_gate_shexp.weight"),
                sh_up: get_t("ffn_up_shexp.weight"),
                sh_down: get_t("ffn_down_shexp.weight"),
                sh_shexp_gate: get_v("ffn_gate_inp_shexp.weight"),
                no_attn,
                no_ffn,
                is_parallel,
                no_rope: l_no_rope,
                is_swa: l_is_swa,
                rope_dim: l_rope_dim,
                heads: l_heads,
                kv_heads: l_kv_heads,
                hd: l_hd,
                attn_scale: l_attn_scale,
                swa_window: l_swa_window,
            });
        }

        let max_layer_rope_dim = layers
            .iter()
            .map(|bl| if bl.no_rope { 0 } else { bl.rope_dim.min(bl.hd) })
            .max()
            .unwrap_or(0);
        let rope_dim = (rope_dim.max(max_layer_rope_dim)) & !1;

        // Precompute RoPE cos/sin table in f64
        let half_r = (rope_dim / 2).max(1);
        let mut rope_cos = vec![1.0f32; ctx_limit * half_r];
        let mut rope_sin = vec![0.0f32; ctx_limit * half_r];
        let mut inv_freqs = vec![0.0f64; half_r];
        for i in 0..half_r {
            inv_freqs[i] = 1.0 / pow_f64(rope_base, (2 * i) as f64 / (rope_dim.max(2) as f64));
        }
        for pos in 0..ctx_limit {
            for i in 0..half_r {
                let (s, c) = sincos_f64((pos as f64) * inv_freqs[i]);
                rope_cos[pos * half_r + i] = c as f32;
                rope_sin[pos * half_r + i] = s as f32;
            }
        }

        // Precompute separate SWA RoPE cos/sin table when `rope.freq_base_swa` (or `rope.dimension_count_swa`) differs
        let rope_base_swa = rope_base_swa_opt.unwrap_or(rope_base);
        let max_swa_layer_rope_dim = layers
            .iter()
            .filter(|bl| bl.is_swa && !bl.no_rope)
            .map(|bl| bl.rope_dim.min(bl.hd))
            .max()
            .unwrap_or(0);
        let swa_dim_cand = (if rope_dim_swa_meta > 0 {
            rope_dim_swa_meta.max(max_swa_layer_rope_dim)
        } else if max_swa_layer_rope_dim > 0 {
            max_swa_layer_rope_dim
        } else {
            rope_dim
        }) & !1;
        let has_swa_rope = max_swa_layer_rope_dim > 0
            && swa_dim_cand > 0
            && ((rope_base_swa != rope_base)
                || (rope_dim_swa_meta > 0 && swa_dim_cand != rope_dim));
        let (rope_dim_swa, rope_cos_swa, rope_sin_swa) = if has_swa_rope {
            let half_r_swa = (swa_dim_cand / 2).max(1);
            let mut cs = vec![1.0f32; ctx_limit * half_r_swa];
            let mut ss = vec![0.0f32; ctx_limit * half_r_swa];
            let mut inv_s = vec![0.0f64; half_r_swa];
            for i in 0..half_r_swa {
                inv_s[i] = 1.0 / pow_f64(rope_base_swa, (2 * i) as f64 / (swa_dim_cand.max(2) as f64));
            }
            for pos in 0..ctx_limit {
                for i in 0..half_r_swa {
                    let (s, c) = sincos_f64((pos as f64) * inv_s[i]);
                    cs[pos * half_r_swa + i] = c as f32;
                    ss[pos * half_r_swa + i] = s as f32;
                }
            }
            (swa_dim_cand, cs, ss)
        } else {
            (0, Vec::new(), Vec::new())
        };

        let tok = BareTokenizer::from_meta(&meta, &arch, vocab);
        Ok(Self {
            raw,
            name,
            arch,
            dim,
            ff_dim,
            n_layers,
            heads,
            kv_heads,
            hd,
            vocab,
            ctx_limit,
            eps,
            post_norm_eps,
            embd_norm,
            embd_norm_w,
            embd_norm_b,
            rope_base,
            rope_dim,
            rope_base_swa,
            rope_dim_swa,
            rope_neox,
            act,
            expert_count,
            expert_used,
            expert_gating_sigmoid,
            expert_weights_scale,
            unweighted_v_norm,
            emb_scale,
            attn_scale,
            logit_scale,
            logit_softcap,
            final_logit_softcap,
            emb,
            out_norm,
            out_norm_b,
            lm_head,
            out_bias,
            layers,
            tok,
            rope_cos,
            rope_sin,
            rope_cos_swa,
            rope_sin_swa,
        })
    }

    /// Collect prioritized, shape-validated 2D weight slices `(raw_offset, nbytes, dtype, rows, cols)`
    /// for GPU VRAM staging & `EfiGpuComputeProtocol` upload (Tier 1: dense/attention/router/shared/LM-head;
    /// Tier 2: per-expert MoE 2D slices matching exact `step_with_gpu` runtime dimensions).
    pub fn collect_gpu_tensors(&self) -> Vec<(usize, usize, u32, usize, usize)> {
        let mut out = Vec::new();
        let d = self.dim;
        let push_checked = |list: &mut Vec<(usize, usize, u32, usize, usize)>,
                            tr: TensorRef,
                            exp_rows: usize,
                            exp_cols: usize| {
            let rb = row_bytes(tr.dtype, exp_cols);
            if tr.depth == 1
                && tr.nbytes > 0
                && rb > 0
                && tr.rows == exp_rows
                && tr.cols == exp_cols
                && exp_rows.checked_mul(rb) == Some(tr.nbytes)
            {
                list.push((tr.offset, tr.nbytes, tr.dtype, exp_rows, exp_cols));
            }
        };
        // Tier 1: Always-hot projections (exact runtime dimensions verified)
        push_checked(&mut out, self.lm_head, self.vocab, d);
        for bl in &self.layers {
            let q_dim = bl.heads * bl.hd;
            let kv_dim = bl.kv_heads * bl.hd;
            if let Some(wqkv) = bl.wqkv {
                push_checked(&mut out, wqkv, q_dim + 2 * kv_dim, d);
            }
            if let Some(wq) = bl.wq {
                push_checked(&mut out, wq, q_dim, d);
            }
            if let Some(wk) = bl.wk {
                push_checked(&mut out, wk, kv_dim, d);
            }
            if let Some(wv) = bl.wv {
                push_checked(&mut out, wv, kv_dim, d);
            }
            if let Some(wag) = bl.w_attn_gate {
                push_checked(&mut out, wag, q_dim, d);
            }
            if let Some(wo) = bl.wo {
                push_checked(&mut out, wo, d, q_dim);
            }
            if let (Some(wu), Some(wd)) = (bl.w_up, bl.w_down) {
                let ff_raw = wu.rows;
                push_checked(&mut out, wu, ff_raw, d);
                if let Some(wg) = bl.w_gate {
                    push_checked(&mut out, wg, ff_raw, d);
                    push_checked(&mut out, wd, d, ff_raw);
                } else if ff_raw == 2 * wd.cols {
                    push_checked(&mut out, wd, d, wd.cols);
                } else {
                    push_checked(&mut out, wd, d, ff_raw);
                }
            } else if let (Some(wgu), Some(wd)) = (bl.w_gate_up, bl.w_down) {
                if wgu.rows % 2 == 0 {
                    push_checked(&mut out, wgu, wgu.rows, d);
                    push_checked(&mut out, wd, d, wgu.rows / 2);
                }
            }
            if let Some(router) = bl.moe_router {
                push_checked(&mut out, router, router.rows, d);
            }
            if let (Some(su), Some(sd)) = (bl.sh_up, bl.sh_down) {
                push_checked(&mut out, su, su.rows, d);
                if let Some(sg) = bl.sh_gate {
                    push_checked(&mut out, sg, su.rows, d);
                }
                push_checked(&mut out, sd, d, su.rows);
            }
        }
        // Tier 2: Per-expert 2D slices in 3D MoE tensors
        for bl in &self.layers {
            if let (Some(up_exps), Some(dn_exps)) = (bl.moe_up_exps, bl.moe_down_exps) {
                let eff = up_exps.rows;
                if up_exps.cols == d && dn_exps.rows == d && dn_exps.cols == eff {
                    for (tr, er, ec) in [
                        (Some(up_exps), eff, d),
                        (bl.moe_gate_exps, eff, d),
                        (Some(dn_exps), d, eff),
                    ] {
                        let Some(tr) = tr else { continue };
                        if tr.rows != er || tr.cols != ec {
                            continue;
                        }
                        let rb = row_bytes(tr.dtype, ec);
                        let Some(stride) = er.checked_mul(rb) else { continue };
                        if stride == 0 {
                            continue;
                        }
                        for ei in 0..tr.depth {
                            let Some(off) = ei.checked_mul(stride).and_then(|o| tr.offset.checked_add(o)) else {
                                break;
                            };
                            if off.saturating_add(stride) <= tr.offset.saturating_add(tr.nbytes) {
                                out.push((off, stride, tr.dtype, er, ec));
                            }
                        }
                    }
                }
            } else if let (Some(gu_exps), Some(dn_exps)) = (bl.moe_gate_up_exps, bl.moe_down_exps) {
                let eff2 = gu_exps.rows;
                let eff = eff2 / 2;
                if gu_exps.cols == d && eff2 % 2 == 0 && dn_exps.rows == d && dn_exps.cols == eff {
                    for (tr, er, ec) in [(gu_exps, eff2, d), (dn_exps, d, eff)] {
                        let rb = row_bytes(tr.dtype, ec);
                        let Some(stride) = er.checked_mul(rb) else { continue };
                        if stride == 0 {
                            continue;
                        }
                        for ei in 0..tr.depth {
                            let Some(off) = ei.checked_mul(stride).and_then(|o| tr.offset.checked_add(o)) else {
                                break;
                            };
                            if off.saturating_add(stride) <= tr.offset.saturating_add(tr.nbytes) {
                                out.push((off, stride, tr.dtype, er, ec));
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Stage model weights into the universal multi-GPU VRAM / EFI Compute Protocol manager.
    pub fn stage_into_gpu(&self, gpu: &mut BareGpuManager) {
        let list = self.collect_gpu_tensors();
        gpu.stage_tensors(&self.name, &self.raw, &list);
    }
}

// ── Bare-Metal KV Cache (F32 / Q8) & Session ──

pub struct BareSession {
    pub kv_quant: KvQuant,
    pub pos: usize,
    pub ctx: usize,
    k_f32: Vec<Vec<f32>>,
    v_f32: Vec<Vec<f32>>,
    k_q8: Vec<Vec<i8>>,
    v_q8: Vec<Vec<i8>>,
    k_sc: Vec<Vec<f32>>,
    v_sc: Vec<Vec<f32>>,
    // Scratch buffers (allocated once, zero per-token heap churn!)
    x: Vec<f32>,
    xn: Vec<f32>,
    xn2: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    qkv: Vec<f32>,
    attn_gate: Vec<f32>,
    attn_out: Vec<f32>,
    proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    ffn_out: Vec<f32>,
    ffn_acc: Vec<f32>,
    norm_tmp: Vec<f32>,
    router_logits: Vec<f32>,
    pub logits: Vec<f32>,
    sample_cands: Vec<(usize, f32)>,
    act_scratch: PreparedAct,
    rng: Philox4x32,
}

#[derive(Clone, Copy)]
pub struct GenConfig {
    pub max_tokens: usize,
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
}

impl Default for GenConfig {
    fn default() -> Self {
        Self {
            max_tokens: 128,
            temp: 0.0,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.05,
        }
    }
}

fn apply_norm(x: &[f32], w: &[f32], b: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let n = x.len().min(w.len()).min(out.len());
    if n == 0 {
        for v in out.iter_mut() {
            *v = 0.0;
        }
        return;
    }
    if n < out.len() {
        for v in out[n..].iter_mut() {
            *v = 0.0;
        }
    }
    if let Some(bias) = b {
        let nb = n.min(bias.len());
        let mut mean = 0.0f32;
        for &v in &x[..n] {
            mean += v;
        }
        mean /= n as f32;
        let mut var = 0.0f32;
        for &v in &x[..n] {
            let d = v - mean;
            var += d * d;
        }
        let inv = 1.0 / sqrt_f32(var / (n as f32) + eps);
        for i in 0..n {
            let bi = if i < nb { bias[i] } else { 0.0 };
            out[i] = (x[i] - mean) * inv * w[i] + bi;
        }
    } else {
        let mut ss = 0.0f32;
        for &v in &x[..n] {
            ss += v * v;
        }
        let inv = 1.0 / sqrt_f32(ss / (n as f32) + eps);
        for i in 0..n {
            out[i] = x[i] * inv * w[i];
        }
    }
}

fn apply_act(act: ActKind, x: f32) -> f32 {
    match act {
        ActKind::Silu => silu_f32(x),
        ActKind::Gelu => gelu_tanh_f32(x),
        ActKind::Relu2 => relu2_f32(x),
        ActKind::QuickGelu => quick_gelu_f32(x),
    }
}

fn apply_rope(
    vec: &mut [f32],
    n_heads: usize,
    hd: usize,
    rope_dim: usize,
    neox: bool,
    cos: &[f32],
    sin: &[f32],
) {
    if hd < 2 {
        return;
    }
    let pairs = (rope_dim.min(hd) / 2).min(cos.len()).min(sin.len());
    if pairs == 0 {
        return;
    }
    let heads = n_heads.min(vec.len() / hd);
    for h in 0..heads {
        let base = h * hd;
        if neox {
            for i in 0..pairs {
                let x0 = vec[base + i];
                let x1 = vec[base + pairs + i];
                let c = cos[i];
                let s = sin[i];
                vec[base + i] = x0 * c - x1 * s;
                vec[base + pairs + i] = x0 * s + x1 * c;
            }
        } else {
            for i in 0..pairs {
                let x0 = vec[base + i * 2];
                let x1 = vec[base + i * 2 + 1];
                let c = cos[i];
                let s = sin[i];
                vec[base + i * 2] = x0 * c - x1 * s;
                vec[base + i * 2 + 1] = x0 * s + x1 * c;
            }
        }
    }
}

fn try_alloc_vec<T: Clone>(len: usize, val: T) -> Result<Vec<T>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| format!("Out of physical RAM allocating {} elements", len))?;
    v.resize(len, val);
    Ok(v)
}

impl BareSession {
    pub fn try_new(m: &BareModel, kv_quant: KvQuant) -> Result<Self, String> {
        let ctx = m.ctx_limit;
        let nl = m.n_layers;
        let mut k_f32 = Vec::with_capacity(nl);
        let mut v_f32 = Vec::with_capacity(nl);
        let mut k_q8 = Vec::with_capacity(nl);
        let mut v_q8 = Vec::with_capacity(nl);
        let mut k_sc = Vec::with_capacity(nl);
        let mut v_sc = Vec::with_capacity(nl);
        for l in 0..nl {
            let kv_dim = m.layers[l].kv_heads.saturating_mul(m.layers[l].hd);
            let kv_elems = ctx
                .checked_mul(kv_dim)
                .ok_or_else(|| String::from("KV cache size overflow"))?;
            let sc_elems = ctx
                .checked_mul(m.layers[l].kv_heads)
                .ok_or_else(|| String::from("KV scale size overflow"))?;
            if m.layers[l].no_attn {
                k_f32.push(Vec::new());
                v_f32.push(Vec::new());
                k_q8.push(Vec::new());
                v_q8.push(Vec::new());
                k_sc.push(Vec::new());
                v_sc.push(Vec::new());
            } else if kv_quant == KvQuant::F32 {
                k_f32.push(try_alloc_vec(kv_elems, 0.0f32)?);
                v_f32.push(try_alloc_vec(kv_elems, 0.0f32)?);
                k_q8.push(Vec::new());
                v_q8.push(Vec::new());
                k_sc.push(Vec::new());
                v_sc.push(Vec::new());
            } else {
                k_f32.push(Vec::new());
                v_f32.push(Vec::new());
                k_q8.push(try_alloc_vec(kv_elems, 0i8)?);
                v_q8.push(try_alloc_vec(kv_elems, 0i8)?);
                k_sc.push(try_alloc_vec(sc_elems, 0.0f32)?);
                v_sc.push(try_alloc_vec(sc_elems, 0.0f32)?);
            }
        }
        let max_q = m
            .layers
            .iter()
            .map(|bl| bl.heads.saturating_mul(bl.hd))
            .max()
            .unwrap_or(m.heads * m.hd)
            .max(m.heads * m.hd);
        let max_kv = m
            .layers
            .iter()
            .map(|bl| bl.kv_heads.saturating_mul(bl.hd))
            .max()
            .unwrap_or(m.kv_heads * m.hd)
            .max(m.kv_heads * m.hd);
        let max_ff = m.ff_dim.max(m.dim);
        Ok(Self {
            kv_quant,
            pos: 0,
            ctx,
            k_f32,
            v_f32,
            k_q8,
            v_q8,
            k_sc,
            v_sc,
            x: try_alloc_vec(m.dim, 0.0f32)?,
            xn: try_alloc_vec(m.dim, 0.0f32)?,
            xn2: try_alloc_vec(m.dim, 0.0f32)?,
            q: try_alloc_vec(max_q, 0.0f32)?,
            k: try_alloc_vec(max_kv, 0.0f32)?,
            v: try_alloc_vec(max_kv, 0.0f32)?,
            qkv: try_alloc_vec(max_q.saturating_add(max_kv.saturating_mul(2)), 0.0f32)?,
            attn_gate: try_alloc_vec(max_q, 0.0f32)?,
            attn_out: try_alloc_vec(max_q, 0.0f32)?,
            proj: try_alloc_vec(m.dim, 0.0f32)?,
            gate: try_alloc_vec(max_ff.saturating_mul(2), 0.0f32)?,
            up: try_alloc_vec(max_ff, 0.0f32)?,
            ffn_out: try_alloc_vec(m.dim, 0.0f32)?,
            ffn_acc: try_alloc_vec(m.dim, 0.0f32)?,
            norm_tmp: try_alloc_vec(m.dim, 0.0f32)?,
            router_logits: try_alloc_vec(m.expert_count.max(1), 0.0f32)?,
            logits: try_alloc_vec(m.vocab, 0.0f32)?,
            sample_cands: Vec::with_capacity(128),
            act_scratch: PreparedAct::new(),
            rng: Philox4x32::new(0x5EED_BEEF_CAFE_BABE),
        })
    }

    pub fn new(m: &BareModel, kv_quant: KvQuant) -> Self {
        Self::try_new(m, kv_quant).expect("BareSession allocation failed")
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Execute one autoregressive token step on bare-metal CPU+SMP.
    pub fn step(&mut self, m: &BareModel, pool: &MpPool, token_id: u32, compute_logits: bool, use_avx2: bool, use_f16c: bool) {
        self.step_with_gpu(m, pool, None, token_id, compute_logits, use_avx2, use_f16c);
    }

    /// Execute one autoregressive token step using the universal multi-vendor GPU engine + SMP pool.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_gpu(
        &mut self,
        m: &BareModel,
        pool: &MpPool,
        mut gpu: Option<&mut BareGpuManager>,
        token_id: u32,
        compute_logits: bool,
        use_avx2: bool,
        use_f16c: bool,
    ) {
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        fn dispatch_mv(
            gpu: &mut Option<&mut BareGpuManager>,
            pool: &MpPool,
            raw: &[u8],
            off: usize,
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
            if let Some(g) = gpu.as_deref_mut() {
                g.matvec(pool, raw, off, nbytes, dtype, rows, cols, x, out, act, use_avx2, use_f16c);
            } else if off.checked_add(nbytes).map_or(false, |end| end <= raw.len()) {
                matvec_bare(pool, dtype, &raw[off..off + nbytes], rows, cols, x, out, act, use_avx2, use_f16c);
            } else {
                for v in out.iter_mut() { *v = 0.0; }
            }
        }

        if self.pos >= self.ctx {
            return;
        }
        let tid = (token_id as usize).min(m.vocab.saturating_sub(1));
        let emb_rb = row_bytes(m.emb.dtype, m.dim);
        let emb_off = m.emb.offset.saturating_add(tid.saturating_mul(emb_rb));
        if emb_off.checked_add(emb_rb).map_or(false, |end| end <= m.raw.len()) {
            dequant_row(m.emb.dtype, &m.raw[emb_off..emb_off + emb_rb], m.dim, &mut self.x);
        } else {
            for v in self.x.iter_mut() { *v = 0.0; }
        }
        if m.emb_scale != 1.0 {
            for v in self.x.iter_mut() {
                *v *= m.emb_scale;
            }
        }
        if let Some(ref enw) = m.embd_norm_w {
            self.norm_tmp.copy_from_slice(&self.x);
            apply_norm(&self.norm_tmp, enw, m.embd_norm_b.as_deref(), m.eps, &mut self.x);
        } else if m.embd_norm && m.dim > 0 {
            let mut ss = 0.0f32;
            for &v in &self.x {
                ss += v * v;
            }
            let inv = 1.0 / sqrt_f32(ss / (m.dim as f32) + m.eps);
            for v in self.x.iter_mut() {
                *v *= inv;
            }
        }

        let pos = self.pos;
        let half_r = (m.rope_dim / 2).max(1);
        let cos = &m.rope_cos[pos * half_r..(pos + 1) * half_r];
        let sin = &m.rope_sin[pos * half_r..(pos + 1) * half_r];
        let half_r_swa = (m.rope_dim_swa / 2).max(1);

        for l in 0..m.n_layers {
            let bl = &m.layers[l];
            let d = m.dim;
            let q_dim = bl.heads * bl.hd;
            let kv_dim = bl.kv_heads * bl.hd;

            if let Some(ref w) = bl.n1 {
                apply_norm(&self.x, w, bl.n1_b.as_deref(), m.eps, &mut self.xn);
            } else {
                self.xn.copy_from_slice(&self.x);
            }

            // 1. Attention
            if !bl.no_attn {
                if let Some(wqkv) = bl.wqkv {
                    let tot = q_dim + 2 * kv_dim;
                    dispatch_mv(&mut gpu, pool, &m.raw, wqkv.offset, wqkv.nbytes, wqkv.dtype, tot, d, &self.xn, &mut self.qkv[..tot], &mut self.act_scratch, use_avx2, use_f16c);
                    if let Some(ref b) = bl.bqkv {
                        for i in 0..tot.min(b.len()) {
                            self.qkv[i] += b[i];
                        }
                    }
                    self.q[..q_dim].copy_from_slice(&self.qkv[..q_dim]);
                    self.k[..kv_dim].copy_from_slice(&self.qkv[q_dim..q_dim + kv_dim]);
                    self.v[..kv_dim].copy_from_slice(&self.qkv[q_dim + kv_dim..tot]);
                } else {
                    if let Some(wq) = bl.wq {
                        dispatch_mv(&mut gpu, pool, &m.raw, wq.offset, wq.nbytes, wq.dtype, q_dim, d, &self.xn, &mut self.q[..q_dim], &mut self.act_scratch, use_avx2, use_f16c);
                    }
                    if let Some(ref b) = bl.bq {
                        for i in 0..q_dim.min(b.len()) {
                            self.q[i] += b[i];
                        }
                    }
                    if let Some(wk) = bl.wk {
                        dispatch_mv(&mut gpu, pool, &m.raw, wk.offset, wk.nbytes, wk.dtype, kv_dim, d, &self.xn, &mut self.k[..kv_dim], &mut self.act_scratch, use_avx2, use_f16c);
                    } else {
                        for v in self.k[..kv_dim].iter_mut() { *v = 0.0; }
                    }
                    if let Some(ref b) = bl.bk {
                        for i in 0..kv_dim.min(b.len()) {
                            self.k[i] += b[i];
                        }
                    }
                    if let Some(wv) = bl.wv {
                        dispatch_mv(&mut gpu, pool, &m.raw, wv.offset, wv.nbytes, wv.dtype, kv_dim, d, &self.xn, &mut self.v[..kv_dim], &mut self.act_scratch, use_avx2, use_f16c);
                        if let Some(ref b) = bl.bv {
                            for i in 0..kv_dim.min(b.len()) {
                                self.v[i] += b[i];
                            }
                        }
                    } else {
                        // Tied V = K structurally (inherits K + bk!)
                        self.v[..kv_dim].copy_from_slice(&self.k[..kv_dim]);
                        if let Some(ref b) = bl.bv {
                            for i in 0..kv_dim.min(b.len()) {
                                self.v[i] += b[i];
                            }
                        }
                    }
                }

                // Per-head or full-width QK-Norm & V-Norm
                if let Some(ref qn) = bl.q_norm {
                    if qn.len() == bl.hd {
                        for h in 0..bl.heads {
                            let s = &mut self.q[h * bl.hd..(h + 1) * bl.hd];
                            let mut ss = 0.0f32;
                            for &v in s.iter() { ss += v * v; }
                            let inv = 1.0 / sqrt_f32(ss / bl.hd as f32 + m.eps);
                            for i in 0..bl.hd { s[i] *= inv * qn[i]; }
                        }
                    } else if qn.len() == q_dim {
                        let mut ss = 0.0f32;
                        for &v in &self.q[..q_dim] { ss += v * v; }
                        let inv = 1.0 / sqrt_f32(ss / q_dim as f32 + m.eps);
                        for i in 0..q_dim { self.q[i] *= inv * qn[i]; }
                    }
                }
                if let Some(ref kn) = bl.k_norm {
                    if kn.len() == bl.hd {
                        for h in 0..bl.kv_heads {
                            let s = &mut self.k[h * bl.hd..(h + 1) * bl.hd];
                            let mut ss = 0.0f32;
                            for &v in s.iter() { ss += v * v; }
                            let inv = 1.0 / sqrt_f32(ss / bl.hd as f32 + m.eps);
                            for i in 0..bl.hd { s[i] *= inv * kn[i]; }
                        }
                    } else if kn.len() == kv_dim {
                        let mut ss = 0.0f32;
                        for &v in &self.k[..kv_dim] { ss += v * v; }
                        let inv = 1.0 / sqrt_f32(ss / kv_dim as f32 + m.eps);
                        for i in 0..kv_dim { self.k[i] *= inv * kn[i]; }
                    }
                }
                if let Some(ref vn) = bl.v_norm {
                    if vn.len() == bl.hd {
                        for h in 0..bl.kv_heads {
                            let s = &mut self.v[h * bl.hd..(h + 1) * bl.hd];
                            let mut ss = 0.0f32;
                            for &v in s.iter() { ss += v * v; }
                            let inv = 1.0 / sqrt_f32(ss / bl.hd as f32 + m.eps);
                            for i in 0..bl.hd { s[i] *= inv * vn[i]; }
                        }
                    } else if vn.len() == kv_dim {
                        let mut ss = 0.0f32;
                        for &v in &self.v[..kv_dim] { ss += v * v; }
                        let inv = 1.0 / sqrt_f32(ss / kv_dim as f32 + m.eps);
                        for i in 0..kv_dim { self.v[i] *= inv * vn[i]; }
                    }
                } else if m.unweighted_v_norm {
                    for h in 0..bl.kv_heads {
                        let s = &mut self.v[h * bl.hd..(h + 1) * bl.hd];
                        let mut ss = 0.0f32;
                        for &v in s.iter() { ss += v * v; }
                        let inv = 1.0 / sqrt_f32(ss / bl.hd as f32 + m.eps);
                        for i in 0..bl.hd { s[i] *= inv; }
                    }
                }

                // RoPE (skipped on NoPE layers; uses per-layer rope_dim clamped to bl.hd and SWA RoPE when active)
                let l_rdim = bl.rope_dim.min(bl.hd);
                if !bl.no_rope && l_rdim > 0 {
                    let (l_cos, l_sin) = if bl.is_swa && !m.rope_cos_swa.is_empty() {
                        (
                            &m.rope_cos_swa[pos * half_r_swa..(pos + 1) * half_r_swa],
                            &m.rope_sin_swa[pos * half_r_swa..(pos + 1) * half_r_swa],
                        )
                    } else {
                        (cos, sin)
                    };
                    apply_rope(&mut self.q[..q_dim], bl.heads, bl.hd, l_rdim, m.rope_neox, l_cos, l_sin);
                    apply_rope(&mut self.k[..kv_dim], bl.kv_heads, bl.hd, l_rdim, m.rope_neox, l_cos, l_sin);
                }

                // Store KV
                if self.kv_quant == KvQuant::F32 {
                    self.k_f32[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&self.k[..kv_dim]);
                    self.v_f32[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&self.v[..kv_dim]);
                } else {
                    for h in 0..bl.kv_heads {
                        let ks = &self.k[h * bl.hd..(h + 1) * bl.hd];
                        let vs = &self.v[h * bl.hd..(h + 1) * bl.hd];
                        let mut kmax = 0.0f32;
                        let mut vmax = 0.0f32;
                        for i in 0..bl.hd {
                            let ak = abs_f32(ks[i]);
                            if ak > kmax { kmax = ak; }
                            let av = abs_f32(vs[i]);
                            if av > vmax { vmax = av; }
                        }
                        let k_valid = kmax > 1e-30 && kmax.is_finite();
                        let v_valid = vmax > 1e-30 && vmax.is_finite();
                        let ksc = if k_valid { kmax / 127.0 } else { 0.0 };
                        let vsc = if v_valid { vmax / 127.0 } else { 0.0 };
                        let ik = if k_valid { 127.0 / kmax } else { 0.0 };
                        let iv = if v_valid { 127.0 / vmax } else { 0.0 };
                        self.k_sc[l][pos * bl.kv_heads + h] = ksc;
                        self.v_sc[l][pos * bl.kv_heads + h] = vsc;
                        let base = pos * kv_dim + h * bl.hd;
                        for i in 0..bl.hd {
                            self.k_q8[l][base + i] = (round_f32(ks[i] * ik) as i32).clamp(-127, 127) as i8;
                            self.v_q8[l][base + i] = (round_f32(vs[i] * iv) as i32).clamp(-127, 127) as i8;
                        }
                    }
                }

                // Single-Pass FlashAttention-2 Online Softmax across [t_start..=pos]
                let t_start = if bl.swa_window > 0 && pos >= bl.swa_window {
                    pos + 1 - bl.swa_window
                } else {
                    0
                };
                let gqa = (bl.heads / bl.kv_heads.max(1)).max(1);
                for h in 0..bl.heads {
                    let kvh = (h / gqa).min(bl.kv_heads.saturating_sub(1));
                    let qh = &self.q[h * bl.hd..(h + 1) * bl.hd];
                    let out_h = &mut self.attn_out[h * bl.hd..(h + 1) * bl.hd];
                    for v in out_h.iter_mut() { *v = 0.0; }
                    let mut m_max = f32::NEG_INFINITY;
                    let mut l_sum = 0.0f32;
                    for t in t_start..=pos {
                        let base = t * kv_dim + kvh * bl.hd;
                        let mut score = if self.kv_quant == KvQuant::F32 {
                            dot_f32_fast(qh, &self.k_f32[l][base..base + bl.hd], use_avx2)
                        } else {
                            let ksc = self.k_sc[l][t * bl.kv_heads + kvh];
                            dot_f32_i8_fast(qh, &self.k_q8[l][base..base + bl.hd], use_avx2) * ksc
                        };
                        score *= bl.attn_scale;
                        if m.logit_softcap > 0.0 {
                            score = tanh_f32(score / m.logit_softcap) * m.logit_softcap;
                        }
                        if !score.is_finite() {
                            continue;
                        }
                        let new_m = if score > m_max { score } else { m_max };
                        let alpha = if l_sum > 0.0 { exp_f32(m_max - new_m) } else { 0.0 };
                        let p = exp_f32(score - new_m);
                        l_sum = l_sum * alpha + p;
                        m_max = new_m;
                        if self.kv_quant == KvQuant::F32 {
                            axpy_alpha_f32_fast(out_h, alpha, p, &self.v_f32[l][base..base + bl.hd], use_avx2);
                        } else {
                            let vsc = self.v_sc[l][t * bl.kv_heads + kvh];
                            axpy_alpha_i8_fast(out_h, alpha, p * vsc, &self.v_q8[l][base..base + bl.hd], use_avx2);
                        }
                    }
                    let inv_l = if l_sum > 0.0 { 1.0 / l_sum } else { 0.0 };
                    for i in 0..bl.hd { out_h[i] *= inv_l; }
                }

                if let Some(wag) = bl.w_attn_gate {
                    dispatch_mv(
                        &mut gpu,
                        pool,
                        &m.raw,
                        wag.offset,
                        wag.nbytes,
                        wag.dtype,
                        q_dim,
                        d,
                        &self.xn,
                        &mut self.attn_gate[..q_dim],
                        &mut self.act_scratch,
                        use_avx2,
                        use_f16c,
                    );
                    for i in 0..q_dim {
                        self.attn_out[i] *= 1.0 / (1.0 + exp_f32(-self.attn_gate[i]));
                    }
                }

                if let Some(wo) = bl.wo {
                    dispatch_mv(&mut gpu, pool, &m.raw, wo.offset, wo.nbytes, wo.dtype, d, q_dim, &self.attn_out[..q_dim], &mut self.proj, &mut self.act_scratch, use_avx2, use_f16c);
                    if let Some(ref b) = bl.bo {
                        for i in 0..d.min(b.len()) { self.proj[i] += b[i]; }
                    }
                } else {
                    for v in self.proj.iter_mut() { *v = 0.0; }
                }
                if let Some(ref pan) = bl.post_attn_n {
                    self.norm_tmp.copy_from_slice(&self.proj);
                    apply_norm(&self.norm_tmp, pan, None, m.post_norm_eps, &mut self.proj);
                }
                if !bl.is_parallel {
                    for i in 0..d { self.x[i] += self.proj[i]; }
                }
            }

            // 2. Feed-Forward / Sparse MoE
            if !bl.no_ffn {
                if bl.is_parallel {
                    if let Some(ref w2) = bl.n2 {
                        apply_norm(&self.x, w2, bl.n2_b.as_deref(), m.eps, &mut self.xn2);
                    } else {
                        self.xn2.copy_from_slice(&self.xn);
                    }
                } else if let Some(ref w2) = bl.n2 {
                    apply_norm(&self.x, w2, bl.n2_b.as_deref(), m.eps, &mut self.xn2);
                } else {
                    self.xn2.copy_from_slice(&self.x);
                }

                for v in self.ffn_acc.iter_mut() { *v = 0.0; }

                // Sparse MoE branch
                if let Some(router) = bl.moe_router {
                    let n_exp = router.rows;
                    let top_k = m.expert_used.max(1).min(n_exp);
                    if self.router_logits.len() < n_exp {
                        self.router_logits.resize(n_exp, 0.0);
                    }
                    dispatch_mv(&mut gpu, pool, &m.raw, router.offset, router.nbytes, router.dtype, n_exp, d, &self.xn2, &mut self.router_logits[..n_exp], &mut self.act_scratch, use_avx2, use_f16c);
                    if let Some(ref rb) = bl.moe_router_b {
                        for i in 0..n_exp.min(rb.len()) { self.router_logits[i] += rb[i]; }
                    }
                    // Sigmoid routing when expert_gating_func==sigmoid or exp_probs_b is present, else Softmax
                    let use_sigmoid = m.expert_gating_sigmoid || bl.moe_probs_b.is_some();
                    if use_sigmoid {
                        for i in 0..n_exp {
                            self.router_logits[i] = 1.0 / (1.0 + exp_f32(-self.router_logits[i]));
                        }
                    } else {
                        let mut max_l = f32::NEG_INFINITY;
                        for &v in &self.router_logits[..n_exp] {
                            if v.is_finite() && v > max_l { max_l = v; }
                        }
                        if !max_l.is_finite() { max_l = 0.0; }
                        let mut sum_e = 0.0f32;
                        for i in 0..n_exp {
                            let ev = if self.router_logits[i].is_finite() {
                                exp_f32(self.router_logits[i] - max_l)
                            } else {
                                0.0
                            };
                            self.router_logits[i] = ev;
                            sum_e += ev;
                        }
                        if sum_e > 0.0 {
                            for i in 0..n_exp { self.router_logits[i] /= sum_e; }
                        }
                    }
                    let mut sel: Vec<(usize, f32)> = Vec::with_capacity(top_k);
                    let mut used_mask = vec![false; n_exp];
                    for _ in 0..top_k {
                        let mut best_i: Option<usize> = None;
                        let mut best_s = f32::NEG_INFINITY;
                        for i in 0..n_exp {
                            if used_mask[i] { continue; }
                            let sc = self.router_logits[i] + bl.moe_probs_b.as_ref().and_then(|b| b.get(i).copied()).unwrap_or(0.0);
                            if sc.is_finite() && (best_i.is_none() || sc > best_s) {
                                best_s = sc;
                                best_i = Some(i);
                            }
                        }
                        let Some(bi) = best_i else { break; };
                        used_mask[bi] = true;
                        sel.push((bi, self.router_logits[bi]));
                    }
                    let wsum: f32 = sel.iter().map(|p| p.1).sum();
                    if wsum > 0.0 {
                        for p in sel.iter_mut() { p.1 = (p.1 / wsum) * m.expert_weights_scale; }
                    }
                    if let (Some(up_exps), Some(dn_exps)) = (bl.moe_up_exps, bl.moe_down_exps) {
                        let eff = up_exps.rows;
                        if up_exps.cols == d && dn_exps.rows == d && dn_exps.cols == eff {
                            if self.gate.len() < eff { self.gate.resize(eff, 0.0); }
                            if self.up.len() < eff { self.up.resize(eff, 0.0); }
                            let up_stride = eff.checked_mul(row_bytes(up_exps.dtype, d)).unwrap_or(0);
                            let dn_stride = d.checked_mul(row_bytes(dn_exps.dtype, eff)).unwrap_or(0);
                            let gt_stride = bl.moe_gate_exps
                                .filter(|g| g.cols == d && g.rows == eff)
                                .and_then(|g| eff.checked_mul(row_bytes(g.dtype, d)))
                                .unwrap_or(0);
                            for (ei, ew) in sel {
                                if ei >= up_exps.depth || ei >= dn_exps.depth || up_stride == 0 || dn_stride == 0 {
                                    continue;
                                }
                                let (Some(u_off), Some(d_off)) = (
                                    ei.checked_mul(up_stride).and_then(|o| up_exps.offset.checked_add(o)),
                                    ei.checked_mul(dn_stride).and_then(|o| dn_exps.offset.checked_add(o)),
                                ) else {
                                    continue;
                                };
                                let u_end = u_off.checked_add(up_stride).unwrap_or(usize::MAX);
                                let d_end = d_off.checked_add(dn_stride).unwrap_or(usize::MAX);
                                if u_end > up_exps.offset + up_exps.nbytes || d_end > dn_exps.offset + dn_exps.nbytes {
                                    continue;
                                }
                                dispatch_mv(&mut gpu, pool, &m.raw, u_off, up_stride, up_exps.dtype, eff, d, &self.xn2, &mut self.up[..eff], &mut self.act_scratch, use_avx2, use_f16c);
                                if let Some(gt_exps) = bl.moe_gate_exps {
                                    if ei >= gt_exps.depth || gt_stride == 0 {
                                        continue;
                                    }
                                    let Some(g_off) = ei.checked_mul(gt_stride).and_then(|o| gt_exps.offset.checked_add(o)) else {
                                        continue;
                                    };
                                    let g_end = g_off.checked_add(gt_stride).unwrap_or(usize::MAX);
                                    if g_end > gt_exps.offset + gt_exps.nbytes {
                                        continue;
                                    }
                                    dispatch_mv(&mut gpu, pool, &m.raw, g_off, gt_stride, gt_exps.dtype, eff, d, &self.xn2, &mut self.gate[..eff], &mut self.act_scratch, use_avx2, use_f16c);
                                    for i in 0..eff { self.gate[i] = apply_act(m.act, self.gate[i]) * self.up[i]; }
                                } else {
                                    for i in 0..eff { self.gate[i] = apply_act(m.act, self.up[i]); }
                                }
                                dispatch_mv(&mut gpu, pool, &m.raw, d_off, dn_stride, dn_exps.dtype, d, eff, &self.gate[..eff], &mut self.ffn_out, &mut self.act_scratch, use_avx2, use_f16c);
                                for i in 0..d { self.ffn_acc[i] += ew * self.ffn_out[i]; }
                            }
                        }
                    } else if let (Some(gu_exps), Some(dn_exps)) = (bl.moe_gate_up_exps, bl.moe_down_exps) {
                        // Fused gate+up MoE experts (`ffn_gate_up_exps.weight`, Llama-4/Gemma-4/Qwen3)
                        let eff2 = gu_exps.rows;
                        let eff = eff2 / 2;
                        if gu_exps.cols == d && eff2 % 2 == 0 && dn_exps.rows == d && dn_exps.cols == eff {
                            if self.gate.len() < eff2 { self.gate.resize(eff2, 0.0); }
                            let gu_stride = eff2.checked_mul(row_bytes(gu_exps.dtype, d)).unwrap_or(0);
                            let dn_stride = d.checked_mul(row_bytes(dn_exps.dtype, eff)).unwrap_or(0);
                            for (ei, ew) in sel {
                                if ei >= gu_exps.depth || ei >= dn_exps.depth || gu_stride == 0 || dn_stride == 0 {
                                    continue;
                                }
                                let (Some(gu_off), Some(d_off)) = (
                                    ei.checked_mul(gu_stride).and_then(|o| gu_exps.offset.checked_add(o)),
                                    ei.checked_mul(dn_stride).and_then(|o| dn_exps.offset.checked_add(o)),
                                ) else {
                                    continue;
                                };
                                let gu_end = gu_off.checked_add(gu_stride).unwrap_or(usize::MAX);
                                let d_end = d_off.checked_add(dn_stride).unwrap_or(usize::MAX);
                                if gu_end > gu_exps.offset + gu_exps.nbytes || d_end > dn_exps.offset + dn_exps.nbytes {
                                    continue;
                                }
                                dispatch_mv(&mut gpu, pool, &m.raw, gu_off, gu_stride, gu_exps.dtype, eff2, d, &self.xn2, &mut self.gate[..eff2], &mut self.act_scratch, use_avx2, use_f16c);
                                for i in 0..eff {
                                    self.gate[i] = apply_act(m.act, self.gate[i]) * self.gate[eff + i];
                                }
                                dispatch_mv(&mut gpu, pool, &m.raw, d_off, dn_stride, dn_exps.dtype, d, eff, &self.gate[..eff], &mut self.ffn_out, &mut self.act_scratch, use_avx2, use_f16c);
                                for i in 0..d { self.ffn_acc[i] += ew * self.ffn_out[i]; }
                            }
                        }
                    }
                    // Shared expert
                    if let (Some(su), Some(sd)) = (bl.sh_up, bl.sh_down) {
                        let sff = su.rows;
                        if self.gate.len() < sff { self.gate.resize(sff, 0.0); }
                        if self.up.len() < sff { self.up.resize(sff, 0.0); }
                        dispatch_mv(&mut gpu, pool, &m.raw, su.offset, su.nbytes, su.dtype, sff, d, &self.xn2, &mut self.up[..sff], &mut self.act_scratch, use_avx2, use_f16c);
                        if let Some(sg) = bl.sh_gate {
                            dispatch_mv(&mut gpu, pool, &m.raw, sg.offset, sg.nbytes, sg.dtype, sff, d, &self.xn2, &mut self.gate[..sff], &mut self.act_scratch, use_avx2, use_f16c);
                            for i in 0..sff { self.gate[i] = apply_act(m.act, self.gate[i]) * self.up[i]; }
                        } else {
                            for i in 0..sff { self.gate[i] = apply_act(m.act, self.up[i]); }
                        }
                        dispatch_mv(&mut gpu, pool, &m.raw, sd.offset, sd.nbytes, sd.dtype, d, sff, &self.gate[..sff], &mut self.ffn_out, &mut self.act_scratch, use_avx2, use_f16c);
                        let mut sh_scale = 1.0f32;
                        if let Some(ref sw) = bl.sh_shexp_gate {
                            let mut s = 0.0f32;
                            for i in 0..d.min(sw.len()) { s += self.xn2[i] * sw[i]; }
                            sh_scale = 1.0 / (1.0 + exp_f32(-s));
                        }
                        for i in 0..d { self.ffn_acc[i] += sh_scale * self.ffn_out[i]; }
                    }
                }

                // Dense FFN branch (also supports Dual-Branch MoE+Dense & Phi-3/4 fused ffn_up!)
                if let (Some(wu), Some(wd)) = (bl.w_up, bl.w_down) {
                    let ff_raw = wu.rows;
                    if self.gate.len() < ff_raw { self.gate.resize(ff_raw, 0.0); }
                    if self.up.len() < ff_raw { self.up.resize(ff_raw, 0.0); }
                    dispatch_mv(&mut gpu, pool, &m.raw, wu.offset, wu.nbytes, wu.dtype, ff_raw, d, &self.xn2, &mut self.up[..ff_raw], &mut self.act_scratch, use_avx2, use_f16c);
                    if let Some(ref bu) = bl.b_up {
                        for i in 0..ff_raw.min(bu.len()) { self.up[i] += bu[i]; }
                    }
                    let ff_down = if let Some(wg) = bl.w_gate {
                        dispatch_mv(&mut gpu, pool, &m.raw, wg.offset, wg.nbytes, wg.dtype, ff_raw, d, &self.xn2, &mut self.gate[..ff_raw], &mut self.act_scratch, use_avx2, use_f16c);
                        if let Some(ref bg) = bl.b_gate {
                            for i in 0..ff_raw.min(bg.len()) { self.gate[i] += bg[i]; }
                        }
                        for i in 0..ff_raw { self.gate[i] = apply_act(m.act, self.gate[i]) * self.up[i]; }
                        ff_raw
                    } else if ff_raw == 2 * wd.cols {
                        // Fused Gate+Up stored under ffn_up.weight (Phi-3 / Phi-3.5 / Phi-4)
                        let half = wd.cols;
                        for i in 0..half {
                            self.gate[i] = apply_act(m.act, self.up[i]) * self.up[half + i];
                        }
                        half
                    } else {
                        let non_gated_act = if m.act == ActKind::Silu { ActKind::Gelu } else { m.act };
                        for i in 0..ff_raw { self.gate[i] = apply_act(non_gated_act, self.up[i]); }
                        ff_raw
                    };
                    dispatch_mv(&mut gpu, pool, &m.raw, wd.offset, wd.nbytes, wd.dtype, d, ff_down, &self.gate[..ff_down], &mut self.ffn_out, &mut self.act_scratch, use_avx2, use_f16c);
                    if let Some(ref bd) = bl.b_down {
                        for i in 0..d.min(bd.len()) { self.ffn_out[i] += bd[i]; }
                    }
                    for i in 0..d { self.ffn_acc[i] += self.ffn_out[i]; }
                } else if let (Some(wgu), Some(wd)) = (bl.w_gate_up, bl.w_down) {
                    let ff2 = wgu.rows;
                    let ff = ff2 / 2;
                    if self.gate.len() < ff2 { self.gate.resize(ff2, 0.0); }
                    dispatch_mv(&mut gpu, pool, &m.raw, wgu.offset, wgu.nbytes, wgu.dtype, ff2, d, &self.xn2, &mut self.gate[..ff2], &mut self.act_scratch, use_avx2, use_f16c);
                    for i in 0..ff {
                        self.gate[i] = apply_act(m.act, self.gate[i]) * self.gate[ff + i];
                    }
                    dispatch_mv(&mut gpu, pool, &m.raw, wd.offset, wd.nbytes, wd.dtype, d, ff, &self.gate[..ff], &mut self.ffn_out, &mut self.act_scratch, use_avx2, use_f16c);
                    if let Some(ref bd) = bl.b_down {
                        for i in 0..d.min(bd.len()) { self.ffn_out[i] += bd[i]; }
                    }
                    for i in 0..d { self.ffn_acc[i] += self.ffn_out[i]; }
                }

                if let Some(ref pfn) = bl.post_ffn_n {
                    self.norm_tmp.copy_from_slice(&self.ffn_acc);
                    apply_norm(&self.norm_tmp, pfn, None, m.post_norm_eps, &mut self.ffn_acc);
                }
                if bl.is_parallel && !bl.no_attn {
                    for i in 0..d { self.x[i] += self.proj[i] + self.ffn_acc[i]; }
                } else {
                    for i in 0..d { self.x[i] += self.ffn_acc[i]; }
                }
            }
        }

        self.pos += 1;

        if compute_logits {
            apply_norm(&self.x, &m.out_norm, m.out_norm_b.as_deref(), m.eps, &mut self.xn);
            dispatch_mv(
                &mut gpu,
                pool,
                &m.raw,
                m.lm_head.offset,
                m.lm_head.nbytes,
                m.lm_head.dtype,
                m.vocab,
                m.dim,
                &self.xn,
                &mut self.logits,
                &mut self.act_scratch,
                use_avx2,
                use_f16c,
            );
            if let Some(ref ob) = m.out_bias {
                for i in 0..m.vocab.min(ob.len()) {
                    self.logits[i] += ob[i];
                }
            }
            if m.logit_scale != 1.0 {
                for v in self.logits.iter_mut() {
                    *v *= m.logit_scale;
                }
            }
            if m.final_logit_softcap > 0.0 {
                let c = m.final_logit_softcap;
                for v in self.logits.iter_mut() {
                    if v.is_finite() {
                        *v = tanh_f32(*v / c) * c;
                    }
                }
            }
        }
    }

    pub fn sample(&mut self, cfg: &GenConfig, recent: &[u32]) -> u32 {
        if cfg.repeat_penalty.is_finite() && cfg.repeat_penalty > 1.0 && !recent.is_empty() {
            let start = recent.len().saturating_sub(64);
            let mut seen = [0u32; 64];
            let mut seen_len = 0usize;
            for &id in &recent[start..] {
                let mut dup = false;
                for &s in &seen[..seen_len] {
                    if s == id {
                        dup = true;
                        break;
                    }
                }
                if dup {
                    continue;
                }
                if seen_len < 64 {
                    seen[seen_len] = id;
                    seen_len += 1;
                }
                let idx = id as usize;
                if idx < self.logits.len() && self.logits[idx].is_finite() {
                    if self.logits[idx] > 0.0 {
                        self.logits[idx] /= cfg.repeat_penalty;
                    } else {
                        self.logits[idx] *= cfg.repeat_penalty;
                    }
                }
            }
        }
        if !cfg.temp.is_finite() || cfg.temp < 1e-6 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in self.logits.iter().enumerate() {
                if v.is_finite() && v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return best_i as u32;
        }
        // Zero-allocation bounded Top-K + Top-P temperature sampling (reuses `self.sample_cands`)
        let v_len = self.logits.len();
        let k = cfg.top_k.max(1).min(v_len);
        let cap_hi = if k < 512 { (k * 2).max(64) } else { k };
        self.sample_cands.clear();
        let mut thresh = f32::NEG_INFINITY;
        let mut best_finite = 0usize;
        let mut best_finite_v = f32::NEG_INFINITY;
        for (i, &v) in self.logits.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            if v > best_finite_v {
                best_finite_v = v;
                best_finite = i;
            }
            if v >= thresh {
                self.sample_cands.push((i, v));
                if k < 512 && self.sample_cands.len() >= cap_hi {
                    self.sample_cands
                        .select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
                    self.sample_cands.truncate(k);
                    let mut kth_min = f32::INFINITY;
                    for &(_, cv) in &self.sample_cands {
                        if cv < kth_min {
                            kth_min = cv;
                        }
                    }
                    if kth_min > thresh {
                        thresh = kth_min;
                    }
                }
            }
        }
        if self.sample_cands.is_empty() {
            return best_finite as u32;
        }
        if self.sample_cands.len() > k {
            self.sample_cands
                .select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            self.sample_cands.truncate(k);
        }
        self.sample_cands
            .sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let max_v = self.sample_cands[0].1;
        let inv_t = 1.0 / cfg.temp;
        let mut sum = 0.0f32;
        for entry in &mut self.sample_cands {
            let p = exp_f32((entry.1 - max_v) * inv_t);
            entry.1 = p;
            sum += p;
        }
        let mut cum = 0.0f32;
        let cutoff = cfg.top_p.clamp(0.05, 1.0) * sum;
        let mut kept = 0usize;
        for &(_, p) in &self.sample_cands {
            cum += p;
            kept += 1;
            if cum >= cutoff {
                break;
            }
        }
        self.sample_cands.truncate(kept.max(1));
        let mut norm = 0.0f32;
        for &(_, p) in &self.sample_cands {
            norm += p;
        }
        if !(norm > 0.0) {
            return self.sample_cands[0].0 as u32;
        }
        let target = self.rng.next_f32() * norm;
        let mut acc = 0.0f32;
        for &(i, p) in &self.sample_cands {
            if p > 0.0 {
                acc += p;
                if target < acc {
                    return i as u32;
                }
            }
        }
        self.sample_cands.last().map(|&(i, _)| i as u32).unwrap_or(0)
    }

    /// Generate tokens from a prompt (CPU+SMP wrapper), streaming boundary-safe UTF-8 text to `on_token`.
    pub fn generate<F>(
        &mut self,
        m: &BareModel,
        pool: &MpPool,
        prompt_tokens: &[u32],
        cfg: &GenConfig,
        use_avx2: bool,
        use_f16c: bool,
        on_token: F,
    ) -> (String, usize)
    where
        F: FnMut(&str) -> bool,
    {
        self.generate_with_gpu(m, pool, None, prompt_tokens, cfg, use_avx2, use_f16c, on_token)
    }

    /// Check whether all layers support the zero-copy M=8 Batched GEMM prefill fast path.
    fn supports_batched_prefill(m: &BareModel) -> bool {
        m.layers.iter().all(|bl| !bl.no_attn && bl.moe_router.is_none())
    }

    /// Execute M<=8 token cache-tiled Batched GEMM prefill chunk, amortizing weight DRAM reads across `tokens.len()` tokens.
    /// Computes final logits for the last token in `tokens` when `compute_last_logits` is true.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_batch_with_gpu(
        &mut self,
        m: &BareModel,
        pool: &MpPool,
        mut gpu: Option<&mut BareGpuManager>,
        tokens: &[u32],
        compute_last_logits: bool,
        use_avx2: bool,
        use_f16c: bool,
    ) {
        let avail = self.ctx.saturating_sub(self.pos);
        let tokens = &tokens[..tokens.len().min(avail)];
        let batch = tokens.len();
        if batch == 0 {
            return;
        }
        if batch == 1 || !Self::supports_batched_prefill(m) {
            for (i, &t) in tokens.iter().enumerate() {
                if self.pos >= self.ctx {
                    break;
                }
                self.step_with_gpu(
                    m,
                    pool,
                    gpu.as_deref_mut(),
                    t,
                    compute_last_logits && i + 1 == batch,
                    use_avx2,
                    use_f16c,
                );
            }
            return;
        }

        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        fn dispatch_mm(
            gpu: &mut Option<&mut BareGpuManager>,
            pool: &MpPool,
            raw: &[u8],
            off: usize,
            nbytes: usize,
            dtype: u32,
            rows: usize,
            cols: usize,
            batch: usize,
            x_b: &[f32],
            o_b: &mut [f32],
            acts: &mut Vec<PreparedAct>,
            use_avx2: bool,
            use_f16c: bool,
        ) {
            if let Some(g) = gpu.as_deref_mut() {
                g.matmul_batch(pool, raw, off, nbytes, dtype, rows, cols, batch, x_b, o_b, use_avx2, use_f16c);
            } else if off.checked_add(nbytes).map_or(false, |end| end <= raw.len()) {
                matmul_batch_bare(pool, dtype, &raw[off..off + nbytes], rows, cols, batch, x_b, o_b, acts, use_avx2, use_f16c);
            } else {
                for v in o_b.iter_mut() { *v = 0.0; }
            }
        }

        let d = m.dim;
        let base_pos = self.pos;
        let max_q = self.q.len();
        let max_kv = self.k.len();
        let max_qkv = m.layers.iter().map(|bl| bl.heads * bl.hd + 2 * bl.kv_heads * bl.hd).max().unwrap_or(max_q + 2 * max_kv);
        let max_ff_rows = m.layers.iter().fold(m.ff_dim.max(d), |acc, bl| {
            let a = bl.w_up.map(|t| t.rows).unwrap_or(0);
            let b = bl.w_gate_up.map(|t| t.rows).unwrap_or(0);
            acc.max(a).max(b)
        });

        // Fallible allocations: on bare-metal OOM, cleanly fall back to zero-alloc 1-token step loop!
        let alloc_all = || -> Result<_, String> {
            let x_b = try_alloc_vec(batch.checked_mul(d).ok_or("overflow")?, 0.0f32)?;
            let xn_b = try_alloc_vec(batch * d, 0.0f32)?;
            let xn2_b = try_alloc_vec(batch * d, 0.0f32)?;
            let q_b = try_alloc_vec(batch.checked_mul(max_q).ok_or("overflow")?, 0.0f32)?;
            let k_b = try_alloc_vec(batch.checked_mul(max_kv).ok_or("overflow")?, 0.0f32)?;
            let v_b = try_alloc_vec(batch * max_kv, 0.0f32)?;
            let qkv_b = try_alloc_vec(batch.checked_mul(max_qkv).ok_or("overflow")?, 0.0f32)?;
            let attn_b = try_alloc_vec(batch * max_q, 0.0f32)?;
            let attn_gate_b = try_alloc_vec(batch * max_q, 0.0f32)?;
            let proj_b = try_alloc_vec(batch * d, 0.0f32)?;
            let gate_b = try_alloc_vec(batch.checked_mul(max_ff_rows).ok_or("overflow")?, 0.0f32)?;
            let up_b = try_alloc_vec(batch * max_ff_rows, 0.0f32)?;
            let ffn_b = try_alloc_vec(batch * d, 0.0f32)?;
            let mut batch_acts: Vec<PreparedAct> = Vec::new();
            batch_acts.try_reserve_exact(batch).map_err(|_| String::from("OOM batch_acts"))?;
            Ok((x_b, xn_b, xn2_b, q_b, k_b, v_b, qkv_b, attn_b, attn_gate_b, proj_b, gate_b, up_b, ffn_b, batch_acts))
        };
        let Ok((mut x_b, mut xn_b, mut xn2_b, mut q_b, mut k_b, mut v_b, mut qkv_b, mut attn_b, mut attn_gate_b, mut proj_b, mut gate_b, mut up_b, mut ffn_b, mut batch_acts)) = alloc_all() else {
            for (i, &t) in tokens.iter().enumerate() {
                if self.pos >= self.ctx {
                    break;
                }
                self.step_with_gpu(
                    m,
                    pool,
                    gpu.as_deref_mut(),
                    t,
                    compute_last_logits && i + 1 == batch,
                    use_avx2,
                    use_f16c,
                );
            }
            return;
        };

        // 1. Gather embeddings for all `batch` tokens
        let emb_rb = row_bytes(m.emb.dtype, d);
        for (t, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(m.vocab.saturating_sub(1));
            let emb_off = m.emb.offset.saturating_add(tid.saturating_mul(emb_rb));
            let dst = &mut x_b[t * d..(t + 1) * d];
            if emb_off.checked_add(emb_rb).map_or(false, |end| end <= m.raw.len()) {
                dequant_row(m.emb.dtype, &m.raw[emb_off..emb_off + emb_rb], d, dst);
            } else {
                for v in dst.iter_mut() { *v = 0.0; }
            }
            if m.emb_scale != 1.0 {
                for v in dst.iter_mut() {
                    *v *= m.emb_scale;
                }
            }
            if let Some(ref enw) = m.embd_norm_w {
                self.norm_tmp.copy_from_slice(dst);
                apply_norm(&self.norm_tmp, enw, m.embd_norm_b.as_deref(), m.eps, dst);
            } else if m.embd_norm && d > 0 {
                let mut ss = 0.0f32;
                for &v in dst.iter() {
                    ss += v * v;
                }
                let inv = 1.0 / sqrt_f32(ss / (d as f32) + m.eps);
                for v in dst.iter_mut() {
                    *v *= inv;
                }
            }
        }

        let half_r = (m.rope_dim / 2).max(1);
        let half_r_swa = (m.rope_dim_swa / 2).max(1);

        // 2. Layer-by-layer M=8 tiled Batched GEMM prefill
        for l in 0..m.n_layers {
            let bl = &m.layers[l];
            let q_dim = bl.heads * bl.hd;
            let kv_dim = bl.kv_heads * bl.hd;

            for t in 0..batch {
                let xt = &x_b[t * d..(t + 1) * d];
                let xnt = &mut xn_b[t * d..(t + 1) * d];
                if let Some(ref w) = bl.n1 {
                    apply_norm(xt, w, bl.n1_b.as_deref(), m.eps, xnt);
                } else {
                    xnt.copy_from_slice(xt);
                }
            }

            // 2a. Batched Q / K / V projections (weights loaded ONCE per 8-token tile!)
            if let Some(wqkv) = bl.wqkv {
                let tot = q_dim + 2 * kv_dim;
                dispatch_mm(&mut gpu, pool, &m.raw, wqkv.offset, wqkv.nbytes, wqkv.dtype, tot, d, batch, &xn_b, &mut qkv_b[..batch * tot], &mut batch_acts, use_avx2, use_f16c);
                for t in 0..batch {
                    let row = &mut qkv_b[t * tot..(t + 1) * tot];
                    if let Some(ref b) = bl.bqkv {
                        for i in 0..tot.min(b.len()) { row[i] += b[i]; }
                    }
                    q_b[t * q_dim..(t + 1) * q_dim].copy_from_slice(&row[..q_dim]);
                    k_b[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&row[q_dim..q_dim + kv_dim]);
                    v_b[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&row[q_dim + kv_dim..tot]);
                }
            } else {
                if let Some(wq) = bl.wq {
                    dispatch_mm(&mut gpu, pool, &m.raw, wq.offset, wq.nbytes, wq.dtype, q_dim, d, batch, &xn_b, &mut q_b[..batch * q_dim], &mut batch_acts, use_avx2, use_f16c);
                } else {
                    for v in q_b[..batch * q_dim].iter_mut() { *v = 0.0; }
                }
                if let Some(ref b) = bl.bq {
                    for t in 0..batch {
                        let qt = &mut q_b[t * q_dim..(t + 1) * q_dim];
                        for i in 0..q_dim.min(b.len()) { qt[i] += b[i]; }
                    }
                }
                if let Some(wk) = bl.wk {
                    dispatch_mm(&mut gpu, pool, &m.raw, wk.offset, wk.nbytes, wk.dtype, kv_dim, d, batch, &xn_b, &mut k_b[..batch * kv_dim], &mut batch_acts, use_avx2, use_f16c);
                } else {
                    for v in k_b[..batch * kv_dim].iter_mut() { *v = 0.0; }
                }
                if let Some(ref b) = bl.bk {
                    for t in 0..batch {
                        let kt = &mut k_b[t * kv_dim..(t + 1) * kv_dim];
                        for i in 0..kv_dim.min(b.len()) { kt[i] += b[i]; }
                    }
                }
                if let Some(wv) = bl.wv {
                    dispatch_mm(&mut gpu, pool, &m.raw, wv.offset, wv.nbytes, wv.dtype, kv_dim, d, batch, &xn_b, &mut v_b[..batch * kv_dim], &mut batch_acts, use_avx2, use_f16c);
                } else {
                    v_b[..batch * kv_dim].copy_from_slice(&k_b[..batch * kv_dim]);
                }
                if let Some(ref b) = bl.bv {
                    for t in 0..batch {
                        let vt = &mut v_b[t * kv_dim..(t + 1) * kv_dim];
                        for i in 0..kv_dim.min(b.len()) { vt[i] += b[i]; }
                    }
                }
            }

            // 2b. Per-token QK/V-Norm, RoPE, KV Store, and Causal FlashAttention-2
            for t in 0..batch {
                let pos = base_pos + t;
                let qt = &mut q_b[t * q_dim..(t + 1) * q_dim];
                let kt = &mut k_b[t * kv_dim..(t + 1) * kv_dim];
                let vt = &mut v_b[t * kv_dim..(t + 1) * kv_dim];

                if let Some(ref qn) = bl.q_norm {
                    if qn.len() == bl.hd {
                        for h in 0..bl.heads {
                            let s = &mut qt[h * bl.hd..(h + 1) * bl.hd];
                            let mut ss = 0.0f32;
                            for &v in s.iter() { ss += v * v; }
                            let inv = 1.0 / sqrt_f32(ss / bl.hd as f32 + m.eps);
                            for i in 0..bl.hd { s[i] *= inv * qn[i]; }
                        }
                    } else if qn.len() == q_dim {
                        let mut ss = 0.0f32;
                        for &v in qt.iter() { ss += v * v; }
                        let inv = 1.0 / sqrt_f32(ss / q_dim as f32 + m.eps);
                        for i in 0..q_dim { qt[i] *= inv * qn[i]; }
                    }
                }
                if let Some(ref kn) = bl.k_norm {
                    if kn.len() == bl.hd {
                        for h in 0..bl.kv_heads {
                            let s = &mut kt[h * bl.hd..(h + 1) * bl.hd];
                            let mut ss = 0.0f32;
                            for &v in s.iter() { ss += v * v; }
                            let inv = 1.0 / sqrt_f32(ss / bl.hd as f32 + m.eps);
                            for i in 0..bl.hd { s[i] *= inv * kn[i]; }
                        }
                    } else if kn.len() == kv_dim {
                        let mut ss = 0.0f32;
                        for &v in kt.iter() { ss += v * v; }
                        let inv = 1.0 / sqrt_f32(ss / kv_dim as f32 + m.eps);
                        for i in 0..kv_dim { kt[i] *= inv * kn[i]; }
                    }
                }
                if let Some(ref vn) = bl.v_norm {
                    if vn.len() == bl.hd {
                        for h in 0..bl.kv_heads {
                            let s = &mut vt[h * bl.hd..(h + 1) * bl.hd];
                            let mut ss = 0.0f32;
                            for &v in s.iter() { ss += v * v; }
                            let inv = 1.0 / sqrt_f32(ss / bl.hd as f32 + m.eps);
                            for i in 0..bl.hd { s[i] *= inv * vn[i]; }
                        }
                    } else if vn.len() == kv_dim {
                        let mut ss = 0.0f32;
                        for &v in vt.iter() { ss += v * v; }
                        let inv = 1.0 / sqrt_f32(ss / kv_dim as f32 + m.eps);
                        for i in 0..kv_dim { vt[i] *= inv * vn[i]; }
                    }
                } else if m.unweighted_v_norm {
                    for h in 0..bl.kv_heads {
                        let s = &mut vt[h * bl.hd..(h + 1) * bl.hd];
                        let mut ss = 0.0f32;
                        for &v in s.iter() { ss += v * v; }
                        let inv = 1.0 / sqrt_f32(ss / bl.hd as f32 + m.eps);
                        for i in 0..bl.hd { s[i] *= inv; }
                    }
                }

                let l_rdim = bl.rope_dim.min(bl.hd);
                if !bl.no_rope && l_rdim > 0 {
                    let (cos, sin) = if bl.is_swa && !m.rope_cos_swa.is_empty() {
                        (
                            &m.rope_cos_swa[pos * half_r_swa..(pos + 1) * half_r_swa],
                            &m.rope_sin_swa[pos * half_r_swa..(pos + 1) * half_r_swa],
                        )
                    } else {
                        (
                            &m.rope_cos[pos * half_r..(pos + 1) * half_r],
                            &m.rope_sin[pos * half_r..(pos + 1) * half_r],
                        )
                    };
                    apply_rope(qt, bl.heads, bl.hd, l_rdim, m.rope_neox, cos, sin);
                    apply_rope(kt, bl.kv_heads, bl.hd, l_rdim, m.rope_neox, cos, sin);
                }

                if self.kv_quant == KvQuant::F32 {
                    self.k_f32[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(kt);
                    self.v_f32[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(vt);
                } else {
                    for h in 0..bl.kv_heads {
                        let ks = &kt[h * bl.hd..(h + 1) * bl.hd];
                        let vs = &vt[h * bl.hd..(h + 1) * bl.hd];
                        let mut kmax = 0.0f32;
                        let mut vmax = 0.0f32;
                        for i in 0..bl.hd {
                            let ak = abs_f32(ks[i]);
                            if ak > kmax { kmax = ak; }
                            let av = abs_f32(vs[i]);
                            if av > vmax { vmax = av; }
                        }
                        let k_valid = kmax > 1e-30 && kmax.is_finite();
                        let v_valid = vmax > 1e-30 && vmax.is_finite();
                        self.k_sc[l][pos * bl.kv_heads + h] = if k_valid { kmax / 127.0 } else { 0.0 };
                        self.v_sc[l][pos * bl.kv_heads + h] = if v_valid { vmax / 127.0 } else { 0.0 };
                        let ik = if k_valid { 127.0 / kmax } else { 0.0 };
                        let iv = if v_valid { 127.0 / vmax } else { 0.0 };
                        let base = pos * kv_dim + h * bl.hd;
                        for i in 0..bl.hd {
                            self.k_q8[l][base + i] = (round_f32(ks[i] * ik) as i32).clamp(-127, 127) as i8;
                            self.v_q8[l][base + i] = (round_f32(vs[i] * iv) as i32).clamp(-127, 127) as i8;
                        }
                    }
                }

                let t_start = if bl.swa_window > 0 && pos >= bl.swa_window {
                    pos + 1 - bl.swa_window
                } else {
                    0
                };
                let gqa = (bl.heads / bl.kv_heads.max(1)).max(1);
                let attn_t = &mut attn_b[t * q_dim..(t + 1) * q_dim];
                for h in 0..bl.heads {
                    let kvh = (h / gqa).min(bl.kv_heads.saturating_sub(1));
                    let qh = &qt[h * bl.hd..(h + 1) * bl.hd];
                    let out_h = &mut attn_t[h * bl.hd..(h + 1) * bl.hd];
                    for v in out_h.iter_mut() { *v = 0.0; }
                    let mut m_max = f32::NEG_INFINITY;
                    let mut l_sum = 0.0f32;
                    for ts in t_start..=pos {
                        let base = ts * kv_dim + kvh * bl.hd;
                        let mut score = if self.kv_quant == KvQuant::F32 {
                            dot_f32_fast(qh, &self.k_f32[l][base..base + bl.hd], use_avx2)
                        } else {
                            let ksc = self.k_sc[l][ts * bl.kv_heads + kvh];
                            dot_f32_i8_fast(qh, &self.k_q8[l][base..base + bl.hd], use_avx2) * ksc
                        };
                        score *= bl.attn_scale;
                        if m.logit_softcap > 0.0 {
                            score = tanh_f32(score / m.logit_softcap) * m.logit_softcap;
                        }
                        if !score.is_finite() { continue; }
                        let new_m = if score > m_max { score } else { m_max };
                        let alpha = if l_sum > 0.0 { exp_f32(m_max - new_m) } else { 0.0 };
                        let p = exp_f32(score - new_m);
                        l_sum = l_sum * alpha + p;
                        m_max = new_m;
                        if self.kv_quant == KvQuant::F32 {
                            axpy_alpha_f32_fast(out_h, alpha, p, &self.v_f32[l][base..base + bl.hd], use_avx2);
                        } else {
                            let vsc = self.v_sc[l][ts * bl.kv_heads + kvh];
                            axpy_alpha_i8_fast(out_h, alpha, p * vsc, &self.v_q8[l][base..base + bl.hd], use_avx2);
                        }
                    }
                    let inv_l = if l_sum > 0.0 { 1.0 / l_sum } else { 0.0 };
                    for i in 0..bl.hd { out_h[i] *= inv_l; }
                }
            }

            // 2c. Optional Batched Attention Gate + Output Projection
            if let Some(wag) = bl.w_attn_gate {
                dispatch_mm(
                    &mut gpu,
                    pool,
                    &m.raw,
                    wag.offset,
                    wag.nbytes,
                    wag.dtype,
                    q_dim,
                    d,
                    batch,
                    &xn_b,
                    &mut attn_gate_b[..batch * q_dim],
                    &mut batch_acts,
                    use_avx2,
                    use_f16c,
                );
                for i in 0..batch * q_dim {
                    attn_b[i] *= 1.0 / (1.0 + exp_f32(-attn_gate_b[i]));
                }
            }
            if let Some(wo) = bl.wo {
                dispatch_mm(&mut gpu, pool, &m.raw, wo.offset, wo.nbytes, wo.dtype, d, q_dim, batch, &attn_b[..batch * q_dim], &mut proj_b, &mut batch_acts, use_avx2, use_f16c);
                if let Some(ref b) = bl.bo {
                    for t in 0..batch {
                        let pt = &mut proj_b[t * d..(t + 1) * d];
                        for i in 0..d.min(b.len()) { pt[i] += b[i]; }
                    }
                }
            } else {
                for v in proj_b.iter_mut() { *v = 0.0; }
            }
            for t in 0..batch {
                let pt = &mut proj_b[t * d..(t + 1) * d];
                if let Some(ref pan) = bl.post_attn_n {
                    self.norm_tmp.copy_from_slice(pt);
                    apply_norm(&self.norm_tmp, pan, None, m.post_norm_eps, pt);
                }
                if !bl.is_parallel {
                    let xt = &mut x_b[t * d..(t + 1) * d];
                    for i in 0..d { xt[i] += pt[i]; }
                }
            }

            // 2d. Batched Dense FFN
            if !bl.no_ffn {
                for t in 0..batch {
                    let xt = &x_b[t * d..(t + 1) * d];
                    let xn2t = &mut xn2_b[t * d..(t + 1) * d];
                    if bl.is_parallel {
                        if let Some(ref w2) = bl.n2 {
                            apply_norm(xt, w2, bl.n2_b.as_deref(), m.eps, xn2t);
                        } else {
                            xn2t.copy_from_slice(&xn_b[t * d..(t + 1) * d]);
                        }
                    } else if let Some(ref w2) = bl.n2 {
                        apply_norm(xt, w2, bl.n2_b.as_deref(), m.eps, xn2t);
                    } else {
                        xn2t.copy_from_slice(xt);
                    }
                }

                for v in ffn_b.iter_mut() { *v = 0.0; }
                if let (Some(wu), Some(wd)) = (bl.w_up, bl.w_down) {
                    let ff_raw = wu.rows;
                    dispatch_mm(&mut gpu, pool, &m.raw, wu.offset, wu.nbytes, wu.dtype, ff_raw, d, batch, &xn2_b, &mut up_b[..batch * ff_raw], &mut batch_acts, use_avx2, use_f16c);
                    if let Some(ref bu) = bl.b_up {
                        for t in 0..batch {
                            let ut = &mut up_b[t * ff_raw..(t + 1) * ff_raw];
                            for i in 0..ff_raw.min(bu.len()) { ut[i] += bu[i]; }
                        }
                    }
                    let ff_down = if let Some(wg) = bl.w_gate {
                        dispatch_mm(&mut gpu, pool, &m.raw, wg.offset, wg.nbytes, wg.dtype, ff_raw, d, batch, &xn2_b, &mut gate_b[..batch * ff_raw], &mut batch_acts, use_avx2, use_f16c);
                        if let Some(ref bg) = bl.b_gate {
                            for t in 0..batch {
                                let gt = &mut gate_b[t * ff_raw..(t + 1) * ff_raw];
                                for i in 0..ff_raw.min(bg.len()) { gt[i] += bg[i]; }
                            }
                        }
                        for t in 0..batch {
                            let gt = &mut gate_b[t * ff_raw..(t + 1) * ff_raw];
                            let ut = &up_b[t * ff_raw..(t + 1) * ff_raw];
                            for i in 0..ff_raw { gt[i] = apply_act(m.act, gt[i]) * ut[i]; }
                        }
                        ff_raw
                    } else if ff_raw == 2 * wd.cols {
                        let half = wd.cols;
                        for t in 0..batch {
                            let ut = &up_b[t * ff_raw..(t + 1) * ff_raw];
                            let gt = &mut gate_b[t * half..(t + 1) * half];
                            for i in 0..half { gt[i] = apply_act(m.act, ut[i]) * ut[half + i]; }
                        }
                        half
                    } else {
                        let non_gated_act = if m.act == ActKind::Silu { ActKind::Gelu } else { m.act };
                        for t in 0..batch {
                            let ut = &up_b[t * ff_raw..(t + 1) * ff_raw];
                            let gt = &mut gate_b[t * ff_raw..(t + 1) * ff_raw];
                            for i in 0..ff_raw { gt[i] = apply_act(non_gated_act, ut[i]); }
                        }
                        ff_raw
                    };
                    dispatch_mm(&mut gpu, pool, &m.raw, wd.offset, wd.nbytes, wd.dtype, d, ff_down, batch, &gate_b[..batch * ff_down], &mut ffn_b, &mut batch_acts, use_avx2, use_f16c);
                    if let Some(ref bd) = bl.b_down {
                        for t in 0..batch {
                            let ft = &mut ffn_b[t * d..(t + 1) * d];
                            for i in 0..d.min(bd.len()) { ft[i] += bd[i]; }
                        }
                    }
                } else if let (Some(wgu), Some(wd)) = (bl.w_gate_up, bl.w_down) {
                    let ff2 = wgu.rows;
                    let ff = ff2 / 2;
                    dispatch_mm(&mut gpu, pool, &m.raw, wgu.offset, wgu.nbytes, wgu.dtype, ff2, d, batch, &xn2_b, &mut up_b[..batch * ff2], &mut batch_acts, use_avx2, use_f16c);
                    for t in 0..batch {
                        let ut = &up_b[t * ff2..(t + 1) * ff2];
                        let gt = &mut gate_b[t * ff..(t + 1) * ff];
                        for i in 0..ff { gt[i] = apply_act(m.act, ut[i]) * ut[ff + i]; }
                    }
                    dispatch_mm(&mut gpu, pool, &m.raw, wd.offset, wd.nbytes, wd.dtype, d, ff, batch, &gate_b[..batch * ff], &mut ffn_b, &mut batch_acts, use_avx2, use_f16c);
                    if let Some(ref bd) = bl.b_down {
                        for t in 0..batch {
                            let ft = &mut ffn_b[t * d..(t + 1) * d];
                            for i in 0..d.min(bd.len()) { ft[i] += bd[i]; }
                        }
                    }
                }

                for t in 0..batch {
                    let ft = &mut ffn_b[t * d..(t + 1) * d];
                    if let Some(ref pfn) = bl.post_ffn_n {
                        self.norm_tmp.copy_from_slice(ft);
                        apply_norm(&self.norm_tmp, pfn, None, m.post_norm_eps, ft);
                    }
                    let xt = &mut x_b[t * d..(t + 1) * d];
                    if bl.is_parallel {
                        let pt = &proj_b[t * d..(t + 1) * d];
                        for i in 0..d { xt[i] += pt[i] + ft[i]; }
                    } else {
                        for i in 0..d { xt[i] += ft[i]; }
                    }
                }
            }
        }

        // Keep last hidden state in `self.x` and advance `self.pos`
        self.x.copy_from_slice(&x_b[(batch - 1) * d..batch * d]);
        self.pos += batch;

        if compute_last_logits {
            apply_norm(&self.x, &m.out_norm, m.out_norm_b.as_deref(), m.eps, &mut self.xn);
            if let Some(g) = gpu.as_deref_mut() {
                g.matvec(pool, &m.raw, m.lm_head.offset, m.lm_head.nbytes, m.lm_head.dtype, m.vocab, m.dim, &self.xn, &mut self.logits, &mut self.act_scratch, use_avx2, use_f16c);
            } else if m.lm_head.offset.checked_add(m.lm_head.nbytes).map_or(false, |end| end <= m.raw.len()) {
                matvec_bare(pool, m.lm_head.dtype, &m.raw[m.lm_head.offset..m.lm_head.offset + m.lm_head.nbytes], m.vocab, m.dim, &self.xn, &mut self.logits, &mut self.act_scratch, use_avx2, use_f16c);
            } else {
                for v in self.logits.iter_mut() { *v = 0.0; }
            }
            if let Some(ref ob) = m.out_bias {
                for i in 0..m.vocab.min(ob.len()) {
                    self.logits[i] += ob[i];
                }
            }
            if m.logit_scale != 1.0 {
                for v in self.logits.iter_mut() {
                    *v *= m.logit_scale;
                }
            }
            if m.final_logit_softcap > 0.0 {
                let c = m.final_logit_softcap;
                for v in self.logits.iter_mut() {
                    if v.is_finite() {
                        *v = tanh_f32(*v / c) * c;
                    }
                }
            }
        }
    }

    /// Generate tokens from a prompt using the universal multi-vendor GPU accelerator + M=8 tiled Batched GEMM prefill.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_gpu<F>(
        &mut self,
        m: &BareModel,
        pool: &MpPool,
        gpu: Option<&mut BareGpuManager>,
        prompt_tokens: &[u32],
        cfg: &GenConfig,
        use_avx2: bool,
        use_f16c: bool,
        on_token: F,
    ) -> (String, usize)
    where
        F: FnMut(&str) -> bool,
    {
        self.generate_with_gpu_masked(m, pool, gpu, prompt_tokens, cfg, use_avx2, use_f16c, None, on_token)
    }

    /// Generate tokens with optional per-step FSM grammar logit mask callback `(logits, sampled_history) -> ()`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_gpu_masked<F>(
        &mut self,
        m: &BareModel,
        pool: &MpPool,
        mut gpu: Option<&mut BareGpuManager>,
        prompt_tokens: &[u32],
        cfg: &GenConfig,
        use_avx2: bool,
        use_f16c: bool,
        mut logit_mask: Option<&mut dyn FnMut(&mut [f32], &str)>,
        mut on_token: F,
    ) -> (String, usize)
    where
        F: FnMut(&str) -> bool,
    {
        if prompt_tokens.is_empty() || self.pos >= self.ctx {
            return (String::new(), 0);
        }
        let avail = self.ctx.saturating_sub(self.pos);
        // Preserve BOS + prompt tail + generation headroom whenever an overlong prompt arrives on a fresh session!
        let mut tail_buf: Vec<u32> = Vec::new();
        let p_slice: &[u32] = if self.pos == 0 && prompt_tokens.len() >= avail && avail >= 4 {
            let headroom = (avail / 4).clamp(1, 32).min(avail.saturating_sub(2));
            let keep = avail.saturating_sub(headroom).max(1);
            if m.tok.add_bos && prompt_tokens[0] == m.tok.bos_id && keep >= 2 {
                tail_buf.reserve_exact(keep);
                tail_buf.push(prompt_tokens[0]);
                tail_buf.extend_from_slice(&prompt_tokens[prompt_tokens.len() - (keep - 1)..]);
                &tail_buf
            } else {
                &prompt_tokens[prompt_tokens.len() - keep..]
            }
        } else {
            &prompt_tokens[..prompt_tokens.len().min(avail)]
        };
        // M=8 cache-tiled Batched GEMM prompt prefill (4x-10x faster than 1-token sequential prefill!)
        const PREFILL_TILE: usize = 8;
        let mut p_off = 0usize;
        while p_off < p_slice.len() {
            let chunk_end = (p_off + PREFILL_TILE).min(p_slice.len());
            let is_last = chunk_end == p_slice.len();
            self.prefill_batch_with_gpu(
                m,
                pool,
                gpu.as_deref_mut(),
                &p_slice[p_off..chunk_end],
                is_last,
                use_avx2,
                use_f16c,
            );
            p_off = chunk_end;
        }
        let mut recent: Vec<u32> = p_slice.to_vec();
        let mut full = String::new();
        let mut pending_utf8: Vec<u8> = Vec::new();
        let mut gen_count = 0usize;
        let atem_ids = if m.arch == "muse-glimmer"
            || m.arch == "muse_glimmer"
            || (m.tok.chat_template.contains("<|eot|>") && m.tok.chat_template.contains("<|message|>"))
        {
            match (
                m.tok.token_to_id.get("<|start|>"),
                m.tok.token_to_id.get("<|message|>"),
                m.tok.token_to_id.get("<|eom|>"),
            ) {
                (Some(&st), Some(&ms), Some(&eo)) => Some((st, ms, eo)),
                _ => None,
            }
        } else {
            None
        };
        let mut atem_in_hdr = false;
        let mut atem_in_think = false;
        let mut atem_hdr = String::new();
        let mut atem_hdr_toks = 0usize;
        if let Some((st_id, msg_id, eom_id)) = atem_ids {
            let tail = &p_slice[p_slice.len().saturating_sub(32)..];
            if tail.last() != Some(&msg_id) {
                if let Some(sp) = tail.iter().rposition(|&id| id == st_id) {
                    let after = &tail[sp + 1..];
                    if !after.contains(&msg_id) && !after.contains(&eom_id) {
                        atem_in_hdr = true;
                        for &tid in after {
                            atem_hdr.push_str(&String::from_utf8_lossy(&m.tok.decode_token_bytes(tid)));
                        }
                    }
                }
            }
        }
        for _ in 0..cfg.max_tokens {
            if let Some(ref mut mask_fn) = logit_mask {
                mask_fn(&mut self.logits, &full);
            }
            let next = self.sample(cfg, &recent);
            if m.tok.is_eos(next) {
                break;
            }
            let tok_b = m.tok.decode_token_bytes(next);
            let piece = if let Some((st_id, msg_id, eom_id)) = atem_ids {
                if next == eom_id || next == st_id {
                    let mut p = drain_valid_utf8(&mut pending_utf8);
                    if !pending_utf8.is_empty() {
                        p.push_str(&String::from_utf8_lossy(&pending_utf8));
                        pending_utf8.clear();
                    }
                    if atem_in_think {
                        p.push_str(if p.ends_with('\n') || full.ends_with('\n') { "</think>\n\n" } else { "\n</think>\n\n" });
                        atem_in_think = false;
                    } else if next == eom_id && !atem_in_hdr && !full.is_empty() && !full.ends_with('\n') {
                        p.push_str("\n\n");
                    }
                    atem_in_hdr = true;
                    atem_hdr.clear();
                    atem_hdr_toks = 0;
                    p
                } else if atem_in_hdr {
                    if next == msg_id {
                        let ht = atem_hdr.trim();
                        let is_self = ht == "to=self" || ht.ends_with(" to=self");
                        atem_in_hdr = false;
                        atem_hdr.clear();
                        atem_hdr_toks = 0;
                        atem_in_think = is_self;
                        if is_self { String::from("<think>\n") } else { String::new() }
                    } else {
                        atem_hdr.push_str(&String::from_utf8_lossy(&tok_b));
                        atem_hdr_toks += 1;
                        if atem_hdr_toks > 64 {
                            atem_in_hdr = false;
                            atem_hdr_toks = 0;
                            core::mem::take(&mut atem_hdr)
                        } else {
                            String::new()
                        }
                    }
                } else {
                    pending_utf8.extend_from_slice(&tok_b);
                    drain_valid_utf8(&mut pending_utf8)
                }
            } else {
                pending_utf8.extend_from_slice(&tok_b);
                drain_valid_utf8(&mut pending_utf8)
            };
            gen_count += 1;
            recent.push(next);
            if !piece.is_empty() {
                full.push_str(&piece);
                if !on_token(&piece) {
                    break;
                }
            }
            if self.pos >= self.ctx {
                break;
            }
            self.step_with_gpu(m, pool, gpu.as_deref_mut(), next, true, use_avx2, use_f16c);
        }
        if !pending_utf8.is_empty() {
            let tail = String::from_utf8_lossy(&pending_utf8).into_owned();
            full.push_str(&tail);
            let _ = on_token(&tail);
        }
        (full, gen_count)
    }
}
