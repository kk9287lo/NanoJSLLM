//! Pure-Rust Multimodal Vision (`mmproj` GGUF) Encoder & Zero-Crate Image Decoder
//! (BMP / PPM / PGM / PNG RFC-1950+1951 DEFLATE — ZERO external crates).
//!
//! Supports `gemma4uv` / `gemma4v`, `qwen3vl_merger` / `qwen2vl_merger`, `pixtral`, and CLIP/SigLIP MLP projectors.

use crate::native_llm::QMat;
use crate::nvme::MappedFile;
use crate::simd;
use crate::simd_q8;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

const MAX_IMG_DIM: usize = 16_384;
const MAX_IMG_PIXELS: usize = 64_000_000;
const MAX_MMPROJ_TENSORS: usize = 131_072;
const MAX_MMPROJ_KV: usize = 65_536;
const MAX_MMPROJ_ARR: usize = 4_194_304;
const MAX_MMPROJ_VEC_ELEMS: usize = 64_000_000;

#[derive(Clone, Debug)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>, // length = width * height * 3
}

impl RgbImage {
    pub fn load_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read image failed: {}", e))?;
        Self::decode_bytes(&bytes)
    }

    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
            return decode_png(bytes);
        }
        if bytes.len() >= 54 && &bytes[..2] == b"BM" {
            return decode_bmp(bytes);
        }
        if bytes.len() >= 4 && (bytes.starts_with(b"P6") || bytes.starts_with(b"P5")) {
            return decode_pnm(bytes);
        }
        Err("Unsupported image format (supported: PNG, BMP, PPM P6, PGM P5)".to_string())
    }

    /// Bilinear resize to `(dst_w, dst_h)`.
    pub fn resize_bilinear(&self, dst_w: usize, dst_h: usize) -> Self {
        let dst_w = dst_w.clamp(1, MAX_IMG_DIM);
        let dst_h = dst_h.clamp(1, MAX_IMG_DIM);
        let out_bytes = dst_w
            .checked_mul(dst_h)
            .and_then(|p| p.checked_mul(3))
            .unwrap_or(0);
        let src_need = self
            .width
            .checked_mul(self.height)
            .and_then(|p| p.checked_mul(3))
            .unwrap_or(usize::MAX);
        if self.width == 0 || self.height == 0 || self.rgb.len() < src_need || out_bytes == 0 {
            return Self {
                width: dst_w,
                height: dst_h,
                rgb: vec![0u8; out_bytes],
            };
        }
        let mut out = vec![0u8; out_bytes];
        let sw = self.width as f32;
        let sh = self.height as f32;
        for y in 0..dst_h {
            let fy = ((y as f32 + 0.5) * sh / (dst_h as f32) - 0.5).clamp(0.0, (sh - 1.0).max(0.0));
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(self.height.saturating_sub(1));
            let wy = fy - y0 as f32;
            for x in 0..dst_w {
                let fx = ((x as f32 + 0.5) * sw / (dst_w as f32) - 0.5).clamp(0.0, (sw - 1.0).max(0.0));
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(self.width.saturating_sub(1));
                let wx = fx - x0 as f32;
                let i00 = (y0 * self.width + x0) * 3;
                let i10 = (y0 * self.width + x1) * 3;
                let i01 = (y1 * self.width + x0) * 3;
                let i11 = (y1 * self.width + x1) * 3;
                let dst_i = (y * dst_w + x) * 3;
                for c in 0..3 {
                    let top = self.rgb[i00 + c] as f32 * (1.0 - wx) + self.rgb[i10 + c] as f32 * wx;
                    let bot = self.rgb[i01 + c] as f32 * (1.0 - wx) + self.rgb[i11 + c] as f32 * wx;
                    out[dst_i + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        Self {
            width: dst_w,
            height: dst_h,
            rgb: out,
        }
    }
}

fn decode_bmp(b: &[u8]) -> Result<RgbImage, String> {
    let data_off = u32::from_le_bytes([b[10], b[11], b[12], b[13]]) as usize;
    let w = i32::from_le_bytes([b[18], b[19], b[20], b[21]]);
    let h = i32::from_le_bytes([b[22], b[23], b[24], b[25]]);
    let bpp = u16::from_le_bytes([b[28], b[29]]) as usize;
    let comp = u32::from_le_bytes([b[30], b[31], b[32], b[33]]);
    if w <= 0 || h == 0 || (bpp != 24 && bpp != 32) || comp != 0 {
        return Err(format!("Unsupported BMP header ({}x{}, {}bpp, comp={})", w, h, bpp, comp));
    }
    let width = w as usize;
    let height = h.unsigned_abs() as usize;
    if width > MAX_IMG_DIM
        || height > MAX_IMG_DIM
        || width.checked_mul(height).map_or(true, |p| p > MAX_IMG_PIXELS)
    {
        return Err(format!("BMP dimensions exceed safety limits ({}x{})", width, height));
    }
    let top_down = h < 0;
    let bytes_pp = bpp / 8;
    let row_stride = width
        .checked_mul(bytes_pp)
        .and_then(|v| v.checked_add(3))
        .map(|v| v & !3)
        .ok_or_else(|| "BMP row stride overflow".to_string())?;
    let payload_len = row_stride
        .checked_mul(height)
        .ok_or_else(|| "BMP payload overflow".to_string())?;
    let end_off = data_off
        .checked_add(payload_len)
        .ok_or_else(|| "BMP offset overflow".to_string())?;
    if end_off > b.len() {
        return Err("Truncated BMP pixel payload".to_string());
    }
    let rgb_len = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| "BMP rgb size overflow".to_string())?;
    let mut rgb = vec![0u8; rgb_len];
    for y in 0..height {
        let src_y = if top_down { y } else { height - 1 - y };
        let row = &b[data_off + src_y * row_stride..data_off + (src_y + 1) * row_stride];
        for x in 0..width {
            let di = (y * width + x) * 3;
            let si = x * bytes_pp;
            rgb[di] = row[si + 2];
            rgb[di + 1] = row[si + 1];
            rgb[di + 2] = row[si];
        }
    }
    Ok(RgbImage { width, height, rgb })
}

fn decode_pnm(b: &[u8]) -> Result<RgbImage, String> {
    let is_rgb = b.starts_with(b"P6");
    if b.len() < 4 || (!b[2].is_ascii_whitespace() && b[2] != b'#') {
        return Err("Invalid PNM magic delimiter".to_string());
    }
    let mut i = 2usize;
    let next_tok = |i: &mut usize| -> Result<usize, String> {
        while *i < b.len() {
            if b[*i] == b'#' {
                while *i < b.len() && b[*i] != b'\n' {
                    *i += 1;
                }
            } else if b[*i].is_ascii_whitespace() {
                *i += 1;
            } else {
                break;
            }
        }
        let s = *i;
        while *i < b.len() && !b[*i].is_ascii_whitespace() {
            *i += 1;
        }
        std::str::from_utf8(&b[s..*i])
            .ok()
            .and_then(|t| t.parse::<usize>().ok())
            .ok_or_else(|| "Invalid PNM header token".to_string())
    };
    let width = next_tok(&mut i)?;
    let height = next_tok(&mut i)?;
    let maxv = next_tok(&mut i)?;
    if width == 0
        || height == 0
        || width > MAX_IMG_DIM
        || height > MAX_IMG_DIM
        || width.checked_mul(height).map_or(true, |p| p > MAX_IMG_PIXELS)
        || maxv == 0
        || maxv > 255
    {
        return Err(format!("Unsupported PNM header ({}x{}, maxv={})", width, height, maxv));
    }
    if i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    let c = if is_rgb { 3 } else { 1 };
    let need = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(c))
        .ok_or_else(|| "PNM size overflow".to_string())?;
    let end = i
        .checked_add(need)
        .ok_or_else(|| "PNM offset overflow".to_string())?;
    if end > b.len() {
        return Err("Truncated PNM payload".to_string());
    }
    let scale_px = |v: u8| -> u8 {
        if maxv == 255 {
            v
        } else {
            (((v as u32) * 255 + (maxv as u32) / 2) / (maxv as u32)).min(255) as u8
        }
    };
    let rgb = if is_rgb {
        if maxv == 255 {
            b[i..end].to_vec()
        } else {
            b[i..end].iter().map(|&v| scale_px(v)).collect()
        }
    } else {
        let rgb_len = width
            .checked_mul(height)
            .and_then(|p| p.checked_mul(3))
            .ok_or_else(|| "PNM rgb overflow".to_string())?;
        let mut out = Vec::with_capacity(rgb_len);
        for &g in &b[i..end] {
            let gs = scale_px(g);
            out.extend_from_slice(&[gs, gs, gs]);
        }
        out
    };
    Ok(RgbImage { width, height, rgb })
}

// Minimal RFC 1950 (zlib) + RFC 1951 (DEFLATE) decoder + PNG scanline unfilter (zero crates)
fn decode_png(b: &[u8]) -> Result<RgbImage, String> {
    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut has_ihdr = false;
    let mut idat = Vec::<u8>::new();
    while pos.checked_add(12).map_or(false, |e| e <= b.len()) {
        let len = u32::from_be_bytes([b[pos], b[pos + 1], b[pos + 2], b[pos + 3]]) as usize;
        let tag = &b[pos + 4..pos + 8];
        let data_s = pos + 8;
        let Some(data_e) = data_s.checked_add(len) else {
            return Err("PNG chunk length overflow".to_string());
        };
        let Some(next_pos) = data_e.checked_add(4) else {
            return Err("PNG chunk CRC overflow".to_string());
        };
        if next_pos > b.len() {
            return Err("Truncated PNG chunk".to_string());
        }
        let chunk = &b[data_s..data_e];
        if tag == b"IHDR" {
            if chunk.len() < 13 {
                return Err("Truncated PNG IHDR".to_string());
            }
            width = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
            height = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]) as usize;
            bit_depth = chunk[8];
            color_type = chunk[9];
            if chunk[10] != 0 || chunk[11] != 0 || chunk[12] != 0 {
                return Err("Unsupported PNG compression/filter/interlace mode".to_string());
            }
            has_ihdr = true;
        } else if tag == b"IDAT" {
            idat.extend_from_slice(chunk);
        } else if tag == b"IEND" {
            break;
        }
        pos = next_pos;
    }
    if !has_ihdr || width == 0 || height == 0 || bit_depth != 8 || !matches!(color_type, 0 | 2 | 6) {
        return Err(format!(
            "Unsupported PNG format ({}x{}, depth={}, color={})",
            width, height, bit_depth, color_type
        ));
    }
    if width > MAX_IMG_DIM
        || height > MAX_IMG_DIM
        || width.checked_mul(height).map_or(true, |p| p > MAX_IMG_PIXELS)
    {
        return Err(format!("PNG dimensions exceed safety limits ({}x{})", width, height));
    }
    let bpp = match color_type {
        0 => 1usize,
        2 => 3usize,
        6 => 4usize,
        _ => return Err("Unsupported PNG color type".to_string()),
    };
    let stride = width
        .checked_mul(bpp)
        .ok_or_else(|| "PNG stride overflow".to_string())?;
    let expected = stride
        .checked_add(1)
        .and_then(|r| r.checked_mul(height))
        .ok_or_else(|| "PNG scanline size overflow".to_string())?;
    let rgb_len = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| "PNG rgb size overflow".to_string())?;
    let raw = inflate_zlib(&idat, expected)?;
    if raw.len() < expected {
        return Err("Truncated PNG inflated scanlines".to_string());
    }
    let mut prev = vec![0u8; stride];
    let mut cur = vec![0u8; stride];
    let mut rgb = vec![0u8; rgb_len];
    for y in 0..height {
        let row = &raw[y * (stride + 1)..(y + 1) * (stride + 1)];
        let filt = row[0];
        let src = &row[1..];
        for i in 0..stride {
            let a = if i >= bpp { cur[i - bpp] } else { 0 };
            let bv = prev[i];
            let c = if i >= bpp { prev[i - bpp] } else { 0 };
            let recon = match filt {
                0 => src[i],
                1 => src[i].wrapping_add(a),
                2 => src[i].wrapping_add(bv),
                3 => src[i].wrapping_add(((a as u16 + bv as u16) >> 1) as u8),
                4 => src[i].wrapping_add(paeth(a, bv, c)),
                _ => return Err(format!("Unknown PNG filter {}", filt)),
            };
            cur[i] = recon;
        }
        for x in 0..width {
            let di = (y * width + x) * 3;
            match color_type {
                0 => {
                    let g = cur[x];
                    rgb[di] = g;
                    rgb[di + 1] = g;
                    rgb[di + 2] = g;
                }
                2 => {
                    rgb[di] = cur[x * 3];
                    rgb[di + 1] = cur[x * 3 + 1];
                    rgb[di + 2] = cur[x * 3 + 2];
                }
                6 => {
                    rgb[di] = cur[x * 4];
                    rgb[di + 1] = cur[x * 4 + 1];
                    rgb[di + 2] = cur[x * 4 + 2];
                }
                _ => {}
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    Ok(RgbImage { width, height, rgb })
}

#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = a as i32 + b as i32 - c as i32;
    let pa = (p - a as i32).abs();
    let pb = (p - b as i32).abs();
    let pc = (p - c as i32).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn read_bits(&mut self, n: usize) -> Result<u32, String> {
        let mut val = 0u32;
        for i in 0..n {
            let byte_i = self.bit_pos >> 3;
            if byte_i >= self.data.len() {
                return Err("DEFLATE unexpected EOF".to_string());
            }
            let bit = ((self.data[byte_i] >> (self.bit_pos & 7)) & 1) as u32;
            val |= bit << i;
            self.bit_pos += 1;
        }
        Ok(val)
    }
    fn align_byte(&mut self) {
        self.bit_pos = (self.bit_pos + 7) & !7;
    }
}

struct HuffTree {
    counts: [u16; 16],
    syms: Vec<u16>,
}

impl HuffTree {
    fn from_lengths(lens: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &l in lens {
            if l as usize >= 16 {
                return Err("Invalid Huffman code length".to_string());
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offs = [0u16; 16];
        let mut total = 0u16;
        let mut left = 1i32;
        for bits in 1..16 {
            left <<= 1;
            left -= counts[bits] as i32;
            if left < 0 {
                return Err("Over-subscribed DEFLATE Huffman tree".to_string());
            }
            offs[bits] = total;
            total = total
                .checked_add(counts[bits])
                .ok_or_else(|| "Huffman symbol count overflow".to_string())?;
        }
        let mut syms = vec![0u16; total as usize];
        for (sym, &l) in lens.iter().enumerate() {
            if l > 0 {
                let idx = offs[l as usize] as usize;
                syms[idx] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        Ok(Self { counts, syms })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..16 {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                let idx = (index + (code - first)) as usize;
                return self
                    .syms
                    .get(idx)
                    .copied()
                    .ok_or_else(|| "Invalid Huffman symbol index".to_string());
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("Invalid Huffman code in DEFLATE stream".to_string())
    }
}

fn inflate_zlib(z: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if z.len() < 6 || (z[0] & 0x0f) != 8 || (z[0] >> 4) > 7 {
        return Err("Invalid zlib header".to_string());
    }
    if (((z[0] as u16) << 8) | (z[1] as u16)) % 31 != 0 {
        return Err("Invalid zlib FCHECK checksum".to_string());
    }
    if (z[1] & 0x20) != 0 {
        return Err("Unsupported zlib preset dictionary (FDICT)".to_string());
    }
    let start = 2usize;
    let mut br = BitReader {
        data: &z[start..],
        bit_pos: 0,
    };
    let mut out = Vec::<u8>::with_capacity(max_out.min(1024 * 1024));
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORD: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        if btype == 0 {
            br.align_byte();
            let p = br.bit_pos >> 3;
            if p.checked_add(4).map_or(true, |e| e > br.data.len()) {
                return Err("Truncated stored DEFLATE block".to_string());
            }
            let len_u16 = u16::from_le_bytes([br.data[p], br.data[p + 1]]);
            let nlen_u16 = u16::from_le_bytes([br.data[p + 2], br.data[p + 3]]);
            if nlen_u16 != !len_u16 {
                return Err("Corrupt stored DEFLATE block NLEN mismatch".to_string());
            }
            let len = len_u16 as usize;
            let s = p + 4;
            let Some(end) = s.checked_add(len) else {
                return Err("Stored DEFLATE offset overflow".to_string());
            };
            if end > br.data.len() {
                return Err("Truncated stored DEFLATE data".to_string());
            }
            if out.len().saturating_add(len) > max_out {
                return Err("DEFLATE output exceeds expected image size".to_string());
            }
            out.extend_from_slice(&br.data[s..end]);
            br.bit_pos = end.checked_mul(8).ok_or_else(|| "DEFLATE bit offset overflow".to_string())?;
        } else if btype == 1 || btype == 2 {
            let (lit_tree, dist_tree) = if btype == 1 {
                let mut ll = [0u8; 288];
                for i in 0..144 { ll[i] = 8; }
                for i in 144..256 { ll[i] = 9; }
                for i in 256..280 { ll[i] = 7; }
                for i in 280..288 { ll[i] = 8; }
                let dl = [5u8; 32];
                (HuffTree::from_lengths(&ll)?, HuffTree::from_lengths(&dl)?)
            } else {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                if hlit > 286 || hdist > 30 {
                    return Err("Invalid dynamic DEFLATE table counts".to_string());
                }
                let mut cl_lens = [0u8; 19];
                for i in 0..hclen {
                    cl_lens[CL_ORD[i]] = br.read_bits(3)? as u8;
                }
                let cl_tree = HuffTree::from_lengths(&cl_lens)?;
                let total_lens = hlit + hdist;
                let mut lens = Vec::with_capacity(total_lens);
                while lens.len() < total_lens {
                    let sym = cl_tree.decode(&mut br)?;
                    if sym < 16 {
                        lens.push(sym as u8);
                    } else if sym == 16 {
                        let rep = br.read_bits(2)? as usize + 3;
                        if lens.len() + rep > total_lens {
                            return Err("DEFLATE RLE repeat overflows code-length table".to_string());
                        }
                        let prev = *lens.last().ok_or("DEFLATE RLE without prev")?;
                        for _ in 0..rep { lens.push(prev); }
                    } else if sym == 17 {
                        let rep = br.read_bits(3)? as usize + 3;
                        if lens.len() + rep > total_lens {
                            return Err("DEFLATE zero-RLE overflows code-length table".to_string());
                        }
                        for _ in 0..rep { lens.push(0); }
                    } else if sym == 18 {
                        let rep = br.read_bits(7)? as usize + 11;
                        if lens.len() + rep > total_lens {
                            return Err("DEFLATE zero-RLE overflows code-length table".to_string());
                        }
                        for _ in 0..rep { lens.push(0); }
                    } else {
                        return Err("Invalid DEFLATE code-length symbol".to_string());
                    }
                }
                (
                    HuffTree::from_lengths(&lens[..hlit])?,
                    HuffTree::from_lengths(&lens[hlit..total_lens])?,
                )
            };
            loop {
                let sym = lit_tree.decode(&mut br)? as usize;
                if sym < 256 {
                    if out.len() >= max_out {
                        return Err("DEFLATE output exceeds expected image size".to_string());
                    }
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else {
                    let li = sym - 257;
                    if li >= LEN_BASE.len() {
                        return Err("Invalid DEFLATE length symbol".to_string());
                    }
                    let length = LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li] as usize)? as usize;
                    let di = dist_tree.decode(&mut br)? as usize;
                    if di >= DIST_BASE.len() {
                        return Err("Invalid DEFLATE dist symbol".to_string());
                    }
                    let dist = DIST_BASE[di] as usize + br.read_bits(DIST_EXTRA[di] as usize)? as usize;
                    if dist == 0 || dist > out.len() {
                        return Err("Invalid DEFLATE back-reference distance".to_string());
                    }
                    if out.len().saturating_add(length) > max_out {
                        return Err("DEFLATE output exceeds expected image size".to_string());
                    }
                    for _ in 0..length {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                }
            }
        } else {
            return Err("Invalid DEFLATE block type 3".to_string());
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

// ============================================================================
// Pure-Rust GGUF `mmproj` Vision Encoder
// ============================================================================

enum VisionAttnProj {
    Split {
        wq: QMat,
        wk: QMat,
        wv: QMat,
        bq: Option<Vec<f32>>,
        bk: Option<Vec<f32>>,
        bv: Option<Vec<f32>>,
    },
    FusedQkv {
        wqkv: QMat,
        bqkv: Option<Vec<f32>>,
    },
}

struct VisionBlock {
    ln1_w: Vec<f32>,
    ln1_b: Option<Vec<f32>>,
    attn: VisionAttnProj,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    wo: QMat,
    bo: Option<Vec<f32>>,
    attn_post_norm: Option<Vec<f32>>,
    ln2_w: Vec<f32>,
    ln2_b: Option<Vec<f32>>,
    w_up: QMat,
    b_up: Option<Vec<f32>>,
    w_gate: Option<QMat>,
    b_gate: Option<Vec<f32>>,
    w_down: QMat,
    b_down: Option<Vec<f32>>,
    ffn_post_norm: Option<Vec<f32>>,
}

pub struct VisionModel {
    pub projector_type: String,
    pub dim: usize,
    pub proj_dim: usize,
    pub patch_size: usize,
    pub image_size: usize,
    pub heads: usize,
    pub merge_size: usize,
    pub eps: f32,
    pub use_silu: bool,
    pub use_quick_gelu: bool,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    mmap: Arc<MappedFile>,
    patch_embd: QMat,
    patch_embd_1: Option<QMat>,
    patch_bias: Option<Vec<f32>>,
    class_embd: Option<Vec<f32>>,
    pre_ln_w: Option<Vec<f32>>,
    pre_ln_b: Option<Vec<f32>>,
    pos_embd: Option<Vec<f32>>,
    pos_embd_dims: [usize; 4],
    blocks: Vec<VisionBlock>,
    post_ln_w: Option<Vec<f32>>,
    post_ln_b: Option<Vec<f32>>,
    mm_norm_w: Option<Vec<f32>>,
    mm_norm_b: Option<Vec<f32>>,
    mm_proj: Option<QMat>,
    mm_proj_b: Option<Vec<f32>>,
    mm_proj_2: Option<QMat>,
    mm_proj_2_b: Option<Vec<f32>>,
}

impl VisionModel {
    pub fn load_gguf(path: &Path) -> Result<Self, String> {
        let mmap = Arc::new(MappedFile::open(path).map_err(|e| format!("mmproj mmap failed: {}", e))?);
        let data = mmap.as_slice();
        if data.len() < 24 || &data[0..4] != b"GGUF" {
            return Err("mmproj file is not a valid GGUF".to_string());
        }
        let mut p = 4usize;
        let ru32 = |p: &mut usize| -> Result<u32, String> {
            let end = p.checked_add(4).ok_or_else(|| "EOF".to_string())?;
            if end > data.len() { return Err("EOF".into()); }
            let v = u32::from_le_bytes([data[*p], data[*p+1], data[*p+2], data[*p+3]]);
            *p = end;
            Ok(v)
        };
        let ru64 = |p: &mut usize| -> Result<u64, String> {
            let end = p.checked_add(8).ok_or_else(|| "EOF".to_string())?;
            if end > data.len() { return Err("EOF".into()); }
            let v = u64::from_le_bytes([data[*p], data[*p+1], data[*p+2], data[*p+3], data[*p+4], data[*p+5], data[*p+6], data[*p+7]]);
            *p = end;
            Ok(v)
        };
        let rstr = |p: &mut usize| -> Result<String, String> {
            let n = usize::try_from(ru64(p)?).map_err(|_| "str len overflow".to_string())?;
            let end = p.checked_add(n).ok_or_else(|| "EOF str".to_string())?;
            if end > data.len() { return Err("EOF str".into()); }
            let s = String::from_utf8_lossy(&data[*p..end]).to_string();
            *p = end;
            Ok(s)
        };
        fn skip_gguf_val(data: &[u8], p: &mut usize, ty: u32, depth: usize) -> Result<(), String> {
            if depth > 4 {
                return Err("mmproj GGUF metadata nesting too deep".into());
            }
            match ty {
                0 | 1 | 7 => *p = p.checked_add(1).ok_or("EOF skip")?,
                2 | 3 => *p = p.checked_add(2).ok_or("EOF skip")?,
                4 | 5 | 6 => *p = p.checked_add(4).ok_or("EOF skip")?,
                10 | 11 | 12 => *p = p.checked_add(8).ok_or("EOF skip")?,
                8 => {
                    let h_end = p.checked_add(8).ok_or("EOF")?;
                    if h_end > data.len() { return Err("EOF".into()); }
                    let n = usize::try_from(u64::from_le_bytes([
                        data[*p], data[*p+1], data[*p+2], data[*p+3],
                        data[*p+4], data[*p+5], data[*p+6], data[*p+7],
                    ])).map_err(|_| "EOF str")?;
                    *p = h_end.checked_add(n).ok_or("EOF str")?;
                }
                9 => {
                    let h_end = p.checked_add(12).ok_or("EOF")?;
                    if h_end > data.len() { return Err("EOF".into()); }
                    let et = u32::from_le_bytes([data[*p], data[*p+1], data[*p+2], data[*p+3]]);
                    let cnt = usize::try_from(u64::from_le_bytes([
                        data[*p+4], data[*p+5], data[*p+6], data[*p+7],
                        data[*p+8], data[*p+9], data[*p+10], data[*p+11],
                    ])).map_err(|_| "array len overflow")?;
                    if cnt > MAX_MMPROJ_ARR {
                        return Err("mmproj GGUF array exceeds limit".into());
                    }
                    *p = h_end;
                    for _ in 0..cnt { skip_gguf_val(data, p, et, depth + 1)?; }
                }
                _ => return Err(format!("unknown gguf meta ty {}", ty)),
            }
            if *p > data.len() { return Err("EOF skip".into()); }
            Ok(())
        }

        let _ver = ru32(&mut p)?;
        let n_tensors = usize::try_from(ru64(&mut p)?).map_err(|_| "n_tensors overflow".to_string())?;
        let n_kv = usize::try_from(ru64(&mut p)?).map_err(|_| "n_kv overflow".to_string())?;
        if n_tensors > MAX_MMPROJ_TENSORS || n_kv > MAX_MMPROJ_KV {
            return Err("mmproj GGUF header counts exceed safety limits".to_string());
        }

        let mut u_meta = HashMap::<String, usize>::new();
        let mut f_meta = HashMap::<String, f32>::new();
        let mut b_meta = HashMap::<String, bool>::new();
        let mut s_meta = HashMap::<String, String>::new();
        let mut f_arr = HashMap::<String, Vec<f32>>::new();
        for _ in 0..n_kv {
            let k = rstr(&mut p)?;
            let ty = ru32(&mut p)?;
            match ty {
                4 => { let v = ru32(&mut p)? as usize; u_meta.insert(k, v); }
                5 => { let v = (ru32(&mut p)? as i32).max(0) as usize; u_meta.insert(k, v); }
                6 => { let v = f32::from_bits(ru32(&mut p)?); if v.is_finite() { f_meta.insert(k, v); } }
                7 => {
                    if p >= data.len() { return Err("EOF bool".into()); }
                    let v = data[p] != 0;
                    p += 1;
                    b_meta.insert(k, v);
                }
                10 => {
                    let v = usize::try_from(ru64(&mut p)?).unwrap_or(usize::MAX);
                    u_meta.insert(k, v);
                }
                8 => { let v = rstr(&mut p)?; s_meta.insert(k, v); }
                9 => {
                    let et = ru32(&mut p)?;
                    let cnt = usize::try_from(ru64(&mut p)?).map_err(|_| "arr cnt overflow".to_string())?;
                    if cnt > MAX_MMPROJ_ARR {
                        return Err("mmproj GGUF metadata array exceeds limit".to_string());
                    }
                    if et == 6 && cnt <= 16 {
                        let mut arr = Vec::with_capacity(cnt);
                        for _ in 0..cnt {
                            arr.push(f32::from_bits(ru32(&mut p)?));
                        }
                        f_arr.insert(k, arr);
                    } else {
                        for _ in 0..cnt { skip_gguf_val(data, &mut p, et, 1)?; }
                    }
                }
                _ => skip_gguf_val(data, &mut p, ty, 0)?,
            }
        }
        let align = u_meta.get("general.alignment").copied().unwrap_or(32);
        if align == 0 || !align.is_power_of_two() || align > 4096 {
            return Err(format!("Invalid mmproj GGUF alignment {}", align));
        }
        let mut tmap = HashMap::<String, ([usize; 4], usize, u32, usize)>::with_capacity(n_tensors.min(4096));
        for _ in 0..n_tensors {
            let name = rstr(&mut p)?;
            let nd = ru32(&mut p)? as usize;
            if nd == 0 || nd > 4 {
                return Err(format!("Invalid mmproj tensor rank {} on {}", nd, name));
            }
            let mut dims = [1usize; 4];
            for d in 0..nd {
                let dv = usize::try_from(ru64(&mut p)?).map_err(|_| "dim overflow".to_string())?;
                dims[d] = dv;
            }
            let dt = ru32(&mut p)?;
            let off = usize::try_from(ru64(&mut p)?).map_err(|_| "tensor off overflow".to_string())?;
            tmap.insert(name, (dims, nd, dt, off));
        }
        let data_base = p
            .checked_add(align - 1)
            .map(|v| v & !(align - 1))
            .ok_or_else(|| "mmproj data_base overflow".to_string())?;

        let bind_matrix = |tname: &str, conv_last_is_out: bool| -> Result<QMat, String> {
            let &(dims, nd, dt, rel) = tmap.get(tname).ok_or_else(|| format!("missing mmproj tensor {}", tname))?;
            if nd == 0 || nd > 4 {
                return Err(format!("invalid mmproj tensor nd={} on {}", nd, tname));
            }
            let (rows, cols) = if nd == 1 {
                (1usize, dims[0])
            } else if conv_last_is_out && nd > 2 {
                // Conv2D / Conv3D GGUF patch_embd layout: [kw, kh, (kt,) C_in, C_out] -> rows = C_out, cols = prod(dims[..nd-1])
                let c = dims[..nd - 1]
                    .iter()
                    .try_fold(1usize, |a, &b| a.checked_mul(b))
                    .ok_or_else(|| "mmproj conv cols overflow".to_string())?;
                (dims[nd - 1], c)
            } else {
                let r = dims[1..nd]
                    .iter()
                    .try_fold(1usize, |a, &b| a.checked_mul(b))
                    .ok_or_else(|| "mmproj rows overflow".to_string())?;
                (r, dims[0])
            };
            if rows == 0 || cols == 0 {
                return Err(format!("zero dimension on mmproj tensor {}", tname));
            }
            let rb = simd_q8::row_byte_size(dt, cols).ok_or_else(|| format!("unsupported mmproj dtype {} on {}", dt, tname))?;
            let nbytes = rows.checked_mul(rb).ok_or("overflow")?;
            let off = data_base.checked_add(rel).ok_or("offset overflow")?;
            let end = off.checked_add(nbytes).ok_or("end overflow")?;
            if end > data.len() {
                return Err(format!("mmproj tensor {} out of bounds", tname));
            }
            Ok(QMat { dtype: dt, rows, cols, off, nbytes, shard: 0, hadamard_folded: false })
        };
        let bind = |tname: &str| -> Result<QMat, String> { bind_matrix(tname, false) };
        let read_vec = |tname: &str| -> Result<Vec<f32>, String> {
            let m = bind(tname)?;
            let n = m.rows.checked_mul(m.cols).ok_or("read_vec overflow")?;
            if n > MAX_MMPROJ_VEC_ELEMS {
                return Err(format!("mmproj vector {} too large ({})", tname, n));
            }
            let mut out = vec![0.0f32; n];
            simd_q8::dequant_row_ext(m.dtype, m.slice(data), 0, n, &mut out);
            Ok(out)
        };

        let projector_type = s_meta
            .get("clip.projector_type")
            .or_else(|| s_meta.get("clip.vision.projector_type"))
            .cloned()
            .unwrap_or_else(|| "mlp".to_string());
        let patch_embd_name = if tmap.contains_key("v.patch_embd.weight") {
            "v.patch_embd.weight"
        } else if tmap.contains_key("v.patch_embd.weight.0") {
            "v.patch_embd.weight.0"
        } else {
            return Err("mmproj missing v.patch_embd.weight".to_string());
        };
        let patch_embd = bind_matrix(patch_embd_name, true)?;
        let patch_embd_1 = bind_matrix("v.patch_embd.weight.1", true)
            .ok()
            .filter(|m| m.rows == patch_embd.rows && m.cols == patch_embd.cols);
        let patch_bias = read_vec("v.patch_embd.bias").ok();
        let dim = patch_embd.rows;
        let proj_dim = u_meta
            .get("clip.vision.projection_dim")
            .copied()
            .unwrap_or(dim);
        let patch_size = u_meta.get("clip.vision.patch_size").copied().unwrap_or(14).max(1);
        let image_size = u_meta.get("clip.vision.image_size").copied().unwrap_or(336).max(patch_size);
        let heads = u_meta
            .get("clip.vision.attention.head_count")
            .copied()
            .unwrap_or(16)
            .clamp(1, dim.max(1));
        let mut merge_size = u_meta.get("clip.vision.spatial_merge_size").copied().unwrap_or(1).max(1);
        let mut n_blk = u_meta.get("clip.vision.block_count").copied().unwrap_or(0).min(256);
        if n_blk == 0 {
            let mut max_b: Option<usize> = None;
            for k in tmap.keys() {
                if let Some(rest) = k.strip_prefix("v.blk.") {
                    if let Some((idx_s, _)) = rest.split_once('.') {
                        if let Ok(idx) = idx_s.parse::<usize>() {
                            max_b = Some(max_b.map_or(idx, |m| m.max(idx)));
                        }
                    }
                }
            }
            if let Some(m) = max_b {
                n_blk = (m + 1).min(256);
            }
        }
        let eps = f_meta
            .get("clip.vision.attention.layer_norm_epsilon")
            .or_else(|| f_meta.get("clip.vision.attention.layer_norm_rms_epsilon"))
            .copied()
            .filter(|v| *v > 0.0 && v.is_finite())
            .unwrap_or(1e-6);
        let use_silu = b_meta
            .get("clip.use_silu")
            .or_else(|| b_meta.get("clip.vision.use_silu"))
            .copied()
            .unwrap_or_else(|| {
                let pt = projector_type.to_ascii_lowercase();
                pt.contains("qwen2") || pt.contains("pixtral") || pt.contains("mllama")
            });
        let use_gelu_opt = b_meta
            .get("clip.use_gelu")
            .or_else(|| b_meta.get("clip.vision.use_gelu"))
            .copied();
        let use_quick_gelu = !use_silu && use_gelu_opt == Some(false);
        let mean = f_arr.get("clip.vision.image_mean").filter(|v| v.len() >= 3).map(|v| [v[0], v[1], v[2]]).unwrap_or([0.5, 0.5, 0.5]);
        let std = f_arr.get("clip.vision.image_std").filter(|v| v.len() >= 3).map(|v| [v[0], v[1], v[2]]).unwrap_or([0.5, 0.5, 0.5]);

        let class_embd = read_vec("v.class_embd").ok().filter(|v| v.len() >= dim);
        let pre_ln_w = read_vec("v.pre_ln.weight").ok().filter(|v| v.len() >= dim);
        let pre_ln_b = read_vec("v.pre_ln.bias").ok().filter(|v| v.len() >= dim);
        let (pos_embd, pos_embd_dims) = if let Some(&(d, _, _, _)) = tmap.get("v.position_embd.weight") {
            (read_vec("v.position_embd.weight").ok(), d)
        } else {
            (None, [0; 4])
        };

        let mut blocks = Vec::new();
        for l in 0..n_blk {
            let pfx = format!("v.blk.{}.", l);
            let attn = if let Ok(wqkv) = bind(&format!("{}attn_qkv.weight", pfx)) {
                let bqkv = read_vec(&format!("{}attn_qkv.bias", pfx)).ok();
                VisionAttnProj::FusedQkv { wqkv, bqkv }
            } else {
                let Ok(wq) = bind(&format!("{}attn_q.weight", pfx)) else { break };
                let Ok(wk) = bind(&format!("{}attn_k.weight", pfx)) else { break };
                let Ok(wv) = bind(&format!("{}attn_v.weight", pfx)) else { break };
                let bq = read_vec(&format!("{}attn_q.bias", pfx)).ok();
                let bk = read_vec(&format!("{}attn_k.bias", pfx)).ok();
                let bv = read_vec(&format!("{}attn_v.bias", pfx)).ok();
                VisionAttnProj::Split { wq, wk, wv, bq, bk, bv }
            };
            let Ok(wo) = bind(&format!("{}attn_out.weight", pfx)) else { break };
            let bo = read_vec(&format!("{}attn_out.bias", pfx)).ok();
            let q_norm = read_vec(&format!("{}attn_q_norm.weight", pfx)).ok();
            let k_norm = read_vec(&format!("{}attn_k_norm.weight", pfx)).ok();
            let attn_post_norm = read_vec(&format!("{}attn_post_norm.weight", pfx)).ok();
            let Ok(w_up) = bind(&format!("{}ffn_up.weight", pfx)) else { break };
            let b_up = read_vec(&format!("{}ffn_up.bias", pfx)).ok();
            let Ok(w_down) = bind(&format!("{}ffn_down.weight", pfx)) else { break };
            let b_down = read_vec(&format!("{}ffn_down.bias", pfx)).ok();
            let w_gate = bind(&format!("{}ffn_gate.weight", pfx)).ok();
            let b_gate = read_vec(&format!("{}ffn_gate.bias", pfx)).ok();
            let ffn_post_norm = read_vec(&format!("{}ffn_post_norm.weight", pfx)).ok();
            let ln1_w = read_vec(&format!("{}ln1.weight", pfx)).unwrap_or_else(|_| vec![1.0; dim]);
            let ln1_b = read_vec(&format!("{}ln1.bias", pfx)).ok();
            let ln2_w = read_vec(&format!("{}ln2.weight", pfx)).unwrap_or_else(|_| vec![1.0; dim]);
            let ln2_b = read_vec(&format!("{}ln2.bias", pfx)).ok();
            blocks.push(VisionBlock {
                ln1_w, ln1_b, attn, q_norm, k_norm, wo, bo, attn_post_norm,
                ln2_w, ln2_b, w_up, b_up, w_gate, b_gate, w_down, b_down, ffn_post_norm,
            });
        }

        // Bind paired (weight, bias) for ViT post-norm (`v.post_ln` / `v.patch_norm.1` / `v.norm`)
        // separately from post-merge multimodal norm (`mm.soft_emb_norm` / `mm.norm`)!
        let (post_ln_w, post_ln_b) = if let Ok(w) = read_vec("v.post_ln.weight") {
            (Some(w), read_vec("v.post_ln.bias").ok())
        } else if let Ok(w) = read_vec("v.patch_norm.1.weight") {
            (Some(w), read_vec("v.patch_norm.1.bias").ok())
        } else if let Ok(w) = read_vec("v.norm.weight") {
            (Some(w), read_vec("v.norm.bias").ok())
        } else {
            (None, None)
        };
        let (mm_norm_w, mm_norm_b) = if let Ok(w) = read_vec("mm.soft_emb_norm.weight") {
            (Some(w), read_vec("mm.soft_emb_norm.bias").ok())
        } else if let Ok(w) = read_vec("mm.norm.weight") {
            (Some(w), read_vec("mm.norm.bias").ok())
        } else {
            (None, None)
        };
        // Pair vision projector layers strictly within the same naming family (never bind audio `mm.a.*` onto vision!)
        let (mm_proj, mm_proj_b, mm_proj_2, mm_proj_2_b) = if let Ok(p) = bind("mm.input_projection.weight") {
            (Some(p), read_vec("mm.input_projection.bias").ok(), None, None)
        } else if let Ok(p) = bind("mm.0.weight") {
            let p2 = bind("mm.2.weight").ok();
            let b2 = if p2.is_some() { read_vec("mm.2.bias").ok() } else { None };
            (Some(p), read_vec("mm.0.bias").ok(), p2, b2)
        } else if let Ok(p) = bind("mm.mlp.0.weight") {
            let p2 = bind("mm.mlp.2.weight").ok();
            let b2 = if p2.is_some() { read_vec("mm.mlp.2.bias").ok() } else { None };
            (Some(p), read_vec("mm.mlp.0.bias").ok(), p2, b2)
        } else if let Ok(p) = bind("mm.fc1.weight") {
            let p2 = bind("mm.fc2.weight").ok();
            let b2 = if p2.is_some() { read_vec("mm.fc2.bias").ok() } else { None };
            (Some(p), read_vec("mm.fc1.bias").ok(), p2, b2)
        } else {
            (None, None, None, None)
        };
        // Structural spatial_merge_size inference when metadata omits it (e.g. `mm.0.weight` has `4 * dim` cols -> `merge_size = 2`)
        if merge_size == 1 && dim > 0 {
            if let Some(ref p1) = mm_proj {
                if p1.cols > dim && p1.cols % dim == 0 {
                    let ratio = p1.cols / dim;
                    let root = (ratio as f64).sqrt().round() as usize;
                    if root >= 2 && root * root == ratio {
                        merge_size = root;
                    }
                }
            }
        }

        Ok(Self {
            projector_type,
            dim,
            proj_dim,
            patch_size,
            image_size,
            heads,
            merge_size,
            eps,
            use_silu,
            use_quick_gelu,
            mean,
            std,
            mmap,
            patch_embd,
            patch_embd_1,
            patch_bias,
            class_embd,
            pre_ln_w,
            pre_ln_b,
            pos_embd,
            pos_embd_dims,
            blocks,
            post_ln_w,
            post_ln_b,
            mm_norm_w,
            mm_norm_b,
            mm_proj,
            mm_proj_b,
            mm_proj_2,
            mm_proj_2_b,
        })
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Encode an RGB image into `[n_tokens, out_dim]` flat FP32 multimodal embeddings.
    /// `max_side` caps the resized side (default `self.image_size`) for fast edge inference.
    pub fn encode_image(&self, img: &RgbImage, max_side: Option<usize>) -> (usize, usize, Vec<f32>) {
        let data = self.mmap.as_slice();
        let ps = self.patch_size.max(1);
        let ms = self.merge_size.max(1);
        let min_side = ps * ms;
        let side = max_side
            .unwrap_or_else(|| img.width.max(img.height).clamp(min_side, self.image_size.min(384).max(min_side)))
            .max(min_side);
        let grid_s = ((side / ps).max(ms) / ms * ms).max(ms);
        let target_px = grid_s * ps;
        let resized = img.resize_bilinear(target_px, target_px);

        let n_grid_patches = grid_s * grid_s;
        let has_cls = self.class_embd.is_some();
        let n_patches = n_grid_patches + if has_cls { 1 } else { 0 };
        let patch_in = self.patch_embd.cols;
        let single_frame_in = 3 * ps * ps;
        let d = self.patch_embd.rows;
        let mut x = vec![0.0f32; n_patches * d];
        let mut patch_vec = vec![0.0f32; patch_in];

        let pos_has_cls = has_cls && self.pos_embd.as_ref().map_or(false, |pe| {
            if self.pos_embd_dims[2] == 2 || d == 0 {
                return false;
            }
            let slots = pe.len() / d;
            if slots == n_grid_patches + 1 {
                true
            } else if slots > 1 {
                let s = ((slots - 1) as f64).sqrt().round() as usize;
                s * s + 1 == slots
            } else {
                false
            }
        });
        if let Some(ref cls) = self.class_embd {
            x[..d].copy_from_slice(&cls[..d]);
            if pos_has_cls {
                if let Some(ref pe) = self.pos_embd {
                    if pe.len() >= d {
                        simd::add_inplace_f32(&mut x[..d], &pe[..d]);
                    }
                }
            }
        }
        let patch_tok_off = if has_cls { 1 } else { 0 };
        let mut dst_t1 = if self.patch_embd_1.is_some() { vec![0.0f32; d] } else { Vec::new() };

        for py in 0..grid_s {
            for px in 0..grid_s {
                patch_vec.fill(0.0);
                let mut idx = 0usize;
                for c in 0..3 {
                    for dy in 0..ps {
                        for dx in 0..ps {
                            if idx >= patch_in { break; }
                            let iy = py * ps + dy;
                            let ix = px * ps + dx;
                            let v = resized.rgb[(iy * target_px + ix) * 3 + c] as f32 / 255.0;
                            patch_vec[idx] = (v - self.mean[c]) / self.std[c].max(1e-6);
                            idx += 1;
                        }
                    }
                }
                // Conv3D temporal=2 (e.g. Qwen2/2.5/3-VL): duplicate frame 0 into frame 1
                if patch_in == 2 * single_frame_in && idx == single_frame_in {
                    for k_i in 0..single_frame_in {
                        patch_vec[single_frame_in + k_i] = patch_vec[k_i];
                    }
                }
                let p_idx = py * grid_s + px;
                let tok_idx = p_idx + patch_tok_off;
                let dst = &mut x[tok_idx * d..(tok_idx + 1) * d];
                simd_q8::matvec_quant_q8_into(
                    self.patch_embd.dtype,
                    self.patch_embd.slice(data),
                    &patch_vec,
                    d,
                    patch_in,
                    dst,
                );
                // Conv3D second temporal slice (`v.patch_embd.weight.1`, e.g. Qwen2/3-VL static image = 2 identical frames)
                if let Some(ref pe1) = self.patch_embd_1 {
                    simd_q8::matvec_quant_q8_into(pe1.dtype, pe1.slice(data), &patch_vec, d, patch_in, &mut dst_t1);
                    simd::add_inplace_f32(dst, &dst_t1);
                }
                if let Some(ref pb) = self.patch_bias {
                    simd::add_inplace_f32(dst, &pb[..d.min(pb.len())]);
                }
                // Add 1D or 2D separable positional embedding (e.g. Gemma-4 `[2, max_pos, D]`, CLIP `1 + G^2` or `G^2`)
                if let Some(ref pe) = self.pos_embd {
                    if self.pos_embd_dims[2] == 2 && self.pos_embd_dims[0] == d {
                        let max_p = self.pos_embd_dims[1].max(1);
                        let ox = (px % max_p) * d;
                        let oy = (max_p + (py % max_p)) * d;
                        if oy + d <= pe.len() {
                            for j in 0..d {
                                dst[j] += pe[ox + j] + pe[oy + j];
                            }
                        }
                    } else {
                        let pe_i = if pos_has_cls { tok_idx } else { p_idx };
                        if (pe_i + 1) * d <= pe.len() {
                            simd::add_inplace_f32(dst, &pe[pe_i * d..(pe_i + 1) * d]);
                        }
                    }
                }
            }
        }
        if let Some(ref pre_w) = self.pre_ln_w {
            let mut norm_tmp = vec![0.0f32; d];
            for t in 0..n_patches {
                layer_or_rms_norm(&x[t * d..(t + 1) * d], &pre_w[..d], self.pre_ln_b.as_deref(), self.eps, &mut norm_tmp);
                x[t * d..(t + 1) * d].copy_from_slice(&norm_tmp);
            }
        }

        // Run ViT encoder blocks (full bidirectional self-attention + MLP)
        let eff_heads = if d == 0 {
            1
        } else if self.heads > 0 && d % self.heads == 0 {
            self.heads
        } else {
            1
        };
        let hd = (d / eff_heads).max(1);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut h = vec![0.0f32; n_patches * d];
        let mut q = vec![0.0f32; n_patches * d];
        let mut k = vec![0.0f32; n_patches * d];
        let mut v = vec![0.0f32; n_patches * d];
        let mut qkv_buf = Vec::<f32>::new();
        let mut att = vec![0.0f32; n_patches * d];
        let mut tmp = vec![0.0f32; n_patches * d];
        for blk in &self.blocks {
            let attn_ok = match &blk.attn {
                VisionAttnProj::Split { wq, wk, wv, .. } => {
                    wq.rows == d && wq.cols == d && wk.rows == d && wk.cols == d && wv.rows == d && wv.cols == d
                }
                VisionAttnProj::FusedQkv { wqkv, .. } => wqkv.rows == 3 * d && wqkv.cols == d,
            };
            let ff = blk.w_up.rows;
            let ffn_ok = blk.wo.rows == d
                && blk.wo.cols == d
                && blk.w_up.cols == d
                && blk.w_down.rows == d
                && blk.w_down.cols == ff
                && blk.w_gate.as_ref().map_or(true, |wg| wg.rows == ff && wg.cols == d);
            if !attn_ok || !ffn_ok {
                break;
            }
            for t in 0..n_patches {
                layer_or_rms_norm(&x[t * d..(t + 1) * d], &blk.ln1_w, blk.ln1_b.as_deref(), self.eps, &mut h[t * d..(t + 1) * d]);
            }
            match &blk.attn {
                VisionAttnProj::Split { wq, wk, wv, bq, bk, bv } => {
                    simd_q8::matmul_quant_batch_into(wq.dtype, wq.slice(data), &h, n_patches, d, d, &mut q);
                    simd_q8::matmul_quant_batch_into(wk.dtype, wk.slice(data), &h, n_patches, d, d, &mut k);
                    simd_q8::matmul_quant_batch_into(wv.dtype, wv.slice(data), &h, n_patches, d, d, &mut v);
                    if let Some(ref b) = bq {
                        for t in 0..n_patches { simd::add_inplace_f32(&mut q[t * d..(t + 1) * d], &b[..d.min(b.len())]); }
                    }
                    if let Some(ref b) = bk {
                        for t in 0..n_patches { simd::add_inplace_f32(&mut k[t * d..(t + 1) * d], &b[..d.min(b.len())]); }
                    }
                    if let Some(ref b) = bv {
                        for t in 0..n_patches { simd::add_inplace_f32(&mut v[t * d..(t + 1) * d], &b[..d.min(b.len())]); }
                    }
                }
                VisionAttnProj::FusedQkv { wqkv, bqkv } => {
                    qkv_buf.resize(n_patches * 3 * d, 0.0);
                    simd_q8::matmul_quant_batch_into(wqkv.dtype, wqkv.slice(data), &h, n_patches, 3 * d, d, &mut qkv_buf);
                    for t in 0..n_patches {
                        let row = &mut qkv_buf[t * 3 * d..(t + 1) * 3 * d];
                        if let Some(ref b) = bqkv {
                            simd::add_inplace_f32(row, &b[..(3 * d).min(b.len())]);
                        }
                        q[t * d..(t + 1) * d].copy_from_slice(&row[0..d]);
                        k[t * d..(t + 1) * d].copy_from_slice(&row[d..2 * d]);
                        v[t * d..(t + 1) * d].copy_from_slice(&row[2 * d..3 * d]);
                    }
                }
            }
            if let Some(ref qn) = blk.q_norm {
                if qn.len() >= hd {
                    for t in 0..n_patches {
                        for hi in 0..eff_heads {
                            simd::rms_norm_inplace_f32(&mut q[t * d + hi * hd..t * d + (hi + 1) * hd], &qn[..hd], self.eps);
                        }
                    }
                }
            }
            if let Some(ref kn) = blk.k_norm {
                if kn.len() >= hd {
                    for t in 0..n_patches {
                        for hi in 0..eff_heads {
                            simd::rms_norm_inplace_f32(&mut k[t * d + hi * hd..t * d + (hi + 1) * hd], &kn[..hd], self.eps);
                        }
                    }
                }
            }
            att.fill(0.0);
            let q_ref = &q;
            let k_ref = &k;
            let v_ref = &v;
            let att_ptr = att.as_mut_ptr() as usize;
            simd::parallel_rows(eff_heads, |h0, h1| {
                let mut scores = vec![0.0f32; n_patches];
                for hi in h0..h1 {
                    for t in 0..n_patches {
                        let qh = &q_ref[t * d + hi * hd..t * d + (hi + 1) * hd];
                        let mut mx = f32::NEG_INFINITY;
                        for s in 0..n_patches {
                            let kh = &k_ref[s * d + hi * hd..s * d + (hi + 1) * hd];
                            let sc = simd::dot_f32(qh, kh) * scale;
                            scores[s] = sc;
                            if sc > mx { mx = sc; }
                        }
                        let mut sum = 0.0f32;
                        for sc in scores.iter_mut() {
                            *sc = (*sc - mx).exp();
                            sum += *sc;
                        }
                        let inv = 1.0 / sum.max(1e-12);
                        let oh = unsafe {
                            std::slice::from_raw_parts_mut(
                                (att_ptr as *mut f32).add(t * d + hi * hd),
                                hd,
                            )
                        };
                        for s in 0..n_patches {
                            let w = scores[s] * inv;
                            let vh = &v_ref[s * d + hi * hd..s * d + (hi + 1) * hd];
                            simd::axpy_f32(oh, vh, w);
                        }
                    }
                }
            });
            tmp.fill(0.0);
            simd_q8::matmul_quant_batch_into(blk.wo.dtype, blk.wo.slice(data), &att, n_patches, d, d, &mut tmp);
            if let Some(ref bo) = blk.bo {
                for t in 0..n_patches { simd::add_inplace_f32(&mut tmp[t * d..(t + 1) * d], &bo[..d.min(bo.len())]); }
            }
            if let Some(ref pn) = blk.attn_post_norm {
                if pn.len() >= d {
                    for t in 0..n_patches {
                        simd::rms_norm_inplace_f32(&mut tmp[t * d..(t + 1) * d], &pn[..d], self.eps);
                    }
                }
            }
            simd::add_inplace_f32(&mut x, &tmp);

            for t in 0..n_patches {
                layer_or_rms_norm(&x[t * d..(t + 1) * d], &blk.ln2_w, blk.ln2_b.as_deref(), self.eps, &mut h[t * d..(t + 1) * d]);
            }
            let mut u = vec![0.0f32; n_patches * ff];
            simd_q8::matmul_quant_batch_into(blk.w_up.dtype, blk.w_up.slice(data), &h, n_patches, ff, d, &mut u);
            if let Some(ref bu) = blk.b_up {
                for t in 0..n_patches { simd::add_inplace_f32(&mut u[t * ff..(t + 1) * ff], &bu[..ff.min(bu.len())]); }
            }
            tmp.fill(0.0);
            if let Some(ref wg) = blk.w_gate {
                let mut g = vec![0.0f32; n_patches * ff];
                simd_q8::matmul_quant_batch_into(wg.dtype, wg.slice(data), &h, n_patches, ff, d, &mut g);
                if let Some(ref bg) = blk.b_gate {
                    for t in 0..n_patches { simd::add_inplace_f32(&mut g[t * ff..(t + 1) * ff], &bg[..ff.min(bg.len())]); }
                }
                if self.use_silu {
                    simd::silu_mul_inplace(&mut g, &u);
                } else {
                    simd::gelu_mul_inplace(&mut g, &u);
                }
                simd_q8::matmul_quant_batch_into(blk.w_down.dtype, blk.w_down.slice(data), &g, n_patches, d, ff, &mut tmp);
            } else {
                if self.use_silu {
                    for val in u.iter_mut() {
                        let z = *val;
                        *val = z / (1.0 + (-z).exp());
                    }
                } else if self.use_quick_gelu {
                    for val in u.iter_mut() {
                        let z = *val;
                        *val = z / (1.0 + (-1.702 * z).exp());
                    }
                } else {
                    for val in u.iter_mut() {
                        let z = *val;
                        *val = 0.5 * z * (1.0 + (0.797_884_56 * (z + 0.044_715 * z * z * z)).tanh());
                    }
                }
                simd_q8::matmul_quant_batch_into(blk.w_down.dtype, blk.w_down.slice(data), &u, n_patches, d, ff, &mut tmp);
            }
            if let Some(ref bd) = blk.b_down {
                for t in 0..n_patches { simd::add_inplace_f32(&mut tmp[t * d..(t + 1) * d], &bd[..d.min(bd.len())]); }
            }
            if let Some(ref pn) = blk.ffn_post_norm {
                if pn.len() >= d {
                    for t in 0..n_patches {
                        simd::rms_norm_inplace_f32(&mut tmp[t * d..(t + 1) * d], &pn[..d], self.eps);
                    }
                }
            }
            simd::add_inplace_f32(&mut x, &tmp);
        }

        if let Some(ref pln) = self.post_ln_w {
            if pln.len() >= d {
                let mut norm_tmp = vec![0.0f32; d];
                for t in 0..n_patches {
                    layer_or_rms_norm(&x[t * d..(t + 1) * d], &pln[..d], self.post_ln_b.as_deref(), self.eps, &mut norm_tmp);
                    x[t * d..(t + 1) * d].copy_from_slice(&norm_tmp);
                }
            }
        }

        // Drop CLS token before 2D spatial merge (CLIP/EVA-CLIP LLaVA projectors skip CLS before spatial pooling)
        let (spatial_x, spatial_n) = if has_cls && self.merge_size > 1 {
            (&x[d..], n_grid_patches)
        } else {
            (&x[..], n_patches)
        };

        // Spatial merge when merge_size > 1:
        // - Qwen2-VL / Qwen3-VL `mm.0.weight` expects concatenated `[ms * ms * d]` vectors
        // - Gemma-4 `mm.input_projection.weight` expects average-pooled `[d]` vectors
        let concat_merge = self
            .mm_proj
            .as_ref()
            .map_or(false, |p1| self.merge_size > 1 && p1.cols == self.merge_size * self.merge_size * d);
        let (n_tok, mut out_dim, mut feat) = if self.merge_size > 1 && grid_s >= self.merge_size {
            let ms = self.merge_size;
            let og = grid_s / ms;
            if concat_merge {
                let cat_d = ms * ms * d;
                let mut merged = vec![0.0f32; og * og * cat_d];
                for oy in 0..og {
                    for ox in 0..og {
                        let base = (oy * og + ox) * cat_d;
                        let mut k_i = 0usize;
                        for dy in 0..ms {
                            for dx in 0..ms {
                                let p = (oy * ms + dy) * grid_s + (ox * ms + dx);
                                merged[base + k_i * d..base + (k_i + 1) * d]
                                    .copy_from_slice(&spatial_x[p * d..(p + 1) * d]);
                                k_i += 1;
                            }
                        }
                    }
                }
                (og * og, cat_d, merged)
            } else {
                let mut pooled = vec![0.0f32; og * og * d];
                let inv = 1.0f32 / ((ms * ms) as f32);
                for oy in 0..og {
                    for ox in 0..og {
                        let dst = &mut pooled[(oy * og + ox) * d..(oy * og + ox + 1) * d];
                        for dy in 0..ms {
                            for dx in 0..ms {
                                let p = (oy * ms + dy) * grid_s + (ox * ms + dx);
                                simd::axpy_f32(dst, &spatial_x[p * d..(p + 1) * d], inv);
                            }
                        }
                    }
                }
                (og * og, d, pooled)
            }
        } else {
            (spatial_n, d, spatial_x.to_vec())
        };

        // Post-merge multimodal norm (`mm.soft_emb_norm` for Gemma-3/4, `mm.norm` for concat mergers)
        if let Some(ref mnw) = self.mm_norm_w {
            if mnw.len() >= out_dim {
                let mut norm_tmp = vec![0.0f32; out_dim];
                for t in 0..n_tok {
                    layer_or_rms_norm(&feat[t * out_dim..(t + 1) * out_dim], &mnw[..out_dim], self.mm_norm_b.as_deref(), self.eps, &mut norm_tmp);
                    feat[t * out_dim..(t + 1) * out_dim].copy_from_slice(&norm_tmp);
                }
            }
        }

        // Multimodal projection into LLM embedding space
        if let Some(ref p1) = self.mm_proj {
            if p1.cols == out_dim {
                let mut proj1 = vec![0.0f32; n_tok * p1.rows];
                simd_q8::matmul_quant_batch_into(p1.dtype, p1.slice(data), &feat, n_tok, p1.rows, p1.cols, &mut proj1);
                if let Some(ref b1) = self.mm_proj_b {
                    for t in 0..n_tok {
                        simd::add_inplace_f32(&mut proj1[t * p1.rows..(t + 1) * p1.rows], &b1[..p1.rows.min(b1.len())]);
                    }
                }
                feat = proj1;
                out_dim = p1.rows;
                if let Some(ref p2) = self.mm_proj_2 {
                    if p2.cols == out_dim {
                        for val in feat.iter_mut() {
                            let z = *val;
                            *val = 0.5 * z * (1.0 + (0.797_884_56 * (z + 0.044_715 * z * z * z)).tanh());
                        }
                        let mut proj2 = vec![0.0f32; n_tok * p2.rows];
                        simd_q8::matmul_quant_batch_into(p2.dtype, p2.slice(data), &feat, n_tok, p2.rows, p2.cols, &mut proj2);
                        if let Some(ref b2) = self.mm_proj_2_b {
                            for t in 0..n_tok {
                                simd::add_inplace_f32(&mut proj2[t * p2.rows..(t + 1) * p2.rows], &b2[..p2.rows.min(b2.len())]);
                            }
                        }
                        feat = proj2;
                        out_dim = p2.rows;
                    }
                }
            }
        }
        (n_tok, out_dim, feat)
    }
}

fn layer_or_rms_norm(x: &[f32], w: &[f32], b: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let n = x.len().min(out.len()).min(w.len());
    if n == 0 {
        return;
    }
    if let Some(bias) = b {
        let nb = n.min(bias.len());
        let mean: f32 = x[..n].iter().sum::<f32>() / (n as f32);
        let var: f32 = x[..n].iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (n as f32);
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..nb {
            out[i] = (x[i] - mean) * inv * w[i] + bias[i];
        }
        for i in nb..n {
            out[i] = (x[i] - mean) * inv * w[i];
        }
    } else {
        simd::rms_norm_f32(&mut out[..n], &x[..n], &w[..n], eps);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn vision_decoders_ppm_bmp_png_and_real_gemma4_mmproj() {
        // 1. P6 PPM decode
        let ppm = b"P6\n2 2\n255\n\xff\x00\x00\x00\xff\x00\x00\x00\xff\xff\xff\xff";
        let im_ppm = RgbImage::decode_bytes(ppm).expect("decode PPM");
        assert_eq!((im_ppm.width, im_ppm.height), (2, 2));
        assert_eq!(&im_ppm.rgb[0..3], &[255, 0, 0]);
        assert_eq!(&im_ppm.rgb[9..12], &[255, 255, 255]);

        // 2. 24-bit BMP decode (2x2)
        let mut bmp = vec![0u8; 54 + 16];
        bmp[0..2].copy_from_slice(b"BM");
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&2i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&(-2i32).to_le_bytes()); // top-down
        bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        // Row 0: BGR(0,0,255)=Red, BGR(0,255,0)=Green
        bmp[54..60].copy_from_slice(&[0, 0, 255, 0, 255, 0]);
        let im_bmp = RgbImage::decode_bytes(&bmp).expect("decode BMP");
        assert_eq!(&im_bmp.rgb[0..6], &[255, 0, 0, 0, 255, 0]);

        // 3. Minimal 1x1 RGB PNG (stored DEFLATE block inside valid zlib stream)
        let mut png = Vec::<u8>::from(*b"\x89PNG\r\n\x1a\n");
        let push_chunk = |dst: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]| {
            dst.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            dst.extend_from_slice(tag);
            dst.extend_from_slice(payload);
            dst.extend_from_slice(&0u32.to_be_bytes());
        };
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&1u32.to_be_bytes());
        ihdr[4..8].copy_from_slice(&1u32.to_be_bytes());
        ihdr[8] = 8; // 8-bit
        ihdr[9] = 2; // RGB
        push_chunk(&mut png, b"IHDR", &ihdr);
        // zlib header (78 01) + stored block (final=1, len=4, nlen=!4) + filter=0, R=12, G=34, B=56 + 4B adler
        let zlib = [0x78u8, 0x01, 0x01, 0x04, 0x00, 0xfb, 0xff, 0x00, 12, 34, 56, 0, 0, 0, 0];
        push_chunk(&mut png, b"IDAT", &zlib);
        push_chunk(&mut png, b"IEND", &[]);
        let im_png = RgbImage::decode_bytes(&png).expect("decode PNG");
        assert_eq!((im_png.width, im_png.height), (1, 1));
        assert_eq!(&im_png.rgb, &[12, 34, 56]);

        // 4. Real local Gemma-4 mmproj GGUF verification (skipped cleanly if absent)
        let mm_path = PathBuf::from(r"c:\Users\K.K\Downloads\models\huggingface\hub\models--google--gemma4--12b\mmproj-Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-BF16.gguf");
        if mm_path.exists() {
            let vm = VisionModel::load_gguf(&mm_path).expect("load real Gemma-4 mmproj");
            assert_eq!(vm.projector_type, "gemma4uv");
            let (ntok, odim, emb) = vm.encode_image(&im_ppm, Some(vm.patch_size * 2));
            assert!(ntok >= 1 && odim > 0 && emb.len() == ntok * odim);
            assert!(emb.iter().all(|v| v.is_finite()));
        }

        // 5. Security regression: DEFLATE zip-bomb & IHDR dimension overflow & PNM overflow rejected cleanly
        let mut bomb_png = Vec::<u8>::from(*b"\x89PNG\r\n\x1a\n");
        let mut big_ihdr = [0u8; 13];
        big_ihdr[0..4].copy_from_slice(&0x8000_0000u32.to_be_bytes());
        big_ihdr[4..8].copy_from_slice(&0x8000_0000u32.to_be_bytes());
        big_ihdr[8] = 8;
        big_ihdr[9] = 6;
        push_chunk(&mut bomb_png, b"IHDR", &big_ihdr);
        push_chunk(&mut bomb_png, b"IEND", &[]);
        assert!(RgbImage::decode_bytes(&bomb_png).is_err(), "IHDR overflow must be rejected");

        // PNM huge dim + bad maxv rejected without panic
        assert!(RgbImage::decode_bytes(b"P6\n9999999999 9999999999\n255\n").is_err());
        assert!(RgbImage::decode_bytes(b"P6\n1 1\n65535\n\x00\x00\x00").is_err());

        // Real Qwen3-VL mmproj 4D Conv2D + 2x2 concat merger verification (skipped if absent)
        let qwen_mm = PathBuf::from(r"c:\Users\K.K\Desktop\NanoJSLLM\model\mmproj-BF16.gguf");
        if qwen_mm.exists() {
            let vm = VisionModel::load_gguf(&qwen_mm).expect("load real Qwen3-VL mmproj");
            assert_eq!(vm.dim, 1152, "4D Conv2D v.patch_embd.weight must bind dim=1152 (not 55296)");
            let (ntok, odim, emb) = vm.encode_image(&im_ppm, Some(vm.patch_size * 2));
            assert!(ntok == 1 && odim == 2048 && emb.len() == 2048, "got ntok={} odim={}", ntok, odim);
            assert!(emb.iter().all(|v| v.is_finite()));
        }
    }
}
