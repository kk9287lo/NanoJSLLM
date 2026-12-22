//! Zero-dependency `#![no_std]` 17-dtype Quantized Bare-Metal SIMD Engine.
//! Supports F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
//! IQ4_NL, MXFP4, NVFP4, PTQ1_0 + runtime-dispatched AVX2+FMA+F16C Q8xQ8 integer dot
//! products + Sylvester-Walsh-Hadamard FWHT + SMP multi-core parallel matvec.

#![allow(dead_code)]

extern crate alloc;

use crate::hw::MpPool;
use crate::iq_grids::{
    IQ1S_PACKED, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
};
use crate::math::{abs_f32, bf16_to_f32, f16_to_f32, round_f32, sqrt_f32};
use alloc::vec::Vec;
use core::ffi::c_void;

pub const IQ4_NL_LUT: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

pub const FP4_E2M1_X2: [i8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
];

pub const PTQ1_0_BITS_TABLE: [i8; 8] = [-3, -2, -1, 0, 1, 2, 3, 0];

/// Decode OCP FP8 E4M3fn byte to F32 with safe NaN clamp (`0x7F`/`0xFF` -> `0.0`).
#[inline(always)]
pub const fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let ax = b & 0x7f;
    if ax == 0x7f {
        return 0.0;
    }
    let sign = ((b & 0x80) as u32) << 24;
    let exp = (ax >> 3) as u32;
    let man = (ax & 0x07) as u32;
    if exp == 0 {
        let bits = match man {
            0 => sign,
            1 => sign | (118u32 << 23),
            2 => sign | (119u32 << 23),
            3 => sign | (119u32 << 23) | (4u32 << 20),
            4 => sign | (120u32 << 23),
            5 => sign | (120u32 << 23) | (2u32 << 20),
            6 => sign | (120u32 << 23) | (4u32 << 20),
            _ => sign | (120u32 << 23) | (6u32 << 20),
        };
        return f32::from_bits(bits);
    }
    f32::from_bits(sign | ((exp + 120) << 23) | (man << 20))
}

const fn build_f8_e4m3_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = fp8_e4m3_to_f32(i as u8);
        i += 1;
    }
    lut
}

/// Zero-allocation L1-resident 256-entry OCP FP8 E4M3fn -> F32 LUT (1 KB).
pub static F8_E4M3_LUT: [f32; 256] = build_f8_e4m3_lut();

/// Returns `(block_elements, block_bytes)` for all 33 bare-metal native GGUF dtypes.
#[inline]
pub fn dtype_layout(dtype: u32) -> Option<(usize, usize)> {
    match dtype {
        0 => Some((1, 4)),       // F32
        1 => Some((1, 2)),       // F16
        2 => Some((32, 18)),     // Q4_0
        3 => Some((32, 20)),     // Q4_1
        6 => Some((32, 22)),     // Q5_0
        7 => Some((32, 24)),     // Q5_1
        8 => Some((32, 34)),     // Q8_0
        9 => Some((32, 36)),     // Q8_1
        10 => Some((256, 84)),   // Q2_K
        11 => Some((256, 110)),  // Q3_K
        12 => Some((256, 144)),  // Q4_K
        13 => Some((256, 176)),  // Q5_K
        14 => Some((256, 210)),  // Q6_K
        15 => Some((256, 292)),  // Q8_K
        16 => Some((256, 66)),   // IQ2_XXS
        17 => Some((256, 74)),   // IQ2_XS
        18 => Some((256, 98)),   // IQ3_XXS
        19 => Some((256, 50)),   // IQ1_S
        20 => Some((32, 18)),    // IQ4_NL
        21 => Some((256, 110)),  // IQ3_S
        22 => Some((256, 82)),   // IQ2_S
        23 => Some((256, 136)),  // IQ4_XS
        29 => Some((256, 56)),   // IQ1_M
        30 => Some((1, 2)),      // BF16
        34 => Some((256, 54)),   // TQ1_0
        35 => Some((256, 66)),   // TQ2_0
        39 => Some((32, 17)),    // MXFP4
        40 => Some((64, 36)),    // NVFP4
        41 => Some((128, 18)),   // Q1_0
        42 => Some((64, 18)),    // Q2_0
        43 => Some((1, 1)),      // F8_E4M3
        44 => Some((256, 132)),  // FQ4_G256
        143 => Some((128, 28)),  // PTQ1_0
        _ => None,
    }
}

#[inline]
pub fn row_bytes(dtype: u32, cols: usize) -> usize {
    match dtype_layout(dtype) {
        Some((be, bb)) if cols > 0 && cols % be == 0 => (cols / be).checked_mul(bb).unwrap_or(0),
        _ => 0,
    }
}

#[inline(always)]
fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline(always)]
fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline(always)]
fn read_f32(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Quantized Q8_0 activation block (32 elements).
/// Safety invariant for AVX2 `VPSIGNB`: every element in `qs` MUST stay within `[-127, 127]`
/// (never `-128`) as enforced by `PreparedAct::prepare_q8_0`.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct ActQ8_0 {
    pub d: f32,
    pub qs: [i8; 32],
}

/// Quantized Q8_K activation block (256 elements + 16 sub-block sums).
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct ActQ8K {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

pub struct PreparedAct {
    pub q8_0: Vec<ActQ8_0>,
    pub q8_k: Vec<ActQ8K>,
}

impl PreparedAct {
    pub fn new() -> Self {
        Self {
            q8_0: Vec::new(),
            q8_k: Vec::new(),
        }
    }

    pub fn prepare_q8_0(&mut self, x: &[f32]) {
        let nb = x.len() / 32;
        self.q8_0.clear();
        self.q8_0.reserve(nb);
        for b in 0..nb {
            let s = &x[b * 32..b * 32 + 32];
            let mut amax = 0.0f32;
            for &v in s {
                let a = abs_f32(v);
                if a > amax {
                    amax = a;
                }
            }
            let valid = amax > 1e-30 && amax.is_finite();
            let d = if valid { amax / 127.0 } else { 0.0 };
            let id = if valid { 127.0 / amax } else { 0.0 };
            let mut qs = [0i8; 32];
            for i in 0..32 {
                qs[i] = (round_f32(s[i] * id) as i32).clamp(-127, 127) as i8;
            }
            self.q8_0.push(ActQ8_0 { d, qs });
        }
    }

    pub fn prepare_q8_k(&mut self, x: &[f32]) {
        let nb = x.len() / 256;
        self.q8_k.clear();
        self.q8_k.reserve(nb);
        for b in 0..nb {
            let s = &x[b * 256..b * 256 + 256];
            let mut amax = 0.0f32;
            for &v in s {
                let a = abs_f32(v);
                if a > amax {
                    amax = a;
                }
            }
            let valid = amax > 1e-30 && amax.is_finite();
            let d = if valid { amax / 127.0 } else { 0.0 };
            let id = if valid { 127.0 / amax } else { 0.0 };
            let mut qs = [0i8; 256];
            let mut bsums = [0i16; 16];
            for j in 0..16 {
                let mut sum = 0i32;
                for k in 0..16 {
                    let q = (round_f32(s[j * 16 + k] * id) as i32).clamp(-127, 127);
                    qs[j * 16 + k] = q as i8;
                    sum += q;
                }
                bsums[j] = sum as i16;
            }
            self.q8_k.push(ActQ8K { d, qs, bsums });
        }
    }
}

/// Orthonormal Sylvester-Walsh-Hadamard FWHT (for PrismML PTQ1_0 models).
pub fn fwht_inplace(x: &mut [f32], block_size: usize) {
    let bs = block_size.max(2);
    if !bs.is_power_of_two() || x.len() < bs {
        return;
    }
    let scale = 1.0 / sqrt_f32(bs as f32);
    let mut off = 0;
    while off + bs <= x.len() {
        let blk = &mut x[off..off + bs];
        let mut h = 1;
        while h < bs {
            let step = h << 1;
            let mut i = 0;
            while i < bs {
                for j in 0..h {
                    let u = blk[i + j];
                    let v = blk[i + j + h];
                    blk[i + j] = u + v;
                    blk[i + j + h] = u - v;
                }
                i += step;
            }
            h = step;
        }
        for v in blk.iter_mut() {
            *v *= scale;
        }
        off += bs;
    }
}

/// Exact dequantization of any single row (used for embedding lookup & testing).
pub fn dequant_row(dtype: u32, raw: &[u8], cols: usize, out: &mut [f32]) {
    let need = row_bytes(dtype, cols);
    if need == 0 || raw.len() < need || out.len() < cols {
        let n = cols.min(out.len());
        for v in out.iter_mut().take(n) {
            *v = 0.0;
        }
        return;
    }
    match dtype {
        0 => {
            for i in 0..cols {
                out[i] = read_f32(raw, i * 4);
            }
        }
        1 => {
            for i in 0..cols {
                out[i] = f16_to_f32(read_u16(raw, i * 2));
            }
        }
        30 => {
            for i in 0..cols {
                out[i] = bf16_to_f32(read_u16(raw, i * 2));
            }
        }
        2 => {
            // Q4_0
            for b in 0..cols / 32 {
                let p = b * 18;
                let d = f16_to_f32(read_u16(raw, p));
                for j in 0..16 {
                    let byte = raw[p + 2 + j];
                    out[b * 32 + j] = ((byte & 0xF) as i32 - 8) as f32 * d;
                    out[b * 32 + 16 + j] = ((byte >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        3 => {
            // Q4_1
            for b in 0..cols / 32 {
                let p = b * 20;
                let d = f16_to_f32(read_u16(raw, p));
                let m = f16_to_f32(read_u16(raw, p + 2));
                for j in 0..16 {
                    let byte = raw[p + 4 + j];
                    out[b * 32 + j] = (byte & 0xF) as f32 * d + m;
                    out[b * 32 + 16 + j] = (byte >> 4) as f32 * d + m;
                }
            }
        }
        6 => {
            // Q5_0
            for b in 0..cols / 32 {
                let p = b * 22;
                let d = f16_to_f32(read_u16(raw, p));
                let qh = read_u32(raw, p + 2);
                for j in 0..16 {
                    let byte = raw[p + 6 + j];
                    let x0 = ((byte & 0xF) as i32) | ((((qh >> j) & 1) as i32) << 4);
                    let x1 = ((byte >> 4) as i32) | ((((qh >> (j + 16)) & 1) as i32) << 4);
                    out[b * 32 + j] = (x0 - 16) as f32 * d;
                    out[b * 32 + 16 + j] = (x1 - 16) as f32 * d;
                }
            }
        }
        7 => {
            // Q5_1
            for b in 0..cols / 32 {
                let p = b * 24;
                let d = f16_to_f32(read_u16(raw, p));
                let m = f16_to_f32(read_u16(raw, p + 2));
                let qh = read_u32(raw, p + 4);
                for j in 0..16 {
                    let byte = raw[p + 8 + j];
                    let x0 = ((byte & 0xF) as i32) | ((((qh >> j) & 1) as i32) << 4);
                    let x1 = ((byte >> 4) as i32) | ((((qh >> (j + 16)) & 1) as i32) << 4);
                    out[b * 32 + j] = x0 as f32 * d + m;
                    out[b * 32 + 16 + j] = x1 as f32 * d + m;
                }
            }
        }
        8 => {
            // Q8_0
            for b in 0..cols / 32 {
                let p = b * 34;
                let d = f16_to_f32(read_u16(raw, p));
                for j in 0..32 {
                    out[b * 32 + j] = (raw[p + 2 + j] as i8) as f32 * d;
                }
            }
        }
        10 => {
            // Q2_K
            for b in 0..cols / 256 {
                let p = b * 84;
                let sc = &raw[p..p + 16];
                let qs = &raw[p + 16..p + 80];
                let d = f16_to_f32(read_u16(raw, p + 80));
                let dmin = f16_to_f32(read_u16(raw, p + 82));
                let mut o = b * 256;
                let mut is = 0;
                for n in 0..2 {
                    let qbase = n * 32;
                    for shift in (0..8).step_by(2) {
                        let dl = d * (sc[is] & 0xF) as f32;
                        let ml = dmin * (sc[is] >> 4) as f32;
                        is += 1;
                        for l in 0..16 {
                            out[o] = dl * ((qs[qbase + l] >> shift) & 3) as f32 - ml;
                            o += 1;
                        }
                        let dl2 = d * (sc[is] & 0xF) as f32;
                        let ml2 = dmin * (sc[is] >> 4) as f32;
                        is += 1;
                        for l in 0..16 {
                            out[o] = dl2 * ((qs[qbase + 16 + l] >> shift) & 3) as f32 - ml2;
                            o += 1;
                        }
                    }
                }
            }
        }
        11 => {
            // Q3_K
            for b in 0..cols / 256 {
                let p = b * 110;
                let hmask = &raw[p..p + 32];
                let qs = &raw[p + 32..p + 96];
                let sc = &raw[p + 96..p + 108];
                let d = f16_to_f32(read_u16(raw, p + 108));
                let mut scales = [0i8; 16];
                let a0 = read_u32(sc, 0);
                let a1 = read_u32(sc, 4);
                let a2 = read_u32(sc, 8);
                let km1 = 0x0303_0303u32;
                let km2 = 0x0F0F_0F0Fu32;
                let s0 = (a0 & km2) | ((a2 & km1) << 4);
                let s1 = (a1 & km2) | (((a2 >> 2) & km1) << 4);
                let s2 = ((a0 >> 4) & km2) | (((a2 >> 4) & km1) << 4);
                let s3 = ((a1 >> 4) & km2) | (((a2 >> 6) & km1) << 4);
                for i in 0..4 {
                    scales[i] = ((s0 >> (i * 8)) & 0xFF) as i8 - 32;
                    scales[4 + i] = ((s1 >> (i * 8)) & 0xFF) as i8 - 32;
                    scales[8 + i] = ((s2 >> (i * 8)) & 0xFF) as i8 - 32;
                    scales[12 + i] = ((s3 >> (i * 8)) & 0xFF) as i8 - 32;
                }
                let mut o = b * 256;
                let mut is = 0;
                let mut m = 1u8;
                for n in 0..2 {
                    let qbase = n * 32;
                    for shift in (0..8).step_by(2) {
                        let dl = d * scales[is] as f32;
                        is += 1;
                        for l in 0..16 {
                            let low = ((qs[qbase + l] >> shift) & 3) as i32;
                            let hi = if (hmask[l] & m) != 0 { 0 } else { 4 };
                            out[o] = dl * (low - hi) as f32;
                            o += 1;
                        }
                        let dl2 = d * scales[is] as f32;
                        is += 1;
                        for l in 0..16 {
                            let low = ((qs[qbase + 16 + l] >> shift) & 3) as i32;
                            let hi = if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                            out[o] = dl2 * (low - hi) as f32;
                            o += 1;
                        }
                        m <<= 1;
                    }
                }
            }
        }
        12 => {
            // Q4_K
            for b in 0..cols / 256 {
                let p = b * 144;
                let d = f16_to_f32(read_u16(raw, p));
                let dmin = f16_to_f32(read_u16(raw, p + 2));
                let sc = &raw[p + 4..p + 16];
                let qs = &raw[p + 16..p + 144];
                let mut o = b * 256;
                for j in 0..4 {
                    let (s0, m0) = q4k_scale_min(j * 2, sc);
                    let (s1, m1) = q4k_scale_min(j * 2 + 1, sc);
                    let d0 = d * s0 as f32;
                    let mn0 = dmin * m0 as f32;
                    let d1 = d * s1 as f32;
                    let mn1 = dmin * m1 as f32;
                    let qb = j * 32;
                    for l in 0..32 {
                        out[o + l] = d0 * (qs[qb + l] & 0xF) as f32 - mn0;
                        out[o + 32 + l] = d1 * (qs[qb + l] >> 4) as f32 - mn1;
                    }
                    o += 64;
                }
            }
        }
        13 => {
            // Q5_K
            for b in 0..cols / 256 {
                let p = b * 176;
                let d = f16_to_f32(read_u16(raw, p));
                let dmin = f16_to_f32(read_u16(raw, p + 2));
                let sc = &raw[p + 4..p + 16];
                let qh = &raw[p + 16..p + 48];
                let qs = &raw[p + 48..p + 176];
                let mut o = b * 256;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for j in 0..4 {
                    let (s0, m0) = q4k_scale_min(j * 2, sc);
                    let (s1, m1) = q4k_scale_min(j * 2 + 1, sc);
                    let d0 = d * s0 as f32;
                    let mn0 = dmin * m0 as f32;
                    let d1 = d * s1 as f32;
                    let mn1 = dmin * m1 as f32;
                    let qb = j * 32;
                    for l in 0..32 {
                        let q0 = (qs[qb + l] & 0xF) as i32 + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let q1 = (qs[qb + l] >> 4) as i32 + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        out[o + l] = d0 * q0 as f32 - mn0;
                        out[o + 32 + l] = d1 * q1 as f32 - mn1;
                    }
                    o += 64;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        14 => {
            // Q6_K
            for b in 0..cols / 256 {
                let p = b * 210;
                let ql = &raw[p..p + 128];
                let qh = &raw[p + 128..p + 192];
                let sc = &raw[p + 192..p + 208];
                let d = f16_to_f32(read_u16(raw, p + 208));
                let mut o = b * 256;
                for n in 0..2 {
                    let qlb = n * 64;
                    let qhb = n * 32;
                    let scb = n * 8;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[qlb + l] & 0xF) | (((qh[qhb + l] >> 0) & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[qlb + l + 32] & 0xF) | (((qh[qhb + l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[qlb + l] >> 4) | (((qh[qhb + l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[qlb + l + 32] >> 4) | (((qh[qhb + l] >> 6) & 3) << 4)) as i32 - 32;
                        out[o + l] = d * (sc[scb + is] as i8) as f32 * q1 as f32;
                        out[o + l + 32] = d * (sc[scb + is + 2] as i8) as f32 * q2 as f32;
                        out[o + l + 64] = d * (sc[scb + is + 4] as i8) as f32 * q3 as f32;
                        out[o + l + 96] = d * (sc[scb + is + 6] as i8) as f32 * q4 as f32;
                    }
                    o += 128;
                }
            }
        }
        20 => {
            // IQ4_NL
            for b in 0..cols / 32 {
                let p = b * 18;
                let d = f16_to_f32(read_u16(raw, p));
                for j in 0..16 {
                    let byte = raw[p + 2 + j];
                    out[b * 32 + j] = IQ4_NL_LUT[(byte & 0xF) as usize] as f32 * d;
                    out[b * 32 + 16 + j] = IQ4_NL_LUT[(byte >> 4) as usize] as f32 * d;
                }
            }
        }
        39 => {
            // MXFP4 (1 byte E8M0 scale + 16 bytes packed E2M1; matches ggml_e8m0_to_fp32_half)
            for b in 0..cols / 32 {
                let p = b * 17;
                let e = raw[p] as u32;
                let d = if e >= 2 {
                    f32::from_bits((e - 1) << 23)
                } else if e == 1 {
                    f32::from_bits(0x0040_0000)
                } else {
                    f32::from_bits(0x0020_0000)
                };
                for j in 0..16 {
                    let byte = raw[p + 1 + j];
                    out[b * 32 + j] = FP4_E2M1_X2[(byte & 0xF) as usize] as f32 * d;
                    out[b * 32 + 16 + j] = FP4_E2M1_X2[(byte >> 4) as usize] as f32 * d;
                }
            }
        }
        40 => {
            // NVFP4 (4 bytes UE4M3 scales + 32 bytes packed E2M1 for 64 elements; NaN sentinels 0x7F/0xFF -> 0)
            for b in 0..cols / 64 {
                let p = b * 36;
                for sub in 0..4 {
                    let sb = raw[p + sub];
                    let d = if sb == 0 || sb == 0x7F || sb == 0xFF {
                        0.0
                    } else {
                        let exp = ((sb >> 3) & 0xF) as i32;
                        let man = (sb & 0x7) as f32;
                        if exp == 0 {
                            (man / 8.0) * (1.0 / 64.0) * 0.5
                        } else {
                            let pow2 = f32::from_bits(((exp - 7 + 127) as u32) << 23);
                            (1.0 + man / 8.0) * pow2 * 0.5
                        }
                    };
                    let qb = p + 4 + sub * 8;
                    for j in 0..8 {
                        let byte = raw[qb + j];
                        out[b * 64 + sub * 16 + j] = FP4_E2M1_X2[(byte & 0xF) as usize] as f32 * d;
                        out[b * 64 + sub * 16 + 8 + j] = FP4_E2M1_X2[(byte >> 4) as usize] as f32 * d;
                    }
                }
            }
        }
        9 => {
            for b in 0..cols / 32 {
                let p = b * 36;
                let d = f16_to_f32(read_u16(raw, p));
                for j in 0..32 {
                    out[b * 32 + j] = (raw[p + 4 + j] as i8 as f32) * d;
                }
            }
        }
        15 => {
            for b in 0..cols / 256 {
                let p = b * 292;
                let d = read_f32(raw, p);
                for j in 0..256 {
                    out[b * 256 + j] = (raw[p + 4 + j] as i8 as f32) * d;
                }
            }
        }
        16 => {
            for b in 0..cols / 256 {
                let p = b * 66;
                let d = f16_to_f32(read_u16(raw, p));
                let mut yo = b * 256;
                for ib in 0..8 {
                    let qo = p + 2 + ib * 8;
                    let aux1 = read_u32(raw, qo + 4);
                    let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
                    for l in 0..4 {
                        let go = (raw[qo + l] as usize) * 8;
                        let sg = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                        for j in 0..8 {
                            out[yo] = db * (IQ2XXS_GRID[go + j] as f32) * if (sg & (1 << j)) != 0 { -1.0 } else { 1.0 };
                            yo += 1;
                        }
                    }
                }
            }
        }
        17 => {
            for b in 0..cols / 256 {
                let p = b * 74;
                let d = f16_to_f32(read_u16(raw, p));
                let mut yo = b * 256;
                for ib in 0..8 {
                    let sc = raw[p + 66 + ib];
                    let db0 = d * (0.5 + (sc & 15) as f32) * 0.25;
                    let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
                    let qo = p + 2 + ib * 8;
                    for l in 0..4 {
                        let qv = read_u16(raw, qo + l * 2) as usize;
                        let go = (qv & 511) * 8;
                        let sg = KSIGNS_IQ2XS[qv >> 9];
                        let dl = if l < 2 { db0 } else { db1 };
                        for j in 0..8 {
                            out[yo] = dl * (IQ2XS_GRID[go + j] as f32) * if (sg & (1 << j)) != 0 { -1.0 } else { 1.0 };
                            yo += 1;
                        }
                    }
                }
            }
        }
        18 => {
            for b in 0..cols / 256 {
                let p = b * 98;
                let d = f16_to_f32(read_u16(raw, p));
                let mut yo = b * 256;
                for ib in 0..8 {
                    let aux = read_u32(raw, p + 66 + ib * 4);
                    let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                    let qo = p + 2 + ib * 8;
                    for l in 0..4 {
                        let sg = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                        let g1 = (raw[qo + l * 2] as usize) * 4;
                        let g2 = (raw[qo + l * 2 + 1] as usize) * 4;
                        for j in 0..4 {
                            out[yo] = db * (IQ3XXS_GRID[g1 + j] as f32) * if (sg & (1 << j)) != 0 { -1.0 } else { 1.0 };
                            yo += 1;
                        }
                        for j in 0..4 {
                            out[yo] = db * (IQ3XXS_GRID[g2 + j] as f32) * if (sg & (1 << (j + 4))) != 0 { -1.0 } else { 1.0 };
                            yo += 1;
                        }
                    }
                }
            }
        }
        19 => {
            for b in 0..cols / 256 {
                let p = b * 50;
                let d = f16_to_f32(read_u16(raw, p));
                let mut yo = b * 256;
                for ib in 0..8 {
                    let qh = read_u16(raw, p + 34 + ib * 2) as usize;
                    let dl = d * ((2 * ((qh >> 12) & 7) + 1) as f32);
                    let delta = if (qh & 0x8000) != 0 { -0.125f32 } else { 0.125f32 };
                    for l in 0..4 {
                        let gi = (raw[p + 2 + ib * 4 + l] as usize) | (((qh >> (3 * l)) & 7) << 8);
                        let w = read_u16(&IQ1S_PACKED, gi * 2);
                        for j in 0..8 {
                            let tr = (((w >> (j * 2)) & 3) as i32 - 1) as f32;
                            out[yo] = dl * (tr + delta);
                            yo += 1;
                        }
                    }
                }
            }
        }
        21 => {
            for b in 0..cols / 256 {
                let p = b * 110;
                let d = f16_to_f32(read_u16(raw, p));
                let mut yo = b * 256;
                for ib in 0..8 {
                    let sc_b = raw[p + 106 + (ib >> 1)];
                    let sc_nib = if (ib & 1) == 0 { sc_b & 15 } else { sc_b >> 4 };
                    let dl = d * ((1 + 2 * sc_nib) as f32);
                    let qh = raw[p + 66 + ib] as usize;
                    let qo = p + 2 + ib * 8;
                    let sg_o = p + 74 + ib * 4;
                    for l in 0..4 {
                        let g1 = ((raw[qo + l * 2] as usize) | ((qh << (8 - 2 * l)) & 256)) * 4;
                        let g2 = ((raw[qo + l * 2 + 1] as usize) | ((qh << (7 - 2 * l)) & 256)) * 4;
                        let sg = raw[sg_o + l];
                        for j in 0..4 {
                            out[yo] = dl * (IQ3S_GRID[g1 + j] as f32) * if (sg & (1 << j)) != 0 { -1.0 } else { 1.0 };
                            yo += 1;
                        }
                        for j in 0..4 {
                            out[yo] = dl * (IQ3S_GRID[g2 + j] as f32) * if (sg & (1 << (j + 4))) != 0 { -1.0 } else { 1.0 };
                            yo += 1;
                        }
                    }
                }
            }
        }
        22 => {
            for b in 0..cols / 256 {
                let p = b * 82;
                let d = f16_to_f32(read_u16(raw, p));
                let mut yo = b * 256;
                for ib in 0..8 {
                    let sc = raw[p + 74 + ib];
                    let db0 = d * (0.5 + (sc & 15) as f32) * 0.25;
                    let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
                    let qh = raw[p + 66 + ib] as usize;
                    let qo = p + 2 + ib * 4;
                    let sg_o = p + 34 + ib * 4;
                    for l in 0..4 {
                        let go = ((raw[qo + l] as usize) | ((qh << (8 - 2 * l)) & 0x300)) * 8;
                        let sg = raw[sg_o + l];
                        let dl = if l < 2 { db0 } else { db1 };
                        for j in 0..8 {
                            out[yo] = dl * (IQ2S_GRID[go + j] as f32) * if (sg & (1 << j)) != 0 { -1.0 } else { 1.0 };
                            yo += 1;
                        }
                    }
                }
            }
        }
        23 => {
            for b in 0..cols / 256 {
                let p = b * 136;
                let d = f16_to_f32(read_u16(raw, p));
                let sh = read_u16(raw, p + 2) as usize;
                for ib in 0..8 {
                    let ls = (((raw[p + 4 + (ib >> 1)] as usize) >> (4 * (ib & 1))) & 15)
                        | (((sh >> (2 * ib)) & 3) << 4);
                    let dl = d * ((ls as i32 - 32) as f32);
                    let qo = p + 8 + ib * 16;
                    let yo = b * 256 + ib * 32;
                    for j in 0..16 {
                        let v = raw[qo + j];
                        out[yo + j] = dl * (IQ4_NL_LUT[(v & 15) as usize] as f32);
                        out[yo + 16 + j] = dl * (IQ4_NL_LUT[(v >> 4) as usize] as f32);
                    }
                }
            }
        }
        29 => {
            for b in 0..cols / 256 {
                let p = b * 56;
                let sc0 = read_u16(raw, p + 48);
                let sc1 = read_u16(raw, p + 50);
                let sc2 = read_u16(raw, p + 52);
                let sc3 = read_u16(raw, p + 54);
                let dh = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
                let d = f16_to_f32(dh);
                let scs = [sc0, sc1, sc2, sc3];
                let mut yo = b * 256;
                for ib in 0..8 {
                    let scv = scs[ib >> 1];
                    let sh = 6 * (ib & 1);
                    let dl1 = d * ((2 * ((scv >> sh) & 7) + 1) as f32);
                    let dl2 = d * ((2 * ((scv >> (sh + 3)) & 7) + 1) as f32);
                    let q0 = p + ib * 4;
                    let qh0 = raw[p + 32 + ib * 2] as usize;
                    let qh1 = raw[p + 33 + ib * 2] as usize;
                    let idxs = [
                        (raw[q0] as usize) | ((qh0 << 8) & 0x700),
                        (raw[q0 + 1] as usize) | ((qh0 << 4) & 0x700),
                        (raw[q0 + 2] as usize) | ((qh1 << 8) & 0x700),
                        (raw[q0 + 3] as usize) | ((qh1 << 4) & 0x700),
                    ];
                    let deltas = [
                        if (qh0 & 0x08) != 0 { -0.125f32 } else { 0.125f32 },
                        if (qh0 & 0x80) != 0 { -0.125f32 } else { 0.125f32 },
                        if (qh1 & 0x08) != 0 { -0.125f32 } else { 0.125f32 },
                        if (qh1 & 0x80) != 0 { -0.125f32 } else { 0.125f32 },
                    ];
                    for l in 0..4 {
                        let dl = if l < 2 { dl1 } else { dl2 };
                        let w = read_u16(&IQ1S_PACKED, idxs[l] * 2);
                        for j in 0..8 {
                            let tr = (((w >> (j * 2)) & 3) as i32 - 1) as f32;
                            out[yo] = dl * (tr + deltas[l]);
                            yo += 1;
                        }
                    }
                }
            }
        }
        34 => {
            const P3: [usize; 5] = [1, 3, 9, 27, 81];
            let trit = |byte: u8, n: usize| -> f32 {
                (((((byte as usize * P3[n]) & 255) * 3) >> 8) as i8 - 1) as f32
            };
            for b in 0..cols / 256 {
                let p = b * 54;
                let d = f16_to_f32(read_u16(raw, p + 52));
                let mut yo = b * 256;
                for tr in 0..5 {
                    for m in 0..32 {
                        out[yo] = trit(raw[p + m], tr) * d;
                        yo += 1;
                    }
                }
                for tr in 0..5 {
                    for m in 0..16 {
                        out[yo] = trit(raw[p + 32 + m], tr) * d;
                        yo += 1;
                    }
                }
                for tr in 0..4 {
                    for m in 0..4 {
                        out[yo] = trit(raw[p + 48 + m], tr) * d;
                        yo += 1;
                    }
                }
            }
        }
        35 => {
            for b in 0..cols / 256 {
                let p = b * 66;
                let d = f16_to_f32(read_u16(raw, p + 64));
                let mut yo = b * 256;
                for g in [0usize, 32] {
                    for sh in [0u8, 2, 4, 6] {
                        for m in 0..32 {
                            out[yo] = ((((raw[p + g + m] >> sh) & 3) as i32 - 1) as f32) * d;
                            yo += 1;
                        }
                    }
                }
            }
        }
        143 => {
            // PTQ1_0 (128 ternary elements in 28 bytes: Base-3 5 trits/byte + F16 scale at +26)
            const P3: [usize; 5] = [1, 3, 9, 27, 81];
            let trit = |byte: u8, n: usize| -> f32 {
                (((((byte as usize * P3[n]) & 255) * 3) >> 8) as i8 - 1) as f32
            };
            for b in 0..cols / 128 {
                let p = b * 28;
                let xo = b * 128;
                let sc = f16_to_f32(read_u16(raw, p + 26));
                for m in 0..16 {
                    let byte = raw[p + m];
                    for n in 0..5 {
                        out[xo + m + n * 16] = trit(byte, n) * sc;
                    }
                }
                let xo2 = xo + 80;
                for m in 0..8 {
                    let byte = raw[p + 16 + m];
                    for n in 0..5 {
                        out[xo2 + m + n * 8] = trit(byte, n) * sc;
                    }
                }
                let xo3 = xo + 120;
                let b0 = raw[p + 24];
                let b1 = raw[p + 25];
                for n in 0..4 {
                    out[xo3 + n * 2] = trit(b0, n) * sc;
                    out[xo3 + n * 2 + 1] = trit(b1, n) * sc;
                }
            }
        }
        41 => {
            // Q1_0 (128 elements in 18 bytes: f16 d + 16 bytes bit-packed signs)
            for b in 0..cols / 128 {
                let p = b * 18;
                let d = f16_to_f32(read_u16(raw, p));
                let base = b * 128;
                for j in 0..16 {
                    let byte = raw[p + 2 + j];
                    for bit in 0..8 {
                        out[base + j * 8 + bit] = if ((byte >> bit) & 1) != 0 { d } else { -d };
                    }
                }
            }
        }
        42 => {
            // Q2_0 (64 elements in 18 bytes: f16 d + 16 bytes 2-bit quants in {-1, 0, 1, 2})
            for b in 0..cols / 64 {
                let p = b * 18;
                let d = f16_to_f32(read_u16(raw, p));
                let mut yo = b * 64;
                for j in 0..16 {
                    let v = raw[p + 2 + j];
                    for k in 0..4 {
                        out[yo] = ((((v >> (2 * k)) & 3) as i32 - 1) as f32) * d;
                        yo += 1;
                    }
                }
            }
        }
        43 => {
            // F8_E4M3 (OCP E4M3fn, 1 byte/element, NaN -> 0.0)
            for i in 0..cols {
                out[i] = F8_E4M3_LUT[raw[i] as usize];
            }
        }
        44 => {
            // FQ4_G256 (256 elements in 132 bytes: f16 d, f16 o, qs[128] consecutive even/odd nibbles)
            for b in 0..cols / 256 {
                let p = b * 132;
                let d = f16_to_f32(read_u16(raw, p));
                let base = b * 256;
                if d == 0.0 {
                    for v in &mut out[base..base + 256] {
                        *v = 0.0;
                    }
                    continue;
                }
                let o = f16_to_f32(read_u16(raw, p + 2));
                for j in 0..128 {
                    let byte = raw[p + 4 + j];
                    out[base + j * 2] = ((byte & 0x0F) as f32 + o) * d;
                    out[base + j * 2 + 1] = ((byte >> 4) as f32 + o) * d;
                }
            }
        }
        _ => {
            for v in out.iter_mut().take(cols) {
                *v = 0.0;
            }
        }
    }
}

#[inline(always)]
fn q4k_scale_min(j: usize, sc: &[u8]) -> (u8, u8) {
    if j < 4 {
        (sc[j] & 63, sc[j + 4] & 63)
    } else {
        (
            (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4),
            (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
        )
    }
}

// ── Bare-Metal AVX2+FMA+F16C Hot Dot-Product Microkernels ──

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn hsum256_ps(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s);
    let s2 = _mm_add_ps(s, shuf);
    let shuf2 = _mm_movehl_ps(shuf, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, shuf2))
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f8_e4m3_avx2(raw: &[u8], x: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let n = x.len();
    let lut = F8_E4M3_LUT.as_ptr();
    let wp = raw.as_ptr();
    let xp = x.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        unsafe {
            let w0 = _mm256_setr_ps(
                *lut.add(*wp.add(i) as usize),
                *lut.add(*wp.add(i + 1) as usize),
                *lut.add(*wp.add(i + 2) as usize),
                *lut.add(*wp.add(i + 3) as usize),
                *lut.add(*wp.add(i + 4) as usize),
                *lut.add(*wp.add(i + 5) as usize),
                *lut.add(*wp.add(i + 6) as usize),
                *lut.add(*wp.add(i + 7) as usize),
            );
            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), acc0);
            let w1 = _mm256_setr_ps(
                *lut.add(*wp.add(i + 8) as usize),
                *lut.add(*wp.add(i + 9) as usize),
                *lut.add(*wp.add(i + 10) as usize),
                *lut.add(*wp.add(i + 11) as usize),
                *lut.add(*wp.add(i + 12) as usize),
                *lut.add(*wp.add(i + 13) as usize),
                *lut.add(*wp.add(i + 14) as usize),
                *lut.add(*wp.add(i + 15) as usize),
            );
            acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(i + 8)), acc1);
        }
        i += 16;
    }
    let mut sum = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while i < n {
        sum += F8_E4M3_LUT[raw[i] as usize] * x[i];
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q1_0_q8_0_avx2(raw: &[u8], act: &[ActQ8_0]) -> f32 {
    use core::arch::x86_64::*;
    let shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bitmask = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
    let ones8 = _mm256_set1_epi8(1);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    let nb128 = act.len() / 4;
    for b in 0..nb128 {
        let p = b * 18;
        let d = f16_to_f32(read_u16(raw, p));
        if d == 0.0 {
            continue;
        }
        for s in 0..4usize {
            let ab = &act[b * 4 + s];
            if ab.d == 0.0 {
                continue;
            }
            let sc = d * ab.d;
            let bits32 = read_u32(raw, p + 2 + s * 4);
            unsafe {
                let rep = _mm256_shuffle_epi8(_mm256_set1_epi32(bits32 as i32), shuf);
                let eq = _mm256_cmpeq_epi8(_mm256_and_si256(rep, bitmask), bitmask);
                // eq is 0xFF when bit=1, 0x00 when bit=0 => sgn is -1 (bit=1) or +1 (bit=0)
                let sgn = _mm256_or_si256(eq, ones8);
                let x_i8 = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
                let neg_signed_x = _mm256_sign_epi8(x_i8, sgn);
                let prod16 = _mm256_maddubs_epi16(ones8, neg_signed_x);
                let prod32 = _mm256_madd_epi16(prod16, ones16);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(-sc), _mm256_cvtepi32_ps(prod32), acc);
            }
        }
    }
    unsafe { hsum256_ps(acc) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q2_0_q8_0_avx2(raw: &[u8], act: &[ActQ8_0]) -> f32 {
    use core::arch::x86_64::*;
    let m03_128 = _mm_set1_epi8(0x03);
    let ones8 = _mm256_set1_epi8(1);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    let nb64 = act.len() / 2;
    for b in 0..nb64 {
        let p = b * 18;
        let d = f16_to_f32(read_u16(raw, p));
        if d == 0.0 {
            continue;
        }
        for s in 0..2usize {
            let ab = &act[b * 2 + s];
            if ab.d == 0.0 {
                continue;
            }
            let sc = d * ab.d;
            unsafe {
                let v64 = _mm_loadl_epi64(raw.as_ptr().add(p + 2 + s * 8) as *const __m128i);
                let s0 = _mm_and_si128(v64, m03_128);
                let s1 = _mm_and_si128(_mm_srli_epi16(v64, 2), m03_128);
                let s2 = _mm_and_si128(_mm_srli_epi16(v64, 4), m03_128);
                let s3 = _mm_and_si128(_mm_srli_epi16(v64, 6), m03_128);
                let p01 = _mm_unpacklo_epi8(s0, s1);
                let p23 = _mm_unpacklo_epi8(s2, s3);
                let uq = _mm256_set_m128i(_mm_unpackhi_epi16(p01, p23), _mm_unpacklo_epi16(p01, p23));
                let w_i8 = _mm256_sub_epi8(uq, ones8);
                let x_i8 = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
                let abs_w = _mm256_sign_epi8(w_i8, w_i8);
                let sgn_x = _mm256_sign_epi8(x_i8, w_i8);
                let prod16 = _mm256_maddubs_epi16(abs_w, sgn_x);
                let prod32 = _mm256_madd_epi16(prod16, ones16);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(prod32), acc);
            }
        }
    }
    unsafe { hsum256_ps(acc) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_fq4_g256_q8_k_avx2(raw: &[u8], act: &[ActQ8K]) -> f32 {
    use core::arch::x86_64::*;
    let mask0f_128 = _mm_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);
    let mut sum_v = _mm256_setzero_ps();
    let mut off_total = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let p = b * 132;
        let d = f16_to_f32(read_u16(raw, p));
        if d == 0.0 {
            continue;
        }
        let o = f16_to_f32(read_u16(raw, p + 2));
        let mut acc_i32 = _mm256_setzero_si256();
        let mut sum_bsums = 0i32;
        for g in 0..16 {
            sum_bsums += ab.bsums[g] as i32;
        }
        unsafe {
            let qsp = raw.as_ptr().add(p + 4);
            let xqp = ab.qs.as_ptr();
            for k in 0..8usize {
                let raw128 = _mm_loadu_si128(qsp.add(k * 16) as *const __m128i);
                let lo = _mm_and_si128(raw128, mask0f_128);
                let hi = _mm_and_si128(_mm_srli_epi16(raw128, 4), mask0f_128);
                let uq = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
                let qx = _mm256_loadu_si256(xqp.add(k * 32) as *const __m256i);
                acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(_mm256_maddubs_epi16(uq, qx), ones16));
            }
        }
        let sc = d * ab.d;
        if sc != 0.0 {
            sum_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_i32), _mm256_set1_ps(sc), sum_v);
            off_total += (sc * o) * (sum_bsums as f32);
        }
    }
    unsafe { hsum256_ps(sum_v) + off_total }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_fq4_g256_q8_k_2row_avx2(r0: &[u8], r1: &[u8], act: &[ActQ8K]) -> (f32, f32) {
    use core::arch::x86_64::*;
    let mask0f_128 = _mm_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut off0 = 0.0f32;
    let mut off1 = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let p = b * 132;
        let d0 = f16_to_f32(read_u16(r0, p));
        let o0 = f16_to_f32(read_u16(r0, p + 2));
        let d1 = f16_to_f32(read_u16(r1, p));
        let o1 = f16_to_f32(read_u16(r1, p + 2));
        if d0 == 0.0 && d1 == 0.0 {
            continue;
        }
        let mut sum_bsums = 0i32;
        for g in 0..16 {
            sum_bsums += ab.bsums[g] as i32;
        }
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        unsafe {
            let qsp0 = r0.as_ptr().add(p + 4);
            let qsp1 = r1.as_ptr().add(p + 4);
            let xqp = ab.qs.as_ptr();
            for k in 0..8usize {
                let qx = _mm256_loadu_si256(xqp.add(k * 32) as *const __m256i);

                let raw0 = _mm_loadu_si128(qsp0.add(k * 16) as *const __m128i);
                let lo0 = _mm_and_si128(raw0, mask0f_128);
                let hi0 = _mm_and_si128(_mm_srli_epi16(raw0, 4), mask0f_128);
                let uq0 = _mm256_set_m128i(_mm_unpackhi_epi8(lo0, hi0), _mm_unpacklo_epi8(lo0, hi0));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(uq0, qx), ones16));

                let raw1 = _mm_loadu_si128(qsp1.add(k * 16) as *const __m128i);
                let lo1 = _mm_and_si128(raw1, mask0f_128);
                let hi1 = _mm_and_si128(_mm_srli_epi16(raw1, 4), mask0f_128);
                let uq1 = _mm256_set_m128i(_mm_unpackhi_epi8(lo1, hi1), _mm_unpacklo_epi8(lo1, hi1));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(uq1, qx), ones16));
            }
        }
        let sc0 = d0 * ab.d;
        let sc1 = d1 * ab.d;
        if sc0 != 0.0 {
            sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_set1_ps(sc0), sum0);
            off0 += (sc0 * o0) * (sum_bsums as f32);
        }
        if sc1 != 0.0 {
            sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_set1_ps(sc1), sum1);
            off1 += (sc1 * o1) * (sum_bsums as f32);
        }
    }
    unsafe { (hsum256_ps(sum0) + off0, hsum256_ps(sum1) + off1) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(raw: &[u8], x: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let n = x.len();
    let wp = raw.as_ptr() as *const f32;
    let xp = x.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        unsafe {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(xp.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(i + 8)), _mm256_loadu_ps(xp.add(i + 8)), acc1);
        }
        i += 16;
    }
    let mut sum = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while i < n {
        sum += read_f32(raw, i * 4) * x[i];
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_f16_avx2(raw: &[u8], x: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let n = x.len();
    let wp = raw.as_ptr();
    let xp = x.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        unsafe {
            let h0 = _mm_loadu_si128(wp.add(i * 2) as *const __m128i);
            let h1 = _mm_loadu_si128(wp.add((i + 8) * 2) as *const __m128i);
            acc0 = _mm256_fmadd_ps(_mm256_cvtph_ps(h0), _mm256_loadu_ps(xp.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtph_ps(h1), _mm256_loadu_ps(xp.add(i + 8)), acc1);
        }
        i += 16;
    }
    let mut sum = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while i < n {
        sum += f16_to_f32(read_u16(raw, i * 2)) * x[i];
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_bf16_avx2(raw: &[u8], x: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let n = x.len();
    let wp = raw.as_ptr();
    let xp = x.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        unsafe {
            let b16 = _mm_loadu_si128(wp.add(i * 2) as *const __m128i);
            let u32v = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16);
            acc = _mm256_fmadd_ps(_mm256_castsi256_ps(u32v), _mm256_loadu_ps(xp.add(i)), acc);
        }
        i += 8;
    }
    let mut sum = unsafe { hsum256_ps(acc) };
    while i < n {
        sum += bf16_to_f32(read_u16(raw, i * 2)) * x[i];
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_0_q8_0_avx2(raw: &[u8], act: &[ActQ8_0]) -> f32 {
    use core::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let eight = _mm256_set1_epi8(8);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let p = b * 18;
        let d = f16_to_f32(read_u16(raw, p)) * ab.d;
        if d == 0.0 {
            continue;
        }
        unsafe {
            let q128 = _mm_loadu_si128(raw.as_ptr().add(p + 2) as *const __m128i);
            let q256 = _mm256_set_m128i(_mm_srli_epi16(q128, 4), q128);
            let w_i8 = _mm256_sub_epi8(_mm256_and_si256(q256, mask_lo), eight);
            let x_i8 = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
            let abs_w = _mm256_sign_epi8(w_i8, w_i8);
            let sgn_x = _mm256_sign_epi8(x_i8, w_i8);
            let prod16 = _mm256_maddubs_epi16(abs_w, sgn_x);
            let prod32 = _mm256_madd_epi16(prod16, ones16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(prod32), acc);
        }
    }
    unsafe { hsum256_ps(acc) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q8_0_q8_0_avx2(raw: &[u8], act: &[ActQ8_0]) -> f32 {
    use core::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let p = b * 34;
        let d = f16_to_f32(read_u16(raw, p)) * ab.d;
        if d == 0.0 {
            continue;
        }
        unsafe {
            let w_i8 = _mm256_loadu_si256(raw.as_ptr().add(p + 2) as *const __m256i);
            let x_i8 = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
            let abs_w = _mm256_sign_epi8(w_i8, w_i8);
            let sgn_x = _mm256_sign_epi8(x_i8, w_i8);
            let prod16 = _mm256_maddubs_epi16(abs_w, sgn_x);
            let prod32 = _mm256_madd_epi16(prod16, ones16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(prod32), acc);
        }
    }
    unsafe { hsum256_ps(acc) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_k_q8_k_avx2(raw: &[u8], act: &[ActQ8K]) -> f32 {
    use core::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mut total = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let p = b * 144;
        let d = f16_to_f32(read_u16(raw, p)) * ab.d;
        let dmin = f16_to_f32(read_u16(raw, p + 2)) * ab.d;
        let sc = &raw[p + 4..p + 16];
        let qs = &raw[p + 16..p + 144];
        let mut min_sum = 0i32;
        let mut dot_acc = _mm256_setzero_si256();
        for j in 0..4 {
            let (s0, m0) = q4k_scale_min(j * 2, sc);
            let (s1, m1) = q4k_scale_min(j * 2 + 1, sc);
            min_sum += (m0 as i32) * (ab.bsums[j * 4] as i32 + ab.bsums[j * 4 + 1] as i32)
                + (m1 as i32) * (ab.bsums[j * 4 + 2] as i32 + ab.bsums[j * 4 + 3] as i32);
            unsafe {
                let q = _mm256_loadu_si256(qs.as_ptr().add(j * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(q, mask_lo);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask_lo);
                let x_lo = _mm256_loadu_si256(ab.qs.as_ptr().add(j * 64) as *const __m256i);
                let x_hi = _mm256_loadu_si256(ab.qs.as_ptr().add(j * 64 + 32) as *const __m256i);
                let p0 = _mm256_maddubs_epi16(q_lo, x_lo);
                let p1 = _mm256_maddubs_epi16(q_hi, x_hi);
                dot_acc = _mm256_add_epi32(dot_acc, _mm256_madd_epi16(p0, _mm256_set1_epi16(s0 as i16)));
                dot_acc = _mm256_add_epi32(dot_acc, _mm256_madd_epi16(p1, _mm256_set1_epi16(s1 as i16)));
            }
        }
        let mut lanes = [0i32; 8];
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, dot_acc) };
        let sumi: i32 = lanes.iter().sum();
        total += d * (sumi as f32) - dmin * (min_sum as f32);
    }
    total
}

/// 2-row register-blocked AVX2+FMA F32 dot product (halves activation L1 reads).
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_2row_avx2(r0: &[u8], r1: &[u8], x: &[f32]) -> (f32, f32) {
    use core::arch::x86_64::*;
    let n = x.len();
    let w0 = r0.as_ptr() as *const f32;
    let w1 = r1.as_ptr() as *const f32;
    let xp = x.as_ptr();
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        unsafe {
            let xv = _mm256_loadu_ps(xp.add(i));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0.add(i)), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1.add(i)), xv, a1);
        }
        i += 8;
    }
    let mut s0 = unsafe { hsum256_ps(a0) };
    let mut s1 = unsafe { hsum256_ps(a1) };
    while i < n {
        let xv = x[i];
        s0 += read_f32(r0, i * 4) * xv;
        s1 += read_f32(r1, i * 4) * xv;
        i += 1;
    }
    (s0, s1)
}

/// 2-row register-blocked AVX2+FMA Q4_0 x Q8_0 dot product.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_0_q8_0_2row_avx2(r0: &[u8], r1: &[u8], act: &[ActQ8_0]) -> (f32, f32) {
    use core::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let eight = _mm256_set1_epi8(8);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let p = b * 18;
        let d0 = f16_to_f32(read_u16(r0, p)) * ab.d;
        let d1 = f16_to_f32(read_u16(r1, p)) * ab.d;
        unsafe {
            let x_i8 = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
            let q0 = _mm_loadu_si128(r0.as_ptr().add(p + 2) as *const __m128i);
            let w0 = _mm256_sub_epi8(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), mask_lo), eight);
            let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(x_i8, w0)), ones16);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(p0), acc0);

            let q1 = _mm_loadu_si128(r1.as_ptr().add(p + 2) as *const __m128i);
            let w1 = _mm256_sub_epi8(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q1, 4), q1), mask_lo), eight);
            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w1, w1), _mm256_sign_epi8(x_i8, w1)), ones16);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(p1), acc1);
        }
    }
    unsafe { (hsum256_ps(acc0), hsum256_ps(acc1)) }
}

/// 2-row register-blocked AVX2+FMA Q8_0 x Q8_0 dot product.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q8_0_q8_0_2row_avx2(r0: &[u8], r1: &[u8], act: &[ActQ8_0]) -> (f32, f32) {
    use core::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let p = b * 34;
        let d0 = f16_to_f32(read_u16(r0, p)) * ab.d;
        let d1 = f16_to_f32(read_u16(r1, p)) * ab.d;
        unsafe {
            let x_i8 = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
            let w0 = _mm256_loadu_si256(r0.as_ptr().add(p + 2) as *const __m256i);
            let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(x_i8, w0)), ones16);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(p0), acc0);

            let w1 = _mm256_loadu_si256(r1.as_ptr().add(p + 2) as *const __m256i);
            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w1, w1), _mm256_sign_epi8(x_i8, w1)), ones16);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(p1), acc1);
        }
    }
    unsafe { (hsum256_ps(acc0), hsum256_ps(acc1)) }
}

/// 2-row register-blocked AVX2+FMA Q4_K x Q8_K dot product.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_k_q8_k_2row_avx2(r0: &[u8], r1: &[u8], act: &[ActQ8K]) -> (f32, f32) {
    use core::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mut tot0 = 0.0f32;
    let mut tot1 = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let p = b * 144;
        let d0 = f16_to_f32(read_u16(r0, p)) * ab.d;
        let dm0 = f16_to_f32(read_u16(r0, p + 2)) * ab.d;
        let sc0 = &r0[p + 4..p + 16];
        let qs0 = &r0[p + 16..p + 144];
        let d1 = f16_to_f32(read_u16(r1, p)) * ab.d;
        let dm1 = f16_to_f32(read_u16(r1, p + 2)) * ab.d;
        let sc1 = &r1[p + 4..p + 16];
        let qs1 = &r1[p + 16..p + 144];
        let mut min0 = 0i32;
        let mut min1 = 0i32;
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        for j in 0..4 {
            let bsum_lo = ab.bsums[j * 4] as i32 + ab.bsums[j * 4 + 1] as i32;
            let bsum_hi = ab.bsums[j * 4 + 2] as i32 + ab.bsums[j * 4 + 3] as i32;
            let (s0a, m0a) = q4k_scale_min(j * 2, sc0);
            let (s0b, m0b) = q4k_scale_min(j * 2 + 1, sc0);
            min0 += (m0a as i32) * bsum_lo + (m0b as i32) * bsum_hi;
            let (s1a, m1a) = q4k_scale_min(j * 2, sc1);
            let (s1b, m1b) = q4k_scale_min(j * 2 + 1, sc1);
            min1 += (m1a as i32) * bsum_lo + (m1b as i32) * bsum_hi;
            unsafe {
                let x_lo = _mm256_loadu_si256(ab.qs.as_ptr().add(j * 64) as *const __m256i);
                let x_hi = _mm256_loadu_si256(ab.qs.as_ptr().add(j * 64 + 32) as *const __m256i);

                let q0 = _mm256_loadu_si256(qs0.as_ptr().add(j * 32) as *const __m256i);
                let p0a = _mm256_maddubs_epi16(_mm256_and_si256(q0, mask_lo), x_lo);
                let p0b = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q0, 4), mask_lo), x_hi);
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0a, _mm256_set1_epi16(s0a as i16)));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0b, _mm256_set1_epi16(s0b as i16)));

                let q1 = _mm256_loadu_si256(qs1.as_ptr().add(j * 32) as *const __m256i);
                let p1a = _mm256_maddubs_epi16(_mm256_and_si256(q1, mask_lo), x_lo);
                let p1b = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q1, 4), mask_lo), x_hi);
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1a, _mm256_set1_epi16(s1a as i16)));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1b, _mm256_set1_epi16(s1b as i16)));
            }
        }
        let mut l0 = [0i32; 8];
        let mut l1 = [0i32; 8];
        unsafe {
            _mm256_storeu_si256(l0.as_mut_ptr() as *mut __m256i, acc0);
            _mm256_storeu_si256(l1.as_mut_ptr() as *mut __m256i, acc1);
        }
        tot0 += d0 * (l0.iter().sum::<i32>() as f32) - dm0 * (min0 as f32);
        tot1 += d1 * (l1.iter().sum::<i32>() as f32) - dm1 * (min1 as f32);
    }
    (tot0, tot1)
}

/// Dedicated AVX2+FMA Q5_K x Q8_K integer dot product (unlocks Q5_K_M / Q4_K_M hot layers!).
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q5_k_q8_k_avx2(raw: &[u8], act: &[ActQ8K]) -> f32 {
    use core::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let bit4 = _mm256_set1_epi8(16);
    let mut total = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let p = b * 176;
        let d = f16_to_f32(read_u16(raw, p)) * ab.d;
        let dmin = f16_to_f32(read_u16(raw, p + 2)) * ab.d;
        let sc = &raw[p + 4..p + 16];
        let qh = &raw[p + 16..p + 48];
        let qs = &raw[p + 48..p + 176];
        let mut min_sum = 0i32;
        let mut dot_acc = _mm256_setzero_si256();
        let qh_v = unsafe { _mm256_loadu_si256(qh.as_ptr() as *const __m256i) };
        for j in 0..4 {
            let (s0, m0) = q4k_scale_min(j * 2, sc);
            let (s1, m1) = q4k_scale_min(j * 2 + 1, sc);
            min_sum += (m0 as i32) * (ab.bsums[j * 4] as i32 + ab.bsums[j * 4 + 1] as i32)
                + (m1 as i32) * (ab.bsums[j * 4 + 2] as i32 + ab.bsums[j * 4 + 3] as i32);
            let u1 = (1u8 << (j * 2)) as i8;
            let u2 = (2u8 << (j * 2)) as i8;
            unsafe {
                let q = _mm256_loadu_si256(qs.as_ptr().add(j * 32) as *const __m256i);
                let h0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, _mm256_set1_epi8(u1)), _mm256_set1_epi8(u1)), bit4);
                let h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, _mm256_set1_epi8(u2)), _mm256_set1_epi8(u2)), bit4);
                let q_lo = _mm256_or_si256(_mm256_and_si256(q, mask_lo), h0);
                let q_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), mask_lo), h1);
                let x_lo = _mm256_loadu_si256(ab.qs.as_ptr().add(j * 64) as *const __m256i);
                let x_hi = _mm256_loadu_si256(ab.qs.as_ptr().add(j * 64 + 32) as *const __m256i);
                let p0 = _mm256_maddubs_epi16(q_lo, x_lo);
                let p1 = _mm256_maddubs_epi16(q_hi, x_hi);
                dot_acc = _mm256_add_epi32(dot_acc, _mm256_madd_epi16(p0, _mm256_set1_epi16(s0 as i16)));
                dot_acc = _mm256_add_epi32(dot_acc, _mm256_madd_epi16(p1, _mm256_set1_epi16(s1 as i16)));
            }
        }
        let mut lanes = [0i32; 8];
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, dot_acc) };
        total += d * (lanes.iter().sum::<i32>() as f32) - dmin * (min_sum as f32);
    }
    total
}

/// Dedicated AVX2+FMA Q6_K x Q8_K integer dot product (6x-10x faster Q6_K LM-Heads on bare metal!).
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q6_k_q8_k_avx2(raw: &[u8], act: &[ActQ8K]) -> f32 {
    use core::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_hi2 = _mm256_set1_epi8(0x30);
    let m32 = _mm256_set1_epi8(32);
    let mut total = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let p = b * 210;
        let ql = &raw[p..p + 128];
        let qh = &raw[p + 128..p + 192];
        let sc = &raw[p + 192..p + 208];
        let d = f16_to_f32(read_u16(raw, p + 208)) * ab.d;
        let mut dot_acc = _mm256_setzero_si256();
        for n in 0..2 {
            let qlb = n * 64;
            let qhb = n * 32;
            let scb = n * 8;
            let xb = n * 128;
            unsafe {
                let ql0 = _mm256_loadu_si256(ql.as_ptr().add(qlb) as *const __m256i);
                let ql1 = _mm256_loadu_si256(ql.as_ptr().add(qlb + 32) as *const __m256i);
                let qhv = _mm256_loadu_si256(qh.as_ptr().add(qhb) as *const __m256i);

                let q1 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql0, mask_lo), _mm256_and_si256(_mm256_slli_epi16(qhv, 4), mask_hi2)), m32);
                let q2 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql1, mask_lo), _mm256_and_si256(_mm256_slli_epi16(qhv, 2), mask_hi2)), m32);
                let q3 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo), _mm256_and_si256(qhv, mask_hi2)), m32);
                let q4 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_lo), _mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_hi2)), m32);

                let qs_arr = [q1, q2, q3, q4];
                for k in 0..4 {
                    let xv = _mm256_loadu_si256(ab.qs.as_ptr().add(xb + k * 32) as *const __m256i);
                    let wv = qs_arr[k];
                    let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(xv, wv));
                    let s_lo = (sc[scb + k * 2] as i8) as i16;
                    let s_hi = (sc[scb + k * 2 + 1] as i8) as i16;
                    let sv = _mm256_set_m128i(_mm_set1_epi16(s_hi), _mm_set1_epi16(s_lo));
                    dot_acc = _mm256_add_epi32(dot_acc, _mm256_madd_epi16(p16, sv));
                }
            }
        }
        let mut lanes = [0i32; 8];
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, dot_acc) };
        total += d * (lanes.iter().sum::<i32>() as f32);
    }
    total
}

/// Dedicated AVX2+FMA Q8_K x Q8_K and TQ1_0 x Q8_K bare-metal integer dot products.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q8_k_q8_k_avx2(raw: &[u8], act: &[ActQ8K]) -> f32 {
    use core::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let p = b * 292;
        let d = read_f32(raw, p) * ab.d;
        let mut acc_i32 = _mm256_setzero_si256();
        for g in 0..8 {
            unsafe {
                let qw = _mm256_loadu_si256(raw.as_ptr().add(p + 4 + g * 32) as *const __m256i);
                let qx = _mm256_loadu_si256(ab.qs.as_ptr().add(g * 32) as *const __m256i);
                let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(qw, qw), _mm256_sign_epi8(qx, qw));
                acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(p16, ones16));
            }
        }
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_i32), _mm256_set1_ps(d), acc);
    }
    unsafe { hsum256_ps(acc) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn bare_tq1_utrit_32(
    xi: core::arch::x86_64::__m256i,
    v80: core::arch::x86_64::__m256i,
    t85: core::arch::x86_64::__m256i,
    t170: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let xs = _mm256_xor_si256(xi, v80);
    let c1 = _mm256_cmpgt_epi8(xs, t85);
    let c2 = _mm256_cmpgt_epi8(xs, t170);
    _mm256_sub_epi8(_mm256_setzero_si256(), _mm256_add_epi8(c1, c2))
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_tq1_0_q8_k_avx2(raw: &[u8], act: &[ActQ8K]) -> f32 {
    use core::arch::x86_64::*;
    let v80 = _mm256_set1_epi8(-128i8);
    let t85 = _mm256_set1_epi8((85u8 ^ 0x80) as i8);
    let t170 = _mm256_set1_epi8((170u8 ^ 0x80) as i8);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    for (b, ab) in act.iter().enumerate() {
        if ab.d == 0.0 {
            continue;
        }
        let p = b * 54;
        let d = f16_to_f32(read_u16(raw, p + 52)) * ab.d;
        let bp = unsafe { raw.as_ptr().add(p) };
        let xqp = ab.qs.as_ptr();
        unsafe {
            let mut xi = _mm256_loadu_si256(bp as *const __m256i);
            let mut acc16 = _mm256_maddubs_epi16(
                bare_tq1_utrit_32(xi, v80, t85, t170),
                _mm256_loadu_si256(xqp as *const __m256i),
            );
            for tr in 1..5usize {
                xi = _mm256_add_epi8(xi, _mm256_add_epi8(xi, xi));
                acc16 = _mm256_add_epi16(
                    acc16,
                    _mm256_maddubs_epi16(
                        bare_tq1_utrit_32(xi, v80, t85, t170),
                        _mm256_loadu_si256(xqp.add(tr * 32) as *const __m256i),
                    ),
                );
            }
            let q16 = _mm_loadu_si128(bp.add(32) as *const __m128i);
            let q16_3 = _mm_add_epi8(q16, _mm_add_epi8(q16, q16));
            let xi01 = _mm256_set_m128i(q16_3, q16);
            acc16 = _mm256_add_epi16(
                acc16,
                _mm256_maddubs_epi16(
                    bare_tq1_utrit_32(xi01, v80, t85, t170),
                    _mm256_loadu_si256(xqp.add(160) as *const __m256i),
                ),
            );
            let x3 = _mm256_add_epi8(xi01, _mm256_add_epi8(xi01, xi01));
            let xi23 = _mm256_add_epi8(x3, _mm256_add_epi8(x3, x3));
            acc16 = _mm256_add_epi16(
                acc16,
                _mm256_maddubs_epi16(
                    bare_tq1_utrit_32(xi23, v80, t85, t170),
                    _mm256_loadu_si256(xqp.add(192) as *const __m256i),
                ),
            );
            let hi27 = _mm256_extracti128_si256(xi23, 1);
            let q16_81 = _mm_add_epi8(hi27, _mm_add_epi8(hi27, hi27));
            let q4 = _mm_cvtsi32_si128(read_u32(raw, p + 48) as i32);
            let q4_3 = _mm_add_epi8(q4, _mm_add_epi8(q4, q4));
            let q4_9 = _mm_add_epi8(q4_3, _mm_add_epi8(q4_3, q4_3));
            let q4_27 = _mm_add_epi8(q4_9, _mm_add_epi8(q4_9, q4_9));
            let tail128 = _mm_unpacklo_epi64(_mm_unpacklo_epi32(q4, q4_3), _mm_unpacklo_epi32(q4_9, q4_27));
            let xi4 = _mm256_set_m128i(tail128, q16_81);
            acc16 = _mm256_add_epi16(
                acc16,
                _mm256_maddubs_epi16(
                    bare_tq1_utrit_32(xi4, v80, t85, t170),
                    _mm256_loadu_si256(xqp.add(224) as *const __m256i),
                ),
            );
            let bs16 = _mm256_loadu_si256(ab.bsums.as_ptr() as *const __m256i);
            let net32 = _mm256_madd_epi16(_mm256_sub_epi16(acc16, bs16), ones16);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(net32), _mm256_set1_ps(d), acc);
        }
    }
    unsafe { hsum256_ps(acc) }
}

// ── AVX2 Vectorized Attention & Norm Primitives (Zero-Alloc Bare-Metal Hot Paths) ──

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_slice_avx2(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        unsafe {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)), acc);
        }
        i += 8;
    }
    let mut s = unsafe { hsum256_ps(acc) };
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn axpy_alpha_f32_avx2(out: &mut [f32], alpha: f32, p: f32, v: &[f32]) {
    use core::arch::x86_64::*;
    let n = out.len().min(v.len());
    let av = _mm256_set1_ps(alpha);
    let pv = _mm256_set1_ps(p);
    let mut i = 0;
    while i + 8 <= n {
        unsafe {
            let cur = _mm256_loadu_ps(out.as_ptr().add(i));
            let vv = _mm256_loadu_ps(v.as_ptr().add(i));
            let res = _mm256_fmadd_ps(pv, vv, _mm256_mul_ps(cur, av));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), res);
        }
        i += 8;
    }
    while i < n {
        out[i] = out[i] * alpha + p * v[i];
        i += 1;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_i8_slice_avx2(a: &[f32], b: &[i8]) -> f32 {
    use core::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        unsafe {
            let bi8 = _mm_loadl_epi64(b.as_ptr().add(i) as *const __m128i);
            let bf32 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bi8));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), bf32, acc);
        }
        i += 8;
    }
    let mut s = unsafe { hsum256_ps(acc) };
    while i < n {
        s += a[i] * (b[i] as f32);
        i += 1;
    }
    s
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn axpy_alpha_i8_avx2(out: &mut [f32], alpha: f32, ps: f32, v: &[i8]) {
    use core::arch::x86_64::*;
    let n = out.len().min(v.len());
    let av = _mm256_set1_ps(alpha);
    let pv = _mm256_set1_ps(ps);
    let mut i = 0;
    while i + 8 <= n {
        unsafe {
            let cur = _mm256_loadu_ps(out.as_ptr().add(i));
            let vi8 = _mm_loadl_epi64(v.as_ptr().add(i) as *const __m128i);
            let vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi8));
            let res = _mm256_fmadd_ps(pv, vf, _mm256_mul_ps(cur, av));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), res);
        }
        i += 8;
    }
    while i < n {
        out[i] = out[i] * alpha + ps * (v[i] as f32);
        i += 1;
    }
}

#[inline(always)]
pub fn dot_f32_fast(a: &[f32], b: &[f32], use_avx2: bool) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if use_avx2 && a.len() >= 16 {
        return unsafe { dot_f32_slice_avx2(a, b) };
    }
    let _ = use_avx2;
    let n = a.len().min(b.len());
    let mut s = 0.0f32;
    for i in 0..n {
        s += a[i] * b[i];
    }
    s
}

#[inline(always)]
pub fn axpy_alpha_f32_fast(out: &mut [f32], alpha: f32, p: f32, v: &[f32], use_avx2: bool) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if use_avx2 && out.len() >= 16 {
        unsafe { axpy_alpha_f32_avx2(out, alpha, p, v) };
        return;
    }
    let _ = use_avx2;
    let n = out.len().min(v.len());
    for i in 0..n {
        out[i] = out[i] * alpha + p * v[i];
    }
}

#[inline(always)]
pub fn dot_f32_i8_fast(a: &[f32], b: &[i8], use_avx2: bool) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if use_avx2 && a.len() >= 16 {
        return unsafe { dot_f32_i8_slice_avx2(a, b) };
    }
    let _ = use_avx2;
    let n = a.len().min(b.len());
    let mut s = 0.0f32;
    for i in 0..n {
        s += a[i] * (b[i] as f32);
    }
    s
}

#[inline(always)]
pub fn axpy_alpha_i8_fast(out: &mut [f32], alpha: f32, ps: f32, v: &[i8], use_avx2: bool) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if use_avx2 && out.len() >= 16 {
        unsafe { axpy_alpha_i8_avx2(out, alpha, ps, v) };
        return;
    }
    let _ = use_avx2;
    let n = out.len().min(v.len());
    for i in 0..n {
        out[i] = out[i] * alpha + ps * (v[i] as f32);
    }
}

/// Scalar fallback dot product supporting ALL 17 GGUF dtypes cleanly in `#![no_std]`.
pub fn dot_row_scalar(dtype: u32, raw: &[u8], x: &[f32]) -> f32 {
    let cols = x.len();
    let need = row_bytes(dtype, cols);
    if need == 0 || raw.len() < need {
        return 0.0;
    }
    match dtype {
        0 => {
            let mut s = 0.0f32;
            for i in 0..cols {
                s += read_f32(raw, i * 4) * x[i];
            }
            s
        }
        1 => {
            let mut s = 0.0f32;
            for i in 0..cols {
                s += f16_to_f32(read_u16(raw, i * 2)) * x[i];
            }
            s
        }
        30 => {
            let mut s = 0.0f32;
            for i in 0..cols {
                s += bf16_to_f32(read_u16(raw, i * 2)) * x[i];
            }
            s
        }
        2 => {
            let mut s = 0.0f32;
            for b in 0..cols / 32 {
                let p = b * 18;
                let d = f16_to_f32(read_u16(raw, p));
                let mut acc = 0.0f32;
                let xb = b * 32;
                for j in 0..16 {
                    let byte = raw[p + 2 + j];
                    acc += ((byte & 0xF) as i32 - 8) as f32 * x[xb + j];
                    acc += ((byte >> 4) as i32 - 8) as f32 * x[xb + 16 + j];
                }
                s += acc * d;
            }
            s
        }
        8 => {
            let mut s = 0.0f32;
            for b in 0..cols / 32 {
                let p = b * 34;
                let d = f16_to_f32(read_u16(raw, p));
                let mut acc = 0.0f32;
                let xb = b * 32;
                for j in 0..32 {
                    acc += (raw[p + 2 + j] as i8) as f32 * x[xb + j];
                }
                s += acc * d;
            }
            s
        }
        41 => {
            let mut s = 0.0f32;
            for b in 0..cols / 128 {
                let p = b * 18;
                let d = f16_to_f32(read_u16(raw, p));
                let xb = b * 128;
                let mut acc = 0.0f32;
                for j in 0..16 {
                    let byte = raw[p + 2 + j];
                    for bit in 0..8 {
                        let xv = x[xb + j * 8 + bit];
                        acc += if ((byte >> bit) & 1) != 0 { xv } else { -xv };
                    }
                }
                s += acc * d;
            }
            s
        }
        42 => {
            let mut s = 0.0f32;
            for b in 0..cols / 64 {
                let p = b * 18;
                let d = f16_to_f32(read_u16(raw, p));
                let xb = b * 64;
                let mut acc = 0.0f32;
                for j in 0..16 {
                    let v = raw[p + 2 + j];
                    for k in 0..4 {
                        acc += ((((v >> (2 * k)) & 3) as i32 - 1) as f32) * x[xb + j * 4 + k];
                    }
                }
                s += acc * d;
            }
            s
        }
        43 => {
            let mut s = 0.0f32;
            for i in 0..cols {
                s += F8_E4M3_LUT[raw[i] as usize] * x[i];
            }
            s
        }
        44 => {
            let mut s = 0.0f32;
            for b in 0..cols / 256 {
                let p = b * 132;
                let d = f16_to_f32(read_u16(raw, p));
                if d == 0.0 {
                    continue;
                }
                let o = f16_to_f32(read_u16(raw, p + 2));
                let xb = b * 256;
                let mut acc = 0.0f32;
                let mut xsum = 0.0f32;
                for j in 0..128 {
                    let byte = raw[p + 4 + j];
                    let x0 = x[xb + j * 2];
                    let x1 = x[xb + j * 2 + 1];
                    acc += ((byte & 0x0F) as f32) * x0 + ((byte >> 4) as f32) * x1;
                    xsum += x0 + x1;
                }
                s += (acc + o * xsum) * d;
            }
            s
        }
        _ => {
            // Chunked 256-elem stack dequant+dot for remaining dtypes (zero heap alloc!)
            let (be, bb) = match dtype_layout(dtype) {
                Some(v) => v,
                None => return 0.0,
            };
            let mut tmp = [0.0f32; 256];
            let chunk = if be == 256 { 256 } else if be == 128 { 128 } else if be == 64 { 64 } else { 32 };
            let cbytes = (chunk / be) * bb;
            let mut s = 0.0f32;
            let mut c = 0;
            let mut boff = 0;
            while c + chunk <= cols && boff + cbytes <= raw.len() {
                dequant_row(dtype, &raw[boff..boff + cbytes], chunk, &mut tmp[..chunk]);
                for i in 0..chunk {
                    s += tmp[i] * x[c + i];
                }
                c += chunk;
                boff += cbytes;
            }
            s
        }
    }
}

/// Dispatch a single row dot product using AVX2+FMA+F16C when unlocked & available.
#[inline]
pub fn dot_row_fast(
    dtype: u32,
    raw: &[u8],
    x: &[f32],
    act: &PreparedAct,
    use_avx2: bool,
    use_f16c: bool,
) -> f32 {
    let cols = x.len();
    let need = row_bytes(dtype, cols);
    if need == 0 || raw.len() < need {
        return 0.0;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if use_avx2 {
        unsafe {
            match dtype {
                0 => return dot_f32_avx2(raw, x),
                1 if use_f16c => return dot_f16_avx2(raw, x),
                30 => return dot_bf16_avx2(raw, x),
                2 if cols % 32 == 0 && act.q8_0.len() == cols / 32 => {
                    return dot_q4_0_q8_0_avx2(raw, &act.q8_0);
                }
                8 if cols % 32 == 0 && act.q8_0.len() == cols / 32 => {
                    return dot_q8_0_q8_0_avx2(raw, &act.q8_0);
                }
                12 if cols % 256 == 0 && act.q8_k.len() == cols / 256 => {
                    return dot_q4_k_q8_k_avx2(raw, &act.q8_k);
                }
                13 if cols % 256 == 0 && act.q8_k.len() == cols / 256 => {
                    return dot_q5_k_q8_k_avx2(raw, &act.q8_k);
                }
                14 if cols % 256 == 0 && act.q8_k.len() == cols / 256 => {
                    return dot_q6_k_q8_k_avx2(raw, &act.q8_k);
                }
                15 if cols % 256 == 0 && act.q8_k.len() == cols / 256 => {
                    return dot_q8_k_q8_k_avx2(raw, &act.q8_k);
                }
                34 if cols % 256 == 0 && act.q8_k.len() == cols / 256 => {
                    return dot_tq1_0_q8_k_avx2(raw, &act.q8_k);
                }
                41 if cols % 128 == 0 && act.q8_0.len() == cols / 32 => {
                    return dot_q1_0_q8_0_avx2(raw, &act.q8_0);
                }
                42 if cols % 64 == 0 && act.q8_0.len() == cols / 32 => {
                    return dot_q2_0_q8_0_avx2(raw, &act.q8_0);
                }
                43 => return dot_f8_e4m3_avx2(raw, x),
                44 if cols % 256 == 0 && act.q8_k.len() == cols / 256 => {
                    return dot_fq4_g256_q8_k_avx2(raw, &act.q8_k);
                }
                _ => {}
            }
        }
    }
    let _ = (act, use_avx2, use_f16c);
    dot_row_scalar(dtype, raw, x)
}

#[repr(C)]
struct MatvecCtx {
    dtype: u32,
    weights: *const u8,
    row_stride: usize,
    x_ptr: *const f32,
    cols: usize,
    out_ptr: *mut f32,
    act: *const PreparedAct,
    use_avx2: bool,
    use_f16c: bool,
}

fn matvec_worker(start: usize, end: usize, ctx_ptr: *const c_void) {
    let ctx = unsafe { &*(ctx_ptr as *const MatvecCtx) };
    let x = unsafe { core::slice::from_raw_parts(ctx.x_ptr, ctx.cols) };
    let act = unsafe { &*ctx.act };
    let stride = ctx.row_stride;
    let mut r = start;

    // Hoisted 2-row register-blocked AVX2+FMA fast paths (halves L1 activation traffic!)
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if ctx.use_avx2 {
        match ctx.dtype {
            0 => {
                while r + 2 <= end {
                    let r0 = unsafe { core::slice::from_raw_parts(ctx.weights.add(r * stride), stride) };
                    let r1 = unsafe { core::slice::from_raw_parts(ctx.weights.add((r + 1) * stride), stride) };
                    let (v0, v1) = unsafe { dot_f32_2row_avx2(r0, r1, x) };
                    unsafe {
                        *ctx.out_ptr.add(r) = v0;
                        *ctx.out_ptr.add(r + 1) = v1;
                    }
                    r += 2;
                }
            }
            2 if ctx.cols % 32 == 0 && act.q8_0.len() == ctx.cols / 32 => {
                while r + 2 <= end {
                    let r0 = unsafe { core::slice::from_raw_parts(ctx.weights.add(r * stride), stride) };
                    let r1 = unsafe { core::slice::from_raw_parts(ctx.weights.add((r + 1) * stride), stride) };
                    let (v0, v1) = unsafe { dot_q4_0_q8_0_2row_avx2(r0, r1, &act.q8_0) };
                    unsafe {
                        *ctx.out_ptr.add(r) = v0;
                        *ctx.out_ptr.add(r + 1) = v1;
                    }
                    r += 2;
                }
            }
            8 if ctx.cols % 32 == 0 && act.q8_0.len() == ctx.cols / 32 => {
                while r + 2 <= end {
                    let r0 = unsafe { core::slice::from_raw_parts(ctx.weights.add(r * stride), stride) };
                    let r1 = unsafe { core::slice::from_raw_parts(ctx.weights.add((r + 1) * stride), stride) };
                    let (v0, v1) = unsafe { dot_q8_0_q8_0_2row_avx2(r0, r1, &act.q8_0) };
                    unsafe {
                        *ctx.out_ptr.add(r) = v0;
                        *ctx.out_ptr.add(r + 1) = v1;
                    }
                    r += 2;
                }
            }
            12 if ctx.cols % 256 == 0 && act.q8_k.len() == ctx.cols / 256 => {
                while r + 2 <= end {
                    let r0 = unsafe { core::slice::from_raw_parts(ctx.weights.add(r * stride), stride) };
                    let r1 = unsafe { core::slice::from_raw_parts(ctx.weights.add((r + 1) * stride), stride) };
                    let (v0, v1) = unsafe { dot_q4_k_q8_k_2row_avx2(r0, r1, &act.q8_k) };
                    unsafe {
                        *ctx.out_ptr.add(r) = v0;
                        *ctx.out_ptr.add(r + 1) = v1;
                    }
                    r += 2;
                }
            }
            44 if ctx.cols % 256 == 0 && act.q8_k.len() == ctx.cols / 256 => {
                while r + 2 <= end {
                    let r0 = unsafe { core::slice::from_raw_parts(ctx.weights.add(r * stride), stride) };
                    let r1 = unsafe { core::slice::from_raw_parts(ctx.weights.add((r + 1) * stride), stride) };
                    let (v0, v1) = unsafe { dot_fq4_g256_q8_k_2row_avx2(r0, r1, &act.q8_k) };
                    unsafe {
                        *ctx.out_ptr.add(r) = v0;
                        *ctx.out_ptr.add(r + 1) = v1;
                    }
                    r += 2;
                }
            }
            _ => {}
        }
    }

    while r < end {
        let row = unsafe { core::slice::from_raw_parts(ctx.weights.add(r * stride), stride) };
        let v = dot_row_fast(ctx.dtype, row, x, act, ctx.use_avx2, ctx.use_f16c);
        unsafe { *ctx.out_ptr.add(r) = v };
        r += 1;
    }
}

/// Multi-core SMP bare-metal quantized Matrix-Vector multiply (`out[rows] = W[rows, cols] * x[cols]`).
pub fn matvec_bare(
    pool: &MpPool,
    dtype: u32,
    weights: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    act: &mut PreparedAct,
    use_avx2: bool,
    use_f16c: bool,
) {
    let stride = row_bytes(dtype, cols);
    let total_bytes = rows.checked_mul(stride);
    if stride == 0
        || x.len() < cols
        || out.len() < rows
        || total_bytes.map_or(true, |tb| weights.len() < tb)
    {
        let lim = rows.min(out.len());
        for v in out.iter_mut().take(lim) {
            *v = 0.0;
        }
        return;
    }
    let xs = &x[..cols];
    if use_avx2 {
        match dtype {
            2 | 8 if cols % 32 == 0 => act.prepare_q8_0(xs),
            41 if cols % 128 == 0 => act.prepare_q8_0(xs),
            42 if cols % 64 == 0 => act.prepare_q8_0(xs),
            12 | 13 | 14 | 15 | 34 | 44 if cols % 256 == 0 => act.prepare_q8_k(xs),
            _ => {
                act.q8_0.clear();
                act.q8_k.clear();
            }
        }
    } else {
        act.q8_0.clear();
        act.q8_k.clear();
    }
    let ctx = MatvecCtx {
        dtype,
        weights: weights.as_ptr(),
        row_stride: stride,
        x_ptr: xs.as_ptr(),
        cols,
        out_ptr: out.as_mut_ptr(),
        act: act as *const PreparedAct,
        use_avx2,
        use_f16c,
    };
    let min_chunk = if rows >= 256 { 16 } else { 8 };
    pool.parallel_for(rows, min_chunk, matvec_worker, &ctx as *const MatvecCtx as *const c_void);
}

#[repr(C)]
struct MatmulBatchCtx {
    dtype: u32,
    weights: *const u8,
    row_stride: usize,
    x_batch_ptr: *const f32,
    rows: usize,
    cols: usize,
    batch: usize,
    out_batch_ptr: *mut f32,
    acts_ptr: *const PreparedAct,
    use_avx2: bool,
    use_f16c: bool,
}

/// Cache-tiled M=8 AVX2+FMA F32 GEMM micro-kernel: loads each weight vector ONCE per 8-token tile.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_tile8_avx2(
    row: &[u8],
    x_ptrs: &[*const f32; 8],
    m: usize,
    cols: usize,
    out: &mut [f32; 8],
) {
    use core::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 8];
    let wp = row.as_ptr() as *const f32;
    let mut c = 0usize;
    while c + 8 <= cols {
        unsafe {
            let wv = _mm256_loadu_ps(wp.add(c));
            for t in 0..m {
                let xv = _mm256_loadu_ps(x_ptrs[t].add(c));
                acc[t] = _mm256_fmadd_ps(wv, xv, acc[t]);
            }
        }
        c += 8;
    }
    for t in 0..m {
        let mut s = unsafe { hsum256_ps(acc[t]) };
        let mut k = c;
        while k < cols {
            unsafe {
                s += read_f32(row, k * 4) * *x_ptrs[t].add(k);
            }
            k += 1;
        }
        out[t] = s;
    }
}

/// Cache-tiled M=8 AVX2+FMA Q4_0 x Q8_0 GEMM micro-kernel: decodes each Q4_0 weight block ONCE for all `m <= 8` tokens.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_0_q8_0_tile8_avx2(
    row: &[u8],
    acts: &[PreparedAct],
    t0: usize,
    m: usize,
    nb: usize,
    out: &mut [f32; 8],
) {
    use core::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let eight = _mm256_set1_epi8(8);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); 8];
    for b in 0..nb {
        let p = b * 18;
        let dw = f16_to_f32(read_u16(row, p));
        unsafe {
            let q = _mm_loadu_si128(row.as_ptr().add(p + 2) as *const __m128i);
            let w = _mm256_sub_epi8(
                _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), mask_lo),
                eight,
            );
            let aw = _mm256_sign_epi8(w, w);
            for t in 0..m {
                let ab = &acts[t0 + t].q8_0[b];
                if ab.d == 0.0 {
                    continue;
                }
                let x_i8 = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
                let prod = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x_i8, w)), ones16);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * ab.d), _mm256_cvtepi32_ps(prod), acc[t]);
            }
        }
    }
    for t in 0..m {
        out[t] = unsafe { hsum256_ps(acc[t]) };
    }
}

/// Cache-tiled M=8 AVX2+FMA Q8_0 x Q8_0 GEMM micro-kernel: loads each Q8_0 weight block ONCE for all `m <= 8` tokens.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q8_0_q8_0_tile8_avx2(
    row: &[u8],
    acts: &[PreparedAct],
    t0: usize,
    m: usize,
    nb: usize,
    out: &mut [f32; 8],
) {
    use core::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); 8];
    for b in 0..nb {
        let p = b * 34;
        let dw = f16_to_f32(read_u16(row, p));
        unsafe {
            let w = _mm256_loadu_si256(row.as_ptr().add(p + 2) as *const __m256i);
            let aw = _mm256_sign_epi8(w, w);
            for t in 0..m {
                let ab = &acts[t0 + t].q8_0[b];
                if ab.d == 0.0 {
                    continue;
                }
                let x_i8 = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
                let prod = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x_i8, w)), ones16);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * ab.d), _mm256_cvtepi32_ps(prod), acc[t]);
            }
        }
    }
    for t in 0..m {
        out[t] = unsafe { hsum256_ps(acc[t]) };
    }
}

/// Cache-tiled M=8 AVX2+FMA Q4_K x Q8_K GEMM micro-kernel: decodes each 256-weight Q4_K superblock ONCE for `m <= 8` tokens.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_k_q8_k_tile8_avx2(
    row: &[u8],
    acts: &[PreparedAct],
    t0: usize,
    m: usize,
    nb: usize,
    out: &mut [f32; 8],
) {
    use core::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mut tot = [0.0f32; 8];
    for b in 0..nb {
        let p = b * 144;
        let dw = f16_to_f32(read_u16(row, p));
        let dmw = f16_to_f32(read_u16(row, p + 2));
        let sc = &row[p + 4..p + 16];
        let qs = &row[p + 16..p + 144];
        let mut mins = [0i32; 8];
        let mut acc = [_mm256_setzero_si256(); 8];
        for j in 0..4 {
            let (sa, ma) = q4k_scale_min(j * 2, sc);
            let (sb, mb) = q4k_scale_min(j * 2 + 1, sc);
            unsafe {
                let q = _mm256_loadu_si256(qs.as_ptr().add(j * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(q, mask_lo);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask_lo);
                let vsa = _mm256_set1_epi16(sa as i16);
                let vsb = _mm256_set1_epi16(sb as i16);
                for t in 0..m {
                    let ab = &acts[t0 + t].q8_k[b];
                    if ab.d == 0.0 {
                        continue;
                    }
                    let bsum_lo = ab.bsums[j * 4] as i32 + ab.bsums[j * 4 + 1] as i32;
                    let bsum_hi = ab.bsums[j * 4 + 2] as i32 + ab.bsums[j * 4 + 3] as i32;
                    mins[t] += (ma as i32) * bsum_lo + (mb as i32) * bsum_hi;
                    let x_lo = _mm256_loadu_si256(ab.qs.as_ptr().add(j * 64) as *const __m256i);
                    let x_hi = _mm256_loadu_si256(ab.qs.as_ptr().add(j * 64 + 32) as *const __m256i);
                    let pa = _mm256_maddubs_epi16(q_lo, x_lo);
                    let pb = _mm256_maddubs_epi16(q_hi, x_hi);
                    acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(pa, vsa));
                    acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(pb, vsb));
                }
            }
        }
        for t in 0..m {
            let ab_d = acts[t0 + t].q8_k[b].d;
            if ab_d == 0.0 {
                continue;
            }
            let mut lanes = [0i32; 8];
            unsafe {
                _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc[t]);
            }
            tot[t] += (dw * ab_d) * (lanes.iter().sum::<i32>() as f32) - (dmw * ab_d) * (mins[t] as f32);
        }
    }
    for t in 0..m {
        out[t] = tot[t];
    }
}

fn matmul_batch_worker(start: usize, end: usize, ctx_ptr: *const c_void) {
    let ctx = unsafe { &*(ctx_ptr as *const MatmulBatchCtx) };
    let stride = ctx.row_stride;
    let cols = ctx.cols;
    let rows = ctx.rows;
    let batch = ctx.batch;
    let acts = unsafe { core::slice::from_raw_parts(ctx.acts_ptr, batch) };
    let mut r = start;

    // True M=8 cache-tiled AVX2+FMA Q8xQ8 / F32 Batched GEMM:
    // Decodes each weight block ONCE in YMM registers across up to 8 tokens simultaneously (4x-10x prefill speedup).
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if ctx.use_avx2 && batch >= 2 {
        match ctx.dtype {
            0 => {
                while r < end {
                    let row = unsafe { core::slice::from_raw_parts(ctx.weights.add(r * stride), stride) };
                    let mut t0 = 0usize;
                    while t0 < batch {
                        let m = (batch - t0).min(8);
                        let mut x_ptrs = [core::ptr::null::<f32>(); 8];
                        for t in 0..m {
                            x_ptrs[t] = unsafe { ctx.x_batch_ptr.add((t0 + t) * cols) };
                        }
                        let mut tile_out = [0.0f32; 8];
                        unsafe { dot_f32_tile8_avx2(row, &x_ptrs, m, cols, &mut tile_out) };
                        for t in 0..m {
                            unsafe { *ctx.out_batch_ptr.add((t0 + t) * rows + r) = tile_out[t] };
                        }
                        t0 += m;
                    }
                    r += 1;
                }
                return;
            }
            2 if cols % 32 == 0 && acts.iter().all(|a| a.q8_0.len() == cols / 32) => {
                let nb = cols / 32;
                while r < end {
                    let row = unsafe { core::slice::from_raw_parts(ctx.weights.add(r * stride), stride) };
                    let mut t0 = 0usize;
                    while t0 < batch {
                        let m = (batch - t0).min(8);
                        let mut tile_out = [0.0f32; 8];
                        unsafe { dot_q4_0_q8_0_tile8_avx2(row, acts, t0, m, nb, &mut tile_out) };
                        for t in 0..m {
                            unsafe { *ctx.out_batch_ptr.add((t0 + t) * rows + r) = tile_out[t] };
                        }
                        t0 += m;
                    }
                    r += 1;
                }
                return;
            }
            8 if cols % 32 == 0 && acts.iter().all(|a| a.q8_0.len() == cols / 32) => {
                let nb = cols / 32;
                while r < end {
                    let row = unsafe { core::slice::from_raw_parts(ctx.weights.add(r * stride), stride) };
                    let mut t0 = 0usize;
                    while t0 < batch {
                        let m = (batch - t0).min(8);
                        let mut tile_out = [0.0f32; 8];
                        unsafe { dot_q8_0_q8_0_tile8_avx2(row, acts, t0, m, nb, &mut tile_out) };
                        for t in 0..m {
                            unsafe { *ctx.out_batch_ptr.add((t0 + t) * rows + r) = tile_out[t] };
                        }
                        t0 += m;
                    }
                    r += 1;
                }
                return;
            }
            12 if cols % 256 == 0 && acts.iter().all(|a| a.q8_k.len() == cols / 256) => {
                let nb = cols / 256;
                while r < end {
                    let row = unsafe { core::slice::from_raw_parts(ctx.weights.add(r * stride), stride) };
                    let mut t0 = 0usize;
                    while t0 < batch {
                        let m = (batch - t0).min(8);
                        let mut tile_out = [0.0f32; 8];
                        unsafe { dot_q4_k_q8_k_tile8_avx2(row, acts, t0, m, nb, &mut tile_out) };
                        for t in 0..m {
                            unsafe { *ctx.out_batch_ptr.add((t0 + t) * rows + r) = tile_out[t] };
                        }
                        t0 += m;
                    }
                    r += 1;
                }
                return;
            }
            _ => {}
        }
    }

    while r < end {
        let row = unsafe { core::slice::from_raw_parts(ctx.weights.add(r * stride), stride) };
        for t in 0..batch {
            let xt = unsafe { core::slice::from_raw_parts(ctx.x_batch_ptr.add(t * cols), cols) };
            let v = dot_row_fast(ctx.dtype, row, xt, &acts[t], ctx.use_avx2, ctx.use_f16c);
            unsafe { *ctx.out_batch_ptr.add(t * rows + r) = v };
        }
        r += 1;
    }
}

/// Multi-token tiled bare-metal quantized GEMM (`out_batch[batch, rows] = x_batch[batch, cols] * W[rows, cols]^T`).
/// Amortizes weight memory / VRAM bandwidth across `batch` tokens simultaneously across all SMP cores.
pub fn matmul_batch_bare(
    pool: &MpPool,
    dtype: u32,
    weights: &[u8],
    rows: usize,
    cols: usize,
    batch: usize,
    x_batch: &[f32],
    out_batch: &mut [f32],
    acts: &mut Vec<PreparedAct>,
    use_avx2: bool,
    use_f16c: bool,
) {
    if batch == 0 {
        return;
    }
    let stride = row_bytes(dtype, cols);
    let total_w = rows.checked_mul(stride);
    let need_x = batch.checked_mul(cols);
    let need_o = batch.checked_mul(rows);
    if stride == 0
        || total_w.map_or(true, |tw| weights.len() < tw)
        || need_x.map_or(true, |nx| x_batch.len() < nx)
        || need_o.map_or(true, |no| out_batch.len() < no)
    {
        let lim = need_o.unwrap_or(out_batch.len()).min(out_batch.len());
        for v in out_batch.iter_mut().take(lim) {
            *v = 0.0;
        }
        return;
    }
    if batch == 1 {
        if acts.is_empty() {
            acts.push(PreparedAct::new());
        }
        matvec_bare(
            pool,
            dtype,
            weights,
            rows,
            cols,
            &x_batch[..cols],
            &mut out_batch[..rows],
            &mut acts[0],
            use_avx2,
            use_f16c,
        );
        return;
    }
    while acts.len() < batch {
        acts.push(PreparedAct::new());
    }
    for t in 0..batch {
        let xt = &x_batch[t * cols..(t + 1) * cols];
        if use_avx2 {
            match dtype {
                2 | 8 if cols % 32 == 0 => acts[t].prepare_q8_0(xt),
                41 if cols % 128 == 0 => acts[t].prepare_q8_0(xt),
                42 if cols % 64 == 0 => acts[t].prepare_q8_0(xt),
                12 | 13 | 14 | 15 | 34 | 44 if cols % 256 == 0 => acts[t].prepare_q8_k(xt),
                _ => {
                    acts[t].q8_0.clear();
                    acts[t].q8_k.clear();
                }
            }
        } else {
            acts[t].q8_0.clear();
            acts[t].q8_k.clear();
        }
    }
    let ctx = MatmulBatchCtx {
        dtype,
        weights: weights.as_ptr(),
        row_stride: stride,
        x_batch_ptr: x_batch.as_ptr(),
        rows,
        cols,
        batch,
        out_batch_ptr: out_batch.as_mut_ptr(),
        acts_ptr: acts.as_ptr(),
        use_avx2,
        use_f16c,
    };
    let min_chunk = if rows >= 256 { 16 } else { 8 };
    pool.parallel_for(rows, min_chunk, matmul_batch_worker, &ctx as *const MatmulBatchCtx as *const c_void);
}

#[cfg(test)]
mod fq4_tests {
    use super::*;
    use crate::hw::detect_cpu;
    use alloc::vec;

    #[test]
    fn betelgeuse_dtypes_41_42_43_44_dequant_and_dot_parity() {
        let caps = detect_cpu();
        let use_avx2 = caps.avx2 && caps.fma && caps.ring0_avx_enabled;
        let use_f16c = caps.f16c;

        assert_eq!(dtype_layout(41), Some((128, 18)));
        assert_eq!(dtype_layout(42), Some((64, 18)));
        assert_eq!(dtype_layout(43), Some((1, 1)));
        assert_eq!(dtype_layout(44), Some((256, 132)));

        let cols = 512usize;
        let mut x = vec![0.0f32; cols];
        for i in 0..cols {
            x[i] = ((i as f32) * 0.043).sin() * 0.7 + 0.1;
        }
        let mut act = PreparedAct::new();
        act.prepare_q8_0(&x);
        act.prepare_q8_k(&x);
        let pool = MpPool::single_core();

        for dtype in [41u32, 42, 43, 44] {
            let rb = row_bytes(dtype, cols);
            let mut raw = vec![0u8; rb * 2];
            for (i, b) in raw.iter_mut().enumerate() {
                *b = ((i * 29 + (dtype as usize) * 17 + 5) & 0xff) as u8;
            }
            for row_i in 0..2usize {
                let r_slice = &mut raw[row_i * rb..(row_i + 1) * rb];
                match dtype {
                    41 => {
                        for b in 0..cols / 128 {
                            r_slice[b * 18] = 0x00;
                            r_slice[b * 18 + 1] = 0x34;
                        }
                    }
                    42 => {
                        for b in 0..cols / 64 {
                            r_slice[b * 18] = 0x00;
                            r_slice[b * 18 + 1] = 0x34;
                        }
                    }
                    43 => {
                        for c in 0..cols {
                            r_slice[c] = match c % 16 {
                                0 => 0x7f,
                                1 => 0xff,
                                2 => 0x01,
                                3 => 0x87,
                                _ => (((c * 13 + row_i * 31) & 0x7e) as u8) | ((((c + row_i) & 1) as u8) << 7),
                            };
                        }
                    }
                    44 => {
                        for b in 0..cols / 256 {
                            r_slice[b * 132] = 0x00;
                            r_slice[b * 132 + 1] = 0x34; // d = 0.25
                            r_slice[b * 132 + 2] = 0x80;
                            r_slice[b * 132 + 3] = 0xc7; // o = -7.5
                        }
                    }
                    _ => {}
                }
            }

            let mut w0 = vec![0.0f32; cols];
            let mut w1 = vec![0.0f32; cols];
            dequant_row(dtype, &raw[..rb], cols, &mut w0);
            dequant_row(dtype, &raw[rb..], cols, &mut w1);
            let ref0: f32 = w0.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            let ref1: f32 = w1.iter().zip(x.iter()).map(|(a, b)| a * b).sum();

            let s0 = dot_row_scalar(dtype, &raw[..rb], &x);
            let f0 = dot_row_fast(dtype, &raw[..rb], &x, &act, use_avx2, use_f16c);
            assert!(
                (s0 - ref0).abs() <= 1e-4 * ref0.abs().max(1.0),
                "dtype={dtype} scalar={s0} ref={ref0}"
            );

            let w_norm: f32 = w0.iter().map(|v| v * v).sum::<f32>().sqrt();
            let x_norm: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
            let denom = (w_norm * x_norm).max(ref0.abs()).max(1.0);
            let rel_err = (f0 - ref0).abs() / denom;
            assert!(rel_err < 0.005, "dtype={dtype} fast={f0} ref={ref0} rel={rel_err}");

            let mut mv_out = [0.0f32; 2];
            let mut mv_act = PreparedAct::new();
            matvec_bare(&pool, dtype, &raw, 2, cols, &x, &mut mv_out, &mut mv_act, use_avx2, use_f16c);
            let f1 = dot_row_fast(dtype, &raw[rb..], &x, &act, use_avx2, use_f16c);
            assert!(
                (mv_out[0] - f0).abs() <= 1e-3 * f0.abs().max(1.0)
                    && (mv_out[1] - f1).abs() <= 1e-3 * f1.abs().max(1.0),
                "dtype={dtype} matvec=({}, {}) fast=({}, {}) ref1={}",
                mv_out[0],
                mv_out[1],
                f0,
                f1,
                ref1
            );
        }

        // Verify FQ4_G256 consecutive even/odd nibble ordering explicitly
        let mut blk = [0u8; 132];
        blk[0..2].copy_from_slice(&0x4000u16.to_le_bytes()); // d = 2.0
        blk[2..4].copy_from_slice(&0xC780u16.to_le_bytes()); // o = -7.5
        blk[4] = 3 | (12 << 4);
        let mut out = [0.0f32; 256];
        dequant_row(44, &blk, 256, &mut out);
        assert!((out[0] - (-9.0)).abs() < 1e-6);
        assert!((out[1] - 9.0).abs() < 1e-6);

        // Regression (Bug 10): dequant_row / dot_row_scalar bounds guards on truncated raw / short out
        let mut short_out = [42.0f32; 8];
        dequant_row(44, &blk[..16], 256, &mut short_out);
        assert_eq!(short_out, [0.0f32; 8]);
        assert_eq!(dot_row_scalar(44, &blk[..16], &x[..256]), 0.0);
        assert_eq!(dot_row_scalar(43, &blk[..16], &x[..256]), 0.0);

        // Regression (Bug 11): FQ4_G256 d == 0.0 with non-finite o (+Inf / NaN) must NOT produce NaN
        let mut x256 = vec![0.0f32; 256];
        for i in 0..256 {
            x256[i] = ((i as f32) * 0.05).sin() + 0.2;
        }
        let mut act256 = PreparedAct::new();
        act256.prepare_q8_k(&x256);
        let ref_blk = dot_row_fast(44, &blk, &x256, &act256, use_avx2, use_f16c);
        for &bad_o in &[0x7C00u16, 0x7E00u16] {
            let mut zblk = [0u8; 132];
            zblk[0..2].copy_from_slice(&0x0000u16.to_le_bytes()); // d = 0.0
            zblk[2..4].copy_from_slice(&bad_o.to_le_bytes());     // o = +Inf or NaN
            zblk[4] = 0x55;
            let mut z_out = [1.0f32; 256];
            dequant_row(44, &zblk, 256, &mut z_out);
            assert!(z_out.iter().all(|&v| v == 0.0 && v.is_finite()));
            let zs = dot_row_scalar(44, &zblk, &x256);
            let zf = dot_row_fast(44, &zblk, &x256, &act256, use_avx2, use_f16c);
            assert!(zs == 0.0 && zs.is_finite(), "zs={zs}");
            assert!(zf == 0.0 && zf.is_finite(), "zf={zf}");
            let mut two = Vec::with_capacity(264);
            two.extend_from_slice(&zblk);
            two.extend_from_slice(&blk);
            let mut mv2 = [f32::NAN; 2];
            let mut mv_act2 = PreparedAct::new();
            matvec_bare(&pool, 44, &two, 2, 256, &x256, &mut mv2, &mut mv_act2, use_avx2, use_f16c);
            assert!(mv2[0] == 0.0 && mv2[0].is_finite(), "mv2[0]={}", mv2[0]);
            assert!((mv2[1] - ref_blk).abs() < 1e-4 && mv2[1].is_finite(), "mv2[1]={}", mv2[1]);
        }
    }
}
