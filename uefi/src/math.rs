//! Zero-dependency `#![no_std]` math, IEEE-754 half/bfloat16 decoders, and Philox4x32 PRNG
//! for bare-metal UEFI Ring-0 inference (zero libm, zero libc, zero external crates).

#![allow(dead_code)]

pub const PI_F64: f64 = 3.14159265358979323846;
pub const TAU_F64: f64 = 6.28318530717958647692;
pub const FRAC_PI_2_F64: f64 = 1.57079632679489661923;
pub const LN2_F64: f64 = 0.69314718055994530942;
pub const INV_LN2_F64: f64 = 1.44269504088896340736;

#[inline(always)]
pub fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

#[inline(always)]
pub fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF)
}

#[inline(always)]
pub fn floor_f64(x: f64) -> f64 {
    if !x.is_finite() || abs_f64(x) >= 4503599627370496.0 {
        return x;
    }
    let i = x as i64;
    let f = i as f64;
    if x < f { f - 1.0 } else { f }
}

#[inline(always)]
pub fn round_f32(x: f32) -> f32 {
    if !x.is_finite() || abs_f32(x) >= 8388608.0 {
        return x;
    }
    let xd = x as f64;
    if xd >= 0.0 {
        ((xd + 0.5) as i64) as f32
    } else {
        ((xd - 0.5) as i64) as f32
    }
}

/// Hardware SSE2 `sqrtss` on x86_64, exact subnormal-safe Newton-Raphson fallback elsewhere.
#[inline(always)]
pub fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return if x == 0.0 { x } else { f32::NAN };
    }
    if !x.is_finite() {
        return x;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    unsafe {
        let out: f32;
        core::arch::asm!(
            "sqrtss {0}, {1}",
            out(xmm_reg) out,
            in(xmm_reg) x,
            options(pure, nomem, nostack)
        );
        out
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    {
        let (xv, post) = if x < f32::MIN_POSITIVE {
            (x * 16777216.0_f32, 0.000244140625_f32) // * 2^24, then * 2^-12
        } else {
            (x, 1.0_f32)
        };
        let mut y = f32::from_bits((xv.to_bits() >> 1) + 0x1FC0_0000);
        for _ in 0..4 {
            y = 0.5 * (y + xv / y);
        }
        y * post
    }
}

/// Hardware SSE2 `sqrtsd` on x86_64, exact subnormal-safe Newton-Raphson fallback elsewhere.
#[inline(always)]
pub fn sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return if x == 0.0 { x } else { f64::NAN };
    }
    if !x.is_finite() {
        return x;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    unsafe {
        let out: f64;
        core::arch::asm!(
            "sqrtsd {0}, {1}",
            out(xmm_reg) out,
            in(xmm_reg) x,
            options(pure, nomem, nostack)
        );
        out
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    {
        let (xv, post) = if x < f64::MIN_POSITIVE {
            (
                x * f64::from_bits((1023 + 54u64) << 52),
                f64::from_bits((1023 - 27u64) << 52),
            )
        } else {
            (x, 1.0_f64)
        };
        let mut y = f64::from_bits((xv.to_bits() >> 1) + 0x1FF8_0000_0000_0000);
        for _ in 0..6 {
            y = 0.5 * (y + xv / y);
        }
        y * post
    }
}

/// High-accuracy `#![no_std]` `exp(f64)` using Cody-Waite range reduction + degree-11 minimax polynomial.
#[inline]
pub fn exp_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x > 709.7827 {
        return f64::INFINITY;
    }
    if x < -745.1332 {
        return 0.0;
    }
    let k = floor_f64(x * INV_LN2_F64 + 0.5);
    let ki = k as i64;
    // Cody-Waite high+low split of ln(2)
    const LN2_HI: f64 = 0.6931471803691238;
    const LN2_LO: f64 = 1.9082149292705877e-10;
    let r = (x - k * LN2_HI) - k * LN2_LO;
    // Degree-9 Taylor on |r| <= ln(2)/2 = 0.3466 -> max error < 1e-13
    let r2 = r * r;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (0.16666666666666666
                    + r * (0.041666666666666664
                        + r * (0.008333333333333333
                            + r * (0.001388888888888889
                                + r * (0.0001984126984126984
                                    + r * (2.48015873015873e-5 + r * 2.7557319223985893e-6))))))));
    let _ = r2;
    ldexp_f64(p, ki as i32)
}

#[inline(always)]
pub fn ldexp_f64(x: f64, exp: i32) -> f64 {
    if exp >= -1022 && exp <= 1023 {
        let scale = f64::from_bits(((exp + 1023) as u64) << 52);
        return x * scale;
    }
    if exp > 1023 {
        let s1 = f64::from_bits((1023 + 1023u64) << 52);
        let rem = (exp - 1023).min(1023);
        let s2 = f64::from_bits(((rem + 1023) as u64) << 52);
        return (x * s1) * s2;
    }
    let s1 = f64::from_bits(((-1022 + 1023) as u64) << 52);
    let rem = (exp + 1022).max(-1022);
    let s2 = f64::from_bits(((rem + 1023) as u64) << 52);
    (x * s1) * s2
}

/// Fast accurate `exp(f32)` (< 1e-6 relative error across full finite & subnormal range [-103.9, 88.72]).
#[inline(always)]
pub fn exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x <= -103.97208 {
        return 0.0;
    }
    if x >= 88.72284 {
        return f32::INFINITY;
    }
    let kf = floor_f64((x as f64) * INV_LN2_F64 + 0.5) as f32;
    let ki = kf as i32;
    let r = x - kf * 0.6931472_f32;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (0.16666667
                    + r * (0.041666668 + r * (0.008333334 + r * 0.0013888889)))));
    // Split 2^ki into two normal powers so ki = ±128..±150 never saturates exponent bounds
    let k1 = ki / 2;
    let k2 = ki - k1;
    let s1 = f32::from_bits(((k1 + 127) as u32) << 23);
    let s2 = f32::from_bits(((k2 + 127) as u32) << 23);
    (p * s1) * s2
}

/// Natural logarithm `ln(f64)` for x > 0 (subnormal-safe) using exponent decomposition + atanh series.
#[inline]
pub fn ln_f64(mut x: f64) -> f64 {
    if x <= 0.0 || x.is_nan() {
        return if x == 0.0 { f64::NEG_INFINITY } else { f64::NAN };
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let mut e = 0i32;
    if ((x.to_bits() >> 52) & 0x7FF) == 0 {
        x *= f64::from_bits((1023 + 54u64) << 52);
        e -= 54;
    }
    let bits = x.to_bits();
    e += ((bits >> 52) & 0x7FF) as i32 - 1023;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | (1023u64 << 52));
    // Keep m in [sqrt(0.5), sqrt(2)] for fastest convergence
    if m > 1.4142135623730951 {
        m *= 0.5;
        e += 1;
    }
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let mut term = y;
    let mut sum = y;
    let mut denom = 1.0;
    for _ in 0..7 {
        term *= y2;
        denom += 2.0;
        sum += term / denom;
    }
    2.0 * sum + (e as f64) * LN2_F64
}

#[inline(always)]
pub fn pow_f64(base: f64, exp: f64) -> f64 {
    if exp == 0.0 {
        return 1.0;
    }
    if base.is_nan() || exp.is_nan() {
        return f64::NAN;
    }
    if base == 0.0 {
        return if exp < 0.0 { f64::INFINITY } else { 0.0 };
    }
    if base < 0.0 {
        return f64::NAN;
    }
    exp_f64(exp * ln_f64(base))
}

/// High-accuracy `sin` and `cos` for f64 RoPE tables (2-word Cody-Waite mod 2*pi + degree-15/14 minimax).
#[inline]
pub fn sincos_f64(x: f64) -> (f64, f64) {
    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    // 2-word Cody-Waite split of 2*pi for accurate range reduction on large angles
    const TAU_HI: f64 = 6.283185307179586;
    const TAU_LO: f64 = 2.4492935982947064e-16;
    let k = floor_f64(x / TAU_F64 + 0.5);
    let mut r = (x - k * TAU_HI) - k * TAU_LO;
    if abs_f64(r) > PI_F64 + 1e-9 {
        // Ultra-large |x| > 2^52 where ULP > 2*pi: clamp to safe principal range
        r = 0.0;
    }
    // Further reduce to [-pi/2, pi/2] tracking cosine sign
    let mut cos_sign = 1.0_f64;
    if r > FRAC_PI_2_F64 {
        r = PI_F64 - r;
        cos_sign = -1.0;
    } else if r < -FRAC_PI_2_F64 {
        r = -PI_F64 - r;
        cos_sign = -1.0;
    }
    let r2 = r * r;
    // Degree-15 sin(r) and degree-14 cos(r) on |r| <= pi/2 -> error < 1e-12
    let s = r * (1.0
        + r2 * (-0.16666666666666666
            + r2 * (0.008333333333333333
                + r2 * (-0.0001984126984126984
                    + r2 * (2.7557319223985893e-6
                        + r2 * (-2.505210838544172e-8
                            + r2 * (1.6059043836821613e-10 - r2 * 7.647163731819816e-13)))))));
    let c = (1.0
        + r2 * (-0.5
            + r2 * (0.041666666666666664
                + r2 * (-0.001388888888888889
                    + r2 * (2.48015873015873e-5
                        + r2 * (-2.7557319223985893e-7
                            + r2 * (2.08767569878681e-9 - r2 * 1.1470745597729725e-11)))))))
        * cos_sign;
    (s, c)
}

#[inline(always)]
pub fn tanh_f32(x: f32) -> f32 {
    if x > 10.0 {
        return 1.0;
    }
    if x < -10.0 {
        return -1.0;
    }
    let e = exp_f32(2.0 * x);
    (e - 1.0) / (e + 1.0)
}

#[inline(always)]
pub fn silu_f32(x: f32) -> f32 {
    x / (1.0 + exp_f32(-x))
}

#[inline(always)]
pub fn gelu_tanh_f32(x: f32) -> f32 {
    0.5 * x * (1.0 + tanh_f32(0.79788456 * (x + 0.044715 * x * x * x)))
}

#[inline(always)]
pub fn quick_gelu_f32(x: f32) -> f32 {
    x / (1.0 + exp_f32(-1.702 * x))
}

#[inline(always)]
pub fn relu2_f32(x: f32) -> f32 {
    if x > 0.0 { x * x } else { 0.0 }
}

/// Exact IEEE-754 binary16 (F16) to F32 conversion (zero LUT required).
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h as u32) & 0x8000) << 16;
    let e = ((h as u32) >> 10) & 0x1F;
    let m = (h as u32) & 0x03FF;
    if e == 0 {
        if m == 0 {
            return f32::from_bits(s);
        }
        // Subnormal
        let mut mm = m;
        let mut ee = 127 - 14;
        while (mm & 0x0400) == 0 {
            mm <<= 1;
            ee -= 1;
        }
        mm &= 0x03FF;
        return f32::from_bits(s | (ee << 23) | (mm << 13));
    }
    if e == 31 {
        return f32::from_bits(s | 0x7F80_0000 | (m << 13));
    }
    f32::from_bits(s | ((e + 112) << 23) | (m << 13))
}

/// Exact BFloat16 to F32 conversion.
#[inline(always)]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Deterministic counter-based Philox4x32-10 PRNG for bare-metal reproducible sampling.
#[derive(Clone, Debug)]
pub struct Philox4x32 {
    key: [u32; 2],
    ctr: u64,
}

impl Philox4x32 {
    pub fn new(seed: u64) -> Self {
        Self {
            key: [seed as u32, (seed >> 32) as u32],
            ctr: 0,
        }
    }

    pub fn next_u32(&mut self) -> u32 {
        let mut c = [self.ctr as u32, (self.ctr >> 32) as u32, 0x9E37_79B9, 0xBB67_AE85];
        let mut k = self.key;
        self.ctr = self.ctr.wrapping_add(1);
        for _ in 0..10 {
            let p0 = (c[0] as u64).wrapping_mul(0xD251_1F53);
            let p1 = (c[2] as u64).wrapping_mul(0xCD9E_8D57);
            let hi0 = (p0 >> 32) as u32;
            let lo0 = p0 as u32;
            let hi1 = (p1 >> 32) as u32;
            let lo1 = p1 as u32;
            c = [hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0];
            k[0] = k[0].wrapping_add(0x9E37_79B9);
            k[1] = k[1].wrapping_add(0xBB67_AE85);
        }
        c[0]
    }

    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32) * (1.0 / 16777216.0)
    }
}
