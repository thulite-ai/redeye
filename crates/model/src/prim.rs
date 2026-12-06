//! The profile's numerical primitives, defined independently of any host
//! library.
//!
//! `+`, `-`, `*` and `/` are binary32's own operations, rounded to nearest
//! with ties to even; Rust evaluates each where it is written and never fuses
//! a multiply and an add. [`sqrt`] is computed exactly with integers. [`exp`],
//! [`log1p`], [`sin`], [`cos`], [`erf`] and [`gelu`] return the **correctly
//! rounded** binary32 result, by Ziv's strategy in at most
//! `redeye_core::bounds::runtime::PRIMITIVE_STAGES` stages:
//!
//! 1. a binary64 evaluation whose relative error is claimed below
//!    [`STAGE1_RELATIVE`] (2^-44); if every value within that error of it
//!    rounds to the same binary32, that is the result;
//! 2. otherwise a double-double evaluation claimed below [`STAGE2_RELATIVE`]
//!    (2^-90), certified the same way;
//! 3. otherwise `NumericPrimitiveUnresolved`, never a guess, a loop or the
//!    host's `libm`.
//!
//! The claims are argued in each function's comments and held by the
//! crate's tests (each stage-one value against its stage-two value over
//! sweeps, and every function against vectors computed independently to 60
//! decimal digits); they are not machine-checked proofs. A correctly rounded
//! result is unique, so any two implementations that are correct agree bit
//! for bit; that is what lets a SIMD evaluator call these per lane and
//! stay byte-identical with the scalar one.
//!
//! The graph's composite functions are fixed sequences of these:
//! `sigmoid(x) = 1 / (1 + exp(-x))`, `silu(x) = x / (1 + exp(-x))` and
//! `softplus(x) = x` above [`SOFTPLUS_THRESHOLD`], else `log1p(exp(x))`.
//!
//! [`erf`] and [`gelu`] are not in the decoder's profile
//! `q35-f32-rne-sequential-v1`, whose descriptor names exp, log1p, sin and cos
//! only and is unchanged; the encoder's `GeGLU` and its heads use [`gelu`]. Each
//! is one correctly rounded function, `gelu(x) = x (1 + erf(x / sqrt 2)) / 2`
//! evaluated whole, never a binary32 composite: on `x < 0` it is
//! `x erfc(|x| / sqrt 2) / 2`, computed without `1 - erf`, so its tail keeps
//! full relative accuracy down to the least subnormal.

// Fixed-width manipulation of binary32 and binary64 fields: every integer
// operation here works on an exponent or significand whose range the
// function's own guards bound (special values return before it), and the
// range is said where it matters.
#![allow(
    clippy::arithmetic_side_effects,
    reason = "exponent and significand fields bounded by each function's guards"
)]

use redeye_core::bounds::runtime::TRIG_DOMAIN_LOG2;

use crate::dd::{Dd, two_prod, two_sum};
use crate::refusal::Refusal;

mod erf_coefficients;
mod exp_table;

pub use exp_table::EXP2_SIXTYFOURTHS;

/// A correctly rounded primitive, as a refusal names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Primitive {
    /// e^x.
    Exp,
    /// ln(1 + x).
    Log1p,
    /// sin x.
    Sin,
    /// cos x.
    Cos,
    /// erf x.
    Erf,
    /// The erf form of GELU, `x (1 + erf(x / sqrt 2)) / 2`.
    Gelu,
}

/// The relative error stage one claims for its binary64 value: 2^-44.
pub const STAGE1_RELATIVE: f64 = f64::from_bits(0x3d30_0000_0000_0000);

/// The relative error stage two claims for its double-double value: 2^-90.
pub const STAGE2_RELATIVE: f64 = f64::from_bits(0x3a50_0000_0000_0000);

/// Relative slack added to each rounding boundary's margin, 2^-52 of the
/// gap between the boundary and the high part, for the roundings in
/// measuring the distance to it (the gap itself is exact whenever the two
/// are within a factor of two, Sterbenz).
const BOUNDARY_SLACK: f64 = f64::from_bits(0x3cb0_0000_0000_0000);

/// The threshold above which `softplus(x)` is `x` (`PyTorch`'s default).
pub const SOFTPLUS_THRESHOLD: f32 = 20.0;

/// |x| past which exp's result is infinite or zero in binary32 without
/// computing it (e^150 overflows, e^-150 is below half the least subnormal).
const EXP_SATURATION: f32 = 150.0;

/// |x| at and past which [`erf`] is +-1 without computing it.
///
/// erf x rounds to 1 exactly when erfc x = 1 - erf x is below 2^-25, half
/// the gap between 1 and the binary32 below it, 1 - 2^-24 (a tie, which
/// erfc never is, would go to 1, the even one). erfc is decreasing and
/// erfc(4) = 1.5417e-8 < 2^-25 = 2.9802e-8, so every |x| >= 4 gives +-1.
/// The binary32 threshold itself is lower: the least x with erf x rounding
/// to 1 is `0x407a_d445` (3.919206), the oracle's vectors hold both sides of
/// it, and the arguments from there to 4 are evaluated and certified like any
/// other (they round to 1 as well).
pub const ERF_SATURATION: f32 = 4.0;

/// x at and above which [`gelu`] is x without computing it.
///
/// `x - gelu(x) = x erfc(x / sqrt 2) / 2`, which at x = 6 is 9.9e-10 x, below
/// 2^-29 x, a sixteenth of the least half-gap below x relative to x (2^-25,
/// at a power of two), and erfc is decreasing. So `gelu(x)` rounds to x
/// itself for every x >= 6, +inf included. The binary32 threshold is lower
/// (`0x40ab_1ed9`, 5.347516, where the deficit falls below 2^-22, half the
/// gap below x in [4, 8); the oracle's vectors hold both sides of it), and
/// the arguments from there to 6 are evaluated and certified like any other.
pub const GELU_SATURATION: f32 = 6.0;

/// -x at and past which [`gelu`] is -0 without computing it.
///
/// For x <= -15, `|gelu(x)| = |x| erfc(|x| / sqrt 2) / 2 <= 5.6e-50`, far
/// below 2^-150 = 7.0e-46, half the least subnormal, so it rounds to zero,
/// negative. The last nonzero result is at `0xc165_b274` (-14.356068, which
/// rounds to -2^-149; the oracle's vectors hold both sides of it);
/// everything above -15 is evaluated, the subnormal tail included, and
/// certified like any other value.
pub const GELU_NEG_SATURATION: f32 = 15.0;

/// |x| below which [`gelu`] is decided from its first two terms, 2^-60.
///
/// `gelu(x) = x/2 + x^2 / sqrt(2 pi) - x^4 / (6 sqrt(2 pi)) + ...`; when x
/// is a binary32 whose last bit is worth 2^-149 (a subnormal or a value
/// below 2^-125) with an odd significand, `x/2` is exactly a binary32
/// rounding boundary and only the second term, positive, decides which way
/// the exact value rounds: away from zero for x > 0, toward it for x < 0.
/// Neither stage's relative error could ever see that term, so below 2^-60
/// (where the second term is under 2^-60 of the first and the rest under
/// 2^-118 of the second) the value `x/2 + x^2 / sqrt(2 pi)` is certified
/// with an error bound relative to the second term instead.
const GELU_TINY: f32 = f32::from_bits(0x2180_0000);

/// The relative error bound [`stages::gelu_tiny`] takes for its second term:
/// 2^-40 (the term itself is within 2^-52, the omitted ones below 2^-118).
const GELU_TINY_RELATIVE: f64 = f64::from_bits(0x3d70_0000_0000_0000);

/// Below and at this argument (`z = |x|` for erf, `|x| / sqrt 2` for gelu)
/// stage one takes erf from its series polynomial and stage two takes erfc
/// as `1 - erf` (erfc >= 0.4795 there, so at most one bit goes); above it
/// erfc is always computed directly, never as `1 - erf`.
const ERF_SERIES_LIMIT: f64 = 0.5;

/// ln 2's high part with 32 significant bits (fdlibm's `ln2HI`), so that
/// `k * LN2_HI32` is exact for every |k| < 2^21.
const LN2_HI32: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
/// ln 2 - `LN2_HI32`, rounded (fdlibm's `ln2LO`).
const LN2_LO32: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
/// What `LN2_LO32` leaves of ln 2 - `LN2_HI32`.
const LN2_LO32_REST: f64 = f64::from_bits(0x3a8c_c01f_97b5_7a08);
/// ln 2 as a double-double.
const LN2: Dd = Dd {
    hi: f64::from_bits(0x3fe6_2e42_fefa_39ef),
    lo: f64::from_bits(0x3c7a_bc9e_3b39_803f),
};
/// 1 / ln 2, rounded.
const INV_LN2: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);
/// 64 / ln 2, rounded (`INV_LN2` scaled by 2^6, exactly).
const INV_LN2_64: f64 = INV_LN2 * 64.0;
/// ln 2 / 64 in two parts, `LN2_HI32` and `LN2_LO32` scaled by 2^-6,
/// exactly: `k * LN2_64_HI` is exact for every |k| < 2^21.
const LN2_64_HI: f64 = LN2_HI32 / 64.0;
const LN2_64_LO: f64 = LN2_LO32 / 64.0;
/// 2 / pi, rounded.
const TWO_OVER_PI: f64 = f64::from_bits(0x3fe4_5f30_6dc9_c883);
/// pi/2 in four parts of 31, 32, 28 and 53 significant bits (fdlibm's
/// `pio2_1`, `pio2_2`, `pio2_3`, `pio2_3t`): `n * part` is exact for each of
/// the first three when |n| < 2^20.
const PIO2_1: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
const PIO2_2: f64 = f64::from_bits(0x3dd0_b461_1a60_0000);
const PIO2_3: f64 = f64::from_bits(0x3ba3_198a_2e00_0000);
const PIO2_3T: f64 = f64::from_bits(0x397b_839a_2520_49c1);
/// pi/2 as three binary64 each the nearest to what the previous left.
const PIO2_Q1: f64 = f64::from_bits(0x3ff9_21fb_5444_2d18);
const PIO2_Q2: f64 = f64::from_bits(0x3c91_a626_3314_5c07);
const PIO2_Q3: f64 = f64::from_bits(0xb91f_1976_b7ed_8fbc);
/// sqrt 2, rounded: log reduction keeps the significand in [sqrt(1/2), sqrt 2].
const SQRT2: f64 = f64::from_bits(0x3ff6_a09e_667f_3bcd);

/// Taylor terms of stage two's exp (|r| <= ln2/2: the first omitted term is
/// below 2^-120). Stage one's takes a table and a degree-5 polynomial
/// instead (`stages::exp_binary64`).
const EXP2_TERMS: u32 = 24;
/// atanh series terms in s^2 (s^2 <= 0.0295: the first omitted term is below
/// 2^-61 for stage one, 2^-122 for stage two).
const LOG1_TERMS: u32 = 12;
const LOG2_TERMS: u32 = 24;
/// sin and cos series terms (|r| <= pi/4: below 2^-63 for stage one, 2^-112
/// for stage two).
const TRIG1_TERMS: u32 = 10;
const TRIG2_TERMS: u32 = 14;
/// Terms of stage two's erf series, `sum (2z^2)^k / (1 3 ... (2k+1))` (every
/// term positive): 89 reach 2^-106 of the sum at z = 4.25, past the largest
/// argument either function evaluates (6 / sqrt 2 = 4.243).
const KUMMER_TERMS: u32 = 96;
/// Stage two's erfc for z > 1/2: Laplace's continued fraction
/// `erfc z = e^(-z^2) / sqrt(pi) / (z + (1/2) / (z + (2/2) / (z + (3/2) / ...)))`,
/// every term positive, evaluated from a fixed depth back. Each row is the
/// least z it serves and its depth: the fraction converges faster as z grows,
/// and at each row's own z the measured truncation is below 2^-106 (2,804
/// levels at 1/2, 1,263 at 3/4, 721 at 1, 333 at 3/2, 196 at 2, 98 at 3, 63
/// at 4 and 37 at 6).
const LAPLACE_DEPTHS: [(f64, u32); 8] = [
    (6.0, 48),
    (4.0, 72),
    (3.0, 112),
    (2.0, 208),
    (1.5, 352),
    (1.0, 736),
    (0.75, 1_280),
    (0.0, 2_816),
];

/// The exact power of two 2^k, for |k| <= 1022.
fn pow2(k: i32) -> f64 {
    f64::from_bits(u64::from((k + 1023).cast_unsigned()) << 52)
}

/// An integer nearest to `v` (either neighbour of a half), for |v| < 2^30.
#[allow(
    clippy::cast_possible_truncation,
    reason = "callers bound |v| below 2^30, so the integer part fits"
)]
fn nearest(v: f64) -> i32 {
    (if v < 0.0 { v - 0.5 } else { v + 0.5 }) as i32
}

/// 1.5 * 2^52: adding it to a binary64 `v` with |v| < 2^51 rounds `v` to an
/// integer (to nearest, ties to even), which the sum holds exactly, in its
/// low significand bits as two's complement when |v| < 2^31.
const ROUND_SHIFT: f64 = f64::from_bits(0x4338_0000_0000_0000);

/// An integer nearest to `v` (ties to even), as a binary64 and as an
/// integer, for |v| < 2^31, with no conversion instruction: neither the
/// saturating `as` nor its range checks sit on the reduction's path.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the sum's low 32 bits are the integer, in two's complement, for |v| < 2^31"
)]
fn nearest_even(v: f64) -> (f64, i32) {
    let s = v + ROUND_SHIFT;
    (s - ROUND_SHIFT, (s.to_bits() as u32).cast_signed())
}

/// The magnitude of a binary64, by its bits.
fn abs64(v: f64) -> f64 {
    f64::from_bits(v.to_bits() & !(1 << 63))
}

/// The binary32 threshold at and above which a value rounds to infinity:
/// `f32::MAX` plus half its ulp, 2^128 - 2^103.
const OVERFLOW_MIDPOINT: f64 = f64::from_bits(0x47ef_ffff_f000_0000);

fn next_up(c: f32) -> f32 {
    f32::from_bits(c.to_bits() + 1)
}

fn next_down(c: f32) -> f32 {
    f32::from_bits(c.to_bits() - 1)
}

/// The rounding boundary above a nonnegative binary32 `c`, if there is one.
fn upper_boundary(c: f32) -> Option<f64> {
    if c.is_infinite() {
        None
    } else if c.to_bits() == f32::MAX.to_bits() {
        Some(OVERFLOW_MIDPOINT)
    } else {
        Some(f64::midpoint(f64::from(c), f64::from(next_up(c))))
    }
}

/// The rounding boundary below a nonnegative binary32 `c`, if there is one.
fn lower_boundary(c: f32) -> Option<f64> {
    if c.is_infinite() {
        Some(OVERFLOW_MIDPOINT)
    } else if c == 0.0 {
        None
    } else {
        Some(f64::midpoint(f64::from(next_down(c)), f64::from(c)))
    }
}

/// The correctly rounded binary32 of `v = hi + lo`, certified: `Some` only if
/// every value within `err` of `v` rounds to the same binary32, so the exact
/// value the evaluation approximates does too.
///
/// `hi` must be nonnegative (callers round a magnitude and restore the sign;
/// round-to-nearest-even is symmetric), `lo` at most half an ulp of `hi`, and
/// `err` an absolute bound on `|v - exact|`. `hi` rounds to some `c`; `v` can
/// leave `c`'s interval only across the boundary `hi` sits exactly on, by
/// `lo`'s sign, since `|lo|` is smaller than the distance from any other
/// binary64 to a binary32 rounding boundary. Each distance is required to
/// exceed twice `err`, plus 2^-52 of the gap for the roundings in measuring
/// it; a value too close to a boundary is not certified.
#[must_use]
pub fn round_certified(hi: f64, lo: f64, err: f64) -> Option<f32> {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the binary64-to-binary32 rounding is the operation certified"
    )]
    let c = hi as f32;
    let above = upper_boundary(c).map(|b| {
        let gap = b - hi;
        (gap - lo, 2.0 * err + abs64(gap) * BOUNDARY_SLACK)
    });
    let below = lower_boundary(c).map(|b| {
        let gap = hi - b;
        (gap + lo, 2.0 * err + abs64(gap) * BOUNDARY_SLACK)
    });
    let clear_above = above.is_none_or(|(d, margin)| d > margin);
    let clear_below = below.is_none_or(|(d, margin)| d > margin);
    if clear_above && clear_below {
        return Some(c);
    }
    if above.is_some_and(|(d, margin)| d < -margin) {
        return Some(next_up(c));
    }
    if below.is_some_and(|(d, margin)| d < -margin) {
        return Some(next_down(c));
    }
    None
}

/// Certify a signed value: round its magnitude, restore its sign.
fn certify_signed(v: Dd, relative: f64) -> Option<f32> {
    if v.hi < 0.0 {
        let m = v.neg();
        round_certified(m.hi, m.lo, m.hi * relative).map(|r| -r)
    } else {
        round_certified(v.hi, v.lo, v.hi * relative)
    }
}

/// The square root, correctly rounded, computed exactly with integers.
///
/// `x = m * 2^e` with `m` a 24-bit integer is rescaled to an even exponent
/// and a 47- or 48-bit integer whose integer square root `s` has exactly 24
/// bits; with `r = m - s^2`, the exact root exceeds `s + 1/2` exactly when
/// `r > s` (it can never equal it), so that decides the rounding. A negative
/// argument gives NaN, zeros keep their sign, +inf stays.
#[must_use]
pub fn sqrt(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    let bits = x.to_bits();
    let field = (bits >> 23) & 0xff;
    let fraction = bits & 0x007f_ffff;
    // x = m * 2^e, m an integer; a subnormal is normalised to 24 bits.
    let (mut m, mut e): (u64, i32) = if field == 0 {
        (u64::from(fraction), -149)
    } else {
        (u64::from(fraction | 0x0080_0000), field.cast_signed() - 150)
    };
    while m < 0x0080_0000 {
        m <<= 1;
        e -= 1;
    }
    // An even exponent, and m in [2^46, 2^48): its root has 24 bits.
    let shift = if e & 1 == 0 { 24 } else { 23 };
    let wide = m << shift;
    let even = e - shift;
    let mut s = isqrt(wide);
    if wide - s * s > s {
        s += 1;
    }
    let mut half = even >> 1;
    if s == 1 << 24 {
        s >>= 1;
        half += 1;
    }
    // s * 2^half with s in [2^23, 2^24): biased exponent half + 150, in
    // [1, 254] for every positive finite binary32.
    let biased = (half + 150).cast_unsigned();
    let significand = u32::try_from(s & 0x007f_ffff).unwrap_or(0);
    f32::from_bits((biased << 23) | significand)
}

/// The integer square root (the largest s with s^2 <= n), digit by digit.
fn isqrt(n: u64) -> u64 {
    let mut rest = n;
    let mut root = 0_u64;
    let mut bit = 1_u64 << 62;
    while bit > n {
        bit >>= 2;
    }
    while bit != 0 {
        if rest >= root + bit {
            rest -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root
}

/// e^x, correctly rounded.
///
/// # Errors
///
/// `NumericPrimitiveUnresolved` if neither stage certifies its result.
pub fn exp(x: f32) -> Result<f32, Refusal> {
    if x.is_nan() {
        return Ok(f32::NAN);
    }
    if x > EXP_SATURATION {
        return Ok(f32::INFINITY);
    }
    if x < -EXP_SATURATION {
        return Ok(0.0);
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    certify_signed(stages::exp_binary64(x), STAGE1_RELATIVE)
        .or_else(|| certify_signed(stages::exp_double_double(x), STAGE2_RELATIVE))
        .ok_or(Refusal::NumericPrimitiveUnresolved {
            primitive: Primitive::Exp,
            argument: x.to_bits(),
        })
}

/// ln(1 + x), correctly rounded.
///
/// # Errors
///
/// `NumericPrimitiveUnresolved` if neither stage certifies its result.
pub fn log1p(x: f32) -> Result<f32, Refusal> {
    if x.is_nan() || x < -1.0 {
        return Ok(f32::NAN);
    }
    if x.to_bits() == (-1.0_f32).to_bits() {
        return Ok(f32::NEG_INFINITY);
    }
    if x == 0.0 || x.is_infinite() {
        return Ok(x);
    }
    certify_signed(stages::log1p_binary64(x), STAGE1_RELATIVE)
        .or_else(|| certify_signed(stages::log1p_double_double(x), STAGE2_RELATIVE))
        .ok_or(Refusal::NumericPrimitiveUnresolved {
            primitive: Primitive::Log1p,
            argument: x.to_bits(),
        })
}

/// sin x, correctly rounded, for |x| <= 2^`TRIG_DOMAIN_LOG2`.
///
/// # Errors
///
/// `NumericPrimitiveUnresolved` past the domain, or if neither stage
/// certifies its result.
pub fn sin(x: f32) -> Result<f32, Refusal> {
    trig(x, Primitive::Sin)
}

/// cos x, correctly rounded, for |x| <= 2^`TRIG_DOMAIN_LOG2`.
///
/// # Errors
///
/// `NumericPrimitiveUnresolved` past the domain, or if neither stage
/// certifies its result.
pub fn cos(x: f32) -> Result<f32, Refusal> {
    trig(x, Primitive::Cos)
}

fn trig(x: f32, primitive: Primitive) -> Result<f32, Refusal> {
    let unresolved = Refusal::NumericPrimitiveUnresolved {
        primitive,
        argument: x.to_bits(),
    };
    if x.is_nan() || x.is_infinite() {
        return Ok(f32::NAN);
    }
    if f64::from(x.abs()) > pow2(TRIG_DOMAIN_LOG2.cast_signed()) {
        return Err(unresolved);
    }
    if x == 0.0 {
        return Ok(if primitive == Primitive::Sin { x } else { 1.0 });
    }
    certify_signed(stages::trig_binary64(x, primitive), STAGE1_RELATIVE)
        .or_else(|| certify_signed(stages::trig_double_double(x, primitive), STAGE2_RELATIVE))
        .ok_or(unresolved)
}

/// `1 / (1 + exp(-x))`, each operation rounded.
///
/// # Errors
///
/// As [`exp`].
pub fn sigmoid(x: f32) -> Result<f32, Refusal> {
    Ok(1.0 / (1.0 + exp(-x)?))
}

/// `x / (1 + exp(-x))`, each operation rounded.
///
/// # Errors
///
/// As [`exp`].
pub fn silu(x: f32) -> Result<f32, Refusal> {
    Ok(x / (1.0 + exp(-x)?))
}

/// `x` above [`SOFTPLUS_THRESHOLD`], else `log1p(exp(x))`.
///
/// # Errors
///
/// As [`exp`] and [`log1p`].
pub fn softplus(x: f32) -> Result<f32, Refusal> {
    if x > SOFTPLUS_THRESHOLD {
        Ok(x)
    } else {
        log1p(exp(x)?)
    }
}

/// erf x, correctly rounded.
///
/// Odd, by construction: the stages evaluate |x| and restore the sign, so
/// `erf(-x) = -erf(x)` for every x and a zero keeps its sign. NaN gives NaN,
/// +-inf gives +-1, and so does every |x| >= [`ERF_SATURATION`] (see there
/// why). A subnormal x keeps full relative accuracy: stage one's series is
/// `z P(z^2)` with z^2 >= 2^-298, far above binary64's least normal.
///
/// # Errors
///
/// `NumericPrimitiveUnresolved` if neither stage certifies its result.
pub fn erf(x: f32) -> Result<f32, Refusal> {
    if x.is_nan() {
        return Ok(f32::NAN);
    }
    if x == 0.0 {
        return Ok(x);
    }
    if x.abs() >= ERF_SATURATION {
        return Ok(if x < 0.0 { -1.0 } else { 1.0 });
    }
    certify_signed(stages::erf_binary64(x), STAGE1_RELATIVE)
        .or_else(|| certify_signed(stages::erf_double_double(x), STAGE2_RELATIVE))
        .ok_or(Refusal::NumericPrimitiveUnresolved {
            primitive: Primitive::Erf,
            argument: x.to_bits(),
        })
}

/// The erf form of GELU, `x (1 + erf(x / sqrt 2)) / 2`, correctly rounded as
/// one function (not as a sequence of binary32 operations).
///
/// NaN gives NaN, a zero keeps its sign, x >= [`GELU_SATURATION`] (+inf
/// included) gives x, and x <= -[`GELU_NEG_SATURATION`] (-inf included)
/// gives -0: every finite x below -15 rounds to -0, and -inf is its limit.
/// (`PyTorch`'s exact binary32 `F.gelu` evaluates `x * 0.5 * (1 + erf(x *
/// M_SQRT1_2))` as written, which by that formula gives -0 at -100 but NaN at
/// -inf, `-inf * 0`. The encoder refuses a NaN or infinite activation before
/// it reaches this function.)
///
/// For x < 0 the stages evaluate `x erfc(|x| / sqrt 2) / 2` with erfc taken
/// directly (stage one: `e^(-x^2/2)`, whose argument is exact, times a
/// polynomial for erfcx; stage two: Laplace's continued fraction), so the
/// result keeps full relative accuracy into the subnormals; at |x| < 2^-60 the
/// value is decided from its first two terms (see `GELU_TINY`'s
/// documentation): for example `gelu(2^-149)` is 2^-149, not the 0 a
/// binary32 `0.5 * x` would give.
///
/// # Errors
///
/// `NumericPrimitiveUnresolved` if neither stage certifies its result.
pub fn gelu(x: f32) -> Result<f32, Refusal> {
    if x.is_nan() {
        return Ok(f32::NAN);
    }
    if x == 0.0 || x >= GELU_SATURATION {
        return Ok(x);
    }
    if x <= -GELU_NEG_SATURATION {
        return Ok(-0.0);
    }
    let unresolved = Refusal::NumericPrimitiveUnresolved {
        primitive: Primitive::Gelu,
        argument: x.to_bits(),
    };
    if x.abs() < GELU_TINY {
        return stages::gelu_tiny(x).ok_or(unresolved);
    }
    certify_signed(stages::gelu_binary64(x), STAGE1_RELATIVE)
        .or_else(|| certify_signed(stages::gelu_double_double(x), STAGE2_RELATIVE))
        .ok_or(unresolved)
}

/// One stage's unrounded value of a primitive, as `(hi, lo)`, so that tests
/// can hold each stage to its claimed error. `None` for a stage other than
/// one or two, and for an argument the primitive answers without evaluating
/// (NaN, an infinity, a zero, past its saturation or reduction domain, or,
/// for gelu, below 2^-60, where its first two terms decide).
#[must_use]
pub fn stage_value(primitive: Primitive, stage: u32, x: f32) -> Option<(f64, f64)> {
    let evaluated = match primitive {
        Primitive::Exp => !(x.is_nan() || x == 0.0 || x.abs() > EXP_SATURATION),
        Primitive::Log1p => !(x.is_nan() || x == 0.0 || x <= -1.0 || x.is_infinite()),
        Primitive::Sin | Primitive::Cos => {
            !(x.is_nan() || x == 0.0 || f64::from(x.abs()) > pow2(TRIG_DOMAIN_LOG2.cast_signed()))
        }
        Primitive::Erf => !(x.is_nan() || x == 0.0 || x.abs() >= ERF_SATURATION),
        Primitive::Gelu => {
            !(x.is_nan()
                || x.abs() < GELU_TINY
                || x >= GELU_SATURATION
                || x <= -GELU_NEG_SATURATION)
        }
    };
    if !evaluated {
        return None;
    }
    let v = match (primitive, stage) {
        (Primitive::Exp, 1) => stages::exp_binary64(x),
        (Primitive::Exp, 2) => stages::exp_double_double(x),
        (Primitive::Log1p, 1) => stages::log1p_binary64(x),
        (Primitive::Log1p, 2) => stages::log1p_double_double(x),
        (Primitive::Sin | Primitive::Cos, 1) => stages::trig_binary64(x, primitive),
        (Primitive::Sin | Primitive::Cos, 2) => stages::trig_double_double(x, primitive),
        (Primitive::Erf, 1) => stages::erf_binary64(x),
        (Primitive::Erf, 2) => stages::erf_double_double(x),
        (Primitive::Gelu, 1) => stages::gelu_binary64(x),
        (Primitive::Gelu, 2) => stages::gelu_double_double(x),
        _ => return None,
    };
    Some((v.hi, v.lo))
}

/// The two evaluation stages of each primitive, defined only for the
/// arguments the public primitives pass them.
mod stages {
    use super::erf_coefficients::{
        ERF_SMALL, ERFCX_A, ERFCX_B, ERFCX_C, ERFCX_D, EXP_TAYLOR, FRAC_1_SQRT_2_DD, INV_SQRT_2PI,
        INV_SQRT_PI_DD, TWO_OVER_SQRT_PI_DD, V_CENTER,
    };
    use super::exp_table::two_to_the_sixtyfourths;
    use super::{
        Dd, ERF_SERIES_LIMIT, EXP2_TERMS, GELU_TINY_RELATIVE, INV_LN2, INV_LN2_64, KUMMER_TERMS,
        LAPLACE_DEPTHS, LN2, LN2_64_HI, LN2_64_LO, LN2_HI32, LN2_LO32, LN2_LO32_REST, LOG1_TERMS,
        LOG2_TERMS, PIO2_1, PIO2_2, PIO2_3, PIO2_3T, PIO2_Q1, PIO2_Q2, PIO2_Q3, Primitive, SQRT2,
        TRIG1_TERMS, TRIG2_TERMS, TWO_OVER_PI, abs64, nearest, nearest_even, pow2, round_certified,
        two_prod, two_sum,
    };

    /// Stage one of exp, in binary64, from a table of 2^(j/64) and a
    /// polynomial, with no division.
    ///
    /// `x = (64 m + j) ln2/64 + r`, with `k = 64 m + j` nearest to
    /// `64 x / ln2` (ties to even; |k| <= 13,850, so |m| <= 217, and
    /// `0 <= j < 64`) and `|r| <= ln2/128 + 2^-24`. `k * LN2_64_HI` is exact
    /// (32 significant bits times 14), and so is its subtraction from `x`:
    /// when `k != 0`, `|x| > 2^-8`, so both are multiples of 2^-38, and their
    /// difference is below 2^-7. `k * LN2_64_LO` errs by under 2^-77 and the
    /// last subtraction by under 2^-60.5. `e^r - 1` is taken as
    /// `p = r + r^2 ((1/2 + r/6) + r^2 (1/24 + r/120))`, whose truncation is
    /// below 2^-54.6 and whose roundings stay below 2^-60, relative to e^r.
    /// The table's entry `T` errs by at most 2^-53 and `T + T p` rounds once
    /// more (2^-53; the product's own rounding is below 2^-59), so the whole
    /// stays within 2^-51.5 of e^x, against the 2^-44 claimed. `T` is scaled
    /// by `2^m` before the sum, which is exact and moves no rounding after
    /// it (the least nonzero `T p` is above 2^-320, far from binary64's
    /// subnormals), and takes the scaling off the chain of dependent
    /// operations.
    ///
    /// Before spec this stage nested fourteen Taylor terms on
    /// `|r| <= ln2/2`, a dependent division in each. Every result of
    /// [`super::exp`] is unchanged, for all 2^32 arguments, and so is the set
    /// of arguments it defers to stage two (`tests/exp_exhaustive.rs`).
    pub(super) fn exp_binary64(x: f32) -> Dd {
        let [_, _, c2, c3, c4, c5, ..] = EXP_TAYLOR;
        let xf = f64::from(x);
        let (kf, k) = nearest_even(xf * INV_LN2_64);
        let r = (xf - kf * LN2_64_HI) - kf * LN2_64_LO;
        let r2 = r * r;
        let expm1 = r + r2 * ((c2 + r * c3) + r2 * (c4 + r * c5));
        let scaled = two_to_the_sixtyfourths(k) * pow2(k >> 6);
        Dd::of(scaled + scaled * expm1)
    }

    /// Stage two of exp, in double-double: the same reduction with ln 2
    /// carried to 2^-138 (`k` times it is formed exactly), then 24 nested
    /// Taylor terms in double-double.
    pub(super) fn exp_double_double(x: f32) -> Dd {
        let xf = f64::from(x);
        let k = nearest(xf * INV_LN2);
        let kf = f64::from(k);
        let r = Dd::of(xf - kf * LN2_HI32)
            .sub(two_prod(kf, LN2_LO32))
            .sub(Dd::of(kf * LN2_LO32_REST));
        let one = Dd::of(1.0);
        let mut t = one;
        for n in (1..=EXP2_TERMS).rev() {
            t = one.add(r.mul(t).div(Dd::of(f64::from(n))));
        }
        t.scale(pow2(k))
    }

    /// `u = 2^k m` with `m` in [sqrt(1/2), sqrt 2], for a positive normal
    /// binary64 `u`.
    fn reduce_log(u: f64) -> (i32, f64) {
        let bits = u.to_bits();
        let mut k = i32::try_from((bits >> 52) & 0x7ff).unwrap_or(0) - 1023;
        let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023 << 52));
        if m > SQRT2 {
            m *= 0.5;
            k += 1;
        }
        (k, m)
    }

    /// `sum s2^n / (2n + 1)` for n below `terms`, nested, in binary64.
    fn atanh_series(s2: f64, terms: u32) -> f64 {
        let mut p = 0.0;
        for n in (0..terms).rev() {
            p = 1.0 / f64::from(2 * n + 1) + s2 * p;
        }
        p
    }

    /// Stage one of log1p, in binary64.
    ///
    /// Near zero (|x| < 1/4) `log1p(x) = 2 atanh(s)` with `s = x / (2 + x)`,
    /// which keeps full relative accuracy for the smallest x; elsewhere
    /// `u = 1 + x` (exact for |x| < 2^28, else within 2^-53 of it, which the
    /// result's magnitude, at least 0.22, absorbs), `u = 2^k m`,
    /// `ln u = k ln2 + 2 atanh((m - 1)/(m + 1))`, with no cancellation since
    /// `k ln2` and `ln m` share a sign or |ln m| < |k ln2| / 2.
    pub(super) fn log1p_binary64(x: f32) -> Dd {
        let xf = f64::from(x);
        if abs64(xf) < 0.25 {
            let s = xf / (2.0 + xf);
            return Dd::of(2.0 * s * atanh_series(s * s, LOG1_TERMS));
        }
        let (k, m) = reduce_log(1.0 + xf);
        let s = (m - 1.0) / (m + 1.0);
        let kf = f64::from(k);
        Dd::of(kf * LN2_HI32 + (kf * LN2_LO32 + 2.0 * s * atanh_series(s * s, LOG1_TERMS)))
    }

    /// Stage two of log1p, in double-double: the same two forms, with
    /// `1 + x` and `2 + x` formed exactly and 24 series terms.
    pub(super) fn log1p_double_double(x: f32) -> Dd {
        let xf = f64::from(x);
        let one = Dd::of(1.0);
        let (k, s) = if abs64(xf) < 0.25 {
            (0, Dd::of(xf).div(two_sum(2.0, xf)))
        } else {
            let u = two_sum(1.0, xf);
            let (k, _) = reduce_log(u.hi);
            let mut m = u.scale(pow2(-k));
            let mut k = k;
            // reduce_log's m and this one share the high part's scaling; a
            // low part can carry the value past sqrt 2 only by an ulp, which
            // the series' range absorbs.
            if m.hi > SQRT2 {
                m = m.scale(0.5);
                k += 1;
            }
            (k, m.sub(one).div(m.add(one)))
        };
        let s2 = s.mul(s);
        let mut p = Dd::of(0.0);
        for n in (0..LOG2_TERMS).rev() {
            p = one.div(Dd::of(f64::from(2 * n + 1))).add(s2.mul(p));
        }
        let atanh = s.mul_f64(2.0).mul(p);
        if k == 0 {
            atanh
        } else {
            LN2.mul_f64(f64::from(k)).add(atanh)
        }
    }

    /// sin r and cos r on |r| <= pi/4 by their nested series, in binary64.
    fn sin_series(r: f64) -> f64 {
        let r2 = r * r;
        let mut t = 1.0;
        for m in (1..=TRIG1_TERMS).rev() {
            t = 1.0 - r2 * t / f64::from((2 * m) * (2 * m + 1));
        }
        r * t
    }

    fn cos_series(r: f64) -> f64 {
        let r2 = r * r;
        let mut t = 1.0;
        for m in (1..=TRIG1_TERMS).rev() {
            t = 1.0 - r2 * t / f64::from((2 * m - 1) * (2 * m));
        }
        t
    }

    fn sin_series_dd(r: Dd) -> Dd {
        let r2 = r.mul(r);
        let one = Dd::of(1.0);
        let mut t = one;
        for m in (1..=TRIG2_TERMS).rev() {
            t = one.sub(r2.mul(t).div(Dd::of(f64::from((2 * m) * (2 * m + 1)))));
        }
        r.mul(t)
    }

    fn cos_series_dd(r: Dd) -> Dd {
        let r2 = r.mul(r);
        let one = Dd::of(1.0);
        let mut t = one;
        for m in (1..=TRIG2_TERMS).rev() {
            t = one.sub(r2.mul(t).div(Dd::of(f64::from((2 * m - 1) * (2 * m)))));
        }
        t
    }

    /// Which series, and its sign, for quadrant `n mod 4`.
    fn quadrant(n: i32, primitive: Primitive) -> (bool, bool) {
        // (use the sine series, negate)
        let q = n.rem_euclid(4);
        match (primitive, q) {
            (Primitive::Cos, 0) | (Primitive::Sin, 1) => (false, false),
            (Primitive::Cos, 1) | (Primitive::Sin, 2) => (true, true),
            (Primitive::Cos, 2) | (Primitive::Sin, 3) => (false, true),
            _ => (true, false),
        }
    }

    /// Stage one of sin or cos, in binary64.
    ///
    /// `x = n pi/2 + r` with fdlibm's four-part pi/2: for |x| <= 2^16, |n| <
    /// 2^16, `n` times each of the first three parts is exact, the first
    /// subtraction is exact (Sterbenz), and what remains errs by under 2^-120
    /// absolutely, against |r| > 2^-40 for every binary32 in the domain.
    /// The series truncate below 2^-63.
    pub(super) fn trig_binary64(x: f32, primitive: Primitive) -> Dd {
        let xf = f64::from(x);
        let n = nearest(xf * TWO_OVER_PI);
        let nf = f64::from(n);
        let r = (((xf - nf * PIO2_1) - nf * PIO2_2) - nf * PIO2_3) - nf * PIO2_3T;
        let (sine, negate) = quadrant(n, primitive);
        let v = if sine { sin_series(r) } else { cos_series(r) };
        Dd::of(if negate { -v } else { v })
    }

    /// Stage two of sin or cos, in double-double: pi/2 to 2^-160, each
    /// product formed exactly, and fourteen-term series.
    pub(super) fn trig_double_double(x: f32, primitive: Primitive) -> Dd {
        let xf = f64::from(x);
        let n = nearest(xf * TWO_OVER_PI);
        let nf = f64::from(n);
        let r = Dd::of(xf)
            .sub(two_prod(nf, PIO2_Q1))
            .sub(two_prod(nf, PIO2_Q2))
            .sub(Dd::of(nf * PIO2_Q3));
        let (sine, negate) = quadrant(n, primitive);
        let v = if sine {
            sin_series_dd(r)
        } else {
            cos_series_dd(r)
        };
        if negate { v.neg() } else { v }
    }

    /// A polynomial, lowest coefficient first, at `s`, by Horner's rule.
    fn horner(coefficients: &[f64], s: f64) -> f64 {
        coefficients.iter().rev().fold(0.0, |acc, c| acc * s + c)
    }

    /// e^t for a binary64 `t` in [-113, 0] that is `-x^2` or `-x^2 / 2` for
    /// a binary32 x, in binary64.
    ///
    /// `t = k ln2 + r` with `k` nearest to `t / ln2` (`|k| <= 163`) and
    /// `|r| <= ln2/2`, by the two parts of ln 2 that [`exp_double_double`]
    /// also takes. The subtraction `t - k LN2_HI32` is exact: whenever
    /// `k != 0`, `|x| > 1/2`, so `t` is a multiple of 2^-49 and `k LN2_HI32`
    /// (exact, 40 bits) one of 2^-32, and their difference, below 1/2, has
    /// at most 48 significant bits. `k LN2_LO32` errs by under 2^-77
    /// absolutely. The Taylor polynomial `sum r^n / n!` to n = 13 truncates
    /// below 2^-57.8 (|r| <= 0.3466) and Horner's rule rounds a few units of
    /// 2^-53, damped by `r`; the scaling by `2^k` is exact.
    fn exp_minus_binary64(t: f64) -> f64 {
        let k = nearest(t * INV_LN2);
        let kf = f64::from(k);
        let r = (t - kf * LN2_HI32) - kf * LN2_LO32;
        horner(&EXP_TAYLOR, r) * pow2(k)
    }

    /// erfcx(z) = e^(z^2) erfc(z) for z in (1/2, 11], in binary64: the
    /// generated polynomials, each within 2^-53 of erfcx with its binary64
    /// coefficients evaluated exactly, Horner's rule adding a few units of
    /// 2^-53 (every shifted variable `s` is formed exactly, by Sterbenz, and
    /// `|s| <= 3/4`; above 4, `u = 1/z` and `u^2` add three roundings, and
    /// `z erfcx(z)` moves by under 3% of a relative change in `u^2`).
    fn erfcx_binary64(z: f64) -> f64 {
        if z < 1.5 {
            horner(&ERFCX_A, z - 1.0)
        } else if z < 2.5 {
            horner(&ERFCX_B, z - 2.0)
        } else if z < 4.0 {
            horner(&ERFCX_C, z - 3.25)
        } else {
            let u = 1.0 / z;
            u * horner(&ERFCX_D, u * u - V_CENTER)
        }
    }

    /// Stage one of erf, in binary64, for 0 < |x| < 4.
    ///
    /// With `z = |x|` and `z^2` exact (48 bits): for z <= 1/2, `z P(z^2)`
    /// (P within 2^-55.6 with its binary64 coefficients, a few roundings of
    /// 2^-53); above, `1 - e^(-z^2) erfcx(z)`, where `erfc z < 0.4795` and
    /// `erf z > 0.52`, so erfc's relative error (about 2^-51) reaches erf at
    /// most at its own size. The sign is restored last.
    pub(super) fn erf_binary64(x: f32) -> Dd {
        let z = f64::from(x.abs());
        let s = z * z;
        let v = if z <= ERF_SERIES_LIMIT {
            z * horner(&ERF_SMALL, s)
        } else {
            1.0 - exp_minus_binary64(-s) * erfcx_binary64(z)
        };
        Dd::of(if x < 0.0 { -v } else { v })
    }

    /// Stage one of gelu, in binary64, for 2^-60 <= |x| and -15 < x < 6.
    ///
    /// `z^2 = x^2 / 2` is exact; `z = |x| / sqrt 2` is rounded once (2^-52.4
    /// with the constant's own rounding), and only `z P(z^2)` and erfcx see
    /// it, each moving by at most its own relative change. For x >= 0 the
    /// factor is `1 + erf z` (z <= 1/2) or `2 - erfc z`, both in [1, 2]: no
    /// cancellation. For x < 0 it is `1 - erf z` (z <= 1/2, at least 0.4795)
    /// or `e^(-x^2/2) erfcx(z)` (erfc itself, never `1 - erf`), so a deep
    /// negative tail keeps its relative accuracy down to the subnormals.
    /// Then `x / 2` times the factor, two roundings.
    pub(super) fn gelu_binary64(x: f32) -> Dd {
        let xf = f64::from(x);
        let s = 0.5 * (xf * xf);
        let z = abs64(xf) * FRAC_1_SQRT_2_DD.hi;
        let factor = if z <= ERF_SERIES_LIMIT {
            let e = z * horner(&ERF_SMALL, s);
            if xf < 0.0 { 1.0 - e } else { 1.0 + e }
        } else {
            let c = exp_minus_binary64(-s) * erfcx_binary64(z);
            if xf < 0.0 { c } else { 2.0 - c }
        };
        Dd::of(0.5 * xf * factor)
    }

    /// e^t in double-double for a binary64 `t` in [-113, 0] that is `-x^2` or
    /// `-x^2 / 2` for a binary32 x: [`exp_double_double`]'s reduction (its
    /// first subtraction exact, as in [`exp_minus_binary64`]) and its 24
    /// nested Taylor terms.
    fn exp_minus_double_double(t: f64) -> Dd {
        let k = nearest(t * INV_LN2);
        let kf = f64::from(k);
        let r = Dd::of(t - kf * LN2_HI32)
            .sub(two_prod(kf, LN2_LO32))
            .sub(Dd::of(kf * LN2_LO32_REST));
        let one = Dd::of(1.0);
        let mut p = one;
        for n in (1..=EXP2_TERMS).rev() {
            p = one.add(r.mul(p).div(Dd::of(f64::from(n))));
        }
        p.scale(pow2(k))
    }

    /// erf z in double-double for 0 < z <= 4.25, given `s = z^2` exactly:
    /// `(2 / sqrt pi) e^(-z^2) z sum (2z^2)^k / (1 3 ... (2k+1))` to
    /// `KUMMER_TERMS` terms, nested from the last, every term positive (no
    /// cancellation; `2s` is exact).
    fn erf_kummer(z: Dd, s: f64) -> Dd {
        let q = 2.0 * s;
        let one = Dd::of(1.0);
        let mut sum = one;
        for k in (1..KUMMER_TERMS).rev() {
            sum = one.add(sum.mul_f64(q).div(Dd::of(f64::from(2 * k + 1))));
        }
        TWO_OVER_SQRT_PI_DD
            .mul(exp_minus_double_double(-s))
            .mul(z)
            .mul(sum)
    }

    /// erfc z in double-double for 1/2 < z <= 11, given `s = z^2` exactly:
    /// Laplace's continued fraction from the depth `LAPLACE_DEPTHS` gives
    /// for z, every partial value positive.
    fn erfc_laplace(z: Dd, s: f64) -> Dd {
        let depth = LAPLACE_DEPTHS
            .iter()
            .find(|(from, _)| z.hi >= *from)
            .map_or(0, |(_, depth)| *depth);
        let mut f = z;
        for k in (1..=depth).rev() {
            f = z.add(Dd::of(f64::from(k) * 0.5).div(f));
        }
        exp_minus_double_double(-s).mul(INV_SQRT_PI_DD).div(f)
    }

    /// Stage two of erf, in double-double, for 0 < |x| < 4: the series on
    /// `z = |x|` (exact), the sign restored last.
    pub(super) fn erf_double_double(x: f32) -> Dd {
        let z = f64::from(x.abs());
        let v = erf_kummer(Dd::of(z), z * z);
        if x < 0.0 { v.neg() } else { v }
    }

    /// Stage two of gelu, in double-double, for 2^-60 <= |x| and -15 < x < 6:
    /// `z = |x| / sqrt 2` from the double-double constant, `z^2 = x^2 / 2`
    /// exact; the factor is `1 + erf z` (x > 0), `1 - erf z` (x < 0, z <=
    /// 1/2, at least 0.4795) or erfc z from the continued fraction (x < 0,
    /// z > 1/2, never `1 - erf`); then times x, then halved exactly.
    pub(super) fn gelu_double_double(x: f32) -> Dd {
        let xf = f64::from(x);
        let s = 0.5 * (xf * xf);
        let z = FRAC_1_SQRT_2_DD.mul_f64(abs64(xf));
        let one = Dd::of(1.0);
        let factor = if xf > 0.0 {
            one.add(erf_kummer(z, s))
        } else if z.hi <= ERF_SERIES_LIMIT {
            one.sub(erf_kummer(z, s))
        } else {
            erfc_laplace(z, s)
        };
        factor.mul_f64(xf).scale(0.5)
    }

    /// gelu x for 0 < |x| < 2^-60, from `x/2` (exact) and `x^2 / sqrt(2 pi)`
    /// (positive, within 2^-52 of the second term, and below 2^-60 of the
    /// first, so under half its ulp), certified with an error bound of 2^-40
    /// of the second term (the terms omitted are below 2^-118 of it). When
    /// `x/2` is a binary32 rounding boundary the second term's sign decides,
    /// otherwise `x/2` is a binary32 and is the result.
    pub(super) fn gelu_tiny(x: f32) -> Option<f32> {
        let xf = f64::from(x);
        let half = 0.5 * xf;
        let bend = xf * xf * INV_SQRT_2PI;
        let err = bend * GELU_TINY_RELATIVE;
        if xf < 0.0 {
            round_certified(-half, -bend, err).map(|r| -r)
        } else {
            round_certified(half, bend, err)
        }
    }
}

/// The certification rule on values no binary32 argument of erf or gelu
/// reaches: their stage one rounds every argument it defers correctly
/// anyway (or sits within 2^-52 of a boundary, where any margin defers), so
/// a shrunken margin would change none of their results.
#[cfg(test)]
mod tests {
    use super::{STAGE1_RELATIVE, STAGE2_RELATIVE, certify_signed};
    use crate::dd::Dd;

    /// A value 2^-50 above the rounding boundary 1 + 2^-24 (between the
    /// binary32s 1 and 1 + 2^-23) is within twice stage one's 2^-44 claim
    /// of it, so stage one refuses it while stage two's 2^-90 rounds it up;
    /// one 2^-40 above is clear under either. Both signs.
    #[test]
    fn certify_signed_refuses_a_value_within_its_claim_of_a_boundary() {
        let near = Dd {
            hi: f64::from_bits(0x3ff0_0000_1000_0004),
            lo: 0.0,
        };
        let clear = Dd {
            hi: f64::from_bits(0x3ff0_0000_1000_1000),
            lo: 0.0,
        };
        let up = 0x3f80_0001_u32;
        let down = 0xbf80_0001_u32;
        let bits = |v: Dd, relative: f64| certify_signed(v, relative).map(f32::to_bits);
        assert_eq!(bits(near, STAGE1_RELATIVE), None);
        assert_eq!(bits(near.neg(), STAGE1_RELATIVE), None);
        assert_eq!(bits(near, STAGE2_RELATIVE), Some(up));
        assert_eq!(bits(near.neg(), STAGE2_RELATIVE), Some(down));
        assert_eq!(bits(clear, STAGE1_RELATIVE), Some(up));
        assert_eq!(bits(clear.neg(), STAGE1_RELATIVE), Some(down));
    }
}
