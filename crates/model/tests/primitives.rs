//! The profile's primitives: correctly rounded against vectors an independent
//! implementation computed to 64+ decimal digits (`oracle/mod.rs`; erf and
//! GELU, spec, to 90+ in `oracle/erf_gelu.rs`), each
//! evaluation stage held to its claimed error over sweeps, the certification
//! at its boundaries, the exact square root, and every special value.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    reason = "test vectors and sweeps"
)]

mod oracle;

use redeye_model::head_primitives::gelu_erf_reference;
use redeye_model::prim::{
    self, ERF_SATURATION, GELU_NEG_SATURATION, GELU_SATURATION, Primitive, STAGE1_RELATIVE,
    STAGE2_RELATIVE, round_certified, stage_value,
};
use redeye_model::refusal::Refusal;
const fn mix64(state: u64) -> u64 {
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn bits(r: Result<f32, Refusal>) -> u32 {
    r.unwrap().to_bits()
}

fn check_table(name: &str, table: &[(u32, u32)], f: impl Fn(f32) -> Result<f32, Refusal>) {
    assert!(
        table.len() > 500,
        "{name}: the table is the oracle's, not empty"
    );
    let mut wrong = Vec::new();
    for (x, want) in table {
        let got = bits(f(f32::from_bits(*x)));
        if got != *want {
            wrong.push((*x, got, *want));
        }
    }
    assert!(
        wrong.is_empty(),
        "{name}: {} of {} differ, first {:08x?}",
        wrong.len(),
        table.len(),
        &wrong[..wrong.len().min(5)]
    );
}

#[test]
fn exp_is_correctly_rounded_on_the_oracle_vectors() {
    check_table("exp", oracle::EXP, prim::exp);
}

#[test]
fn log1p_is_correctly_rounded_on_the_oracle_vectors() {
    check_table("log1p", oracle::LOG1P, prim::log1p);
}

#[test]
fn sin_is_correctly_rounded_on_the_oracle_vectors() {
    check_table("sin", oracle::SIN, prim::sin);
}

#[test]
fn cos_is_correctly_rounded_on_the_oracle_vectors() {
    check_table("cos", oracle::COS, prim::cos);
}

#[test]
fn erf_is_correctly_rounded_on_the_oracle_vectors() {
    check_table("erf", oracle::erf_gelu::ERF, prim::erf);
}

#[test]
fn gelu_is_correctly_rounded_on_the_oracle_vectors() {
    check_table("gelu", oracle::erf_gelu::GELU, prim::gelu);
}

#[test]
fn sqrt_is_correctly_rounded_on_the_oracle_vectors() {
    check_table("sqrt", oracle::SQRT, |x| Ok(prim::sqrt(x)));
}

/// The rounding boundaries of `s` (binary32), exact in binary64, and their
/// squares, exact in binary64 too (25-bit numbers): `s` is the correctly
/// rounded root of `x` exactly when `x` lies strictly between the squares.
fn sqrt_is_exact_for(x: f32) {
    let s = prim::sqrt(x);
    assert!(s.is_finite() && s > 0.0, "sqrt({x:e}) = {s:e}");
    let below = f64::midpoint(f64::from(f32::from_bits(s.to_bits() - 1)), f64::from(s));
    let above = f64::midpoint(f64::from(s), f64::from(f32::from_bits(s.to_bits() + 1)));
    let xf = f64::from(x);
    assert!(
        below * below < xf && xf < above * above,
        "sqrt({:08x}) = {:08x}",
        x.to_bits(),
        s.to_bits()
    );
}

#[test]
fn sqrt_brackets_its_argument_exactly_over_a_sweep() {
    for i in 0..300_000_u64 {
        let b = (mix64(i) as u32) & 0x7fff_ffff;
        let x = f32::from_bits(b);
        if x.is_finite() && x > 0.0 {
            sqrt_is_exact_for(x);
        }
    }
    for b in [
        1_u32,
        2,
        3,
        0x007f_ffff,
        0x0080_0000,
        0x0080_0001,
        0x7f7f_ffff,
        0x3f80_0000,
        0x4000_0000,
        // 1 + 2^-23 and 2 + 2^-22: the integer root's remainder equals the
        // root, the closest a binary32 comes to a tie (it rounds down).
        0x3f80_0001,
        0x4000_0001,
        0x3f7f_ffff,
    ] {
        sqrt_is_exact_for(f32::from_bits(b));
    }
    assert_eq!(prim::sqrt(f32::from_bits(0x3f80_0001)), 1.0);
}

#[test]
fn sqrt_special_values() {
    assert!(prim::sqrt(-1.0).is_nan());
    assert!(prim::sqrt(f32::NAN).is_nan());
    assert!(prim::sqrt(f32::NEG_INFINITY).is_nan());
    assert_eq!(prim::sqrt(-0.0).to_bits(), (-0.0_f32).to_bits());
    assert_eq!(prim::sqrt(0.0).to_bits(), 0);
    assert_eq!(prim::sqrt(f32::INFINITY), f32::INFINITY);
    assert_eq!(prim::sqrt(4.0), 2.0);
    assert_eq!(prim::sqrt(0.25), 0.5);
    // The least subnormal: 2^-149, root 2^-74.5.
    assert_eq!(prim::sqrt(f32::from_bits(1)).to_bits(), 0x1a35_04f3);
}

#[test]
fn special_values_of_the_rounded_primitives() {
    assert!(prim::exp(f32::NAN).unwrap().is_nan());
    assert_eq!(prim::exp(f32::INFINITY).unwrap(), f32::INFINITY);
    assert_eq!(prim::exp(f32::NEG_INFINITY).unwrap().to_bits(), 0);
    assert_eq!(prim::exp(0.0).unwrap(), 1.0);
    assert_eq!(prim::exp(-0.0).unwrap(), 1.0);
    assert_eq!(prim::exp(150.5).unwrap(), f32::INFINITY);
    assert_eq!(prim::exp(-150.5).unwrap().to_bits(), 0);
    // e^88.72284 overflows binary32; e^-103.97 is the least subnormal's half.
    assert_eq!(prim::exp(88.72284).unwrap(), f32::INFINITY);
    assert_eq!(prim::exp(-104.0).unwrap().to_bits(), 0);
    // e^-103 is 1.32 x 2^-149, e^-102 is 3.59 x 2^-149: subnormals, kept.
    assert_eq!(prim::exp(-103.0).unwrap().to_bits(), 1);
    assert_eq!(prim::exp(-102.0).unwrap().to_bits(), 4);

    assert_eq!(prim::log1p(-1.0).unwrap(), f32::NEG_INFINITY);
    assert!(prim::log1p(-1.5).unwrap().is_nan());
    assert!(prim::log1p(f32::NAN).unwrap().is_nan());
    assert_eq!(prim::log1p(f32::INFINITY).unwrap(), f32::INFINITY);
    assert_eq!(prim::log1p(-0.0).unwrap().to_bits(), (-0.0_f32).to_bits());
    // log1p(x) = x for the least subnormal: the subnormal is kept.
    assert_eq!(prim::log1p(f32::from_bits(1)).unwrap().to_bits(), 1);

    assert_eq!(prim::sin(-0.0).unwrap().to_bits(), (-0.0_f32).to_bits());
    assert_eq!(prim::cos(-0.0).unwrap(), 1.0);
    assert!(prim::sin(f32::INFINITY).unwrap().is_nan());
    assert!(prim::cos(f32::NAN).unwrap().is_nan());
    assert!(prim::cos(65_536.0).is_ok());
    for x in [65_537.0_f32, -65_537.0, 1.0e10] {
        assert_eq!(
            prim::sin(x),
            Err(Refusal::NumericPrimitiveUnresolved {
                primitive: Primitive::Sin,
                argument: x.to_bits()
            })
        );
        assert_eq!(
            prim::cos(x),
            Err(Refusal::NumericPrimitiveUnresolved {
                primitive: Primitive::Cos,
                argument: x.to_bits()
            })
        );
    }
}

#[test]
fn composites_are_their_fixed_sequences() {
    for x in [
        -30.0_f32, -2.5, -0.0, 0.0, 0.75, 3.0, 19.5, 20.0, 20.000_002, 90.0,
    ] {
        let e = prim::exp(-x).unwrap();
        assert_eq!(
            prim::sigmoid(x).unwrap().to_bits(),
            (1.0 / (1.0 + e)).to_bits()
        );
        assert_eq!(prim::silu(x).unwrap().to_bits(), (x / (1.0 + e)).to_bits());
        let want = if x > 20.0 {
            x
        } else {
            prim::log1p(prim::exp(x).unwrap()).unwrap()
        };
        assert_eq!(prim::softplus(x).unwrap().to_bits(), want.to_bits());
    }
    assert_eq!(prim::sigmoid(0.0).unwrap(), 0.5);
    assert_eq!(prim::silu(-200.0).unwrap(), 0.0);
    assert_eq!(prim::softplus(20.000_002).unwrap(), 20.000_002);
}

/// Arguments for a sweep: random bits shaped into the primitive's domain;
/// for erf and gelu, every other one uniform over the whole range they
/// evaluate instead, where their regions and seams are.
fn sweep(primitive: Primitive, n: u64) -> impl Iterator<Item = f32> {
    (0..n).filter_map(move |i| {
        let r = mix64(i ^ 0x5eed);
        let exponent_span = match primitive {
            Primitive::Exp => 134,
            Primitive::Log1p => 254,
            Primitive::Sin | Primitive::Cos => 143,
            // Every binade below 4 and 16.
            Primitive::Erf => 129,
            Primitive::Gelu => 131,
        };
        let field = (r >> 40) as u32 % exponent_span;
        let mut x = f32::from_bits(((r as u32) & 0x807f_ffff) | (field << 23));
        if i % 2 == 1 && matches!(primitive, Primitive::Erf | Primitive::Gelu) {
            let (lo, hi) = if primitive == Primitive::Erf {
                (-4.0, 4.0)
            } else {
                (-15.0, 6.0)
            };
            let u = (r >> 11) as f64 / (1_u64 << 53) as f64;
            x = (lo + (hi - lo) * u) as f32;
        }
        stage_value(primitive, 1, x).map(|_| x)
    })
}

/// Stage one's value stays within its claimed error of stage two's (whose
/// own error is 2^-46 times smaller), and wherever stage one certifies a
/// result, stage two certifies the same one.
fn stages_agree(primitive: Primitive) {
    let mut certified = 0_u32;
    let mut deferred = 0_u32;
    for x in sweep(primitive, 120_000) {
        let (h1, l1) = stage_value(primitive, 1, x).unwrap();
        let (h2, l2) = stage_value(primitive, 2, x).unwrap();
        let v = h2 + l2;
        let err = (h1 + l1 - h2) - l2;
        assert!(
            err.abs() <= STAGE1_RELATIVE * v.abs(),
            "{primitive:?}({:08x}): stage one {h1:e} vs {v:e}",
            x.to_bits()
        );
        let sign = |r: Option<f32>, neg: bool| r.map(|f| if neg { -f } else { f });
        let one = sign(
            round_certified(h1.abs(), 0.0, h1.abs() * STAGE1_RELATIVE),
            h1 < 0.0,
        );
        let (mh, ml) = if h2 < 0.0 { (-h2, -l2) } else { (h2, l2) };
        let two = sign(round_certified(mh, ml, mh * STAGE2_RELATIVE), h2 < 0.0);
        assert!(
            two.is_some(),
            "{primitive:?}({:08x}): stage two uncertified",
            x.to_bits()
        );
        if let Some(r) = one {
            certified += 1;
            assert_eq!(
                Some(r.to_bits()),
                two.map(f32::to_bits),
                "{primitive:?}({:08x})",
                x.to_bits()
            );
        } else {
            deferred += 1;
        }
    }
    assert!(
        certified > 40_000 && certified > 1_000 * deferred,
        "{primitive:?}: {certified} certified at stage one, {deferred} deferred"
    );
}

#[test]
fn exp_stages_agree() {
    stages_agree(Primitive::Exp);
}

#[test]
fn log1p_stages_agree() {
    stages_agree(Primitive::Log1p);
}

#[test]
fn sin_stages_agree() {
    stages_agree(Primitive::Sin);
}

#[test]
fn cos_stages_agree() {
    stages_agree(Primitive::Cos);
}

#[test]
fn erf_stages_agree() {
    stages_agree(Primitive::Erf);
}

#[test]
fn gelu_stages_agree() {
    stages_agree(Primitive::Gelu);
}

/// Whether erf or gelu evaluates `x` in its stages, by the documented rule:
/// erf every finite nonzero |x| < 4; gelu every 2^-60 <= |x| with -15 < x < 6.
fn evaluated(primitive: Primitive, x: f32) -> bool {
    match primitive {
        Primitive::Erf => x.is_finite() && x != 0.0 && x.abs() < 4.0,
        _ => x.abs() >= f32::from_bits(0x2180_0000) && x > -15.0 && x < 6.0,
    }
}

/// Certify one stage's value alone, as `prim` does: magnitude, then sign.
fn certify_alone(primitive: Primitive, stage: u32, x: f32) -> Option<u32> {
    let (hi, lo) = stage_value(primitive, stage, x)?;
    let relative = if stage == 1 {
        STAGE1_RELATIVE
    } else {
        STAGE2_RELATIVE
    };
    let (m, l) = if hi < 0.0 { (-hi, -lo) } else { (hi, lo) };
    round_certified(m, l, m * relative).map(|r| {
        if hi < 0.0 {
            (-r).to_bits()
        } else {
            r.to_bits()
        }
    })
}

#[test]
fn each_stage_alone_rounds_every_oracle_vector_correctly_or_defers() {
    // On every oracle vector the stages exist exactly where the function
    // evaluates, stage one either defers or gives the oracle's bits, and
    // stage two always certifies the oracle's bits: the hardest-to-round
    // vectors are the ones stage one defers.
    for (primitive, table) in [
        (Primitive::Erf, oracle::erf_gelu::ERF),
        (Primitive::Gelu, oracle::erf_gelu::GELU),
    ] {
        let mut deferred = 0;
        for (b, want) in table {
            let x = f32::from_bits(*b);
            assert_eq!(
                stage_value(primitive, 1, x).is_some(),
                evaluated(primitive, x),
                "{primitive:?}({b:08x})"
            );
            assert_eq!(
                stage_value(primitive, 2, x).is_some(),
                evaluated(primitive, x),
                "{primitive:?}({b:08x})"
            );
            if !evaluated(primitive, x) {
                continue;
            }
            match certify_alone(primitive, 1, x) {
                Some(r) => assert_eq!(r, *want, "{primitive:?}({b:08x}) stage one"),
                None => deferred += 1,
            }
            assert_eq!(
                certify_alone(primitive, 2, x),
                Some(*want),
                "{primitive:?}({b:08x}) stage two"
            );
        }
        assert!(deferred >= 100, "{primitive:?}: {deferred} deferred");
    }
}

#[test]
fn erf_and_gelu_stage_one_stays_below_2_to_the_minus_48() {
    // The claim is 2^-44; in practice stage one holds 2^-48 (measured worst
    // about 2^-50.8): over the sweeps, every seam and gelu's whole deep
    // negative tail, where e^(-x^2/2) would lose up to 2^-44.2 if its
    // argument were not exact.
    let bound = STAGE1_RELATIVE / 16.0;
    for primitive in [Primitive::Erf, Primitive::Gelu] {
        let mut xs: Vec<f32> = sweep(primitive, 60_000).collect();
        for i in 0..20_000 {
            xs.push(-10.0 - 5.0 * i as f32 / 20_000.0);
        }
        for seam in [
            0.5_f32,
            core::f32::consts::FRAC_1_SQRT_2,
            1.5,
            2.121_320_3,
            2.5,
            3.535_534,
            4.0,
            5.656_854,
        ] {
            for k in 0..200_u32 {
                let b = seam.to_bits() + k - 100;
                xs.push(f32::from_bits(b));
                xs.push(-f32::from_bits(b));
            }
        }
        for x in xs {
            let (Some((h1, l1)), Some((h2, l2))) =
                (stage_value(primitive, 1, x), stage_value(primitive, 2, x))
            else {
                continue;
            };
            let v = h2 + l2;
            let err = (h1 + l1 - h2) - l2;
            assert!(
                err.abs() <= bound * v.abs(),
                "{primitive:?}({:08x}): stage one {h1:e} vs {v:e}",
                x.to_bits()
            );
        }
    }
}

#[test]
fn stage_one_values_are_the_generated_tables() {
    // A digest of stage one's bits over a sweep and every seam: changing any
    // of the generated erf/gelu polynomial coefficients, even by one unit in
    // the last place (well inside the 2^-44 claim, so no rounding test could
    // see it), changes this on purpose.
    let mut digest = 0_u64;
    for primitive in [Primitive::Erf, Primitive::Gelu] {
        let mut xs: Vec<f32> = sweep(primitive, 4_000).collect();
        xs.extend((0..2_000).map(|i| -15.0 + 21.0 * i as f32 / 2_000.0));
        for x in xs {
            if let Some((hi, _)) = stage_value(primitive, 1, x) {
                digest = mix64(digest ^ hi.to_bits());
            }
        }
    }
    assert_eq!(
        digest, 0x1c7b_ec56_fc06_ac8b,
        "stage-one digest {digest:#018x}"
    );
}

fn erf_bits(x: f32) -> u32 {
    bits(prim::erf(x))
}

fn gelu_bits(x: f32) -> u32 {
    bits(prim::gelu(x))
}

#[test]
fn erf_special_values_signed_zeros_saturation_and_odd_symmetry() {
    assert!(prim::erf(f32::NAN).unwrap().is_nan());
    assert_eq!(erf_bits(0.0), 0);
    assert_eq!(erf_bits(-0.0), 0x8000_0000);
    assert_eq!(prim::erf(f32::INFINITY).unwrap(), 1.0);
    assert_eq!(prim::erf(f32::NEG_INFINITY).unwrap(), -1.0);
    assert_eq!(ERF_SATURATION, 4.0);
    for x in [4.0_f32, 4.000_000_5, 5.0, 100.0, f32::MAX] {
        assert_eq!(prim::erf(x).unwrap(), 1.0, "{x}");
        assert_eq!(prim::erf(-x).unwrap(), -1.0, "{x}");
        assert_eq!(stage_value(Primitive::Erf, 1, x), None);
    }
    // Below the shortcut the value is evaluated: 1 from 0x407a_d445
    // (3.919206, the least binary32 whose erf rounds to 1) up, 1 - 2^-24 just
    // below it.
    for b in [0x407a_d445_u32, 0x407a_d446, 0x407f_ffff] {
        let x = f32::from_bits(b);
        assert!(stage_value(Primitive::Erf, 1, x).is_some());
        assert_eq!(prim::erf(x).unwrap(), 1.0, "{b:08x}");
        assert_eq!(prim::erf(-x).unwrap(), -1.0, "{b:08x}");
    }
    assert_eq!(erf_bits(f32::from_bits(0x407a_d444)), 0x3f7f_ffff);
    // The least subnormals: erf(n 2^-149) is (2/sqrt pi) n 2^-149, rounded.
    for (n, want) in [
        (1, 1),
        (2, 2),
        (3, 3),
        (4, 5),
        (7, 8),
        (0x7f_ffff, 0x90_6eb9),
    ] {
        assert_eq!(erf_bits(f32::from_bits(n)), want, "{n}");
        assert_eq!(erf_bits(-f32::from_bits(n)), want | 0x8000_0000, "{n}");
    }
    // Odd, to the bit, over a sweep of every binade and the evaluated range.
    for x in sweep(Primitive::Erf, 20_000) {
        assert_eq!(
            erf_bits(-x),
            erf_bits(x) ^ 0x8000_0000,
            "{:08x}",
            x.to_bits()
        );
    }
}

#[test]
fn gelu_special_values_signed_zeros_saturation_and_the_tails() {
    assert!(prim::gelu(f32::NAN).unwrap().is_nan());
    assert_eq!(gelu_bits(0.0), 0);
    assert_eq!(gelu_bits(-0.0), 0x8000_0000);
    assert_eq!(prim::gelu(f32::INFINITY).unwrap(), f32::INFINITY);
    // -inf is the limit of the negative tail, -0 (PyTorch's binary32
    // formula gives NaN there; the encoder never passes it one).
    assert_eq!(gelu_bits(f32::NEG_INFINITY), 0x8000_0000);
    assert_eq!((GELU_SATURATION, GELU_NEG_SATURATION), (6.0, 15.0));
    for x in [6.0_f32, 6.000_000_5, 8.0, 1e10, f32::MAX] {
        assert_eq!(gelu_bits(x), x.to_bits(), "{x}");
        assert_eq!(stage_value(Primitive::Gelu, 1, x), None);
    }
    for x in [-15.0_f32, -15.000_001, -15.1, -100.0, -f32::MAX] {
        assert_eq!(gelu_bits(x), 0x8000_0000, "{x}");
        assert_eq!(stage_value(Primitive::Gelu, 1, x), None);
    }
    // Positive saturation as evaluated: x itself from 0x40ab_1ed9 (5.347516)
    // up, x less one ulp just below it.
    for b in [0x40ab_1ed9_u32, 0x40ab_1eda, 0x40bf_ffff] {
        assert!(stage_value(Primitive::Gelu, 1, f32::from_bits(b)).is_some());
        assert_eq!(gelu_bits(f32::from_bits(b)), b, "{b:08x}");
    }
    assert_eq!(gelu_bits(f32::from_bits(0x40ab_1ed8)), 0x40ab_1ed7);
    // The deep negative tail is evaluated, subnormals kept: the last nonzero
    // result is -2^-149 at 0xc165_b274 (-14.356068), and from the next
    // binary32 down everything rounds to -0 well before -15.
    assert_eq!(gelu_bits(f32::from_bits(0xc165_b274)), 0x8000_0001);
    assert_eq!(gelu_bits(f32::from_bits(0xc165_b275)), 0x8000_0000);
    for x in [-13.5_f32, -14.0, -14.2, -14.3] {
        let b = gelu_bits(x);
        assert!(b > 0x8000_0000 && b < 0x8080_0000, "{x}: {b:08x}");
        assert!(stage_value(Primitive::Gelu, 2, x).is_some());
    }
    for x in [-14.5_f32, -14.999_999] {
        assert_eq!(gelu_bits(x), 0x8000_0000, "{x}");
        assert!(stage_value(Primitive::Gelu, 2, x).is_some());
    }
    // Below 2^-60 the first two terms decide: x/2 when it is a binary32,
    // otherwise (an odd multiple of 2^-149) away from zero for x > 0 and
    // toward it for x < 0, so gelu(2^-149) is 2^-149, not 0.
    for (x, want) in [
        (1_u32, 1_u32),
        (2, 1),
        (3, 2),
        (5, 3),
        (0x7f_ffff, 0x40_0000),
        (0x0080_0001, 0x40_0001),
        (0x0080_0002, 0x40_0001),
        (0x2180_0000, 0x2100_0000),
    ] {
        assert_eq!(gelu_bits(f32::from_bits(x)), want, "{x:08x}");
    }
    for (x, want) in [
        (0x8000_0001_u32, 0x8000_0000_u32),
        (0x8000_0002, 0x8000_0001),
        (0x8000_0003, 0x8000_0001),
        (0x8000_0005, 0x8000_0002),
        (0x8080_0001, 0x8040_0000),
    ] {
        assert_eq!(gelu_bits(f32::from_bits(x)), want, "{x:08x}");
    }
    assert_eq!(
        stage_value(Primitive::Gelu, 1, f32::from_bits(0x217f_ffff)),
        None
    );
    assert!(stage_value(Primitive::Gelu, 1, f32::from_bits(0x2180_0000)).is_some());
}

#[test]
fn gelu_is_within_the_quadratures_envelope_on_minus_8_to_8() {
    // head_primitives::gelu_erf_reference's own frozen check is 2e-6; the
    // correctly rounded value must sit inside that envelope everywhere.
    let mut worst = 0.0_f32;
    for i in 0..=16_000 {
        let x = -8.0 + i as f32 / 1_000.0;
        let d = (prim::gelu(x).unwrap() - gelu_erf_reference(x).unwrap()).abs();
        worst = worst.max(d);
        assert!(d < 2e-6, "x = {x}: {d:e}");
    }
    assert!(
        worst > 0.0,
        "the quadrature is not the correctly rounded GELU"
    );
}

#[test]
fn gelu_matches_the_python_math_erf_fixture() {
    // fixtures/gelu-erf.tsv: x (1 + erf(x / sqrt 2)) / 2 from Python's
    // math.erf in binary64, rounded to binary32. Where 1 + erf(x / sqrt 2)
    // keeps its relative accuracy in binary64 (x >= -3) that is the correctly
    // rounded value (math.erf's error is far below a binary32 half-gap);
    // below it the binary64 cancellation leaves only absolute accuracy.
    let mut exact = 0;
    for line in include_str!("fixtures/gelu-erf.tsv").lines() {
        if line.starts_with('#') {
            continue;
        }
        let (x, want) = line.split_once('\t').unwrap();
        let x = f32::from_bits(u32::from_str_radix(x, 16).unwrap());
        let want = f32::from_bits(u32::from_str_radix(want, 16).unwrap());
        let got = prim::gelu(x).unwrap();
        if x >= -3.0 {
            assert_eq!(got.to_bits(), want.to_bits(), "x = {x:e}");
            exact += 1;
        } else {
            assert!((got - want).abs() <= 1e-12, "x = {x:e}: {got:e} {want:e}");
        }
    }
    assert!(exact > 500, "{exact}");
}

/// One thread's share of the exhaustive check: every argument in `bits`
/// certifies, its stage-one value certifies to the same result or defers,
/// and the results are monotone where the function is. Returns the
/// deferrals, each with stage two's distance to the nearest rounding
/// boundary in units of the result's upper gap.
fn exhaust(primitive: Primitive, bits: core::ops::Range<u32>) -> Vec<(u32, f64)> {
    let evaluate = |x: f32| match primitive {
        Primitive::Erf => prim::erf(x),
        _ => prim::gelu(x),
    };
    let mut previous: Option<(f32, f32)> = None;
    let mut deferred = Vec::new();
    for b in bits {
        let x = f32::from_bits(b);
        let result = evaluate(x);
        assert!(result.is_ok(), "{primitive:?}({b:08x}): {result:?}");
        let result = result.unwrap();
        let magnitude = result.abs();
        if let Some((hi1, lo1)) = stage_value(primitive, 1, x) {
            let first = round_certified(hi1.abs(), lo1.abs(), hi1.abs() * STAGE1_RELATIVE);
            if let Some(first) = first {
                assert_eq!(first.to_bits(), magnitude.to_bits(), "{b:08x}");
            } else {
                let (hi2, lo2) = stage_value(primitive, 2, x).unwrap();
                let low = lo2 * hi2.signum();
                let above = f64::from(f32::from_bits(magnitude.to_bits() + 1));
                let gap = above - f64::from(magnitude);
                let mut boundaries = vec![f64::midpoint(f64::from(magnitude), above)];
                if magnitude > 0.0 {
                    let below = f64::from(f32::from_bits(magnitude.to_bits() - 1));
                    boundaries.push(f64::midpoint(below, f64::from(magnitude)));
                }
                let distance = boundaries
                    .iter()
                    .map(|edge| ((hi2.abs() - edge) + low).abs() / gap)
                    .fold(f64::INFINITY, f64::min);
                deferred.push((b, distance));
            }
        }
        if let Some((before, value_before)) = previous {
            // erf rises; gelu rises above its minimum near -0.75179 and falls
            // below it (a small window around the minimum is not compared).
            let rising = primitive == Primitive::Erf || x > -0.7517 || before > -0.7517;
            if !(-0.7519..=-0.7517).contains(&x) {
                if rising == (x > before) {
                    assert!(
                        result >= value_before,
                        "{primitive:?} not monotone at {b:08x}"
                    );
                } else {
                    assert!(
                        result <= value_before,
                        "{primitive:?} not monotone at {b:08x}"
                    );
                }
            }
        }
        previous = Some((x, result));
    }
    deferred
}

#[test]
#[ignore = "exhaustive: run with --release -- --ignored --nocapture"]
fn erf_and_gelu_certify_every_binary32_they_evaluate() {
    // Every positive binary32 below 4 for erf (a negative argument's stages
    // are the negation of its magnitude's, to the bit), every binary32 in
    // (-15, 6) for gelu, the tiny path included: each certifies at stage one
    // or two, never refuses, and the results are monotone where the function
    // is. The stage-one deferrals are printed ("hard"), with stage two's
    // distance to the nearest rounding boundary, for the oracle's hardest
    // vectors.
    const THREADS: u32 = 4;
    let ranges = [
        (Primitive::Erf, 1, ERF_SATURATION.to_bits()),
        (Primitive::Gelu, 1, GELU_SATURATION.to_bits()),
        (
            Primitive::Gelu,
            0x8000_0001,
            (-GELU_NEG_SATURATION).to_bits(),
        ),
    ];
    let mut summary = Vec::new();
    for (primitive, start, end) in ranges {
        let share = (end - start).div_ceil(THREADS);
        let deferred: Vec<(u32, f64)> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..THREADS)
                .map(|t| {
                    let lo = start + share * t;
                    let hi = (lo + share).min(end);
                    scope.spawn(move || exhaust(primitive, lo..hi))
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|w| w.join().unwrap())
                .collect()
        });
        for (b, distance) in &deferred {
            println!("hard {primitive:?} 0x{b:08x} {distance:e}");
        }
        summary.push(format!(
            "summary {primitive:?} {start:08x}..{end:08x}: {} arguments, {} deferred to stage two, none refused",
            end - start,
            deferred.len()
        ));
    }
    for line in &summary {
        println!("{line}");
    }
}

#[test]
#[ignore = "diagnostic dump: run with --ignored --nocapture"]
fn erf_and_gelu_stage_values_dump() {
    // Each stage's (hi, lo) for erf and gelu over a sweep and around every
    // seam, as hex bits, for external high-precision verification
    // ("stage <fn> <x> <hi1> <lo1> <hi2> <lo2>").
    let seams = [
        0.5_f32,
        1.5,
        2.5,
        3.9,
        core::f32::consts::FRAC_1_SQRT_2,
        2.121_320_3,
        3.535_534,
        5.656_854,
        5.9,
        14.9,
    ];
    for primitive in [Primitive::Erf, Primitive::Gelu] {
        let mut xs: Vec<f32> = sweep(primitive, 4_000).collect();
        for seam in seams {
            for k in 0..40_u32 {
                for sign in [1.0_f32, -1.0] {
                    let x = sign * f32::from_bits(seam.to_bits() + k * 0x1_0000 - 20 * 0x1_0000);
                    if stage_value(primitive, 1, x).is_some() {
                        xs.push(x);
                    }
                }
            }
        }
        for x in xs {
            let (h1, l1) = stage_value(primitive, 1, x).unwrap();
            let (h2, l2) = stage_value(primitive, 2, x).unwrap();
            println!(
                "stage {primitive:?} {:08x} {:016x} {:016x} {:016x} {:016x}",
                x.to_bits(),
                h1.to_bits(),
                l1.to_bits(),
                h2.to_bits(),
                l2.to_bits()
            );
        }
    }
}

#[test]
fn certification_refuses_a_value_on_a_boundary_and_decides_one_beside_it() {
    // 1 + 2^-24 is the midpoint between 1 and its successor.
    let mid = 1.0 + f64::from_bits(0x3e70_0000_0000_0000);
    let tiny = f64::from_bits(0x3c00_0000_0000_0000); // 2^-63
    assert_eq!(round_certified(mid, 0.0, tiny), None);
    assert_eq!(round_certified(mid, 0.0, 0.0), None);
    // The low part decides a value sitting on the boundary.
    assert_eq!(
        round_certified(mid, tiny, tiny / 4.0),
        Some(f32::from_bits(0x3f80_0001))
    );
    assert_eq!(round_certified(mid, -tiny, tiny / 4.0), Some(1.0));
    assert_eq!(round_certified(mid, tiny, tiny), None);
    // Well inside an interval.
    assert_eq!(round_certified(1.0, 0.0, 1e-12), Some(1.0));
    // Overflow: past f32::MAX + half an ulp is infinity, below it MAX.
    let max_half = f64::from_bits(0x47ef_ffff_f000_0000);
    assert_eq!(
        round_certified(max_half * (1.0 + 1e-9), 0.0, 1e-30),
        Some(f32::INFINITY)
    );
    assert_eq!(
        round_certified(max_half * (1.0 - 1e-9), 0.0, 1e-30),
        Some(f32::MAX)
    );
    assert_eq!(round_certified(max_half, 0.0, 1.0), None);
    // The least subnormal's half rounds to zero, a hair above it to 2^-149.
    let half_least = f64::from_bits(0x3690_0000_0000_0000); // 2^-150
    assert_eq!(round_certified(half_least, 0.0, 1e-60), None);
    assert_eq!(
        round_certified(half_least * 1.000_001, 0.0, 1e-60),
        Some(f32::from_bits(1))
    );
    assert_eq!(
        round_certified(half_least * 0.999_999, 0.0, 1e-60),
        Some(0.0)
    );
}
