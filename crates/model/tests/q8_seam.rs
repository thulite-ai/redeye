//! The Q8 integer seam, frozen: the exact `i32` sums, the profile's binary32
//! tail, the refusals by name, and the primitives failing closed until they
//! are ported. Synthetic values only.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    reason = "fixtures and assertions"
)]

use redeye_core::bounds::encoder::Q8_COLS_MAX;
use redeye_model::encoder::EncoderError;
use redeye_model::prim::{self, Primitive};
use redeye_model::quant_i8::{
    Q8_LEVEL, Q8_PROFILE, Q8Kernels, Q8Matrix, ScalarQ8, q8_dot_i32, q8_linear,
    quantize_activations_i8,
};
use redeye_model::refusal::Refusal;
use redeye_model::{ops, profile};

#[test]
fn the_profile_is_named_and_symmetric() {
    assert_eq!(Q8_PROFILE, "q8-i32-sequential-v1");
    assert_eq!(Q8_LEVEL, 127);
    assert_eq!(ScalarQ8.name(), "scalar-q8");
    assert_eq!(ScalarQ8.enter(), Ok(()));
    assert_eq!(profile::MXCSR, 0x1f80);
}

/// The largest admitted sum is exact in `i32`, and one more column is a
/// bound, not a wrapped sum.
#[test]
fn the_integer_sum_is_exact_at_its_bound() {
    let a = vec![127_i8; Q8_COLS_MAX];
    let b = vec![-127_i8; Q8_COLS_MAX];
    assert_eq!(
        q8_dot_i32(&a, &b),
        Ok(-(127 * 127) * i32::try_from(Q8_COLS_MAX).unwrap())
    );
    assert_eq!(ScalarQ8.q8_dot_i32(&a, &b), q8_dot_i32(&a, &b));
    let long = vec![1_i8; Q8_COLS_MAX + 1];
    assert_eq!(q8_dot_i32(&long, &long), Err(EncoderError::Bound));
    assert_eq!(q8_dot_i32(&[1, 2], &[1]), Err(EncoderError::Shape));
}

#[test]
fn a_matrix_refuses_what_it_cannot_hold() {
    assert_eq!(
        Q8Matrix::from_parts(vec![i8::MIN], vec![1.0], 1, 1),
        Err(EncoderError::QuantRange)
    );
    assert_eq!(
        Q8Matrix::from_parts(vec![1], vec![0.0], 1, 1),
        Err(EncoderError::QuantScale)
    );
    assert_eq!(
        Q8Matrix::from_parts(vec![1, 2], vec![1.0], 1, 1),
        Err(EncoderError::Shape)
    );
    assert_eq!(
        Q8Matrix::quantize_f32(&[f32::NAN], 1, 1),
        Err(EncoderError::NonfiniteWeight)
    );
    assert_eq!(
        Q8Matrix::quantize_f32(&[f32::from_bits(1)], 1, 1),
        Err(EncoderError::QuantScale),
        "a scale that rounds to zero is refused, never zeroed"
    );
    assert_eq!(
        quantize_activations_i8(&[f32::INFINITY]),
        Err(EncoderError::Nonfinite)
    );
    assert_eq!(quantize_activations_i8(&[]), Err(EncoderError::Shape));
}

/// One output by hand: `f32(acc) * (x_scale * w_scale) + bias`, each step
/// rounded, with the quantization the module documents.
#[test]
fn a_linear_output_is_the_profiles_sequence() {
    let w = [1.0_f32, -0.5, 0.25, 2.0, 0.0, -2.0];
    let m = Q8Matrix::quantize_f32(&w, 2, 3).unwrap();
    assert_eq!(m.weights(), &[127, -64, 32, 127, 0, -127]);
    let x = [0.5_f32, 1.0, -1.0];
    let (xq, xs) = quantize_activations_i8(&x).unwrap();
    assert_eq!(xq, [64, 127, -127]);
    let bias = [0.125_f32, -0.125];
    let mut out = [0.0_f32; 2];
    q8_linear(&m, &x, Some(&bias), &mut out).unwrap();
    for (row, y) in out.iter().enumerate() {
        let acc = q8_dot_i32(&xq, &m.weights()[row * 3..row * 3 + 3]).unwrap();
        let want = acc as f32 * (xs * m.scales()[row]) + bias[row];
        assert_eq!(y.to_bits(), want.to_bits(), "row {row}");
    }
}

/// Until the certified primitives are ported, every call refuses by name:
/// the seam's `silu` and `softmax` defaults fail closed.
#[test]
fn the_primitives_fail_closed() {
    let refused = |x: f32| Refusal::NumericPrimitiveUnresolved {
        primitive: Primitive::Exp,
        argument: x.to_bits(),
    };
    assert_eq!(prim::exp(1.0), Err(refused(1.0)));
    assert_eq!(prim::silu(2.0), Err(refused(-2.0)));
    let mut scores = [1.0_f32, 2.0];
    assert_eq!(ops::softmax(&mut scores), Err(refused(-1.0)));
    let mut empty: [f32; 0] = [];
    assert_eq!(ops::softmax(&mut empty), Ok(()));
    let mut gate = [1.0_f32];
    assert_eq!(
        ScalarQ8.silu_mul_slice(&mut gate, &[1.0]),
        Err(EncoderError::Primitive(refused(-1.0)))
    );
    assert_eq!(ops::dot(&[1.0, 2.0], &[3.0, 4.0]), 11.0);
}
