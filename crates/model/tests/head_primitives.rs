//! Synthetic pure primitives; not Clef head/reference parity.
#![allow(
    clippy::unwrap_used,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    reason = "synthetic oracle assertions"
)]
use redeye_core::bounds::runtime::{MAX_DIMENSION, MAX_POSITIONS};
use redeye_model::head_primitives::{self as head, Fault};

#[test]
fn layer_norm_is_centered_biased_variance_with_affine_parameters() {
    assert_eq!(
        head::layer_norm(&[-1.0, 1.0], &[2.0, 2.0], &[3.0, 3.0], 3.0).unwrap(),
        [2.0, 4.0]
    );
    assert_eq!(
        head::layer_norm(&[9.0, 9.0], &[2.0, 2.0], &[3.0, 4.0], 1e-5).unwrap(),
        [3.0, 4.0]
    );
}
#[test]
fn pooling_uses_only_the_nonempty_half_open_span_in_row_order() {
    let values = [99.0, 99.0, 2.0, 4.0, 4.0, 8.0, 100.0, 100.0];
    assert_eq!(head::mean_span(&values, 2, 1..3).unwrap(), [3.0, 6.0]);
    assert_eq!(head::mean_span(&values, 2, 0..1).unwrap(), [99.0, 99.0]);
}
#[test]
fn scores_are_normalized_within_each_exact_group() {
    assert_eq!(
        head::score_groups(&[100.0, 100.0, -100.0], &[2, 1]).unwrap(),
        [vec![0.5, 0.5], vec![1.0]]
    );
    assert_eq!(head::score_groups(&[0.0, 0.0], &[1]), Err(Fault::Shape));
    assert_eq!(head::score_groups(&[], &[]), Err(Fault::Shape));
    assert_eq!(head::score_groups(&[0.0], &[0, 1]), Err(Fault::Shape));
    assert_eq!(
        head::score_groups(&[0.0], &[usize::MAX, 2]),
        Err(Fault::Bound)
    );
    assert_eq!(
        head::score_groups(&[], &vec![1; MAX_POSITIONS + 1]),
        Err(Fault::Bound)
    );
}
#[test]
fn primitive_bounds_and_nonfinite_inputs_refuse_whole() {
    assert_eq!(head::layer_norm(&[], &[], &[], 1e-5), Err(Fault::Shape));
    assert_eq!(
        head::layer_norm(&[1.0], &[], &[0.0], 1e-5),
        Err(Fault::Shape)
    );
    assert_eq!(
        head::layer_norm(&[1.0], &[1.0], &[0.0], 0.0),
        Err(Fault::Nonfinite)
    );
    assert_eq!(
        head::layer_norm(&vec![0.0; MAX_DIMENSION + 1], &[], &[], 1e-5),
        Err(Fault::Bound)
    );
    assert_eq!(head::mean_span(&[1.0], 0, 0..1), Err(Fault::Bound));
    assert_eq!(head::mean_span(&[1.0], 2, 0..1), Err(Fault::Shape));
    assert_eq!(head::mean_span(&[1.0], 1, 0..0), Err(Fault::Shape));
    assert_eq!(head::mean_span(&[1.0], 1, 0..2), Err(Fault::Shape));
    assert_eq!(
        head::mean_span(&vec![0.0; MAX_POSITIONS + 1], 1, 0..1),
        Err(Fault::Bound)
    );
    assert_eq!(
        head::mean_span(&[1.0], MAX_DIMENSION + 1, 0..1),
        Err(Fault::Bound)
    );
    assert_eq!(
        head::score_groups(&vec![0.0; MAX_DIMENSION + 1], &[MAX_DIMENSION + 1]),
        Err(Fault::Bound)
    );
    assert_eq!(
        head::score_groups(&[0.0], &[MAX_DIMENSION + 1]),
        Err(Fault::Bound)
    );
    assert_eq!(
        head::mean_span(&[f32::MAX, f32::MAX], 1, 0..2),
        Err(Fault::Nonfinite)
    );
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            head::layer_norm(&[bad], &[1.0], &[0.0], 1e-5),
            Err(Fault::Nonfinite)
        );
        assert_eq!(
            head::layer_norm(&[1.0], &[bad], &[0.0], 1e-5),
            Err(Fault::Nonfinite)
        );
        assert_eq!(
            head::layer_norm(&[1.0], &[1.0], &[bad], 1e-5),
            Err(Fault::Nonfinite)
        );
        assert_eq!(head::mean_span(&[bad], 1, 0..1), Err(Fault::Nonfinite));
        assert_eq!(head::score_groups(&[bad], &[1]), Err(Fault::Nonfinite));
        assert_eq!(head::gelu_erf_reference(bad), Err(Fault::Nonfinite));
    }
    assert_eq!(
        head::layer_norm(&[f32::MAX, -f32::MAX], &[1.0, 1.0], &[0.0, 0.0], 1e-5),
        Err(Fault::Nonfinite)
    );
}
#[test]
fn gelu_erf_form_matches_frozen_independent_synthetic_values() {
    let rows = include_str!("fixtures/gelu-erf.tsv");
    let mut count = 0;
    for line in rows.lines().filter(|line| !line.starts_with('#')) {
        let (input, expected) = line.split_once('\t').unwrap();
        let x = f32::from_bits(u32::from_str_radix(input, 16).unwrap());
        let expected = f32::from_bits(u32::from_str_radix(expected, 16).unwrap());
        let got = head::gelu_erf_reference(x).unwrap();
        assert!(
            (got - expected).abs() <= 2e-6,
            "x={x:?} got={got:?} expected={expected:?}"
        );
        count += 1;
    }
    assert_eq!(count, 1027);
    assert_eq!(
        head::gelu_erf_reference(0.0).unwrap().to_bits(),
        0.0_f32.to_bits()
    );
    assert_eq!(head::gelu_erf_reference(1e20).unwrap(), 1e20);
}
