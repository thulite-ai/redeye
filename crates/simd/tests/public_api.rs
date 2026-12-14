//! Safe public-API integration tests for `redeye-simd`.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_precision_loss,
    reason = "integration test assertions"
)]

use redeye_model::quant_i8::{Q8Kernels, Q8Matrix, ScalarQ8, q8_linear_batch_with, q8_linear_with};
use redeye_simd::{BestQ8, Scalar, active_backend_name, backends, dispatch, select};

#[test]
fn public_api_selection_and_names_are_consistent() {
    let available = backends();
    assert_eq!(available.first().copied(), Some("scalar"));
    let active = active_backend_name();
    assert!(
        available.contains(&active),
        "active backend `{active}` not in {available:?}"
    );
    let best = BestQ8::detect();
    assert_eq!(best.backend_name(), active);
    let dyn_backend = select();
    assert_eq!(dyn_backend.name(), best.name());
    assert_eq!(dyn_backend.enter(), Ok(()));
    assert_eq!(best.enter(), Ok(()));
    assert_eq!(Scalar.name(), ScalarQ8.name());
    assert_eq!(BestQ8::scalar(), BestQ8::Scalar(ScalarQ8));
    // Dispatch re-export is reachable from crate root.
    assert_eq!(dispatch::fpcr_admits(0), Ok(()));
    assert_eq!(dispatch::mxcsr_admits(redeye_model::profile::MXCSR), Ok(()));
}

#[test]
fn select_and_best_q8_match_scalar_bit_for_bit() {
    let backend = select();
    let best = BestQ8::detect();
    let a: Vec<i8> = (-64_i8..=63).collect();
    let b: Vec<i8> = (0_usize..128)
        .map(|i| i8::try_from(i32::try_from(i % 251).unwrap() - 125).unwrap())
        .collect();
    let scalar_dot = Scalar.q8_dot_i32(&a, &b).unwrap();
    assert_eq!(backend.q8_dot_i32(&a, &b), Ok(scalar_dot));
    assert_eq!(best.q8_dot_i32(&a, &b), Ok(scalar_dot));

    let rows = 9;
    let cols = 73;
    let seq = 5;
    let weights: Vec<f32> = (0..rows * cols)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
        .collect();
    let matrix = Q8Matrix::quantize_f32(&weights, rows, cols).unwrap();
    let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
    let bias: Vec<f32> = (0..rows).map(|i| (i as f32) * 0.02 - 0.05).collect();

    let mut want = vec![0.0_f32; rows];
    let mut got_dyn = vec![f32::NAN; rows];
    let mut got_best = vec![f32::NAN; rows];
    q8_linear_with(&Scalar, &matrix, &x, Some(&bias), &mut want).unwrap();
    q8_linear_with(backend, &matrix, &x, Some(&bias), &mut got_dyn).unwrap();
    q8_linear_with(&best, &matrix, &x, Some(&bias), &mut got_best).unwrap();
    let want_bits: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
    assert_eq!(
        got_dyn.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want_bits
    );
    assert_eq!(
        got_best.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want_bits
    );

    let xs: Vec<f32> = (0..seq * cols)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.08)
        .collect();
    let mut want_b = vec![0.0_f32; seq * rows];
    let mut got_b = vec![f32::NAN; seq * rows];
    q8_linear_batch_with(&Scalar, &matrix, &xs, seq, Some(&bias), &mut want_b).unwrap();
    q8_linear_batch_with(backend, &matrix, &xs, seq, Some(&bias), &mut got_b).unwrap();
    assert_eq!(
        got_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn the_scalar_backend_checks_the_host_environment_on_every_thread() {
    // The process starts in the profile's environment, and so does every
    // thread it spawns: the scalar oracle's entry admits both.
    assert_eq!(dispatch::host_fp_env(), Ok(()));
    assert_eq!(BestQ8::scalar().enter(), Ok(()));
    let on_worker = std::thread::scope(|s| {
        s.spawn(|| (dispatch::host_fp_env(), BestQ8::scalar().enter()))
            .join()
            .unwrap()
    });
    assert_eq!(on_worker, (Ok(()), Ok(())));
}
