//! Redeye's exact Q8 SIMD backends, each bit-identical to
//! [`redeye_model::quant_i8::ScalarQ8`].
//!
//! # Interface (frozen)
//!
//! A backend is a type implementing [`Q8Kernels`]. [`select`] returns the
//! fastest backend the processor admits, as a trait object; [`Scalar`] is
//! always admitted. The AVX2, AVX-512, AVX-512 VNNI and NEON backends are
//! ported into [`arch`], the only module where `unsafe` code is allowed
//! (`tests/lints.rs` fails on `unsafe` anywhere else in the workspace).
#![no_std]

pub mod arch;

use redeye_model::quant_i8::{Q8Kernels, ScalarQ8};

/// The scalar reference, re-exported as a backend.
pub use redeye_model::quant_i8::ScalarQ8 as Scalar;

/// The backend this processor runs: today always [`Scalar`].
///
/// ```
/// use redeye_model::quant_i8::Q8Kernels;
/// let backend = redeye_simd::select();
/// backend.enter().unwrap();
/// assert_eq!(backend.q8_dot_i32(&[1, -2, 3], &[4, 5, -6]).unwrap(), -24);
/// ```
#[must_use]
pub fn select() -> &'static dyn Q8Kernels {
    &ScalarQ8
}

/// Every backend name this build carries, the scalar first.
#[must_use]
pub fn backends() -> &'static [&'static str] {
    arch::NAMES
}
