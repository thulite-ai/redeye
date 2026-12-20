//! Redeye's exact Q8 SIMD backends, each bit-identical to
//! [`redeye_model::quant_i8::ScalarQ8`].
//!
//! # Interface
//!
//! A backend is a type implementing [`Q8Kernels`]. [`select`] returns the
//! fastest backend the processor admits, as a trait object; [`BestQ8::detect`]
//! returns it by value; [`Scalar`] is always admitted. The AVX2, AVX-512BW,
//! AVX-512 VNNI and NEON backends live under [`arch`], the only module where
//! `unsafe` code is allowed (`tests/lints.rs` fails on `unsafe` anywhere else
//! in the workspace).
#![no_std]

#[cfg(test)]
extern crate std;

pub mod arch;
mod q8_auto;

use redeye_model::quant_i8::Q8Kernels;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "dotprod"
))]
pub use arch::NeonDotProdQ8;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub use arch::NeonQ8;
pub use arch::dispatch;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub use arch::{Avx2Q8, Avx512Q8, Avx512VnniQ8};
pub use q8_auto::BestQ8;
/// The scalar reference, re-exported as a backend.
pub use redeye_model::quant_i8::ScalarQ8 as Scalar;

/// The fastest backend this processor admits, cached on first call.
///
/// ```
/// use redeye_model::quant_i8::Q8Kernels;
/// let backend = redeye_simd::select();
/// backend.enter().unwrap();
/// assert_eq!(backend.q8_dot_i32(&[1, -2, 3], &[4, 5, -6]).unwrap(), -24);
/// ```
#[must_use]
pub fn select() -> &'static dyn Q8Kernels {
    arch::select()
}

/// Every backend name this build carries, the scalar first.
#[must_use]
pub fn backends() -> &'static [&'static str] {
    arch::NAMES
}

/// The short canonical name of the backend [`select`] returns on this
/// processor (`"avx512-vnni"`, `"avx512"`, `"avx2"`, `"neon"`, or `"scalar"`).
#[must_use]
pub fn active_backend_name() -> &'static str {
    arch::active_backend_name()
}
