//! The kernels against the scalar oracle.
//!
//! Portable tests (dispatch's decision, MXCSR and FPCR rules, source audits,
//! and host admission agreement with the standard library's feature
//! detection) run everywhere. Hardware SIMD tests are `#[ignore]`d and run
//! with `-- --ignored` on a host that admits the target instruction set.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::integer_division,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::type_complexity,
    reason = "test fixtures and assertions"
)]
#![cfg_attr(
    not(all(target_arch = "x86_64", target_feature = "sse2")),
    allow(dead_code, reason = "x86 test rows also use these fixtures")
)]

use std::vec::Vec;

mod auto;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod dispatch;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod dispatch_avx2;
mod fpcr;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", target_os = "linux"))]
mod guard;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod q8;
mod q8_attn;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod q8_avx2;
mod q8_common;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod q8_neon;
mod sources;

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use super::dispatch::{Admitted, AdmittedAvx2, admit, admit_avx2};

/// The ignore reason every AVX2 Q8 test carries.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) const SIMD_AVX2: &str = "AVX2 row: run with --ignored on an x86-64 AVX2 host";

/// This host's AVX-512BW admission; an AVX-512 test on a host without AVX-512
/// fails here.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) fn admitted() -> Admitted {
    admit().expect("this SIMD row runs only on an AVX-512 host; its admission refused")
}

/// This host's AVX2 admission; an AVX2 test on a host without AVX2 fails here.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) fn admitted_avx2() -> AdmittedAvx2 {
    admit_avx2().expect("this AVX2 row runs only on an AVX2 host; its admission refused")
}

/// `SplitMix64` output mixer (Steele, Lea and Flood, 2014).
const fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A deterministic counter generator: the `n`th 64-bit word of stream `seed`.
#[derive(Clone, Debug)]
pub(crate) struct Draw {
    seed: u64,
    n: u64,
}

impl Draw {
    pub(crate) fn new(seed: u64) -> Draw {
        Draw { seed, n: 0 }
    }

    pub(crate) fn word(&mut self) -> u64 {
        self.n += 1;
        mix64(
            self.seed
                .wrapping_add(self.n.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
        )
    }

    /// An adversarial finite binary32 of magnitude below 2^`max_exp`: wide
    /// exponents, subnormals, both zeros, and values near powers of two,
    /// so that rounding, cancellation and order all show.
    pub(crate) fn value(&mut self, max_exp: u32) -> f32 {
        let w = self.word();
        let sign = ((w >> 63) as u32) << 31;
        let kind = (w >> 56) & 0x7;
        let mantissa = (w as u32) & 0x007f_ffff;
        let top = 127 + max_exp;
        let exponent = match kind {
            0 => 0,                                // zero or subnormal
            1 => 127,                              // [1, 2): cancellation
            2 => 127 - 24 + (w >> 40) as u32 % 24, // below an ulp of 1
            _ => (w >> 32) as u32 % top,           // anywhere
        };
        let m = if kind == 0 && (w >> 52) & 1 == 1 {
            0
        } else {
            mantissa
        };
        f32::from_bits(sign | (exponent << 23) | m)
    }

    pub(crate) fn values(&mut self, n: usize, max_exp: u32) -> Vec<f32> {
        (0..n).map(|_| self.value(max_exp)).collect()
    }

    /// A value in (-`scale`, `scale`), of the kind activations have.
    pub(crate) fn moderate(&mut self, scale: f32) -> f32 {
        let unit = (self.word() >> 40) as f32 / (1_u64 << 24) as f32;
        (unit * 2.0 - 1.0) * scale
    }

    pub(crate) fn moderates(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.moderate(scale)).collect()
    }
}

/// Binary32 bits, for exact comparison.
pub(crate) fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}
