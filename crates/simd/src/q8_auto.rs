//! [`BestQ8`]: the fastest Q8 backend this processor admits, chosen at run
//! time. Every backend it can hold returns bit-identical outputs to
//! [`ScalarQ8`], so the choice changes speed only, never a bit of any result.
//!
//! The order is AVX-512 VNNI ([`crate::Avx512VnniQ8`]), then AVX-512BW
//! ([`crate::Avx512Q8`]), then AVX2 ([`crate::Avx2Q8`]) on x86-64 with SSE2;
//! NEON ([`crate::NeonQ8`]) on arm64 with NEON; and [`ScalarQ8`] everywhere
//! else, soft-float targets included, or when no SIMD backend is admitted.
//! Choosing never fails and never panics; every SIMD backend still checks
//! the floating-point environment (`MXCSR` on x86-64, `FPCR` on `AArch64`) at
//! every [`Q8Kernels::enter`]; [`ScalarQ8`] itself is a portable fallback
//! whose `enter()` returns `Ok(())`, and [`BestQ8::Scalar`]'s `enter()` checks
//! the host's environment ([`dispatch::host_fp_env`]) the same way.

use redeye_model::encoder::EncoderError;
use redeye_model::quant_i8::{Q8Kernels, Q8Matrix, ScalarQ8};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use redeye_model::refusal::Refusal;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "dotprod"
))]
use crate::NeonDotProdQ8;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use crate::NeonQ8;
use crate::dispatch::{self, CpuWords};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::{Avx2Q8, Avx512Q8, Avx512VnniQ8};

/// The fastest Q8 backend admitted here, or the scalar oracle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BestQ8 {
    /// AVX-512F, AVX-512BW, and AVX-512 VNNI ([`dispatch::VNNI_REQUIREMENTS`]).
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Avx512Vnni(Avx512VnniQ8),
    /// AVX-512F and AVX-512BW ([`dispatch::REQUIREMENTS`]).
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Avx512(Avx512Q8),
    /// AVX2 without AVX-512 ([`dispatch::AVX2_REQUIREMENTS`]).
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Avx2(Avx2Q8),
    /// Arm64 NEON + `FEAT_DotProd` (`sdot`), from the target itself.
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_feature = "dotprod"
    ))]
    NeonDotProd(NeonDotProdQ8),
    /// Baseline arm64 NEON, from the target itself.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    Neon(NeonQ8),
    /// The portable scalar oracle.
    Scalar(ScalarQ8),
}

impl BestQ8 {
    /// The fastest backend this processor admits: AVX-512 VNNI, else
    /// AVX-512BW, else AVX2 on x86-64; NEON on arm64 with NEON; else the
    /// scalar oracle.
    #[must_use]
    pub fn detect() -> BestQ8 {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            if let Ok(k) = Avx512VnniQ8::new() {
                return BestQ8::Avx512Vnni(k);
            }
            if let Ok(k) = Avx512Q8::new() {
                return BestQ8::Avx512(k);
            }
            if let Ok(k) = Avx2Q8::new() {
                return BestQ8::Avx2(k);
            }
        }
        BestQ8::baseline()
    }

    /// Construct the scalar reference backend.
    #[must_use]
    pub const fn scalar() -> BestQ8 {
        BestQ8::Scalar(ScalarQ8)
    }

    /// Construct the AVX2 backend if this processor admits it.
    ///
    /// # Errors
    ///
    /// `KernelUnavailable(FeatureMissing)` naming the first missing feature.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    pub fn avx2() -> Result<BestQ8, Refusal> {
        Avx2Q8::new().map(BestQ8::Avx2)
    }

    /// Construct the AVX-512BW backend if this processor admits it.
    ///
    /// # Errors
    ///
    /// `KernelUnavailable(FeatureMissing)` naming the first missing feature.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    pub fn avx512() -> Result<BestQ8, Refusal> {
        Avx512Q8::new().map(BestQ8::Avx512)
    }

    /// Construct the AVX-512 VNNI backend if this processor admits it.
    ///
    /// # Errors
    ///
    /// `KernelUnavailable(FeatureMissing)` naming the first missing feature.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    pub fn avx512_vnni() -> Result<BestQ8, Refusal> {
        Avx512VnniQ8::new().map(BestQ8::Avx512Vnni)
    }

    /// Construct the arm64 NEON + `FEAT_DotProd` (`sdot`) backend.
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_feature = "dotprod"
    ))]
    #[must_use]
    pub const fn neon_dotprod() -> BestQ8 {
        BestQ8::NeonDotProd(NeonDotProdQ8::new())
    }

    /// Construct the baseline arm64 NEON backend.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[must_use]
    pub const fn neon() -> BestQ8 {
        BestQ8::Neon(NeonQ8::new())
    }

    /// The short canonical name of this backend (`"avx512-vnni"`, `"avx512"`,
    /// `"avx2"`, `"neon-dotprod"`, `"neon"`, or `"scalar"`), matching [`crate::backends`].
    #[must_use]
    pub const fn backend_name(&self) -> &'static str {
        match self {
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            BestQ8::Avx512Vnni(_) => "avx512-vnni",
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            BestQ8::Avx512(_) => "avx512",
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            BestQ8::Avx2(_) => "avx2",
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_feature = "dotprod"
            ))]
            BestQ8::NeonDotProd(_) => "neon-dotprod",
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            BestQ8::Neon(_) => "neon",
            BestQ8::Scalar(_) => "scalar",
        }
    }

    /// The backend when no x86 SIMD backend is admitted: NEON `dotprod` when
    /// the target baseline has it, else baseline NEON.
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_feature = "dotprod"
    ))]
    fn baseline() -> BestQ8 {
        BestQ8::NeonDotProd(NeonDotProdQ8::new())
    }

    /// The backend when no x86 SIMD backend is admitted: NEON where the
    /// target has it.
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        not(target_feature = "dotprod")
    ))]
    fn baseline() -> BestQ8 {
        BestQ8::Neon(NeonQ8::new())
    }

    /// The backend when no x86 SIMD backend is admitted: the scalar oracle.
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    fn baseline() -> BestQ8 {
        BestQ8::Scalar(ScalarQ8)
    }

    /// Which x86-64 backend [`BestQ8::detect`] chooses for a processor with
    /// these words, by its [`Q8Kernels::name`]: `"avx512vnni-q8"` if
    /// [`dispatch::decide_vnni`] admits them, else `"avx512bw-q8"` if
    /// [`dispatch::decide`] does, else `"avx2-q8"` if [`dispatch::decide_avx2`]
    /// does, else `"scalar-q8"`. A pure function, on every target.
    #[must_use]
    pub fn select_x86_kind(words: &CpuWords) -> &'static str {
        if dispatch::decide_vnni(words).is_ok() {
            "avx512vnni-q8"
        } else if dispatch::decide(words).is_ok() {
            "avx512bw-q8"
        } else if dispatch::decide_avx2(words).is_ok() {
            "avx2-q8"
        } else {
            "scalar-q8"
        }
    }

    /// The backend held.
    fn kernels(&self) -> &dyn Q8Kernels {
        match self {
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            BestQ8::Avx512Vnni(k) => k,
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            BestQ8::Avx512(k) => k,
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            BestQ8::Avx2(k) => k,
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_feature = "dotprod"
            ))]
            BestQ8::NeonDotProd(k) => k,
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            BestQ8::Neon(k) => k,
            BestQ8::Scalar(k) => k,
        }
    }
}

/// Every method is the held backend's.
impl Q8Kernels for BestQ8 {
    fn name(&self) -> &'static str {
        self.kernels().name()
    }

    fn enter(&self) -> Result<(), EncoderError> {
        match self {
            // The scalar oracle's own `enter` checks nothing; here, as the
            // chosen backend, it checks the host's environment like every
            // SIMD backend does (on every worker thread that enters it).
            BestQ8::Scalar(_) => dispatch::host_fp_env().map_err(EncoderError::Kernel),
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            BestQ8::Avx512Vnni(k) => k.enter(),
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            BestQ8::Avx512(k) => k.enter(),
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            BestQ8::Avx2(k) => k.enter(),
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_feature = "dotprod"
            ))]
            BestQ8::NeonDotProd(k) => k.enter(),
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            BestQ8::Neon(k) => k.enter(),
        }
    }

    fn attn_scores_head(
        &self,
        q: &[f32],
        keys_t: &[f32],
        stride: usize,
        first: usize,
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), EncoderError> {
        self.kernels()
            .attn_scores_head(q, keys_t, stride, first, scale, out)
    }

    fn attn_weighted_sum_head(
        &self,
        weights: &[f32],
        values: &[f32],
        stride: usize,
        first: usize,
        out: &mut [f32],
    ) -> Result<(), EncoderError> {
        self.kernels()
            .attn_weighted_sum_head(weights, values, stride, first, out)
    }

    fn q8_dot_i32(&self, a: &[i8], b: &[i8]) -> Result<i32, EncoderError> {
        self.kernels().q8_dot_i32(a, b)
    }

    fn q8_matvec_i32(&self, m: &Q8Matrix, xq: &[i8], acc: &mut [i32]) -> Result<(), EncoderError> {
        self.kernels().q8_matvec_i32(m, xq, acc)
    }

    fn q8_matmat_i32(
        &self,
        m: &Q8Matrix,
        xq: &[i8],
        seq: usize,
        acc: &mut [i32],
    ) -> Result<(), EncoderError> {
        self.kernels().q8_matmat_i32(m, xq, seq, acc)
    }

    fn q8_matmat_rows_i32(
        &self,
        m: &Q8Matrix,
        row_start: usize,
        row_count: usize,
        xq: &[i8],
        seq: usize,
        acc: &mut [i32],
    ) -> Result<(), EncoderError> {
        self.kernels()
            .q8_matmat_rows_i32(m, row_start, row_count, xq, seq, acc)
    }

    fn silu_mul_slice(&self, gate: &mut [f32], up: &[f32]) -> Result<(), EncoderError> {
        self.kernels().silu_mul_slice(gate, up)
    }

    fn softmax_slice(&self, scores: &mut [f32]) -> Result<(), EncoderError> {
        self.kernels().softmax_slice(scores)
    }
}
