//! The architecture-specific backends: the only module of the workspace
//! where `unsafe` code is allowed. Every `unsafe` block here carries a
//! `// SAFETY:` comment naming the feature check or bound that makes it
//! sound.
#![allow(
    unsafe_code,
    reason = "SIMD intrinsics; each block is checked by a feature probe and a bound"
)]

use core::sync::atomic::{AtomicU8, Ordering};

use redeye_model::quant_i8::{Q8Kernels, ScalarQ8};

pub mod dispatch;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) mod q8_avx2;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) mod q8_avx512;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) mod q8_avx512_elem;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) mod q8_avx512_vnni;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) mod q8_neon;
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "dotprod"
))]
pub(crate) mod q8_neon_dotprod;

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub use q8_avx2::Avx2Q8;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub use q8_avx512::Avx512Q8;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub use q8_avx512_vnni::Avx512VnniQ8;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub use q8_neon::NeonQ8;
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "dotprod"
))]
pub use q8_neon_dotprod::NeonDotProdQ8;

#[cfg(test)]
mod tests;

/// Every backend name this build carries, the scalar first.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub const NAMES: &[&str] = &["scalar", "avx2", "avx512", "avx512-vnni"];

/// Every backend name this build carries, the scalar first.
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "dotprod"
))]
pub const NAMES: &[&str] = &["scalar", "neon", "neon-dotprod"];

/// Every backend name this build carries, the scalar first.
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    not(target_feature = "dotprod")
))]
pub const NAMES: &[&str] = &["scalar", "neon"];

/// Every backend name this build carries, the scalar first.
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon")
)))]
pub const NAMES: &[&str] = &["scalar"];

const TAG_UNINIT: u8 = 0;
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
const TAG_SCALAR: u8 = 1;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
const TAG_AVX2: u8 = 2;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
const TAG_AVX512: u8 = 3;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
const TAG_AVX512_VNNI: u8 = 4;
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    not(target_feature = "dotprod")
))]
const TAG_NEON: u8 = 5;
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "dotprod"
))]
const TAG_NEON_DOTPROD: u8 = 6;

static DETECTED: AtomicU8 = AtomicU8::new(TAG_UNINIT);

fn probe_tag() -> u8 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        if Avx512VnniQ8::new().is_ok() {
            return TAG_AVX512_VNNI;
        }
        if Avx512Q8::new().is_ok() {
            return TAG_AVX512;
        }
        if Avx2Q8::new().is_ok() {
            return TAG_AVX2;
        }
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_feature = "dotprod"
    ))]
    {
        TAG_NEON_DOTPROD
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        not(target_feature = "dotprod")
    ))]
    {
        TAG_NEON
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        TAG_SCALAR
    }
}

fn cached_tag() -> u8 {
    let tag = DETECTED.load(Ordering::Acquire);
    if tag != TAG_UNINIT {
        return tag;
    }
    let probed = probe_tag();
    DETECTED.store(probed, Ordering::Release);
    probed
}

/// The fastest backend this processor admits, cached on first call.
#[must_use]
pub(crate) fn select() -> &'static dyn Q8Kernels {
    match cached_tag() {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        TAG_AVX512_VNNI => {
            // SAFETY: `BACKEND` is a local `static` reachable solely through
            // this `TAG_AVX512_VNNI` match arm; `cached_tag()` stores that tag
            // only after `Avx512VnniQ8::new()` succeeded via CPUID and XCR0 on
            // this processor, and processor features are invariant for the process.
            static BACKEND: Avx512VnniQ8 =
                Avx512VnniQ8::from_admitted(unsafe { dispatch::AdmittedVnni::assume_admitted() });
            &BACKEND
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        TAG_AVX512 => {
            // SAFETY: `BACKEND` is a local `static` reachable solely through
            // this `TAG_AVX512` match arm; `cached_tag()` stores that tag
            // only after `Avx512Q8::new()` succeeded via CPUID and XCR0 on
            // this processor, and processor features are invariant for the process.
            static BACKEND: Avx512Q8 =
                Avx512Q8::from_admitted(unsafe { dispatch::Admitted::assume_admitted() });
            &BACKEND
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        TAG_AVX2 => {
            // SAFETY: `BACKEND` is a local `static` reachable solely through
            // this `TAG_AVX2` match arm; `cached_tag()` stores that tag
            // only after `Avx2Q8::new()` succeeded via CPUID and XCR0 on
            // this processor, and processor features are invariant for the process.
            static BACKEND: Avx2Q8 =
                Avx2Q8::from_admitted(unsafe { dispatch::AdmittedAvx2::assume_admitted() });
            &BACKEND
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_feature = "dotprod"
        ))]
        TAG_NEON_DOTPROD => {
            static BACKEND: NeonDotProdQ8 = NeonDotProdQ8::new();
            &BACKEND
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            not(target_feature = "dotprod")
        ))]
        TAG_NEON => {
            static BACKEND: NeonQ8 = NeonQ8::new();
            &BACKEND
        }
        _ => &ScalarQ8,
    }
}

/// The short name of the backend [`select`] returns on this processor,
/// matching an entry in [`NAMES`].
#[must_use]
pub(crate) fn active_backend_name() -> &'static str {
    match cached_tag() {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        TAG_AVX512_VNNI => "avx512-vnni",
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        TAG_AVX512 => "avx512",
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        TAG_AVX2 => "avx2",
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_feature = "dotprod"
        ))]
        TAG_NEON_DOTPROD => "neon-dotprod",
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            not(target_feature = "dotprod")
        ))]
        TAG_NEON => "neon",
        _ => "scalar",
    }
}
