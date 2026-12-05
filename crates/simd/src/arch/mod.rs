//! The architecture-specific backends: the only module of the workspace
//! where `unsafe` code is allowed. Every `unsafe` block here carries a
//! `// SAFETY:` comment naming the feature check or bound that makes it
//! sound. The backends are ported in a later slice; until then the scalar
//! reference is the only one.
#![allow(
    unsafe_code,
    reason = "SIMD intrinsics; each block is checked by a feature probe and a bound"
)]

/// Every backend name this build carries, the scalar first.
pub const NAMES: &[&str] = &["scalar"];
