//! The floating-point environment every backend must establish.

/// The MXCSR value a SIMD backend runs under: every exception masked, round
/// to nearest, FTZ and DAZ off.
pub const MXCSR: u32 = 0x1f80;

/// The arm64 FPCR value a NEON backend runs under: every bit clear (round to
/// nearest, no flush to zero, no default NaN, no traps).
pub const FPCR: u64 = 0;
