//! The certified binary32 primitives: their names and signatures, frozen.
//!
//! The encoder runtime's port brings the correctly rounded `exp` and `silu`
//! (a binary64 stage, then a double-double one, never a host library). Until
//! it lands, both **refuse** every argument with
//! [`Refusal::NumericPrimitiveUnresolved`]: a caller fails closed, and no
//! value is ever computed by a stand-in.

use crate::refusal::Refusal;

/// A certified primitive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Primitive {
    /// e^x.
    Exp,
    /// ln(1 + x).
    Log1p,
    /// sin x.
    Sin,
    /// cos x.
    Cos,
    /// erf x.
    Erf,
    /// The erf form of GELU, `x (1 + erf(x / sqrt 2)) / 2`.
    Gelu,
}

/// e^x, correctly rounded.
///
/// # Errors
///
/// [`Refusal::NumericPrimitiveUnresolved`]: always, until the certified
/// primitive is ported.
pub fn exp(x: f32) -> Result<f32, Refusal> {
    Err(Refusal::NumericPrimitiveUnresolved {
        primitive: Primitive::Exp,
        argument: x.to_bits(),
    })
}

/// `x * sigmoid(x)`, through the certified `exp`.
///
/// # Errors
///
/// As [`exp`].
pub fn silu(x: f32) -> Result<f32, Refusal> {
    exp(-x).map(|e| x / (1.0 + e))
}
