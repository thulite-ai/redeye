//! The sequential binary32 operations the Q8 seam's defaults read.

use crate::prim;
use crate::refusal::Refusal;

/// `sum over ascending i of a[i] * b[i]` from +0, one multiply then one add
/// per term, each rounded; never a fused multiply-add.
#[must_use]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0.0, |acc, (x, y)| acc + x * y)
}

/// Two-pass softmax in place: the maximum `m`, then `e_j = exp(s_j - m)`
/// summed in ascending order, then each `e_j / sum`.
///
/// # Errors
///
/// As [`prim::exp`].
#[allow(
    clippy::arithmetic_side_effects,
    reason = "binary32 arithmetic, the profile's fixed sequence"
)]
pub fn softmax(scores: &mut [f32]) -> Result<(), Refusal> {
    let mut max: Option<f32> = None;
    for v in scores.iter() {
        if max.is_none_or(|m| *v > m) {
            max = Some(*v);
        }
    }
    let Some(max) = max else { return Ok(()) };
    let mut sum = 0.0_f32;
    for v in scores.iter_mut() {
        *v = prim::exp(*v - max)?;
        sum += *v;
    }
    for v in scores.iter_mut() {
        *v /= sum;
    }
    Ok(())
}
