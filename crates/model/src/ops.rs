//! Dense operators with fixed binary32 operation sequences.
//!
//! Every reduction runs over ascending index from an accumulator of `+0.0`,
//! one multiply then one add per term, each rounded (`acc = acc + a[k] * b[k]`).

use crate::prim;
use crate::refusal::Refusal;

/// `sum a[k] * b[k]` over ascending `k`, from +0, each operation rounded.
/// The shorter slice's length is used; callers pass equal lengths.
#[must_use]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0.0, |acc, (x, y)| acc + x * y)
}

/// A count as binary32 (exact: counts are at most `MAX_DIMENSION`, 2^18).
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "counts are bounded by MAX_DIMENSION = 2^18, exact in binary32"
)]
pub fn count(n: usize) -> f32 {
    n as f32
}

/// `1 / sqrt(sum(x^2) / n + eps)`: the RMS norm's reciprocal scale.
#[must_use]
pub fn inverse_rms(x: &[f32], eps: f32) -> f32 {
    let squares = x.iter().fold(0.0, |acc, v| acc + v * v);
    1.0 / prim::sqrt(squares / count(x.len()) + eps)
}

/// `1 / sqrt(sum(x^2) + eps)`: `l2norm`'s reciprocal length, the sum of
/// squares one sequential accumulator over ascending index from +0.
#[must_use]
pub fn inverse_l2(x: &[f32], eps: f32) -> f32 {
    let squares = x.iter().fold(0.0, |acc, v| acc + v * v);
    1.0 / prim::sqrt(squares + eps)
}

/// Scale `x` to unit length in place: `x * (1 / sqrt(sum(x^2) + eps))`.
pub fn l2_normalize(x: &mut [f32], eps: f32) {
    let r = inverse_l2(x, eps);
    for v in x.iter_mut() {
        *v *= r;
    }
}

/// Rotate the leading `2 * cos.len()` elements of `x` by the half-split
/// pairing: element `i` pairs with `i + half`, `x_i' = x_i * cos_i +
/// (-x_{i+half}) * sin_i` and `x_{i+half}' = x_{i+half} * cos_i + x_i *
/// sin_i`. Elements past the rotary width pass through unchanged.
pub fn rope(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    let (first, rest) = x.split_at_mut(half.min(x.len()));
    let second = rest.get_mut(..half).unwrap_or_default();
    for (((a, b), c), s) in first.iter_mut().zip(second.iter_mut()).zip(cos).zip(sin) {
        let low = *a;
        let high = *b;
        *a = low * c + (-high) * s;
        *b = high * c + low * s;
    }
}

/// The two-pass softmax in place: the first maximum `m` (a later equal
/// value does not replace it), `e_j = exp(s_j - m)`, their sum over
/// ascending `j` from +0, then `e_j / sum`.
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
