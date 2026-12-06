//! Independent, unselected primitives needed by a future joint head.
//!
//! No schema encoder, head routing, decoder, checkpoint/profile extension or
//! actual Clef parity. Shape/data admission happens before arithmetic. Returned
//! vectors are whole results; a failed calculation publishes no partial result.
//! `LayerNorm`/pooling reductions ascend from +0. GELU is explicitly the bounded
//! erf-form quadrature below, NOT a certified correctly-rounded q35 primitive.

use crate::{ops, prim, refusal::Refusal};
use alloc::vec::Vec;
use core::ops::Range;
use redeye_core::bounds::runtime::{HEAD_GELU_PANELS, MAX_DIMENSION, MAX_POSITIONS};

/// Named transient primitive refusal; no durable or wire values allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// A zero/mismatched length, empty span or inconsistent group layout.
    Shape,
    /// A dimension/position/group count exceeds its existing bound or overflows.
    Bound,
    /// An operand/result is nonfinite, or epsilon is not positive and finite.
    Nonfinite,
    /// Fallible output allocation failed.
    Resource,
    /// An existing certified primitive refused its numerical input.
    Primitive(Refusal),
}
fn finite(values: &[f32]) -> Result<(), Fault> {
    if values.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(Fault::Nonfinite)
    }
}
fn output(n: usize) -> Result<Vec<f32>, Fault> {
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(|_| Fault::Resource)?;
    out.resize(n, 0.0);
    Ok(out)
}

/// Centered `LayerNorm` with biased variance, then plain gamma and beta.
/// # Errors
/// Named bound, shape, epsilon, nonfinite result or allocation refusal.
pub fn layer_norm(x: &[f32], gamma: &[f32], beta: &[f32], eps: f32) -> Result<Vec<f32>, Fault> {
    if x.len() > MAX_DIMENSION {
        return Err(Fault::Bound);
    }
    if x.is_empty() || x.len() != gamma.len() || x.len() != beta.len() {
        return Err(Fault::Shape);
    }
    finite(x)?;
    finite(gamma)?;
    finite(beta)?;
    if !eps.is_finite() || eps <= 0.0 {
        return Err(Fault::Nonfinite);
    }
    let count = ops::count(x.len());
    let mean = x.iter().fold(0.0, |sum, v| sum + v) / count;
    let variance = x.iter().fold(0.0, |sum, v| {
        let d = v - mean;
        sum + d * d
    }) / count;
    let denominator = prim::sqrt(variance + eps);
    if !mean.is_finite() || !denominator.is_finite() || denominator <= 0.0 {
        return Err(Fault::Nonfinite);
    }
    let mut out = output(x.len())?;
    for (((o, v), g), b) in out.iter_mut().zip(x).zip(gamma).zip(beta) {
        *o = ((v - mean) / denominator) * g + b;
    }
    finite(&out)?;
    Ok(out)
}

/// Mean of the nonempty half-open row span in a flat row-major matrix.
/// At most `MAX_POSITIONS` rows and `MAX_DIMENSION` columns are admitted; caller
/// storage is borrowed and at most one output row is allocated.
/// # Errors
/// Named shape, bound, nonfinite input/result or allocation refusal.
pub fn mean_span(values: &[f32], width: usize, span: Range<usize>) -> Result<Vec<f32>, Fault> {
    if width == 0 || width > MAX_DIMENSION {
        return Err(Fault::Bound);
    }
    if !values.len().is_multiple_of(width) {
        return Err(Fault::Shape);
    }
    let rows = values.len().checked_div(width).ok_or(Fault::Shape)?;
    if rows > MAX_POSITIONS {
        return Err(Fault::Bound);
    }
    if span.start >= span.end || span.end > rows {
        return Err(Fault::Shape);
    }
    finite(values)?;
    let mut out = output(width)?;
    for row in values.chunks_exact(width).take(span.end).skip(span.start) {
        for (sum, value) in out.iter_mut().zip(row) {
            *sum += value;
        }
    }
    let count = ops::count(span.end.saturating_sub(span.start));
    for value in &mut out {
        *value /= count;
    }
    finite(&out)?;
    Ok(out)
}

/// One softmax per declared nonempty group, preserving exact option order.
/// At most `MAX_POSITIONS` groups and `MAX_DIMENSION` total scores are admitted.
/// # Errors
/// Named layout/bound, nonfinite input/result, allocation or primitive refusal.
pub fn score_groups(scores: &[f32], counts: &[usize]) -> Result<Vec<Vec<f32>>, Fault> {
    if scores.len() > MAX_DIMENSION || counts.len() > MAX_POSITIONS {
        return Err(Fault::Bound);
    }
    if counts.is_empty() || counts.contains(&0) {
        return Err(Fault::Shape);
    }
    let total = counts
        .iter()
        .try_fold(0_usize, |n, count| n.checked_add(*count))
        .ok_or(Fault::Bound)?;
    if total > MAX_DIMENSION {
        return Err(Fault::Bound);
    }
    if total != scores.len() {
        return Err(Fault::Shape);
    }
    finite(scores)?;
    let mut groups = Vec::new();
    groups
        .try_reserve_exact(counts.len())
        .map_err(|_| Fault::Resource)?;
    let mut rest = scores;
    for count in counts {
        let (group, next) = rest.split_at_checked(*count).ok_or(Fault::Shape)?;
        let mut values = output(*count)?;
        values.copy_from_slice(group);
        ops::softmax(&mut values).map_err(Fault::Primitive)?;
        finite(&values)?;
        groups.push(values);
        rest = next;
    }
    Ok(groups)
}

/// Experimental erf-form GELU: x * (1 + erf(x / sqrt(2))) / 2.
///
/// Composite Simpson integration uses `HEAD_GELU_PANELS` panels, binary64
/// accumulation, and the existing correctly-rounded binary32 exp per sample.
/// For |x| >= 8, use the asymptote (absolute tail error below 6e-15 at the
/// transition). This is NOT exact erf, tanh GELU, or a q35 profile extension.
/// The frozen synthetic grid has a 2e-6 absolute-error check; that empirical
/// envelope is not an exact-rounding guarantee for every binary32 value.
/// # Errors
/// Nonfinite input or named existing exp refusal. Work is bounded per scalar.
#[allow(
    clippy::manual_midpoint,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "documented quadrature/order; erf in [0,1] makes the explicit probability sum bounded"
)]
pub fn gelu_erf_reference(x: f32) -> Result<f32, Fault> {
    if !x.is_finite() {
        return Err(Fault::Nonfinite);
    }
    // not-a-redeye-bound: numerical tail approximation transition, not admission
    if x.abs() >= 8.0 {
        return Ok(if x > 0.0 { x } else { 0.0 });
    }
    let end = f64::from(x.abs()) * core::f64::consts::FRAC_1_SQRT_2;
    let step = end / HEAD_GELU_PANELS as f64;
    let mut sum = 0.0_f64;
    for i in 0..=HEAD_GELU_PANELS {
        let t = (i as f64 * step) as f32;
        let value = f64::from(prim::exp(-(t * t)).map_err(Fault::Primitive)?);
        let weight = if i == 0 || i == HEAD_GELU_PANELS {
            1.0
        } else if i.is_multiple_of(2) {
            2.0
        } else {
            4.0
        };
        sum += weight * value;
    }
    let erf = (core::f64::consts::FRAC_2_SQRT_PI * step * sum / 3.0).min(1.0);
    let probability = if x < 0.0 {
        (1.0 - erf) * 0.5
    } else {
        (1.0 + erf) * 0.5
    };
    Ok((f64::from(x) * probability) as f32)
}
