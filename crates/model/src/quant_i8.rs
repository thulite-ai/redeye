//! The exact symmetric Q8 matrix kernel, profile `q8-i32-sequential-v1`,
//! and the one linear layer an encoder runs in either
//! binary32 or Q8.
//!
//! A [`Q8Matrix`] holds each output row's weights as `i8` in [-127, 127]
//! with one positive finite binary32 scale per row (`max |w| / 127`, or 1
//! for a row of zeros). An activation vector is quantized once per call the
//! same way, with one scale for the vector. A row or vector whose largest
//! magnitude is so small that `max |v| / 127` rounds to zero
//! (`0 < max |v| <= 63 * 2^-149`, about 8.8e-44) is refused as `QuantScale`,
//! never zeroed. Each output is then
//!
//! ```text
//! acc = sum over ascending k of i32(x_q[k]) * i32(w_q[k])      (exact, in i32)
//! y   = f32(acc) * (x_scale * w_scale) [+ bias]                 (each rounded)
//! ```
//!
//! Rounding to an integer is to nearest with ties to even, after clamping to
//! [-127, 127]. The integer sum is exact: at most
//! `redeye_core::bounds::encoder::Q8_COLS_MAX` (65,536) products of at most
//! 127 * 127 each is below `i32::MAX`, so no order of summation can differ,
//! and every later SIMD backend (VNNI, AVX2, NEON) must equal this one bit
//! for bit. The binary32 tail is the profile's fixed sequence: `acc`
//! converted (rounded to nearest even past 2^24), the two scales multiplied,
//! then the product, then the bias.
//!
//! # The integer seam
//!
//! Only the integer sums go through a backend: [`Q8Kernels`] computes
//! `acc` (one dot product, or a whole matrix against one quantized vector),
//! and [`q8_linear_with`] keeps the quantization of `x` and the binary32 tail
//! here, in safe code, the same for every backend. [`ScalarQ8`] is the
//! oracle and the fallback: [`q8_dot_i32`] itself. Since every admitted sum
//! is exact in `i32` (at most `Q8_COLS_MAX * 128 * 128 = 2^30` in
//! magnitude, whatever the order), a backend that forms the same exact
//! products and adds them exactly in any order returns the same integers,
//! and every output's bits are then the scalar's. A backend checks its
//! execution environment in [`Q8Kernels::enter`], which every `_with_q8`
//! entry point calls first, before any other check.
//!
//! # The attention seam
//!
//! The same trait carries the encoder's two binary32 attention products,
//! one head and one query at a time: [`Q8Kernels::attn_scores_head`]
//! (`Q·K^T`, every key of a window) and [`Q8Kernels::attn_weighted_sum_head`]
//! (`P·V`, every coordinate of a head). Their defaults are this module's
//! [`attn_scores`] and [`attn_weighted_sum`], and every backend must give
//! their bits exactly. Each output is one fixed sequence of binary32
//! operations, rounded to nearest with ties to even:
//!
//! ```text
//! score[t] = ((((+0 + q[0] * k[0][j]) + q[1] * k[1][j]) + ...) + q[D-1] * k[D-1][j]) * scale
//! out[d]   = ((+0 + p[0] * v[first][d]) + p[1] * v[first + 1][d]) + ...
//! ```
//!
//! with `j = first + t`: one multiply then one add per term, each rounded,
//! never a fused multiply-add, over ascending `d` (a score) or ascending `j`
//! (an output coordinate). That is `ops::dot(q, k_j) * scale` and the
//! encoder's `out[d] += p_j * v_j[d]`, the operations the encoder ran
//! before the seam, in their order. A score's lanes are keys and an
//! output's lanes are coordinates: a SIMD backend holds independent outputs
//! in its lanes and never sums across them, so no order changes and every
//! bit is the scalar's. The keys are passed transposed (coordinate `d` of
//! key `j` at `keys_t[d * stride + j]`) so that the keys a score's lanes hold
//! are adjacent in memory; the values as stored (coordinate `d` of value `j`
//! at `values[j * stride + d]`). A backend checks its floating-point
//! environment (`enter`) at each call, before the shapes, and then the
//! shapes with [`check_attn_scores`] and [`check_attn_weighted_sum`], the
//! checks the defaults make.

use alloc::vec::Vec;

/// The longest admitted Q8 dot product, re-exported for the backends of
/// [`Q8Kernels`] (which check it before any kernel runs).
pub use redeye_core::bounds::encoder::Q8_COLS_MAX;
use redeye_core::bounds::runtime::MAX_DIMENSION;

use crate::encoder::EncoderError;
use crate::exec::{Executor, Inline, Lanes, Spread};
use crate::ops;

/// The profile's name.
pub const Q8_PROFILE: &str = "q8-i32-sequential-v1";

/// The largest quantized magnitude: the range is symmetric, so -128 is
/// never written and is refused when read.
pub const Q8_LEVEL: i8 = 127;

/// 1.5 * 2^23: adding then subtracting it rounds a binary32 of magnitude
/// below 2^22 to an integer, to nearest with ties to even (binary32's own
/// rounding does the work).
const ROUNDER: f32 = 12_582_912.0;

fn zeros_f32(n: usize) -> Result<Vec<f32>, EncoderError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| EncoderError::Resource)?;
    v.resize(n, 0.0);
    Ok(v)
}

fn copy_of<T: Copy>(values: &[T]) -> Result<Vec<T>, EncoderError> {
    let mut v = Vec::new();
    v.try_reserve_exact(values.len())
        .map_err(|_| EncoderError::Resource)?;
    v.extend_from_slice(values);
    Ok(v)
}

fn all_finite(values: &[f32]) -> bool {
    values.iter().all(|v| v.is_finite())
}

fn level() -> f32 {
    f32::from(Q8_LEVEL)
}

/// `max |v|` over ascending index from +0.
fn max_abs(values: &[f32]) -> f32 {
    values
        .iter()
        .fold(0.0_f32, |m, v| if v.abs() > m { v.abs() } else { m })
}

/// The scale of a vector of finite values: `max |v| / 127`, or 1 when every
/// value is zero.
fn scale_of(values: &[f32]) -> f32 {
    let m = max_abs(values);
    if m == 0.0 { 1.0 } else { m / level() }
}

/// `v / scale` clamped to [-127, 127], then rounded to nearest, ties to
/// even.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the value is an integer in [-127, 127] after the clamp and the rounding"
)]
fn quantize_one(v: f32, scale: f32) -> i8 {
    let q = (v / scale).clamp(-level(), level());
    let rounded = (q + ROUNDER) - ROUNDER;
    i8::try_from(rounded as i32).unwrap_or(0)
}

/// Quantize one vector into the slice `out`, as long as it, returning its
/// scale: [`quantize_into`]'s values, into a caller's buffer.
fn quantize_slice(values: &[f32], out: &mut [i8]) -> Result<f32, EncoderError> {
    if out.len() != values.len() {
        return Err(EncoderError::Shape);
    }
    let scale = scale_of(values);
    if !scale.is_finite() || scale <= 0.0 {
        return Err(EncoderError::QuantScale);
    }
    for (slot, v) in out.iter_mut().zip(values) {
        *slot = quantize_one(*v, scale);
    }
    Ok(scale)
}

/// Quantize one vector into `out`, returning its scale.
fn quantize_into(values: &[f32], out: &mut Vec<i8>) -> Result<f32, EncoderError> {
    let scale = scale_of(values);
    if !scale.is_finite() || scale <= 0.0 {
        return Err(EncoderError::QuantScale);
    }
    out.try_reserve(values.len())
        .map_err(|_| EncoderError::Resource)?;
    out.extend(values.iter().map(|v| quantize_one(*v, scale)));
    Ok(scale)
}

/// Per-vector symmetric activation quantization: `scale = max |x| / 127`
/// (1 for a vector of zeros) and each value rounded as the weights are.
///
/// # Errors
///
/// `Shape` for an empty vector, `Bound` past `Q8_COLS_MAX`, `Nonfinite` for
/// a NaN or infinite value, `QuantScale` if `max |x| / 127` rounds to zero
/// (`0 < max |x| <= 63 * 2^-149`), `Resource` on allocation failure.
pub fn quantize_activations_i8(x: &[f32]) -> Result<(Vec<i8>, f32), EncoderError> {
    if x.is_empty() {
        return Err(EncoderError::Shape);
    }
    if x.len() > Q8_COLS_MAX {
        return Err(EncoderError::Bound);
    }
    if !all_finite(x) {
        return Err(EncoderError::Nonfinite);
    }
    let mut q = Vec::new();
    q.try_reserve_exact(x.len())
        .map_err(|_| EncoderError::Resource)?;
    let scale = quantize_into(x, &mut q)?;
    Ok((q, scale))
}

/// The exact sequential `i32` dot product over ascending index.
///
/// # Errors
///
/// `Shape` if the lengths differ, `Bound` past `Q8_COLS_MAX` (within it no
/// sum of values in [-128, 127] can overflow, so the checked additions
/// never refuse).
pub fn q8_dot_i32(a: &[i8], b: &[i8]) -> Result<i32, EncoderError> {
    if a.len() != b.len() {
        return Err(EncoderError::Shape);
    }
    if a.len() > Q8_COLS_MAX {
        return Err(EncoderError::Bound);
    }
    a.iter().zip(b).try_fold(0_i32, |acc, (x, y)| {
        i32::from(*x)
            .checked_mul(i32::from(*y))
            .and_then(|p| acc.checked_add(p))
            .ok_or(EncoderError::Bound)
    })
}

/// The integer dot-product seam of the Q8 profile (`q8-i32-sequential-v1`).
///
/// Every implementation must return the exact same `i32` sums as
/// [`ScalarQ8`] (and [`q8_dot_i32`]) for every admitted input up to
/// `Q8_COLS_MAX`, and must refuse shape mismatches, over-bound lengths and
/// invalid execution environments rather than guessing or reading out of
/// bounds. Hardware backends enforce the target's floating-point control
/// register (MXCSR on x86-64, FPCR on arm64) through [`Q8Kernels::enter`] on
/// floating-point entry points (`attn_scores_head`, `attn_weighted_sum_head`,
/// `silu_mul_slice`, `softmax_slice`, and the `q8_linear*` wrappers), while
/// [`ScalarQ8`] relies on the caller's IEEE-754 ties-to-even environment and
/// direct pure-integer `q8_dot_i32`, `q8_matvec_i32`, and `q8_matmat_i32`
/// calls perform integer-only arithmetic independent of FP control state.
pub trait Q8Kernels: core::fmt::Debug {
    /// The backend's name, for evidence.
    fn name(&self) -> &'static str;

    /// Called at request entry before any Q8 arithmetic; hardware backends
    /// check MXCSR's control bits here.
    ///
    /// # Errors
    ///
    /// `EncoderError::Kernel` when the execution environment is not the
    /// profile's.
    fn enter(&self) -> Result<(), EncoderError>;

    /// Exact `i32` dot product `sum_k i32(a[k]) * i32(b[k])`.
    ///
    /// # Errors
    ///
    /// `Shape` if `a.len() != b.len()`, `Bound` if `a.len() > Q8_COLS_MAX`.
    fn q8_dot_i32(&self, a: &[i8], b: &[i8]) -> Result<i32, EncoderError>;

    /// Exact `i32` matrix-vector products `acc[r] = dot(xq, m.row(r))`.
    ///
    /// Hardware backends may override this to process multiple rows against
    /// one stream of `xq` while preserving exact `i32` equality with
    /// [`ScalarQ8`].
    ///
    /// # Errors
    ///
    /// `Shape` if `xq.len() != m.cols()` or `acc.len() != m.rows()`,
    /// `Bound` if `m.cols() > Q8_COLS_MAX`.
    fn q8_matvec_i32(&self, m: &Q8Matrix, xq: &[i8], acc: &mut [i32]) -> Result<(), EncoderError> {
        if xq.len() != m.cols() || acc.len() != m.rows() {
            return Err(EncoderError::Shape);
        }
        if m.cols() > Q8_COLS_MAX {
            return Err(EncoderError::Bound);
        }
        // A matrix has at least one column (`check_dims`); `max(1)` keeps
        // `chunks_exact` from a zero width whatever a caller built.
        for (slot, row) in acc
            .iter_mut()
            .zip(m.weights().chunks_exact(m.cols().max(1)))
        {
            *slot = self.q8_dot_i32(xq, row)?;
        }
        Ok(())
    }

    /// Exact `i32` batched matrix-matrix products for `seq` quantized vectors:
    /// `acc[t * m.rows() + r] = dot(xq[t * m.cols()..(t + 1) * m.cols()], m.row(r))`.
    ///
    /// Hardware backends may override this to reuse each loaded weight row
    /// across multiple tokens in registers while preserving exact `i32`
    /// equality with [`ScalarQ8`].
    ///
    /// # Errors
    ///
    /// `Shape` if `xq.len() != seq * m.cols()` or `acc.len() != seq * m.rows()`,
    /// `Bound` if `m.cols() > Q8_COLS_MAX` or a product overflows.
    fn q8_matmat_i32(
        &self,
        m: &Q8Matrix,
        xq: &[i8],
        seq: usize,
        acc: &mut [i32],
    ) -> Result<(), EncoderError> {
        let cols = m.cols();
        let rows = m.rows();
        let expected_x = seq.checked_mul(cols).ok_or(EncoderError::Bound)?;
        let expected_y = seq.checked_mul(rows).ok_or(EncoderError::Bound)?;
        if xq.len() != expected_x || acc.len() != expected_y {
            return Err(EncoderError::Shape);
        }
        if cols > Q8_COLS_MAX {
            return Err(EncoderError::Bound);
        }
        if seq == 0 {
            return Ok(());
        }
        for (x_row, out_row) in xq
            .chunks_exact(cols.max(1))
            .zip(acc.chunks_exact_mut(rows.max(1)))
        {
            self.q8_matvec_i32(m, x_row, out_row)?;
        }
        Ok(())
    }

    /// Exact `i32` batched matrix-matrix products for a contiguous slice of
    /// weight rows `row_start..row_start + row_count` against `seq` quantized
    /// vectors (`xq` is `seq * m.cols()`, `acc` is `seq * row_count`,
    /// token-major: `acc[t * row_count + r_off] = dot(xq_t, m.row(row_start + r_off))`).
    ///
    /// Hardware backends override this to stream only the worker's weight slice
    /// across all `seq` tokens in full register tiles, eliminating redundant
    /// cross-core weight bandwidth while staying bit-identical to [`ScalarQ8`].
    ///
    /// # Errors
    ///
    /// `Shape` on dimension mismatch or out-of-range row slice, `Bound` past
    /// `Q8_COLS_MAX` or on overflow.
    fn q8_matmat_rows_i32(
        &self,
        m: &Q8Matrix,
        row_start: usize,
        row_count: usize,
        xq: &[i8],
        seq: usize,
        acc: &mut [i32],
    ) -> Result<(), EncoderError> {
        let cols = m.cols();
        let row_end = row_start
            .checked_add(row_count)
            .ok_or(EncoderError::Bound)?;
        if row_end > m.rows() {
            return Err(EncoderError::Shape);
        }
        let expected_x = seq.checked_mul(cols).ok_or(EncoderError::Bound)?;
        let expected_y = seq.checked_mul(row_count).ok_or(EncoderError::Bound)?;
        if xq.len() != expected_x || acc.len() != expected_y {
            return Err(EncoderError::Shape);
        }
        if cols > Q8_COLS_MAX {
            return Err(EncoderError::Bound);
        }
        if seq == 0 || row_count == 0 {
            return Ok(());
        }
        let w_start = row_start.checked_mul(cols).ok_or(EncoderError::Bound)?;
        let w_end = row_end.checked_mul(cols).ok_or(EncoderError::Bound)?;
        let sub_w = m.weights().get(w_start..w_end).ok_or(EncoderError::Shape)?;
        for (x_row, out_row) in xq
            .chunks_exact(cols.max(1))
            .zip(acc.chunks_exact_mut(row_count))
        {
            for (slot, w_row) in out_row.iter_mut().zip(sub_w.chunks_exact(cols.max(1))) {
                *slot = self.q8_dot_i32(x_row, w_row)?;
            }
        }
        Ok(())
    }

    /// Attention's scores of one query against `out.len()` keys of one head
    /// from key `first`: `out[t] = dot(q, k_{first + t}) * scale`, each
    /// score the sequence of the module's documentation ([`attn_scores`]),
    /// coordinate `d` of key `j` at `keys_t[d * stride + j]`.
    ///
    /// The default is `enter`, then [`attn_scores`]. A backend may hold
    /// several keys in its lanes; it must give every score's bits exactly.
    ///
    /// # Errors
    ///
    /// `Kernel` from `enter`, before anything else; then as
    /// [`check_attn_scores`].
    fn attn_scores_head(
        &self,
        q: &[f32],
        keys_t: &[f32],
        stride: usize,
        first: usize,
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), EncoderError> {
        self.enter()?;
        attn_scores(q, keys_t, stride, first, scale, out)
    }

    /// Attention's weighted sum of `weights.len()` values of one head from
    /// value `first`: `out[d] = sum over ascending t of weights[t] *
    /// v_{first + t}[d]` from +0, each coordinate the sequence of the
    /// module's documentation ([`attn_weighted_sum`]), coordinate `d` of
    /// value `j` at `values[j * stride + d]` and `out.len()` coordinates.
    ///
    /// The default is `enter`, then [`attn_weighted_sum`]. A backend may
    /// hold several coordinates in its lanes; it must give every output's
    /// bits exactly.
    ///
    /// # Errors
    ///
    /// `Kernel` from `enter`, before anything else; then as
    /// [`check_attn_weighted_sum`].
    fn attn_weighted_sum_head(
        &self,
        weights: &[f32],
        values: &[f32],
        stride: usize,
        first: usize,
        out: &mut [f32],
    ) -> Result<(), EncoderError> {
        self.enter()?;
        attn_weighted_sum(weights, values, stride, first, out)
    }

    /// Continue accumulating `out[d] += sum_{j} weights[j] * values[(first+j)*stride + d]`
    /// onto an existing `out` buffer without zeroing it, preserving exact
    /// ascending-index 0-ULP summation across disjoint block-sparse key spans
    /// (e.g. `state_sees_no_questions` `[S] ∪ [Q_m]`).
    ///
    /// # Errors
    ///
    /// `Kernel` from `enter`, before anything else; then as
    /// [`check_attn_weighted_sum`].
    fn attn_weighted_sum_head_add(
        &self,
        weights: &[f32],
        values: &[f32],
        stride: usize,
        first: usize,
        out: &mut [f32],
    ) -> Result<(), EncoderError> {
        self.enter()?;
        attn_weighted_sum_add(weights, values, stride, first, out)
    }

    /// Elementwise `gate[i] = prim::silu(gate[i]) * up[i]`, bit-identical to
    /// the scalar `prim::silu` sequence.
    ///
    /// # Errors
    ///
    /// `Kernel` from `enter`, `Shape` if `gate.len() != up.len()`, or
    /// `Primitive` from `prim::silu`.
    fn silu_mul_slice(&self, gate: &mut [f32], up: &[f32]) -> Result<(), EncoderError> {
        self.enter()?;
        if gate.len() != up.len() {
            return Err(EncoderError::Shape);
        }
        for (g, u) in gate.iter_mut().zip(up) {
            *g = crate::prim::silu(*g).map_err(EncoderError::Primitive)? * u;
        }
        Ok(())
    }

    /// Two-pass softmax in place, bit-identical to [`crate::ops::softmax`]:
    /// first maximum `m`, `e_j = prim::exp(s_j - m)`, sequential ascending
    /// sum from `+0.0`, then `e_j / sum`.
    ///
    /// # Errors
    ///
    /// `Kernel` from `enter`, or `Primitive` from `prim::exp`.
    fn softmax_slice(&self, scores: &mut [f32]) -> Result<(), EncoderError> {
        self.enter()?;
        ops::softmax(scores).map_err(EncoderError::Primitive)
    }
}

/// The shapes [`Q8Kernels::attn_scores_head`] admits, for `keys` scores
/// from key `first`: a query of at least one coordinate, a `stride` of at
/// least one, the window inside a row (`first + keys <= stride`), and every
/// coordinate's row of the window inside `keys_t`
/// (`(q.len() - 1) * stride + first + keys <= keys_t.len()`). An empty
/// window is admitted and computes nothing.
///
/// # Errors
///
/// `Shape` for any of those, `Bound` where the index arithmetic would
/// overflow.
pub fn check_attn_scores(
    q: &[f32],
    keys_t: &[f32],
    stride: usize,
    first: usize,
    keys: usize,
) -> Result<(), EncoderError> {
    let last = q.len().checked_sub(1).ok_or(EncoderError::Shape)?;
    if stride == 0 {
        return Err(EncoderError::Shape);
    }
    let past = first.checked_add(keys).ok_or(EncoderError::Bound)?;
    if past > stride {
        return Err(EncoderError::Shape);
    }
    let end = last
        .checked_mul(stride)
        .and_then(|row| row.checked_add(past))
        .ok_or(EncoderError::Bound)?;
    if end > keys_t.len() {
        return Err(EncoderError::Shape);
    }
    Ok(())
}

/// The shapes [`Q8Kernels::attn_weighted_sum_head`] admits, for `weights`
/// values from value `first` and `head_dim` coordinates: a `head_dim` of at
/// least one, a `stride` of at least `head_dim`, and the last value's
/// coordinates inside `values`
/// (`(first + weights - 1) * stride + head_dim <= values.len()`). No
/// weights is admitted and gives zeros.
///
/// # Errors
///
/// `Shape` for any of those, `Bound` where the index arithmetic would
/// overflow.
pub fn check_attn_weighted_sum(
    weights: usize,
    values: &[f32],
    stride: usize,
    first: usize,
    head_dim: usize,
) -> Result<(), EncoderError> {
    if head_dim == 0 || stride < head_dim {
        return Err(EncoderError::Shape);
    }
    let Some(more) = weights.checked_sub(1) else {
        return Ok(());
    };
    let end = first
        .checked_add(more)
        .and_then(|j| j.checked_mul(stride))
        .and_then(|row| row.checked_add(head_dim))
        .ok_or(EncoderError::Bound)?;
    if end > values.len() {
        return Err(EncoderError::Shape);
    }
    Ok(())
}

/// The scalar reference of [`Q8Kernels::attn_scores_head`]: after
/// [`check_attn_scores`], `out` from +0, then for each ascending coordinate
/// `d` every score `out[t] = out[t] + q[d] * keys_t[d * stride + first + t]`
/// (one multiply, one add, each rounded), then `out[t] = out[t] * scale`.
/// Each score is the module's sequence, `ops::dot(q, k_j) * scale`; the
/// scores are independent, so running them side by side changes none.
///
/// # Errors
///
/// As [`check_attn_scores`].
pub fn attn_scores(
    q: &[f32],
    keys_t: &[f32],
    stride: usize,
    first: usize,
    scale: f32,
    out: &mut [f32],
) -> Result<(), EncoderError> {
    check_attn_scores(q, keys_t, stride, first, out.len())?;
    if out.is_empty() {
        return Ok(());
    }
    let keys = out.len();
    out.fill(0.0);
    let rows = keys_t.get(first..).ok_or(EncoderError::Shape)?;
    for (qd, row) in q.iter().zip(rows.chunks(stride)) {
        let window = row.get(..keys).ok_or(EncoderError::Shape)?;
        for (score, key) in out.iter_mut().zip(window) {
            *score += qd * key;
        }
    }
    for score in out.iter_mut() {
        *score *= scale;
    }
    Ok(())
}

/// The scalar reference of [`Q8Kernels::attn_weighted_sum_head`]: after
/// [`check_attn_weighted_sum`], `out` from +0, then for each ascending value
/// `j` every coordinate `out[d] = out[d] + weights[j - first] *
/// values[j * stride + d]` (one multiply, one add, each rounded): the
/// encoder's `out[d] += p_j * v_j[d]`, in its order.
///
/// # Errors
///
/// As [`check_attn_weighted_sum`].
pub fn attn_weighted_sum(
    weights: &[f32],
    values: &[f32],
    stride: usize,
    first: usize,
    out: &mut [f32],
) -> Result<(), EncoderError> {
    check_attn_weighted_sum(weights.len(), values, stride, first, out.len())?;
    out.fill(0.0);
    attn_weighted_sum_add(weights, values, stride, first, out)
}

/// Accumulate `weights[j] * values[(first + j) * stride + d]` onto `out[d]` in
/// ascending `j` order without zeroing `out` first.
///
/// # Errors
///
/// As [`check_attn_weighted_sum`].
pub fn attn_weighted_sum_add(
    weights: &[f32],
    values: &[f32],
    stride: usize,
    first: usize,
    out: &mut [f32],
) -> Result<(), EncoderError> {
    check_attn_weighted_sum(weights.len(), values, stride, first, out.len())?;
    if weights.is_empty() {
        return Ok(());
    }
    let start = first.checked_mul(stride).ok_or(EncoderError::Bound)?;
    let rows = values.get(start..).ok_or(EncoderError::Shape)?;
    let head_dim = out.len();
    for (weight, row) in weights.iter().zip(rows.chunks(stride)) {
        let value = row.get(..head_dim).ok_or(EncoderError::Shape)?;
        for (acc, v) in out.iter_mut().zip(value) {
            *acc += weight * v;
        }
    }
    Ok(())
}

/// The portable scalar oracle and fallback for `q8-i32-sequential-v1`:
/// [`q8_dot_i32`], one row at a time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScalarQ8;

impl Q8Kernels for ScalarQ8 {
    fn name(&self) -> &'static str {
        "scalar-q8"
    }

    fn enter(&self) -> Result<(), EncoderError> {
        Ok(())
    }

    fn q8_dot_i32(&self, a: &[i8], b: &[i8]) -> Result<i32, EncoderError> {
        q8_dot_i32(a, b)
    }
}

/// A row-major `i8` matrix with one scale per output row and cached exact
/// `128 * sum_k w[r, k]` row biases for unsigned-shift VNNI kernels.
#[derive(Clone, Debug, PartialEq)]
pub struct Q8Matrix {
    rows: usize,
    cols: usize,
    weights: Vec<i8>,
    scales: Vec<f32>,
    row_sums_128: Vec<i32>,
}

/// Compute exact `128 * sum_k i32(w[r, k])` for every row of an admitted
/// `Q8Matrix` (`w` in `[-127, 127]`, `cols <= Q8_COLS_MAX = 65_536`).
///
/// Bound: `65_536 * 127 * 128 = 1_065_353_216 < i32::MAX`, so the checked
/// arithmetic never overflows for any admitted matrix.
fn compute_row_sums_128(
    weights: &[i8],
    rows: usize,
    cols: usize,
) -> Result<Vec<i32>, EncoderError> {
    let mut sums = Vec::new();
    sums.try_reserve_exact(rows)
        .map_err(|_| EncoderError::Resource)?;
    for row in weights.chunks_exact(cols) {
        let mut s = 0_i32;
        for &w in row {
            s = s.checked_add(i32::from(w)).ok_or(EncoderError::Bound)?;
        }
        sums.push(s.checked_mul(128).ok_or(EncoderError::Bound)?);
    }
    Ok(sums)
}

fn check_dims(rows: usize, cols: usize) -> Result<usize, EncoderError> {
    if rows == 0 || cols == 0 {
        return Err(EncoderError::Shape);
    }
    if rows > MAX_DIMENSION || cols > Q8_COLS_MAX {
        return Err(EncoderError::Bound);
    }
    rows.checked_mul(cols).ok_or(EncoderError::Bound)
}

impl Q8Matrix {
    /// Quantize a row-major binary32 matrix, row by row.
    ///
    /// # Errors
    ///
    /// `Shape` for a zero dimension or a length that is not `rows * cols`,
    /// `Bound` past `MAX_DIMENSION` rows or `Q8_COLS_MAX` columns,
    /// `NonfiniteWeight` for a NaN or infinite weight, `QuantScale` for a
    /// row whose `max |w| / 127` rounds to zero
    /// (`0 < max |w| <= 63 * 2^-149`), `Resource` on allocation failure.
    pub fn quantize_f32(
        weights: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Q8Matrix, EncoderError> {
        let n = check_dims(rows, cols)?;
        if weights.len() != n {
            return Err(EncoderError::Shape);
        }
        if !all_finite(weights) {
            return Err(EncoderError::NonfiniteWeight);
        }
        let mut q = Vec::new();
        q.try_reserve_exact(n).map_err(|_| EncoderError::Resource)?;
        let mut scales = Vec::new();
        scales
            .try_reserve_exact(rows)
            .map_err(|_| EncoderError::Resource)?;
        for row in weights.chunks_exact(cols) {
            scales.push(quantize_into(row, &mut q)?);
        }
        let row_sums_128 = compute_row_sums_128(&q, rows, cols)?;
        Ok(Q8Matrix {
            rows,
            cols,
            weights: q,
            scales,
            row_sums_128,
        })
    }

    /// A matrix from stored parts: `rows * cols` weights in [-127, 127] and
    /// one positive finite scale per row.
    ///
    /// # Errors
    ///
    /// `Shape` for a zero dimension or a wrong length, `Bound` past the
    /// bounds, `QuantRange` for a weight of -128, `QuantScale` for a scale
    /// that is not positive and finite.
    pub fn from_parts(
        weights: Vec<i8>,
        scales: Vec<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<Q8Matrix, EncoderError> {
        let n = check_dims(rows, cols)?;
        if weights.len() != n || scales.len() != rows {
            return Err(EncoderError::Shape);
        }
        if weights.contains(&i8::MIN) {
            return Err(EncoderError::QuantRange);
        }
        if !scales.iter().all(|s| s.is_finite() && *s > 0.0) {
            return Err(EncoderError::QuantScale);
        }
        let row_sums_128 = compute_row_sums_128(&weights, rows, cols)?;
        Ok(Q8Matrix {
            rows,
            cols,
            weights,
            scales,
            row_sums_128,
        })
    }

    /// Output rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Input columns.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The weights, row-major.
    #[must_use]
    pub fn weights(&self) -> &[i8] {
        &self.weights
    }

    /// One scale per row.
    #[must_use]
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    /// Cached exact `128 * sum_k i32(weights[r, k])` per row, for
    /// unsigned-shift VNNI kernels (`vpdpbusd`).
    #[must_use]
    pub fn row_sums_128(&self) -> &[i32] {
        &self.row_sums_128
    }

    /// The binary32 matrix these parts stand for, `w_q * scale` per element.
    ///
    /// # Errors
    ///
    /// `Resource` on allocation failure.
    pub fn dequantize(&self) -> Result<Vec<f32>, EncoderError> {
        let mut out = Vec::new();
        out.try_reserve_exact(self.weights.len())
            .map_err(|_| EncoderError::Resource)?;
        for (row, scale) in self.weights.chunks_exact(self.cols).zip(&self.scales) {
            out.extend(row.iter().map(|w| f32::from(*w) * scale));
        }
        Ok(out)
    }

    fn try_clone(&self) -> Result<Q8Matrix, EncoderError> {
        Ok(Q8Matrix {
            rows: self.rows,
            cols: self.cols,
            weights: copy_of(&self.weights)?,
            scales: copy_of(&self.scales)?,
            row_sums_128: copy_of(&self.row_sums_128)?,
        })
    }
}

fn check_bias(bias: Option<&[f32]>, rows: usize) -> Result<(), EncoderError> {
    match bias {
        Some(b) if b.len() != rows => Err(EncoderError::Shape),
        Some(b) if !all_finite(b) => Err(EncoderError::NonfiniteWeight),
        _ => Ok(()),
    }
}

/// `out[r] = f32(acc_r) * (x_scale * w_scale[r]) + bias[r]`, `x` quantized
/// once (the module's sequence), through [`ScalarQ8`]:
/// [`q8_linear_with`]`(&ScalarQ8, ..)`.
///
/// # Errors
///
/// `Shape` if `x`, `out` or `bias` is not the matrix's size, `Nonfinite` for
/// a NaN or infinite input or output, `QuantScale` if `max |x| / 127` rounds
/// to zero (`0 < max |x| <= 63 * 2^-149`); as [`quantize_activations_i8`].
pub fn q8_linear(
    m: &Q8Matrix,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> Result<(), EncoderError> {
    q8_linear_with(&ScalarQ8, m, x, bias, out)
}

/// [`q8_linear`] with its integer sums from the backend `k`: `k.enter()`
/// first, then the shapes and the bias, `x` quantized once here, every
/// `acc_r` from [`Q8Kernels::q8_matvec_i32`], and the binary32 tail
/// `f32(acc_r) * (x_scale * w_scale[r]) [+ bias[r]]` here, in safe code, so
/// that every backend's outputs are the scalar's bit for bit.
///
/// # Errors
///
/// `Kernel` from `k.enter()`, before anything else; as [`q8_linear`];
/// `Resource` when the sums cannot be allocated; the backend's own `Shape`
/// or `Bound`.
#[allow(
    clippy::cast_precision_loss,
    reason = "the profile converts the exact i32 sum to binary32 rounded to nearest even"
)]
pub fn q8_linear_with<K: Q8Kernels + ?Sized>(
    k: &K,
    m: &Q8Matrix,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> Result<(), EncoderError> {
    k.enter()?;
    if x.len() != m.cols || out.len() != m.rows {
        return Err(EncoderError::Shape);
    }
    check_bias(bias, m.rows)?;
    let (xq, x_scale) = quantize_activations_i8(x)?;
    let mut acc = Vec::new();
    acc.try_reserve_exact(m.rows)
        .map_err(|_| EncoderError::Resource)?;
    acc.resize(m.rows, 0_i32);
    k.q8_matvec_i32(m, &xq, &mut acc)?;
    for (r, (slot, (sum, w_scale))) in out.iter_mut().zip(acc.iter().zip(&m.scales)).enumerate() {
        let product = (*sum as f32) * (x_scale * w_scale);
        *slot = match bias {
            Some(add) => product + add.get(r).copied().ok_or(EncoderError::Shape)?,
            None => product,
        };
    }
    if !all_finite(out) {
        return Err(EncoderError::Nonfinite);
    }
    Ok(())
}

/// Batched [`q8_linear_with`] over `seq` input rows (`xs` is `seq * m.cols`,
/// `out` is `seq * m.rows`): quantizes every token once, runs one
/// [`Q8Kernels::q8_matmat_i32`] call so weights are streamed once across the
/// sequence, and applies the exact same binary32 tail per token and row.
///
/// # Errors
///
/// `Kernel` from `k.enter()`, first; `Shape` or `Bound` for mismatched sizes;
/// as [`q8_linear_with`] for any token.
#[allow(
    clippy::cast_precision_loss,
    reason = "the profile converts the exact i32 sum to binary32 rounded to nearest even"
)]
pub fn q8_linear_batch_with<K: Q8Kernels + ?Sized>(
    k: &K,
    m: &Q8Matrix,
    xs: &[f32],
    seq: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> Result<(), EncoderError> {
    q8_linear_batch_lanes(k, m, xs, seq, bias, out, &Inline)
}

/// [`q8_linear_batch_with`] spread over `exec`'s workers. The outputs are
/// partitioned by token rows: each worker enters `k`, quantizes its own
/// tokens whole (one scale per token, as the serial pass does), forms
/// their exact `i32` sums with one [`Q8Kernels::q8_matmat_i32`] call and
/// applies the profile's binary32 tail, so every output's bits are the
/// serial pass's whatever the partition. A single token on more than one
/// worker is partitioned by blocks of weight rows instead, each output
/// still one exact `i32` dot product and the same tail.
///
/// # Errors
///
/// As [`q8_linear_batch_with`]; `Resource` when a worker cannot run.
pub fn q8_linear_batch_with_exec<K: Q8Kernels + Sync + ?Sized, E: Executor + ?Sized>(
    k: &K,
    m: &Q8Matrix,
    xs: &[f32],
    seq: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    exec: &E,
) -> Result<(), EncoderError> {
    q8_linear_batch_lanes(k, m, xs, seq, bias, out, &Spread(exec))
}

/// Weight rows per block when one token's outputs are partitioned by rows.
const ROW_BLOCK: usize = 64;

/// The binary32 tail of one output: `f32(acc) * (x_scale * w_scale) [+ bias]`.
#[allow(
    clippy::cast_precision_loss,
    reason = "the profile converts the exact i32 sum to binary32 rounded to nearest even"
)]
fn tail(sum: i32, x_scale: f32, w_scale: f32, bias: Option<f32>) -> f32 {
    let product = (sum as f32) * (x_scale * w_scale);
    match bias {
        Some(add) => product + add,
        None => product,
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "dispatches inline, single-token row-block, short-seq weight-row, and token-batched Q8 matmul"
)]
pub(crate) fn q8_linear_batch_lanes<K: Q8Kernels + ?Sized, L: Lanes<K>>(
    k: &K,
    m: &Q8Matrix,
    xs: &[f32],
    seq: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    lanes: &L,
) -> Result<(), EncoderError> {
    k.enter()?;
    let expected_x = seq.checked_mul(m.cols).ok_or(EncoderError::Bound)?;
    let expected_y = seq.checked_mul(m.rows).ok_or(EncoderError::Bound)?;
    if xs.len() != expected_x || out.len() != expected_y {
        return Err(EncoderError::Shape);
    }
    check_bias(bias, m.rows)?;
    if seq == 0 {
        return Ok(());
    }
    if m.cols > Q8_COLS_MAX {
        return Err(EncoderError::Bound);
    }
    if !all_finite(xs) {
        return Err(EncoderError::Nonfinite);
    }
    let bias_of = |r: usize| -> Result<Option<f32>, EncoderError> {
        bias.map(|b| b.get(r).copied().ok_or(EncoderError::Shape))
            .transpose()
    };
    let total_macs = seq.saturating_mul(m.rows).saturating_mul(m.cols);
    let weight_bytes = m.rows.saturating_mul(m.cols);
    if lanes.width() == 1 || total_macs < MIN_PARALLEL_MACS {
        let (xq, x_scales) = quantize_batch_rows(xs, seq, m.cols)?;
        let mut acc = Vec::new();
        acc.try_reserve_exact(expected_y)
            .map_err(|_| EncoderError::Resource)?;
        acc.resize(expected_y, 0_i32);
        k.q8_matmat_i32(m, &xq, seq, &mut acc)?;
        for ((out_row, acc_row), &x_scale) in out
            .chunks_exact_mut(m.rows)
            .zip(acc.chunks_exact(m.rows))
            .zip(&x_scales)
        {
            for (r, (slot, (sum, w_scale))) in out_row
                .iter_mut()
                .zip(acc_row.iter().zip(&m.scales))
                .enumerate()
            {
                *slot = tail(*sum, x_scale, *w_scale, bias_of(r)?);
            }
        }
    } else if seq == 1 && m.rows >= ROW_BLOCK.saturating_mul(2) {
        // One token, many workers: blocks of weight rows via batched 8-row matvec.
        let mut xq = Vec::new();
        xq.try_reserve_exact(m.cols)
            .map_err(|_| EncoderError::Resource)?;
        let x_scale = quantize_into(xs, &mut xq)?;
        let xq = xq.as_slice();
        lanes.run(k, out, ROW_BLOCK, |k, first, run| {
            k.enter()?;
            let start = first.checked_mul(ROW_BLOCK).ok_or(EncoderError::Bound)?;
            let count = run.len();
            let end = start.checked_add(count).ok_or(EncoderError::Bound)?;
            let mut acc = Vec::new();
            acc.try_reserve_exact(count)
                .map_err(|_| EncoderError::Resource)?;
            acc.resize(count, 0_i32);
            k.q8_matmat_rows_i32(m, start, count, xq, 1, &mut acc)?;
            let w_scales = m.scales.get(start..end).ok_or(EncoderError::Shape)?;
            for (offset, ((slot, &sum), &w_scale)) in
                run.iter_mut().zip(&acc).zip(w_scales).enumerate()
            {
                let r = start.checked_add(offset).ok_or(EncoderError::Bound)?;
                *slot = tail(sum, x_scale, w_scale, bias_of(r)?);
            }
            Ok(())
        })?;
    } else if seq > 1
        && seq < lanes.width().saturating_mul(8)
        && m.rows >= ROW_BLOCK.saturating_mul(2)
        && weight_bytes >= ROW_SPLIT_WEIGHT_BYTES_MIN
    {
        let (xq, x_scales) = quantize_batch_rows(xs, seq, m.cols)?;
        let batch = PrequantBatch {
            xq: &xq,
            scales: &x_scales,
            seq,
        };
        q8_linear_batch_by_weight_rows(k, m, &batch, bias, out, lanes)?;
    } else {
        lanes.run(k, out, m.rows, |k, first, run| {
            k.enter()?;
            let tokens = run.len().checked_div(m.rows).ok_or(EncoderError::Shape)?;
            let x_start = first.checked_mul(m.cols).ok_or(EncoderError::Bound)?;
            let x_len = tokens.checked_mul(m.cols).ok_or(EncoderError::Bound)?;
            let x_end = x_start.checked_add(x_len).ok_or(EncoderError::Bound)?;
            let run_xs = xs.get(x_start..x_end).ok_or(EncoderError::Shape)?;
            let mut xq = Vec::new();
            xq.try_reserve_exact(x_len)
                .map_err(|_| EncoderError::Resource)?;
            let mut x_scales = Vec::new();
            x_scales
                .try_reserve_exact(tokens)
                .map_err(|_| EncoderError::Resource)?;
            for row in run_xs.chunks_exact(m.cols) {
                x_scales.push(quantize_into(row, &mut xq)?);
            }
            let mut acc = Vec::new();
            acc.try_reserve_exact(run.len())
                .map_err(|_| EncoderError::Resource)?;
            acc.resize(run.len(), 0_i32);
            k.q8_matmat_i32(m, &xq, tokens, &mut acc)?;
            for ((out_row, acc_row), &x_scale) in run
                .chunks_exact_mut(m.rows)
                .zip(acc.chunks_exact(m.rows))
                .zip(&x_scales)
            {
                for (r, (slot, (sum, w_scale))) in out_row
                    .iter_mut()
                    .zip(acc_row.iter().zip(&m.scales))
                    .enumerate()
                {
                    *slot = tail(*sum, x_scale, *w_scale, bias_of(r)?);
                }
            }
            Ok(())
        })?;
    }
    if !all_finite(out) {
        return Err(EncoderError::Nonfinite);
    }
    Ok(())
}

/// Quantize `seq` input rows (`xs` is `seq * cols`) once so multiple Q8
/// projections sharing the same input (such as Q/K/V or gate/up) reuse the
/// exact quantized activations and per-token scales.
pub(crate) fn quantize_batch_rows(
    xs: &[f32],
    seq: usize,
    cols: usize,
) -> Result<(Vec<i8>, Vec<f32>), EncoderError> {
    if cols == 0 {
        return Err(EncoderError::Shape);
    }
    if cols > Q8_COLS_MAX {
        return Err(EncoderError::Bound);
    }
    let expected_x = seq.checked_mul(cols).ok_or(EncoderError::Bound)?;
    if xs.len() != expected_x {
        return Err(EncoderError::Shape);
    }
    if seq == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if !all_finite(xs) {
        return Err(EncoderError::Nonfinite);
    }
    let mut xq = Vec::new();
    xq.try_reserve_exact(expected_x)
        .map_err(|_| EncoderError::Resource)?;
    let mut scales = Vec::new();
    scales
        .try_reserve_exact(seq)
        .map_err(|_| EncoderError::Resource)?;
    for row in xs.chunks_exact(cols) {
        scales.push(quantize_into(row, &mut xq)?);
    }
    Ok((xq, scales))
}

/// Pre-quantized batch of `seq` activation rows and their per-row scales,
/// shared across multiple Q8 projections consuming the same input tensor.
pub(crate) struct PrequantBatch<'a> {
    pub(crate) xq: &'a [i8],
    pub(crate) scales: &'a [f32],
    pub(crate) seq: usize,
}

/// Minimum total integer multiply-accumulates (`seq * rows * cols`) required
/// before spawning worker threads; below this threshold a single core finishes
/// faster than OS thread creation (`0-ULP` identical).
const MIN_PARALLEL_MACS: usize = 262_144;

/// Minimum weight matrix size (`rows * cols` bytes) where partitioning weight
/// rows across cores beats token partitioning for short sequences by avoiding
/// redundant DRAM weight reads while keeping full `6x4` register tiling.
const ROW_SPLIT_WEIGHT_BYTES_MIN: usize = 524_288;

/// Execute `out = W X [+ b]` partitioned by disjoint weight-row slabs across
/// `lanes`, producing literal 0-ULP identical results to token-row execution.
fn q8_linear_batch_by_weight_rows<K: Q8Kernels + ?Sized, L: Lanes<K>>(
    k: &K,
    m: &Q8Matrix,
    batch: &PrequantBatch<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
    lanes: &L,
) -> Result<(), EncoderError> {
    const STRIP: usize = 8;
    let (xq, x_scales, seq) = (batch.xq, batch.scales, batch.seq);
    let expected_y = seq.checked_mul(m.rows).ok_or(EncoderError::Bound)?;
    let mut row_major = zeros_f32(expected_y)?;
    let rows_per_chunk: usize = if m.rows.is_multiple_of(4) { 4 } else { 1 };
    let chunk_len = rows_per_chunk.checked_mul(seq).ok_or(EncoderError::Bound)?;
    lanes.run(k, &mut row_major, chunk_len, |k, first_chunk, run| {
        k.enter()?;
        let row_start = first_chunk
            .checked_mul(rows_per_chunk)
            .ok_or(EncoderError::Bound)?;
        let row_count = run.len().checked_div(seq).ok_or(EncoderError::Shape)?;
        let row_end = row_start
            .checked_add(row_count)
            .ok_or(EncoderError::Bound)?;
        let mut acc = Vec::new();
        acc.try_reserve_exact(run.len())
            .map_err(|_| EncoderError::Resource)?;
        acc.resize(run.len(), 0_i32);
        k.q8_matmat_rows_i32(m, row_start, row_count, xq, seq, &mut acc)?;
        let w_scales = m
            .scales
            .get(row_start..row_end)
            .ok_or(EncoderError::Shape)?;
        let b_slice = match bias {
            Some(b) => Some(b.get(row_start..row_end).ok_or(EncoderError::Shape)?),
            None => None,
        };
        for (t, (acc_row, &x_scale)) in acc.chunks_exact(row_count).zip(x_scales).enumerate() {
            for (r_off, (sum, w_scale)) in acc_row.iter().zip(w_scales).enumerate() {
                let add = match b_slice {
                    Some(bs) => Some(*bs.get(r_off).ok_or(EncoderError::Shape)?),
                    None => None,
                };
                let dst_idx = r_off
                    .checked_mul(seq)
                    .and_then(|v| v.checked_add(t))
                    .ok_or(EncoderError::Bound)?;
                let slot = run.get_mut(dst_idx).ok_or(EncoderError::Shape)?;
                *slot = tail(*sum, x_scale, *w_scale, add);
            }
        }
        Ok(())
    })?;
    // Cache-blocked scatter from deterministic `[m.rows, seq]` into `[seq, m.rows]`
    // in strips of 8 tokens so every destination row is written sequentially.
    let strip_out_len = STRIP.checked_mul(m.rows).ok_or(EncoderError::Bound)?;
    let mut t_base = 0_usize;
    let mut out_strips = out.chunks_exact_mut(strip_out_len);
    for strip in &mut out_strips {
        let mut t_rows = strip.chunks_exact_mut(m.rows);
        let (Some(y0), Some(y1), Some(y2), Some(y3), Some(y4), Some(y5), Some(y6), Some(y7)) = (
            t_rows.next(),
            t_rows.next(),
            t_rows.next(),
            t_rows.next(),
            t_rows.next(),
            t_rows.next(),
            t_rows.next(),
            t_rows.next(),
        ) else {
            return Err(EncoderError::Shape);
        };
        let t_end = t_base.checked_add(STRIP).ok_or(EncoderError::Bound)?;
        for (r, src_row) in row_major.chunks_exact(seq).enumerate() {
            let src = src_row.get(t_base..t_end).ok_or(EncoderError::Shape)?;
            let &[v0, v1, v2, v3, v4, v5, v6, v7] =
                src.first_chunk::<STRIP>().ok_or(EncoderError::Shape)?;
            *y0.get_mut(r).ok_or(EncoderError::Shape)? = v0;
            *y1.get_mut(r).ok_or(EncoderError::Shape)? = v1;
            *y2.get_mut(r).ok_or(EncoderError::Shape)? = v2;
            *y3.get_mut(r).ok_or(EncoderError::Shape)? = v3;
            *y4.get_mut(r).ok_or(EncoderError::Shape)? = v4;
            *y5.get_mut(r).ok_or(EncoderError::Shape)? = v5;
            *y6.get_mut(r).ok_or(EncoderError::Shape)? = v6;
            *y7.get_mut(r).ok_or(EncoderError::Shape)? = v7;
        }
        t_base = t_end;
    }
    for (dt, out_row) in out_strips
        .into_remainder()
        .chunks_exact_mut(m.rows)
        .enumerate()
    {
        let t = t_base.checked_add(dt).ok_or(EncoderError::Bound)?;
        for (slot, src_row) in out_row.iter_mut().zip(row_major.chunks_exact(seq)) {
            *slot = *src_row.get(t).ok_or(EncoderError::Shape)?;
        }
    }
    Ok(())
}

/// Apply one Q8 matrix to a pre-quantized batch spread across `lanes`,
/// producing bit-identical results to [`q8_linear_batch_lanes`].
#[allow(
    clippy::too_many_lines,
    reason = "dispatches inline, single-token row-block, short-seq weight-row, and token-batched Q8 matmul"
)]
pub(crate) fn q8_linear_batch_prequant_lanes<K: Q8Kernels + ?Sized, L: Lanes<K>>(
    k: &K,
    m: &Q8Matrix,
    batch: &PrequantBatch<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
    lanes: &L,
) -> Result<(), EncoderError> {
    let (xq, x_scales, seq) = (batch.xq, batch.scales, batch.seq);
    k.enter()?;
    let expected_x = seq.checked_mul(m.cols).ok_or(EncoderError::Bound)?;
    let expected_y = seq.checked_mul(m.rows).ok_or(EncoderError::Bound)?;
    if xq.len() != expected_x || x_scales.len() != seq || out.len() != expected_y {
        return Err(EncoderError::Shape);
    }
    check_bias(bias, m.rows)?;
    if seq == 0 {
        return Ok(());
    }
    if m.cols > Q8_COLS_MAX {
        return Err(EncoderError::Bound);
    }
    let bias_of = |r: usize| -> Result<Option<f32>, EncoderError> {
        bias.map(|b| b.get(r).copied().ok_or(EncoderError::Shape))
            .transpose()
    };
    let total_macs = seq.saturating_mul(m.rows).saturating_mul(m.cols);
    let weight_bytes = m.rows.saturating_mul(m.cols);
    if lanes.width() == 1 || total_macs < MIN_PARALLEL_MACS {
        let mut acc = Vec::new();
        acc.try_reserve_exact(expected_y)
            .map_err(|_| EncoderError::Resource)?;
        acc.resize(expected_y, 0_i32);
        k.q8_matmat_i32(m, xq, seq, &mut acc)?;
        for ((out_row, acc_row), &x_scale) in out
            .chunks_exact_mut(m.rows)
            .zip(acc.chunks_exact(m.rows))
            .zip(x_scales)
        {
            for (r, (slot, (sum, w_scale))) in out_row
                .iter_mut()
                .zip(acc_row.iter().zip(&m.scales))
                .enumerate()
            {
                *slot = tail(*sum, x_scale, *w_scale, bias_of(r)?);
            }
        }
    } else if seq == 1 && m.rows >= ROW_BLOCK.saturating_mul(2) {
        let x_scale = *x_scales.first().ok_or(EncoderError::Shape)?;
        lanes.run(k, out, ROW_BLOCK, |k, first, run| {
            k.enter()?;
            let start = first.checked_mul(ROW_BLOCK).ok_or(EncoderError::Bound)?;
            let count = run.len();
            let end = start.checked_add(count).ok_or(EncoderError::Bound)?;
            let mut acc = Vec::new();
            acc.try_reserve_exact(count)
                .map_err(|_| EncoderError::Resource)?;
            acc.resize(count, 0_i32);
            k.q8_matmat_rows_i32(m, start, count, xq, 1, &mut acc)?;
            let w_scales = m.scales.get(start..end).ok_or(EncoderError::Shape)?;
            for (offset, ((slot, &sum), &w_scale)) in
                run.iter_mut().zip(&acc).zip(w_scales).enumerate()
            {
                let r = start.checked_add(offset).ok_or(EncoderError::Bound)?;
                *slot = tail(sum, x_scale, w_scale, bias_of(r)?);
            }
            Ok(())
        })?;
    } else if seq > 1
        && seq < lanes.width().saturating_mul(8)
        && m.rows >= ROW_BLOCK.saturating_mul(2)
        && weight_bytes >= ROW_SPLIT_WEIGHT_BYTES_MIN
    {
        q8_linear_batch_by_weight_rows(k, m, batch, bias, out, lanes)?;
    } else {
        lanes.run(k, out, m.rows, |k, first, run| {
            k.enter()?;
            let tokens = run.len().checked_div(m.rows).ok_or(EncoderError::Shape)?;
            let x_start = first.checked_mul(m.cols).ok_or(EncoderError::Bound)?;
            let x_len = tokens.checked_mul(m.cols).ok_or(EncoderError::Bound)?;
            let x_end = x_start.checked_add(x_len).ok_or(EncoderError::Bound)?;
            let run_xq = xq.get(x_start..x_end).ok_or(EncoderError::Shape)?;
            let s_end = first.checked_add(tokens).ok_or(EncoderError::Bound)?;
            let run_scales = x_scales.get(first..s_end).ok_or(EncoderError::Shape)?;
            let mut acc = Vec::new();
            acc.try_reserve_exact(run.len())
                .map_err(|_| EncoderError::Resource)?;
            acc.resize(run.len(), 0_i32);
            k.q8_matmat_i32(m, run_xq, tokens, &mut acc)?;
            for ((out_row, acc_row), &x_scale) in run
                .chunks_exact_mut(m.rows)
                .zip(acc.chunks_exact(m.rows))
                .zip(run_scales)
            {
                for (r, (slot, (sum, w_scale))) in out_row
                    .iter_mut()
                    .zip(acc_row.iter().zip(&m.scales))
                    .enumerate()
                {
                    *slot = tail(*sum, x_scale, *w_scale, bias_of(r)?);
                }
            }
            Ok(())
        })?;
    }
    if !all_finite(out) {
        return Err(EncoderError::Nonfinite);
    }
    Ok(())
}

/// `out[r] = dot(x, W[r]) + bias[r]` over a row-major binary32 matrix
/// (`ops::dot`'s sequence: ascending index from +0, each operation rounded).
///
/// # Errors
///
/// `Shape` if a length is not the matrix's, `Bound` past `MAX_DIMENSION`,
/// `Nonfinite` for a NaN or infinite input or output.
pub fn f32_linear(
    w: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), EncoderError> {
    if rows == 0 || cols == 0 {
        return Err(EncoderError::Shape);
    }
    if rows > MAX_DIMENSION || cols > MAX_DIMENSION {
        return Err(EncoderError::Bound);
    }
    let n = rows.checked_mul(cols).ok_or(EncoderError::Bound)?;
    if w.len() != n || x.len() != cols || out.len() != rows {
        return Err(EncoderError::Shape);
    }
    check_bias(bias, rows)?;
    if !all_finite(x) {
        return Err(EncoderError::Nonfinite);
    }
    for (index, (slot, row)) in out.iter_mut().zip(w.chunks_exact(cols)).enumerate() {
        let sum = ops::dot(x, row);
        *slot = match bias {
            Some(b) => sum + b.get(index).copied().ok_or(EncoderError::Shape)?,
            None => sum,
        };
    }
    if !all_finite(out) {
        return Err(EncoderError::Nonfinite);
    }
    Ok(())
}

/// The buffers [`linear_rows_into`] works in, each at least as long as
/// it says: the quantized rows (`rows * cols`), their scales (`rows`) and
/// their integer sums (`rows * outputs`). A binary32 layer uses none.
#[derive(Debug)]
pub(crate) struct RowScratch<'a> {
    /// The quantized activations.
    pub(crate) xq: &'a mut [i8],
    /// One scale per row.
    pub(crate) scales: &'a mut [f32],
    /// The exact sums.
    pub(crate) acc: &'a mut [i32],
}

/// `rows` rows of `layer`'s input (`xs`, row-major) to `rows` rows of its
/// output (`out`), on the calling thread, every buffer the caller's: the
/// bits of [`LinearLayer::forward_batch_with_q8`] over the same rows (each
/// row quantized whole, its sums from `k.q8_matmat_i32`, the profile's
/// tail), with nothing allocated. A binary32 layer's rows are
/// [`f32_linear`]'s.
///
/// # Errors
///
/// `Kernel` from `k.enter()`, first; `Shape` for an input, output or
/// scratch of the wrong size, `Bound` past `Q8_COLS_MAX`, `Nonfinite` for a
/// NaN or infinite input or output, `QuantScale` as
/// [`quantize_activations_i8`].
pub(crate) fn linear_rows_into<K: Q8Kernels + ?Sized>(
    k: &K,
    layer: &LinearLayer,
    xs: &[f32],
    rows: usize,
    out: &mut [f32],
    scratch: &mut RowScratch<'_>,
) -> Result<(), EncoderError> {
    k.enter()?;
    let (cols, width) = (layer.cols(), layer.rows());
    let expected_x = rows.checked_mul(cols).ok_or(EncoderError::Bound)?;
    let expected_y = rows.checked_mul(width).ok_or(EncoderError::Bound)?;
    if xs.len() != expected_x || out.len() != expected_y {
        return Err(EncoderError::Shape);
    }
    if rows == 0 {
        return Ok(());
    }
    if !all_finite(xs) {
        return Err(EncoderError::Nonfinite);
    }
    match layer {
        LinearLayer::F32 { matrix, bias } => {
            for (src, dst) in xs.chunks_exact(cols).zip(out.chunks_exact_mut(width)) {
                f32_linear(&matrix.weights, bias.as_deref(), width, cols, src, dst)?;
            }
        }
        LinearLayer::Q8 { matrix, bias } => {
            if cols > Q8_COLS_MAX {
                return Err(EncoderError::Bound);
            }
            let xq = scratch
                .xq
                .get_mut(..expected_x)
                .ok_or(EncoderError::Shape)?;
            let scales = scratch.scales.get_mut(..rows).ok_or(EncoderError::Shape)?;
            let acc = scratch
                .acc
                .get_mut(..expected_y)
                .ok_or(EncoderError::Shape)?;
            for ((src, dst), scale) in xs
                .chunks_exact(cols)
                .zip(xq.chunks_exact_mut(cols))
                .zip(scales.iter_mut())
            {
                *scale = quantize_slice(src, dst)?;
            }
            k.q8_matmat_i32(matrix, xq, rows, acc)?;
            for ((out_row, acc_row), x_scale) in out
                .chunks_exact_mut(width)
                .zip(acc.chunks_exact(width))
                .zip(scales.iter())
            {
                for (r, (slot, (sum, w_scale))) in out_row
                    .iter_mut()
                    .zip(acc_row.iter().zip(&matrix.scales))
                    .enumerate()
                {
                    let add = match bias {
                        Some(b) => Some(*b.get(r).ok_or(EncoderError::Shape)?),
                        None => None,
                    };
                    *slot = tail(*sum, *x_scale, *w_scale, add);
                }
            }
        }
    }
    if !all_finite(out) {
        return Err(EncoderError::Nonfinite);
    }
    Ok(())
}

/// A row-major binary32 matrix, its shape and finiteness checked.
#[derive(Clone, Debug, PartialEq)]
pub struct F32Matrix {
    rows: usize,
    cols: usize,
    weights: Vec<f32>,
}

impl F32Matrix {
    /// A matrix of `rows * cols` finite weights.
    ///
    /// # Errors
    ///
    /// `Shape` for a zero dimension or a wrong length, `Bound` past
    /// `MAX_DIMENSION`, `NonfiniteWeight` for a NaN or infinite weight.
    pub fn new(weights: Vec<f32>, rows: usize, cols: usize) -> Result<F32Matrix, EncoderError> {
        if rows == 0 || cols == 0 {
            return Err(EncoderError::Shape);
        }
        if rows > MAX_DIMENSION || cols > MAX_DIMENSION {
            return Err(EncoderError::Bound);
        }
        if Some(weights.len()) != rows.checked_mul(cols) {
            return Err(EncoderError::Shape);
        }
        if !all_finite(&weights) {
            return Err(EncoderError::NonfiniteWeight);
        }
        Ok(F32Matrix {
            rows,
            cols,
            weights,
        })
    }

    /// Output rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Input columns.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The weights, row-major.
    #[must_use]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }
}

/// One linear layer, in binary32 or in Q8, with an optional bias: the same
/// graph runs either way.
#[derive(Clone, Debug, PartialEq)]
pub enum LinearLayer {
    /// Exact binary32 weights.
    F32 {
        /// The weights.
        matrix: F32Matrix,
        /// One bias per output row, if any.
        bias: Option<Vec<f32>>,
    },
    /// Q8 weights with per-row scales.
    Q8 {
        /// The weights.
        matrix: Q8Matrix,
        /// One bias per output row, if any.
        bias: Option<Vec<f32>>,
    },
}

impl LinearLayer {
    /// A binary32 layer of `rows` outputs over `cols` inputs.
    ///
    /// # Errors
    ///
    /// As [`F32Matrix::new`]; `Shape` or `NonfiniteWeight` for the bias.
    pub fn f32(
        weights: Vec<f32>,
        bias: Option<Vec<f32>>,
        rows: usize,
        cols: usize,
    ) -> Result<LinearLayer, EncoderError> {
        let matrix = F32Matrix::new(weights, rows, cols)?;
        check_bias(bias.as_deref(), rows)?;
        Ok(LinearLayer::F32 { matrix, bias })
    }

    /// Output rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        match self {
            LinearLayer::F32 { matrix, .. } => matrix.rows,
            LinearLayer::Q8 { matrix, .. } => matrix.rows,
        }
    }

    /// Input columns.
    #[must_use]
    pub fn cols(&self) -> usize {
        match self {
            LinearLayer::F32 { matrix, .. } => matrix.cols,
            LinearLayer::Q8 { matrix, .. } => matrix.cols,
        }
    }

    /// The bias, if any.
    #[must_use]
    pub fn bias(&self) -> Option<&[f32]> {
        match self {
            LinearLayer::F32 { bias, .. } | LinearLayer::Q8 { bias, .. } => bias.as_deref(),
        }
    }

    /// Whether its weights are Q8.
    #[must_use]
    pub fn is_q8(&self) -> bool {
        matches!(self, LinearLayer::Q8 { .. })
    }

    /// Check the layer is `rows` by `cols` and its bias fits and is finite.
    ///
    /// # Errors
    ///
    /// `Shape` or `NonfiniteWeight`.
    pub fn check(&self, rows: usize, cols: usize) -> Result<(), EncoderError> {
        if self.rows() != rows || self.cols() != cols {
            return Err(EncoderError::Shape);
        }
        check_bias(self.bias(), rows)
    }

    /// `out = W x [+ b]`, a Q8 layer's sums through [`ScalarQ8`].
    ///
    /// # Errors
    ///
    /// As [`f32_linear`] or [`q8_linear`].
    pub fn forward(&self, x: &[f32], out: &mut [f32]) -> Result<(), EncoderError> {
        self.forward_with_q8(&ScalarQ8, x, out)
    }

    /// `out = W x [+ b]`, a Q8 layer's sums through `k`
    /// ([`q8_linear_with`]); a binary32 layer is [`f32_linear`], after
    /// `k.enter()` (the backend's check covers the binary32 arithmetic's
    /// environment too).
    ///
    /// # Errors
    ///
    /// `Kernel` from `k.enter()`, first; as [`f32_linear`] or
    /// [`q8_linear_with`].
    pub fn forward_with_q8<K: Q8Kernels + ?Sized>(
        &self,
        k: &K,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), EncoderError> {
        match self {
            LinearLayer::F32 { matrix, bias } => {
                k.enter()?;
                f32_linear(
                    &matrix.weights,
                    bias.as_deref(),
                    matrix.rows,
                    matrix.cols,
                    x,
                    out,
                )
            }
            LinearLayer::Q8 { matrix, bias } => q8_linear_with(k, matrix, x, bias.as_deref(), out),
        }
    }

    /// Batched `out = W X [+ b]` over `seq` contiguous token rows (`xs` is
    /// `seq * cols`, `out` is `seq * rows`), streaming Q8 weights once via
    /// [`q8_linear_batch_with`].
    ///
    /// # Errors
    ///
    /// `Kernel` from `k.enter()`, first; as [`f32_linear`] or
    /// [`q8_linear_batch_with`].
    pub fn forward_batch_with_q8<K: Q8Kernels + ?Sized>(
        &self,
        k: &K,
        xs: &[f32],
        seq: usize,
        out: &mut [f32],
    ) -> Result<(), EncoderError> {
        self.forward_batch_lanes(k, xs, seq, out, &Inline)
    }

    /// [`LinearLayer::forward_batch_with_q8`] spread over `exec`'s workers
    /// by token rows ([`q8_linear_batch_with_exec`]); every output's bits
    /// are the serial pass's.
    ///
    /// # Errors
    ///
    /// As [`LinearLayer::forward_batch_with_q8`]; `Resource` when a worker
    /// cannot run.
    pub fn forward_batch_with_exec<K: Q8Kernels + Sync + ?Sized, E: Executor + ?Sized>(
        &self,
        k: &K,
        xs: &[f32],
        seq: usize,
        out: &mut [f32],
        exec: &E,
    ) -> Result<(), EncoderError> {
        self.forward_batch_lanes(k, xs, seq, out, &Spread(exec))
    }

    pub(crate) fn forward_batch_prequant_lanes<K: Q8Kernels + ?Sized, L: Lanes<K>>(
        &self,
        k: &K,
        batch: &PrequantBatch<'_>,
        fallback_xs: &[f32],
        out: &mut [f32],
        lanes: &L,
    ) -> Result<(), EncoderError> {
        match self {
            LinearLayer::Q8 { matrix, bias } => {
                q8_linear_batch_prequant_lanes(k, matrix, batch, bias.as_deref(), out, lanes)
            }
            LinearLayer::F32 { .. } => {
                self.forward_batch_lanes(k, fallback_xs, batch.seq, out, lanes)
            }
        }
    }

    pub(crate) fn forward_batch_lanes<K: Q8Kernels + ?Sized, L: Lanes<K>>(
        &self,
        k: &K,
        xs: &[f32],
        seq: usize,
        out: &mut [f32],
        lanes: &L,
    ) -> Result<(), EncoderError> {
        match self {
            LinearLayer::F32 { matrix, bias } => {
                k.enter()?;
                let expected_x = seq.checked_mul(matrix.cols).ok_or(EncoderError::Bound)?;
                let expected_y = seq.checked_mul(matrix.rows).ok_or(EncoderError::Bound)?;
                if xs.len() != expected_x || out.len() != expected_y {
                    return Err(EncoderError::Shape);
                }
                if seq == 0 {
                    return Ok(());
                }
                lanes.run(k, out, matrix.rows, |k, first, run| {
                    k.enter()?;
                    let start = first.checked_mul(matrix.cols).ok_or(EncoderError::Bound)?;
                    let src = xs.get(start..).ok_or(EncoderError::Shape)?;
                    for (src, dst) in src
                        .chunks_exact(matrix.cols)
                        .zip(run.chunks_exact_mut(matrix.rows))
                    {
                        f32_linear(
                            &matrix.weights,
                            bias.as_deref(),
                            matrix.rows,
                            matrix.cols,
                            src,
                            dst,
                        )?;
                    }
                    Ok(())
                })
            }
            LinearLayer::Q8 { matrix, bias } => {
                q8_linear_batch_lanes(k, matrix, xs, seq, bias.as_deref(), out, lanes)
            }
        }
    }

    /// `W x [+ b]`, allocated.
    ///
    /// # Errors
    ///
    /// As [`LinearLayer::forward`]; `Resource` on allocation failure.
    pub fn apply(&self, x: &[f32]) -> Result<Vec<f32>, EncoderError> {
        self.apply_with_q8(&ScalarQ8, x)
    }

    /// `W x [+ b]`, allocated, a Q8 layer's sums through `k`.
    ///
    /// # Errors
    ///
    /// `Kernel` from `k.enter()`, first; as
    /// [`LinearLayer::forward_with_q8`]; `Resource` on allocation failure.
    pub fn apply_with_q8<K: Q8Kernels + ?Sized>(
        &self,
        k: &K,
        x: &[f32],
    ) -> Result<Vec<f32>, EncoderError> {
        k.enter()?;
        let mut out = zeros_f32(self.rows())?;
        self.forward_with_q8(k, x, &mut out)?;
        Ok(out)
    }

    /// The same layer in Q8 (a Q8 layer is returned as it is).
    ///
    /// # Errors
    ///
    /// As [`Q8Matrix::quantize_f32`]; `Resource` on allocation failure.
    pub fn to_q8(&self) -> Result<LinearLayer, EncoderError> {
        let bias = self.bias().map(copy_of).transpose()?;
        let matrix = match self {
            LinearLayer::F32 { matrix, .. } => {
                Q8Matrix::quantize_f32(&matrix.weights, matrix.rows, matrix.cols)?
            }
            LinearLayer::Q8 { matrix, .. } => matrix.try_clone()?,
        };
        Ok(LinearLayer::Q8 { matrix, bias })
    }

    /// A copy in its own format (binary32 stays binary32, Q8 stays Q8),
    /// every allocation fallible.
    ///
    /// # Errors
    ///
    /// `Resource` on allocation failure.
    pub fn try_clone(&self) -> Result<LinearLayer, EncoderError> {
        let bias = self.bias().map(copy_of).transpose()?;
        Ok(match self {
            LinearLayer::F32 { matrix, .. } => LinearLayer::F32 {
                matrix: F32Matrix {
                    rows: matrix.rows,
                    cols: matrix.cols,
                    weights: copy_of(&matrix.weights)?,
                },
                bias,
            },
            LinearLayer::Q8 { matrix, .. } => LinearLayer::Q8 {
                matrix: matrix.try_clone()?,
                bias,
            },
        })
    }
}
