//! X-Ray: a per-token span attribution head over an encoder's final states,
//! and the pure helpers that turn its logits into highlighted byte spans.
//!
//! The head reads [`EncoderModel::forward_states`] (every position's final
//! states, `seq_len` rows of `hidden`) and nothing else, so the encoder, its
//! classifier heads and their logits do not move by a bit when it is added:
//! zero drift by construction. Per token it computes
//!
//! `logits = fc2(gelu(fc1(layer_norm(state))))`
//!
//! with a `LayerNorm` over `hidden` (biased variance, epsilon
//! [`HEAD_NORM_EPS`] by default, `PyTorch`'s), a `[bottleneck, hidden]`
//! linear layer with its bias, [`prim::gelu`] (the erf form, correctly
//! rounded), and an `[n_questions, bottleneck]` linear layer with its bias.
//! The logits are row-major, `[t * n_questions + q]`. Question `q` is the
//! head's own order; the reference head's is `V1`'s (`instructions`,
//! `secrets`, `unasked`).
//!
//! [`extract_spans`] merges a question's above-threshold tokens into byte
//! spans, [`stitch_window_logits`] joins overlapping windows' logits per
//! token by the largest (a token any window flagged stays flagged: the
//! cautious join), and [`logit_to_ppm`] turns a peak into parts per million
//! with the reference's binary64 steps.
//!
//! `no_std` plus `alloc`, no `unsafe`, every allocation fallible, every refusal
//! by name and no partial result.

use alloc::vec::Vec;
use core::cmp::Ordering;

use redeye_core::bounds::PROBABILITY_SCALE;
use redeye_core::bounds::encoder::{ENCODER_HEAD_OUTPUTS_MAX, ENCODER_SEQ_MAX};
use redeye_core::bounds::runtime::MAX_DIMENSION;

use crate::encoder::{
    AffineNorm, EncoderError, EncoderModel, HEAD_NORM_EPS, load_linear, load_vector,
};
use crate::exec::{Executor, Inline, Lanes, Spread};
use crate::head_primitives::{self, Fault};
use crate::prim::{self, Primitive};
use crate::quant_i8::{LinearLayer, Q8Kernels, ScalarQ8};
use crate::safetensors::{Dtype, SafetensorsError, ShardSet};

type Result<T> = core::result::Result<T, EncoderError>;

/// The norm's weight (gamma), `[hidden]`.
pub const XRAY_NORM_WEIGHT: &str = "norm.weight";
/// The norm's bias (beta), `[hidden]`.
pub const XRAY_NORM_BIAS: &str = "norm.bias";
/// The first linear layer's weight, `[bottleneck, hidden]`.
pub const XRAY_FC1_WEIGHT: &str = "fc1.weight";
/// The first linear layer's bias, `[bottleneck]`.
pub const XRAY_FC1_BIAS: &str = "fc1.bias";
/// The second linear layer's weight, `[n_questions, bottleneck]`.
pub const XRAY_FC2_WEIGHT: &str = "fc2.weight";
/// The second linear layer's bias, `[n_questions]`.
pub const XRAY_FC2_BIAS: &str = "fc2.bias";

/// Every tensor an X-Ray checkpoint holds, and no other.
pub const XRAY_TENSORS: [&str; 6] = [
    XRAY_NORM_WEIGHT,
    XRAY_NORM_BIAS,
    XRAY_FC1_WEIGHT,
    XRAY_FC1_BIAS,
    XRAY_FC2_WEIGHT,
    XRAY_FC2_BIAS,
];

/// The logit at and past which [`logit_to_ppm`] answers the whole scale,
/// and at and below whose negation it answers zero: the reference's.
pub const LOGIT_PPM_SATURATION: f32 = 30.0;

/// The reference's gap, in bytes, across which two flagged tokens join one
/// span.
pub const DEFAULT_MERGE_GAP: usize = 24;

/// The reference's count of spans kept per question.
pub const DEFAULT_MAX_SPANS: usize = 4;

fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(EncoderError::Bound)
}

fn finite(values: &[f32]) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(EncoderError::Nonfinite)
    }
}

fn reserve<T>(v: &mut Vec<T>, n: usize) -> Result<()> {
    v.try_reserve_exact(n).map_err(|_| EncoderError::Resource)
}

/// A head primitive's refusal as the encoder names it.
fn head_fault(fault: Fault) -> EncoderError {
    match fault {
        Fault::Nonfinite => EncoderError::Nonfinite,
        Fault::Resource => EncoderError::Resource,
        other => EncoderError::Head(other),
    }
}

/// The per-token span attribution head: `LayerNorm -> Linear -> GELU ->
/// Linear` over each position's final state.
#[derive(Clone, Debug, PartialEq)]
pub struct XRaySpanHead {
    norm: AffineNorm,
    fc1: LinearLayer,
    fc2: LinearLayer,
}

impl XRaySpanHead {
    /// A head of these layers, its shapes checked: `hidden` is the norm's
    /// width (1 to `MAX_DIMENSION`), `fc1` is `[bottleneck, hidden]` with a
    /// bias, `fc2` is `[n_questions, bottleneck]` with a bias and at most
    /// `ENCODER_HEAD_OUTPUTS_MAX` questions.
    ///
    /// # Errors
    ///
    /// `Shape` for an empty norm, a norm bias of another width, a layer
    /// whose input is not the width before it, or a layer with no bias;
    /// `Bound` for a width or a question count past its bound;
    /// `NonfiniteWeight` for a NaN or infinite parameter or an epsilon that
    /// is not positive and finite.
    pub fn new(norm: AffineNorm, fc1: LinearLayer, fc2: LinearLayer) -> Result<XRaySpanHead> {
        let hidden = norm.weight.len();
        if hidden == 0 || norm.bias.len() != hidden {
            return Err(EncoderError::Shape);
        }
        if hidden > MAX_DIMENSION {
            return Err(EncoderError::Bound);
        }
        if !norm.weight.iter().chain(&norm.bias).all(|v| v.is_finite())
            || !norm.eps.is_finite()
            || norm.eps <= 0.0
        {
            return Err(EncoderError::NonfiniteWeight);
        }
        let bottleneck = fc1.rows();
        if fc1.bias().is_none() || fc2.bias().is_none() {
            return Err(EncoderError::Shape);
        }
        fc1.check(bottleneck, hidden)?;
        let questions = fc2.rows();
        if questions > ENCODER_HEAD_OUTPUTS_MAX {
            return Err(EncoderError::Bound);
        }
        fc2.check(questions, bottleneck)?;
        Ok(XRaySpanHead { norm, fc1, fc2 })
    }

    /// The head of an X-Ray checkpoint: exactly the six `F32` tensors of
    /// [`XRAY_TENSORS`], their widths read from the weights' shapes, the
    /// norm's epsilon [`HEAD_NORM_EPS`].
    ///
    /// # Errors
    ///
    /// `Safetensors` for a file the reader refuses, `Missing` for a tensor
    /// of the six it does not hold, `Layout` for any tensor beside them (a
    /// `.q8_scale` among them), `WrongDtype` for one that is not `F32`, or
    /// `Nonfinite` naming a NaN or infinite element; `Shape` for a weight
    /// that is not a matrix or a vector of another width; as
    /// [`XRaySpanHead::new`].
    pub fn from_safetensors(bytes: &[u8]) -> Result<XRaySpanHead> {
        let set = ShardSet::single(bytes).map_err(EncoderError::Safetensors)?;
        for name in XRAY_TENSORS {
            let tensor = set
                .tensor(name)
                .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
            if tensor.dtype() != Dtype::F32 {
                return Err(EncoderError::Safetensors(SafetensorsError::WrongDtype));
            }
        }
        if set.len() != XRAY_TENSORS.len() {
            return Err(EncoderError::Safetensors(SafetensorsError::Layout));
        }
        let shape = |name: &str| {
            set.tensor(name)
                .map(|t| t.shape())
                .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))
        };
        let [hidden] = *shape(XRAY_NORM_WEIGHT)? else {
            return Err(EncoderError::Shape);
        };
        let [bottleneck, fc1_cols] = *shape(XRAY_FC1_WEIGHT)? else {
            return Err(EncoderError::Shape);
        };
        let [questions, fc2_cols] = *shape(XRAY_FC2_WEIGHT)? else {
            return Err(EncoderError::Shape);
        };
        if fc1_cols != hidden || fc2_cols != bottleneck {
            return Err(EncoderError::Shape);
        }
        let norm = AffineNorm {
            weight: load_vector(&set, XRAY_NORM_WEIGHT, hidden)?,
            bias: load_vector(&set, XRAY_NORM_BIAS, hidden)?,
            eps: HEAD_NORM_EPS,
        };
        let fc1 = load_linear(
            &set,
            XRAY_FC1_WEIGHT,
            Some(XRAY_FC1_BIAS),
            bottleneck,
            hidden,
        )?;
        let fc2 = load_linear(
            &set,
            XRAY_FC2_WEIGHT,
            Some(XRAY_FC2_BIAS),
            questions,
            bottleneck,
        )?;
        XRaySpanHead::new(norm, fc1, fc2)
    }

    /// The width of a state it reads.
    #[must_use]
    pub fn hidden(&self) -> usize {
        self.norm.weight.len()
    }

    /// The width between its two linear layers.
    #[must_use]
    pub fn bottleneck(&self) -> usize {
        self.fc1.rows()
    }

    /// The logits it gives a token.
    #[must_use]
    pub fn n_questions(&self) -> usize {
        self.fc2.rows()
    }

    /// The norm.
    #[must_use]
    pub fn norm(&self) -> &AffineNorm {
        &self.norm
    }

    /// The first linear layer.
    #[must_use]
    pub fn fc1(&self) -> &LinearLayer {
        &self.fc1
    }

    /// The second linear layer.
    #[must_use]
    pub fn fc2(&self) -> &LinearLayer {
        &self.fc2
    }

    /// Every token's logits, `[seq_len * n_questions]` row-major, from
    /// `seq_len` rows of `hidden` states; a Q8 layer's sums through
    /// [`ScalarQ8`].
    ///
    /// # Errors
    ///
    /// As [`XRaySpanHead::score_tokens_with_q8`].
    pub fn score_tokens(&self, hidden_states: &[f32], seq_len: usize) -> Result<Vec<f32>> {
        self.score_tokens_with_q8(hidden_states, seq_len, &ScalarQ8)
    }

    /// [`XRaySpanHead::score_tokens`] with a Q8 layer's sums through `k`.
    ///
    /// # Errors
    ///
    /// `Kernel` from `k.enter()`, first; `EmptySequence` for no token,
    /// `SequenceTooLong` past `ENCODER_SEQ_MAX`, `Shape` unless
    /// `hidden_states` is `seq_len * hidden` values, `Nonfinite` for a NaN
    /// or infinite state, activation or logit, all before or without a
    /// partial result; `Primitive` from GELU; `Resource`.
    pub fn score_tokens_with_q8<K: Q8Kernels + ?Sized>(
        &self,
        hidden_states: &[f32],
        seq_len: usize,
        k: &K,
    ) -> Result<Vec<f32>> {
        self.score_tokens_lanes(hidden_states, seq_len, k, &Inline)
    }

    /// [`XRaySpanHead::score_tokens_with_q8`] with the tokens spread over
    /// `exec`'s workers; each token's logits are computed alone, by the
    /// serial pass's operations, so every bit is the serial pass's.
    ///
    /// # Errors
    ///
    /// As [`XRaySpanHead::score_tokens_with_q8`]; `Resource` when a worker
    /// cannot run.
    pub fn score_tokens_with_exec<K: Q8Kernels + Sync + ?Sized, E: Executor + ?Sized>(
        &self,
        hidden_states: &[f32],
        seq_len: usize,
        k: &K,
        exec: &E,
    ) -> Result<Vec<f32>> {
        self.score_tokens_lanes(hidden_states, seq_len, k, &Spread(exec))
    }

    fn score_tokens_lanes<K: Q8Kernels + ?Sized, L: Lanes<K>>(
        &self,
        hidden_states: &[f32],
        seq_len: usize,
        k: &K,
        lanes: &L,
    ) -> Result<Vec<f32>> {
        k.enter()?;
        if seq_len == 0 {
            return Err(EncoderError::EmptySequence);
        }
        if seq_len > ENCODER_SEQ_MAX {
            return Err(EncoderError::SequenceTooLong {
                len: seq_len,
                limit: ENCODER_SEQ_MAX,
            });
        }
        let hidden = self.hidden();
        if hidden_states.len() != mul(seq_len, hidden)? {
            return Err(EncoderError::Shape);
        }
        finite(hidden_states)?;
        let width = self.n_questions();
        let mut out = Vec::new();
        reserve(&mut out, mul(seq_len, width)?)?;
        out.resize(mul(seq_len, width)?, 0.0);
        lanes.run(k, &mut out, width, |k, first, run| {
            k.enter()?;
            let start = mul(first, hidden)?;
            let states = hidden_states.get(start..).ok_or(EncoderError::Shape)?;
            for (state, slot) in states.chunks_exact(hidden).zip(run.chunks_exact_mut(width)) {
                let normed = head_primitives::layer_norm(
                    state,
                    &self.norm.weight,
                    &self.norm.bias,
                    self.norm.eps,
                )
                .map_err(head_fault)?;
                let mut mid = self.fc1.apply_with_q8(k, &normed)?;
                for v in &mut mid {
                    if !v.is_finite() {
                        return Err(EncoderError::Nonfinite);
                    }
                    *v = prim::gelu(*v).map_err(EncoderError::Primitive)?;
                }
                let logits = self.fc2.apply_with_q8(k, &mid)?;
                finite(&logits)?;
                if logits.len() != slot.len() {
                    return Err(EncoderError::Shape);
                }
                slot.copy_from_slice(&logits);
            }
            Ok(())
        })?;
        Ok(out)
    }

    /// The encoder's final states for `token_ids`, then every token's
    /// logits: [`EncoderModel::forward_states`] and
    /// [`XRaySpanHead::score_tokens`]. The encoder is read, never changed.
    ///
    /// # Errors
    ///
    /// As [`XRaySpanHead::score_encoder_with_q8`].
    pub fn score_encoder(&self, model: &EncoderModel, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.score_encoder_with_q8(model, token_ids, &ScalarQ8)
    }

    /// [`XRaySpanHead::score_encoder`] with every Q8 sum through `k`.
    ///
    /// # Errors
    ///
    /// `Shape` for an encoder whose hidden size is not the head's, before
    /// anything runs; as [`EncoderModel::forward_states_with_q8`] and
    /// [`XRaySpanHead::score_tokens_with_q8`].
    pub fn score_encoder_with_q8<K: Q8Kernels + ?Sized>(
        &self,
        model: &EncoderModel,
        token_ids: &[u32],
        k: &K,
    ) -> Result<Vec<f32>> {
        if model.config().hidden_size != self.hidden() {
            return Err(EncoderError::Shape);
        }
        let states = model.forward_states_with_q8(token_ids, k)?;
        self.score_tokens_with_q8(&states, token_ids.len(), k)
    }
}

/// `round(p)` with ties to even (the reference's `round`), for `p` in
/// `[0, PROBABILITY_SCALE]`; a value outside is clamped to it.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "p is checked to lie in [0, PROBABILITY_SCALE) before the truncating cast"
)]
fn round_half_even(p: f64) -> u32 {
    if p.is_nan() || p <= 0.0 {
        return 0;
    }
    if p >= f64::from(PROBABILITY_SCALE) {
        return PROBABILITY_SCALE;
    }
    let floor = p as u32;
    let up = match (p - f64::from(floor)).partial_cmp(&0.5) {
        Some(Ordering::Greater) => true,
        Some(Ordering::Equal) => floor & 1 == 1,
        _ => false,
    };
    if up {
        floor.saturating_add(1).min(PROBABILITY_SCALE)
    } else {
        floor
    }
}

/// A logit as parts per million, the reference's steps: the whole scale at
/// and past [`LOGIT_PPM_SATURATION`], zero at and below its negation, and
/// otherwise `round(1_000_000 / (1 + exp(-x)))` in binary64, ties to even.
/// `exp(-x)` is `prim`'s double-double stage rounded once to binary64, that
/// is `exp` correctly rounded (the reference's host `exp` is within an ulp
/// of it), and each other step binary64's own. A NaN is the whole scale, the
/// cautious end (the reference raises on it).
#[must_use]
pub fn logit_to_ppm(x: f32) -> u32 {
    if x.is_nan() || x >= LOGIT_PPM_SATURATION {
        return PROBABILITY_SCALE;
    }
    if x <= -LOGIT_PPM_SATURATION {
        return 0;
    }
    // Stage two is evaluated for every nonzero |x| here (well inside exp's
    // domain); at zero, exp is one.
    let odds = prim::stage_value(Primitive::Exp, 2, -x).map_or(1.0, |(hi, lo)| hi + lo);
    round_half_even(f64::from(PROBABILITY_SCALE) / (1.0 + odds))
}

/// One highlighted span of one question.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HighlightedSpan {
    /// The question, by its place in the head's logits.
    pub question_index: usize,
    /// The span's first byte in the text, on a character boundary.
    pub start_byte: usize,
    /// The byte past its last, on a character boundary, at least
    /// `start_byte`.
    pub end_byte: usize,
    /// Its largest token logit.
    pub peak_logit: f32,
    /// That logit in parts per million ([`logit_to_ppm`]).
    pub peak_ppm: u32,
}

impl HighlightedSpan {
    /// The span's text in `text`, the text it was extracted from.
    #[must_use]
    pub fn excerpt<'t>(&self, text: &'t str) -> Option<&'t str> {
        text.get(self.start_byte..self.end_byte)
    }
}

/// How tokens become spans: the reference's parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpanRule {
    /// A token is flagged when its logit is at least this.
    pub threshold_logit: f32,
    /// A flagged token starting at most this many bytes past the current
    /// span's end joins it.
    pub merge_gap: usize,
    /// The spans kept, the highest peaks first.
    pub max_spans: usize,
}

impl Default for SpanRule {
    fn default() -> SpanRule {
        SpanRule {
            threshold_logit: 0.0,
            merge_gap: DEFAULT_MERGE_GAP,
            max_spans: DEFAULT_MAX_SPANS,
        }
    }
}

/// The largest character boundary of `text` at or below `at`.
fn floor_boundary(text: &str, mut at: usize) -> usize {
    while at > 0 && !text.is_char_boundary(at) {
        at = at.saturating_sub(1);
    }
    at
}

/// The smallest character boundary of `text` at or above `at` (at most
/// its length).
fn ceil_boundary(text: &str, mut at: usize) -> usize {
    while at < text.len() && !text.is_char_boundary(at) {
        at = at.saturating_add(1);
    }
    at.min(text.len())
}

/// Question `question_index`'s spans in `text`: tokens in order, each a
/// byte span `offsets[t]` and its logit `logits[t * width +
/// question_index]`; a token with an empty span or a logit below the
/// threshold is skipped; a flagged token starting at most `merge_gap` bytes
/// past the current span's end extends it (its end the larger, its peak the
/// larger), otherwise it starts a new span. The spans are ordered by peak,
/// highest first (ties in order), the first `max_spans` kept, each clamped to
/// `text` and widened to its character boundaries, then ordered by start.
///
/// # Errors
///
/// `Shape` for a width of zero, a question past it, or logits that are not
/// `offsets.len() * width`; `Nonfinite` for a NaN or infinite logit or
/// threshold; `Bound` on overflow; `Resource`.
pub fn extract_spans(
    text: &str,
    offsets: &[(usize, usize)],
    logits: &[f32],
    width: usize,
    question_index: usize,
    rule: &SpanRule,
) -> Result<Vec<HighlightedSpan>> {
    if width == 0 || question_index >= width || logits.len() != mul(offsets.len(), width)? {
        return Err(EncoderError::Shape);
    }
    if !rule.threshold_logit.is_finite() {
        return Err(EncoderError::Nonfinite);
    }
    finite(logits)?;
    let mut raw: Vec<(usize, usize, f32, usize)> = Vec::new();
    reserve(&mut raw, offsets.len())?;
    for (&(start, end), row) in offsets.iter().zip(logits.chunks_exact(width)) {
        let logit = *row.get(question_index).ok_or(EncoderError::Shape)?;
        if end <= start || logit < rule.threshold_logit {
            continue;
        }
        match raw.last_mut() {
            Some(last) if start <= last.1.saturating_add(rule.merge_gap) => {
                last.1 = last.1.max(end);
                if logit > last.2 {
                    last.2 = logit;
                }
            }
            _ => {
                let ord = raw.len();
                raw.push((start, end, logit, ord));
            }
        }
    }
    raw.sort_unstable_by(|a, b| {
        b.2.partial_cmp(&a.2)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.3.cmp(&b.3))
    });
    raw.truncate(rule.max_spans);
    let mut out = Vec::new();
    reserve(&mut out, raw.len())?;
    for (start, end, peak, _) in raw {
        let start_byte = floor_boundary(text, start.min(text.len()));
        let end_byte = ceil_boundary(text, end.min(text.len()).max(start_byte));
        out.push(HighlightedSpan {
            question_index,
            start_byte,
            end_byte,
            peak_logit: peak,
            peak_ppm: logit_to_ppm(peak),
        });
    }
    out.sort_unstable_by_key(|span| (span.start_byte, span.end_byte));
    Ok(out)
}

/// One window's tokens: each token's byte span in the whole text, and its
/// `width` logits, row-major.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindowLogits<'a> {
    /// Each token's `(start, end)` byte span in the document.
    pub offsets: &'a [(usize, usize)],
    /// `offsets.len() * width` logits.
    pub logits: &'a [f32],
}

/// Every window's tokens joined onto one document-level token list.
#[derive(Clone, Debug, PartialEq)]
pub struct StitchedLogits {
    /// Each distinct token span, ascending by `(start, end)`.
    pub offsets: Vec<(usize, usize)>,
    /// `offsets.len() * width` logits, row-major.
    pub logits: Vec<f32>,
    /// The logits a token holds.
    pub width: usize,
}

/// The windows' tokens joined by their byte spans: a token with an empty
/// span (a head, a closing token, padding) is skipped; a span seen by
/// several windows (or twice in one) keeps, per question, the largest logit
/// any gave it (the first on a tie), the cautious join; the result is sorted
/// by `(start, end)`, ready for [`extract_spans`].
///
/// # Errors
///
/// `Shape` for a width of zero or a window whose logits are not
/// `offsets.len() * width`; `Bound` for a width past
/// `ENCODER_HEAD_OUTPUTS_MAX` or on overflow; `Nonfinite` for a NaN or
/// infinite logit; `Resource`.
pub fn stitch_window_logits(windows: &[WindowLogits<'_>], width: usize) -> Result<StitchedLogits> {
    if width == 0 {
        return Err(EncoderError::Shape);
    }
    if width > ENCODER_HEAD_OUTPUTS_MAX {
        return Err(EncoderError::Bound);
    }
    let mut tokens = 0_usize;
    for window in windows {
        if window.logits.len() != mul(window.offsets.len(), width)? {
            return Err(EncoderError::Shape);
        }
        finite(window.logits)?;
        tokens = tokens
            .checked_add(window.offsets.len())
            .ok_or(EncoderError::Bound)?;
    }
    let mut seen: Vec<((usize, usize), usize, &[f32])> = Vec::new();
    reserve(&mut seen, tokens)?;
    let mut order = 0_usize;
    for window in windows {
        for (&(start, end), row) in window.offsets.iter().zip(window.logits.chunks_exact(width)) {
            if end > start {
                seen.push(((start, end), order, row));
                order = order.saturating_add(1);
            }
        }
    }
    // Preserve window order on equal byte spans with zero scratch allocation.
    seen.sort_unstable_by_key(|entry| (entry.0, entry.1));
    let mut offsets: Vec<(usize, usize)> = Vec::new();
    reserve(&mut offsets, seen.len())?;
    let mut logits: Vec<f32> = Vec::new();
    reserve(&mut logits, mul(seen.len(), width)?)?;
    for (key, _, row) in seen {
        if offsets.last() == Some(&key) {
            let at = logits.len().checked_sub(width).ok_or(EncoderError::Shape)?;
            let held = logits.get_mut(at..).ok_or(EncoderError::Shape)?;
            for (h, v) in held.iter_mut().zip(row) {
                if *v > *h {
                    *h = *v;
                }
            }
        } else {
            offsets.push(key);
            logits.extend_from_slice(row);
        }
    }
    Ok(StitchedLogits {
        offsets,
        logits,
        width,
    })
}
