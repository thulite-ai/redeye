//! A bidirectional encoder and its classification heads, in binary32 or Q8
//!: the inference core of Redeye's own encoder
//! models, `UltraBERT` (unified `V1+A2`: a [`MultiHeadClassifier`] whose
//! per-set linear heads read one shared [`HeadTrunk`]) and `ModernBERT`
//! (`horizon-small`, an [`OptionHead`] over options cached once).
//!
//! **Dormant.** Nothing selects it and no image links it; its tests run on
//! synthetic weights only. It has no tokenizer and no checkpoint names: a
//! caller maps a checkpoint's tensors to [`EncoderWeights`] (for example with
//! [`load_linear`] over a [`ShardSet`]). A checkpoint may also hold its
//! linear layers pre-quantized (see "Pre-quantized checkpoints" below), and
//! [`crate::encoder_bundle`] admits one only after its shards' digests and a
//! pinned self-test.
//!
//! # The graph
//!
//! For `token_ids` of length `n` (1 to the configuration's `max_seq_len`,
//! every id below the vocabulary; refused whole otherwise, never cut):
//!
//! 1. `x[i]` is row `token_ids[i]` of the embeddings, then the embedding
//!    norm if there is one (`ModernBERT`'s);
//! 2. each layer `l`, pre-norm and residual:
//!    * `h = norm(x)` (the layer's `pre_attn_norm`; `None` is the identity,
//!      as `ModernBERT`'s first layer, whose input is the embedding norm's);
//!    * `q, k, v` = the three projections of `h`; each head's `q` and `k`
//!      rotated at its position by the half-split `RoPE` of `ops::rope` over
//!      the whole head, with inverse frequencies
//!      `1 / exp((2i / head_dim) * log1p(theta_l - 1))`;
//!    * each query `i` attends, per head, every key `j` of the sequence
//!      (`layer_window_radii[l]` is `None`: global and bidirectional) or
//!      every `j` with `|i - j| <= r` (`Some(r)`: a symmetric local window
//!      of radius `r`, at most `2r + 1` keys; see "Local attention" below);
//!      scores `dot(q, k) * (1 / sqrt(head_dim))`, `ops::softmax` over the
//!      keys attended, `sum p_j * v_j` over ascending `j` from +0, the
//!      output projection, added to `x`;
//!    * `x += down(act(gate(norm(x))) * up(norm(x)))` with the layer's
//!      `mlp_norm`: `act` is `SiLU` (`SwiGLU`) for `UltraBERT` and the
//!      erf-form GELU [`prim::gelu`], correctly rounded (`GeGLU`), for
//!      `ModernBERT`. `ModernBERT`'s fused `Wi` maps to `gate` as its
//!      first `intermediate_size` rows and `up` as the rest; its fused `Wqkv`
//!      to `query`, `key` and `value` in that order;
//! 3. the final norm on every position, then the mean over the `n`
//!    positions (ascending from +0, then one division): the pooled vector.
//!
//! `norm` is the architecture's: `UltraBERT`'s `RMSNorm`
//! `(x * (1 / sqrt(mean(x^2) + eps))) * w` with a plain weight (not
//! Qwen3.5's `1 + w`), `ModernBERT`'s centered `LayerNorm` without bias,
//! `((x - mean) / sqrt(var + eps)) * w` (biased variance), and
//! `RedeyeBaseV1`'s affine `LayerNorm`, `((x - mean) / sqrt(var + eps)) * w + b`
//! (see "`RedeyeBaseV1`" below). Every reduction
//! ascends from +0 and every primitive is the crate's (`prim::sqrt`, `exp`,
//! `sin`, `cos`, `silu`, `gelu`), so a binary32 pass is one fixed sequence of
//! operations. Every GELU here, the `GeGLU`'s and the heads', is
//! [`prim::gelu`]: `x (1 + erf(x / sqrt 2)) / 2`
//! correctly rounded as one function, in two certified stages, so any
//! correct implementation gives the same bits; a NaN or infinite activation
//! is refused as `Nonfinite` before it. (`head_primitives::gelu_erf_reference`,
//! the bounded quadrature these passes used before, is unchanged and no
//! longer called here.) A norm whose mean, mean square or denominator
//! overflows is refused as `Nonfinite`, never turned into a zero vector.
//!
//! # `RedeyeBaseV1`
//!
//! [`EncoderArch::RedeyeBaseV1`] is the graph above with three changes, its
//! parameters beyond [`EncoderWeights`] held in [`RedeyeBaseNorms`] and the
//! model made by [`EncoderModel::new_redeye_base`]:
//!
//! * every norm (the embedding norm, each layer's two and the final one) is
//!   the affine `LayerNorm` with a bias,
//!   `((x - mean) / sqrt(var + eps)) * w + b`, each operation rounded in
//!   that order;
//! * each head's query and key, at each position, go through the layer's
//!   per-head affine `LayerNorm` over `head_dim` (QK-Norm: `q_norm` and
//!   `k_norm`, one weight and bias shared by every head) right after the
//!   projection and before `RoPE`;
//! * the MLP is `GeGLU`, as `ModernBERT`'s: `gate` is the first
//!   `intermediate_size` rows of the fused `wi`, `up` the rest, and the
//!   activation [`prim::gelu`].
//!
//! Its layers alternate global and local attention by
//! `layer % global_attn_every == 0` (global, `rope_theta_global`) and the
//! rest local (radius `local_window / 2`, `rope_theta_local`), which a
//! configuration expresses as [`EncoderConfig::layer_window_radii`] and
//! [`EncoderConfig::layer_rope_theta`]; the per-pass `RoPE` tables are built
//! once for each distinct base, as for the other two.
//!
//! # Local attention: one radius, two conventions
//!
//! A local layer is given by its one-sided radius `r`: query `i` reads
//! every key `j` with `|i - j| <= r`, so key `i + r` is read and key
//! `i + r + 1` is not. The two public configurations spell a window
//! differently, and a loader converts:
//!
//! * `ModernBERT`'s `local_attention` is the window's whole width:
//!   `local_attention = 128` reads `|i - j| <= 64`, 129 keys, so pass
//!   `Some(local_attention / 2)`, here `Some(64)`;
//! * `UltraBERT`'s `attention_windows[l]` is the radius itself:
//!   `attention_windows[l] = 128` reads `|i - j| <= 128`, 257 keys, so pass
//!   `Some(attention_windows[l])`, here `Some(128)`.
//!
//! Confirm the convention against a checkpoint's own configuration before
//! loading it: halving an `UltraBERT` radius, or passing a `ModernBERT`
//! width unhalved, gives every position a different context from training
//! and nothing refuses it.
//!
//! # The heads
//!
//! * [`MultiHeadClassifier`]: named heads over the pooled vector, each a
//!   linear layer or `LayerNorm -> Linear -> GELU -> Linear`, read either
//!   from the pooled vector itself or from one shared [`HeadTrunk`],
//!   `LayerNorm(GELU(dense(pooled)))` (`Linear(H -> m) -> GELU ->
//!   LayerNorm(m, affine)`), computed once for every head. The unified
//!   `V1+A2` head is a trunk of `Linear(H -> H)` and `LayerNorm(H, affine,
//!   1e-5)` with one `Linear(H -> Q)` head per question set
//!   ([`MultiHeadClassifier::with_trunk`]).
//! * [`OptionHead`]: a scene and each option are encoded by the same
//!   encoder and pooled; `s = ln(scene_proj(scene))` and
//!   `a = ln(opt_proj(option))`, where each projection is
//!   `LayerNorm(affine) -> Linear -> GELU -> Linear` and `ln` the
//!   parameter-free `LayerNorm` (gamma 1, beta 0); the score is
//!   `scorer([s, a, s * a, |s - a|])` with `scorer = Linear(4p, p) -> GELU ->
//!   Linear(p, 1)`. An option's `a` depends on the option alone, so it is
//!   computed once ([`OptionModel::encode_option`]) and every scene is
//!   scored against the cached vectors.
//!
//! `quantize_to_q8` converts every linear layer of an encoder and its heads
//! to the Q8 profile of [`crate::quant_i8`]; embeddings and norms stay
//! binary32. `quantize_encoder_to_q8` converts the encoder's alone and
//! copies every head as it is: binary32 heads are the recommended default,
//! since the heads are a small share of the weights and a one-row scorer or
//! a few-logit head is where a quantization error is least diluted.
//!
//! # Q8 backends
//!
//! Every public pass has a `_with_q8` twin taking a
//! [`crate::quant_i8::Q8Kernels`] backend `k`, and the plain method is the
//! twin with [`ScalarQ8`]: `forward_states_with_q8`, `forward_hidden_with_q8`,
//! `HeadTrunk::apply_with_q8`, `Projection::apply_with_q8`,
//! `ClassifierHead::logits_with_q8`, `MultiHeadClassifier::logits_with_q8`
//! and `head_logits_with_q8`, `MultiHeadModel::classify_with_q8`,
//! `OptionHead::scene_vector_with_q8`, `option_vector_with_q8` and
//! `score_with_q8`, and `OptionModel::encode_option_with_q8` and
//! `score_scene_against_options_with_q8`. The Q8 layers' integer sums come
//! from `k`, and so do attention's two binary32 products:
//! each head's scores (`Q·K^T`, [`Q8Kernels::attn_scores_head`]) and
//! weighted sum (`P·V`, [`Q8Kernels::attn_weighted_sum_head`]), each output
//! one fixed sequence of operations that every backend must give bit for bit
//! (see [`crate::quant_i8`]). Every other binary32 step (embeddings, norms,
//! `RoPE`, the softmax, GELU, the Q8 tail) is this crate's own. Each twin
//! calls `k.enter()` first,
//! before any other check, as the decoder's `Session::feed` and
//! `Session::logits` call `Kernels::enter`: a backend that refuses its
//! environment (an AVX-512 backend's MXCSR) is refused as `Kernel` even for
//! a malformed request, and even for a pass with binary32 weights only,
//! since MXCSR governs the binary32 arithmetic as well. Each Q8 projection
//! enters `k` again (`q8_linear_with`), so a standalone layer is never run
//! unchecked, and each attention call enters it too.
//!
//! # Pre-quantized checkpoints
//!
//! A linear layer's weight `W` may be stored as the parts of its
//! [`Q8Matrix`]: an `I8` `[rows, cols]` tensor `W` and, beside it, an `F32`
//! `[rows]` tensor `W.q8_scale` ([`Q8_SCALE_SUFFIX`]), one scale per output
//! row, exactly as [`Q8Matrix::quantize_f32`] makes them. [`load_linear_q8`]
//! reads the two straight into [`LinearLayer::Q8`], never through a binary32
//! copy, so a pre-quantized checkpoint gives the layer [`LinearLayer::to_q8`]
//! gives, bit for bit, without quantizing at load. Q8 is row-wise, so rows
//! `a..b` of a fused matrix quantized whole are the rows of `a..b` quantized
//! alone, scales included: [`load_linear_q8_slice`] reads `ModernBERT`'s fused
//! `Wqkv` (`[3 * hidden, hidden]`) and `Wi` (`[2 * intermediate, hidden]`)
//! as its parts, as [`load_linear_slice`] does in binary32.
//!
//! Nothing is guessed: a missing scale is `Safetensors(Missing)`; a scale
//! that is not `F32` is `Safetensors(WrongDtype)` (a `BF16` scale cannot hold
//! the scale `quantize_f32` wrote); one not `[rows]` is `Shape`; a stored
//! -128 is `QuantRange`; a scale that is NaN, infinite, zero or negative is
//! `QuantScale` (read raw, so a nonfinite scale is named as a scale); and a
//! scale beside a tensor read as binary32 (a float weight or any bias) is
//! `OrphanScale`, never ignored. [`WeightLoadMode`] chooses per checkpoint:
//! `FloatOnly` ([`load_linear`] with that refusal), `Q8Only` (pre-quantized
//! or refused) or `Auto` (each weight by its own type). [`check_q8_pairs`]
//! holds a whole checkpoint to the same pairing, so a scale beside a tensor
//! no loader reads (an embedding, a norm) is refused too. Embeddings, norms
//! and the heads' norms stay binary32 in every mode.

use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

use redeye_core::bounds::encoder::{
    ENCODER_HEAD_OUTPUTS_MAX, ENCODER_HEADS_MAX, ENCODER_OPTIONS_MAX, ENCODER_SEQ_MAX,
    ENCODER_WINDOW_MAX,
};
use redeye_core::bounds::runtime::{MAX_DIMENSION, MAX_LAYERS};

use crate::exec::{Executor, Inline, Lanes, Spread};
use crate::head_primitives::{self, Fault};
use crate::ops;
use crate::prim;
use crate::quant_i8::{
    LinearLayer, PrequantBatch, Q8Kernels, Q8Matrix, ScalarQ8, quantize_batch_rows,
};
use crate::refusal::Refusal;
use crate::safetensors::{Dtype, SafetensorsError, ShardSet};

/// The epsilon of `PyTorch`'s `LayerNorm` by default, and of the option
/// head's parameter-free norms.
pub const HEAD_NORM_EPS: f32 = 1e-5;

/// Which of the two encoders.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EncoderArch {
    /// `RMSNorm` (plain weight) and `SwiGLU`.
    UltraBert,
    /// `LayerNorm` without bias and `GeGLU`.
    ModernBert,
    /// Affine `LayerNorm` with a bias, per-head QK-Norm before `RoPE`, and
    /// `GeGLU` (the module's "`RedeyeBaseV1`").
    RedeyeBaseV1,
}

/// What is wrong with a configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigFault {
    /// No layer, or more than `MAX_LAYERS`.
    LayerCount,
    /// A vocabulary, hidden or intermediate size of zero or past
    /// `MAX_DIMENSION`.
    Dimension,
    /// No head, or `hidden_size != num_heads * head_dim`.
    Heads,
    /// A head size of zero or odd (`RoPE` pairs its halves).
    HeadDim,
    /// A norm epsilon that is not positive and finite.
    NormEps,
    /// Not one window radius per layer, or a radius of zero or past
    /// `ENCODER_WINDOW_MAX`.
    Windows,
    /// Not one `RoPE` base per layer, or one that is not finite or is below
    /// 1 (every real base is at least 1; below it the inverse frequencies
    /// pass 1, and at 2^-25 or less they are NaN and infinite), or an
    /// inverse frequency computed outside (0, 1].
    RopeTheta,
    /// A position ceiling of zero or past `ENCODER_SEQ_MAX`.
    SeqLen,
}

/// Every way the encoder, its heads or the Q8 kernel refuse, by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EncoderError {
    /// The configuration is malformed or past a bound.
    Config(ConfigFault),
    /// A sequence with no token.
    EmptySequence,
    /// A sequence longer than the configuration admits; refused whole.
    SequenceTooLong {
        /// Its length.
        len: usize,
        /// The ceiling.
        limit: usize,
    },
    /// A token identifier outside the vocabulary.
    TokenOutOfRange {
        /// The token.
        token: u32,
        /// The vocabulary's size.
        vocab: usize,
    },
    /// A tensor, vector or operand of the wrong size.
    Shape,
    /// A dimension or count past its bound, or arithmetic that overflows.
    Bound,
    /// A weight, bias or norm parameter that is NaN or infinite.
    NonfiniteWeight,
    /// An activation, input or output that is NaN or infinite.
    Nonfinite,
    /// A Q8 scale that is not positive and finite.
    QuantScale,
    /// A stored Q8 weight of -128, outside the symmetric range.
    QuantRange,
    /// An allocation failed.
    Resource,
    /// A certified primitive refused.
    Primitive(Refusal),
    /// A head primitive (pooling) refused.
    Head(Fault),
    /// A head name that is empty, repeated, or not held.
    HeadName,
    /// No head, or more than `ENCODER_HEADS_MAX`, or a head with no output
    /// or more than `ENCODER_HEAD_OUTPUTS_MAX`.
    HeadCount,
    /// No cached option, or more than `ENCODER_OPTIONS_MAX`.
    Options,
    /// A checkpoint refused while loading a tensor.
    Safetensors(SafetensorsError),
    /// A Q8 kernel backend refused (missing CPU feature or non-profile MXCSR).
    Kernel(Refusal),
    /// A `.q8_scale` tensor beside a tensor that is not an `I8` weight (a
    /// binary32 or `BF16` weight, a bias, or no tensor at all): an
    /// unexpected scale is refused, never ignored.
    OrphanScale,
    /// A pass's metered scratch would pass its budget
    /// ([`crate::scratch::ScratchMeter`]); nothing is allocated past it.
    ScratchBudget,
}

type Result<T> = core::result::Result<T, EncoderError>;

fn zeros(n: usize) -> Result<Vec<f32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| EncoderError::Resource)?;
    v.resize(n, 0.0);
    Ok(v)
}

fn copy_of<T: Copy>(values: &[T]) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(values.len())
        .map_err(|_| EncoderError::Resource)?;
    v.extend_from_slice(values);
    Ok(v)
}

fn copy_option(values: Option<&Vec<f32>>) -> Result<Option<Vec<f32>>> {
    values.map(|v| copy_of(v)).transpose()
}

fn finite(values: &[f32]) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(EncoderError::Nonfinite)
    }
}

/// A parameter vector of `len` finite values.
fn check_param(values: &[f32], len: usize) -> Result<()> {
    if values.len() != len {
        return Err(EncoderError::Shape);
    }
    if !values.iter().all(|v| v.is_finite()) {
        return Err(EncoderError::NonfiniteWeight);
    }
    Ok(())
}

fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(EncoderError::Bound)
}

/// Row `i` of a row-major matrix `width` wide.
fn row(values: &[f32], i: usize, width: usize) -> Result<&[f32]> {
    let start = mul(i, width)?;
    let end = start.checked_add(width).ok_or(EncoderError::Bound)?;
    values.get(start..end).ok_or(EncoderError::Shape)
}

/// `RMSNorm` with a plain weight: `(x * r) * w` with
/// `r = 1 / sqrt(sum(x^2) / n + eps)`, the operations of
/// `ops::inverse_rms` in its order (that function, which the decoder shares,
/// is unchanged), here so that an overflow is refused: a mean square or `r`
/// that is not finite, or an `r` of zero, is `Nonfinite`, never a zero
/// vector.
fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) -> Result<()> {
    if out.len() != x.len() || w.len() != x.len() {
        return Err(EncoderError::Shape);
    }
    let squares = x.iter().fold(0.0, |acc, v| acc + v * v);
    let mean_sq = squares / ops::count(x.len());
    let r = 1.0 / prim::sqrt(mean_sq + eps);
    if !mean_sq.is_finite() || !r.is_finite() || r <= 0.0 {
        return Err(EncoderError::Nonfinite);
    }
    for ((o, v), g) in out.iter_mut().zip(x).zip(w) {
        *o = (v * r) * g;
    }
    finite(out)
}

/// Centered `LayerNorm` with biased variance: `(x - mean) / sqrt(var +
/// eps)`, then `* gamma` and `+ beta` where given (the order and the checks
/// of `head_primitives::layer_norm`: a mean or a denominator that is not
/// finite, or a denominator of zero, is `Nonfinite`, never a zero vector).
pub(crate) fn layer_norm(
    x: &[f32],
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) -> Result<()> {
    if out.len() != x.len()
        || gamma.is_some_and(|g| g.len() != x.len())
        || beta.is_some_and(|b| b.len() != x.len())
    {
        return Err(EncoderError::Shape);
    }
    let count = ops::count(x.len());
    let mean = x.iter().fold(0.0, |sum, v| sum + v) / count;
    let variance = x.iter().fold(0.0, |sum, v| {
        let d = v - mean;
        sum + d * d
    }) / count;
    let denominator = prim::sqrt(variance + eps);
    if !mean.is_finite() || !denominator.is_finite() || denominator <= 0.0 {
        return Err(EncoderError::Nonfinite);
    }
    for (i, (o, v)) in out.iter_mut().zip(x).enumerate() {
        let mut y = (v - mean) / denominator;
        if let Some(g) = gamma.and_then(|g| g.get(i)) {
            y *= g;
        }
        if let Some(b) = beta.and_then(|b| b.get(i)) {
            y += b;
        }
        *o = y;
    }
    finite(out)
}

/// The erf-form GELU of one activation, [`prim::gelu`], correctly rounded.
/// A NaN or infinite activation is refused as `Nonfinite` (`prim::gelu`
/// itself would return NaN, +inf or -0 for it), never computed.
pub(crate) fn gelu(v: f32) -> Result<f32> {
    if !v.is_finite() {
        return Err(EncoderError::Nonfinite);
    }
    prim::gelu(v).map_err(EncoderError::Primitive)
}

/// The erf-form GELU, element by element.
fn gelu_in_place(values: &mut [f32]) -> Result<()> {
    for v in values.iter_mut() {
        *v = gelu(*v)?;
    }
    Ok(())
}

/// `RoPE`'s inverse frequencies for a head of `head_dim` and base `theta`:
/// `1 / exp((2i / head_dim) * log1p(theta - 1))`, each operation rounded.
fn inverse_frequencies(theta: f32, head_dim: usize) -> Result<Vec<f32>> {
    let ln_theta = prim::log1p(theta - 1.0).map_err(EncoderError::Primitive)?;
    let width = ops::count(head_dim);
    let half = head_dim >> 1;
    let mut out = Vec::new();
    out.try_reserve_exact(half)
        .map_err(|_| EncoderError::Resource)?;
    for i in 0..half {
        let e = ops::count(mul(i, 2)?) / width;
        out.push(1.0 / prim::exp(e * ln_theta).map_err(EncoderError::Primitive)?);
    }
    Ok(out)
}

/// One pass's `RoPE` tables: each distinct frequency table's cosines and
/// sines for every position (`seq` rows of the table's length), and which
/// table each layer uses.
struct Rotary {
    /// `(first layer using it, cos, sin)`.
    tables: Vec<(usize, Vec<f32>, Vec<f32>)>,
    of_layer: Vec<usize>,
}

impl Rotary {
    /// Layer `index`'s cosines and sines.
    fn of(&self, index: usize) -> Result<(&[f32], &[f32])> {
        let at = *self.of_layer.get(index).ok_or(EncoderError::Shape)?;
        let (_, cos, sin) = self.tables.get(at).ok_or(EncoderError::Shape)?;
        Ok((cos, sin))
    }
}

/// `src`, `rows` rows of `cols`, transposed: element `(r, c)` at
/// `c * rows + r`, so that row `c` of the result is column `c` of `src`.
fn transpose(src: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
    transpose_strided(src, rows, cols, cols, 0)
}

/// Transpose a `cols`-wide sub-block at `col_offset..col_offset + cols` from
/// each `stride`-wide row of `src` into `[cols, rows]`.
fn transpose_strided(
    src: &[f32],
    rows: usize,
    cols: usize,
    stride: usize,
    col_offset: usize,
) -> Result<Vec<f32>> {
    let end = col_offset.checked_add(cols).ok_or(EncoderError::Bound)?;
    if cols == 0 || end > stride || src.len() != mul(rows, stride)? {
        return Err(EncoderError::Shape);
    }
    let cells = mul(rows, cols)?;
    let mut out = zeros(cells)?;
    for (c, column) in out.chunks_exact_mut(rows.max(1)).enumerate() {
        let idx = col_offset.checked_add(c).ok_or(EncoderError::Bound)?;
        for (dst, line) in column.iter_mut().zip(src.chunks_exact(stride)) {
            *dst = *line.get(idx).ok_or(EncoderError::Shape)?;
        }
    }
    Ok(out)
}

/// Elementwise micro-op threshold below which inline execution beats OS
/// scoped-thread spawning while remaining 0-ULP bit-identical.
const MICRO_OP_INLINE_FLOATS: usize = 131_072;

/// Small-matrix weight byte ceiling below which token-fused layers stay L2-resident
/// without needing weight-row partitioning.
const FUSED_WEIGHT_BYTES_SMALL: usize = 524_288;

/// The keys query `i` attends, as `first..past`: all of them (`None`), or
/// every `j` with `|i - j| <= r` (`Some(r)`).
fn attended(i: usize, seq: usize, radius: Option<usize>) -> Result<(usize, usize)> {
    match radius {
        None => Ok((0, seq)),
        Some(r) => {
            let end = i
                .checked_add(r)
                .and_then(|e| e.checked_add(1))
                .ok_or(EncoderError::Bound)?;
            Ok((i.saturating_sub(r), end.min(seq)))
        }
    }
}

/// An encoder's shape.
#[derive(Clone, Debug, PartialEq)]
pub struct EncoderConfig {
    /// Which encoder.
    pub arch: EncoderArch,
    /// Token identifiers are below it.
    pub vocab_size: usize,
    /// The residual stream's width, `num_heads * head_dim`.
    pub hidden_size: usize,
    /// Layers, at least one.
    pub num_layers: usize,
    /// Attention heads per layer (keys and values have as many).
    pub num_heads: usize,
    /// One head's width, even.
    pub head_dim: usize,
    /// The gated MLP's width.
    pub intermediate_size: usize,
    /// Every norm's epsilon.
    pub norm_eps: f32,
    /// One per layer: `None` global attention, `Some(r)` a symmetric local
    /// window of radius `r`, every key `j` with `|i - j| <= r`, `r` in 1 to
    /// `ENCODER_WINDOW_MAX` (`ModernBERT`: `local_attention / 2`;
    /// `UltraBERT`: `attention_windows[l]`; see the module's documentation).
    pub layer_window_radii: Vec<Option<usize>>,
    /// One `RoPE` base per layer.
    pub layer_rope_theta: Vec<f32>,
    /// The longest sequence admitted, at most `ENCODER_SEQ_MAX`.
    pub max_seq_len: usize,
}

impl EncoderConfig {
    /// Check every rule and bound, before anything is allocated.
    ///
    /// # Errors
    ///
    /// `Config` naming the first fault found.
    pub fn validate(&self) -> Result<()> {
        let fault = |f| Err(EncoderError::Config(f));
        if self.num_layers == 0 || self.num_layers > MAX_LAYERS {
            return fault(ConfigFault::LayerCount);
        }
        let dims = [self.vocab_size, self.hidden_size, self.intermediate_size];
        if dims.iter().any(|d| *d == 0 || *d > MAX_DIMENSION) {
            return fault(ConfigFault::Dimension);
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return fault(ConfigFault::HeadDim);
        }
        if self.num_heads == 0
            || self.num_heads.checked_mul(self.head_dim) != Some(self.hidden_size)
        {
            return fault(ConfigFault::Heads);
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return fault(ConfigFault::NormEps);
        }
        if self.layer_window_radii.len() != self.num_layers
            || self
                .layer_window_radii
                .iter()
                .flatten()
                .any(|r| *r == 0 || *r > ENCODER_WINDOW_MAX)
        {
            return fault(ConfigFault::Windows);
        }
        if self.layer_rope_theta.len() != self.num_layers
            || self
                .layer_rope_theta
                .iter()
                .any(|t| !t.is_finite() || *t < 1.0)
        {
            return fault(ConfigFault::RopeTheta);
        }
        if self.max_seq_len == 0 || self.max_seq_len > ENCODER_SEQ_MAX {
            return fault(ConfigFault::SeqLen);
        }
        Ok(())
    }

    fn try_clone(&self) -> Result<EncoderConfig> {
        Ok(EncoderConfig {
            arch: self.arch,
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            num_layers: self.num_layers,
            num_heads: self.num_heads,
            head_dim: self.head_dim,
            intermediate_size: self.intermediate_size,
            norm_eps: self.norm_eps,
            layer_window_radii: copy_of(&self.layer_window_radii)?,
            layer_rope_theta: copy_of(&self.layer_rope_theta)?,
            max_seq_len: self.max_seq_len,
        })
    }
}

/// One layer's parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct EncoderLayer {
    /// The norm before attention, `hidden_size` long; `None` is the
    /// identity.
    pub pre_attn_norm: Option<Vec<f32>>,
    /// `hidden` by `hidden`.
    pub query: LinearLayer,
    /// `hidden` by `hidden`.
    pub key: LinearLayer,
    /// `hidden` by `hidden`.
    pub value: LinearLayer,
    /// The output projection, `hidden` by `hidden`.
    pub output: LinearLayer,
    /// The norm before the MLP, `hidden_size` long.
    pub mlp_norm: Vec<f32>,
    /// `intermediate` by `hidden`, activated.
    pub gate: LinearLayer,
    /// `intermediate` by `hidden`.
    pub up: LinearLayer,
    /// `hidden` by `intermediate`.
    pub down: LinearLayer,
}

impl EncoderLayer {
    fn linears(&self) -> [&LinearLayer; 7] {
        [
            &self.query,
            &self.key,
            &self.value,
            &self.output,
            &self.gate,
            &self.up,
            &self.down,
        ]
    }

    fn to_q8(&self) -> Result<EncoderLayer> {
        Ok(EncoderLayer {
            pre_attn_norm: copy_option(self.pre_attn_norm.as_ref())?,
            query: self.query.to_q8()?,
            key: self.key.to_q8()?,
            value: self.value.to_q8()?,
            output: self.output.to_q8()?,
            mlp_norm: copy_of(&self.mlp_norm)?,
            gate: self.gate.to_q8()?,
            up: self.up.to_q8()?,
            down: self.down.to_q8()?,
        })
    }
}

/// An encoder's parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct EncoderWeights {
    /// `vocab_size` rows of `hidden_size`, row-major.
    pub embeddings: Vec<f32>,
    /// The norm after the embedding lookup, if any (`ModernBERT`'s).
    pub embedding_norm: Option<Vec<f32>>,
    /// One per layer.
    pub layers: Vec<EncoderLayer>,
    /// The norm after the last layer.
    pub final_norm: Vec<f32>,
}

/// One `RedeyeBaseV1` layer's parameters beyond [`EncoderLayer`]: the
/// biases of its two norms (their weights are the layer's
/// `pre_attn_norm` and `mlp_norm`) and its per-head query and key norms.
#[derive(Clone, Debug, PartialEq)]
pub struct RedeyeBaseLayerNorms {
    /// The attention norm's bias, `hidden_size` long.
    pub attn_norm_bias: Vec<f32>,
    /// The MLP norm's bias, `hidden_size` long.
    pub mlp_norm_bias: Vec<f32>,
    /// The per-head query norm's weight, `head_dim` long.
    pub q_norm_weight: Vec<f32>,
    /// The per-head query norm's bias, `head_dim` long.
    pub q_norm_bias: Vec<f32>,
    /// The per-head key norm's weight, `head_dim` long.
    pub k_norm_weight: Vec<f32>,
    /// The per-head key norm's bias, `head_dim` long.
    pub k_norm_bias: Vec<f32>,
}

impl RedeyeBaseLayerNorms {
    fn check(&self, hidden: usize, head_dim: usize) -> Result<()> {
        check_param(&self.attn_norm_bias, hidden)?;
        check_param(&self.mlp_norm_bias, hidden)?;
        for v in [
            &self.q_norm_weight,
            &self.q_norm_bias,
            &self.k_norm_weight,
            &self.k_norm_bias,
        ] {
            check_param(v, head_dim)?;
        }
        Ok(())
    }

    fn try_clone(&self) -> Result<RedeyeBaseLayerNorms> {
        Ok(RedeyeBaseLayerNorms {
            attn_norm_bias: copy_of(&self.attn_norm_bias)?,
            mlp_norm_bias: copy_of(&self.mlp_norm_bias)?,
            q_norm_weight: copy_of(&self.q_norm_weight)?,
            q_norm_bias: copy_of(&self.q_norm_bias)?,
            k_norm_weight: copy_of(&self.k_norm_weight)?,
            k_norm_bias: copy_of(&self.k_norm_bias)?,
        })
    }
}

/// What a `RedeyeBaseV1` encoder holds beyond [`EncoderWeights`]: every
/// norm's bias (the weights are [`EncoderWeights`]'s) and each layer's
/// QK-Norm.
#[derive(Clone, Debug, PartialEq)]
pub struct RedeyeBaseNorms {
    /// The embedding norm's bias, `hidden_size` long.
    pub embedding_norm_bias: Vec<f32>,
    /// One per layer.
    pub layers: Vec<RedeyeBaseLayerNorms>,
    /// The final norm's bias, `hidden_size` long.
    pub final_norm_bias: Vec<f32>,
}

impl RedeyeBaseNorms {
    fn try_clone(&self) -> Result<RedeyeBaseNorms> {
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(self.layers.len())
            .map_err(|_| EncoderError::Resource)?;
        for layer in &self.layers {
            layers.push(layer.try_clone()?);
        }
        Ok(RedeyeBaseNorms {
            embedding_norm_bias: copy_of(&self.embedding_norm_bias)?,
            layers,
            final_norm_bias: copy_of(&self.final_norm_bias)?,
        })
    }
}

/// Optional adaptive recurrent-depth looping parameters (`Looped-Redeye`,
/// `arXiv:2612.21644`), stored inside `encoder.safetensors` as exact `F32`
/// tensors (`loop_spec`, `loop_step_emb`, `loop_anchor_gate`).
#[derive(Clone, Debug, PartialEq)]
pub struct LoopConfig {
    /// First layer index (inclusive) in the recurrent reasoning block.
    pub loop_start: usize,
    /// End layer index (exclusive) of the recurrent reasoning block.
    pub loop_end: usize,
    /// Default number of recurrent passes (`1..=max_loops`).
    pub default_loops: usize,
    /// Maximum admitted recurrent passes (`1..=4`).
    pub max_loops: usize,
    /// Per-step residual embedding `[max_loops, hidden_size]` added before
    /// each recurrent pass.
    pub step_emb: Vec<f32>,
    /// Input-injection residual gate `[hidden_size]` applied on `step > 0`
    /// (`x += anchor_gate * x_entry`) to prevent representation collapse.
    pub anchor_gate: Vec<f32>,
}

/// Hard ceiling on recurrent reasoning passes admitted by `LoopConfig`.
pub const MAX_RECURRENT_LOOPS: usize = 4;

impl LoopConfig {
    fn check(&self, num_layers: usize, hidden: usize) -> Result<()> {
        if self.loop_start >= self.loop_end
            || self.loop_end > num_layers
            || self.max_loops == 0
            || self.max_loops > MAX_RECURRENT_LOOPS
            || self.default_loops == 0
            || self.default_loops > self.max_loops
        {
            return Err(EncoderError::Shape);
        }
        check_param(&self.step_emb, mul(self.max_loops, hidden)?)?;
        check_param(&self.anchor_gate, hidden)?;
        Ok(())
    }

    fn try_clone(&self) -> Result<LoopConfig> {
        Ok(LoopConfig {
            loop_start: self.loop_start,
            loop_end: self.loop_end,
            default_loops: self.default_loops,
            max_loops: self.max_loops,
            step_emb: copy_of(&self.step_emb)?,
            anchor_gate: copy_of(&self.anchor_gate)?,
        })
    }
}

/// An encoder: a checked configuration and its parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct EncoderModel {
    config: EncoderConfig,
    weights: EncoderWeights,
    inverse: Vec<Vec<f32>>,
    redeye: Option<RedeyeBaseNorms>,
    layer_tap_weights: Option<Vec<f32>>,
    loop_config: Option<LoopConfig>,
}

impl EncoderModel {
    /// An encoder, every parameter checked against the configuration.
    ///
    /// # Errors
    ///
    /// `Config` before anything else; `Shape` for a tensor of the wrong
    /// size or a wrong layer count, `NonfiniteWeight` for a NaN or infinite
    /// parameter, `Primitive` from the `RoPE` frequencies and
    /// `Config(RopeTheta)` for a frequency outside (0, 1], `Resource`.
    pub fn new(config: EncoderConfig, weights: EncoderWeights) -> Result<EncoderModel> {
        EncoderModel::build(config, weights, None)
    }

    /// A [`EncoderArch::RedeyeBaseV1`] encoder: [`EncoderModel::new`]'s
    /// checks, then `norms`' (every bias `hidden_size` long, every QK-Norm
    /// parameter `head_dim` long, one entry per layer), and an embedding
    /// norm and every layer's attention norm present: the architecture
    /// normalizes all of them.
    ///
    /// # Errors
    ///
    /// As [`EncoderModel::new`]; `Shape` for a configuration of another
    /// architecture, an absent embedding or attention norm, or a parameter of
    /// the wrong length.
    pub fn new_redeye_base(
        config: EncoderConfig,
        weights: EncoderWeights,
        norms: RedeyeBaseNorms,
    ) -> Result<EncoderModel> {
        EncoderModel::build(config, weights, Some(norms))
    }

    fn build(
        config: EncoderConfig,
        weights: EncoderWeights,
        redeye: Option<RedeyeBaseNorms>,
    ) -> Result<EncoderModel> {
        config.validate()?;
        // `RedeyeBaseV1` and its norms come together, and no other
        // architecture takes them.
        if (config.arch == EncoderArch::RedeyeBaseV1) != redeye.is_some() {
            return Err(EncoderError::Shape);
        }
        if let Some(norms) = &redeye {
            if weights.embedding_norm.is_none()
                || weights.layers.iter().any(|l| l.pre_attn_norm.is_none())
                || norms.layers.len() != config.num_layers
            {
                return Err(EncoderError::Shape);
            }
            check_param(&norms.embedding_norm_bias, config.hidden_size)?;
            check_param(&norms.final_norm_bias, config.hidden_size)?;
            for layer in &norms.layers {
                layer.check(config.hidden_size, config.head_dim)?;
            }
        }
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        check_param(&weights.embeddings, mul(config.vocab_size, h)?)?;
        if let Some(n) = &weights.embedding_norm {
            check_param(n, h)?;
        }
        if weights.layers.len() != config.num_layers {
            return Err(EncoderError::Shape);
        }
        for layer in &weights.layers {
            if let Some(n) = &layer.pre_attn_norm {
                check_param(n, h)?;
            }
            for p in [&layer.query, &layer.key, &layer.value, &layer.output] {
                p.check(h, h)?;
            }
            check_param(&layer.mlp_norm, h)?;
            layer.gate.check(inter, h)?;
            layer.up.check(inter, h)?;
            layer.down.check(h, inter)?;
        }
        check_param(&weights.final_norm, h)?;
        let mut inverse = Vec::new();
        inverse
            .try_reserve_exact(config.num_layers)
            .map_err(|_| EncoderError::Resource)?;
        for theta in &config.layer_rope_theta {
            let frequencies = inverse_frequencies(*theta, config.head_dim)?;
            if frequencies
                .iter()
                .any(|f| !f.is_finite() || *f <= 0.0 || *f > 1.0)
            {
                return Err(EncoderError::Config(ConfigFault::RopeTheta));
            }
            inverse.push(frequencies);
        }
        Ok(EncoderModel {
            config,
            weights,
            inverse,
            redeye,
            layer_tap_weights: None,
            loop_config: None,
        })
    }

    /// Attach validated multi-layer residual tap fusion weights (`[num_layers]`,
    /// finite, at least one non-zero). Exact `0.0` entries skip untouched layers;
    /// non-zero entries accumulate `fused += w[l] * x_l` in strict ascending
    /// layer order before `final_norm` (`0-ULP` deterministic).
    ///
    /// # Errors
    ///
    /// `Shape` if `weights.len() != num_layers` or every weight is zero,
    /// `NonfiniteWeight` if any weight is NaN or infinite.
    pub fn with_layer_tap_weights(mut self, weights: Vec<f32>) -> Result<EncoderModel> {
        check_param(&weights, self.config.num_layers)?;
        if weights.iter().all(|&w| w == 0.0) {
            return Err(EncoderError::Shape);
        }
        self.layer_tap_weights = Some(weights);
        Ok(self)
    }

    /// Attach validated adaptive recurrent-depth looping parameters
    /// (`Looped-Redeye`, `arXiv:2612.21644`).
    ///
    /// # Errors
    ///
    /// `Shape` on invalid loop bounds or tensor sizes, `NonfiniteWeight` if
    /// any embedding or gate parameter is NaN or infinite.
    pub fn with_loop_config(mut self, cfg: LoopConfig) -> Result<EncoderModel> {
        cfg.check(self.config.num_layers, self.config.hidden_size)?;
        self.loop_config = Some(cfg);
        Ok(self)
    }

    /// Optional multi-layer residual tap fusion weights (`[num_layers]`).
    #[must_use]
    pub fn layer_tap_weights(&self) -> Option<&[f32]> {
        self.layer_tap_weights.as_deref()
    }

    /// Optional adaptive recurrent-depth looping configuration.
    #[must_use]
    pub fn loop_config(&self) -> Option<&LoopConfig> {
        self.loop_config.as_ref()
    }

    /// Default number of recurrent passes (`1` for non-looped backbones).
    #[must_use]
    pub fn default_loops(&self) -> usize {
        self.loop_config.as_ref().map_or(1, |c| c.default_loops)
    }

    /// Maximum admitted recurrent passes (`1` for non-looped backbones).
    #[must_use]
    pub fn max_loops(&self) -> usize {
        self.loop_config.as_ref().map_or(1, |c| c.max_loops)
    }

    /// Its configuration.
    #[must_use]
    pub fn config(&self) -> &EncoderConfig {
        &self.config
    }

    /// Its parameters.
    #[must_use]
    pub fn weights(&self) -> &EncoderWeights {
        &self.weights
    }

    /// A `RedeyeBaseV1` encoder's norm biases and QK-Norms; none for the
    /// other architectures.
    #[must_use]
    pub fn redeye_norms(&self) -> Option<&RedeyeBaseNorms> {
        self.redeye.as_ref()
    }

    /// Whether every linear layer is Q8.
    #[must_use]
    pub fn is_q8(&self) -> bool {
        self.weights
            .layers
            .iter()
            .all(|l| l.linears().iter().all(|p| p.is_q8()))
    }

    /// The same encoder with every linear layer in Q8.
    ///
    /// # Errors
    ///
    /// As [`LinearLayer::to_q8`]; `Resource`.
    pub fn quantize_to_q8(&self) -> Result<EncoderModel> {
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(self.weights.layers.len())
            .map_err(|_| EncoderError::Resource)?;
        for layer in &self.weights.layers {
            layers.push(layer.to_q8()?);
        }
        let mut inverse = Vec::new();
        inverse
            .try_reserve_exact(self.inverse.len())
            .map_err(|_| EncoderError::Resource)?;
        for f in &self.inverse {
            inverse.push(copy_of(f)?);
        }
        Ok(EncoderModel {
            config: self.config.try_clone()?,
            weights: EncoderWeights {
                embeddings: copy_of(&self.weights.embeddings)?,
                embedding_norm: copy_option(self.weights.embedding_norm.as_ref())?,
                layers,
                final_norm: copy_of(&self.weights.final_norm)?,
            },
            inverse,
            redeye: self
                .redeye
                .as_ref()
                .map(RedeyeBaseNorms::try_clone)
                .transpose()?,
            layer_tap_weights: copy_option(self.layer_tap_weights.as_ref())?,
            loop_config: self
                .loop_config
                .as_ref()
                .map(LoopConfig::try_clone)
                .transpose()?,
        })
    }

    fn admit(&self, token_ids: &[u32]) -> Result<usize> {
        if token_ids.is_empty() {
            return Err(EncoderError::EmptySequence);
        }
        if token_ids.len() > self.config.max_seq_len {
            return Err(EncoderError::SequenceTooLong {
                len: token_ids.len(),
                limit: self.config.max_seq_len,
            });
        }
        for t in token_ids {
            if usize::try_from(*t).map_or(true, |i| i >= self.config.vocab_size) {
                return Err(EncoderError::TokenOutOfRange {
                    token: *t,
                    vocab: self.config.vocab_size,
                });
            }
        }
        Ok(token_ids.len())
    }

    /// The architecture's norm of `x` with weight `w`; `b` is the bias a
    /// `RedeyeBaseV1` norm adds (the other two take none, and are given
    /// none).
    fn norm(&self, x: &[f32], w: &[f32], b: Option<&[f32]>, out: &mut [f32]) -> Result<()> {
        match self.config.arch {
            EncoderArch::UltraBert => rms_norm(x, w, self.config.norm_eps, out),
            EncoderArch::ModernBert => layer_norm(x, Some(w), None, self.config.norm_eps, out),
            EncoderArch::RedeyeBaseV1 => layer_norm(x, Some(w), b, self.config.norm_eps, out),
        }
    }

    /// Normalize every row of `x` in place, by token rows over `lanes`
    /// (each row's operations are the serial pass's, whoever runs them).
    fn norm_rows<K: Q8Kernels + ?Sized, L: Lanes<K>>(
        &self,
        x: &mut [f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        k: &K,
        lanes: &L,
    ) -> Result<()> {
        let h = self.config.hidden_size;
        if lanes.width() == 1 || x.len() < MICRO_OP_INLINE_FLOATS {
            let mut out = zeros(h)?;
            for r in x.chunks_exact_mut(h) {
                self.norm(r, weight, bias, &mut out)?;
                r.copy_from_slice(&out);
            }
            return Ok(());
        }
        lanes.run(k, x, h, |_, _, run| {
            let mut out = zeros(h)?;
            for r in run.chunks_exact_mut(h) {
                self.norm(r, weight, bias, &mut out)?;
                r.copy_from_slice(&out);
            }
            Ok(())
        })
    }

    /// Layer `index`'s `RedeyeBaseV1` norms, if the architecture has them.
    fn layer_norms(&self, index: usize) -> Result<Option<&RedeyeBaseLayerNorms>> {
        match &self.redeye {
            None => Ok(None),
            Some(norms) => norms.layers.get(index).map(Some).ok_or(EncoderError::Shape),
        }
    }

    /// Every position's `RoPE` cosines and sines for each distinct
    /// frequency table, computed once per pass (by position rows over
    /// `lanes`) rather than once per layer: `cos(p * f)` and `sin(p * f)`
    /// for position `p` and frequency `f`, the same operations on the same
    /// values as the per-layer computation they replace, so the same bits.
    fn rotary_tables<K: Q8Kernels + ?Sized, L: Lanes<K>>(
        &self,
        seq: usize,
        k: &K,
        lanes: &L,
    ) -> Result<Rotary> {
        let mut tables: Vec<(usize, Vec<f32>, Vec<f32>)> = Vec::new();
        let mut of_layer = Vec::new();
        of_layer
            .try_reserve_exact(self.inverse.len())
            .map_err(|_| EncoderError::Resource)?;
        for inverse in &self.inverse {
            let known = tables
                .iter()
                .position(|(source, _, _)| self.inverse.get(*source).is_some_and(|f| f == inverse));
            let at = if let Some(at) = known {
                at
            } else {
                let half = inverse.len();
                let mut cos = zeros(mul(seq, half)?)?;
                let mut sin = zeros(mul(seq, half)?)?;
                let inline_rotary = lanes.width() == 1 || mul(seq, half)? < 65_536;
                for (table, use_cos) in [(&mut cos, true), (&mut sin, false)] {
                    if inline_rotary {
                        for (pos, out) in table.chunks_exact_mut(half.max(1)).enumerate() {
                            let p = ops::count(pos);
                            for (slot, f) in out.iter_mut().zip(inverse) {
                                let angle = p * f;
                                *slot = if use_cos {
                                    prim::cos(angle)
                                } else {
                                    prim::sin(angle)
                                }
                                .map_err(EncoderError::Primitive)?;
                            }
                        }
                    } else {
                        lanes.run(k, table, half.max(1), |_, first, run| {
                            for (offset, out) in run.chunks_exact_mut(half.max(1)).enumerate() {
                                let p = ops::count(
                                    first.checked_add(offset).ok_or(EncoderError::Bound)?,
                                );
                                for (slot, f) in out.iter_mut().zip(inverse) {
                                    let angle = p * f;
                                    *slot = if use_cos {
                                        prim::cos(angle)
                                    } else {
                                        prim::sin(angle)
                                    }
                                    .map_err(EncoderError::Primitive)?;
                                }
                            }
                            Ok(())
                        })?;
                    }
                }
                tables.try_reserve(1).map_err(|_| EncoderError::Resource)?;
                let source = of_layer.len();
                tables.push((source, cos, sin));
                tables.len().saturating_sub(1)
            };
            of_layer.push(at);
        }
        Ok(Rotary { tables, of_layer })
    }

    /// Every position's final states, `n` rows of `hidden_size`, after the
    /// final norm; Q8 sums through [`ScalarQ8`].
    ///
    /// # Errors
    ///
    /// `EmptySequence`, `SequenceTooLong` or `TokenOutOfRange` before any
    /// computation; `Nonfinite` for a NaN or infinite activation;
    /// `Primitive` or `Head` from a primitive; `Resource`.
    pub fn forward_states(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.forward_states_with_q8(token_ids, &ScalarQ8)
    }

    /// [`EncoderModel::forward_states`] with every Q8 layer's integer sums
    /// and attention's scores and weighted sums from `k`. The order is
    /// `Session::feed`'s: `k.enter()` first, then the sequence's admission,
    /// then the layers, each Q8 projection and each attention call entering
    /// `k` again ([`crate::quant_i8::q8_linear_with`],
    /// [`Q8Kernels::attn_scores_head`]). The other binary32 parts
    /// (embeddings, norms, the softmax, activations) are this crate's,
    /// whatever `k` is, and `k.enter()` guards their floating-point
    /// environment too. Every backend gives the attention products' bits
    /// exactly ([`crate::quant_i8`]), so `k` changes no bit of the result.
    ///
    /// # Errors
    ///
    /// `Kernel` from `k.enter()`, before anything else (an empty or
    /// over-long sequence included); then as
    /// [`EncoderModel::forward_states`]; a backend's own refusal.
    pub fn forward_states_with_q8<K: Q8Kernels + ?Sized>(
        &self,
        token_ids: &[u32],
        k: &K,
    ) -> Result<Vec<f32>> {
        self.forward_states_lanes(token_ids, k, &Inline)
    }

    /// [`EncoderModel::forward_states_with_q8`] with its independent
    /// outputs spread over `exec`'s workers ([`crate::exec`]): the Q8
    /// projections by token rows, attention by `(query, head)` blocks, the
    /// gated activation by token rows. Each output is computed by the
    /// serial pass's own sequence of operations, so the result is the
    /// serial pass's, bit for bit, for every thread count; every worker
    /// enters `k` first.
    ///
    /// # Errors
    ///
    /// As [`EncoderModel::forward_states_with_q8`]; `Resource` when a
    /// worker cannot run.
    pub fn forward_states_with_exec<K: Q8Kernels + Sync + ?Sized, E: Executor + ?Sized>(
        &self,
        token_ids: &[u32],
        k: &K,
        exec: &E,
    ) -> Result<Vec<f32>> {
        self.forward_states_lanes(token_ids, k, &Spread(exec))
    }

    /// [`EncoderModel::forward_states_with_exec`] with an isolated low-rank
    /// `LoRA` adapter applied on top of the frozen backbone projections (used
    /// exclusively by `redeye decide` when a kit provides a pinned
    /// `decide_lora.safetensors` sidecar). Base `scan`, `xray`, and `mcp-proxy`
    /// paths never pass a `LoRA` adapter, guaranteeing 0-ULP isolation.
    ///
    /// # Errors
    ///
    /// `Shape` when `lora` does not match this encoder's layer count or
    /// dimensions; then as [`EncoderModel::forward_states_with_exec`].
    /// [`EncoderModel::forward_states_with_exec`] running an explicit
    /// recurrent-depth count `loops` (`1..=self.max_loops()`).
    ///
    /// # Errors
    ///
    /// `Bound` if `loops == 0` or `loops > self.max_loops()`; then as
    /// [`EncoderModel::forward_states_with_exec`].
    pub fn forward_states_with_loops_exec<K: Q8Kernels + Sync + ?Sized, E: Executor + ?Sized>(
        &self,
        token_ids: &[u32],
        loops: usize,
        k: &K,
        exec: &E,
    ) -> Result<Vec<f32>> {
        self.forward_states_lanes_opt(token_ids, None, None, Some(loops), k, &Spread(exec))
    }

    /// [`EncoderModel::forward_states_with_loops_exec`] running inline on the
    /// caller thread.
    ///
    /// # Errors
    ///
    /// As [`EncoderModel::forward_states_with_loops_exec`].
    pub fn forward_states_with_loops_q8<K: Q8Kernels + ?Sized>(
        &self,
        token_ids: &[u32],
        loops: usize,
        k: &K,
    ) -> Result<Vec<f32>> {
        self.forward_states_lanes_opt(token_ids, None, None, Some(loops), k, &Inline)
    }

    /// [`EncoderModel::forward_states_with_exec`] with an isolated low-rank
    /// `LoRA` adapter applied on top of the frozen backbone projections (used
    /// exclusively by `redeye decide` when a kit provides a pinned
    /// `decide_lora.safetensors` sidecar). Base `scan`, `xray`, and `mcp-proxy`
    /// paths never pass a `LoRA` adapter, guaranteeing 0-ULP isolation.
    ///
    /// # Errors
    ///
    /// `Shape` when `lora` does not match this encoder's layer count or
    /// dimensions; then as [`EncoderModel::forward_states_with_exec`].
    pub fn forward_states_with_lora_exec<K: Q8Kernels + Sync + ?Sized, E: Executor + ?Sized>(
        &self,
        token_ids: &[u32],
        lora: &crate::decide_lora::EncoderLora,
        k: &K,
        exec: &E,
    ) -> Result<Vec<f32>> {
        self.forward_states_lanes_opt(token_ids, Some(lora), None, None, k, &Spread(exec))
    }

    /// [`EncoderModel::forward_states_with_lora_exec`] running inline on the
    /// caller thread.
    ///
    /// # Errors
    ///
    /// As [`EncoderModel::forward_states_with_lora_exec`].
    pub fn forward_states_with_lora_q8<K: Q8Kernels + ?Sized>(
        &self,
        token_ids: &[u32],
        lora: &crate::decide_lora::EncoderLora,
        k: &K,
    ) -> Result<Vec<f32>> {
        self.forward_states_lanes_opt(token_ids, Some(lora), None, None, k, &Inline)
    }

    /// Run ONE block-sparse `state_sees_no_questions` shared-state pass over
    /// `[S | Q_0 | ... | Q_{M-1}]` with an isolated `LoRA` adapter and `RoPE`
    /// position restart per question.
    ///
    /// Guarantees exact 0-ULP non-interference across questions, question
    /// ordering, and thread counts while never modifying base `scan`/`xray`
    /// paths.
    ///
    /// # Errors
    ///
    /// `Shape` / `Bound` / `EmptySequence` / `TokenOutOfRange` on invalid
    /// layout, adapter, or tokens; then as [`EncoderModel::forward_states_with_exec`].
    pub fn forward_states_with_lora_layout_exec<
        K: Q8Kernels + Sync + ?Sized,
        E: Executor + ?Sized,
    >(
        &self,
        token_ids: &[u32],
        lora: &crate::decide_lora::EncoderLora,
        layout: &crate::decide_lora::SharedStateLayout,
        k: &K,
        exec: &E,
    ) -> Result<Vec<f32>> {
        self.forward_states_lanes_opt(token_ids, Some(lora), Some(layout), None, k, &Spread(exec))
    }

    /// [`EncoderModel::forward_states_with_lora_layout_exec`] running inline on
    /// the caller thread.
    ///
    /// # Errors
    ///
    /// As [`EncoderModel::forward_states_with_lora_layout_exec`].
    pub fn forward_states_with_lora_layout_q8<K: Q8Kernels + ?Sized>(
        &self,
        token_ids: &[u32],
        lora: &crate::decide_lora::EncoderLora,
        layout: &crate::decide_lora::SharedStateLayout,
        k: &K,
    ) -> Result<Vec<f32>> {
        self.forward_states_lanes_opt(token_ids, Some(lora), Some(layout), None, k, &Inline)
    }

    pub(crate) fn forward_states_lanes<K: Q8Kernels + ?Sized, L: Lanes<K>>(
        &self,
        token_ids: &[u32],
        k: &K,
        lanes: &L,
    ) -> Result<Vec<f32>> {
        self.forward_states_lanes_opt(token_ids, None, None, None, k, lanes)
    }

    fn admit_layout(
        &self,
        token_ids: &[u32],
        layout: &crate::decide_lora::SharedStateLayout,
    ) -> Result<(usize, usize)> {
        if token_ids.is_empty() {
            return Err(EncoderError::EmptySequence);
        }
        let max_pos = layout.validate(token_ids.len(), self.config.max_seq_len)?;
        for t in token_ids {
            if usize::try_from(*t).map_or(true, |i| i >= self.config.vocab_size) {
                return Err(EncoderError::TokenOutOfRange {
                    token: *t,
                    vocab: self.config.vocab_size,
                });
            }
        }
        Ok((token_ids.len(), max_pos))
    }

    /// Accumulate layer `l`'s hidden state into `fused` when `layer_tap_weights[l]`
    /// is non-zero (strict binary32 multiply-then-add, `0-ULP` deterministic).
    ///
    /// Seeds `fused` lazily from the first non-zero tap (`w * v`) rather than
    /// adding onto `+0.0`, preserving IEEE-754 signed zeros (`-0.0`) bit-for-bit
    /// for one-hot final-layer tap weights (`[0, ..., 0, 1.0]`).
    fn accumulate_tap(&self, l: usize, x: &[f32], fused: &mut Option<Vec<f32>>) -> Result<()> {
        let Some(weights) = &self.layer_tap_weights else {
            return Ok(());
        };
        let w = *weights.get(l).ok_or(EncoderError::Shape)?;
        if w != 0.0 {
            if let Some(dst) = fused.as_mut() {
                for (acc, &v) in dst.iter_mut().zip(x) {
                    *acc += w * v;
                }
            } else {
                let mut seeded = Vec::new();
                seeded
                    .try_reserve_exact(x.len())
                    .map_err(|_| EncoderError::Resource)?;
                for &v in x {
                    seeded.push(w * v);
                }
                *fused = Some(seeded);
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "runs one transformer layer (attention + mlp) and optional residual tap accumulation"
    )]
    fn run_layer<K: Q8Kernels + ?Sized, L: Lanes<K>>(
        &self,
        l: usize,
        lora: Option<&crate::decide_lora::EncoderLora>,
        layout: Option<&crate::decide_lora::SharedStateLayout>,
        pos_ids: Option<&[usize]>,
        x: &mut [f32],
        seq: usize,
        rotary: &Rotary,
        record_tap: bool,
        fused: &mut Option<Vec<f32>>,
        k: &K,
        lanes: &L,
    ) -> Result<()> {
        let layer = self.weights.layers.get(l).ok_or(EncoderError::Shape)?;
        let layer_lora = match lora {
            Some(adapter) => Some((
                adapter.layers.get(l).ok_or(EncoderError::Shape)?,
                adapter.scale,
            )),
            None => None,
        };
        self.attention(
            l, layer, layer_lora, layout, pos_ids, x, seq, rotary, k, lanes,
        )?;
        self.mlp(l, layer, layer_lora, x, k, lanes)?;
        if record_tap {
            self.accumulate_tap(l, x, fused)?;
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_lines,
        reason = "orchestrates embedding, optional looped recurrent block, optional multi-layer tap fusion, and final norm"
    )]
    fn forward_states_lanes_opt<K: Q8Kernels + ?Sized, L: Lanes<K>>(
        &self,
        token_ids: &[u32],
        lora: Option<&crate::decide_lora::EncoderLora>,
        layout: Option<&crate::decide_lora::SharedStateLayout>,
        loops_override: Option<usize>,
        k: &K,
        lanes: &L,
    ) -> Result<Vec<f32>> {
        k.enter()?;
        if let Some(adapter) = lora {
            adapter.check_for_config(&self.config)?;
        }
        let max_loops = self.max_loops();
        let active_loops = loops_override.unwrap_or_else(|| self.default_loops());
        if active_loops == 0 || active_loops > max_loops {
            return Err(EncoderError::Bound);
        }
        let (seq, rotary_len, pos_ids) = if let Some(lay) = layout {
            let (s, max_pos) = self.admit_layout(token_ids, lay)?;
            let pids = lay.position_ids(s)?;
            (s, max_pos, Some(pids))
        } else {
            let s = self.admit(token_ids)?;
            (s, s, None)
        };
        let h = self.config.hidden_size;
        let mut x = zeros(mul(seq, h)?)?;
        for (dst, t) in x.chunks_exact_mut(h).zip(token_ids) {
            let id = usize::try_from(*t).map_err(|_| EncoderError::Bound)?;
            dst.copy_from_slice(row(&self.weights.embeddings, id, h)?);
        }
        if let Some(n) = &self.weights.embedding_norm {
            let bias = self
                .redeye
                .as_ref()
                .map(|r| r.embedding_norm_bias.as_slice());
            self.norm_rows(&mut x, n, bias, k, lanes)?;
        }
        let rotary = self.rotary_tables(rotary_len, k, lanes)?;
        let mut fused: Option<Vec<f32>> = None;
        if let Some(lc) = &self.loop_config {
            for l in 0..lc.loop_start {
                self.run_layer(
                    l,
                    lora,
                    layout,
                    pos_ids.as_deref(),
                    &mut x,
                    seq,
                    &rotary,
                    true,
                    &mut fused,
                    k,
                    lanes,
                )?;
            }
            let x_entry = copy_of(&x)?;
            for step in 0..active_loops {
                let emb = row(&lc.step_emb, step, h)?;
                for tok in x.chunks_exact_mut(h) {
                    for (v, &e) in tok.iter_mut().zip(emb) {
                        *v += e;
                    }
                }
                if step > 0 {
                    for (tok, entry) in x.chunks_exact_mut(h).zip(x_entry.chunks_exact(h)) {
                        for ((v, &e), &g) in tok.iter_mut().zip(entry).zip(&lc.anchor_gate) {
                            *v += g * e;
                        }
                    }
                }
                let is_final_pass = step.saturating_add(1) == active_loops;
                for l in lc.loop_start..lc.loop_end {
                    self.run_layer(
                        l,
                        lora,
                        layout,
                        pos_ids.as_deref(),
                        &mut x,
                        seq,
                        &rotary,
                        is_final_pass,
                        &mut fused,
                        k,
                        lanes,
                    )?;
                }
            }
            for l in lc.loop_end..self.weights.layers.len() {
                self.run_layer(
                    l,
                    lora,
                    layout,
                    pos_ids.as_deref(),
                    &mut x,
                    seq,
                    &rotary,
                    true,
                    &mut fused,
                    k,
                    lanes,
                )?;
            }
        } else {
            for l in 0..self.weights.layers.len() {
                self.run_layer(
                    l,
                    lora,
                    layout,
                    pos_ids.as_deref(),
                    &mut x,
                    seq,
                    &rotary,
                    true,
                    &mut fused,
                    k,
                    lanes,
                )?;
            }
        }
        if let Some(acc) = fused {
            x = acc;
        }
        let bias = self.redeye.as_ref().map(|r| r.final_norm_bias.as_slice());
        self.norm_rows(&mut x, &self.weights.final_norm, bias, k, lanes)?;
        finite(&x)?;
        Ok(x)
    }

    /// The pooled vector of final states `states` over their `len`
    /// positions: [`EncoderModel::forward_hidden`]'s mean, checked finite.
    ///
    /// # Errors
    ///
    /// `Head` from the mean, `Nonfinite`.
    pub fn pool_states(&self, states: &[f32], len: usize) -> Result<Vec<f32>> {
        let pooled = head_primitives::mean_span(states, self.config.hidden_size, 0..len)
            .map_err(EncoderError::Head)?;
        finite(&pooled)?;
        Ok(pooled)
    }

    /// The pooled vector: the mean of [`EncoderModel::forward_states`]
    /// over every position.
    ///
    /// # Errors
    ///
    /// As [`EncoderModel::forward_states`].
    pub fn forward_hidden(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.forward_hidden_with_q8(token_ids, &ScalarQ8)
    }

    /// [`EncoderModel::forward_hidden`] with every Q8 layer's integer sums
    /// from `k`.
    ///
    /// # Errors
    ///
    /// As [`EncoderModel::forward_states_with_q8`] (`Kernel` first).
    pub fn forward_hidden_with_q8<K: Q8Kernels + ?Sized>(
        &self,
        token_ids: &[u32],
        k: &K,
    ) -> Result<Vec<f32>> {
        let states = self.forward_states_with_q8(token_ids, k)?;
        self.pool_states(&states, token_ids.len())
    }

    /// The layer's queries, keys and values for every position, the
    /// queries and keys rotated at their positions.
    #[allow(
        clippy::too_many_arguments,
        reason = "the layer, its inputs, the pass's rotary tables and the executor"
    )]
    fn add_lora_from_mid<K: Q8Kernels + ?Sized, L: Lanes<K>>(
        mid: &[f32],
        seq: usize,
        b: &LinearLayer,
        scale: f32,
        out: &mut [f32],
        k: &K,
        lanes: &L,
    ) -> Result<()> {
        let mut delta = zeros(out.len())?;
        b.forward_batch_lanes(k, mid, seq, &mut delta, lanes)?;
        for (y, d) in out.iter_mut().zip(&delta) {
            *y += *d * scale;
        }
        finite(out)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the layer, optional LoRA adapter, its inputs, rotary tables and executor"
    )]
    fn project<K: Q8Kernels + ?Sized, L: Lanes<K>>(
        &self,
        index: usize,
        layer: &EncoderLayer,
        layer_lora: Option<(&crate::decide_lora::EncoderLayerLora, f32)>,
        pos_ids: Option<&[usize]>,
        normed: &[f32],
        seq: usize,
        rotary: &Rotary,
        k: &K,
        lanes: &L,
    ) -> Result<[Vec<f32>; 3]> {
        let width = self.config.hidden_size;
        let head_dim = self.config.head_dim;
        let cells = mul(seq, width)?;
        let mut queries = zeros(cells)?;
        let mut keys = zeros(cells)?;
        let mut values = zeros(cells)?;
        if layer.query.is_q8() && layer.key.is_q8() && layer.value.is_q8() {
            k.enter()?;
            let (xq, scales) = quantize_batch_rows(normed, seq, width)?;
            let batch = PrequantBatch {
                xq: &xq,
                scales: &scales,
                seq,
            };
            layer
                .query
                .forward_batch_prequant_lanes(k, &batch, normed, &mut queries, lanes)?;
            layer
                .key
                .forward_batch_prequant_lanes(k, &batch, normed, &mut keys, lanes)?;
            layer
                .value
                .forward_batch_prequant_lanes(k, &batch, normed, &mut values, lanes)?;
            if let Some((ll, scale)) = layer_lora {
                let mut mid = zeros(mul(seq, ll.qkv_a.rows())?)?;
                ll.qkv_a
                    .forward_batch_prequant_lanes(k, &batch, normed, &mut mid, lanes)?;
                Self::add_lora_from_mid(&mid, seq, &ll.query_b, scale, &mut queries, k, lanes)?;
                Self::add_lora_from_mid(&mid, seq, &ll.key_b, scale, &mut keys, k, lanes)?;
                Self::add_lora_from_mid(&mid, seq, &ll.value_b, scale, &mut values, k, lanes)?;
            }
        } else {
            layer
                .query
                .forward_batch_lanes(k, normed, seq, &mut queries, lanes)?;
            layer
                .key
                .forward_batch_lanes(k, normed, seq, &mut keys, lanes)?;
            layer
                .value
                .forward_batch_lanes(k, normed, seq, &mut values, lanes)?;
            if let Some((ll, scale)) = layer_lora {
                let mut mid = zeros(mul(seq, ll.qkv_a.rows())?)?;
                ll.qkv_a
                    .forward_batch_lanes(k, normed, seq, &mut mid, lanes)?;
                Self::add_lora_from_mid(&mid, seq, &ll.query_b, scale, &mut queries, k, lanes)?;
                Self::add_lora_from_mid(&mid, seq, &ll.key_b, scale, &mut keys, k, lanes)?;
                Self::add_lora_from_mid(&mid, seq, &ll.value_b, scale, &mut values, k, lanes)?;
            }
        }
        let (cos, sin) = rotary.of(index)?;
        let half = self.inverse.get(index).ok_or(EncoderError::Shape)?.len();
        // `RedeyeBaseV1`'s QK-Norm: each head's query (and key) normalized
        // over `head_dim` by the layer's per-head affine `LayerNorm`, then
        // rotated; the other architectures rotate the projection as it is.
        let qk = self.layer_norms(index)?;
        let eps = self.config.norm_eps;
        let inline_qk = lanes.width() == 1 || cells < MICRO_OP_INLINE_FLOATS;
        for (rotated, is_query) in [(&mut queries, true), (&mut keys, false)] {
            let affine = qk.map(|n| {
                if is_query {
                    (n.q_norm_weight.as_slice(), n.q_norm_bias.as_slice())
                } else {
                    (n.k_norm_weight.as_slice(), n.k_norm_bias.as_slice())
                }
            });
            if inline_qk {
                Self::apply_qk_norm_rope(
                    rotated, 0, width, head_dim, affine, eps, pos_ids, cos, sin, half,
                )?;
            } else {
                lanes.run(k, rotated, width, |_, first, run| {
                    Self::apply_qk_norm_rope(
                        run, first, width, head_dim, affine, eps, pos_ids, cos, sin, half,
                    )
                })?;
            }
        }
        Ok([queries, keys, values])
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "per-head QK-Norm and RoPE over a contiguous token run"
    )]
    fn apply_qk_norm_rope(
        run: &mut [f32],
        first_tok: usize,
        width: usize,
        head_dim: usize,
        affine: Option<(&[f32], &[f32])>,
        eps: f32,
        pos_ids: Option<&[usize]>,
        cos: &[f32],
        sin: &[f32],
        half: usize,
    ) -> Result<()> {
        let mut normed = match affine {
            Some(_) => zeros(head_dim)?,
            None => Vec::new(),
        };
        for (offset, position) in run.chunks_exact_mut(width).enumerate() {
            let i = first_tok.checked_add(offset).ok_or(EncoderError::Bound)?;
            let rope_pos = match pos_ids {
                Some(pids) => *pids.get(i).ok_or(EncoderError::Shape)?,
                None => i,
            };
            let c = row(cos, rope_pos, half)?;
            let s = row(sin, rope_pos, half)?;
            for head in position.chunks_exact_mut(head_dim) {
                if let Some((w, b)) = affine {
                    layer_norm(head, Some(w), Some(b), eps, &mut normed)?;
                    head.copy_from_slice(&normed);
                }
                ops::rope(head, c, s);
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "single-(token, head) attention kernel shared by fused and standard paths"
    )]
    fn attend_one_head<K: Q8Kernels + ?Sized>(
        k: &K,
        i: usize,
        seq: usize,
        radius: Option<usize>,
        layout: Option<&crate::decide_lora::SharedStateLayout>,
        query_head: &[f32],
        keys_head: &[f32],
        values_head: &[f32],
        values_stride: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) -> Result<()> {
        if let Some(lay) = layout {
            if i < lay.state_len {
                let (first_key, past) = attended(i, lay.state_len, radius)?;
                let span = past.checked_sub(first_key).ok_or(EncoderError::Shape)?;
                let window = scores.get_mut(..span).ok_or(EncoderError::Shape)?;
                k.attn_scores_head(query_head, keys_head, seq, first_key, scale, window)?;
                k.softmax_slice(window)?;
                k.attn_weighted_sum_head(window, values_head, values_stride, first_key, out)?;
            } else {
                let (seg_start, seg_end) = lay.question_segment(i).ok_or(EncoderError::Shape)?;
                let q_len = seg_end.checked_sub(seg_start).ok_or(EncoderError::Shape)?;
                let local_len = lay
                    .state_len
                    .checked_add(q_len)
                    .ok_or(EncoderError::Bound)?;
                let pos_i = lay
                    .state_len
                    .checked_add(i.checked_sub(seg_start).ok_or(EncoderError::Shape)?)
                    .ok_or(EncoderError::Bound)?;
                let (w_first, w_past) = attended(pos_i, local_len, radius)?;
                let s_first = w_first.min(lay.state_len);
                let s_past = w_past.min(lay.state_len);
                let len1 = s_past.checked_sub(s_first).ok_or(EncoderError::Shape)?;
                let q_rel_first = w_first.saturating_sub(lay.state_len);
                let q_rel_past = w_past.saturating_sub(lay.state_len);
                let q_first = seg_start
                    .checked_add(q_rel_first)
                    .ok_or(EncoderError::Bound)?;
                let len2 = q_rel_past
                    .checked_sub(q_rel_first)
                    .ok_or(EncoderError::Shape)?;
                let span = len1.checked_add(len2).ok_or(EncoderError::Bound)?;
                let window = scores.get_mut(..span).ok_or(EncoderError::Shape)?;
                let (s_scores, q_scores) = window.split_at_mut(len1);
                if len1 > 0 {
                    k.attn_scores_head(query_head, keys_head, seq, s_first, scale, s_scores)?;
                }
                if len2 > 0 {
                    k.attn_scores_head(query_head, keys_head, seq, q_first, scale, q_scores)?;
                }
                k.softmax_slice(window)?;
                let (s_weights, q_weights) = window.split_at(len1);
                if len1 > 0 {
                    k.attn_weighted_sum_head(s_weights, values_head, values_stride, s_first, out)?;
                    if len2 > 0 {
                        k.attn_weighted_sum_head_add(
                            q_weights,
                            values_head,
                            values_stride,
                            q_first,
                            out,
                        )?;
                    }
                } else {
                    k.attn_weighted_sum_head(q_weights, values_head, values_stride, q_first, out)?;
                }
            }
        } else {
            let (first_key, past) = attended(i, seq, radius)?;
            let span = past.checked_sub(first_key).ok_or(EncoderError::Shape)?;
            let window = scores.get_mut(..span).ok_or(EncoderError::Shape)?;
            k.attn_scores_head(query_head, keys_head, seq, first_key, scale, window)?;
            k.softmax_slice(window)?;
            k.attn_weighted_sum_head(window, values_head, values_stride, first_key, out)?;
        }
        Ok(())
    }

    /// Fused token-parallel attention sub-layer (`2` executor barriers total
    /// instead of `8`):
    ///
    /// 1. `attn_norm + quant + Q/K/V + QK-Norm + RoPE` into contiguous `[seq, 3 * width]`.
    /// 2. `Attn + Wo + residual add` directly into `x`.
    ///
    /// Every arithmetic operation executes in the exact serial sequence (`0-ULP`).
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "fused 2-barrier attention sub-layer eliminating 6 scoped-thread spawns per layer"
    )]
    fn attention_fused_tokens<K: Q8Kernels + ?Sized, L: Lanes<K>>(
        &self,
        index: usize,
        layer: &EncoderLayer,
        layout: Option<&crate::decide_lora::SharedStateLayout>,
        pos_ids: Option<&[usize]>,
        x: &mut [f32],
        seq: usize,
        rotary: &Rotary,
        k: &K,
        lanes: &L,
    ) -> Result<()> {
        let width = self.config.hidden_size;
        let head_dim = self.config.head_dim;
        let stride3 = mul(3, width)?;
        let mut qkv = zeros(mul(seq, stride3)?)?;
        let x_ro: &[f32] = x;
        let pre_norm = layer.pre_attn_norm.as_deref();
        let attn_bias = self
            .layer_norms(index)?
            .map(|n| n.attn_norm_bias.as_slice());
        let qk = self.layer_norms(index)?;
        let q_aff = qk.map(|n| (n.q_norm_weight.as_slice(), n.q_norm_bias.as_slice()));
        let k_aff = qk.map(|n| (n.k_norm_weight.as_slice(), n.k_norm_bias.as_slice()));
        let eps = self.config.norm_eps;
        let (cos, sin) = rotary.of(index)?;
        let half = self.inverse.get(index).ok_or(EncoderError::Shape)?.len();
        let all_q8 = layer.query.is_q8() && layer.key.is_q8() && layer.value.is_q8();

        lanes.run(k, &mut qkv, stride3, |k, first_tok, qkv_run| {
            k.enter()?;
            let tokens = qkv_run
                .len()
                .checked_div(stride3)
                .ok_or(EncoderError::Shape)?;
            let tok_cells = mul(tokens, width)?;
            let x_start = mul(first_tok, width)?;
            let x_end = x_start.checked_add(tok_cells).ok_or(EncoderError::Bound)?;
            let x_slice = x_ro.get(x_start..x_end).ok_or(EncoderError::Shape)?;
            let mut normed = zeros(tok_cells)?;
            if let Some(nw) = pre_norm {
                for (dst, src) in normed
                    .chunks_exact_mut(width)
                    .zip(x_slice.chunks_exact(width))
                {
                    self.norm(src, nw, attn_bias, dst)?;
                }
            } else {
                normed.copy_from_slice(x_slice);
            }
            let mut q_buf = zeros(tok_cells)?;
            let mut k_buf = zeros(tok_cells)?;
            let mut v_buf = zeros(tok_cells)?;
            if all_q8 {
                let (xq, scales) = quantize_batch_rows(&normed, tokens, width)?;
                let batch = PrequantBatch {
                    xq: &xq,
                    scales: &scales,
                    seq: tokens,
                };
                layer
                    .query
                    .forward_batch_prequant_lanes(k, &batch, &normed, &mut q_buf, &Inline)?;
                layer
                    .key
                    .forward_batch_prequant_lanes(k, &batch, &normed, &mut k_buf, &Inline)?;
                layer
                    .value
                    .forward_batch_prequant_lanes(k, &batch, &normed, &mut v_buf, &Inline)?;
            } else {
                layer
                    .query
                    .forward_batch_lanes(k, &normed, tokens, &mut q_buf, &Inline)?;
                layer
                    .key
                    .forward_batch_lanes(k, &normed, tokens, &mut k_buf, &Inline)?;
                layer
                    .value
                    .forward_batch_lanes(k, &normed, tokens, &mut v_buf, &Inline)?;
            }
            Self::apply_qk_norm_rope(
                &mut q_buf, first_tok, width, head_dim, q_aff, eps, pos_ids, cos, sin, half,
            )?;
            Self::apply_qk_norm_rope(
                &mut k_buf, first_tok, width, head_dim, k_aff, eps, pos_ids, cos, sin, half,
            )?;
            let w2 = mul(2, width)?;
            for (((dst, qr), kr), vr) in qkv_run
                .chunks_exact_mut(stride3)
                .zip(q_buf.chunks_exact(width))
                .zip(k_buf.chunks_exact(width))
                .zip(v_buf.chunks_exact(width))
            {
                dst.get_mut(..width)
                    .ok_or(EncoderError::Shape)?
                    .copy_from_slice(qr);
                dst.get_mut(width..w2)
                    .ok_or(EncoderError::Shape)?
                    .copy_from_slice(kr);
                dst.get_mut(w2..stride3)
                    .ok_or(EncoderError::Shape)?
                    .copy_from_slice(vr);
            }
            Ok(())
        })?;

        let keys_t = transpose_strided(&qkv, seq, width, stride3, width)?;
        let head_block = mul(head_dim, seq)?;
        let scale = 1.0 / prim::sqrt(ops::count(head_dim));
        let radius = *self
            .config
            .layer_window_radii
            .get(index)
            .ok_or(EncoderError::Shape)?;
        let v_base = mul(2, width)?;
        let qkv_ro = qkv.as_slice();

        lanes.run(k, x, width, |k, first_tok, x_run| {
            k.enter()?;
            let tokens = x_run.len().checked_div(width).ok_or(EncoderError::Shape)?;
            let tok_cells = mul(tokens, width)?;
            let mut mixed = zeros(tok_cells)?;
            let mut scores = zeros(seq)?;
            for (dt, tok_out) in mixed.chunks_exact_mut(width).enumerate() {
                let i = first_tok.checked_add(dt).ok_or(EncoderError::Bound)?;
                let q_row = row(qkv_ro, i, stride3)?
                    .get(..width)
                    .ok_or(EncoderError::Shape)?;
                for (head, out) in tok_out.chunks_exact_mut(head_dim).enumerate() {
                    let query_head = row(q_row, head, head_dim)?;
                    let keys_head = row(&keys_t, head, head_block)?;
                    let v_off = v_base
                        .checked_add(mul(head, head_dim)?)
                        .ok_or(EncoderError::Bound)?;
                    let values_head = qkv_ro.get(v_off..).ok_or(EncoderError::Shape)?;
                    Self::attend_one_head(
                        k,
                        i,
                        seq,
                        radius,
                        layout,
                        query_head,
                        keys_head,
                        values_head,
                        stride3,
                        scale,
                        &mut scores,
                        out,
                    )?;
                }
            }
            let mut projected = zeros(tok_cells)?;
            layer
                .output
                .forward_batch_lanes(k, &mixed, tokens, &mut projected, &Inline)?;
            for (stream, add) in x_run.iter_mut().zip(&projected) {
                *stream += add;
            }
            Ok(())
        })
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "the layer, optional LoRA/shared-state layout, rotary tables and executor"
    )]
    fn attention<K: Q8Kernels + ?Sized, L: Lanes<K>>(
        &self,
        index: usize,
        layer: &EncoderLayer,
        layer_lora: Option<(&crate::decide_lora::EncoderLayerLora, f32)>,
        layout: Option<&crate::decide_lora::SharedStateLayout>,
        pos_ids: Option<&[usize]>,
        x: &mut [f32],
        seq: usize,
        rotary: &Rotary,
        k: &K,
        lanes: &L,
    ) -> Result<()> {
        let width = self.config.hidden_size;
        let head_dim = self.config.head_dim;
        let heads = self.config.num_heads;
        let weight_bytes = mul(width, width)?;
        if lanes.width() > 1
            && seq >= 2
            && layer_lora.is_none()
            && (seq >= lanes.width().saturating_mul(6) || weight_bytes < FUSED_WEIGHT_BYTES_SMALL)
        {
            return self
                .attention_fused_tokens(index, layer, layout, pos_ids, x, seq, rotary, k, lanes);
        }
        let mut normed = copy_of(x)?;
        if let Some(norm) = &layer.pre_attn_norm {
            let bias = self
                .layer_norms(index)?
                .map(|n| n.attn_norm_bias.as_slice());
            self.norm_rows(&mut normed, norm, bias, k, lanes)?;
        }
        let [queries, keys, values] = self.project(
            index, layer, layer_lora, pos_ids, &normed, seq, rotary, k, lanes,
        )?;
        // Every head's keys transposed once per layer (coordinate `d` of key
        // `j` at `d * seq + j` within the head's block), so that a score's
        // lanes read adjacent keys; the values are read as stored.
        let keys_t = transpose(&keys, seq, width)?;
        let head_block = mul(head_dim, seq)?;
        let scale = 1.0 / prim::sqrt(ops::count(head_dim));
        let radius = *self
            .config
            .layer_window_radii
            .get(index)
            .ok_or(EncoderError::Shape)?;
        let mut mixed_all = zeros(mul(seq, width)?)?;
        let mut projected_all = zeros(mul(seq, width)?)?;
        // One output block per `(query, head)`, `head_dim` wide, in the
        // order `mixed_all` stores them; each worker keeps its own scores.
        let inline_attn = lanes.width() == 1 || mul(seq, heads)? < 32;
        if inline_attn {
            let mut scores = zeros(seq)?;
            for (unit, out) in mixed_all.chunks_exact_mut(head_dim).enumerate() {
                let i = unit.checked_div(heads).ok_or(EncoderError::Shape)?;
                let head = unit.checked_rem(heads).ok_or(EncoderError::Shape)?;
                let query = row(&queries, i, width)?;
                let query_head = row(query, head, head_dim)?;
                let keys_head = row(&keys_t, head, head_block)?;
                let values_head = values
                    .get(mul(head, head_dim)?..)
                    .ok_or(EncoderError::Shape)?;
                Self::attend_one_head(
                    k,
                    i,
                    seq,
                    radius,
                    layout,
                    query_head,
                    keys_head,
                    values_head,
                    width,
                    scale,
                    &mut scores,
                    out,
                )?;
            }
        } else {
            lanes.run(k, &mut mixed_all, head_dim, |k, first, run| {
                k.enter()?;
                let mut scores = zeros(seq)?;
                for (offset, out) in run.chunks_exact_mut(head_dim).enumerate() {
                    let unit = first.checked_add(offset).ok_or(EncoderError::Bound)?;
                    let i = unit.checked_div(heads).ok_or(EncoderError::Shape)?;
                    let head = unit.checked_rem(heads).ok_or(EncoderError::Shape)?;
                    let query = row(&queries, i, width)?;
                    let query_head = row(query, head, head_dim)?;
                    let keys_head = row(&keys_t, head, head_block)?;
                    let values_head = values
                        .get(mul(head, head_dim)?..)
                        .ok_or(EncoderError::Shape)?;
                    Self::attend_one_head(
                        k,
                        i,
                        seq,
                        radius,
                        layout,
                        query_head,
                        keys_head,
                        values_head,
                        width,
                        scale,
                        &mut scores,
                        out,
                    )?;
                }
                Ok(())
            })?;
        }
        layer
            .output
            .forward_batch_lanes(k, &mixed_all, seq, &mut projected_all, lanes)?;
        if let Some((ll, scale)) = layer_lora {
            let mut mid = zeros(mul(seq, ll.output_a.rows())?)?;
            ll.output_a
                .forward_batch_lanes(k, &mixed_all, seq, &mut mid, lanes)?;
            Self::add_lora_from_mid(&mid, seq, &ll.output_b, scale, &mut projected_all, k, lanes)?;
        }
        for (stream, add) in x.iter_mut().zip(&projected_all) {
            *stream += add;
        }
        Ok(())
    }

    /// Fused single-barrier FFN sub-layer (`mlp_norm + quant + gate + up +
    /// GeGLU/SwiGLU + down + residual add`) per token slice: keeps all
    /// intermediate buffers L2-resident and eliminates 4 scoped-thread spawns
    /// per layer while staying 0-ULP bit-identical.
    fn mlp_fused_tokens<K: Q8Kernels + ?Sized, L: Lanes<K>>(
        &self,
        index: usize,
        layer: &EncoderLayer,
        x: &mut [f32],
        k: &K,
        lanes: &L,
    ) -> Result<()> {
        let h = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let bias = self.layer_norms(index)?.map(|n| n.mlp_norm_bias.as_slice());
        let both_q8 = layer.gate.is_q8() && layer.up.is_q8();
        lanes.run(k, x, h, |k, _first_tok, x_run| {
            k.enter()?;
            let tokens = x_run.len().checked_div(h).ok_or(EncoderError::Shape)?;
            let tok_h = mul(tokens, h)?;
            let tok_inter = mul(tokens, inter)?;
            let mut normed = zeros(tok_h)?;
            for (dst, src) in normed.chunks_exact_mut(h).zip(x_run.chunks_exact(h)) {
                self.norm(src, &layer.mlp_norm, bias, dst)?;
            }
            let mut gate = zeros(tok_inter)?;
            let mut up = zeros(tok_inter)?;
            if both_q8 {
                let (xq, scales) = quantize_batch_rows(&normed, tokens, h)?;
                let batch = PrequantBatch {
                    xq: &xq,
                    scales: &scales,
                    seq: tokens,
                };
                layer
                    .gate
                    .forward_batch_prequant_lanes(k, &batch, &normed, &mut gate, &Inline)?;
                layer
                    .up
                    .forward_batch_prequant_lanes(k, &batch, &normed, &mut up, &Inline)?;
            } else {
                layer
                    .gate
                    .forward_batch_lanes(k, &normed, tokens, &mut gate, &Inline)?;
                layer
                    .up
                    .forward_batch_lanes(k, &normed, tokens, &mut up, &Inline)?;
            }
            match self.config.arch {
                EncoderArch::UltraBert => {
                    k.silu_mul_slice(&mut gate, &up)?;
                }
                EncoderArch::ModernBert | EncoderArch::RedeyeBaseV1 => {
                    for (g, u) in gate.iter_mut().zip(&up) {
                        *g = gelu(*g)? * u;
                    }
                }
            }
            let mut down = zeros(tok_h)?;
            layer
                .down
                .forward_batch_lanes(k, &gate, tokens, &mut down, &Inline)?;
            for (xv, p) in x_run.iter_mut().zip(&down) {
                *xv += p;
            }
            Ok(())
        })
    }

    fn mlp<K: Q8Kernels + ?Sized, L: Lanes<K>>(
        &self,
        index: usize,
        layer: &EncoderLayer,
        layer_lora: Option<(&crate::decide_lora::EncoderLayerLora, f32)>,
        x: &mut [f32],
        k: &K,
        lanes: &L,
    ) -> Result<()> {
        let h = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let seq = x.len().checked_div(h).ok_or(EncoderError::Shape)?;
        let weight_bytes = mul(h, inter)?;
        if lanes.width() > 1
            && seq >= 2
            && layer_lora.is_none()
            && (seq >= lanes.width().saturating_mul(6) || weight_bytes < FUSED_WEIGHT_BYTES_SMALL)
        {
            return self.mlp_fused_tokens(index, layer, x, k, lanes);
        }
        let mut normed = copy_of(x)?;
        let bias = self.layer_norms(index)?.map(|n| n.mlp_norm_bias.as_slice());
        self.norm_rows(&mut normed, &layer.mlp_norm, bias, k, lanes)?;
        let mut gate = zeros(mul(seq, inter)?)?;
        let mut up = zeros(mul(seq, inter)?)?;
        let mut down = zeros(mul(seq, h)?)?;
        if layer.gate.is_q8() && layer.up.is_q8() {
            k.enter()?;
            let (xq, scales) = quantize_batch_rows(&normed, seq, h)?;
            let batch = PrequantBatch {
                xq: &xq,
                scales: &scales,
                seq,
            };
            layer
                .gate
                .forward_batch_prequant_lanes(k, &batch, &normed, &mut gate, lanes)?;
            layer
                .up
                .forward_batch_prequant_lanes(k, &batch, &normed, &mut up, lanes)?;
            if let Some((ll, scale)) = layer_lora {
                let mut mid = zeros(mul(seq, ll.wi_a.rows())?)?;
                ll.wi_a
                    .forward_batch_prequant_lanes(k, &batch, &normed, &mut mid, lanes)?;
                Self::add_lora_from_mid(&mid, seq, &ll.gate_b, scale, &mut gate, k, lanes)?;
                Self::add_lora_from_mid(&mid, seq, &ll.up_b, scale, &mut up, k, lanes)?;
            }
        } else {
            layer
                .gate
                .forward_batch_lanes(k, &normed, seq, &mut gate, lanes)?;
            layer
                .up
                .forward_batch_lanes(k, &normed, seq, &mut up, lanes)?;
            if let Some((ll, scale)) = layer_lora {
                let mut mid = zeros(mul(seq, ll.wi_a.rows())?)?;
                ll.wi_a
                    .forward_batch_lanes(k, &normed, seq, &mut mid, lanes)?;
                Self::add_lora_from_mid(&mid, seq, &ll.gate_b, scale, &mut gate, k, lanes)?;
                Self::add_lora_from_mid(&mid, seq, &ll.up_b, scale, &mut up, k, lanes)?;
            }
        }
        let inline_act = lanes.width() == 1 || mul(seq, inter)? < MICRO_OP_INLINE_FLOATS;
        match self.config.arch {
            EncoderArch::UltraBert => {
                if inline_act {
                    k.silu_mul_slice(&mut gate, &up)?;
                } else {
                    let up = up.as_slice();
                    lanes.run(k, &mut gate, inter, |k, first, run| {
                        let start = mul(first, inter)?;
                        let end = start.checked_add(run.len()).ok_or(EncoderError::Bound)?;
                        k.silu_mul_slice(run, up.get(start..end).ok_or(EncoderError::Shape)?)
                    })?;
                }
            }
            EncoderArch::ModernBert | EncoderArch::RedeyeBaseV1 => {
                if inline_act {
                    for (g, u) in gate.iter_mut().zip(&up) {
                        *g = gelu(*g)? * u;
                    }
                } else {
                    let up = up.as_slice();
                    lanes.run(k, &mut gate, inter, |_k, first, run| {
                        let start = mul(first, inter)?;
                        let end = start.checked_add(run.len()).ok_or(EncoderError::Bound)?;
                        let up_slice = up.get(start..end).ok_or(EncoderError::Shape)?;
                        for (g, u) in run.iter_mut().zip(up_slice) {
                            *g = gelu(*g)? * u;
                        }
                        Ok(())
                    })?;
                }
            }
        }
        layer
            .down
            .forward_batch_lanes(k, &gate, seq, &mut down, lanes)?;
        if let Some((ll, scale)) = layer_lora {
            let mut mid = zeros(mul(seq, ll.down_a.rows())?)?;
            ll.down_a
                .forward_batch_lanes(k, &gate, seq, &mut mid, lanes)?;
            Self::add_lora_from_mid(&mid, seq, &ll.down_b, scale, &mut down, k, lanes)?;
        }
        for (xv, p) in x.iter_mut().zip(&down) {
            *xv += p;
        }
        Ok(())
    }
}

/// `PyTorch`'s affine `LayerNorm`: a weight, a bias and an epsilon.
#[derive(Clone, Debug, PartialEq)]
pub struct AffineNorm {
    /// Gamma.
    pub weight: Vec<f32>,
    /// Beta.
    pub bias: Vec<f32>,
    /// Epsilon, positive and finite.
    pub eps: f32,
}

impl AffineNorm {
    fn check(&self, len: usize) -> Result<()> {
        check_param(&self.weight, len)?;
        check_param(&self.bias, len)?;
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(EncoderError::NonfiniteWeight);
        }
        Ok(())
    }

    fn apply(&self, x: &[f32]) -> Result<Vec<f32>> {
        let mut out = zeros(x.len())?;
        layer_norm(x, Some(&self.weight), Some(&self.bias), self.eps, &mut out)?;
        Ok(out)
    }

    fn try_clone(&self) -> Result<AffineNorm> {
        Ok(AffineNorm {
            weight: copy_of(&self.weight)?,
            bias: copy_of(&self.bias)?,
            eps: self.eps,
        })
    }
}

/// `LayerNorm(affine) -> Linear -> GELU -> Linear`.
#[derive(Clone, Debug, PartialEq)]
pub struct Projection {
    /// The norm over the input.
    pub norm: AffineNorm,
    /// The first linear layer.
    pub first: LinearLayer,
    /// The second, over the first's GELU.
    pub second: LinearLayer,
}

impl Projection {
    /// Check it maps `input` values to `output` (the first layer's width
    /// is its own); returns its output width.
    fn check(&self, input: usize) -> Result<usize> {
        self.norm.check(input)?;
        self.first.check(self.first.rows(), input)?;
        self.second.check(self.second.rows(), self.first.rows())?;
        Ok(self.second.rows())
    }

    /// Its output for `x`.
    ///
    /// # Errors
    ///
    /// As its layers and primitives.
    pub fn apply(&self, x: &[f32]) -> Result<Vec<f32>> {
        self.apply_with_q8(x, &ScalarQ8)
    }

    /// Its output for `x`, Q8 layers' sums through `k`.
    ///
    /// # Errors
    ///
    /// `Kernel` from `k.enter()`, first; as its layers and primitives.
    pub fn apply_with_q8<K: Q8Kernels + ?Sized>(&self, x: &[f32], k: &K) -> Result<Vec<f32>> {
        k.enter()?;
        let normed = self.norm.apply(x)?;
        let mut hidden = self.first.apply_with_q8(k, &normed)?;
        gelu_in_place(&mut hidden)?;
        self.second.apply_with_q8(k, &hidden)
    }

    fn to_q8(&self) -> Result<Projection> {
        Ok(Projection {
            norm: self.norm.try_clone()?,
            first: self.first.to_q8()?,
            second: self.second.to_q8()?,
        })
    }

    fn try_clone(&self) -> Result<Projection> {
        Ok(Projection {
            norm: self.norm.try_clone()?,
            first: self.first.try_clone()?,
            second: self.second.try_clone()?,
        })
    }
}

/// One classifier head over the pooled vector.
#[derive(Clone, Debug, PartialEq)]
pub enum ClassifierHead {
    /// One linear layer.
    Linear(LinearLayer),
    /// `LayerNorm -> Linear -> GELU -> Linear`.
    Mlp(Projection),
}

impl ClassifierHead {
    fn check(&self, hidden: usize) -> Result<usize> {
        match self {
            ClassifierHead::Linear(l) => {
                l.check(l.rows(), hidden)?;
                Ok(l.rows())
            }
            ClassifierHead::Mlp(p) => p.check(hidden),
        }
    }

    /// Its logits for a pooled vector.
    ///
    /// # Errors
    ///
    /// As its layers and primitives.
    pub fn logits(&self, pooled: &[f32]) -> Result<Vec<f32>> {
        self.logits_with_q8(pooled, &ScalarQ8)
    }

    /// Its logits for a pooled vector, Q8 layers' sums through `k`.
    ///
    /// # Errors
    ///
    /// `Kernel` from `k.enter()`, first; as its layers and primitives.
    pub fn logits_with_q8<K: Q8Kernels + ?Sized>(&self, pooled: &[f32], k: &K) -> Result<Vec<f32>> {
        k.enter()?;
        match self {
            ClassifierHead::Linear(l) => l.apply_with_q8(k, pooled),
            ClassifierHead::Mlp(p) => p.apply_with_q8(pooled, k),
        }
    }

    fn to_q8(&self) -> Result<ClassifierHead> {
        Ok(match self {
            ClassifierHead::Linear(l) => ClassifierHead::Linear(l.to_q8()?),
            ClassifierHead::Mlp(p) => ClassifierHead::Mlp(p.to_q8()?),
        })
    }

    fn try_clone(&self) -> Result<ClassifierHead> {
        Ok(match self {
            ClassifierHead::Linear(l) => ClassifierHead::Linear(l.try_clone()?),
            ClassifierHead::Mlp(p) => ClassifierHead::Mlp(p.try_clone()?),
        })
    }
}

/// The trunk every head of a [`MultiHeadClassifier`] may share:
/// `LayerNorm(GELU(dense(pooled)))`, that is `Linear(hidden -> m) -> GELU ->
/// LayerNorm(m, affine)`, computed once per pooled vector. The unified
/// `V1+A2` head's `dense`, activation and `norm`, with `m = hidden` and the
/// norm's epsilon [`HEAD_NORM_EPS`].
#[derive(Clone, Debug, PartialEq)]
pub struct HeadTrunk {
    /// `m` by `hidden`; its outputs go through the erf-form GELU.
    pub dense: LinearLayer,
    /// The affine `LayerNorm` over the `m` activated values.
    pub norm: AffineNorm,
}

impl HeadTrunk {
    /// Check it reads `hidden` values; returns its output width `m`.
    fn check(&self, hidden: usize) -> Result<usize> {
        let mid = self.dense.rows();
        self.dense.check(mid, hidden)?;
        self.norm.check(mid)?;
        Ok(mid)
    }

    /// Its output for a pooled vector: `norm(GELU(dense(pooled)))`.
    ///
    /// # Errors
    ///
    /// As its layer, the GELU and the norm.
    pub fn apply(&self, pooled: &[f32]) -> Result<Vec<f32>> {
        self.apply_with_q8(pooled, &ScalarQ8)
    }

    /// Its output for a pooled vector, a Q8 dense layer's sums through `k`.
    ///
    /// # Errors
    ///
    /// `Kernel` from `k.enter()`, first; as its layer, the GELU and the
    /// norm.
    pub fn apply_with_q8<K: Q8Kernels + ?Sized>(&self, pooled: &[f32], k: &K) -> Result<Vec<f32>> {
        k.enter()?;
        let mut hidden = self.dense.apply_with_q8(k, pooled)?;
        gelu_in_place(&mut hidden)?;
        self.norm.apply(&hidden)
    }

    fn to_q8(&self) -> Result<HeadTrunk> {
        Ok(HeadTrunk {
            dense: self.dense.to_q8()?,
            norm: self.norm.try_clone()?,
        })
    }

    fn try_clone(&self) -> Result<HeadTrunk> {
        Ok(HeadTrunk {
            dense: self.dense.try_clone()?,
            norm: self.norm.try_clone()?,
        })
    }
}

/// A head and its name (a question set's question, for example).
#[derive(Clone, Debug, PartialEq)]
pub struct NamedHead {
    /// Its name: nonempty, unique in its classifier.
    pub name: String,
    /// The head.
    pub head: ClassifierHead,
}

/// Named heads over one encoder's pooled vector, read directly or through
/// one shared [`HeadTrunk`] (`UltraBERT`'s unified `V1+A2`: a trunk and one
/// linear head per question set).
#[derive(Clone, Debug, PartialEq)]
pub struct MultiHeadClassifier {
    hidden: usize,
    trunk: Option<HeadTrunk>,
    heads: Vec<NamedHead>,
}

impl MultiHeadClassifier {
    /// Heads over a pooled vector `hidden` wide, each reading it directly.
    ///
    /// # Errors
    ///
    /// `HeadCount` for no head, too many, or a head whose outputs are past
    /// `ENCODER_HEAD_OUTPUTS_MAX`; `HeadName` for an empty or repeated
    /// name; `Shape` or `NonfiniteWeight` from a head's parameters (a head
    /// that does not read `hidden` values included).
    pub fn new(hidden: usize, heads: Vec<NamedHead>) -> Result<MultiHeadClassifier> {
        MultiHeadClassifier::build(hidden, None, heads)
    }

    /// Heads behind a shared trunk: the trunk reads the pooled vector,
    /// `hidden` wide, once, and every head reads the trunk's `m` outputs.
    ///
    /// # Errors
    ///
    /// As [`MultiHeadClassifier::new`], every head checked against `m`;
    /// `Shape` or `NonfiniteWeight` from the trunk (a dense layer that does
    /// not read `hidden` values, a norm that is not `m` long, a NaN or
    /// infinite parameter, an epsilon that is not positive and finite).
    pub fn with_trunk(
        hidden: usize,
        trunk: HeadTrunk,
        heads: Vec<NamedHead>,
    ) -> Result<MultiHeadClassifier> {
        MultiHeadClassifier::build(hidden, Some(trunk), heads)
    }

    fn build(
        hidden: usize,
        trunk: Option<HeadTrunk>,
        heads: Vec<NamedHead>,
    ) -> Result<MultiHeadClassifier> {
        if heads.is_empty() || heads.len() > ENCODER_HEADS_MAX {
            return Err(EncoderError::HeadCount);
        }
        let width = match &trunk {
            Some(t) => t.check(hidden)?,
            None => hidden,
        };
        for (i, h) in heads.iter().enumerate() {
            if h.name.is_empty() || heads.iter().take(i).any(|o| o.name == h.name) {
                return Err(EncoderError::HeadName);
            }
            let outputs = h.head.check(width)?;
            if outputs > ENCODER_HEAD_OUTPUTS_MAX {
                return Err(EncoderError::HeadCount);
            }
        }
        Ok(MultiHeadClassifier {
            hidden,
            trunk,
            heads,
        })
    }

    /// The pooled width it reads.
    #[must_use]
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// The shared trunk, if any.
    #[must_use]
    pub fn trunk(&self) -> Option<&HeadTrunk> {
        self.trunk.as_ref()
    }

    /// Its heads, in order.
    #[must_use]
    pub fn heads(&self) -> &[NamedHead] {
        &self.heads
    }

    /// `f` over what the heads read: the trunk's output, computed once, or
    /// the pooled vector itself.
    fn read<T, K: Q8Kernels + ?Sized>(
        &self,
        pooled: &[f32],
        k: &K,
        f: impl FnOnce(&[f32]) -> Result<T>,
    ) -> Result<T> {
        if pooled.len() != self.hidden {
            return Err(EncoderError::Shape);
        }
        match &self.trunk {
            Some(t) => f(&t.apply_with_q8(pooled, k)?),
            None => f(pooled),
        }
    }

    /// Every head's logits, in order.
    ///
    /// # Errors
    ///
    /// `Shape` for a pooled vector of the wrong width; as the trunk and the
    /// heads.
    pub fn logits(&self, pooled: &[f32]) -> Result<Vec<Vec<f32>>> {
        self.logits_with_q8(pooled, &ScalarQ8)
    }

    /// Every head's logits, in order, Q8 layers' sums through `k`.
    ///
    /// # Errors
    ///
    /// `Kernel` from `k.enter()`, first; as
    /// [`MultiHeadClassifier::logits`].
    pub fn logits_with_q8<K: Q8Kernels + ?Sized>(
        &self,
        pooled: &[f32],
        k: &K,
    ) -> Result<Vec<Vec<f32>>> {
        k.enter()?;
        self.read(pooled, k, |x| {
            let mut out = Vec::new();
            out.try_reserve_exact(self.heads.len())
                .map_err(|_| EncoderError::Resource)?;
            for h in &self.heads {
                out.push(h.head.logits_with_q8(x, k)?);
            }
            Ok(out)
        })
    }

    /// One head's logits, by name.
    ///
    /// # Errors
    ///
    /// `HeadName` if no head has that name; as [`MultiHeadClassifier::logits`].
    pub fn head_logits(&self, name: &str, pooled: &[f32]) -> Result<Vec<f32>> {
        self.head_logits_with_q8(name, pooled, &ScalarQ8)
    }

    /// One head's logits, by name, Q8 layers' sums through `k`.
    ///
    /// # Errors
    ///
    /// `Kernel` from `k.enter()`, first; as
    /// [`MultiHeadClassifier::head_logits`].
    pub fn head_logits_with_q8<K: Q8Kernels + ?Sized>(
        &self,
        name: &str,
        pooled: &[f32],
        k: &K,
    ) -> Result<Vec<f32>> {
        k.enter()?;
        if pooled.len() != self.hidden {
            return Err(EncoderError::Shape);
        }
        let head = &self
            .heads
            .iter()
            .find(|h| h.name == name)
            .ok_or(EncoderError::HeadName)?
            .head;
        self.read(pooled, k, |x| head.logits_with_q8(x, k))
    }

    /// The same heads (and trunk) with every linear layer in Q8; the
    /// trunk's norm stays binary32.
    ///
    /// # Errors
    ///
    /// As [`LinearLayer::to_q8`]; `Resource`.
    pub fn quantize_to_q8(&self) -> Result<MultiHeadClassifier> {
        self.copy(true)
    }

    fn try_clone(&self) -> Result<MultiHeadClassifier> {
        self.copy(false)
    }

    /// A copy, its linear layers converted to Q8 or kept as they are.
    fn copy(&self, q8: bool) -> Result<MultiHeadClassifier> {
        let trunk = match &self.trunk {
            Some(t) if q8 => Some(t.to_q8()?),
            Some(t) => Some(t.try_clone()?),
            None => None,
        };
        let mut heads = Vec::new();
        heads
            .try_reserve_exact(self.heads.len())
            .map_err(|_| EncoderError::Resource)?;
        for h in &self.heads {
            let mut name = String::new();
            name.try_reserve_exact(h.name.len())
                .map_err(|_| EncoderError::Resource)?;
            name.push_str(&h.name);
            let head = if q8 {
                h.head.to_q8()?
            } else {
                h.head.try_clone()?
            };
            heads.push(NamedHead { name, head });
        }
        Ok(MultiHeadClassifier {
            hidden: self.hidden,
            trunk,
            heads,
        })
    }
}

/// An encoder and its named heads.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiHeadModel {
    encoder: EncoderModel,
    classifier: MultiHeadClassifier,
}

impl MultiHeadModel {
    /// The two, their widths checked.
    ///
    /// # Errors
    ///
    /// `Shape` if the classifier does not read the encoder's width.
    pub fn new(encoder: EncoderModel, classifier: MultiHeadClassifier) -> Result<MultiHeadModel> {
        if classifier.hidden != encoder.config.hidden_size {
            return Err(EncoderError::Shape);
        }
        Ok(MultiHeadModel {
            encoder,
            classifier,
        })
    }

    /// The encoder.
    #[must_use]
    pub fn encoder(&self) -> &EncoderModel {
        &self.encoder
    }

    /// The heads.
    #[must_use]
    pub fn classifier(&self) -> &MultiHeadClassifier {
        &self.classifier
    }

    /// Every head's logits for one sequence.
    ///
    /// # Errors
    ///
    /// As [`EncoderModel::forward_hidden`] and [`MultiHeadClassifier::logits`].
    pub fn classify(&self, token_ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        self.classify_with_q8(token_ids, &ScalarQ8)
    }

    /// Every head's logits for one sequence, every Q8 layer's (encoder's
    /// and heads') sums through `k`.
    ///
    /// # Errors
    ///
    /// `Kernel` from `k.enter()`, before anything else; as
    /// [`MultiHeadModel::classify`].
    pub fn classify_with_q8<K: Q8Kernels + ?Sized>(
        &self,
        token_ids: &[u32],
        k: &K,
    ) -> Result<Vec<Vec<f32>>> {
        k.enter()?;
        let pooled = self.encoder.forward_hidden_with_q8(token_ids, k)?;
        self.classifier.logits_with_q8(&pooled, k)
    }

    /// [`MultiHeadModel::classify_with_q8`] with the encoder pass spread
    /// over `exec`'s workers; the logits' bits are the serial pass's.
    ///
    /// # Errors
    ///
    /// As [`MultiHeadModel::classify_with_q8`]; `Resource` when a worker
    /// cannot run.
    pub fn classify_with_exec<K: Q8Kernels + Sync + ?Sized, E: Executor + ?Sized>(
        &self,
        token_ids: &[u32],
        k: &K,
        exec: &E,
    ) -> Result<Vec<Vec<f32>>> {
        Ok(self.classify_states_with_exec(token_ids, k, exec)?.0)
    }

    /// Every head's logits and the final states they were pooled from, from
    /// one encoder pass: the states are [`EncoderModel::forward_states`]'s,
    /// pooled and read by the heads exactly as
    /// [`MultiHeadModel::classify_with_q8`] does, so the logits are its bit
    /// for bit, and the states can feed a per-token head
    /// ([`crate::xray::XRaySpanHead`]) without a second pass.
    ///
    /// # Errors
    ///
    /// As [`MultiHeadModel::classify_with_exec`].
    pub fn classify_states_with_exec<K: Q8Kernels + Sync + ?Sized, E: Executor + ?Sized>(
        &self,
        token_ids: &[u32],
        k: &K,
        exec: &E,
    ) -> Result<(Vec<Vec<f32>>, Vec<f32>)> {
        k.enter()?;
        let states = self.encoder.forward_states_with_exec(token_ids, k, exec)?;
        let pooled = self.encoder.pool_states(&states, token_ids.len())?;
        let logits = self.classifier.logits_with_q8(&pooled, k)?;
        Ok((logits, states))
    }

    /// The same model with every linear layer in Q8.
    ///
    /// # Errors
    ///
    /// As the two parts' `quantize_to_q8`.
    pub fn quantize_to_q8(&self) -> Result<MultiHeadModel> {
        Ok(MultiHeadModel {
            encoder: self.encoder.quantize_to_q8()?,
            classifier: self.classifier.quantize_to_q8()?,
        })
    }

    /// The same model with the encoder's linear layers in Q8 and the
    /// classifier (trunk and heads) copied as it is, so binary32 heads stay
    /// binary32: the recommended default (see the module's documentation).
    ///
    /// # Errors
    ///
    /// As [`EncoderModel::quantize_to_q8`]; `Resource`.
    pub fn quantize_encoder_to_q8(&self) -> Result<MultiHeadModel> {
        Ok(MultiHeadModel {
            encoder: self.encoder.quantize_to_q8()?,
            classifier: self.classifier.try_clone()?,
        })
    }
}

/// The dynamic option head: a scene scored against options (see the
/// module's documentation).
#[derive(Clone, Debug, PartialEq)]
pub struct OptionHead {
    hidden: usize,
    proj: usize,
    scene: Projection,
    option: Projection,
    scorer_first: LinearLayer,
    scorer_second: LinearLayer,
    norm_eps: f32,
}

impl OptionHead {
    /// The head over a pooled vector `hidden` wide: `scene` and `option`
    /// each map it to the projection width `p` (`LayerNorm(hidden) ->
    /// Linear(hidden -> inner) -> GELU -> Linear(inner -> p)`, each
    /// projection's inner width its own), `scorer_first` is `p` by `4p` and
    /// `scorer_second` 1 by `p`; `norm_eps` is the parameter-free norms'
    /// epsilon ([`HEAD_NORM_EPS`] in `PyTorch`).
    ///
    /// # Errors
    ///
    /// `Shape` for any layer of the wrong size (two projections to
    /// different widths included), `NonfiniteWeight` for a NaN or infinite
    /// parameter or epsilon, `Bound` if `4p` overflows.
    pub fn new(
        hidden: usize,
        scene: Projection,
        option: Projection,
        scorer_first: LinearLayer,
        scorer_second: LinearLayer,
        norm_eps: f32,
    ) -> Result<OptionHead> {
        let proj = scene.check(hidden)?;
        if option.check(hidden)? != proj {
            return Err(EncoderError::Shape);
        }
        scorer_first.check(proj, mul(proj, 4)?)?;
        scorer_second.check(1, proj)?;
        if !norm_eps.is_finite() || norm_eps <= 0.0 {
            return Err(EncoderError::NonfiniteWeight);
        }
        Ok(OptionHead {
            hidden,
            proj,
            scene,
            option,
            scorer_first,
            scorer_second,
            norm_eps,
        })
    }

    /// The pooled width it reads.
    #[must_use]
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// The projection width `p`: an option vector's length.
    #[must_use]
    pub fn proj_size(&self) -> usize {
        self.proj
    }

    /// The scene's projection.
    #[must_use]
    pub fn scene_projection(&self) -> &Projection {
        &self.scene
    }

    /// The option's projection.
    #[must_use]
    pub fn option_projection(&self) -> &Projection {
        &self.option
    }

    /// The scorer's first layer, `p` by `4p`.
    #[must_use]
    pub fn scorer_first(&self) -> &LinearLayer {
        &self.scorer_first
    }

    /// The scorer's second layer, 1 by `p`.
    #[must_use]
    pub fn scorer_second(&self) -> &LinearLayer {
        &self.scorer_second
    }

    /// The parameter-free norms' epsilon.
    #[must_use]
    pub fn norm_eps(&self) -> f32 {
        self.norm_eps
    }

    fn plain_norm(&self, x: &[f32]) -> Result<Vec<f32>> {
        let mut out = zeros(x.len())?;
        layer_norm(x, None, None, self.norm_eps, &mut out)?;
        Ok(out)
    }

    /// `s = ln_s(scene_proj(pooled))`.
    ///
    /// # Errors
    ///
    /// `Shape` for a pooled vector of the wrong width; as its layers.
    pub fn scene_vector(&self, pooled: &[f32]) -> Result<Vec<f32>> {
        self.scene_vector_with_q8(pooled, &ScalarQ8)
    }

    /// `s = ln_s(scene_proj(pooled))`, Q8 layers' sums through `k`.
    ///
    /// # Errors
    ///
    /// `Kernel` from `k.enter()`, first; as [`OptionHead::scene_vector`].
    pub fn scene_vector_with_q8<K: Q8Kernels + ?Sized>(
        &self,
        pooled: &[f32],
        k: &K,
    ) -> Result<Vec<f32>> {
        k.enter()?;
        if pooled.len() != self.hidden {
            return Err(EncoderError::Shape);
        }
        self.plain_norm(&self.scene.apply_with_q8(pooled, k)?)
    }

    /// `a = ln_a(opt_proj(pooled))`: an option's vector, cached by callers.
    ///
    /// # Errors
    ///
    /// `Shape` for a pooled vector of the wrong width; as its layers.
    pub fn option_vector(&self, pooled: &[f32]) -> Result<Vec<f32>> {
        self.option_vector_with_q8(pooled, &ScalarQ8)
    }

    /// `a = ln_a(opt_proj(pooled))`, Q8 layers' sums through `k`.
    ///
    /// # Errors
    ///
    /// `Kernel` from `k.enter()`, first; as [`OptionHead::option_vector`].
    pub fn option_vector_with_q8<K: Q8Kernels + ?Sized>(
        &self,
        pooled: &[f32],
        k: &K,
    ) -> Result<Vec<f32>> {
        k.enter()?;
        if pooled.len() != self.hidden {
            return Err(EncoderError::Shape);
        }
        self.plain_norm(&self.option.apply_with_q8(pooled, k)?)
    }

    /// `scorer([s, a, s * a, |s - a|])`.
    ///
    /// # Errors
    ///
    /// `Shape` unless both are `p` long, `Nonfinite` for a NaN or infinite
    /// value; as its layers.
    pub fn score(&self, s: &[f32], a: &[f32]) -> Result<f32> {
        self.score_with_q8(s, a, &ScalarQ8)
    }

    /// `scorer([s, a, s * a, |s - a|])`, Q8 layers' sums through `k`.
    ///
    /// # Errors
    ///
    /// `Kernel` from `k.enter()`, first; as [`OptionHead::score`].
    pub fn score_with_q8<K: Q8Kernels + ?Sized>(&self, s: &[f32], a: &[f32], k: &K) -> Result<f32> {
        k.enter()?;
        if s.len() != self.proj || a.len() != self.proj {
            return Err(EncoderError::Shape);
        }
        finite(s)?;
        finite(a)?;
        let mut features = Vec::new();
        features
            .try_reserve_exact(mul(self.proj, 4)?)
            .map_err(|_| EncoderError::Resource)?;
        features.extend_from_slice(s);
        features.extend_from_slice(a);
        features.extend(s.iter().zip(a).map(|(x, y)| x * y));
        features.extend(s.iter().zip(a).map(|(x, y)| (x - y).abs()));
        let mut hidden = self.scorer_first.apply_with_q8(k, &features)?;
        gelu_in_place(&mut hidden)?;
        let out = self.scorer_second.apply_with_q8(k, &hidden)?;
        match out.as_slice() {
            [score] => Ok(*score),
            _ => Err(EncoderError::Shape),
        }
    }

    /// The same head with every linear layer in Q8.
    ///
    /// # Errors
    ///
    /// As [`LinearLayer::to_q8`]; `Resource`.
    pub fn quantize_to_q8(&self) -> Result<OptionHead> {
        Ok(OptionHead {
            hidden: self.hidden,
            proj: self.proj,
            scene: self.scene.to_q8()?,
            option: self.option.to_q8()?,
            scorer_first: self.scorer_first.to_q8()?,
            scorer_second: self.scorer_second.to_q8()?,
            norm_eps: self.norm_eps,
        })
    }

    fn try_clone(&self) -> Result<OptionHead> {
        Ok(OptionHead {
            hidden: self.hidden,
            proj: self.proj,
            scene: self.scene.try_clone()?,
            option: self.option.try_clone()?,
            scorer_first: self.scorer_first.try_clone()?,
            scorer_second: self.scorer_second.try_clone()?,
            norm_eps: self.norm_eps,
        })
    }
}

/// An encoder and its option head (`ModernBERT`'s `horizon-small`).
#[derive(Clone, Debug, PartialEq)]
pub struct OptionModel {
    encoder: EncoderModel,
    head: OptionHead,
}

impl OptionModel {
    /// The two, their widths checked.
    ///
    /// # Errors
    ///
    /// `Shape` if the head does not read the encoder's width.
    pub fn new(encoder: EncoderModel, head: OptionHead) -> Result<OptionModel> {
        if head.hidden != encoder.config.hidden_size {
            return Err(EncoderError::Shape);
        }
        Ok(OptionModel { encoder, head })
    }

    /// The encoder.
    #[must_use]
    pub fn encoder(&self) -> &EncoderModel {
        &self.encoder
    }

    /// The head.
    #[must_use]
    pub fn head(&self) -> &OptionHead {
        &self.head
    }

    /// One option's vector, to cache: `a` for the option's tokens.
    ///
    /// # Errors
    ///
    /// As [`EncoderModel::forward_hidden`] and [`OptionHead::option_vector`].
    pub fn encode_option(&self, opt_token_ids: &[u32]) -> Result<Vec<f32>> {
        self.encode_option_with_q8(opt_token_ids, &ScalarQ8)
    }

    /// One option's vector, to cache, every Q8 layer's sums through `k`.
    ///
    /// # Errors
    ///
    /// `Kernel` from `k.enter()`, before anything else; as
    /// [`OptionModel::encode_option`].
    pub fn encode_option_with_q8<K: Q8Kernels + ?Sized>(
        &self,
        opt_token_ids: &[u32],
        k: &K,
    ) -> Result<Vec<f32>> {
        k.enter()?;
        let pooled = self.encoder.forward_hidden_with_q8(opt_token_ids, k)?;
        self.head.option_vector_with_q8(&pooled, k)
    }

    /// One scene's score against each cached option vector, in order. The
    /// options are checked before the scene is encoded.
    ///
    /// # Errors
    ///
    /// `Options` for no option or more than `ENCODER_OPTIONS_MAX`; `Shape`
    /// or `Nonfinite` for an option vector; as
    /// [`EncoderModel::forward_hidden`] and [`OptionHead::score`].
    pub fn score_scene_against_options(
        &self,
        scene_token_ids: &[u32],
        cached_options: &[Vec<f32>],
    ) -> Result<Vec<f32>> {
        self.score_scene_against_options_with_q8(scene_token_ids, cached_options, &ScalarQ8)
    }

    /// One scene's score against each cached option vector, in order, every
    /// Q8 layer's sums through `k`. `k.enter()` first, then the options
    /// are checked, then the scene is encoded.
    ///
    /// # Errors
    ///
    /// `Kernel` from `k.enter()`, before anything else; as
    /// [`OptionModel::score_scene_against_options`].
    pub fn score_scene_against_options_with_q8<K: Q8Kernels + ?Sized>(
        &self,
        scene_token_ids: &[u32],
        cached_options: &[Vec<f32>],
        k: &K,
    ) -> Result<Vec<f32>> {
        k.enter()?;
        if cached_options.is_empty() || cached_options.len() > ENCODER_OPTIONS_MAX {
            return Err(EncoderError::Options);
        }
        for a in cached_options {
            if a.len() != self.head.proj {
                return Err(EncoderError::Shape);
            }
            finite(a)?;
        }
        let pooled = self.encoder.forward_hidden_with_q8(scene_token_ids, k)?;
        let s = self.head.scene_vector_with_q8(&pooled, k)?;
        let mut scores = Vec::new();
        scores
            .try_reserve_exact(cached_options.len())
            .map_err(|_| EncoderError::Resource)?;
        for a in cached_options {
            scores.push(self.head.score_with_q8(&s, a, k)?);
        }
        Ok(scores)
    }

    /// The same model with every linear layer in Q8.
    ///
    /// # Errors
    ///
    /// As the two parts' `quantize_to_q8`.
    pub fn quantize_to_q8(&self) -> Result<OptionModel> {
        Ok(OptionModel {
            encoder: self.encoder.quantize_to_q8()?,
            head: self.head.quantize_to_q8()?,
        })
    }

    /// The same model with the encoder's linear layers in Q8 and the option
    /// head copied as it is, so a binary32 head stays binary32: the
    /// recommended default (see the module's documentation).
    ///
    /// # Errors
    ///
    /// As [`EncoderModel::quantize_to_q8`]; `Resource`.
    pub fn quantize_encoder_to_q8(&self) -> Result<OptionModel> {
        Ok(OptionModel {
            encoder: self.encoder.quantize_to_q8()?,
            head: self.head.try_clone()?,
        })
    }
}

/// A vector of `len` finite values from a checkpoint (`F32` or `BF16`).
///
/// # Errors
///
/// `Safetensors` from the read, `Shape` unless its shape is `[len]`.
pub fn load_vector(set: &ShardSet<'_>, name: &str, len: usize) -> Result<Vec<f32>> {
    let t = set
        .tensor(name)
        .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
    if t.shape() != [len] {
        return Err(EncoderError::Shape);
    }
    t.to_f32().map_err(EncoderError::Safetensors)
}

/// A binary32 linear layer from a checkpoint: a `[rows, cols]` weight
/// (`F32` or `BF16`, widened exactly) and an optional `[rows]` bias.
///
/// # Errors
///
/// `Safetensors` from a read, `Shape` for a tensor of another shape; as
/// [`LinearLayer::f32`].
pub fn load_linear(
    set: &ShardSet<'_>,
    weight: &str,
    bias: Option<&str>,
    rows: usize,
    cols: usize,
) -> Result<LinearLayer> {
    let t = set
        .tensor(weight)
        .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
    if t.shape() != [rows, cols] {
        return Err(EncoderError::Shape);
    }
    let w = t.to_f32().map_err(EncoderError::Safetensors)?;
    let b = bias.map(|n| load_vector(set, n, rows)).transpose()?;
    LinearLayer::f32(w, b, rows, cols)
}

/// A Q8 linear layer from a checkpoint: an `I8` `[rows, cols]` weight, a
/// `[rows]` scale vector and an optional `[rows]` bias.
///
/// # Errors
///
/// `Safetensors` from a read, `Shape` for a tensor of another shape; as
/// [`Q8Matrix::from_parts`].
pub fn load_q8_linear(
    set: &ShardSet<'_>,
    weight: &str,
    scales: &str,
    bias: Option<&str>,
    rows: usize,
    cols: usize,
) -> Result<LinearLayer> {
    let t = set
        .tensor(weight)
        .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
    if t.shape() != [rows, cols] {
        return Err(EncoderError::Shape);
    }
    let w = t.to_i8().map_err(EncoderError::Safetensors)?;
    let s = load_vector(set, scales, rows)?;
    let matrix = Q8Matrix::from_parts(w, s, rows, cols)?;
    let bias = bias.map(|n| load_vector(set, n, rows)).transpose()?;
    let layer = LinearLayer::Q8 { matrix, bias };
    layer.check(rows, cols)?;
    Ok(layer)
}

// ---------------------------------------------------------------------------
// Pre-quantized checkpoints.
// ---------------------------------------------------------------------------

/// The suffix of a pre-quantized weight's scale tensor: the `I8` weight `W`
/// is read with the `F32` `[rows]` tensor `W.q8_scale` beside it.
pub const Q8_SCALE_SUFFIX: &str = ".q8_scale";

/// How the linear layers' weights are read from a checkpoint
/// ([`load_linear_as`], [`load_linear_slice_as`]). Biases are binary32 in
/// every mode, and in every mode a `.q8_scale` beside a weight or a bias read
/// as binary32 is `OrphanScale`. Embeddings and norms are read by
/// [`load_vector`] whatever the mode; [`check_q8_pairs`] refuses a scale
/// beside one of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeightLoadMode {
    /// `F32` or `BF16` weights, widened exactly ([`load_linear`],
    /// [`load_linear_slice`]); an `I8` weight is `Safetensors(WrongDtype)`.
    FloatOnly,
    /// Pre-quantized weights only ([`load_linear_q8`],
    /// [`load_linear_q8_slice`]); an `F32` or `BF16` weight is
    /// `Safetensors(WrongDtype)`.
    Q8Only,
    /// Each weight by its own type: `I8` with its scale as `Q8Only` reads
    /// it, `F32` or `BF16` as `FloatOnly` does.
    Auto,
}

/// `weight` and the suffix, allocated fallibly.
fn scale_name(weight: &str) -> Result<String> {
    let mut name = String::new();
    name.try_reserve_exact(weight.len().saturating_add(Q8_SCALE_SUFFIX.len()))
        .map_err(|_| EncoderError::Resource)?;
    name.push_str(weight);
    name.push_str(Q8_SCALE_SUFFIX);
    Ok(name)
}

/// Refuse a `.q8_scale` beside a tensor about to be read as binary32.
fn refuse_orphan_scale(set: &ShardSet<'_>, name: &str) -> Result<()> {
    if set.tensor(&scale_name(name)?).is_some() {
        return Err(EncoderError::OrphanScale);
    }
    Ok(())
}

/// Rows `start..start + rows` of a tensor of `total` rows: at least one
/// row, the end within `total`.
fn row_range(total: usize, start: usize, rows: usize) -> Result<Range<usize>> {
    if rows == 0 {
        return Err(EncoderError::Shape);
    }
    let end = start.checked_add(rows).ok_or(EncoderError::Bound)?;
    if end > total {
        return Err(EncoderError::Shape);
    }
    Ok(start..end)
}

/// The rows of a matrix `cols` wide as a range of its elements.
fn element_range(rows: &Range<usize>, cols: usize) -> Result<Range<usize>> {
    Ok(mul(rows.start, cols)?..mul(rows.end, cols)?)
}

/// The `[total, cols]` weight's row count, or `Shape`.
fn matrix_rows(shape: &[usize], cols: usize) -> Result<usize> {
    match shape {
        [total, c] if *c == cols => Ok(*total),
        _ => Err(EncoderError::Shape),
    }
}

/// Whether every little-endian binary32 in `bytes` is a usable Q8 scale:
/// finite and above zero, as [`Q8Matrix::from_parts`] requires (so `-0` is
/// refused and a positive subnormal admitted).
fn scales_admitted(bytes: &[u8]) -> bool {
    let (scales, rest) = bytes.as_chunks::<4>();
    rest.is_empty()
        && scales.iter().all(|c| {
            let s = f32::from_le_bytes(*c);
            s.is_finite() && s > 0.0
        })
}

/// The `I8` byte of -128, which the symmetric range never writes.
const Q8_FORBIDDEN_BYTE: u8 = i8::MIN.cast_unsigned();

/// Rows `range` of a `[total]` bias, read as [`load_vector`] reads it, with
/// no scale beside it.
fn bias_rows(
    set: &ShardSet<'_>,
    name: &str,
    total: usize,
    range: Range<usize>,
) -> Result<Vec<f32>> {
    refuse_orphan_scale(set, name)?;
    let all = load_vector(set, name, total)?;
    copy_of(all.get(range).ok_or(EncoderError::Shape)?)
}

/// Rows `start..start + rows` of the `I8` weight and of its scale: the
/// whole tensor and the whole scale vector are checked first, so a
/// malformed row anywhere refuses every slice of it. With `whole`, the
/// weight must be exactly `[rows, cols]`.
fn q8_rows(
    set: &ShardSet<'_>,
    weight: &str,
    bias: Option<&str>,
    start: usize,
    rows: usize,
    cols: usize,
    whole: bool,
) -> Result<LinearLayer> {
    let t = set
        .tensor(weight)
        .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
    if t.dtype() != Dtype::I8 {
        return Err(EncoderError::Safetensors(SafetensorsError::WrongDtype));
    }
    let total = matrix_rows(t.shape(), cols)?;
    if whole && total != rows {
        return Err(EncoderError::Shape);
    }
    let range = row_range(total, start, rows)?;
    let s = set
        .tensor(&scale_name(weight)?)
        .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
    if s.dtype() != Dtype::F32 {
        return Err(EncoderError::Safetensors(SafetensorsError::WrongDtype));
    }
    if s.shape() != [total] {
        return Err(EncoderError::Shape);
    }
    if t.bytes().contains(&Q8_FORBIDDEN_BYTE) {
        return Err(EncoderError::QuantRange);
    }
    if !scales_admitted(s.bytes()) {
        return Err(EncoderError::QuantScale);
    }
    let bias = bias
        .map(|n| bias_rows(set, n, total, range.clone()))
        .transpose()?;
    let stored = t
        .bytes()
        .get(element_range(&range, cols)?)
        .ok_or(EncoderError::Shape)?;
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(stored.len())
        .map_err(|_| EncoderError::Resource)?;
    weights.extend(stored.iter().map(|b| i8::from_le_bytes([*b])));
    let scale_bytes = s
        .bytes()
        .get(mul(range.start, 4)?..mul(range.end, 4)?)
        .ok_or(EncoderError::Shape)?;
    let mut scales = Vec::new();
    scales
        .try_reserve_exact(rows)
        .map_err(|_| EncoderError::Resource)?;
    scales.extend(
        scale_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c)),
    );
    let matrix = Q8Matrix::from_parts(weights, scales, rows, cols)?;
    let layer = LinearLayer::Q8 { matrix, bias };
    layer.check(rows, cols)?;
    Ok(layer)
}

/// A pre-quantized linear layer: the `I8` `[rows, cols]` weight
/// `weight_name`, its `F32` `[rows]` scales `weight_name.q8_scale`, and an
/// optional `[rows]` bias (`F32` or `BF16`, finite), read straight into
/// [`LinearLayer::Q8`] with no binary32 copy of the weight.
///
/// # Errors
///
/// In this order: `Safetensors(Missing)` for no weight,
/// `Safetensors(WrongDtype)` for a weight that is not `I8`, `Shape` unless it
/// is `[rows, cols]`; `Safetensors(Missing)` for no scale,
/// `Safetensors(WrongDtype)` for a scale that is not `F32`, `Shape` unless it
/// is `[rows]`; `QuantRange` for a stored -128; `QuantScale` for a scale that
/// is NaN, infinite, zero or negative; for the bias `OrphanScale` if a scale
/// stands beside it, then as [`load_vector`]; as [`Q8Matrix::from_parts`]
/// (`Shape` or `Bound` for a dimension of zero or past its bound);
/// `Resource`.
pub fn load_linear_q8(
    shards: &ShardSet<'_>,
    weight_name: &str,
    bias_name: Option<&str>,
    rows: usize,
    cols: usize,
) -> Result<LinearLayer> {
    q8_rows(shards, weight_name, bias_name, 0, rows, cols, true)
}

/// Rows `row_start..row_start + rows` of a fused pre-quantized `[total,
/// cols]` weight, its scales' same rows and its bias's: `ModernBERT`'s `Wqkv`
/// as `query`, `key` and `value` (`row_start` 0, `hidden` and `2 * hidden`)
/// and `Wi` as `gate` and `up`. Q8 is row-wise, so each part is the layer
/// [`LinearLayer::to_q8`] makes of that part alone, bit for bit. The whole
/// tensor and its whole scale vector are checked, not only the rows read.
///
/// # Errors
///
/// As [`load_linear_q8`], except that the weight must be `[total, cols]`
/// and the scale and bias `[total]`; `Shape` for no row or rows past
/// `total`, `Bound` if `row_start + rows` overflows.
pub fn load_linear_q8_slice(
    shards: &ShardSet<'_>,
    weight_name: &str,
    bias_name: Option<&str>,
    row_start: usize,
    rows: usize,
    cols: usize,
) -> Result<LinearLayer> {
    q8_rows(shards, weight_name, bias_name, row_start, rows, cols, false)
}

/// Rows `row_start..row_start + rows` of a fused binary32 `[total, cols]`
/// weight (`F32` or `BF16`, widened exactly and checked finite whole) and of
/// its optional `[total]` bias: the binary32 twin of
/// [`load_linear_q8_slice`].
///
/// # Errors
///
/// In this order: `Safetensors(Missing)` for no weight,
/// `Safetensors(WrongDtype)` for an `I8` one; `Shape` unless it is `[total,
/// cols]`, for no row or rows past `total`; `Bound` if `row_start + rows`
/// overflows; `OrphanScale` if a scale stands beside the weight;
/// `Safetensors` from the read (`Nonfinite` for any NaN or infinite value of
/// the whole tensor); for the bias `OrphanScale`, then as [`load_vector`];
/// as [`LinearLayer::f32`].
pub fn load_linear_slice(
    shards: &ShardSet<'_>,
    weight_name: &str,
    bias_name: Option<&str>,
    row_start: usize,
    rows: usize,
    cols: usize,
) -> Result<LinearLayer> {
    let t = shards
        .tensor(weight_name)
        .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
    if t.dtype() == Dtype::I8 {
        return Err(EncoderError::Safetensors(SafetensorsError::WrongDtype));
    }
    let total = matrix_rows(t.shape(), cols)?;
    let range = row_range(total, row_start, rows)?;
    refuse_orphan_scale(shards, weight_name)?;
    let all = t.to_f32().map_err(EncoderError::Safetensors)?;
    let w = copy_of(
        all.get(element_range(&range, cols)?)
            .ok_or(EncoderError::Shape)?,
    )?;
    let b = bias_name
        .map(|n| bias_rows(shards, n, total, range))
        .transpose()?;
    LinearLayer::f32(w, b, rows, cols)
}

/// A linear layer in `mode`: an `I8` weight as [`load_linear_q8`] reads it
/// (`Q8Only`, `Auto`), an `F32` or `BF16` one as [`load_linear`] does
/// (`FloatOnly`, `Auto`), after refusing a scale beside it or its bias.
///
/// # Errors
///
/// `Safetensors(Missing)` for no weight; `Safetensors(WrongDtype)` for a
/// weight the mode does not read; `OrphanScale` for a scale beside a
/// binary32 weight or a bias; as [`load_linear_q8`] or [`load_linear`].
pub fn load_linear_as(
    shards: &ShardSet<'_>,
    mode: WeightLoadMode,
    weight_name: &str,
    bias_name: Option<&str>,
    rows: usize,
    cols: usize,
) -> Result<LinearLayer> {
    if read_as_q8(shards, mode, weight_name)? {
        return load_linear_q8(shards, weight_name, bias_name, rows, cols);
    }
    refuse_orphan_scale(shards, weight_name)?;
    if let Some(b) = bias_name {
        refuse_orphan_scale(shards, b)?;
    }
    load_linear(shards, weight_name, bias_name, rows, cols)
}

/// Rows of a fused linear layer in `mode`: [`load_linear_q8_slice`] or
/// [`load_linear_slice`] by the weight's type, as [`load_linear_as`]
/// chooses.
///
/// # Errors
///
/// `Safetensors(Missing)` for no weight; `Safetensors(WrongDtype)` for a
/// weight the mode does not read; as the slice loader chosen.
pub fn load_linear_slice_as(
    shards: &ShardSet<'_>,
    mode: WeightLoadMode,
    weight_name: &str,
    bias_name: Option<&str>,
    row_start: usize,
    rows: usize,
    cols: usize,
) -> Result<LinearLayer> {
    if read_as_q8(shards, mode, weight_name)? {
        load_linear_q8_slice(shards, weight_name, bias_name, row_start, rows, cols)
    } else {
        load_linear_slice(shards, weight_name, bias_name, row_start, rows, cols)
    }
}

/// Whether `mode` reads the weight as Q8 (`I8`) or binary32 (`F32`,
/// `BF16`); a weight the mode does not read is `Safetensors(WrongDtype)`.
fn read_as_q8(set: &ShardSet<'_>, mode: WeightLoadMode, weight: &str) -> Result<bool> {
    let t = set
        .tensor(weight)
        .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
    match (mode, t.dtype()) {
        (WeightLoadMode::Q8Only | WeightLoadMode::Auto, Dtype::I8) => Ok(true),
        (WeightLoadMode::FloatOnly | WeightLoadMode::Auto, Dtype::F32 | Dtype::Bf16) => Ok(false),
        _ => Err(EncoderError::Safetensors(SafetensorsError::WrongDtype)),
    }
}

/// Hold a whole checkpoint to the pre-quantized pairing, before any layer
/// is read: every `I8` tensor is a `[rows, cols]` weight with no -128 and an
/// `F32` `[rows]` scale beside it whose every value is finite and above
/// zero, and every `.q8_scale` stands beside an `I8` weight. A checkpoint
/// with no `I8` tensor and no scale (a binary32 one) passes unread.
///
/// # Errors
///
/// For a scale: `OrphanScale` if no `I8` tensor of its base name exists,
/// `Shape` if that weight is not of rank two or the scale is not `[rows]`,
/// `Safetensors(WrongDtype)` for a scale that is not `F32`, `QuantScale` for
/// a value that is not finite and above zero. For an `I8` tensor: `Shape`
/// unless it is of rank two, `QuantRange` for a stored -128,
/// `Safetensors(Missing)` for no scale; `Resource`.
pub fn check_q8_pairs(shards: &ShardSet<'_>) -> Result<()> {
    for name in shards.names() {
        let t = shards
            .tensor(name)
            .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
        if let Some(base) = name.strip_suffix(Q8_SCALE_SUFFIX) {
            let w = shards
                .tensor(base)
                .filter(|w| w.dtype() == Dtype::I8)
                .ok_or(EncoderError::OrphanScale)?;
            let rows = match w.shape() {
                [rows, _] => *rows,
                _ => return Err(EncoderError::Shape),
            };
            if t.dtype() != Dtype::F32 {
                return Err(EncoderError::Safetensors(SafetensorsError::WrongDtype));
            }
            if t.shape() != [rows] {
                return Err(EncoderError::Shape);
            }
            if !scales_admitted(t.bytes()) {
                return Err(EncoderError::QuantScale);
            }
        } else if t.dtype() == Dtype::I8 {
            if !matches!(t.shape(), [_, _]) {
                return Err(EncoderError::Shape);
            }
            if t.bytes().contains(&Q8_FORBIDDEN_BYTE) {
                return Err(EncoderError::QuantRange);
            }
            if shards.tensor(&scale_name(name)?).is_none() {
                return Err(EncoderError::Safetensors(SafetensorsError::Missing));
            }
        }
    }
    Ok(())
}

/// Owned-shard twin of [`check_q8_pairs`] for single-pass streamed checkpoints.
///
/// # Errors
///
/// Identical to [`check_q8_pairs`].
pub fn check_q8_pairs_owned(shards: &crate::safetensors::OwnedShardSet) -> Result<()> {
    for name in shards.names() {
        let (dtype, shape, data) = shards
            .tensor(name)
            .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
        if let Some(base) = name.strip_suffix(Q8_SCALE_SUFFIX) {
            let (w_dtype, w_shape, _) = shards
                .tensor(base)
                .filter(|(dt, _, _)| *dt == Dtype::I8)
                .ok_or(EncoderError::OrphanScale)?;
            let _ = w_dtype;
            let rows = match w_shape {
                [rows, _] => *rows,
                _ => return Err(EncoderError::Shape),
            };
            if dtype != Dtype::F32 {
                return Err(EncoderError::Safetensors(SafetensorsError::WrongDtype));
            }
            if shape != [rows] {
                return Err(EncoderError::Shape);
            }
            let Some(crate::safetensors::OwnedTensorData::F32(scales)) = data else {
                return Err(EncoderError::Safetensors(SafetensorsError::WrongDtype));
            };
            if !scales.iter().all(|s| s.is_finite() && *s > 0.0) {
                return Err(EncoderError::QuantScale);
            }
        } else if dtype == Dtype::I8 {
            if !matches!(shape, [_, _]) {
                return Err(EncoderError::Shape);
            }
            let Some(crate::safetensors::OwnedTensorData::I8(weights)) = data else {
                return Err(EncoderError::Safetensors(SafetensorsError::WrongDtype));
            };
            if weights.contains(&i8::MIN) {
                return Err(EncoderError::QuantRange);
            }
            if shards.tensor(&scale_name(name)?).is_none() {
                return Err(EncoderError::Safetensors(SafetensorsError::Missing));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "test module builds synthetic weights and asserts exact bit equality"
)]
mod v040_arch_tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::{
        EncoderArch, EncoderConfig, EncoderError, EncoderLayer, EncoderModel, EncoderWeights,
        LoopConfig, RedeyeBaseLayerNorms, RedeyeBaseNorms,
    };
    use crate::exec::Executor;
    use crate::quant_i8::{LinearLayer, ScalarQ8};

    #[allow(
        clippy::cast_precision_loss,
        reason = "deterministic synthetic test weights only"
    )]
    fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let u = ((s >> 40) as f32) / 16_777_216.0_f32;
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn micro_redeye_4l() -> EncoderModel {
        let h = 16;
        let inter = 32;
        let vocab = 32;
        let cfg = EncoderConfig {
            arch: EncoderArch::RedeyeBaseV1,
            vocab_size: vocab,
            hidden_size: h,
            num_layers: 4,
            num_heads: 2,
            head_dim: 8,
            intermediate_size: inter,
            norm_eps: 1e-5,
            layer_window_radii: vec![None, Some(4), Some(4), Some(4)],
            layer_rope_theta: vec![160_000.0, 10_000.0, 10_000.0, 10_000.0],
            max_seq_len: 64,
        };
        let mut layers = Vec::new();
        let mut layer_norms = Vec::new();
        for l in 0..4_u64 {
            let b = 100 + l * 17;
            layers.push(EncoderLayer {
                pre_attn_norm: Some(vec![1.0; h]),
                query: LinearLayer::f32(det_vec(h * h, b, 0.25), None, h, h)
                    .unwrap()
                    .to_q8()
                    .unwrap(),
                key: LinearLayer::f32(det_vec(h * h, b + 1, 0.25), None, h, h)
                    .unwrap()
                    .to_q8()
                    .unwrap(),
                value: LinearLayer::f32(det_vec(h * h, b + 2, 0.25), None, h, h)
                    .unwrap()
                    .to_q8()
                    .unwrap(),
                output: LinearLayer::f32(det_vec(h * h, b + 3, 0.25), None, h, h)
                    .unwrap()
                    .to_q8()
                    .unwrap(),
                mlp_norm: vec![1.0; h],
                gate: LinearLayer::f32(det_vec(inter * h, b + 4, 0.25), None, inter, h)
                    .unwrap()
                    .to_q8()
                    .unwrap(),
                up: LinearLayer::f32(det_vec(inter * h, b + 5, 0.25), None, inter, h)
                    .unwrap()
                    .to_q8()
                    .unwrap(),
                down: LinearLayer::f32(det_vec(h * inter, b + 6, 0.25), None, h, inter)
                    .unwrap()
                    .to_q8()
                    .unwrap(),
            });
            layer_norms.push(RedeyeBaseLayerNorms {
                attn_norm_bias: vec![0.0; h],
                mlp_norm_bias: vec![0.0; h],
                q_norm_weight: vec![1.0; 8],
                q_norm_bias: vec![0.0; 8],
                k_norm_weight: vec![1.0; 8],
                k_norm_bias: vec![0.0; 8],
            });
        }
        let weights = EncoderWeights {
            embeddings: det_vec(vocab * h, 7, 0.5),
            embedding_norm: Some(vec![1.0; h]),
            layers,
            final_norm: vec![1.0; h],
        };
        let norms = RedeyeBaseNorms {
            embedding_norm_bias: vec![0.0; h],
            layers: layer_norms,
            final_norm_bias: vec![0.0; h],
        };
        EncoderModel::new_redeye_base(cfg, weights, norms).unwrap()
    }

    struct FourChunkExec;

    impl Executor for FourChunkExec {
        fn threads(&self) -> usize {
            4
        }

        fn for_chunks<T: Send, F>(
            &self,
            output: &mut [T],
            chunk_len: usize,
            work: F,
        ) -> Result<(), EncoderError>
        where
            F: Fn(usize, &mut [T]) -> Result<(), EncoderError> + Sync,
        {
            for (first, run) in output.chunks_mut(chunk_len).enumerate() {
                work(first, run)?;
            }
            Ok(())
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn layer_tap_fusion_and_looped_depth_are_zero_ulp_and_fail_closed() {
        let base = micro_redeye_4l();
        let toks = [1_u32, 4, 7, 11, 2, 9, 15, 3];
        let base_out = base.forward_states(&toks).unwrap();

        // Non-looped model refuses loops != 1.
        assert_eq!(
            base.forward_states_with_loops_q8(&toks, 0, &ScalarQ8),
            Err(EncoderError::Bound)
        );
        assert_eq!(
            base.forward_states_with_loops_q8(&toks, 2, &ScalarQ8),
            Err(EncoderError::Bound)
        );
        assert_eq!(
            bits(
                &base
                    .forward_states_with_loops_q8(&toks, 1, &ScalarQ8)
                    .unwrap()
            ),
            bits(&base_out)
        );

        // One-hot final-layer tap weight matches baseline bit-for-bit,
        // including exact IEEE-754 `-0.0` sign-bit preservation.
        let one_hot = base
            .clone()
            .with_layer_tap_weights(vec![0.0, 0.0, 0.0, 1.0])
            .unwrap();
        assert_eq!(
            bits(&one_hot.forward_states(&toks).unwrap()),
            bits(&base_out)
        );
        let mut neg_zero_fused: Option<Vec<f32>> = None;
        let neg_zero_in = [-0.0_f32, 0.0_f32, -1.5_f32, 2.25_f32];
        one_hot
            .accumulate_tap(3, &neg_zero_in, &mut neg_zero_fused)
            .unwrap();
        assert_eq!(
            bits(neg_zero_fused.as_deref().unwrap()),
            bits(&neg_zero_in),
            "one-hot tap must preserve IEEE-754 -0.0 sign bit"
        );

        // All-zero or wrong-length tap weights are refused fail-closed.
        assert_eq!(
            base.clone()
                .with_layer_tap_weights(vec![0.0, 0.0, 0.0, 0.0]),
            Err(EncoderError::Shape)
        );
        assert_eq!(
            base.clone().with_layer_tap_weights(vec![0.5, 0.5]),
            Err(EncoderError::Shape)
        );

        // Zero-shock LoopConfig at T=1 matches baseline bit-for-bit.
        let zero_loop = base
            .clone()
            .with_loop_config(LoopConfig {
                loop_start: 1,
                loop_end: 3,
                default_loops: 1,
                max_loops: 3,
                step_emb: vec![0.0; 3 * 16],
                anchor_gate: vec![0.0; 16],
            })
            .unwrap();
        assert_eq!(
            bits(&zero_loop.forward_states(&toks).unwrap()),
            bits(&base_out)
        );

        // Combined multi-layer tap fusion + recurrent depth T=1,2,3 are 0-ULP across executors.
        let alien = base
            .with_layer_tap_weights(vec![0.0, 0.25, 0.25, 0.5])
            .unwrap()
            .with_loop_config(LoopConfig {
                loop_start: 1,
                loop_end: 3,
                default_loops: 1,
                max_loops: 3,
                step_emb: det_vec(3 * 16, 999, 0.05),
                anchor_gate: det_vec(16, 1001, 0.1),
            })
            .unwrap()
            .quantize_to_q8()
            .unwrap();

        let s1 = alien
            .forward_states_with_loops_q8(&toks, 1, &ScalarQ8)
            .unwrap();
        let s2 = alien
            .forward_states_with_loops_q8(&toks, 2, &ScalarQ8)
            .unwrap();
        let s3 = alien
            .forward_states_with_loops_q8(&toks, 3, &ScalarQ8)
            .unwrap();
        assert_ne!(bits(&s1), bits(&base_out));
        assert_ne!(bits(&s1), bits(&s2));
        assert_ne!(bits(&s2), bits(&s3));
        assert_eq!(
            bits(
                &alien
                    .forward_states_with_loops_exec(&toks, 2, &ScalarQ8, &FourChunkExec)
                    .unwrap()
            ),
            bits(&s2)
        );
        assert_eq!(
            alien.forward_states_with_loops_q8(&toks, 4, &ScalarQ8),
            Err(EncoderError::Bound)
        );
    }
}
