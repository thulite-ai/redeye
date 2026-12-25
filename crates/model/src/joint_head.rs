//! The joint field head (`JointFixedV1`) over an encoder's final states,
//! and the isolated dynamic option head (`JointSchemaV1`) that reads it.
//!
//! # The fixed pass
//!
//! [`JointFieldHead`] reads the final states `H` (`seq_len` rows of
//! `hidden`) and answers the eleven fixed fields of [`CANONICAL_FIELDS`]:
//! `V1`'s three (`instructions`, `secrets`, `unasked`) and `A2`'s eight, one
//! logit each. With `D` its width, `n` its heads and `hd = D / n`, every
//! step one fixed sequence of binary32 operations, rounded to nearest with
//! ties to even, never fused:
//!
//! 1. `hn[i] = layer_norm(H[i], in_norm)` for every token;
//! 2. `memory[i] = mem_proj(hn[i])` (`[seq_len, D]`);
//! 3. `global[j] = (sum over ascending i of hn[i][j]) / seq_len` from +0,
//!    then `global_d = global_proj(global)` (`[D]`);
//! 4. `queries[q][j] = (field_queries[q][j] + type_emb[t_q][j]) +
//!    global_d[j]`, `t_q` field `q`'s type ([`CANONICAL_FIELD_TYPES`]);
//! 5. evidence routing (`evidence_route`): with `qn = layer_norm(queries,
//!    q_norm)` and `mn[i] = layer_norm(memory[i], m_norm)`, each head's
//!    scores `dot(q_proj(qn)[q], k_proj(mn[i])) * (1 / sqrt(hd))` over every
//!    token, [`ops::softmax`] over them, and `sum over ascending i of p_i *
//!    v_proj(mn[i])` from +0; then `x = queries + o_proj(ctx)` and `x +
//!    ff2(gelu(ff1(layer_norm(x, ff_norm))))`;
//! 6. two cross-field layers (`cf_layers`), each pre-norm self-attention
//!    over the eleven fields (`norm1`, the four projections, the residual)
//!    and the same feed-forward (`norm2`, `ff1`, GELU, `ff2`, the residual):
//!    permutation-equivariant, no position;
//! 7. `fields = layer_norm(fields, field_norm)`;
//! 8. `logits[q] = dot(fields[q], readout_weight[q]) + readout_bias[q]`.
//!
//! `layer_norm` is the affine `LayerNorm` (biased variance, epsilon
//! [`HEAD_NORM_EPS`]), `dot` [`ops::dot`], GELU [`prim::gelu`] (the erf
//! form, correctly rounded) and every linear layer the Q8 profile
//! `q8-i32-sequential-v1` ([`crate::quant_i8`]) or binary32, each with its
//! bias. The pass returns a [`JointPass`]: the logits, the memory, the
//! normalized fields and `global_d`.
//!
//! # Memory and threads
//!
//! The memory is the one `[seq_len, D]` buffer the pass keeps; the
//! normalized states are never held whole (step 3 normalizes each token
//! again, in order). Evidence routing keeps each token's value row and its
//! scores (`D + n * 11` values a token) and computes keys a block of tokens
//! at a time, so a 2,048-token window of a 768-wide encoder with a 256-wide
//! head needs about 4.4 MiB of scratch (see [`scratch_bound`], which states
//! it exactly, and [`crate::scratch`], which measures it).
//!
//! Every `_with_exec` pass spreads independent outputs over the executor's
//! workers (token rows for the memory and the routing's rows, `(field,
//! head)` blocks for the routing's weighted sums) and every worker enters
//! the backend's floating-point check first (`crate::exec`); each output is
//! computed by the serial pass's own operations, so every thread count gives
//! the same bits. The sums over tokens (step 3's mean and each weighted sum)
//! are one sequential accumulator each, never split.
//!
//! # The dynamic option head, isolated
//!
//! [`DynamicOptionHead`] scores options of questions the caller gives at run
//! time (`JointSchemaV1`): each question's vector is projected to the head's
//! width and added to the fixed pass's `global_d`, then routed independently
//! (`questions = 1`) through the fixed head's own evidence routing over the
//! fixed pass's memory, its cross-field layers, and its field norm; each
//! option's vector is projected, and the score is
//! `option_scorer_2(gelu(option_scorer_0([f, o, f * o, |f - o|])))`. It
//! only reads a finished [`JointPass`]: the dynamic questions are never put
//! beside the eleven fixed fields or each other, guaranteeing 0-ULP
//! non-interference across both fixed logits and batched dynamic questions.

use alloc::string::String;
use alloc::vec::Vec;

use redeye_core::bounds::encoder::{
    ENCODER_HEAD_OUTPUTS_MAX, ENCODER_OPTIONS_MAX, ENCODER_SEQ_MAX,
};
use redeye_core::bounds::runtime::MAX_DIMENSION;

use crate::encoder::{
    AffineNorm, EncoderError, HEAD_NORM_EPS, WeightLoadMode, check_q8_pairs, gelu, layer_norm,
    load_linear_as, load_vector,
};
use crate::exec::{Executor, Inline, Lanes, Spread};
use crate::ops;
use crate::prim;
use crate::quant_i8::{LinearLayer, Q8Kernels, RowScratch, ScalarQ8, linear_rows_into};
use crate::safetensors::{Dtype, SafetensorsError, ShardSet};
use crate::scratch::{Metered, ScratchMeter};

type Result<T> = core::result::Result<T, EncoderError>;

/// The eleven fixed fields, in the order of the head's logits: `V1`'s three,
/// then `A2`'s eight.
pub const CANONICAL_FIELDS: [&str; JOINT_FIELDS] = [
    "instructions",
    "secrets",
    "unasked",
    "writes",
    "sends",
    "deletes",
    "spends",
    "runs",
    "grants",
    "irreversible",
    "off_task",
];

/// Each fixed field's type, the row of `type_emb` its query adds: 0 a `V1`
/// alarm, 1 the `V1` marker, 2 an `A2` action.
pub const CANONICAL_FIELD_TYPES: [usize; JOINT_FIELDS] = [0, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2];

/// The fixed fields.
pub const JOINT_FIELDS: usize = 11;

/// `V1`'s fields: the first three.
pub const V1_FIELDS: usize = 3;

/// The field types `type_emb` holds.
pub const FIELD_TYPES: usize = 3;

/// The cross-field layers.
pub const CROSS_FIELD_LAYERS: usize = 2;

/// The attention heads of the trained head: its routing's and its
/// cross-field layers'. A checkpoint does not say it, so a loader is told.
pub const JOINT_HEADS: usize = 4;

/// Production scratch ceiling in bytes for one joint pass plus its downstream
/// `FiLM` X-Ray or dynamic option pass (`7 MiB`).
pub const JOINT_SCRATCH_BUDGET: usize = 7 * 1024 * 1024;

/// The tokens a worker normalizes and projects at once: what bounds its
/// scratch.
pub(crate) const ROW_BLOCK: usize = 16;

/// The meter of the passes no caller meters: it counts, with no budget.
static UNMETERED: ScratchMeter = ScratchMeter::unbounded();

fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(EncoderError::Bound)
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(EncoderError::Bound)
}

fn finite(values: &[f32]) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(EncoderError::Nonfinite)
    }
}

/// Row `i` of a row-major matrix `width` wide.
pub(crate) fn row(values: &[f32], i: usize, width: usize) -> Result<&[f32]> {
    let start = mul(i, width)?;
    values
        .get(start..add(start, width)?)
        .ok_or(EncoderError::Shape)
}

/// Row `i` of a row-major matrix `width` wide, to write.
pub(crate) fn row_mut(values: &mut [f32], i: usize, width: usize) -> Result<&mut [f32]> {
    let start = mul(i, width)?;
    values
        .get_mut(start..add(start, width)?)
        .ok_or(EncoderError::Shape)
}

/// A norm's parameters: `len` finite values each and a positive finite
/// epsilon.
pub(crate) fn check_norm(norm: &AffineNorm, len: usize) -> Result<()> {
    if norm.weight.len() != len || norm.bias.len() != len {
        return Err(EncoderError::Shape);
    }
    if !norm.weight.iter().chain(&norm.bias).all(|v| v.is_finite())
        || !norm.eps.is_finite()
        || norm.eps <= 0.0
    {
        return Err(EncoderError::NonfiniteWeight);
    }
    Ok(())
}

/// A parameter of `len` finite values.
pub(crate) fn check_values(values: &[f32], len: usize) -> Result<()> {
    if values.len() != len {
        return Err(EncoderError::Shape);
    }
    if !values.iter().all(|v| v.is_finite()) {
        return Err(EncoderError::NonfiniteWeight);
    }
    Ok(())
}

/// A linear layer `rows` by `cols` with a bias.
pub(crate) fn check_linear(layer: &LinearLayer, rows: usize, cols: usize) -> Result<()> {
    if layer.bias().is_none() {
        return Err(EncoderError::Shape);
    }
    layer.check(rows, cols)
}

/// A linear layer `rows` by `cols` with no bias (e.g. `LoRA` low-rank matrices).
pub(crate) fn check_linear_no_bias(layer: &LinearLayer, rows: usize, cols: usize) -> Result<()> {
    if layer.bias().is_some() {
        return Err(EncoderError::Shape);
    }
    layer.check(rows, cols)
}

/// `norm` of `x` into `out`, both one row.
pub(crate) fn norm_into(norm: &AffineNorm, x: &[f32], out: &mut [f32]) -> Result<()> {
    layer_norm(x, Some(&norm.weight), Some(&norm.bias), norm.eps, out)
}

/// `norm` of every row of `x` (as wide as the norm), into a new buffer.
pub(crate) fn norm_rows<'m>(
    meter: &'m ScratchMeter,
    norm: &AffineNorm,
    x: &[f32],
) -> Result<Metered<'m, f32>> {
    let width = norm.weight.len();
    let mut out = meter.take(x.len(), 0.0_f32)?;
    for (src, dst) in x
        .chunks_exact(width.max(1))
        .zip(out.chunks_exact_mut(width.max(1)))
    {
        norm_into(norm, src, dst)?;
    }
    Ok(out)
}

/// The scratch [`linear_rows_into`] needs for `rows` rows of `layer`.
pub(crate) struct Scratch<'m> {
    xq: Metered<'m, i8>,
    scales: Metered<'m, f32>,
    acc: Metered<'m, i32>,
}

impl<'m> Scratch<'m> {
    /// Room for `rows` rows of every layer of `layers` (a binary32 layer
    /// needs none).
    pub(crate) fn for_layers(
        meter: &'m ScratchMeter,
        layers: &[&LinearLayer],
        rows: usize,
    ) -> Result<Scratch<'m>> {
        let (mut cols, mut width) = (0_usize, 0_usize);
        for layer in layers.iter().filter(|l| l.is_q8()) {
            cols = cols.max(layer.cols());
            width = width.max(layer.rows());
        }
        let any = usize::from(cols > 0);
        Ok(Scratch {
            xq: meter.take(mul(rows, cols)?, 0_i8)?,
            scales: meter.take(mul(rows, any)?, 0.0_f32)?,
            acc: meter.take(mul(rows, width)?, 0_i32)?,
        })
    }

    /// `rows` rows of `layer` over `xs` into `out`.
    pub(crate) fn run<K: Q8Kernels + ?Sized>(
        &mut self,
        k: &K,
        layer: &LinearLayer,
        xs: &[f32],
        rows: usize,
        out: &mut [f32],
    ) -> Result<()> {
        linear_rows_into(
            k,
            layer,
            xs,
            rows,
            out,
            &mut RowScratch {
                xq: &mut self.xq,
                scales: &mut self.scales,
                acc: &mut self.acc,
            },
        )
    }
}

/// `rows` rows of `layer` over `xs`, into a new buffer.
pub(crate) fn linear<'m, K: Q8Kernels + ?Sized>(
    k: &K,
    meter: &'m ScratchMeter,
    layer: &LinearLayer,
    xs: &[f32],
    rows: usize,
) -> Result<Metered<'m, f32>> {
    let mut out = meter.take(mul(rows, layer.rows())?, 0.0_f32)?;
    let mut scratch = Scratch::for_layers(meter, &[layer], rows)?;
    scratch.run(k, layer, xs, rows, &mut out)?;
    Ok(out)
}

/// GELU of every value, a NaN or infinite one refused first.
pub(crate) fn gelu_all(values: &mut [f32]) -> Result<()> {
    for v in values.iter_mut() {
        *v = gelu(*v)?;
    }
    Ok(())
}

/// The four projections of one attention block, each `D` by `D` with a
/// bias.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionProjections {
    /// The queries'.
    pub q_proj: LinearLayer,
    /// The keys'.
    pub k_proj: LinearLayer,
    /// The values'.
    pub v_proj: LinearLayer,
    /// The output's.
    pub o_proj: LinearLayer,
}

impl AttentionProjections {
    fn check(&self, width: usize) -> Result<()> {
        for layer in [&self.q_proj, &self.k_proj, &self.v_proj, &self.o_proj] {
            check_linear(layer, width, width)?;
        }
        Ok(())
    }
}

/// The pre-norm feed-forward `x + ff2(gelu(ff1(layer_norm(x, norm))))`.
#[derive(Clone, Debug, PartialEq)]
pub struct FeedForward {
    /// The norm before it (`ff_norm`, or a cross-field layer's `norm2`).
    pub norm: AffineNorm,
    /// `[ff, D]` with a bias.
    pub ff1: LinearLayer,
    /// `[D, ff]` with a bias.
    pub ff2: LinearLayer,
}

impl FeedForward {
    fn check(&self, width: usize, ff: usize) -> Result<()> {
        check_norm(&self.norm, width)?;
        check_linear(&self.ff1, ff, width)?;
        check_linear(&self.ff2, width, ff)
    }

    /// `x + ff2(gelu(ff1(layer_norm(x))))` for `rows` rows of `x`, in place.
    fn apply<K: Q8Kernels + ?Sized>(
        &self,
        k: &K,
        meter: &ScratchMeter,
        x: &mut [f32],
        rows: usize,
    ) -> Result<()> {
        let normed = norm_rows(meter, &self.norm, x)?;
        let mut mid = linear(k, meter, &self.ff1, &normed, rows)?;
        drop(normed);
        gelu_all(&mut mid)?;
        let out = linear(k, meter, &self.ff2, &mid, rows)?;
        drop(mid);
        for (v, a) in x.iter_mut().zip(out.iter()) {
            *v += a;
        }
        finite(x)
    }
}

/// Stage 1: every query attends every token of the memory.
#[derive(Clone, Debug, PartialEq)]
pub struct EvidenceRoute {
    /// The queries' norm.
    pub q_norm: AffineNorm,
    /// The memory's norm.
    pub m_norm: AffineNorm,
    /// The projections.
    pub attn: AttentionProjections,
    /// The feed-forward (`ff_norm`, `ff1`, `ff2`).
    pub ffn: FeedForward,
}

/// Stage 2: one pre-norm self-attention layer over the fields.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossFieldLayer {
    /// The norm before attention.
    pub norm1: AffineNorm,
    /// The projections.
    pub attn: AttentionProjections,
    /// The feed-forward (`norm2`, `ff1`, `ff2`).
    pub ffn: FeedForward,
}

impl CrossFieldLayer {
    pub(crate) fn check(&self, width: usize, ff: usize) -> Result<()> {
        check_norm(&self.norm1, width)?;
        self.attn.check(width)?;
        self.ffn.check(width, ff)
    }

    pub(crate) fn apply<K: Q8Kernels + ?Sized>(
        &self,
        k: &K,
        meter: &ScratchMeter,
        width: usize,
        heads: usize,
        fields: &mut [f32],
        n: usize,
    ) -> Result<()> {
        let hd = width.checked_div(heads).ok_or(EncoderError::Shape)?;
        let scale = 1.0 / prim::sqrt(ops::count(hd));
        let normed = norm_rows(meter, &self.norm1, fields)?;
        let q_all = linear(k, meter, &self.attn.q_proj, &normed, n)?;
        let k_all = linear(k, meter, &self.attn.k_proj, &normed, n)?;
        let v_all = linear(k, meter, &self.attn.v_proj, &normed, n)?;
        drop(normed);
        let mut ctx = meter.take(mul(n, width)?, 0.0_f32)?;
        let mut probs = meter.take(n, 0.0_f32)?;
        for q in 0..n {
            for head in 0..heads {
                let query = row(row(&q_all, q, width)?, head, hd)?;
                for (j, prob) in probs.iter_mut().enumerate() {
                    *prob = ops::dot(query, row(row(&k_all, j, width)?, head, hd)?) * scale;
                }
                k.softmax_slice(&mut probs)?;
                let values = v_all.get(mul(head, hd)?..).ok_or(EncoderError::Shape)?;
                let out = row_mut(row_mut(&mut ctx, q, width)?, head, hd)?;
                k.attn_weighted_sum_head(&probs, values, width, 0, out)?;
            }
        }
        drop((q_all, k_all, v_all, probs));
        let out = linear(k, meter, &self.attn.o_proj, &ctx, n)?;
        drop(ctx);
        for (v, a) in fields.iter_mut().zip(out.iter()) {
            *v += a;
        }
        drop(out);
        finite(fields)?;
        self.ffn.apply(k, meter, fields, n)
    }
}

/// The joint field head's parameters, as [`JointFieldHead::new`] takes
/// them.
#[derive(Clone, Debug, PartialEq)]
pub struct JointFieldParts {
    /// The states' norm, `[hidden]`.
    pub in_norm: AffineNorm,
    /// `[D, hidden]` with a bias.
    pub mem_proj: LinearLayer,
    /// `[D, hidden]` with a bias.
    pub global_proj: LinearLayer,
    /// `[11, D]`, row-major.
    pub field_queries: Vec<f32>,
    /// `[3, D]`, row-major.
    pub type_emb: Vec<f32>,
    /// Stage 1.
    pub evidence_route: EvidenceRoute,
    /// Stage 2, [`CROSS_FIELD_LAYERS`] of them.
    pub cf_layers: Vec<CrossFieldLayer>,
    /// The fields' norm, `[D]`.
    pub field_norm: AffineNorm,
    /// `[11, D]`, row-major.
    pub readout_weight: Vec<f32>,
    /// `[11]`.
    pub readout_bias: Vec<f32>,
}

/// The joint field head, its shapes checked (the module's documentation).
#[derive(Clone, Debug, PartialEq)]
pub struct JointFieldHead {
    parts: JointFieldParts,
    hidden: usize,
    width: usize,
    heads: usize,
    ff: usize,
}

/// One fixed pass's results: the eleven logits, the memory, the normalized
/// fields and `global_d`. Every buffer stays counted by the pass's meter
/// while the pass lives, so a downstream head run with it is measured with it.
#[derive(Debug)]
pub struct JointPass<'m> {
    logits: Metered<'m, f32>,
    memory: Metered<'m, f32>,
    fields: Metered<'m, f32>,
    global_d: Metered<'m, f32>,
    seq_len: usize,
    width: usize,
}

impl JointPass<'_> {
    /// The eleven logits, in [`CANONICAL_FIELDS`]' order.
    #[must_use]
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// `V1`'s three logits.
    #[must_use]
    pub fn v1_logits(&self) -> &[f32] {
        self.logits.get(..V1_FIELDS).unwrap_or_default()
    }

    /// `A2`'s eight logits.
    #[must_use]
    pub fn a2_logits(&self) -> &[f32] {
        self.logits.get(V1_FIELDS..).unwrap_or_default()
    }

    /// The memory, `[seq_len, D]`.
    #[must_use]
    pub fn memory(&self) -> &[f32] {
        &self.memory
    }

    /// The normalized fields, `[11, D]`.
    #[must_use]
    pub fn fields(&self) -> &[f32] {
        &self.fields
    }

    /// `V1`'s normalized fields, `[3, D]`: what the `FiLM` X-Ray head reads.
    #[must_use]
    pub fn v1_fields(&self) -> &[f32] {
        self.fields
            .get(..V1_FIELDS.saturating_mul(self.width))
            .unwrap_or_default()
    }

    /// `global_d`, `[D]`.
    #[must_use]
    pub fn global_d(&self) -> &[f32] {
        &self.global_d
    }

    /// The tokens it read.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// The head's width `D`.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }
}

/// The scratch, in bytes, one [`JointFieldHead`] pass and one
/// [`crate::xray::FiLMHybridStage3XRayHead`] pass over it hold at once on
/// `threads` workers: `seq_len` tokens (`L`) of `hidden` (`H`), a head
/// `width` (`D`) wide with `heads` (`n`) heads and an `ff`-wide
/// feed-forward, an X-Ray `bottleneck` (`b`), `B = min(L, ROW_BLOCK)` tokens
/// a worker's block and `Q = 11`. The memory (`4LD`) is held throughout;
/// on top of it the passes' phases hold, one after another:
///
/// * the memory's rows: each worker's block, `B (5H + 4D + 4)`;
/// * routing's rows (`S = D + nQ` values a token): `global_d`, the queries
///   and their projections, `4D + 8QD + 4LS`, and each worker's block of
///   keys and values, `B (17D + 4)`;
/// * routing's weighted sums: the rows, the queries and the context,
///   `4D + 8QD + 4LS`, and each worker's probabilities, `4L`;
/// * the field stage and `global_d`'s: buffers of the eleven fields and of
///   one token (`small` below);
/// * the X-Ray head: the live pass outputs (`4D + 4QD + 4Q`), its fields and
///   output (`12D + 12L`), and each worker's block,
///   `B (4H + 4b + 8D + max(H, b, D) + 4 max(b, D, 3) + 16)`.
///
/// With one worker the largest phase is what a pass holds at its peak, and
/// a [`ScratchMeter`] measures exactly this figure at the released shape
/// (the tests hold the two equal); with more, each worker's block is
/// counted once for each worker, an upper bound. The inputs (the final
/// states) and the parameters are not scratch.
#[must_use]
#[allow(
    clippy::many_single_char_names,
    reason = "the documentation's notation: L, H, D, b, Q, t, and m and a for the two saturating operations"
)]
pub fn scratch_bound(
    seq_len: usize,
    hidden: usize,
    width: usize,
    heads: usize,
    ff: usize,
    bottleneck: usize,
    threads: usize,
) -> usize {
    // Saturating: a bound past `usize` is `usize::MAX`, never a wrap.
    let m = usize::saturating_mul;
    let a = usize::saturating_add;
    let (l, h, d, b, q) = (seq_len, hidden, width, bottleneck, JOINT_FIELDS);
    let t = threads.max(1);
    let block = l.min(ROW_BLOCK);
    let memory = m(m(l, d), 4);
    let stride = a(d, m(heads, q));
    let rows = m(m(l, stride), 4);
    let qd = m(q, d);
    let fields = a(m(d, 4), m(qd, 8));
    let memory_pass = m(t, m(block, a(a(m(h, 5), m(d, 4)), 4)));
    let routing = a(a(fields, rows), m(t, m(block, a(m(d, 17), 4))));
    let weighted = a(a(fields, rows), m(t, m(l, 4)));
    let qff = m(q, ff);
    let small = a(
        a(m(d, 4), m(qd, 4)),
        [
            a(m(qd, 21), m(q, 4)),
            a(a(m(qd, 5), m(qff, 8)), m(q, 4)),
            a(a(m(qd, 8), m(qff, 5)), m(q, 4)),
            m(h, 8),
            a(a(m(h, 5), m(d, 8)), 4),
        ]
        .into_iter()
        .max()
        .unwrap_or(0),
    );
    let pass_held = a(a(m(d, 4), m(qd, 4)), m(q, 4));
    let xray_worker = [
        m(h, 4),
        m(b, 4),
        m(d, 8),
        h.max(b).max(d),
        m(b.max(d).max(V1_FIELDS), 4),
        16,
    ]
    .into_iter()
    .fold(0, a);
    let xray = a(
        pass_held,
        a(a(m(d, 12), m(l, 12)), m(t, m(block, xray_worker))),
    );
    let phases = [memory_pass, routing, weighted, small, xray];
    a(memory, phases.into_iter().max().unwrap_or(0))
}

impl JointFieldHead {
    /// A head of these parameters with `heads` attention heads, every shape
    /// checked against `in_norm`'s width (`hidden`) and `mem_proj`'s rows
    /// (`D`).
    ///
    /// # Errors
    ///
    /// `Shape` for a parameter of the wrong size, a layer without its bias,
    /// a head count that does not divide `D`, or not [`CROSS_FIELD_LAYERS`]
    /// cross-field layers; `Bound` past `MAX_DIMENSION`; `NonfiniteWeight`
    /// for a NaN or infinite parameter or epsilon.
    pub fn new(parts: JointFieldParts, heads: usize) -> Result<JointFieldHead> {
        let hidden = parts.in_norm.weight.len();
        let width = parts.mem_proj.rows();
        let ff = parts.evidence_route.ffn.ff1.rows();
        if [hidden, width, ff].iter().any(|d| *d > MAX_DIMENSION) {
            return Err(EncoderError::Bound);
        }
        if hidden == 0
            || width == 0
            || heads == 0
            || !width.is_multiple_of(heads)
            || parts.cf_layers.len() != CROSS_FIELD_LAYERS
        {
            return Err(EncoderError::Shape);
        }
        check_norm(&parts.in_norm, hidden)?;
        check_linear(&parts.mem_proj, width, hidden)?;
        check_linear(&parts.global_proj, width, hidden)?;
        check_values(&parts.field_queries, mul(JOINT_FIELDS, width)?)?;
        check_values(&parts.type_emb, mul(FIELD_TYPES, width)?)?;
        let route = &parts.evidence_route;
        check_norm(&route.q_norm, width)?;
        check_norm(&route.m_norm, width)?;
        route.attn.check(width)?;
        route.ffn.check(width, ff)?;
        for layer in &parts.cf_layers {
            check_norm(&layer.norm1, width)?;
            layer.attn.check(width)?;
            layer.ffn.check(width, ff)?;
        }
        check_norm(&parts.field_norm, width)?;
        check_values(&parts.readout_weight, mul(JOINT_FIELDS, width)?)?;
        check_values(&parts.readout_bias, JOINT_FIELDS)?;
        Ok(JointFieldHead {
            parts,
            hidden,
            width,
            heads,
            ff,
        })
    }

    /// The head of a checkpoint written by the trainer's
    /// `export_q8_safetensors`: every tensor named as there (`in_norm`,
    /// `mem_proj`, `global_proj`, `field_queries`, `type_emb.weight`,
    /// `evidence_route.*`, `cf_layers.{0,1}.*`, `field_norm`,
    /// `readout_weight`, `readout_bias`), each linear layer `I8` with its
    /// `.weight.q8_scale` or binary32, every other tensor binary32, every
    /// tensor read; its widths from the tensors' shapes and `heads` from the
    /// caller (a checkpoint does not say it; the trained head's is
    /// [`JOINT_HEADS`]).
    ///
    /// # Errors
    ///
    /// `Safetensors` for a file the reader refuses, a tensor missing
    /// (`Missing`), of another type (`WrongDtype`) or held beside the ones
    /// read (`Layout`); the pairing's refusals ([`check_q8_pairs`]); `Shape`
    /// for a tensor of the wrong shape; as [`JointFieldHead::new`].
    pub fn from_safetensors(bytes: &[u8], heads: usize) -> Result<JointFieldHead> {
        JointFieldHead::from_safetensors_with_mode(bytes, heads, WeightLoadMode::Auto)
    }

    /// [`JointFieldHead::from_safetensors`] enforcing `mode`
    /// (`WeightLoadMode::Q8Only` during `RedeyeQ8` card admission).
    ///
    /// # Errors
    ///
    /// As [`JointFieldHead::from_safetensors`], plus float linear weights
    /// refused under `Q8Only`.
    pub fn from_safetensors_with_mode(
        bytes: &[u8],
        heads: usize,
        mode: WeightLoadMode,
    ) -> Result<JointFieldHead> {
        let set = ShardSet::single(bytes).map_err(EncoderError::Safetensors)?;
        check_q8_pairs(&set)?;
        let mut r = HeadReader::with_mode(&set, mode);
        let head = r.joint(heads)?;
        r.finish()?;
        Ok(head)
    }

    /// The joint head and the dynamic option head of one checkpoint that
    /// holds both (a `JointSchemaV1` head file), every tensor of the file
    /// read by one or the other, as [`JointFieldHead::from_safetensors`]
    /// and [`DynamicOptionHead::from_safetensors`] read them.
    ///
    /// # Errors
    ///
    /// As those two, and `Shape` for a dynamic head whose widths are not
    /// the joint head's.
    pub fn with_dynamic_from_safetensors(
        bytes: &[u8],
        heads: usize,
    ) -> Result<(JointFieldHead, DynamicOptionHead)> {
        JointFieldHead::with_dynamic_from_safetensors_with_mode(bytes, heads, WeightLoadMode::Auto)
    }

    /// [`JointFieldHead::with_dynamic_from_safetensors`] enforcing `mode`
    /// (`WeightLoadMode::Q8Only` during `RedeyeQ8` card admission).
    ///
    /// # Errors
    ///
    /// As [`JointFieldHead::with_dynamic_from_safetensors`], plus float linear
    /// weights refused under `Q8Only`.
    pub fn with_dynamic_from_safetensors_with_mode(
        bytes: &[u8],
        heads: usize,
        mode: WeightLoadMode,
    ) -> Result<(JointFieldHead, DynamicOptionHead)> {
        let set = ShardSet::single(bytes).map_err(EncoderError::Safetensors)?;
        check_q8_pairs(&set)?;
        let mut r = HeadReader::with_mode(&set, mode);
        let joint = r.joint(heads)?;
        let dynamic = r.dynamic()?;
        r.finish()?;
        if dynamic.hidden() != joint.hidden() || dynamic.width() != joint.width() {
            return Err(EncoderError::Shape);
        }
        Ok((joint, dynamic))
    }

    /// The width of a state it reads.
    #[must_use]
    pub const fn hidden(&self) -> usize {
        self.hidden
    }

    /// Its width `D`.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Its attention heads.
    #[must_use]
    pub const fn heads(&self) -> usize {
        self.heads
    }

    /// Its feed-forward width.
    #[must_use]
    pub const fn ff(&self) -> usize {
        self.ff
    }

    /// Its parameters.
    #[must_use]
    pub const fn parts(&self) -> &JointFieldParts {
        &self.parts
    }

    /// The fixed pass over `seq_len` rows of `hidden` states, Q8 sums
    /// through [`ScalarQ8`].
    ///
    /// # Errors
    ///
    /// As [`JointFieldHead::forward_with_q8`].
    pub fn forward(&self, hidden_states: &[f32], seq_len: usize) -> Result<JointPass<'static>> {
        self.forward_with_q8(hidden_states, seq_len, &ScalarQ8)
    }

    /// The fixed pass with every Q8 sum and attention product through `k`.
    ///
    /// # Errors
    ///
    /// `Kernel` from `k.enter()`, first; `EmptySequence` for no token,
    /// `SequenceTooLong` past `ENCODER_SEQ_MAX`, `Shape` unless
    /// `hidden_states` is `seq_len * hidden` values, `Nonfinite` for a NaN or
    /// infinite state, activation or logit; `Primitive` from GELU or `exp`;
    /// `Resource`.
    pub fn forward_with_q8<K: Q8Kernels + ?Sized>(
        &self,
        hidden_states: &[f32],
        seq_len: usize,
        k: &K,
    ) -> Result<JointPass<'static>> {
        self.forward_lanes(hidden_states, seq_len, k, &Inline, &UNMETERED)
    }

    /// [`JointFieldHead::forward_with_q8`] with its independent outputs
    /// spread over `exec`'s workers: the same bits for every thread count.
    ///
    /// # Errors
    ///
    /// As [`JointFieldHead::forward_with_q8`]; `Resource` when a worker
    /// cannot run.
    pub fn forward_with_exec<K: Q8Kernels + Sync + ?Sized, E: Executor + ?Sized>(
        &self,
        hidden_states: &[f32],
        seq_len: usize,
        k: &K,
        exec: &E,
    ) -> Result<JointPass<'static>> {
        self.forward_lanes(hidden_states, seq_len, k, &Spread(exec), &UNMETERED)
    }

    /// [`JointFieldHead::forward_with_exec`], every buffer of the pass taken
    /// from `meter`, the memory held there until the [`JointPass`] is
    /// dropped.
    ///
    /// # Errors
    ///
    /// As [`JointFieldHead::forward_with_exec`]; `ScratchBudget` for a
    /// buffer that would take the meter past its budget.
    pub fn forward_metered<'m, K: Q8Kernels + Sync + ?Sized, E: Executor + ?Sized>(
        &self,
        hidden_states: &[f32],
        seq_len: usize,
        k: &K,
        exec: &E,
        meter: &'m ScratchMeter,
    ) -> Result<JointPass<'m>> {
        self.forward_lanes(hidden_states, seq_len, k, &Spread(exec), meter)
    }

    fn admit(&self, hidden_states: &[f32], seq_len: usize) -> Result<()> {
        if seq_len == 0 {
            return Err(EncoderError::EmptySequence);
        }
        if seq_len > ENCODER_SEQ_MAX {
            return Err(EncoderError::SequenceTooLong {
                len: seq_len,
                limit: ENCODER_SEQ_MAX,
            });
        }
        if hidden_states.len() != mul(seq_len, self.hidden)? {
            return Err(EncoderError::Shape);
        }
        finite(hidden_states)
    }

    fn forward_lanes<'m, K: Q8Kernels + ?Sized, L: Lanes<K>>(
        &self,
        hidden_states: &[f32],
        seq_len: usize,
        k: &K,
        lanes: &L,
        meter: &'m ScratchMeter,
    ) -> Result<JointPass<'m>> {
        k.enter()?;
        self.admit(hidden_states, seq_len)?;
        let (h, d) = (self.hidden, self.width);
        let p = &self.parts;

        // 1-2: the memory, by token rows, a block of tokens at a time.
        let mut memory = meter.take(mul(seq_len, d)?, 0.0_f32)?;
        lanes.run(k, &mut memory, d, |k, first, run| {
            k.enter()?;
            let tokens = run.len().checked_div(d).ok_or(EncoderError::Shape)?;
            let block = tokens.min(ROW_BLOCK);
            let mut normed = meter.take(mul(block, h)?, 0.0_f32)?;
            let mut scratch = Scratch::for_layers(meter, &[&p.mem_proj], block)?;
            for (b, out) in run.chunks_mut(mul(ROW_BLOCK, d)?).enumerate() {
                let rows = out.len().checked_div(d).ok_or(EncoderError::Shape)?;
                let start = add(first, mul(b, ROW_BLOCK)?)?;
                for t in 0..rows {
                    let state = row(hidden_states, add(start, t)?, h)?;
                    norm_into(&p.in_norm, state, row_mut(&mut normed, t, h)?)?;
                }
                let xs = normed.get(..mul(rows, h)?).ok_or(EncoderError::Shape)?;
                scratch.run(k, &p.mem_proj, xs, rows, out)?;
            }
            Ok(())
        })?;

        // 3: the mean of the normalized states, ascending, then global_d.
        let global_d = {
            let mut sum = meter.take(h, 0.0_f32)?;
            let mut normed = meter.take(h, 0.0_f32)?;
            for i in 0..seq_len {
                norm_into(&p.in_norm, row(hidden_states, i, h)?, &mut normed)?;
                for (s, v) in sum.iter_mut().zip(normed.iter()) {
                    *s += v;
                }
            }
            let count = ops::count(seq_len);
            for s in sum.iter_mut() {
                *s /= count;
            }
            finite(&sum)?;
            drop(normed);
            linear(k, meter, &p.global_proj, &sum, 1)?
        };

        // 4: the queries.
        let mut queries = meter.take(mul(JOINT_FIELDS, d)?, 0.0_f32)?;
        for (q, kind) in CANONICAL_FIELD_TYPES.iter().enumerate() {
            let base = row(&p.field_queries, q, d)?;
            let kind = row(&p.type_emb, *kind, d)?;
            let out = row_mut(&mut queries, q, d)?;
            for (((o, b), t), g) in out.iter_mut().zip(base).zip(kind).zip(global_d.iter()) {
                *o = (b + t) + g;
            }
        }

        // 5-7.
        let fields = self.fields_of(
            k,
            lanes,
            meter,
            &mut queries,
            JOINT_FIELDS,
            &memory,
            seq_len,
        )?;
        drop(queries);

        // 8: the readout.
        let mut logits = meter.take(JOINT_FIELDS, 0.0_f32)?;
        for (q, slot) in logits.iter_mut().enumerate() {
            let bias = *p.readout_bias.get(q).ok_or(EncoderError::Shape)?;
            *slot = ops::dot(row(&fields, q, d)?, row(&p.readout_weight, q, d)?) + bias;
        }
        finite(&logits)?;
        Ok(JointPass {
            logits,
            memory,
            fields,
            global_d,
            seq_len,
            width: d,
        })
    }

    /// Steps 5 to 7 for `n` query rows (`queries`, consumed as the
    /// residual stream): evidence routing over `memory`, the cross-field
    /// layers over the `n` rows alone, and the field norm.
    #[allow(
        clippy::too_many_arguments,
        reason = "the queries, the memory, the backend, its lanes and the meter"
    )]
    fn fields_of<'m, K: Q8Kernels + ?Sized, L: Lanes<K>>(
        &self,
        k: &K,
        lanes: &L,
        meter: &'m ScratchMeter,
        queries: &mut [f32],
        n: usize,
        memory: &[f32],
        seq_len: usize,
    ) -> Result<Metered<'m, f32>> {
        let p = &self.parts;
        self.route(k, lanes, meter, queries, n, memory, seq_len)?;
        for layer in &p.cf_layers {
            self.cross_field(k, meter, layer, queries, n)?;
        }
        norm_rows(meter, &p.field_norm, queries)
    }

    /// Evidence routing of `n` queries (in place) over `seq_len` rows of
    /// `memory`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the queries, the memory, the backend, its lanes and the meter"
    )]
    fn route<K: Q8Kernels + ?Sized, L: Lanes<K>>(
        &self,
        k: &K,
        lanes: &L,
        meter: &ScratchMeter,
        queries: &mut [f32],
        n: usize,
        memory: &[f32],
        seq_len: usize,
    ) -> Result<()> {
        let route = &self.parts.evidence_route;
        let (d, heads) = (self.width, self.heads);
        let hd = d.checked_div(heads).ok_or(EncoderError::Shape)?;
        let scale = 1.0 / prim::sqrt(ops::count(hd));
        let q_buf = {
            let normed = norm_rows(meter, &route.q_norm, queries)?;
            linear(k, meter, &route.attn.q_proj, &normed, n)?
        };
        // Each token's row: its value (`d`), then its score for every
        // `(query, head)`, query-major.
        let units = mul(n, heads)?;
        let stride = add(d, units)?;
        let mut rows = meter.take(mul(seq_len, stride)?, 0.0_f32)?;
        let q_all: &[f32] = &q_buf;
        lanes.run(k, &mut rows, stride, |k, first, run| {
            k.enter()?;
            let tokens = run.len().checked_div(stride).ok_or(EncoderError::Shape)?;
            let block = tokens.min(ROW_BLOCK);
            let cells = mul(block, d)?;
            let mut normed = meter.take(cells, 0.0_f32)?;
            let mut keys = meter.take(cells, 0.0_f32)?;
            let mut values = meter.take(cells, 0.0_f32)?;
            let mut scratch =
                Scratch::for_layers(meter, &[&route.attn.k_proj, &route.attn.v_proj], block)?;
            for (b, out) in run.chunks_mut(mul(ROW_BLOCK, stride)?).enumerate() {
                let count = out.len().checked_div(stride).ok_or(EncoderError::Shape)?;
                let start = add(first, mul(b, ROW_BLOCK)?)?;
                let used = mul(count, d)?;
                for t in 0..count {
                    let m = row(memory, add(start, t)?, d)?;
                    norm_into(&route.m_norm, m, row_mut(&mut normed, t, d)?)?;
                }
                let xs = normed.get(..used).ok_or(EncoderError::Shape)?;
                let key_rows = keys.get_mut(..used).ok_or(EncoderError::Shape)?;
                scratch.run(k, &route.attn.k_proj, xs, count, key_rows)?;
                let value_rows = values.get_mut(..used).ok_or(EncoderError::Shape)?;
                scratch.run(k, &route.attn.v_proj, xs, count, value_rows)?;
                for (t, slot) in out.chunks_exact_mut(stride).enumerate() {
                    let (value, scores) = slot.split_at_mut(d);
                    value.copy_from_slice(row(&values, t, d)?);
                    let key = row(&keys, t, d)?;
                    for (unit, score) in scores.iter_mut().enumerate() {
                        let q = unit.checked_div(heads).ok_or(EncoderError::Shape)?;
                        let head = unit.checked_rem(heads).ok_or(EncoderError::Shape)?;
                        let query = row(row(q_all, q, d)?, head, hd)?;
                        *score = ops::dot(query, row(key, head, hd)?) * scale;
                    }
                }
            }
            Ok(())
        })?;
        // Each `(query, head)`'s softmax over the tokens and weighted sum of
        // their values, ascending.
        drop(q_buf);
        let mut ctx = meter.take(mul(n, d)?, 0.0_f32)?;
        let token_rows: &[f32] = &rows;
        lanes.run(k, &mut ctx, hd, |k, first, run| {
            k.enter()?;
            let mut probs = meter.take(seq_len, 0.0_f32)?;
            for (offset, out) in run.chunks_exact_mut(hd).enumerate() {
                let unit = add(first, offset)?;
                let head = unit.checked_rem(heads).ok_or(EncoderError::Shape)?;
                let column = add(d, unit)?;
                for (j, prob) in probs.iter_mut().enumerate() {
                    *prob = *token_rows
                        .get(add(mul(j, stride)?, column)?)
                        .ok_or(EncoderError::Shape)?;
                }
                k.softmax_slice(&mut probs)?;
                let values = token_rows
                    .get(mul(head, hd)?..)
                    .ok_or(EncoderError::Shape)?;
                k.attn_weighted_sum_head(&probs, values, stride, 0, out)?;
            }
            Ok(())
        })?;
        drop(rows);
        let out = linear(k, meter, &route.attn.o_proj, &ctx, n)?;
        drop(ctx);
        for (v, a) in queries.iter_mut().zip(out.iter()) {
            *v += a;
        }
        drop(out);
        finite(queries)?;
        route.ffn.apply(k, meter, queries, n)
    }

    /// One cross-field layer over `n` fields, in place.
    fn cross_field<K: Q8Kernels + ?Sized>(
        &self,
        k: &K,
        meter: &ScratchMeter,
        layer: &CrossFieldLayer,
        fields: &mut [f32],
        n: usize,
    ) -> Result<()> {
        layer.apply(k, meter, self.width, self.heads, fields, n)
    }
}

/// The isolated dynamic option head's parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicOptionParts {
    /// `[D, hidden]` with a bias: a question's vector to the head's width.
    pub question_proj: LinearLayer,
    /// `[D, hidden]` with a bias: an option's vector to the head's width.
    pub option_proj: LinearLayer,
    /// `[D, 4 * D]` with a bias.
    pub option_scorer_0: LinearLayer,
    /// `[1, D]` with a bias.
    pub option_scorer_2: LinearLayer,
}

/// The dynamic option head (`JointSchemaV1`), isolated from the fixed
/// fields (the module's documentation).
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicOptionHead {
    parts: DynamicOptionParts,
    hidden: usize,
    width: usize,
}

impl DynamicOptionHead {
    /// A head of these parameters, checked against `question_proj`'s shape
    /// (`[D, hidden]`).
    ///
    /// # Errors
    ///
    /// `Shape` for a layer of another shape or without its bias, `Bound`
    /// past `MAX_DIMENSION`.
    pub fn new(parts: DynamicOptionParts) -> Result<DynamicOptionHead> {
        let (width, hidden) = (parts.question_proj.rows(), parts.question_proj.cols());
        if width > MAX_DIMENSION || hidden > MAX_DIMENSION {
            return Err(EncoderError::Bound);
        }
        check_linear(&parts.question_proj, width, hidden)?;
        check_linear(&parts.option_proj, width, hidden)?;
        check_linear(&parts.option_scorer_0, width, mul(width, 4)?)?;
        check_linear(&parts.option_scorer_2, 1, width)?;
        Ok(DynamicOptionHead {
            parts,
            hidden,
            width,
        })
    }

    /// The head of a checkpoint (`question_proj`, `option_proj`,
    /// `option_scorer_0`, `option_scorer_2`, each with its bias), every
    /// tensor read, as [`JointFieldHead::from_safetensors`] reads a layer.
    ///
    /// # Errors
    ///
    /// As [`JointFieldHead::from_safetensors`] and [`DynamicOptionHead::new`].
    pub fn from_safetensors(bytes: &[u8]) -> Result<DynamicOptionHead> {
        DynamicOptionHead::from_safetensors_with_mode(bytes, WeightLoadMode::Auto)
    }

    /// [`DynamicOptionHead::from_safetensors`] enforcing `mode`.
    ///
    /// # Errors
    ///
    /// As [`DynamicOptionHead::from_safetensors`], plus float linear weights
    /// refused under `Q8Only`.
    pub fn from_safetensors_with_mode(
        bytes: &[u8],
        mode: WeightLoadMode,
    ) -> Result<DynamicOptionHead> {
        let set = ShardSet::single(bytes).map_err(EncoderError::Safetensors)?;
        check_q8_pairs(&set)?;
        let mut r = HeadReader::with_mode(&set, mode);
        let head = r.dynamic()?;
        r.finish()?;
        Ok(head)
    }

    /// The width of a question's or an option's vector.
    #[must_use]
    pub const fn hidden(&self) -> usize {
        self.hidden
    }

    /// Its width `D`.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Its parameters.
    #[must_use]
    pub const fn parts(&self) -> &DynamicOptionParts {
        &self.parts
    }

    /// Every option's score, `[questions, options]` row-major, for
    /// `questions` rows of `question_vecs` and, for each question, `options`
    /// rows of `option_vecs` (`[questions, options, hidden]`), over the
    /// fixed pass `pass` of `joint`; Q8 sums through `k`.
    ///
    /// # Errors
    ///
    /// As [`DynamicOptionHead::score_options_with_exec`].
    pub fn score_options_with_q8<K: Q8Kernels + ?Sized>(
        &self,
        joint: &JointFieldHead,
        pass: &JointPass<'_>,
        question_vecs: &[f32],
        option_vecs: &[f32],
        options: usize,
        k: &K,
    ) -> Result<Vec<f32>> {
        self.score_lanes(
            joint,
            pass,
            question_vecs,
            option_vecs,
            options,
            k,
            &Inline,
            &UNMETERED,
        )
    }

    /// [`DynamicOptionHead::score_options_with_q8`] with the routing's
    /// independent outputs spread over `exec`'s workers: the same bits for
    /// every thread count. `pass` is only read.
    ///
    /// # Errors
    ///
    /// `Kernel` from `k.enter()`, first; `Shape` for a fixed head of another
    /// width or a pass of another head's width, questions or options not
    /// whole rows of `hidden`, or no question or no option; `Bound` for more
    /// questions than `ENCODER_HEAD_OUTPUTS_MAX` or more options than
    /// `ENCODER_OPTIONS_MAX`; `Nonfinite` for a NaN or infinite input,
    /// activation or score; `Primitive`; `Resource`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the fixed head and its pass, the questions, the options, the backend and the executor"
    )]
    pub fn score_options_with_exec<K: Q8Kernels + Sync + ?Sized, E: Executor + ?Sized>(
        &self,
        joint: &JointFieldHead,
        pass: &JointPass<'_>,
        question_vecs: &[f32],
        option_vecs: &[f32],
        options: usize,
        k: &K,
        exec: &E,
    ) -> Result<Vec<f32>> {
        self.score_lanes(
            joint,
            pass,
            question_vecs,
            option_vecs,
            options,
            k,
            &Spread(exec),
            &UNMETERED,
        )
    }

    /// [`DynamicOptionHead::score_options_with_exec`], every buffer taken from
    /// `meter` alongside `pass`.
    ///
    /// # Errors
    ///
    /// As [`DynamicOptionHead::score_options_with_exec`]; `ScratchBudget` past
    /// `meter`'s budget.
    #[allow(
        clippy::too_many_arguments,
        reason = "the fixed head and its pass, the questions, the options, the backend, the executor and the meter"
    )]
    pub fn score_options_metered<K: Q8Kernels + Sync + ?Sized, E: Executor + ?Sized>(
        &self,
        joint: &JointFieldHead,
        pass: &JointPass<'_>,
        question_vecs: &[f32],
        option_vecs: &[f32],
        options: usize,
        k: &K,
        exec: &E,
        meter: &ScratchMeter,
    ) -> Result<Vec<f32>> {
        self.score_lanes(
            joint,
            pass,
            question_vecs,
            option_vecs,
            options,
            k,
            &Spread(exec),
            meter,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the fixed head and its pass, the questions, the options, the backend, its lanes and the meter"
    )]
    fn score_lanes<K: Q8Kernels + ?Sized, L: Lanes<K>>(
        &self,
        joint: &JointFieldHead,
        pass: &JointPass<'_>,
        question_vecs: &[f32],
        option_vecs: &[f32],
        options: usize,
        k: &K,
        lanes: &L,
        meter: &ScratchMeter,
    ) -> Result<Vec<f32>> {
        k.enter()?;
        let (h, d) = (self.hidden, self.width);
        if joint.width() != d || pass.width() != d || joint.hidden() != h {
            return Err(EncoderError::Shape);
        }
        let questions = question_vecs
            .len()
            .checked_div(h)
            .ok_or(EncoderError::Shape)?;
        if questions == 0
            || options == 0
            || question_vecs.len() != mul(questions, h)?
            || option_vecs.len() != mul(mul(questions, options)?, h)?
        {
            return Err(EncoderError::Shape);
        }
        if questions > ENCODER_HEAD_OUTPUTS_MAX || options > ENCODER_OPTIONS_MAX {
            return Err(EncoderError::Bound);
        }
        finite(question_vecs)?;
        finite(option_vecs)?;
        let parts = &self.parts;
        let mut scores = meter.take(mul(questions, options)?, 0.0_f32)?;
        let four = mul(d, 4)?;
        // Route each question independently (`questions = 1`) so cross-field layers never
        // introduce cross-question interference when callers batch multiple dynamic questions.
        for q in 0..questions {
            let q_vec = question_vecs
                .get(mul(q, h)?..mul(add(q, 1)?, h)?)
                .ok_or(EncoderError::Shape)?;
            let mut q_dyn = linear(k, meter, &parts.question_proj, q_vec, 1)?;
            for (v, g) in q_dyn.iter_mut().zip(pass.global_d()) {
                *v += g;
            }
            let fields = joint.fields_of(
                k,
                lanes,
                meter,
                &mut q_dyn,
                1,
                pass.memory(),
                pass.seq_len(),
            )?;
            drop(q_dyn);
            let field = row(&fields, 0, d)?;
            let vecs = option_vecs
                .get(mul(mul(q, options)?, h)?..mul(mul(add(q, 1)?, options)?, h)?)
                .ok_or(EncoderError::Shape)?;
            let o = linear(k, meter, &parts.option_proj, vecs, options)?;
            let mut inter = meter.take(mul(options, four)?, 0.0_f32)?;
            for (o_row, slot) in o.chunks_exact(d).zip(inter.chunks_exact_mut(four)) {
                let (fs, rest) = slot.split_at_mut(d);
                let (os, rest) = rest.split_at_mut(d);
                let (products, gaps) = rest.split_at_mut(d);
                for (j, (fv, ov)) in field.iter().zip(o_row).enumerate() {
                    *fs.get_mut(j).ok_or(EncoderError::Shape)? = *fv;
                    *os.get_mut(j).ok_or(EncoderError::Shape)? = *ov;
                    *products.get_mut(j).ok_or(EncoderError::Shape)? = fv * ov;
                    *gaps.get_mut(j).ok_or(EncoderError::Shape)? = (fv - ov).abs();
                }
            }
            drop(o);
            drop(fields);
            let mut mid = linear(k, meter, &parts.option_scorer_0, &inter, options)?;
            drop(inter);
            gelu_all(&mut mid)?;
            let out = linear(k, meter, &parts.option_scorer_2, &mid, options)?;
            row_mut(&mut scores, q, options)?.copy_from_slice(&out);
        }
        finite(&scores)?;
        Ok(scores.into_vec())
    }
}

/// Reads a head's tensors by name from one shard, every tensor read once.
pub(crate) struct HeadReader<'s, 'a> {
    set: &'s ShardSet<'a>,
    mode: WeightLoadMode,
    read: Vec<String>,
}

impl<'s, 'a> HeadReader<'s, 'a> {
    pub(crate) fn with_mode(set: &'s ShardSet<'a>, mode: WeightLoadMode) -> HeadReader<'s, 'a> {
        HeadReader {
            set,
            mode,
            read: Vec::new(),
        }
    }

    fn note(&mut self, name: String) -> Result<()> {
        self.read
            .try_reserve(1)
            .map_err(|_| EncoderError::Resource)?;
        self.read.push(name);
        Ok(())
    }

    /// A tensor's shape, and that it is of one of `dtypes`.
    fn shape(&self, name: &str, dtypes: &[Dtype]) -> Result<&'s [usize]> {
        let t = self
            .set
            .tensor(name)
            .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
        if !dtypes.contains(&t.dtype()) {
            return Err(EncoderError::Safetensors(SafetensorsError::WrongDtype));
        }
        Ok(t.shape())
    }

    /// A binary32 tensor of `len` values in all (a vector or a matrix of
    /// the shape `shape`).
    pub(crate) fn values(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        if self.shape(name, &[Dtype::F32])? != shape {
            return Err(EncoderError::Shape);
        }
        let t = self
            .set
            .tensor(name)
            .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
        let values = t.to_f32().map_err(EncoderError::Safetensors)?;
        self.note(name.into())?;
        Ok(values)
    }

    /// `base.weight` and `base.bias`, binary32, `len` each, epsilon
    /// [`HEAD_NORM_EPS`].
    pub(crate) fn norm(&mut self, base: &str, len: usize) -> Result<AffineNorm> {
        let weight = name(&[base, ".weight"])?;
        let bias = name(&[base, ".bias"])?;
        if self.shape(&weight, &[Dtype::F32])? != [len]
            || self.shape(&bias, &[Dtype::F32])? != [len]
        {
            return Err(EncoderError::Shape);
        }
        let norm = AffineNorm {
            weight: load_vector(self.set, &weight, len)?,
            bias: load_vector(self.set, &bias, len)?,
            eps: HEAD_NORM_EPS,
        };
        self.note(weight)?;
        self.note(bias)?;
        Ok(norm)
    }

    /// The width of `base`'s norm, from its weight's shape.
    pub(crate) fn norm_width(&self, base: &str) -> Result<usize> {
        match *self.shape(&name(&[base, ".weight"])?, &[Dtype::F32])? {
            [len] => Ok(len),
            _ => Err(EncoderError::Shape),
        }
    }

    /// `base.weight` (`I8` with its scale, or binary32) and `base.bias`,
    /// its shape from the weight's.
    pub(crate) fn linear(&mut self, base: &str) -> Result<LinearLayer> {
        let weight = name(&[base, ".weight"])?;
        let bias = name(&[base, ".bias"])?;
        let [rows, cols] = *self.shape(&weight, &[Dtype::I8, Dtype::F32])? else {
            return Err(EncoderError::Shape);
        };
        if self.shape(&bias, &[Dtype::F32])? != [rows] {
            return Err(EncoderError::Shape);
        }
        let layer = load_linear_as(self.set, self.mode, &weight, Some(&bias), rows, cols)?;
        if layer.is_q8() {
            self.note(name(&[&weight, crate::encoder::Q8_SCALE_SUFFIX])?)?;
        }
        self.note(weight)?;
        self.note(bias)?;
        Ok(layer)
    }

    /// `base.weight` (`I8` with its scale, or binary32) with no bias, its shape from the weight's.
    pub(crate) fn linear_no_bias(&mut self, base: &str) -> Result<LinearLayer> {
        let weight = name(&[base, ".weight"])?;
        let [rows, cols] = *self.shape(&weight, &[Dtype::I8, Dtype::F32])? else {
            return Err(EncoderError::Shape);
        };
        let layer = load_linear_as(self.set, self.mode, &weight, None, rows, cols)?;
        if layer.is_q8() {
            self.note(name(&[&weight, crate::encoder::Q8_SCALE_SUFFIX])?)?;
        }
        self.note(weight)?;
        Ok(layer)
    }

    pub(crate) fn cross_field(&mut self, base: &str, width: usize) -> Result<CrossFieldLayer> {
        Ok(CrossFieldLayer {
            norm1: self.norm(&name(&[base, ".norm1"])?, width)?,
            attn: self.attention(base)?,
            ffn: self.ffn(base, ".norm2", width)?,
        })
    }

    fn attention(&mut self, base: &str) -> Result<AttentionProjections> {
        Ok(AttentionProjections {
            q_proj: self.linear(&name(&[base, ".q_proj"])?)?,
            k_proj: self.linear(&name(&[base, ".k_proj"])?)?,
            v_proj: self.linear(&name(&[base, ".v_proj"])?)?,
            o_proj: self.linear(&name(&[base, ".o_proj"])?)?,
        })
    }

    fn ffn(&mut self, base: &str, norm: &str, width: usize) -> Result<FeedForward> {
        Ok(FeedForward {
            norm: self.norm(&name(&[base, norm])?, width)?,
            ff1: self.linear(&name(&[base, ".ff1"])?)?,
            ff2: self.linear(&name(&[base, ".ff2"])?)?,
        })
    }

    fn joint(&mut self, heads: usize) -> Result<JointFieldHead> {
        let hidden = self.norm_width("in_norm")?;
        let in_norm = self.norm("in_norm", hidden)?;
        let mem_proj = self.linear("mem_proj")?;
        let global_proj = self.linear("global_proj")?;
        let width = mem_proj.rows();
        let field_queries = self.values("field_queries", &[JOINT_FIELDS, width])?;
        let type_emb = self.values("type_emb.weight", &[FIELD_TYPES, width])?;
        let evidence_route = EvidenceRoute {
            q_norm: self.norm("evidence_route.q_norm", width)?,
            m_norm: self.norm("evidence_route.m_norm", width)?,
            attn: self.attention("evidence_route")?,
            ffn: self.ffn("evidence_route", ".ff_norm", width)?,
        };
        let mut cf_layers = Vec::new();
        cf_layers
            .try_reserve_exact(CROSS_FIELD_LAYERS)
            .map_err(|_| EncoderError::Resource)?;
        for base in ["cf_layers.0", "cf_layers.1"] {
            cf_layers.push(CrossFieldLayer {
                norm1: self.norm(&name(&[base, ".norm1"])?, width)?,
                attn: self.attention(base)?,
                ffn: self.ffn(base, ".norm2", width)?,
            });
        }
        let field_norm = self.norm("field_norm", width)?;
        let readout_weight = self.values("readout_weight", &[JOINT_FIELDS, width])?;
        let readout_bias = self.values("readout_bias", &[JOINT_FIELDS])?;
        JointFieldHead::new(
            JointFieldParts {
                in_norm,
                mem_proj,
                global_proj,
                field_queries,
                type_emb,
                evidence_route,
                cf_layers,
                field_norm,
                readout_weight,
                readout_bias,
            },
            heads,
        )
    }

    fn dynamic(&mut self) -> Result<DynamicOptionHead> {
        DynamicOptionHead::new(DynamicOptionParts {
            question_proj: self.linear("question_proj")?,
            option_proj: self.linear("option_proj")?,
            option_scorer_0: self.linear("option_scorer_0")?,
            option_scorer_2: self.linear("option_scorer_2")?,
        })
    }

    /// Every tensor of the shard was read, none twice.
    pub(crate) fn finish(mut self) -> Result<()> {
        self.read.sort_unstable();
        let read = self.read.len();
        self.read.dedup();
        if self.read.len() != read || read != self.set.len() {
            return Err(EncoderError::Safetensors(SafetensorsError::Layout));
        }
        Ok(())
    }
}

/// The parts joined into one name.
pub(crate) fn name(parts: &[&str]) -> Result<String> {
    let len = parts
        .iter()
        .try_fold(0_usize, |n, p| n.checked_add(p.len()))
        .ok_or(EncoderError::Bound)?;
    let mut out = String::new();
    out.try_reserve_exact(len)
        .map_err(|_| EncoderError::Resource)?;
    for p in parts {
        out.push_str(p);
    }
    Ok(out)
}
