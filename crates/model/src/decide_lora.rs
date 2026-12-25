//! Isolated Packed Listwise Cross-Encoder + Decide-LoRA sidecar (`decide_lora.safetensors`).
//!
//! Loaded and verified against `SHA256SUMS` at kit admission so any tampered,
//! symlinked, hardlinked, or unpinned sidecar fails closed immediately; applied
//! exclusively by `redeye decide` (and daemon `DECIDE`) and never applied by
//! `scan`, `xray`, `mcp-proxy`, or `hook`, guaranteeing 0-ULP isolation on all
//! fixed `V1`/`A2`/`X-Ray` heads.
//!
//! 100% `#![no_std]`, `#![forbid(unsafe_code)]`, zero external dependencies, and
//! 0-ULP bit-identical across every SIMD backend and thread count.

extern crate alloc;

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use redeye_core::bounds::encoder::{ENCODER_OPTIONS_MAX, ENCODER_SEQ_MAX};
use redeye_core::bounds::runtime::MAX_DIMENSION;

use crate::encoder::{AffineNorm, EncoderConfig, EncoderError, WeightLoadMode, check_q8_pairs};
use crate::joint_head::{
    CrossFieldLayer, HeadReader, JOINT_SCRATCH_BUDGET, check_linear, check_linear_no_bias,
    check_norm, gelu_all, linear, name, norm_rows, row,
};
use crate::ops;
use crate::prim;
use crate::quant_i8::{LinearLayer, Q8Kernels};
use crate::safetensors::ShardSet;
use crate::scratch::ScratchMeter;

type Result<T> = core::result::Result<T, EncoderError>;

static UNMETERED: ScratchMeter = ScratchMeter::unbounded();

fn finite(values: &[f32]) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(EncoderError::Nonfinite)
    }
}

fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(EncoderError::Bound)
}

/// Maximum permitted `LoRA` rank admitted by a `decide_lora.safetensors` sidecar.
pub const MAX_LORA_RANK: usize = 128;

/// Maximum packed token length for a single `state_sees_no_questions` forward pass
/// (shared state `S` plus multiple isolated questions `Q_0..Q_{M-1}`), pinned to
/// [`ENCODER_SEQ_MAX`] so every packed chunk is admitted by [`PackedSpanReadoutHead::score_spans_metered`].
pub const PACKED_SHARED_SEQ_MAX: usize = ENCODER_SEQ_MAX;

/// Maximum number of questions packed into a single `state_sees_no_questions` pass.
pub const SHARED_STATE_MAX_QUESTIONS: usize = 64;

/// Framing and attention layout expected by a `decide_lora.safetensors` sidecar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecideLayoutKind {
    /// Legacy single-question Q-first bidirectional layout (`meta.layout_version` absent or `0.0`).
    LegacyBidirectional,
    /// Shared-state S-first `state_sees_no_questions` block-sparse layout (`meta.layout_version == 1.0`).
    ///
    /// Shared context `S` occupies `[0..state_len)` and attends only to itself; each
    /// question `Q_m` occupies `[start_m..marks[m])` with `RoPE` positions restarting
    /// at `state_len` and attends only to `[0..state_len) ∪ [start_m..marks[m])`.
    /// Guarantees 0-ULP non-interference across questions, ordering, and chunk splits.
    SharedStateNoQuestions,
}

/// Block-sparse `state_sees_no_questions` layout descriptor for one packed forward pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedStateLayout {
    /// Number of leading tokens belonging to the shared context `S` (`>= 1`).
    pub state_len: usize,
    /// Strictly increasing exclusive end indices for each question `Q_0..Q_{M-1}`,
    /// with `state_len < marks[0]` and `*marks.last() == seq_len`.
    pub marks: Vec<usize>,
}

impl SharedStateLayout {
    /// Validate this layout against `seq_len` and `max_seq_len`, returning the
    /// maximum logical `RoPE` position count `max_m(state_len + len(Q_m))`.
    ///
    /// # Errors
    ///
    /// `Shape` on empty/non-monotonic marks or mismatched `seq_len`; `Bound`
    /// when `seq_len > PACKED_SHARED_SEQ_MAX`, `marks.len() > SHARED_STATE_MAX_QUESTIONS`,
    /// or any question's logical span `state_len + len(Q_m)` exceeds `max_seq_len`.
    pub fn validate(&self, seq_len: usize, max_seq_len: usize) -> Result<usize> {
        if self.state_len == 0 || self.marks.is_empty() || seq_len == 0 {
            return Err(EncoderError::Shape);
        }
        if seq_len > PACKED_SHARED_SEQ_MAX || self.marks.len() > SHARED_STATE_MAX_QUESTIONS {
            return Err(EncoderError::Bound);
        }
        if self.state_len > max_seq_len {
            return Err(EncoderError::Bound);
        }
        let mut prev = self.state_len;
        let mut max_pos = self.state_len;
        for &end in &self.marks {
            if end <= prev || end > seq_len {
                return Err(EncoderError::Shape);
            }
            let q_len = end.checked_sub(prev).ok_or(EncoderError::Shape)?;
            let logical = self
                .state_len
                .checked_add(q_len)
                .ok_or(EncoderError::Bound)?;
            if logical > max_seq_len {
                return Err(EncoderError::Bound);
            }
            if logical > max_pos {
                max_pos = logical;
            }
            prev = end;
        }
        if prev != seq_len {
            return Err(EncoderError::Shape);
        }
        Ok(max_pos)
    }

    /// Return the segment `(start_m, end_m)` containing token index `idx >= state_len`.
    #[must_use]
    pub fn question_segment(&self, idx: usize) -> Option<(usize, usize)> {
        if idx < self.state_len {
            return None;
        }
        let mut start = self.state_len;
        for &end in &self.marks {
            if idx < end {
                return Some((start, end));
            }
            start = end;
        }
        None
    }

    /// Build the logical `RoPE` position IDs for every token in `0..seq_len`.
    ///
    /// # Errors
    ///
    /// `Shape` / `Bound` if invalid, or `Resource` on allocation failure.
    pub fn position_ids(&self, seq_len: usize) -> Result<Vec<usize>> {
        let mut pos = Vec::new();
        pos.try_reserve_exact(seq_len)
            .map_err(|_| EncoderError::Resource)?;
        for i in 0..self.state_len {
            pos.push(i);
        }
        let mut start = self.state_len;
        for &end in &self.marks {
            let q_len = end.checked_sub(start).ok_or(EncoderError::Shape)?;
            for off in 0..q_len {
                pos.push(self.state_len.checked_add(off).ok_or(EncoderError::Bound)?);
            }
            start = end;
        }
        if pos.len() != seq_len {
            return Err(EncoderError::Shape);
        }
        Ok(pos)
    }
}

/// Number of exact integer-deterministic symbolic copy-pointer features per option.
pub const SYMBOLIC_COPY_FEATURES: usize = 10;

/// One transformer layer's isolated low-rank `LoRA` matrices (no bias).
#[derive(Clone, Debug, PartialEq)]
pub struct EncoderLayerLora {
    /// `[rank, hidden]` shared input projection for `query_b`, `key_b`, `value_b`.
    pub qkv_a: LinearLayer,
    /// `[hidden, rank]`.
    pub query_b: LinearLayer,
    /// `[hidden, rank]`.
    pub key_b: LinearLayer,
    /// `[hidden, rank]`.
    pub value_b: LinearLayer,
    /// `[rank, hidden]` attention output low-rank input.
    pub output_a: LinearLayer,
    /// `[hidden, rank]` attention output low-rank output.
    pub output_b: LinearLayer,
    /// `[rank, hidden]` shared MLP input projection for `gate_b`, `up_b`.
    pub wi_a: LinearLayer,
    /// `[intermediate, rank]`.
    pub gate_b: LinearLayer,
    /// `[intermediate, rank]`.
    pub up_b: LinearLayer,
    /// `[rank, intermediate]` MLP down low-rank input.
    pub down_a: LinearLayer,
    /// `[hidden, rank]` MLP down low-rank output.
    pub down_b: LinearLayer,
}

impl EncoderLayerLora {
    fn check(&self, rank: usize, hidden: usize, inter: usize) -> Result<()> {
        check_linear_no_bias(&self.qkv_a, rank, hidden)?;
        check_linear_no_bias(&self.query_b, hidden, rank)?;
        check_linear_no_bias(&self.key_b, hidden, rank)?;
        check_linear_no_bias(&self.value_b, hidden, rank)?;
        check_linear_no_bias(&self.output_a, rank, hidden)?;
        check_linear_no_bias(&self.output_b, hidden, rank)?;
        check_linear_no_bias(&self.wi_a, rank, hidden)?;
        check_linear_no_bias(&self.gate_b, inter, rank)?;
        check_linear_no_bias(&self.up_b, inter, rank)?;
        check_linear_no_bias(&self.down_a, rank, inter)?;
        check_linear_no_bias(&self.down_b, hidden, rank)
    }
}

/// Complete per-layer isolated `LoRA` adapter applied only on `redeye decide`.
#[derive(Clone, Debug, PartialEq)]
pub struct EncoderLora {
    /// `LoRA` scaling factor (`alpha / rank`), finite and strictly positive.
    pub scale: f32,
    /// Uniform `LoRA` rank across all layers (`1..=MAX_LORA_RANK`).
    pub rank: usize,
    /// One low-rank block per transformer layer (`len == cfg.num_layers`).
    pub layers: Vec<EncoderLayerLora>,
}

impl EncoderLora {
    /// Validate that every layer and matrix dimension matches `cfg`.
    ///
    /// # Errors
    ///
    /// `NonfiniteWeight` for invalid `scale`; `Bound` for rank outside
    /// `1..=MAX_LORA_RANK`; `Shape` for layer count or matrix shape mismatch.
    pub fn check_for_config(&self, cfg: &EncoderConfig) -> Result<()> {
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err(EncoderError::NonfiniteWeight);
        }
        if self.rank == 0 || self.rank > MAX_LORA_RANK {
            return Err(EncoderError::Bound);
        }
        if self.layers.len() != cfg.num_layers {
            return Err(EncoderError::Shape);
        }
        for layer in &self.layers {
            layer.check(self.rank, cfg.hidden_size, cfg.intermediate_size)?;
        }
        Ok(())
    }
}

/// Parameters of the listwise span + symbolic copy-pointer readout head.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedSpanReadoutParts {
    /// `[hidden]` `LayerNorm` over contextualized packed encoder states.
    pub span_norm: AffineNorm,
    /// `[1, hidden]` attentive span pooling weight.
    pub attn_w: LinearLayer,
    /// `[width, 3 * hidden]` fuses `[mean_pool, attn_pool, cls]`.
    pub proj: LinearLayer,
    /// `[width, 10]` first symbolic copy-pointer projection.
    pub sym_proj_0: LinearLayer,
    /// `[width, width]` second symbolic copy-pointer projection.
    pub sym_proj_2: LinearLayer,
    /// Listwise cross-option self-attention layer across all `K` options.
    pub cf: CrossFieldLayer,
    /// `[width]` output `LayerNorm` before final scorer MLP.
    pub out_norm: AffineNorm,
    /// `[width, width]` scorer hidden linear.
    pub scorer_0: LinearLayer,
    /// `[1, width]` scorer logit linear.
    pub scorer_2: LinearLayer,
}

/// Validated listwise span + symbolic copy-pointer readout head.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedSpanReadoutHead {
    parts: PackedSpanReadoutParts,
    hidden: usize,
    width: usize,
    heads: usize,
    ff: usize,
}

impl PackedSpanReadoutHead {
    /// Construct and validate a readout head against `hidden` and `heads`.
    ///
    /// # Errors
    ///
    /// `Shape` or `Bound` or `NonfiniteWeight` on invalid shapes/weights.
    pub fn new(parts: PackedSpanReadoutParts, heads: usize) -> Result<Self> {
        let hidden = parts.span_norm.weight.len();
        let width = parts.proj.rows();
        let ff = parts.cf.ffn.ff1.rows();
        if [hidden, width, ff]
            .iter()
            .any(|&d| d == 0 || d > MAX_DIMENSION)
        {
            return Err(EncoderError::Bound);
        }
        if heads == 0 || !width.is_multiple_of(heads) {
            return Err(EncoderError::Shape);
        }
        check_norm(&parts.span_norm, hidden)?;
        check_linear(&parts.attn_w, 1, hidden)?;
        check_linear(&parts.proj, width, mul(hidden, 3)?)?;
        check_linear(&parts.sym_proj_0, width, SYMBOLIC_COPY_FEATURES)?;
        check_linear(&parts.sym_proj_2, width, width)?;
        parts.cf.check(width, ff)?;
        check_norm(&parts.out_norm, width)?;
        check_linear(&parts.scorer_0, width, width)?;
        check_linear(&parts.scorer_2, 1, width)?;
        Ok(Self {
            parts,
            hidden,
            width,
            heads,
            ff,
        })
    }

    /// Hidden width of the encoder states it reads.
    #[must_use]
    pub const fn hidden(&self) -> usize {
        self.hidden
    }

    /// Internal width `D`.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Attention head count of the listwise `CrossFieldLayer`.
    #[must_use]
    pub const fn heads(&self) -> usize {
        self.heads
    }

    /// Feed-forward width of the listwise `CrossFieldLayer`.
    #[must_use]
    pub const fn ff(&self) -> usize {
        self.ff
    }

    /// Score `spans.len()` packed options (`2..=ENCODER_OPTIONS_MAX`) from
    /// contextualized encoder `states` (`[seq_len, hidden]`) and their exact
    /// 10-scalar symbolic copy-pointer features `sym_vecs`.
    ///
    /// # Errors
    ///
    /// `Kernel`, `Shape`, `Bound`, `Nonfinite`, `Primitive`, `Resource`, `ScratchBudget`.
    #[allow(
        clippy::too_many_lines,
        reason = "sequential 0-ULP readout pass over span mean/attn pools, symbolic MLP, and CrossFieldLayer"
    )]
    pub fn score_spans_metered<K: Q8Kernels + ?Sized>(
        &self,
        states: &[f32],
        seq_len: usize,
        spans: &[(usize, usize)],
        sym_vecs: &[[f32; SYMBOLIC_COPY_FEATURES]],
        k: &K,
        meter: &ScratchMeter,
    ) -> Result<Vec<f32>> {
        k.enter()?;
        let opt_count = spans.len();
        if seq_len == 0 || opt_count < 2 || sym_vecs.len() != opt_count {
            return Err(EncoderError::Shape);
        }
        if seq_len > ENCODER_SEQ_MAX || opt_count > ENCODER_OPTIONS_MAX {
            return Err(EncoderError::Bound);
        }
        if states.len() != mul(seq_len, self.hidden)? {
            return Err(EncoderError::Shape);
        }
        finite(states)?;
        for sv in sym_vecs {
            finite(sv)?;
        }
        for &(start, end) in spans {
            if start >= end || end > seq_len {
                return Err(EncoderError::Shape);
            }
        }

        let h = self.hidden;
        let d = self.width;
        let hn = norm_rows(meter, &self.parts.span_norm, states)?;
        let cls_h = row(&hn, 0, h)?;
        let tok_scores = linear(k, meter, &self.parts.attn_w, &hn, seq_len)?;

        // Build `[opt_count, 3 * hidden]` = `[mean_pool, attn_pool, cls_h]`
        let cat_width = mul(h, 3)?;
        let mut cat = meter.take(mul(opt_count, cat_width)?, 0.0_f32)?;
        let mut span_probs = Vec::new();
        for (opt_idx, &(start, end)) in spans.iter().enumerate() {
            let span_len = end.checked_sub(start).ok_or(EncoderError::Shape)?;
            let inv_len = 1.0_f32 / ops::count(span_len);
            let dst_base = mul(opt_idx, cat_width)?;

            // Deterministic 0..span_len mean pool
            let mean_dst = cat
                .get_mut(dst_base..dst_base.checked_add(h).ok_or(EncoderError::Bound)?)
                .ok_or(EncoderError::Shape)?;
            for t in start..end {
                let src = row(&hn, t, h)?;
                for (acc, &val) in mean_dst.iter_mut().zip(src) {
                    *acc += val;
                }
            }
            for acc in mean_dst.iter_mut() {
                *acc *= inv_len;
            }

            // Attentive span pool over `start..end`
            span_probs.clear();
            span_probs
                .try_reserve(span_len)
                .map_err(|_| EncoderError::Resource)?;
            let slice = tok_scores.get(start..end).ok_or(EncoderError::Shape)?;
            span_probs.extend_from_slice(slice);
            k.softmax_slice(&mut span_probs)?;

            let attn_start = dst_base.checked_add(h).ok_or(EncoderError::Bound)?;
            let attn_end = attn_start.checked_add(h).ok_or(EncoderError::Bound)?;
            let attn_dst = cat
                .get_mut(attn_start..attn_end)
                .ok_or(EncoderError::Shape)?;
            for (rel_t, &w) in span_probs.iter().enumerate() {
                let t = start.checked_add(rel_t).ok_or(EncoderError::Bound)?;
                let src = row(&hn, t, h)?;
                for (acc, &val) in attn_dst.iter_mut().zip(src) {
                    *acc += w * val;
                }
            }

            // CLS copy
            let cls_start = attn_end;
            let cls_end = cls_start.checked_add(h).ok_or(EncoderError::Bound)?;
            let cls_dst = cat.get_mut(cls_start..cls_end).ok_or(EncoderError::Shape)?;
            cls_dst.copy_from_slice(cls_h);
        }
        drop((tok_scores, hn));
        finite(&cat)?;

        let mut u = linear(k, meter, &self.parts.proj, &cat, opt_count)?;
        drop(cat);

        // Flatten `[opt_count, 10]` symbolic copy-pointer vectors -> sym_proj_0 -> GELU -> sym_proj_2
        let mut sym_flat = meter.take(mul(opt_count, SYMBOLIC_COPY_FEATURES)?, 0.0_f32)?;
        for (i, sv) in sym_vecs.iter().enumerate() {
            let base = mul(i, SYMBOLIC_COPY_FEATURES)?;
            let dst = sym_flat
                .get_mut(
                    base..base
                        .checked_add(SYMBOLIC_COPY_FEATURES)
                        .ok_or(EncoderError::Bound)?,
                )
                .ok_or(EncoderError::Shape)?;
            dst.copy_from_slice(sv);
        }
        let mut sym_mid = linear(k, meter, &self.parts.sym_proj_0, &sym_flat, opt_count)?;
        drop(sym_flat);
        gelu_all(&mut sym_mid)?;
        let sym_emb = linear(k, meter, &self.parts.sym_proj_2, &sym_mid, opt_count)?;
        drop(sym_mid);

        for (uv, sv) in u.iter_mut().zip(sym_emb.iter()) {
            *uv += *sv;
        }
        drop(sym_emb);
        finite(&u)?;

        // Listwise cross-option self-attention + output norm + scorer MLP
        self.parts
            .cf
            .apply(k, meter, d, self.heads, &mut u, opt_count)?;
        let normed = norm_rows(meter, &self.parts.out_norm, &u)?;
        drop(u);
        let mut h0 = linear(k, meter, &self.parts.scorer_0, &normed, opt_count)?;
        drop(normed);
        gelu_all(&mut h0)?;
        let scores = linear(k, meter, &self.parts.scorer_2, &h0, opt_count)?;
        drop(h0);
        finite(&scores)?;

        let mut out = Vec::new();
        out.try_reserve_exact(opt_count)
            .map_err(|_| EncoderError::Resource)?;
        out.extend_from_slice(&scores);
        Ok(out)
    }

    /// Unmetered convenience wrapper around [`Self::score_spans_metered`].
    ///
    /// # Errors
    ///
    /// As [`Self::score_spans_metered`].
    pub fn score_spans<K: Q8Kernels + ?Sized>(
        &self,
        states: &[f32],
        seq_len: usize,
        spans: &[(usize, usize)],
        sym_vecs: &[[f32; SYMBOLIC_COPY_FEATURES]],
        k: &K,
    ) -> Result<Vec<f32>> {
        self.score_spans_metered(states, seq_len, spans, sym_vecs, k, &UNMETERED)
    }
}

/// Complete isolated Decide-LoRA sidecar loaded from `decide_lora.safetensors`.
#[derive(Clone, Debug, PartialEq)]
pub struct DecideLoraSidecar {
    /// Per-layer isolated `LoRA` matrices.
    pub lora: EncoderLora,
    /// Listwise span + symbolic copy-pointer readout head.
    pub readout: PackedSpanReadoutHead,
    /// Framing and attention layout declared by `meta.layout_version`.
    pub layout: DecideLayoutKind,
}

impl DecideLoraSidecar {
    /// Load and strictly validate `decide_lora.safetensors` against `cfg` and
    /// `mode` (`WeightLoadMode::Q8Only` for admitted `RedeyeQ8` kits).
    ///
    /// Every tensor in the file must be consumed (`r.finish()?`), refusing
    /// extra, missing, mismatched, or non-Q8 linear tensors fail-closed.
    ///
    /// # Errors
    ///
    /// `Safetensors`, `Missing`, `WrongDtype`, `Layout`, `Shape`, `Bound`,
    /// `NonfiniteWeight`.
    pub fn from_safetensors_with_mode(
        bytes: &[u8],
        cfg: &EncoderConfig,
        readout_heads: usize,
        mode: WeightLoadMode,
    ) -> Result<Self> {
        let set = ShardSet::single(bytes).map_err(EncoderError::Safetensors)?;
        check_q8_pairs(&set)?;
        let mut r = HeadReader::with_mode(&set, mode);

        let scale_vec = r.values("meta.lora_scale", &[1])?;
        let scale = *scale_vec.first().ok_or(EncoderError::Shape)?;
        let layout = if set.tensor("meta.layout_version").is_some() {
            let lv = r.values("meta.layout_version", &[1])?;
            let raw = *lv.first().ok_or(EncoderError::Shape)?;
            if raw.to_bits() == 0.0_f32.to_bits() {
                DecideLayoutKind::LegacyBidirectional
            } else if raw.to_bits() == 1.0_f32.to_bits() {
                DecideLayoutKind::SharedStateNoQuestions
            } else {
                return Err(EncoderError::Shape);
            }
        } else {
            DecideLayoutKind::LegacyBidirectional
        };

        let mut layers = Vec::new();
        layers
            .try_reserve_exact(cfg.num_layers)
            .map_err(|_| EncoderError::Resource)?;
        let mut rank = 0_usize;
        let mut prefix = String::new();
        for idx in 0..cfg.num_layers {
            prefix.clear();
            let _ = write!(&mut prefix, "lora.layers.{idx}");
            let qkv_a = r.linear_no_bias(&name(&[&prefix, ".qkv_a"])?)?;
            if idx == 0 {
                rank = qkv_a.rows();
            }
            let query_b = r.linear_no_bias(&name(&[&prefix, ".query_b"])?)?;
            let key_b = r.linear_no_bias(&name(&[&prefix, ".key_b"])?)?;
            let value_b = r.linear_no_bias(&name(&[&prefix, ".value_b"])?)?;
            let output_a = r.linear_no_bias(&name(&[&prefix, ".output_a"])?)?;
            let output_b = r.linear_no_bias(&name(&[&prefix, ".output_b"])?)?;
            let wi_a = r.linear_no_bias(&name(&[&prefix, ".wi_a"])?)?;
            let gate_b = r.linear_no_bias(&name(&[&prefix, ".gate_b"])?)?;
            let up_b = r.linear_no_bias(&name(&[&prefix, ".up_b"])?)?;
            let down_a = r.linear_no_bias(&name(&[&prefix, ".down_a"])?)?;
            let down_b = r.linear_no_bias(&name(&[&prefix, ".down_b"])?)?;
            layers.push(EncoderLayerLora {
                qkv_a,
                query_b,
                key_b,
                value_b,
                output_a,
                output_b,
                wi_a,
                gate_b,
                up_b,
                down_a,
                down_b,
            });
        }
        let lora = EncoderLora {
            scale,
            rank,
            layers,
        };
        lora.check_for_config(cfg)?;

        let span_norm = r.norm("readout.span_norm", cfg.hidden_size)?;
        let attn_w = r.linear("readout.attn_w")?;
        let proj = r.linear("readout.proj")?;
        let width = proj.rows();
        let sym_proj_0 = r.linear("readout.sym_proj.0")?;
        let sym_proj_2 = r.linear("readout.sym_proj.2")?;
        let cf = r.cross_field("readout.cf", width)?;
        let out_norm = r.norm("readout.out_norm", width)?;
        let scorer_0 = r.linear("readout.scorer_0")?;
        let scorer_2 = r.linear("readout.scorer_2")?;
        r.finish()?;

        let readout = PackedSpanReadoutHead::new(
            PackedSpanReadoutParts {
                span_norm,
                attn_w,
                proj,
                sym_proj_0,
                sym_proj_2,
                cf,
                out_norm,
                scorer_0,
                scorer_2,
            },
            readout_heads,
        )?;

        Ok(Self {
            lora,
            readout,
            layout,
        })
    }

    /// Scratch budget used when scoring one packed decision sequence.
    #[must_use]
    pub const fn scratch_budget() -> usize {
        JOINT_SCRATCH_BUDGET
    }
}

/// Maximum content token budget (`doc_rem`) and header token cap (`header_cap`)
/// available inside one [`pack_decision_tokens`] bidirectional sequence.
///
/// Mirrors [`pack_decision_tokens`] exactly so callers can plan covering
/// windows over long documents without silent truncation.
///
/// # Errors
///
/// `Shape` if `options_ids.len() < 2` or `max_len < 64`; `Bound` if
/// `options_ids.len() > ENCODER_OPTIONS_MAX`, `max_len > ENCODER_SEQ_MAX`,
/// or the packed options exceed `max_len`.
pub fn legacy_decision_doc_budget(
    header_len: usize,
    opt_prefix_len: usize,
    options_ids: &[&[u32]],
    doc_prefix_len: usize,
    max_len: usize,
    max_opt_toks: usize,
) -> Result<(usize, usize)> {
    let k = options_ids.len();
    if k < 2 || max_len < 64 {
        return Err(EncoderError::Shape);
    }
    if k > ENCODER_OPTIONS_MAX || max_len > ENCODER_SEQ_MAX {
        return Err(EncoderError::Bound);
    }
    let header_cap = 96_usize.min(max_len.checked_div(3).unwrap_or(0));
    let header_take = header_len.min(header_cap);
    let reserve_doc = if max_len >= 512 {
        280
    } else {
        max_len.checked_div(4).unwrap_or(0)
    };
    let avail_for_opts = max_len
        .saturating_sub(header_take)
        .saturating_sub(reserve_doc);
    let per_opt_slot = avail_for_opts.checked_div(k).unwrap_or(0);
    let min_opt = if max_len < 512 {
        1
    } else if k > 16 {
        6
    } else {
        16
    };
    let opt_cap = max_opt_toks.min(
        per_opt_slot
            .saturating_sub(opt_prefix_len)
            .saturating_sub(1)
            .max(min_opt),
    );

    let mut used = 2_usize.saturating_add(header_take);
    for &raw_opt in options_ids {
        let o_len = raw_opt.len().min(opt_cap).max(1);
        let needed = opt_prefix_len.saturating_add(o_len).saturating_add(1);
        if used
            .saturating_add(needed)
            .saturating_add(doc_prefix_len)
            .saturating_add(2)
            > max_len
        {
            return Err(EncoderError::Bound);
        }
        used = used.saturating_add(needed);
    }
    let doc_rem = max_len
        .saturating_sub(used)
        .saturating_sub(doc_prefix_len)
        .saturating_sub(1);
    Ok((doc_rem, header_cap))
}

/// Output of [`pack_decision_tokens`]: one bidirectional sequence containing
/// header, every option with its exact span, and document content.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedDecisionSequence {
    /// Complete packed token IDs (`[CLS] ... [SEP]`, length `<= max_len`).
    pub token_ids: Vec<u32>,
    /// Inclusive-start / exclusive-end token spans `(start, end)` for each option.
    pub spans: Vec<(usize, usize)>,
    /// Truncated content token IDs actually placed into `token_ids` (for symbolic copy features).
    pub doc_ids: Vec<u32>,
    /// Truncated option token IDs actually placed into `token_ids` (for symbolic copy features).
    pub opt_ids: Vec<Vec<u32>>,
}

/// Pack header, options, and document content into ONE bounded sequence
/// (`len <= max_len`), strictly mirroring Python `pack_decision_sequence` across
/// all cardinalities `2..=64` and lengths `64..=2048`.
///
/// # Errors
///
/// `Shape` if `options.len() < 2` or `max_len < 64`; `Bound` if `options.len() > ENCODER_OPTIONS_MAX`;
/// `Resource` on allocation failure.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "explicit token pieces keep framing 100% pure and tokenizer-independent"
)]
pub fn pack_decision_tokens(
    cls_id: u32,
    sep_id: u32,
    header_ids: &[u32],
    opt_prefix_ids: &[u32],
    options_ids: &[&[u32]],
    doc_prefix_ids: &[u32],
    content_ids: &[u32],
    max_len: usize,
    max_opt_toks: usize,
) -> Result<PackedDecisionSequence> {
    let k = options_ids.len();
    if k < 2 || max_len < 64 {
        return Err(EncoderError::Shape);
    }
    if k > ENCODER_OPTIONS_MAX || max_len > ENCODER_SEQ_MAX {
        return Err(EncoderError::Bound);
    }
    let header_take = header_ids
        .len()
        .min(96_usize.min(max_len.checked_div(3).unwrap_or(0)));
    let reserve_doc = if max_len >= 512 {
        280
    } else {
        max_len.checked_div(4).unwrap_or(0)
    };
    let avail_for_opts = max_len
        .saturating_sub(header_take)
        .saturating_sub(reserve_doc);
    let per_opt_slot = avail_for_opts.checked_div(k).unwrap_or(0);
    let min_opt = if max_len < 512 {
        1
    } else if k > 16 {
        6
    } else {
        16
    };
    let opt_cap = max_opt_toks.min(
        per_opt_slot
            .saturating_sub(opt_prefix_ids.len())
            .saturating_sub(1)
            .max(min_opt),
    );

    let mut token_ids = Vec::new();
    token_ids
        .try_reserve(max_len)
        .map_err(|_| EncoderError::Resource)?;
    token_ids.push(cls_id);
    if let Some(hslice) = header_ids.get(..header_take) {
        token_ids.extend_from_slice(hslice);
    }
    token_ids.push(sep_id);

    let mut spans = Vec::new();
    spans
        .try_reserve_exact(k)
        .map_err(|_| EncoderError::Resource)?;
    let mut opt_ids = Vec::new();
    opt_ids
        .try_reserve_exact(k)
        .map_err(|_| EncoderError::Resource)?;

    for &raw_opt in options_ids {
        let take = raw_opt.len().min(opt_cap);
        let mut o_toks = Vec::new();
        o_toks
            .try_reserve_exact(take.max(1))
            .map_err(|_| EncoderError::Resource)?;
        if take == 0 {
            o_toks.push(sep_id);
        } else if let Some(s) = raw_opt.get(..take) {
            o_toks.extend_from_slice(s);
        }
        // Guard overall sequence ceiling so even extreme K stays strictly <= max_len.
        let needed = opt_prefix_ids
            .len()
            .saturating_add(o_toks.len())
            .saturating_add(1);
        if token_ids
            .len()
            .saturating_add(needed)
            .saturating_add(doc_prefix_ids.len())
            .saturating_add(2)
            > max_len
        {
            return Err(EncoderError::Bound);
        }
        let start = token_ids.len();
        token_ids.extend_from_slice(opt_prefix_ids);
        token_ids.extend_from_slice(&o_toks);
        let end = token_ids.len();
        token_ids.push(sep_id);
        spans.push((start, end));
        opt_ids.push(o_toks);
    }

    let rem = max_len
        .saturating_sub(token_ids.len())
        .saturating_sub(doc_prefix_ids.len())
        .saturating_sub(1);
    let doc_take = content_ids.len().min(rem);
    let mut doc_ids = Vec::new();
    doc_ids
        .try_reserve_exact(doc_take)
        .map_err(|_| EncoderError::Resource)?;
    if let Some(s) = content_ids.get(..doc_take) {
        doc_ids.extend_from_slice(s);
    }
    token_ids.extend_from_slice(doc_prefix_ids);
    token_ids.extend_from_slice(&doc_ids);
    token_ids.push(sep_id);

    Ok(PackedDecisionSequence {
        token_ids,
        spans,
        doc_ids,
        opt_ids,
    })
}

/// Per-question span and symbolic copy metadata inside a [`PackedSharedStateChunk`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedSharedQuestionMeta {
    /// Index of this question in the caller's original question slice.
    pub question_index: usize,
    /// Absolute token spans `(start, end)` inside `chunk.token_ids` for each option `0..K`.
    pub spans: Vec<(usize, usize)>,
    /// Truncated option token IDs placed into `chunk.token_ids` (for symbolic copy features).
    pub opt_ids: Vec<Vec<u32>>,
}

/// One packed `state_sees_no_questions` multi-question chunk `[S | Q_a | ... | Q_b]`
/// ready for a single shared-state forward pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedSharedStateChunk {
    /// Complete packed token IDs (`len <= PACKED_SHARED_SEQ_MAX`).
    pub token_ids: Vec<u32>,
    /// Block-sparse layout (`state_len`, `marks`) with `marks.len() == questions.len()`.
    pub layout: SharedStateLayout,
    /// Truncated document tokens placed inside `S` (identical across all chunks).
    pub doc_ids: Vec<u32>,
    /// Per-question span/option metadata in chunk order.
    pub questions: Vec<PackedSharedQuestionMeta>,
}

/// Maximum content token budget (`doc_rem`) and state-prefix token cap
/// (`prefix_cap`) available inside one `state_sees_no_questions` shared state `S`.
///
/// Mirrors [`pack_shared_state_chunks`] exactly so callers can plan covering
/// windows over long documents without silent truncation.
///
/// # Errors
///
/// `Shape` if `max_seq_len < 64`; `Bound` if `max_seq_len > ENCODER_SEQ_MAX`.
pub fn shared_state_doc_budget(
    state_prefix_len: usize,
    max_seq_len: usize,
) -> Result<(usize, usize)> {
    if max_seq_len < 64 {
        return Err(EncoderError::Shape);
    }
    if max_seq_len > ENCODER_SEQ_MAX {
        return Err(EncoderError::Bound);
    }
    let state_cap = max_seq_len.checked_div(2).unwrap_or(32).clamp(32, 640);
    let state_body_cap = state_cap.saturating_sub(2);
    let prefix_cap = state_body_cap.min(96);
    let prefix_take = state_prefix_len.min(prefix_cap);
    let doc_rem = state_body_cap.saturating_sub(prefix_take);
    Ok((doc_rem, prefix_cap))
}

/// Pack ONE shared context state `S` (`[CLS] <state_prefix> <content> [SEP]`) and
/// `M` independent questions `Q_0..Q_{M-1}` into one or more
/// `state_sees_no_questions` chunks (`len <= PACKED_SHARED_SEQ_MAX`, every
/// `state_len + len(Q_m) <= max_seq_len`).
///
/// The shared state `S` budget depends solely on `max_seq_len` (never on `M`, `K`,
/// or question ordering), guaranteeing exact 0-ULP non-interference across
/// single-question vs. multi-question calls, reordering, and chunk splits.
///
/// # Errors
///
/// `Shape` if `questions.is_empty()`, any question has `< 2` options, or
/// `max_seq_len < 64`; `Bound` if `max_seq_len > ENCODER_SEQ_MAX`, any question
/// has `> ENCODER_OPTIONS_MAX` options, or a question cannot fit within
/// `max_seq_len - state_len`; `Resource` on allocation failure.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "explicit token slices keep shared-state framing 100% pure and tokenizer-independent"
)]
pub fn pack_shared_state_chunks(
    cls_id: u32,
    sep_id: u32,
    state_prefix_ids: &[u32],
    content_ids: &[u32],
    q_prefix_ids: &[u32],
    opt_prefix_ids: &[u32],
    questions: &[(&[u32], &[&[u32]])],
    max_seq_len: usize,
    max_opt_toks: usize,
) -> Result<Vec<PackedSharedStateChunk>> {
    if questions.is_empty() || max_seq_len < 64 {
        return Err(EncoderError::Shape);
    }
    if max_seq_len > ENCODER_SEQ_MAX {
        return Err(EncoderError::Bound);
    }

    // 1. Build shared context `S` strictly from `max_seq_len` alone (question-invariant!).
    let (doc_rem, prefix_cap) = shared_state_doc_budget(state_prefix_ids.len(), max_seq_len)?;
    let prefix_take = state_prefix_ids.len().min(prefix_cap);
    let doc_take = content_ids.len().min(doc_rem);

    let mut state_tokens = Vec::new();
    state_tokens
        .try_reserve_exact(2_usize.saturating_add(prefix_take).saturating_add(doc_take))
        .map_err(|_| EncoderError::Resource)?;
    state_tokens.push(cls_id);
    if let Some(ps) = state_prefix_ids.get(..prefix_take) {
        state_tokens.extend_from_slice(ps);
    }
    let mut doc_ids = Vec::new();
    doc_ids
        .try_reserve_exact(doc_take)
        .map_err(|_| EncoderError::Resource)?;
    if let Some(ds) = content_ids.get(..doc_take) {
        doc_ids.extend_from_slice(ds);
        state_tokens.extend_from_slice(ds);
    }
    state_tokens.push(sep_id);
    let state_len = state_tokens.len();

    // 2. Pack each question `Q_m` independently and greedily assemble chunks.
    let mut chunks: Vec<PackedSharedStateChunk> = Vec::new();
    let mut cur_tokens: Vec<u32> = Vec::new();
    let mut cur_marks: Vec<usize> = Vec::new();
    let mut cur_questions: Vec<PackedSharedQuestionMeta> = Vec::new();

    for (q_idx, &(q_ids, options_ids)) in questions.iter().enumerate() {
        let k = options_ids.len();
        if k < 2 {
            return Err(EncoderError::Shape);
        }
        if k > ENCODER_OPTIONS_MAX {
            return Err(EncoderError::Bound);
        }
        let q_limit = if k > 16 { 1024 } else { 640 };
        let q_budget = max_seq_len.saturating_sub(state_len).min(q_limit);
        let q_header_cap = q_budget.checked_div(4).unwrap_or(0).min(64);
        let q_take = q_ids
            .len()
            .min(q_header_cap.saturating_sub(q_prefix_ids.len()));
        let q_hdr_len = q_prefix_ids.len().saturating_add(q_take).saturating_add(1);
        if q_hdr_len >= q_budget {
            return Err(EncoderError::Bound);
        }
        let avail_for_opts = q_budget.saturating_sub(q_hdr_len);
        let per_opt_slot = avail_for_opts.checked_div(k).unwrap_or(0);
        let opt_cap = max_opt_toks.min(
            per_opt_slot
                .saturating_sub(opt_prefix_ids.len())
                .saturating_sub(1)
                .max(1),
        );

        let mut q_tokens = Vec::new();
        q_tokens
            .try_reserve(q_budget)
            .map_err(|_| EncoderError::Resource)?;
        q_tokens.extend_from_slice(q_prefix_ids);
        if let Some(qs) = q_ids.get(..q_take) {
            q_tokens.extend_from_slice(qs);
        }
        q_tokens.push(sep_id);

        let mut rel_spans = Vec::new();
        rel_spans
            .try_reserve_exact(k)
            .map_err(|_| EncoderError::Resource)?;
        let mut opt_ids = Vec::new();
        opt_ids
            .try_reserve_exact(k)
            .map_err(|_| EncoderError::Resource)?;

        for &raw_opt in options_ids {
            let take = raw_opt.len().min(opt_cap);
            let mut o_toks = Vec::new();
            o_toks
                .try_reserve_exact(take.max(1))
                .map_err(|_| EncoderError::Resource)?;
            if take == 0 {
                o_toks.push(sep_id);
            } else if let Some(s) = raw_opt.get(..take) {
                o_toks.extend_from_slice(s);
            }
            let needed = opt_prefix_ids
                .len()
                .saturating_add(o_toks.len())
                .saturating_add(1);
            if q_tokens.len().saturating_add(needed) > q_budget {
                return Err(EncoderError::Bound);
            }
            let start = q_tokens.len();
            q_tokens.extend_from_slice(opt_prefix_ids);
            q_tokens.extend_from_slice(&o_toks);
            let end = q_tokens.len();
            q_tokens.push(sep_id);
            rel_spans.push((start, end));
            opt_ids.push(o_toks);
        }

        if state_len.saturating_add(q_tokens.len()) > PACKED_SHARED_SEQ_MAX {
            return Err(EncoderError::Bound);
        }

        let need_flush = !cur_questions.is_empty()
            && (cur_tokens.len().saturating_add(q_tokens.len()) > PACKED_SHARED_SEQ_MAX
                || cur_questions.len() >= SHARED_STATE_MAX_QUESTIONS);
        if need_flush {
            let mut doc_copy = Vec::new();
            doc_copy
                .try_reserve_exact(doc_ids.len())
                .map_err(|_| EncoderError::Resource)?;
            doc_copy.extend_from_slice(&doc_ids);
            chunks.push(PackedSharedStateChunk {
                token_ids: core::mem::take(&mut cur_tokens),
                layout: SharedStateLayout {
                    state_len,
                    marks: core::mem::take(&mut cur_marks),
                },
                doc_ids: doc_copy,
                questions: core::mem::take(&mut cur_questions),
            });
        }
        if cur_tokens.is_empty() {
            cur_tokens
                .try_reserve(state_len.saturating_add(q_tokens.len()))
                .map_err(|_| EncoderError::Resource)?;
            cur_tokens.extend_from_slice(&state_tokens);
        }
        let base_offset = cur_tokens.len();
        cur_tokens
            .try_reserve(q_tokens.len())
            .map_err(|_| EncoderError::Resource)?;
        cur_tokens.extend_from_slice(&q_tokens);
        let mut abs_spans = Vec::new();
        abs_spans
            .try_reserve_exact(rel_spans.len())
            .map_err(|_| EncoderError::Resource)?;
        for (s, e) in rel_spans {
            abs_spans.push((
                base_offset.checked_add(s).ok_or(EncoderError::Bound)?,
                base_offset.checked_add(e).ok_or(EncoderError::Bound)?,
            ));
        }
        cur_marks.push(cur_tokens.len());
        cur_questions.push(PackedSharedQuestionMeta {
            question_index: q_idx,
            spans: abs_spans,
            opt_ids,
        });
    }

    if !cur_questions.is_empty() {
        chunks.push(PackedSharedStateChunk {
            token_ids: cur_tokens,
            layout: SharedStateLayout {
                state_len,
                marks: cur_marks,
            },
            doc_ids,
            questions: cur_questions,
        });
    }

    Ok(chunks)
}

/// Compute the 10 exact integer-deterministic `#![no_std]` symbolic copy-pointer
/// features for each option (strictly permutation-equivariant across options `0..K`
/// and 0-ULP bit-identical across architectures via [`prim::log1p`]).
///
/// Order of the 10 features per option:
/// `[all_uni, all_bi, d_uni, d_bi, d_tri, d_early, d_late, d_dual, d_miss, log1p(eff_cnt)/5]`.
///
/// # Errors
///
/// `Shape` if `opt_ids.is_empty()`, `Primitive` on certified `log1p` refusal,
/// `Resource` on allocation failure.
#[allow(
    clippy::too_many_lines,
    reason = "single-pass deterministic symbolic n-gram & cross-option uniqueness extractor"
)]
pub fn compute_symbolic_copy_vec_10(
    doc_ids: &[u32],
    opt_ids: &[Vec<u32>],
    special_ids: &[u32],
) -> Result<Vec<[f32; SYMBOLIC_COPY_FEATURES]>> {
    let k_count = opt_ids.len();
    if k_count == 0 {
        return Err(EncoderError::Shape);
    }
    let is_special = |tid: u32| special_ids.contains(&tid);

    let doc_len = doc_ids.len().max(1);
    let pos_denom = ops::count(doc_len.saturating_sub(1).max(1));

    let mut first_pos: BTreeMap<u32, f32> = BTreeMap::new();
    let mut last_pos: BTreeMap<u32, f32> = BTreeMap::new();
    let mut doc_bi: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut doc_tri: BTreeSet<(u32, u32, u32)> = BTreeSet::new();

    for (i, &tid) in doc_ids.iter().enumerate() {
        if !is_special(tid) {
            let p = ops::count(i) / pos_denom;
            first_pos.entry(tid).or_insert(p);
            last_pos.insert(tid, p);
        }
        if let Some(&t1) = doc_ids.get(i.saturating_add(1))
            && !is_special(tid)
            && !is_special(t1)
        {
            doc_bi.insert((tid, t1));
            if let Some(&t2) = doc_ids.get(i.saturating_add(2))
                && !is_special(t2)
            {
                doc_tri.insert((tid, t1, t2));
            }
        }
    }

    // Build per-option non-special token sequences & sets for symmetric cross-option uniqueness.
    let mut tok_opt_count: BTreeMap<u32, usize> = BTreeMap::new();
    let mut opt_clean: Vec<Vec<u32>> = Vec::new();
    opt_clean
        .try_reserve_exact(k_count)
        .map_err(|_| EncoderError::Resource)?;
    for raw in opt_ids {
        let mut seq = Vec::new();
        let mut uniq_set = BTreeSet::new();
        for &tid in raw {
            if !is_special(tid) {
                seq.push(tid);
                uniq_set.insert(tid);
            }
        }
        for tid in uniq_set {
            let entry = tok_opt_count.entry(tid).or_insert(0);
            *entry = entry.saturating_add(1);
        }
        opt_clean.push(seq);
    }

    let denom_other = ops::count(k_count.saturating_sub(1).max(1));
    let mut out = Vec::new();
    out.try_reserve_exact(k_count)
        .map_err(|_| EncoderError::Resource)?;

    for (k_idx, seq_k) in opt_clean.iter().enumerate() {
        let raw_len = opt_ids.get(k_idx).map_or(0, Vec::len);
        // Mirror Python `eff_m`: use content tokens if any, else fall back to raw length (all zeros).
        let n_k = seq_k.len();
        if n_k == 0 {
            let eff_cnt = ops::count(raw_len.max(1));
            let len_f = prim::log1p(eff_cnt).map_err(EncoderError::Primitive)? / 5.0_f32;
            out.push([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, len_f]);
            continue;
        }

        // Compute per-token features once for this option.
        let mut tok_feats: Vec<(f32, f32, f32, f32, f32, f32)> = Vec::new();
        tok_feats
            .try_reserve_exact(n_k)
            .map_err(|_| EncoderError::Resource)?;
        let mut any_distinct = false;
        for (j, &tid) in seq_k.iter().enumerate() {
            let f_opt = first_pos.get(&tid).copied();
            let l_opt = last_pos.get(&tid).copied();
            let in_uni = if f_opt.is_some() { 1.0_f32 } else { 0.0_f32 };
            let prev_ok = j
                .checked_sub(1)
                .and_then(|p| seq_k.get(p))
                .is_some_and(|&prev| doc_bi.contains(&(prev, tid)));
            let next_ok = seq_k
                .get(j.saturating_add(1))
                .is_some_and(|&nxt| doc_bi.contains(&(tid, nxt)));
            let in_bi = if prev_ok || next_ok { 1.0_f32 } else { 0.0_f32 };

            let tri_l = j
                .checked_sub(2)
                .and_then(|p2| Some((*seq_k.get(p2)?, *seq_k.get(j.checked_sub(1)?)?)))
                .is_some_and(|(a, b)| doc_tri.contains(&(a, b, tid)));
            let tri_m = j
                .checked_sub(1)
                .and_then(|p1| Some((*seq_k.get(p1)?, *seq_k.get(j.checked_add(1)?)?)))
                .is_some_and(|(a, c)| doc_tri.contains(&(a, tid, c)));
            let tri_r = seq_k
                .get(j.saturating_add(1))
                .zip(seq_k.get(j.saturating_add(2)))
                .is_some_and(|(&b, &c)| doc_tri.contains(&(tid, b, c)));
            let in_tri = if tri_l || tri_m || tri_r {
                1.0_f32
            } else {
                0.0_f32
            };

            let f_pos = f_opt.unwrap_or(-1.0_f32);
            let l_pos = l_opt.unwrap_or(-1.0_f32);
            let other_cnt = tok_opt_count
                .get(&tid)
                .copied()
                .unwrap_or(1)
                .saturating_sub(1);
            let uniq = if k_count > 1 {
                1.0_f32 - (ops::count(other_cnt) / denom_other)
            } else {
                1.0_f32
            };
            if uniq >= 0.75_f32 {
                any_distinct = true;
            }
            tok_feats.push((in_uni, in_bi, in_tri, f_pos, l_pos, uniq));
        }

        let eff_cnt = ops::count(n_k);
        let mut all_uni = 0.0_f32;
        let mut all_bi = 0.0_f32;
        let mut d_cnt = 0_usize;
        let mut d_uni = 0.0_f32;
        let mut d_bi = 0.0_f32;
        let mut d_tri = 0.0_f32;
        let mut d_early = 0.0_f32;
        let mut d_late = 0.0_f32;
        let mut d_dual = 0.0_f32;
        let mut d_miss = 0.0_f32;

        for &(u, bi, tri, fp, lp, uniq) in &tok_feats {
            all_uni += u;
            all_bi += bi;
            if !any_distinct || uniq >= 0.75_f32 {
                d_cnt = d_cnt.saturating_add(1);
                d_uni += u;
                d_bi += bi;
                d_tri += tri;
                if (0.0_f32..0.35_f32).contains(&fp) {
                    d_early += 1.0_f32;
                }
                if lp >= 0.35_f32 {
                    d_late += 1.0_f32;
                }
                if (0.0_f32..0.35_f32).contains(&fp) && lp >= 0.35_f32 {
                    d_dual += 1.0_f32;
                }
                if u < 0.5_f32 {
                    d_miss += 1.0_f32;
                }
            }
        }
        let d_denom = ops::count(d_cnt.max(1));
        let len_f = prim::log1p(eff_cnt).map_err(EncoderError::Primitive)? / 5.0_f32;

        out.push([
            all_uni / eff_cnt,
            all_bi / eff_cnt,
            d_uni / d_denom,
            d_bi / d_denom,
            d_tri / d_denom,
            d_early / d_denom,
            d_late / d_denom,
            d_dual / d_denom,
            d_miss / d_denom,
            len_f,
        ]);
    }
    Ok(out)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_precision_loss,
    reason = "unit tests report failures via panics"
)]
mod tests {
    use super::*;
    use crate::encoder::{
        EncoderArch, EncoderConfig, EncoderLayer, EncoderModel, EncoderWeights,
        RedeyeBaseLayerNorms, RedeyeBaseNorms,
    };
    use crate::exec::Serial;
    use crate::joint_head::{AttentionProjections, FeedForward};
    use crate::quant_i8::{LinearLayer, ScalarQ8};
    use alloc::vec;

    fn tiny_cfg() -> EncoderConfig {
        EncoderConfig {
            arch: EncoderArch::RedeyeBaseV1,
            vocab_size: 32,
            hidden_size: 8,
            num_layers: 2,
            num_heads: 2,
            head_dim: 4,
            intermediate_size: 16,
            max_seq_len: 64,
            norm_eps: 1e-5,
            layer_window_radii: vec![None, None],
            layer_rope_theta: vec![10_000.0, 10_000.0],
        }
    }

    fn det_linear(rows: usize, cols: usize, seed: usize, with_bias: bool) -> LinearLayer {
        let mut w = Vec::with_capacity(rows * cols);
        for i in 0..(rows * cols) {
            let v = (((i.wrapping_mul(37).wrapping_add(seed * 13)) % 29) as f32 - 14.0) * 0.02;
            w.push(v);
        }
        let b = if with_bias {
            Some(vec![0.01; rows])
        } else {
            None
        };
        LinearLayer::f32(w, b, rows, cols).unwrap().to_q8().unwrap()
    }

    fn tiny_model_and_sidecar() -> (EncoderModel, DecideLoraSidecar) {
        let (model, mut sidecar) = tiny_model_and_sidecar_with_cfg(tiny_cfg());
        sidecar.layout = DecideLayoutKind::LegacyBidirectional;
        (model, sidecar)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "deterministic micro encoder and LoRA test fixture builder"
    )]
    fn tiny_model_and_sidecar_with_cfg(cfg: EncoderConfig) -> (EncoderModel, DecideLoraSidecar) {
        let (h, inter) = (cfg.hidden_size, cfg.intermediate_size);
        let mut layers = Vec::new();
        let mut layer_norms = Vec::new();
        let mut lora_layers = Vec::new();
        for l in 0..cfg.num_layers {
            layers.push(EncoderLayer {
                pre_attn_norm: Some(vec![1.0; h]),
                query: det_linear(h, h, l * 10 + 1, false),
                key: det_linear(h, h, l * 10 + 2, false),
                value: det_linear(h, h, l * 10 + 3, false),
                output: det_linear(h, h, l * 10 + 4, false),
                mlp_norm: vec![1.0; h],
                gate: det_linear(inter, h, l * 10 + 5, false),
                up: det_linear(inter, h, l * 10 + 6, false),
                down: det_linear(h, inter, l * 10 + 7, false),
            });
            layer_norms.push(RedeyeBaseLayerNorms {
                attn_norm_bias: vec![0.0; h],
                mlp_norm_bias: vec![0.0; h],
                q_norm_weight: vec![1.0; cfg.head_dim],
                q_norm_bias: vec![0.0; cfg.head_dim],
                k_norm_weight: vec![1.0; cfg.head_dim],
                k_norm_bias: vec![0.0; cfg.head_dim],
            });
            let r = 2;
            lora_layers.push(EncoderLayerLora {
                qkv_a: det_linear(r, h, l * 20 + 1, false),
                query_b: det_linear(h, r, l * 20 + 2, false),
                key_b: det_linear(h, r, l * 20 + 3, false),
                value_b: det_linear(h, r, l * 20 + 4, false),
                output_a: det_linear(r, h, l * 20 + 5, false),
                output_b: det_linear(h, r, l * 20 + 6, false),
                wi_a: det_linear(r, h, l * 20 + 7, false),
                gate_b: det_linear(inter, r, l * 20 + 8, false),
                up_b: det_linear(inter, r, l * 20 + 9, false),
                down_a: det_linear(r, inter, l * 20 + 10, false),
                down_b: det_linear(h, r, l * 20 + 11, false),
            });
        }
        let mut emb = Vec::with_capacity(cfg.vocab_size * h);
        for i in 0..(cfg.vocab_size * h) {
            emb.push(((i % 17) as f32 - 8.0) * 0.05);
        }
        let weights = EncoderWeights {
            embeddings: emb,
            embedding_norm: Some(vec![1.0; h]),
            layers,
            final_norm: vec![1.0; h],
        };
        let norms = RedeyeBaseNorms {
            embedding_norm_bias: vec![0.0; h],
            layers: layer_norms,
            final_norm_bias: vec![0.0; h],
        };
        let model = EncoderModel::new_redeye_base(cfg, weights, norms).unwrap();

        let width = 8;
        let ff = 16;
        let norm = |len: usize| AffineNorm {
            weight: vec![1.0; len],
            bias: vec![0.0; len],
            eps: 1e-5,
        };
        let readout = PackedSpanReadoutHead::new(
            PackedSpanReadoutParts {
                span_norm: norm(h),
                attn_w: det_linear(1, h, 101, true),
                proj: det_linear(width, h * 3, 102, true),
                sym_proj_0: det_linear(width, SYMBOLIC_COPY_FEATURES, 103, true),
                sym_proj_2: det_linear(width, width, 104, true),
                cf: CrossFieldLayer {
                    norm1: norm(width),
                    attn: AttentionProjections {
                        q_proj: det_linear(width, width, 105, true),
                        k_proj: det_linear(width, width, 106, true),
                        v_proj: det_linear(width, width, 107, true),
                        o_proj: det_linear(width, width, 108, true),
                    },
                    ffn: FeedForward {
                        norm: norm(width),
                        ff1: det_linear(ff, width, 109, true),
                        ff2: det_linear(width, ff, 110, true),
                    },
                },
                out_norm: norm(width),
                scorer_0: det_linear(width, width, 111, true),
                scorer_2: det_linear(1, width, 112, true),
            },
            2,
        )
        .unwrap();

        let sidecar = DecideLoraSidecar {
            lora: EncoderLora {
                scale: 2.0,
                rank: 2,
                layers: lora_layers,
            },
            readout,
            layout: DecideLayoutKind::SharedStateNoQuestions,
        };
        (model, sidecar)
    }

    #[test]
    fn symbolic_copy_features_are_exact_and_permutation_equivariant() {
        let doc = vec![10, 11, 12, 20, 21, 22, 30, 31, 32, 40];
        let o0 = vec![5, 10, 11, 12]; // exact uni/bi/tri in early doc
        let o1 = vec![5, 99, 98]; // completely ungrounded
        let o2 = vec![5, 30, 31]; // grounded in late doc
        let special = [0_u32, 1, 2];

        let f_orig =
            compute_symbolic_copy_vec_10(&doc, &[o0.clone(), o1.clone(), o2.clone()], &special)
                .unwrap();
        let f_perm = compute_symbolic_copy_vec_10(&doc, &[o2, o0, o1], &special).unwrap();

        // Exact 0-ULP bit-for-bit permutation equivariance!
        for c in 0..SYMBOLIC_COPY_FEATURES {
            assert_eq!(f_orig[0][c].to_bits(), f_perm[1][c].to_bits());
            assert_eq!(f_orig[1][c].to_bits(), f_perm[2][c].to_bits());
            assert_eq!(f_orig[2][c].to_bits(), f_perm[0][c].to_bits());
        }
        // Option 0 distinctive tokens (10,11,12) are 100% uni/bi/tri grounded in early doc; Option 1 is 100% missed!
        assert_eq!(f_orig[0][2], 1.0); // d_uni
        assert_eq!(f_orig[0][3], 1.0); // d_bi
        assert_eq!(f_orig[0][4], 1.0); // d_tri
        assert_eq!(f_orig[0][5], 1.0); // d_early
        assert_eq!(f_orig[1][8], 1.0); // d_miss
        assert_eq!(f_orig[2][6], 1.0); // d_late
    }

    #[test]
    fn lora_sidecar_changes_decide_states_while_base_forward_stays_zero_ulp_isolated() {
        let (model, sidecar) = tiny_model_and_sidecar();
        let packed = pack_decision_tokens(
            1,
            2,
            &[4, 5, 6],
            &[7],
            &[&[10, 11, 12], &[13, 14, 15], &[16, 17]],
            &[8],
            &[10, 11, 12, 20, 21, 22],
            64,
            16,
        )
        .unwrap();

        let base_a = model
            .forward_states_with_q8(&packed.token_ids, &ScalarQ8)
            .unwrap();
        let lora_q8 = model
            .forward_states_with_lora_q8(&packed.token_ids, &sidecar.lora, &ScalarQ8)
            .unwrap();
        let lora_exec = model
            .forward_states_with_lora_exec(&packed.token_ids, &sidecar.lora, &ScalarQ8, &Serial)
            .unwrap();
        let base_b = model
            .forward_states_with_q8(&packed.token_ids, &ScalarQ8)
            .unwrap();

        // Base path is bit-for-bit untouched before & after LoRA execution.
        assert_eq!(
            base_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            base_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        // Inline and Executor LoRA passes are bit-for-bit identical.
        assert_eq!(
            lora_q8.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            lora_exec.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        // Non-zero LoRA weights actually adapt the packed representation.
        assert_ne!(
            base_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            lora_q8.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let sym =
            compute_symbolic_copy_vec_10(&packed.doc_ids, &packed.opt_ids, &[0, 1, 2]).unwrap();
        let logits = sidecar
            .readout
            .score_spans(
                &lora_q8,
                packed.token_ids.len(),
                &packed.spans,
                &sym,
                &ScalarQ8,
            )
            .unwrap();
        assert_eq!(logits.len(), 3);
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "small bounded test indices in 0..64"
    )]
    fn pack_decision_tokens_stays_bounded_for_k64_at_1024() {
        let header = vec![5_u32; 120];
        let opt_prefix = vec![7_u32, 8_u32];
        let doc_prefix = vec![9_u32, 10_u32];
        let doc = vec![20_u32; 400];
        let opt_vecs: Vec<Vec<u32>> = (0_u32..64).map(|i| vec![30 + (i % 10); 24]).collect();
        let opt_refs: Vec<&[u32]> = opt_vecs.iter().map(Vec::as_slice).collect();

        let packed = pack_decision_tokens(
            1,
            2,
            &header,
            &opt_prefix,
            &opt_refs,
            &doc_prefix,
            &doc,
            1024,
            64,
        )
        .unwrap();
        assert!(packed.token_ids.len() <= 1024);
        assert_eq!(packed.spans.len(), 64);
        assert_eq!(packed.opt_ids.len(), 64);
        assert!(packed.opt_ids.iter().all(|o| o.len() == 7));
        assert!(
            packed
                .spans
                .iter()
                .all(|&(s, e)| s < e && e < packed.token_ids.len())
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "end-to-end 0-ULP non-interference proof across local/global layers, orderings, and solo runs"
    )]
    fn shared_state_layout_guarantees_zero_ulp_non_interference_local_and_global() {
        let mut cfg = tiny_cfg();
        cfg.num_layers = 4;
        // Mix local sliding-window (`Some(4)`) and global (`None`) layers with distinct RoPE thetas,
        // matching `Redeye-Base-150M` hybrid attention!
        cfg.layer_window_radii = vec![Some(4), None, Some(4), None];
        cfg.layer_rope_theta = vec![10_000.0, 160_000.0, 10_000.0, 160_000.0];
        let (model, sidecar) = tiny_model_and_sidecar_with_cfg(cfg);

        let state_prefix = [4_u32, 5];
        let content = [10_u32, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21];
        let q_prefix = [6_u32];
        let opt_prefix = [7_u32];

        let q0_ids = [22_u32, 23];
        let q0_o0 = [10_u32, 11];
        let q0_o1 = [24_u32, 25];
        let q0_opts: [&[u32]; 2] = [&q0_o0, &q0_o1];

        let q1_ids = [26_u32, 27, 28];
        let q1_o0 = [12_u32, 13, 14];
        let q1_o1 = [29_u32, 30];
        let q1_o2 = [18_u32, 19, 20];
        let q1_opts: [&[u32]; 3] = [&q1_o0, &q1_o1, &q1_o2];

        let q2_ids = [31_u32];
        let q2_o0 = [15_u32, 16];
        let q2_o1 = [21_u32];
        let q2_o2 = [25_u32, 26];
        let q2_o3 = [10_u32, 11, 12];
        let q2_opts: [&[u32]; 4] = [&q2_o0, &q2_o1, &q2_o2, &q2_o3];

        let all_qs: [(&[u32], &[&[u32]]); 3] = [
            (&q0_ids, &q0_opts),
            (&q1_ids, &q1_opts),
            (&q2_ids, &q2_opts),
        ];
        let perm_qs: [(&[u32], &[&[u32]]); 3] = [
            (&q2_ids, &q2_opts),
            (&q0_ids, &q0_opts),
            (&q1_ids, &q1_opts),
        ];

        let chunks_all = pack_shared_state_chunks(
            1,
            2,
            &state_prefix,
            &content,
            &q_prefix,
            &opt_prefix,
            &all_qs,
            64,
            16,
        )
        .unwrap();
        assert_eq!(chunks_all.len(), 1);
        let c_all = &chunks_all[0];

        let states_all = model
            .forward_states_with_lora_layout_q8(
                &c_all.token_ids,
                &sidecar.lora,
                &c_all.layout,
                &ScalarQ8,
            )
            .unwrap();
        let states_all_exec = model
            .forward_states_with_lora_layout_exec(
                &c_all.token_ids,
                &sidecar.lora,
                &c_all.layout,
                &ScalarQ8,
                &Serial,
            )
            .unwrap();
        assert_eq!(
            states_all.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            states_all_exec
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );

        let chunks_perm = pack_shared_state_chunks(
            1,
            2,
            &state_prefix,
            &content,
            &q_prefix,
            &opt_prefix,
            &perm_qs,
            64,
            16,
        )
        .unwrap();
        let c_perm = &chunks_perm[0];
        let states_perm = model
            .forward_states_with_lora_layout_q8(
                &c_perm.token_ids,
                &sidecar.lora,
                &c_perm.layout,
                &ScalarQ8,
            )
            .unwrap();

        let score_chunk = |c: &PackedSharedStateChunk, st: &[f32]| -> Vec<Vec<u32>> {
            c.questions
                .iter()
                .map(|qm| {
                    let sym =
                        compute_symbolic_copy_vec_10(&c.doc_ids, &qm.opt_ids, &[0, 1, 2]).unwrap();
                    sidecar
                        .readout
                        .score_spans(st, c.token_ids.len(), &qm.spans, &sym, &ScalarQ8)
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect()
                })
                .collect()
        };

        let logits_all = score_chunk(c_all, &states_all);
        let logits_perm = score_chunk(c_perm, &states_perm);

        // Permuted order `[Q2, Q0, Q1]` produces 0-ULP bit-identical logits for every question!
        assert_eq!(logits_all[0], logits_perm[1]);
        assert_eq!(logits_all[1], logits_perm[2]);
        assert_eq!(logits_all[2], logits_perm[0]);

        // Scoring each question ALONE `[S | Q_m]` produces 0-ULP bit-identical logits AND
        // identical `S` hidden states!
        let h = model.config().hidden_size;
        let s_bits_all: Vec<u32> = states_all[..c_all.layout.state_len * h]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        for (m, &(q_ids, q_opts)) in all_qs.iter().enumerate() {
            let solo_chunks = pack_shared_state_chunks(
                1,
                2,
                &state_prefix,
                &content,
                &q_prefix,
                &opt_prefix,
                &[(q_ids, q_opts)],
                64,
                16,
            )
            .unwrap();
            let c_solo = &solo_chunks[0];
            assert_eq!(c_solo.layout.state_len, c_all.layout.state_len);
            let st_solo = model
                .forward_states_with_lora_layout_q8(
                    &c_solo.token_ids,
                    &sidecar.lora,
                    &c_solo.layout,
                    &ScalarQ8,
                )
                .unwrap();
            let s_bits_solo: Vec<u32> = st_solo[..c_solo.layout.state_len * h]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(s_bits_all, s_bits_solo);
            let solo_logits = score_chunk(c_solo, &st_solo);
            assert_eq!(logits_all[m], solo_logits[0]);
        }
    }

    #[test]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::too_many_lines,
        reason = "small bounded test indices in 0..64 and full K=64 / wide-chunk / bad-layout matrix"
    )]
    fn pack_shared_state_chunks_handles_k64_and_refuses_bad_layouts() {
        let state_prefix = vec![4_u32; 20];
        let content = vec![10_u32; 800];
        let q_prefix = vec![6_u32, 7];
        let opt_prefix = vec![8_u32, 9];
        let q_ids = vec![15_u32; 40];
        let opt_vecs: Vec<Vec<u32>> = (0_u32..64).map(|i| vec![20 + (i % 10); 24]).collect();
        let opt_refs: Vec<&[u32]> = opt_vecs.iter().map(Vec::as_slice).collect();

        for max_seq in [1024_usize, 2048] {
            let chunks = pack_shared_state_chunks(
                1,
                2,
                &state_prefix,
                &content,
                &q_prefix,
                &opt_prefix,
                &[(&q_ids, &opt_refs)],
                max_seq,
                64,
            )
            .unwrap();
            assert_eq!(chunks.len(), 1);
            let c = &chunks[0];
            let max_pos = c.layout.validate(c.token_ids.len(), max_seq).unwrap();
            assert!(max_pos <= max_seq);
            assert_eq!(c.questions[0].spans.len(), 64);
        }
        // At `max_seq = 512`, `K = 32` fits cleanly while `K = 64` (256+ option tokens + header > 256) fails closed.
        let k32 = pack_shared_state_chunks(
            1,
            2,
            &state_prefix,
            &content,
            &q_prefix,
            &opt_prefix,
            &[(&q_ids, &opt_refs[..32])],
            512,
            64,
        )
        .unwrap();
        assert_eq!(k32[0].questions[0].spans.len(), 32);
        assert!(k32[0].layout.validate(k32[0].token_ids.len(), 512).unwrap() <= 512);
        assert_eq!(
            pack_shared_state_chunks(
                1,
                2,
                &state_prefix,
                &content,
                &q_prefix,
                &opt_prefix,
                &[(&q_ids, &opt_refs)],
                512,
                64,
            ),
            Err(EncoderError::Bound)
        );

        // Wide multi-question batches whose combined length exceeds `ENCODER_SEQ_MAX` (2048)
        // must flush cleanly at `PACKED_SHARED_SEQ_MAX == ENCODER_SEQ_MAX` so every chunk passes
        // both layout validation and `PackedSpanReadoutHead::score_spans_metered`!
        let wide_qs: Vec<(&[u32], &[&[u32]])> = (0..4)
            .map(|_| (q_ids.as_slice(), opt_refs.as_slice()))
            .collect();
        let wide_chunks = pack_shared_state_chunks(
            1,
            2,
            &state_prefix,
            &content,
            &q_prefix,
            &opt_prefix,
            &wide_qs,
            2048,
            64,
        )
        .unwrap();
        assert!(wide_chunks.len() >= 2);
        let mut seen_q_indices = Vec::new();
        for c in &wide_chunks {
            assert!(c.token_ids.len() <= ENCODER_SEQ_MAX);
            assert!(c.layout.validate(c.token_ids.len(), 2048).unwrap() <= 2048);
            for qm in &c.questions {
                seen_q_indices.push(qm.question_index);
                assert_eq!(qm.spans.len(), 64);
            }
        }
        assert_eq!(seen_q_indices, vec![0, 1, 2, 3]);

        // Reject bad layouts fail-closed.
        assert_eq!(
            SharedStateLayout {
                state_len: 0,
                marks: vec![10],
            }
            .validate(10, 64),
            Err(EncoderError::Shape)
        );
        assert_eq!(
            SharedStateLayout {
                state_len: 10,
                marks: vec![15, 15],
            }
            .validate(15, 64),
            Err(EncoderError::Shape)
        );
        assert_eq!(
            SharedStateLayout {
                state_len: 40,
                marks: vec![70],
            }
            .validate(70, 64),
            Err(EncoderError::Bound)
        );
    }

    #[test]
    fn budget_helpers_plan_covering_windows_for_1500_token_doc_with_zero_blind_spots() {
        let state_prefix = vec![4_u32; 18];
        let q_prefix = vec![6_u32, 7];
        let opt_prefix = vec![8_u32, 9];
        let doc_prefix = vec![10_u32, 11];
        let q_ids = vec![12_u32; 8];
        let o0 = vec![13_u32; 4];
        let o1 = vec![14_u32; 4];
        let opts: [&[u32]; 2] = [&o0, &o1];

        // Distinct 1,500-token synthetic document with a unique marker at 800..850.
        let body: Vec<u32> = (0_u32..1500).map(|i| 100 + i).collect();

        // 1. SharedStateNoQuestions budget & window coverage.
        let (shared_rem, prefix_cap) = shared_state_doc_budget(state_prefix.len(), 2048).unwrap();
        assert_eq!(prefix_cap, 96);
        assert_eq!(shared_rem, 620);
        let shared_ranges =
            crate::window::plan(shared_rem, 0, body.len(), 64_usize.min(shared_rem - 1)).unwrap();
        assert!(
            shared_ranges.len() >= 3,
            "expected >= 3 windows for 1500-token doc, got {}",
            shared_ranges.len()
        );
        let mut covered = vec![false; body.len()];
        for range in &shared_ranges {
            let win = &body[range.clone()];
            let chunks = pack_shared_state_chunks(
                1,
                2,
                &state_prefix,
                win,
                &q_prefix,
                &opt_prefix,
                &[(&q_ids, &opts)],
                2048,
                64,
            )
            .unwrap();
            assert_eq!(chunks.len(), 1);
            assert_eq!(
                chunks[0].doc_ids, win,
                "window must fit with zero truncation"
            );
            for (offset, &tok) in chunks[0].doc_ids.iter().enumerate() {
                assert_eq!(tok, body[range.start + offset]);
                covered[range.start + offset] = true;
            }
        }
        assert!(
            covered.iter().all(|&c| c),
            "every token in 0..1500 (including 800..850) must enter at least one chunk"
        );

        // 2. LegacyBidirectional budget & window coverage.
        let header = vec![5_u32; 24];
        let (legacy_rem, header_cap) = legacy_decision_doc_budget(
            header.len(),
            opt_prefix.len(),
            &opts,
            doc_prefix.len(),
            896,
            64,
        )
        .unwrap();
        assert_eq!(header_cap, 96);
        assert!(legacy_rem > 0 && legacy_rem < 896);
        let legacy_ranges =
            crate::window::plan(legacy_rem, 0, body.len(), 64_usize.min(legacy_rem - 1)).unwrap();
        assert!(legacy_ranges.len() >= 2);
        let mut covered_legacy = vec![false; body.len()];
        for range in &legacy_ranges {
            let win = &body[range.clone()];
            let packed =
                pack_decision_tokens(1, 2, &header, &opt_prefix, &opts, &doc_prefix, win, 896, 64)
                    .unwrap();
            assert_eq!(
                packed.doc_ids, win,
                "legacy window must fit with zero truncation"
            );
            for (offset, &tok) in packed.doc_ids.iter().enumerate() {
                assert_eq!(tok, body[range.start + offset]);
                covered_legacy[range.start + offset] = true;
            }
        }
        assert!(covered_legacy.iter().all(|&c| c));

        // 3. Zero remaining budget (max_seq_len = 64 -> state_body_cap = 30, prefix_len = 30 -> doc_rem = 0).
        let (zero_rem, _) = shared_state_doc_budget(30, 64).unwrap();
        assert_eq!(zero_rem, 0);
        assert_eq!(
            crate::window::plan(zero_rem, 0, 10, 0),
            Err(crate::window::WindowError::Context)
        );
    }
}
