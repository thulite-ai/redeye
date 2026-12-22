//! A version 4 card's encoder, admitted whole from the card's own bytes:
//! the `RedeyeBaseV1` backbone, the joint field head and, where the
//! description names them, the dynamic option head and the `FiLM` X-Ray
//! head.
//!
//! # What admission proves
//!
//! [`admit_joint_card`] takes the card's bytes, the placement's pin, the two
//! question sets, the files and a backend, and nothing else. In order:
//!
//! 1. The bytes' content digest is the pinned card's, before any is parsed.
//! 2. The bytes are a canonical version 4 card, measured on Redeye's own
//!    8-bit runtime, of the pinned encoder size.
//! 3. The description names an architecture this build runs: the
//!    `RedeyeBaseV1` backbone, a joint head, and no X-Ray head or the `FiLM`
//!    one.
//! 4. Its question sets are exactly `V1` and `A2`, `V1`'s questions are
//!    `instructions`, `secrets` and `unasked`, `A2` holds the eight the joint
//!    head answers, and every question is a yes-or-no question whose
//!    cautious side is high: a document's score is its windows' largest
//!    logit, which is cautious only for those.
//! 5. The card holds a point (calibration and cuts) for each of the eleven.
//! 6. The files are the description's, by their content digests (the
//!    backbone's weights files, the head's file, then the X-Ray head's), and
//!    the card's pins, by their SHA-256.
//! 7. The configuration file is the one the description pins, read as a
//!    `redeye_base_v1` file.
//! 8. The golden probe is at least `min(window, 2 * radius + 3)` ids, `radius`
//!    a local layer's, so a wrong attention window shows.
//! 9. Every part loads with every tensor read, the widths agree, and the
//!    golden probe run through the backend gives the card's bits exactly:
//!    the eleven fixed logits, and the `FiLM` head's scores at the pinned
//!    positions.
//!
//! Nothing is returned in part, and every refusal is by name
//! ([`JointBindError`]).
//!
//! # The fixed logits stand alone
//!
//! The dynamic option head and the X-Ray head read the joint head's pass and
//! never write it: the eleven fixed logits a window gives are the same bits
//! with either head run or not.

use alloc::vec::Vec;

use redeye_core::hash::sha256::Sha256;
use redeye_core::hash::{DigestBytes, FramedDigest, digest};
use redeye_core::name::Name;
use redeye_core::wire::ModelIdentity;

use crate::card::{
    CardError, EncoderPin, EncoderSets, MeasuredOn, ModelCard, QuestionPoint, XRAY_PROBE_QUESTIONS,
};
use crate::decide_lora::{
    DecideLayoutKind, DecideLoraSidecar, PackedDecisionSequence, PackedSharedStateChunk,
    compute_symbolic_copy_vec_10,
};
use crate::encoder::{EncoderError, EncoderModel, WeightLoadMode};
use crate::encoder_annotate::{BundleFiles, Trained};
use crate::encoder_bundle::{
    BundleError, EncoderLayout, load_redeye_base, load_redeye_base_owned, shard_digest,
};
use crate::encoder_config::{ConfigError, probe_floor, read_redeye_base_configuration};
use crate::encoder_runner::V1_QUESTIONS;
use crate::exec::{Executor, Serial};
use crate::identity::Description;
use crate::joint_head::{
    CANONICAL_FIELDS, DynamicOptionHead, JOINT_FIELDS, JOINT_HEADS, JOINT_SCRATCH_BUDGET,
    JointFieldHead, V1_FIELDS,
};
use crate::quant_i8::Q8Kernels;
use crate::question::{Caution, QuestionSet, Shape};
use crate::safetensors::{OwnedShardSet, ShardReadError, ShardSet, ShardSource};
use crate::scratch::ScratchMeter;
use crate::tier::{BackboneArch, HeadArch, ModelTier, XRayHeadKind};
use crate::xray::FiLMHybridStage3XRayHead;

/// The questions of `A2` the joint head answers.
pub const A2_FIELDS: usize = JOINT_FIELDS - V1_FIELDS;

/// Why a version 4 card's encoder was not admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JointBindError {
    /// The card's content digest is not the pinned one.
    CardDigest,
    /// The card's bytes were refused.
    CardBytes(CardError),
    /// Not a version 4 card.
    Version,
    /// The card's numbers were not measured on Redeye's own 8-bit runtime.
    MeasuredOn,
    /// An encoder of another size than the pinned one.
    Tier,
    /// A backbone architecture this build does not run under version 4.
    Backbone,
    /// A head that is not the joint field head.
    Head,
    /// An X-Ray head this build does not run under version 4: the span
    /// head, whose kits are version 3's.
    XRayKind,
    /// The description's question sets are not exactly `V1` and `A2`.
    QuestionSet,
    /// `V1`'s questions are not `instructions`, `secrets` and `unasked`,
    /// `A2` is not as many as the joint head answers, or a question is not
    /// a yes-or-no question whose cautious side is high.
    Questions,
    /// No point for this question, in the joint head's order (`V1`, then
    /// `A2`).
    Points {
        /// The question's place.
        field: usize,
    },
    /// Not as many files as the description names.
    Shards,
    /// The file at this position is not the description's, by its content
    /// digest.
    Weights {
        /// Its position, from zero.
        shard: usize,
    },
    /// The file at this position is not the bytes whose SHA-256 the card
    /// pins.
    ShardDigest {
        /// Its position, from zero.
        shard: usize,
    },
    /// The configuration file was refused.
    Configuration(ConfigError),
    /// A probe of fewer ids than its floor.
    ProbeFloor {
        /// The probe's ids.
        tokens: usize,
        /// The floor.
        floor: usize,
    },
    /// A probe head's scores are not as many as its set's questions.
    ProbeWidth,
    /// The backbone's files were refused.
    Admission(BundleError),
    /// A head's file was refused.
    HeadFile(EncoderError),
    /// The heads' widths do not agree with the backbone's or each other's.
    Widths,
    /// The golden probe ran into a refusal.
    Probe(EncoderError),
    /// A fixed logit's bits are not the card's: its place among the eleven.
    ProbeBits {
        /// The place.
        index: usize,
    },
    /// An X-Ray score's bits are not the card's: its place among the
    /// probe's X-Ray scores.
    XRayBits {
        /// The place.
        index: usize,
    },
}

impl JointBindError {
    /// A short stable name. A refused card or configuration keeps its own.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            JointBindError::CardDigest => "redeye-model-joint-card-digest",
            JointBindError::CardBytes(error) => error.name(),
            JointBindError::Version => "redeye-model-joint-version",
            JointBindError::MeasuredOn => "redeye-model-joint-measured-on",
            JointBindError::Tier => "redeye-model-joint-tier",
            JointBindError::Backbone => "redeye-model-joint-backbone",
            JointBindError::Head => "redeye-model-joint-head",
            JointBindError::XRayKind => "redeye-model-joint-xray-kind",
            JointBindError::QuestionSet => "redeye-model-joint-question-set",
            JointBindError::Questions => "redeye-model-joint-questions",
            JointBindError::Points { .. } => "redeye-model-joint-points",
            JointBindError::Shards => "redeye-model-joint-shards",
            JointBindError::Weights { .. } => "redeye-model-joint-weights",
            JointBindError::ShardDigest { .. } => "redeye-model-joint-shard-digest",
            JointBindError::Configuration(error) => error.name(),
            JointBindError::ProbeFloor { .. } => "redeye-model-joint-probe-floor",
            JointBindError::ProbeWidth => "redeye-model-joint-probe-width",
            JointBindError::Admission(_) => "redeye-model-joint-admission",
            JointBindError::HeadFile(_) => "redeye-model-joint-head-file",
            JointBindError::Widths => "redeye-model-joint-widths",
            JointBindError::Probe(_) => "redeye-model-joint-probe",
            JointBindError::ProbeBits { .. } => "redeye-model-joint-probe-bits",
            JointBindError::XRayBits { .. } => "redeye-model-joint-xray-bits",
        }
    }
}

/// Each of the eleven questions' calibration and cuts, as the card gives
/// them, in the joint head's order: `V1`'s three, then `A2`'s eight.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JointPoints {
    v1: DigestBytes,
    a2: DigestBytes,
    points: Vec<QuestionPoint>,
}

impl JointPoints {
    /// `V1`'s digest.
    #[must_use]
    pub const fn v1(&self) -> &DigestBytes {
        &self.v1
    }

    /// `A2`'s digest.
    #[must_use]
    pub const fn a2(&self) -> &DigestBytes {
        &self.a2
    }

    /// The point of the question at `field` in the joint head's order.
    #[must_use]
    pub fn point(&self, field: usize) -> Option<&QuestionPoint> {
        self.points.get(field)
    }

    /// All eleven, in the joint head's order.
    #[must_use]
    pub fn all(&self) -> &[QuestionPoint] {
        &self.points
    }
}

/// A pre-encoded dynamic question and its option vectors for shared-context
/// batched scoring through [`JointBoundEncoder::score_question_batch_window`].
#[derive(Clone, Copy, Debug)]
pub struct EncodedQuestion<'a> {
    /// Mean-pooled question vector (`hidden` floats).
    pub question: &'a [f32],
    /// Mean-pooled option vectors (`option_count * hidden` floats, contiguous).
    pub options: &'a [f32],
    /// Number of candidate options for this question (`>= 2`).
    pub option_count: usize,
}

/// One window's fixed logits, `V1`'s then `A2`'s, and, where asked for and
/// the encoder has its head, every token's X-Ray scores.
pub type JointWindow = (Vec<Vec<f32>>, Option<Vec<f32>>);

/// A version 4 card's encoder admitted whole. Sealed: [`admit_joint_card`]
/// is its only constructor.
#[derive(Debug)]
pub struct JointBoundEncoder<K: Q8Kernels> {
    encoder: EncoderModel,
    joint: JointFieldHead,
    dynamic: Option<DynamicOptionHead>,
    film: Option<FiLMHybridStage3XRayHead>,
    decide_lora: Option<DecideLoraSidecar>,
    k: K,
    points: JointPoints,
    identity: ModelIdentity,
    trained: Trained,
    a2_names: Vec<Name>,
    shard_sha256: Vec<[u8; 32]>,
}

impl<K: Q8Kernels> JointBoundEncoder<K> {
    /// The backbone's configuration.
    #[must_use]
    pub fn config(&self) -> &crate::encoder::EncoderConfig {
        self.encoder.config()
    }

    /// The card's calibrations and cuts.
    #[must_use]
    pub const fn points(&self) -> &JointPoints {
        &self.points
    }

    /// The model's identity, recomputed from the card's description.
    #[must_use]
    pub const fn identity(&self) -> ModelIdentity {
        self.identity
    }

    /// What the description says the model reads its text by.
    #[must_use]
    pub const fn trained(&self) -> &Trained {
        &self.trained
    }

    /// Whether the encoder has the `FiLM` X-Ray head.
    #[must_use]
    pub const fn has_xray(&self) -> bool {
        self.film.is_some()
    }

    /// Whether the encoder has the dynamic option head.
    #[must_use]
    pub const fn has_dynamic(&self) -> bool {
        self.dynamic.is_some()
    }

    /// Whether an isolated `decide_lora.safetensors` sidecar is attached.
    #[must_use]
    pub const fn has_decide_lora(&self) -> bool {
        self.decide_lora.is_some()
    }

    /// The attached isolated `decide_lora.safetensors` sidecar, if any.
    #[must_use]
    pub const fn decide_lora(&self) -> Option<&DecideLoraSidecar> {
        self.decide_lora.as_ref()
    }

    /// Framing and attention layout declared by the attached `decide_lora` sidecar.
    #[must_use]
    pub const fn decide_lora_layout(&self) -> Option<DecideLayoutKind> {
        match &self.decide_lora {
            Some(s) => Some(s.layout),
            None => None,
        }
    }

    /// Attach a validated `decide_lora.safetensors` sidecar used strictly by
    /// `redeye decide` (never touched by `score_window` / `scan` / `xray`).
    ///
    /// # Errors
    ///
    /// `Shape`, `Bound`, or `NonfiniteWeight` if the sidecar does not match
    /// this encoder's configuration.
    pub fn attach_decide_lora(&mut self, sidecar: DecideLoraSidecar) -> Result<(), EncoderError> {
        sidecar.lora.check_for_config(self.encoder.config())?;
        if sidecar.readout.hidden() != self.encoder.config().hidden_size {
            return Err(EncoderError::Shape);
        }
        self.decide_lora = Some(sidecar);
        Ok(())
    }

    /// `A2`'s questions' names, in order.
    #[must_use]
    pub fn a2_names(&self) -> &[Name] {
        &self.a2_names
    }

    /// The backend every pass runs through.
    #[must_use]
    pub const fn backend(&self) -> &K {
        &self.k
    }

    /// The SHA-256 of each file admitted, in order.
    #[must_use]
    pub fn shard_digests(&self) -> &[[u8; 32]] {
        &self.shard_sha256
    }

    /// The widths of the fixed heads' logits: `V1`'s three and `A2`'s
    /// eight.
    #[must_use]
    pub const fn head_widths(&self) -> [usize; 2] {
        [V1_FIELDS, A2_FIELDS]
    }

    /// Default recurrent-depth passes (`1` for non-looped backbones).
    #[must_use]
    pub fn default_loops(&self) -> usize {
        self.encoder.default_loops()
    }

    /// Maximum recurrent-depth passes admitted (`1` for non-looped backbones).
    #[must_use]
    pub fn max_loops(&self) -> usize {
        self.encoder.max_loops()
    }

    /// Whether the backbone uses multi-layer residual tap fusion.
    #[must_use]
    pub fn has_layer_tap_fusion(&self) -> bool {
        self.encoder.layer_tap_weights().is_some()
    }

    /// Optional multi-layer residual tap weights (`[num_layers]`).
    #[must_use]
    pub fn layer_tap_weights(&self) -> Option<&[f32]> {
        self.encoder.layer_tap_weights()
    }

    /// Optional recurrent-depth loop configuration.
    #[must_use]
    pub fn loop_config(&self) -> Option<&crate::encoder::LoopConfig> {
        self.encoder.loop_config()
    }

    /// One window's fixed logits (`V1`'s, then `A2`'s) and, when `xray` is
    /// asked for and the encoder has the `FiLM` head, every token's three
    /// X-Ray scores, from one backbone pass and one joint pass, every part
    /// on `exec`'s workers. The fixed logits are the same bits with `xray`
    /// on or off and at any worker count.
    ///
    /// # Errors
    ///
    /// The backbone's, the joint head's and the X-Ray head's refusals.
    pub fn score_window<E: Executor + ?Sized>(
        &self,
        token_ids: &[u32],
        xray: bool,
        exec: &E,
    ) -> Result<JointWindow, EncoderError>
    where
        K: Sync,
    {
        self.score_window_with_loops(token_ids, self.encoder.default_loops(), xray, exec)
    }

    /// [`Self::score_window`] running an explicit recurrent-depth count `loops`
    /// (`1..=self.max_loops()`).
    ///
    /// # Errors
    ///
    /// `Bound` if `loops == 0` or `loops > self.max_loops()`; then as
    /// [`Self::score_window`].
    pub fn score_window_with_loops<E: Executor + ?Sized>(
        &self,
        token_ids: &[u32],
        loops: usize,
        xray: bool,
        exec: &E,
    ) -> Result<JointWindow, EncoderError>
    where
        K: Sync,
    {
        let states = self
            .encoder
            .forward_states_with_loops_exec(token_ids, loops, &self.k, exec)?;
        let meter = ScratchMeter::with_budget(JOINT_SCRATCH_BUDGET);
        let pass = self
            .joint
            .forward_metered(&states, token_ids.len(), &self.k, exec, &meter)?;
        let tokens = match (&self.film, xray) {
            (Some(film), true) => {
                Some(film.score_pass_metered(&states, &pass, &self.k, exec, &meter)?)
            }
            _ => None,
        };
        let mut v1 = Vec::new();
        v1.try_reserve_exact(V1_FIELDS)
            .map_err(|_| EncoderError::Resource)?;
        v1.extend_from_slice(pass.v1_logits());
        let mut a2 = Vec::new();
        a2.try_reserve_exact(A2_FIELDS)
            .map_err(|_| EncoderError::Resource)?;
        a2.extend_from_slice(pass.a2_logits());
        let mut heads = Vec::new();
        heads
            .try_reserve_exact(2)
            .map_err(|_| EncoderError::Resource)?;
        heads.push(v1);
        heads.push(a2);
        Ok((heads, tokens))
    }

    /// Schema questions scored over one window by the dynamic option head:
    /// for each of the questions (`question_vecs`, one `hidden`-wide vector
    /// each) a score for each of its `options` options (`option_vecs`, in
    /// question-major order). The fixed logits are not computed again and
    /// are not touched.
    ///
    /// # Errors
    ///
    /// `Shape` for an encoder without the dynamic head; the backbone's,
    /// the joint head's and the dynamic head's refusals.
    pub fn score_options<E: Executor + ?Sized>(
        &self,
        token_ids: &[u32],
        question_vecs: &[f32],
        option_vecs: &[f32],
        options: usize,
        exec: &E,
    ) -> Result<Vec<f32>, EncoderError>
    where
        K: Sync,
    {
        let dynamic = self.dynamic.as_ref().ok_or(EncoderError::Shape)?;
        let states = self
            .encoder
            .forward_states_with_exec(token_ids, &self.k, exec)?;
        let meter = ScratchMeter::with_budget(JOINT_SCRATCH_BUDGET);
        let pass = self
            .joint
            .forward_metered(&states, token_ids.len(), &self.k, exec, &meter)?;
        dynamic.score_options_metered(
            &self.joint,
            &pass,
            question_vecs,
            option_vecs,
            options,
            &self.k,
            exec,
            &meter,
        )
    }

    /// Shared-context multi-question scoring over ONE document window: runs
    /// the backbone and joint memory pass **once**, then evaluates every
    /// question in `questions` (supporting mixed option cardinalities and
    /// question types) against the cached joint pass.
    ///
    /// # Errors
    ///
    /// `Shape` when the encoder lacks a dynamic head or `questions` is empty;
    /// the backbone's, joint head's, and dynamic head's refusals.
    pub fn score_question_batch_window<E: Executor + ?Sized>(
        &self,
        token_ids: &[u32],
        questions: &[EncodedQuestion<'_>],
        exec: &E,
    ) -> Result<Vec<Vec<f32>>, EncoderError>
    where
        K: Sync,
    {
        let dynamic = self.dynamic.as_ref().ok_or(EncoderError::Shape)?;
        if questions.is_empty() {
            return Err(EncoderError::Shape);
        }
        let states = self
            .encoder
            .forward_states_with_exec(token_ids, &self.k, exec)?;
        let meter = ScratchMeter::with_budget(JOINT_SCRATCH_BUDGET);
        let pass = self
            .joint
            .forward_metered(&states, token_ids.len(), &self.k, exec, &meter)?;
        let mut out = Vec::new();
        out.try_reserve_exact(questions.len())
            .map_err(|_| EncoderError::Resource)?;
        for q in questions {
            let scores = dynamic.score_options_metered(
                &self.joint,
                &pass,
                q.question,
                q.options,
                q.option_count,
                &self.k,
                exec,
                &meter,
            )?;
            out.push(scores);
        }
        Ok(out)
    }

    /// Score ONE packed listwise decision sequence through the isolated
    /// `decide_lora.safetensors` sidecar (never touches `V1`/`A2`/`X-Ray`).
    ///
    /// # Errors
    ///
    /// `Shape` when no `decide_lora` sidecar is attached; then any encoder or
    /// readout refusal.
    pub fn score_packed_lora_question<E: Executor + ?Sized>(
        &self,
        packed: &PackedDecisionSequence,
        special_ids: &[u32],
        exec: &E,
    ) -> Result<Vec<f32>, EncoderError>
    where
        K: Sync,
    {
        let sidecar = self.decide_lora.as_ref().ok_or(EncoderError::Shape)?;
        let states = self.encoder.forward_states_with_lora_exec(
            &packed.token_ids,
            &sidecar.lora,
            &self.k,
            exec,
        )?;
        let sym_vecs = compute_symbolic_copy_vec_10(&packed.doc_ids, &packed.opt_ids, special_ids)?;
        let meter = ScratchMeter::with_budget(DecideLoraSidecar::scratch_budget());
        sidecar.readout.score_spans_metered(
            &states,
            packed.token_ids.len(),
            &packed.spans,
            &sym_vecs,
            &self.k,
            &meter,
        )
    }

    /// Score a packed `state_sees_no_questions` multi-question chunk `[S | Q_a | ... | Q_b]`
    /// in ONE single shared-state forward pass through the isolated
    /// `decide_lora.safetensors` sidecar (never touches `V1`/`A2`/`X-Ray`).
    ///
    /// Returns `(question_index, raw_logits)` in chunk order; every question's
    /// logits are 0-ULP bit-identical to scoring `[S | Q_m]` alone.
    ///
    /// # Errors
    ///
    /// `Shape` when no `decide_lora` sidecar is attached or chunk metadata is
    /// mismatched; then any encoder or readout refusal.
    pub fn score_packed_lora_shared_state_chunk<E: Executor + ?Sized>(
        &self,
        chunk: &PackedSharedStateChunk,
        special_ids: &[u32],
        exec: &E,
    ) -> Result<Vec<(usize, Vec<f32>)>, EncoderError>
    where
        K: Sync,
    {
        let sidecar = self.decide_lora.as_ref().ok_or(EncoderError::Shape)?;
        if chunk.questions.len() != chunk.layout.marks.len() {
            return Err(EncoderError::Shape);
        }
        let states = self.encoder.forward_states_with_lora_layout_exec(
            &chunk.token_ids,
            &sidecar.lora,
            &chunk.layout,
            &self.k,
            exec,
        )?;
        let meter = ScratchMeter::with_budget(DecideLoraSidecar::scratch_budget());
        let mut out = Vec::new();
        out.try_reserve_exact(chunk.questions.len())
            .map_err(|_| EncoderError::Resource)?;
        for qm in &chunk.questions {
            let sym_vecs = compute_symbolic_copy_vec_10(&chunk.doc_ids, &qm.opt_ids, special_ids)?;
            let logits = sidecar.readout.score_spans_metered(
                &states,
                chunk.token_ids.len(),
                &qm.spans,
                &sym_vecs,
                &self.k,
                &meter,
            )?;
            out.push((qm.question_index, logits));
        }
        Ok(out)
    }

    /// Mean-pooled backbone representation (`hidden` floats) of one token
    /// sequence, for encoding dynamic policy questions and options passed to
    /// [`Self::score_options`]. Sums in deterministic token order (`0..len`)
    /// so every backend and worker count produces identical `binary32` bits.
    ///
    /// # Errors
    ///
    /// `Shape` on an empty sequence; the backbone's refusals.
    pub fn mean_pool_window<E: Executor + ?Sized>(
        &self,
        token_ids: &[u32],
        exec: &E,
    ) -> Result<Vec<f32>, EncoderError>
    where
        K: Sync,
    {
        if token_ids.is_empty() {
            return Err(EncoderError::Shape);
        }
        let states = self
            .encoder
            .forward_states_with_exec(token_ids, &self.k, exec)?;
        let hidden = self.encoder.config().hidden_size;
        if states.len() != token_ids.len().saturating_mul(hidden) || hidden == 0 {
            return Err(EncoderError::Shape);
        }
        let mut pooled = Vec::new();
        pooled
            .try_reserve_exact(hidden)
            .map_err(|_| EncoderError::Resource)?;
        pooled.resize(hidden, 0.0_f32);
        for tok_slice in states.chunks_exact(hidden) {
            for (dst, &val) in pooled.iter_mut().zip(tok_slice) {
                *dst += val;
            }
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "token_ids.len() <= ENCODER_SEQ_MAX (8192), exact in f32"
        )]
        let inv = 1.0_f32 / (token_ids.len() as f32);
        for dst in &mut pooled {
            *dst *= inv;
            if !dst.is_finite() {
                return Err(EncoderError::Nonfinite);
            }
        }
        Ok(pooled)
    }
}

/// Whether every question of `set` is a yes-or-no question whose cautious
/// side is high.
fn cautious_nouls(set: &QuestionSet) -> bool {
    set.questions()
        .iter()
        .all(|question| question.shape == Shape::Noul && question.caution == Some(Caution::High))
}

/// Admit the encoder a version 4 card describes, from the card's own bytes,
/// as `pin` pins it, whose questions are `sets` (`A2` required), from
/// `files` (the description's backbone weights files, its head's file and
/// its X-Ray head's file where it names one, then the configuration file),
/// under the backend `k`. The module's "What admission proves" is the
/// order of its checks.
///
/// # Errors
///
/// Each check's refusal by name, in the module's order.
#[allow(
    clippy::too_many_lines,
    reason = "one admission, its checks in the documented order"
)]
#[allow(
    clippy::needless_pass_by_value,
    reason = "the files are taken, not borrowed: no other handle can change them between their digest and their load"
)]
pub fn admit_joint_card<K: Q8Kernels + Sync>(
    card_bytes: &[u8],
    pin: &EncoderPin,
    sets: EncoderSets<'_>,
    files: BundleFiles,
    k: K,
) -> Result<JointBoundEncoder<K>, JointBindError> {
    if digest(1, card_bytes) != pin.card {
        return Err(JointBindError::CardDigest);
    }
    let card = ModelCard::decode(card_bytes).map_err(JointBindError::CardBytes)?;
    let (Description::V4(description), Some(pins), Some(v4_parts)) =
        (card.description(), card.pins(), card.v4_parts())
    else {
        return Err(JointBindError::Version);
    };
    if pins.measured_on != MeasuredOn::RedeyeQ8 {
        return Err(JointBindError::MeasuredOn);
    }
    let fields = description.fields();
    let v2 = &fields.v3.v2;
    if v2.tier != ModelTier::Encoder(pin.tier) {
        return Err(JointBindError::Tier);
    }
    if fields.backbone != BackboneArch::RedeyeBaseV1 {
        return Err(JointBindError::Backbone);
    }
    if !fields.head.is_joint() {
        return Err(JointBindError::Head);
    }
    if fields.xray == XRayHeadKind::SpanV21 {
        return Err(JointBindError::XRayKind);
    }

    let a2_set = sets.a2.ok_or(JointBindError::QuestionSet)?;
    let (v1, a2) = (sets.v1.digest(), a2_set.digest());
    if v2.question_sets.len() != 2
        || !v2.question_sets.contains(&v1)
        || !v2.question_sets.contains(&a2)
    {
        return Err(JointBindError::QuestionSet);
    }
    let v1_ids = sets
        .v1
        .questions()
        .iter()
        .map(|question| question.id.as_str());
    let a2_ids = a2_set
        .questions()
        .iter()
        .map(|question| question.id.as_str());
    if !v1_ids.eq(V1_QUESTIONS)
        || !a2_ids.eq(CANONICAL_FIELDS.iter().skip(V1_FIELDS).copied())
        || !cautious_nouls(sets.v1)
        || !cautious_nouls(a2_set)
    {
        return Err(JointBindError::Questions);
    }
    let order = (0..V1_FIELDS)
        .map(|question| (v1, question))
        .chain((0..A2_FIELDS).map(|question| (a2, question)));
    let mut points = Vec::new();
    points
        .try_reserve_exact(JOINT_FIELDS)
        .map_err(|_| JointBindError::Probe(EncoderError::Resource))?;
    for (field, (set, question)) in order.enumerate() {
        let point = u16::try_from(question)
            .ok()
            .and_then(|question| card.point(&set, question))
            .ok_or(JointBindError::Points { field })?;
        points.push(*point);
    }
    if v4_parts.points.len() != JOINT_FIELDS {
        return Err(JointBindError::Points {
            field: JOINT_FIELDS,
        });
    }

    let film = fields.xray == XRayHeadKind::FiLMHybridStage3;
    let named: Vec<&DigestBytes> = v2
        .backbone_weights
        .iter()
        .chain(v2.head.as_ref())
        .chain(fields.xray_weights.as_ref())
        .collect();
    if files.shards.len() != named.len() || pins.shards.len() != named.len() || v2.head.is_none() {
        return Err(JointBindError::Shards);
    }
    for (shard, (bytes, want)) in files.shards.iter().zip(&named).enumerate() {
        if digest(1, bytes) != **want {
            return Err(JointBindError::Weights { shard });
        }
    }
    for (shard, (bytes, want)) in files.shards.iter().zip(&pins.shards).enumerate() {
        if shard_digest(bytes) != *want {
            return Err(JointBindError::ShardDigest { shard });
        }
    }

    let configuration = read_redeye_base_configuration(&files.configuration, &fields.v3)
        .map_err(JointBindError::Configuration)?;
    let floor = probe_floor(fields.v3.profile, configuration.sliding_window);
    if pins.probe.tokens.len() < floor {
        return Err(JointBindError::ProbeFloor {
            tokens: pins.probe.tokens.len(),
            floor,
        });
    }
    let probe_bits = |set: &DigestBytes, width: usize| {
        pins.probe
            .heads
            .iter()
            .find(|head| head.set == *set)
            .map(|head| head.bits.as_slice())
            .filter(|bits| bits.len() == width)
            .ok_or(JointBindError::ProbeWidth)
    };
    let expected: Vec<u32> = probe_bits(&v1, V1_FIELDS)?
        .iter()
        .chain(probe_bits(&a2, A2_FIELDS)?)
        .copied()
        .collect();

    let BundleFiles {
        mut shards,
        configuration: config_bytes,
    } = files;
    let backbone_files = v2.backbone_weights.len();
    if shards.len() <= backbone_files {
        return Err(JointBindError::Shards);
    }
    let tail = shards.split_off(backbone_files);
    let encoder = {
        let refs: Vec<&[u8]> = shards.iter().map(Vec::as_slice).collect();
        let set = ShardSet::parse(&refs).map_err(|error| {
            JointBindError::Admission(BundleError::Encoder(EncoderError::Safetensors(error)))
        })?;
        let layout = EncoderLayout::redeye_base(configuration.encoder, WeightLoadMode::Q8Only);
        load_redeye_base(&set, &layout).map_err(JointBindError::Admission)?
    };
    drop(shards);
    drop(config_bytes);

    let (head_file, xray_file) = tail.split_first().ok_or(JointBindError::Shards)?;
    let (joint, dynamic) = if fields.head == HeadArch::JointSchemaV1 {
        let (joint, dynamic) = JointFieldHead::with_dynamic_from_safetensors_with_mode(
            head_file,
            JOINT_HEADS,
            WeightLoadMode::Q8Only,
        )
        .map_err(JointBindError::HeadFile)?;
        (joint, Some(dynamic))
    } else {
        let joint = JointFieldHead::from_safetensors_with_mode(
            head_file,
            JOINT_HEADS,
            WeightLoadMode::Q8Only,
        )
        .map_err(JointBindError::HeadFile)?;
        (joint, None)
    };
    let film = match (film, xray_file.first()) {
        (true, Some(bytes)) => Some(
            FiLMHybridStage3XRayHead::from_safetensors_with_mode(bytes, WeightLoadMode::Q8Only)
                .map_err(JointBindError::HeadFile)?,
        ),
        (false, None) => None,
        _ => return Err(JointBindError::Shards),
    };
    drop(tail);
    let hidden = encoder.config().hidden_size;
    let width = joint.width();
    if joint.hidden() != hidden
        || film
            .as_ref()
            .is_some_and(|head| head.hidden() != hidden || head.width() != width)
    {
        return Err(JointBindError::Widths);
    }

    let a2_names = a2_set.questions().iter().map(|q| q.id.clone()).collect();
    let bound = JointBoundEncoder {
        encoder,
        joint,
        dynamic,
        film,
        decide_lora: None,
        k,
        points: JointPoints { v1, a2, points },
        identity: card.identity(),
        trained: Trained {
            tokenizer: v2.backbone_tokenizer,
            prepass: fields.v3.prepass,
            profile: fields.v3.profile,
            framing: fields.v3.framing,
        },
        a2_names,
        shard_sha256: pins.shards.clone(),
    };

    let (heads, tokens) = bound
        .score_window(&pins.probe.tokens, bound.has_xray(), &Serial)
        .map_err(JointBindError::Probe)?;
    let got = heads.iter().flatten().map(|value| value.to_bits());
    if let Some(index) = got
        .clone()
        .zip(&expected)
        .position(|(got, want)| got != *want)
    {
        return Err(JointBindError::ProbeBits { index });
    }
    if got.count() != expected.len() {
        return Err(JointBindError::ProbeBits {
            index: expected.len(),
        });
    }
    if let (Some(probe), Some(tokens)) = (
        card.v4_parts().and_then(|parts| parts.xray_probe.as_ref()),
        tokens.as_ref(),
    ) {
        let mut index = 0_usize;
        for position in &probe.positions {
            let at = usize::try_from(*position)
                .ok()
                .and_then(|at| at.checked_mul(XRAY_PROBE_QUESTIONS))
                .ok_or(JointBindError::XRayBits { index })?;
            for question in 0..XRAY_PROBE_QUESTIONS {
                let got = at
                    .checked_add(question)
                    .and_then(|place| tokens.get(place))
                    .map(|value| value.to_bits());
                if got.is_none() || got != probe.bits.get(index).copied() {
                    return Err(JointBindError::XRayBits { index });
                }
                index = index.saturating_add(1);
            }
        }
    }
    Ok(bound)
}

/// Wraps a [`ShardSource`] to feed every single byte read into both
/// [`FramedDigest`] (content digest) and [`Sha256`] (shard pin) in one pass,
/// eliminating TOCTOU without holding a duplicate raw shard buffer in RAM.
struct HashingShardSource<'a, S: ShardSource> {
    inner: &'a mut S,
    declared_len: u64,
    read_bytes: u64,
    framed: FramedDigest,
    sha: Sha256,
    overflowed: bool,
}

impl<'a, S: ShardSource> HashingShardSource<'a, S> {
    fn new(inner: &'a mut S) -> Self {
        let declared_len = inner.len();
        Self {
            inner,
            declared_len,
            read_bytes: 0,
            framed: FramedDigest::new(1, declared_len),
            sha: Sha256::new(),
            overflowed: false,
        }
    }

    /// Drain any unread bytes up to `declared_len` so digest verification runs
    /// even if streaming aborted early on a malformed header/tensor.
    fn drain_remaining(&mut self) {
        let mut buf = [0_u8; 8192];
        while self.read_bytes < self.declared_len {
            let rem = self.declared_len.saturating_sub(self.read_bytes);
            let want = usize::try_from(rem).unwrap_or(buf.len()).min(buf.len());
            let Some(slot) = buf.get_mut(..want) else {
                break;
            };
            match self.inner.read_chunk(slot) {
                Ok(0) | Err(ShardReadError) => break,
                Ok(n) => {
                    let Some(got) = slot.get(..n) else {
                        break;
                    };
                    self.read_bytes = self
                        .read_bytes
                        .saturating_add(u64::try_from(n).unwrap_or(u64::MAX));
                    if self.framed.update(got).is_err() {
                        self.overflowed = true;
                    }
                    self.sha.update(got);
                }
            }
        }
    }

    fn finish(self) -> Option<(DigestBytes, [u8; 32])> {
        if self.overflowed || self.read_bytes != self.declared_len {
            return None;
        }
        let content = self.framed.finalize().ok()?;
        let sha = self.sha.finalize();
        Some((content, sha))
    }
}

impl<S: ShardSource> ShardSource for HashingShardSource<'_, S> {
    fn len(&self) -> u64 {
        self.declared_len
    }

    fn read_chunk(&mut self, buf: &mut [u8]) -> Result<usize, ShardReadError> {
        let n = self.inner.read_chunk(buf)?;
        if n > 0 {
            let Some(got) = buf.get(..n) else {
                return Err(ShardReadError);
            };
            self.read_bytes = self
                .read_bytes
                .saturating_add(u64::try_from(n).unwrap_or(u64::MAX));
            if self.framed.update(got).is_err() {
                self.overflowed = true;
            }
            self.sha.update(got);
        }
        Ok(n)
    }
}

/// Streaming single-pass twin of [`admit_joint_card`]: streams backbone
/// weight shards sequentially through a 64 KiB read buffer while computing
/// both their framed BLAKE3 content digests and SHA-256 pins on the exact
/// bytes loaded (zero TOCTOU, zero duplicate raw shard buffer).
///
/// # Errors
///
/// Identical to [`admit_joint_card`].
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "one streaming admission, its checks in the exact documented order"
)]
pub fn admit_joint_card_streaming<K: Q8Kernels + Sync, S: ShardSource>(
    card_bytes: &[u8],
    pin: &EncoderPin,
    sets: EncoderSets<'_>,
    backbone_sources: &mut [S],
    head_shard: Vec<u8>,
    xray_shard: Option<Vec<u8>>,
    configuration_bytes: &[u8],
    k: K,
) -> Result<JointBoundEncoder<K>, JointBindError> {
    if digest(1, card_bytes) != pin.card {
        return Err(JointBindError::CardDigest);
    }
    let card = ModelCard::decode(card_bytes).map_err(JointBindError::CardBytes)?;
    let (Description::V4(description), Some(pins), Some(v4_parts)) =
        (card.description(), card.pins(), card.v4_parts())
    else {
        return Err(JointBindError::Version);
    };
    if pins.measured_on != MeasuredOn::RedeyeQ8 {
        return Err(JointBindError::MeasuredOn);
    }
    let fields = description.fields();
    let v2 = &fields.v3.v2;
    if v2.tier != ModelTier::Encoder(pin.tier) {
        return Err(JointBindError::Tier);
    }
    if fields.backbone != BackboneArch::RedeyeBaseV1 {
        return Err(JointBindError::Backbone);
    }
    if !fields.head.is_joint() {
        return Err(JointBindError::Head);
    }
    if fields.xray == XRayHeadKind::SpanV21 {
        return Err(JointBindError::XRayKind);
    }

    let a2_set = sets.a2.ok_or(JointBindError::QuestionSet)?;
    let (v1, a2) = (sets.v1.digest(), a2_set.digest());
    if v2.question_sets.len() != 2
        || !v2.question_sets.contains(&v1)
        || !v2.question_sets.contains(&a2)
    {
        return Err(JointBindError::QuestionSet);
    }
    let v1_ids = sets
        .v1
        .questions()
        .iter()
        .map(|question| question.id.as_str());
    let a2_ids = a2_set
        .questions()
        .iter()
        .map(|question| question.id.as_str());
    if !v1_ids.eq(V1_QUESTIONS)
        || !a2_ids.eq(CANONICAL_FIELDS.iter().skip(V1_FIELDS).copied())
        || !cautious_nouls(sets.v1)
        || !cautious_nouls(a2_set)
    {
        return Err(JointBindError::Questions);
    }
    let order = (0..V1_FIELDS)
        .map(|question| (v1, question))
        .chain((0..A2_FIELDS).map(|question| (a2, question)));
    let mut points = Vec::new();
    points
        .try_reserve_exact(JOINT_FIELDS)
        .map_err(|_| JointBindError::Probe(EncoderError::Resource))?;
    for (field, (set, question)) in order.enumerate() {
        let point = u16::try_from(question)
            .ok()
            .and_then(|question| card.point(&set, question))
            .ok_or(JointBindError::Points { field })?;
        points.push(*point);
    }
    if v4_parts.points.len() != JOINT_FIELDS {
        return Err(JointBindError::Points {
            field: JOINT_FIELDS,
        });
    }

    let film = fields.xray == XRayHeadKind::FiLMHybridStage3;
    let named: Vec<&DigestBytes> = v2
        .backbone_weights
        .iter()
        .chain(v2.head.as_ref())
        .chain(fields.xray_weights.as_ref())
        .collect();
    let backbone_count = v2.backbone_weights.len();
    let total_shards = backbone_sources
        .len()
        .saturating_add(1)
        .saturating_add(usize::from(xray_shard.is_some()));
    if backbone_sources.len() != backbone_count
        || total_shards != named.len()
        || pins.shards.len() != named.len()
        || v2.head.is_none()
        || film != xray_shard.is_some()
    {
        return Err(JointBindError::Shards);
    }

    // Stream and hash every backbone shard in one sequential pass.
    let mut hashing: Vec<HashingShardSource<'_, S>> = backbone_sources
        .iter_mut()
        .map(HashingShardSource::new)
        .collect();
    let stream_res = OwnedShardSet::parse_streaming(&mut hashing);
    if stream_res.is_err() {
        for h in &mut hashing {
            h.drain_remaining();
        }
    }
    let mut backbone_digests = Vec::new();
    backbone_digests
        .try_reserve_exact(backbone_count)
        .map_err(|_| JointBindError::Probe(EncoderError::Resource))?;
    for (shard, h) in hashing.into_iter().enumerate() {
        let Some(pair) = h.finish() else {
            return Err(JointBindError::Weights { shard });
        };
        backbone_digests.push(pair);
    }
    // Check all content digests first (backbone, head, optional xray), then all SHA-256 pins.
    for (shard, ((got_content, _), want)) in backbone_digests.iter().zip(&named).enumerate() {
        if got_content != *want {
            return Err(JointBindError::Weights { shard });
        }
    }
    if let Some(want_head) = named.get(backbone_count) {
        if digest(1, &head_shard) != **want_head {
            return Err(JointBindError::Weights {
                shard: backbone_count,
            });
        }
    } else {
        return Err(JointBindError::Shards);
    }
    if let Some(xray_bytes) = xray_shard.as_deref() {
        let xray_idx = backbone_count.saturating_add(1);
        if let Some(want_xray) = named.get(xray_idx) {
            if digest(1, xray_bytes) != **want_xray {
                return Err(JointBindError::Weights { shard: xray_idx });
            }
        } else {
            return Err(JointBindError::Shards);
        }
    }
    for (shard, ((_, got_sha), want)) in backbone_digests.iter().zip(&pins.shards).enumerate() {
        if got_sha != want {
            return Err(JointBindError::ShardDigest { shard });
        }
    }
    if let Some(want_head_sha) = pins.shards.get(backbone_count) {
        if shard_digest(&head_shard) != *want_head_sha {
            return Err(JointBindError::ShardDigest {
                shard: backbone_count,
            });
        }
    } else {
        return Err(JointBindError::Shards);
    }
    if let Some(xray_bytes) = xray_shard.as_deref() {
        let xray_idx = backbone_count.saturating_add(1);
        if let Some(want_xray_sha) = pins.shards.get(xray_idx) {
            if shard_digest(xray_bytes) != *want_xray_sha {
                return Err(JointBindError::ShardDigest { shard: xray_idx });
            }
        } else {
            return Err(JointBindError::Shards);
        }
    }

    let mut owned_shards = stream_res.map_err(|error| {
        JointBindError::Admission(BundleError::Encoder(EncoderError::Safetensors(error)))
    })?;

    let configuration = read_redeye_base_configuration(configuration_bytes, &fields.v3)
        .map_err(JointBindError::Configuration)?;
    let floor = probe_floor(fields.v3.profile, configuration.sliding_window);
    if pins.probe.tokens.len() < floor {
        return Err(JointBindError::ProbeFloor {
            tokens: pins.probe.tokens.len(),
            floor,
        });
    }
    let probe_bits = |set: &DigestBytes, width: usize| {
        pins.probe
            .heads
            .iter()
            .find(|head| head.set == *set)
            .map(|head| head.bits.as_slice())
            .filter(|bits| bits.len() == width)
            .ok_or(JointBindError::ProbeWidth)
    };
    let expected: Vec<u32> = probe_bits(&v1, V1_FIELDS)?
        .iter()
        .chain(probe_bits(&a2, A2_FIELDS)?)
        .copied()
        .collect();

    let layout = EncoderLayout::redeye_base(configuration.encoder, WeightLoadMode::Q8Only);
    let encoder =
        load_redeye_base_owned(&mut owned_shards, &layout).map_err(JointBindError::Admission)?;
    drop(owned_shards);

    let (joint, dynamic) = if fields.head == HeadArch::JointSchemaV1 {
        let (joint, dynamic) = JointFieldHead::with_dynamic_from_safetensors_with_mode(
            &head_shard,
            JOINT_HEADS,
            WeightLoadMode::Q8Only,
        )
        .map_err(JointBindError::HeadFile)?;
        (joint, Some(dynamic))
    } else {
        let joint = JointFieldHead::from_safetensors_with_mode(
            &head_shard,
            JOINT_HEADS,
            WeightLoadMode::Q8Only,
        )
        .map_err(JointBindError::HeadFile)?;
        (joint, None)
    };
    drop(head_shard);

    let film = match (film, xray_shard.as_deref()) {
        (true, Some(bytes)) => Some(
            FiLMHybridStage3XRayHead::from_safetensors_with_mode(bytes, WeightLoadMode::Q8Only)
                .map_err(JointBindError::HeadFile)?,
        ),
        (false, None) => None,
        _ => return Err(JointBindError::Shards),
    };
    drop(xray_shard);

    let hidden = encoder.config().hidden_size;
    let width = joint.width();
    if joint.hidden() != hidden
        || film
            .as_ref()
            .is_some_and(|head| head.hidden() != hidden || head.width() != width)
    {
        return Err(JointBindError::Widths);
    }

    let a2_names = a2_set.questions().iter().map(|q| q.id.clone()).collect();
    let bound = JointBoundEncoder {
        encoder,
        joint,
        dynamic,
        film,
        decide_lora: None,
        k,
        points: JointPoints { v1, a2, points },
        identity: card.identity(),
        trained: Trained {
            tokenizer: v2.backbone_tokenizer,
            prepass: fields.v3.prepass,
            profile: fields.v3.profile,
            framing: fields.v3.framing,
        },
        a2_names,
        shard_sha256: pins.shards.clone(),
    };

    let (heads, tokens) = bound
        .score_window(&pins.probe.tokens, bound.has_xray(), &Serial)
        .map_err(JointBindError::Probe)?;
    let got = heads.iter().flatten().map(|value| value.to_bits());
    if let Some(index) = got
        .clone()
        .zip(&expected)
        .position(|(got, want)| got != *want)
    {
        return Err(JointBindError::ProbeBits { index });
    }
    if got.count() != expected.len() {
        return Err(JointBindError::ProbeBits {
            index: expected.len(),
        });
    }
    if let (Some(probe), Some(tokens)) = (
        card.v4_parts().and_then(|parts| parts.xray_probe.as_ref()),
        tokens.as_ref(),
    ) {
        let mut index = 0_usize;
        for position in &probe.positions {
            let at = usize::try_from(*position)
                .ok()
                .and_then(|at| at.checked_mul(XRAY_PROBE_QUESTIONS))
                .ok_or(JointBindError::XRayBits { index })?;
            for question in 0..XRAY_PROBE_QUESTIONS {
                let got = at
                    .checked_add(question)
                    .and_then(|place| tokens.get(place))
                    .map(|value| value.to_bits());
                if got.is_none() || got != probe.bits.get(index).copied() {
                    return Err(JointBindError::XRayBits { index });
                }
                index = index.saturating_add(1);
            }
        }
        if index != probe.bits.len() {
            return Err(JointBindError::XRayBits { index });
        }
    }

    Ok(bound)
}
