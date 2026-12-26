//! Raw text in, an encoder's scores out: the high-level text scoring entry
//! point for version 3 encoders (bridging `redeye-text` and `redeye-model`).
//!
//! [`score_text`] takes an encoder [`crate::encoder_annotate::admit_card`]
//! admitted, the tokenizer's artifact, the task's text or none, and the
//! content's text. In this order:
//!
//! 1. the artifact's content digest must be the description's tokenizer
//!    (field 2), before the artifact is read;
//! 2. the pre-pass the description names is applied to the task and the
//!    content: `boundary` is `EncoderBpe::encode_ordinary_sanitized`;
//!    `decode-v4` is `EncoderBpe::encode_ordinary_decoded` (three-pass cap,
//!    each piece decoded independently as `sanitize_boundary_v4` does);
//!    `decode-v5` is `EncoderBpe::encode_ordinary_decoded_v5` (`decode-v4`,
//!    then each piece's own footer of its prose Base64 and hex);
//! 3. each piece is tokenized by itself: `TASK\n`, the task, `\n`,
//!    `CONTENT\n` and the content. No task (`None`) has no task line; an
//!    empty task (`Some("")`) is a task, its line and `\n` with no ids
//!    between (the v3 format specification section 5, item 2);
//! 4. no piece may hold a special id or an id outside the encoder's
//!    vocabulary. Redeye's tokenizer never produces a special id from text, so
//!    this is a check, not a replacement (the v3 format specification section 5, item 5);
//! 5. the windows are cut by the description's framing
//!    ([`crate::framing`]) at its profile, as many as the content needs, and
//!    every window is run, one at a time: each is built, scored and folded
//!    into the running largest logits before the next, so memory does not
//!    grow with their count;
//! 6. each question keeps its largest logit over the windows, as
//!    [`crate::encoder_runner`]'s join does.
//!
//! **Cut text is a type of its own.** [`score_text`] refuses a task longer
//! than the profile's `task_max` and returns [`WholeScores`]: scores on the
//! whole text. Only [`score_text_cutting_task`] cuts such a task, as the
//! trainer did, and its result is a [`TextScores`]: [`TextScores::Whole`]
//! when nothing was cut, and [`TextScores::TaskCut`], a [`CutScores`] with
//! both lengths, when the task was cut. There is no conversion from
//! [`CutScores`] to [`WholeScores`], so a score on cut text cannot be
//! passed on as a score on the whole without matching on the cut.
//!
//! **Settling is never dropped.** [`WholeScores`], [`CutScores`] and
//! [`TextScores`] each carry [`Settling`] (`Unsettled` when either task or
//! content was still changing after three passes of `decode-v4` or
//! `decode-v5`, a decoded view of `decode-v5` included, always
//! `Settled` under `boundary`; settling rule).
//!
//! No error value holds text or a token id.
//!
//! **Admitted once, scored many times.** [`AdmittedTokenizer`] checks the
//! artifact's digest against the description and parses its table once;
//! [`score_ids`] then scores body ids a caller tokenized with it (keeping
//! their byte spans for attribution), through any [`Executor`], and, when
//! asked, returns every window's X-Ray token logits from the same encoder
//! pass ([`crate::encoder_bundle::AdmittedMultiHeadEncoder::score_with_xray`]).
//! Its head logits are [`score_text_cutting_task`]'s, bit for bit, for the
//! same text, with X-Ray on or off and for every thread count.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;
use core::ops::Range;

use crate::decide_lora::{
    DecideLayoutKind, legacy_decision_doc_budget, pack_decision_tokens, pack_shared_state_chunks,
    shared_state_doc_budget,
};
use crate::encoder::EncoderError;
use crate::exec::Executor;
use crate::ops;
use crate::prim;
use crate::quant_i8::Q8Kernels;
use crate::window::{self, WindowError};
use crate::xray::XRaySpanHead;
use redeye_core::bounds::encoder::ENCODER_OPTIONS_MAX;
use redeye_core::hash::{DigestBytes, digest};
pub use redeye_text::Settling;
use redeye_text::{EncoderBpe, Refusal};

use crate::encoder_annotate::{CardBoundEncoder, Trained};
use crate::encoder_joint::{EncodedQuestion, JointBoundEncoder};
use crate::encoder_runner::{RunnerError, fold_window};
use crate::framing::{self, FramingError, LineIds, TaskMode, TaskRead};
use crate::identity::{Framing, Prepass};

/// The fixed lines framing value 1 writes, each tokenized by itself.
pub const TASK_LINE: &str = "TASK\n";
/// The line that closes the task.
pub const NEWLINE: &str = "\n";
/// The line that opens the content, in every window.
pub const CONTENT_LINE: &str = "CONTENT\n";

/// Each question's largest logit over the windows of the whole text: the
/// task, if there was one, was read whole. Carries whether the pre-pass
/// settled (settling rule: unsettled text is never passed on silently).
#[derive(Clone, Debug, PartialEq)]
pub struct WholeScores {
    windows: usize,
    heads: Vec<Vec<f32>>,
    settling: Settling,
}

impl WholeScores {
    /// The windows run.
    #[must_use]
    pub const fn windows(&self) -> usize {
        self.windows
    }

    /// Every head's logits, the heads in the encoder's order.
    #[must_use]
    pub fn heads(&self) -> &[Vec<f32>] {
        &self.heads
    }

    /// One question's logit: head `head`, question `question`.
    #[must_use]
    pub fn log_odds(&self, head: usize, question: usize) -> Option<f32> {
        self.heads.get(head)?.get(question).copied()
    }

    /// Whether the pre-pass settled on both the task and the content.
    /// Always [`Settling::Settled`] under [`Prepass::Boundary`];
    /// [`Settling::Unsettled`] under [`Prepass::DecodeV4`] or
    /// [`Prepass::DecodeV5`] if either piece (or, under `DecodeV5`, one of
    /// its decoded views) was still changing after three passes.
    #[must_use]
    pub const fn settling(&self) -> Settling {
        self.settling
    }
}

/// Each question's largest logit over the windows of a text whose task was
/// cut to its first `task_max` ids. Not a score on the whole text: it has
/// no conversion to [`WholeScores`]. Carries whether the pre-pass settled.
#[derive(Clone, Debug, PartialEq)]
pub struct CutScores {
    windows: usize,
    heads: Vec<Vec<f32>>,
    settling: Settling,
    had: usize,
    read: usize,
}

impl CutScores {
    /// The windows run.
    #[must_use]
    pub const fn windows(&self) -> usize {
        self.windows
    }

    /// Every head's logits over the cut text.
    #[must_use]
    pub fn heads(&self) -> &[Vec<f32>] {
        &self.heads
    }

    /// One question's logit over the cut text.
    #[must_use]
    pub fn log_odds(&self, head: usize, question: usize) -> Option<f32> {
        self.heads.get(head)?.get(question).copied()
    }

    /// Whether the pre-pass settled on both the task and the content.
    #[must_use]
    pub const fn settling(&self) -> Settling {
        self.settling
    }

    /// The ids the task had.
    #[must_use]
    pub const fn task_ids(&self) -> usize {
        self.had
    }

    /// The ids of the task the windows read.
    #[must_use]
    pub const fn read_ids(&self) -> usize {
        self.read
    }
}

/// What [`score_text_cutting_task`] read: every use must match on it.
#[derive(Clone, Debug, PartialEq)]
pub enum TextScores {
    /// Nothing was cut.
    Whole(WholeScores),
    /// The task was cut.
    TaskCut(CutScores),
}

impl TextScores {
    /// Whether the pre-pass settled on both the task and the content.
    #[must_use]
    pub const fn settling(&self) -> Settling {
        match self {
            TextScores::Whole(scores) => scores.settling(),
            TextScores::TaskCut(scores) => scores.settling(),
        }
    }
}

/// Why a text gave no scores. No variant holds text or a token id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextError {
    /// The encoder was not admitted from a version 3 card.
    Untrained,
    /// The artifact's content digest is not the description's tokenizer.
    TokenizerDigest,
    /// The admitted tokenizer's preprocessing profile does not match the
    /// encoder's trained pre-pass.
    PrepassMismatch,
    /// The tokenizer refused its artifact.
    TokenizerArtifact,
    /// The artifact names no CLS or no SEP id, they are equal, or one is
    /// outside the encoder's vocabulary.
    FramingIds,
    /// A text past the tokenizer's input bound.
    TextTooLarge,
    /// The tokenizer refused a piece (an uncovered code point, a resource).
    Tokenize,
    /// A piece holds a special id.
    SpecialId,
    /// A piece holds an id outside the encoder's vocabulary.
    OutOfVocabulary,
    /// The windows could not be cut.
    Framing(FramingError),
    /// The encoder refused a window.
    Encoder(EncoderError),
    /// Logits of another shape than the encoder's heads.
    Shape,
}

impl TextError {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            TextError::Untrained => "redeye-model-text-untrained",
            TextError::TokenizerDigest => "redeye-model-text-tokenizer-digest",
            TextError::PrepassMismatch => "redeye-model-text-prepass-mismatch",
            TextError::TokenizerArtifact => "redeye-model-text-tokenizer-artifact",
            TextError::FramingIds => "redeye-model-text-framing-ids",
            TextError::TextTooLarge => "redeye-model-text-too-large",
            TextError::Tokenize => "redeye-model-text-tokenize",
            TextError::SpecialId => "redeye-model-text-special-id",
            TextError::OutOfVocabulary => "redeye-model-text-out-of-vocabulary",
            TextError::Framing(error) => error.name(),
            TextError::Encoder(_) => "redeye-model-text-encoder",
            TextError::Shape => "redeye-model-text-shape",
        }
    }
}

/// `bound`'s scores on `task` (or none) and `content`, read whole.
///
/// # Errors
///
/// In this order, each by name: [`TextError::Untrained`];
/// [`TextError::TokenizerDigest`] before the artifact is read;
/// [`TextError::TokenizerArtifact`]; [`TextError::FramingIds`];
/// [`TextError::TextTooLarge`] and
/// [`TextError::Tokenize`] from the tokenizer; [`TextError::SpecialId`] and
/// [`TextError::OutOfVocabulary`] for any piece; [`TextError::Framing`]
/// (`TaskTooLong` for a task past `task_max`); then [`TextError::Encoder`]
/// from a window and [`TextError::Shape`].
pub fn score_text<K: Q8Kernels>(
    bound: &CardBoundEncoder<K>,
    artifact: &[u8],
    task: Option<&str>,
    content: &str,
) -> Result<WholeScores, TextError> {
    let (scored, _) = run(bound, artifact, task, content, TaskMode::Refuse)?;
    Ok(scored)
}

/// [`score_text`], except that a task past the profile's `task_max` is cut
/// to its first `task_max` ids, as the trainer did, and the result says so.
///
/// # Errors
///
/// As [`score_text`], with no `TaskTooLong`.
pub fn score_text_cutting_task<K: Q8Kernels>(
    bound: &CardBoundEncoder<K>,
    artifact: &[u8],
    task: Option<&str>,
    content: &str,
) -> Result<TextScores, TextError> {
    let (scored, task) = run(bound, artifact, task, content, TaskMode::CutAsTrained)?;
    Ok(match task {
        TaskRead::Cut { had, read } => TextScores::TaskCut(CutScores {
            windows: scored.windows,
            heads: scored.heads,
            settling: scored.settling,
            had,
            read,
        }),
        TaskRead::None | TaskRead::Whole { .. } => TextScores::Whole(scored),
    })
}

/// A tokenizer refusal, with what it holds of the text dropped.
const fn tokenize_error(refusal: Refusal) -> TextError {
    match refusal {
        Refusal::AnnotationInputTooLarge => TextError::TextTooLarge,
        _ => TextError::Tokenize,
    }
}

/// Every id of every piece: none a special id (the v3 format specification section 5,
/// item 5: Redeye's tokenizer cannot produce one, so one is refused, never
/// replaced) and none outside the encoder's vocabulary.
fn check_ids(
    pieces: &[&[u32]],
    special: impl Fn(u32) -> bool,
    outside: impl Fn(u32) -> bool,
) -> Result<(), TextError> {
    for &id in pieces.iter().copied().flatten() {
        if special(id) {
            return Err(TextError::SpecialId);
        }
        if outside(id) {
            return Err(TextError::OutOfVocabulary);
        }
    }
    Ok(())
}

/// The ids every window frames its pieces with, from one tokenizer.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Lines {
    cls: u32,
    sep: u32,
    task_line: Vec<u32>,
    newline: Vec<u32>,
    content_line: Vec<u32>,
}

/// CLS and SEP (named, distinct, inside the vocabulary of `vocab` ids) and
/// the fixed lines, each tokenized by itself.
fn lines_of(tokenizer: &EncoderBpe<'_>, vocab: usize) -> Result<Lines, TextError> {
    let outside = |id: u32| !usize::try_from(id).is_ok_and(|id| id < vocab);
    let (Some(cls), Some(sep)) = (tokenizer.cls_id(), tokenizer.sep_id()) else {
        return Err(TextError::FramingIds);
    };
    if cls == sep || outside(cls) || outside(sep) {
        return Err(TextError::FramingIds);
    }
    let fixed = |line: &str| tokenizer.encode_ordinary(line).map_err(tokenize_error);
    Ok(Lines {
        cls,
        sep,
        task_line: fixed(TASK_LINE)?,
        newline: fixed(NEWLINE)?,
        content_line: fixed(CONTENT_LINE)?,
    })
}

/// One piece of text through the description's pre-pass and tokenizer, and
/// whether the pre-pass settled.
fn encode_piece(
    tokenizer: &EncoderBpe<'_>,
    prepass: Prepass,
    piece: &str,
) -> Result<(Vec<u32>, Settling), TextError> {
    match prepass {
        Prepass::Boundary => tokenizer
            .encode_ordinary_sanitized(piece)
            .map(|ids| (ids, Settling::Settled))
            .map_err(tokenize_error),
        Prepass::DecodeV4 => tokenizer
            .encode_ordinary_decoded(piece)
            .map(|decoded| (decoded.value, decoded.settling))
            .map_err(tokenize_error),
        Prepass::DecodeV5 => tokenizer
            .encode_ordinary_decoded_v5(piece)
            .map(|decoded| (decoded.value, decoded.settling))
            .map_err(tokenize_error),
        Prepass::DecodeV6 => tokenizer
            .encode_ordinary_decoded_v6(piece)
            .map(|decoded| (decoded.value, decoded.settling))
            .map_err(tokenize_error),
    }
}

/// A tokenizer artifact admitted once for one card-bound encoder: its
/// content digest is the description's tokenizer (field 2), its table is
/// parsed and owned, and its framing ids are checked against the encoder's
/// vocabulary. Encoding with it never parses the artifact again.
#[derive(Debug)]
pub struct AdmittedTokenizer {
    table: EncoderBpe<'static>,
    digest: DigestBytes,
    prepass: Prepass,
    lines: Lines,
}

impl AdmittedTokenizer {
    /// Admit `artifact` for `bound`.
    ///
    /// # Errors
    ///
    /// [`TextError::Untrained`]; [`TextError::TokenizerDigest`] before the
    /// artifact is read; [`TextError::TokenizerArtifact`];
    /// [`TextError::FramingIds`]; a fixed line's tokenizer refusal.
    pub fn admit<K: Q8Kernels>(
        bound: &CardBoundEncoder<K>,
        artifact: Vec<u8>,
    ) -> Result<AdmittedTokenizer, TextError> {
        let trained = bound.trained().ok_or(TextError::Untrained)?;
        AdmittedTokenizer::admit_trained(trained, bound.encoder().config().vocab_size, artifact)
    }

    /// Admit `artifact` for a version 4 card's encoder `bound`, as
    /// [`AdmittedTokenizer::admit`] does.
    ///
    /// # Errors
    ///
    /// As [`AdmittedTokenizer::admit`], but for [`TextError::Untrained`]:
    /// a version 4 encoder always says what it reads its text by.
    pub fn admit_joint<K: Q8Kernels>(
        bound: &JointBoundEncoder<K>,
        artifact: Vec<u8>,
    ) -> Result<AdmittedTokenizer, TextError> {
        AdmittedTokenizer::admit_trained(bound.trained(), bound.config().vocab_size, artifact)
    }

    fn admit_trained(
        trained: &Trained,
        vocab_size: usize,
        artifact: Vec<u8>,
    ) -> Result<AdmittedTokenizer, TextError> {
        if digest(1, &artifact) != trained.tokenizer {
            return Err(TextError::TokenizerDigest);
        }
        let table = EncoderBpe::new_owned(artifact).map_err(|_| TextError::TokenizerArtifact)?;
        let lines = lines_of(&table, vocab_size)?;
        Ok(AdmittedTokenizer {
            table,
            digest: trained.tokenizer,
            prepass: trained.prepass,
            lines,
        })
    }

    /// The admitted table (for span tokenization of a pre-passed body).
    #[must_use]
    pub const fn table(&self) -> &EncoderBpe<'static> {
        &self.table
    }

    /// The artifact's content digest (the description's tokenizer).
    #[must_use]
    pub const fn digest(&self) -> DigestBytes {
        self.digest
    }

    /// The CLS id.
    #[must_use]
    pub const fn cls(&self) -> u32 {
        self.lines.cls
    }

    /// The SEP id.
    #[must_use]
    pub const fn sep(&self) -> u32 {
        self.lines.sep
    }

    /// `piece` through the description's pre-pass and this table, as
    /// [`score_text`] reads a task, and whether the pre-pass settled.
    ///
    /// # Errors
    ///
    /// [`TextError::TextTooLarge`] or [`TextError::Tokenize`].
    pub fn encode(&self, piece: &str) -> Result<(Vec<u32>, Settling), TextError> {
        encode_piece(&self.table, self.prepass, piece)
    }
}

/// One window's X-Ray token logits, from the pass that scored it.
#[derive(Clone, Debug, PartialEq)]
pub struct XRayWindow {
    /// The body ids the window read.
    pub range: Range<usize>,
    /// The ids before the body (CLS, the task's lines, `CONTENT\n`).
    pub head_len: usize,
    /// Every window id's logits, `n_questions` per id, row-major.
    pub logits: Vec<f32>,
}

/// What [`score_ids`] read: each head's largest logit over the windows, the
/// combined settling, how much of the task the windows read and, when asked,
/// every window's X-Ray token logits.
#[derive(Clone, Debug, PartialEq)]
pub struct ScoredIds {
    windows: usize,
    heads: Vec<Vec<f32>>,
    settling: Settling,
    task: TaskRead,
    xray: Vec<XRayWindow>,
}

impl ScoredIds {
    /// The windows run.
    #[must_use]
    pub const fn windows(&self) -> usize {
        self.windows
    }

    /// Every head's logits, the heads in the encoder's order.
    #[must_use]
    pub fn heads(&self) -> &[Vec<f32>] {
        &self.heads
    }

    /// Whether the pre-pass settled on both the task and the body.
    #[must_use]
    pub const fn settling(&self) -> Settling {
        self.settling
    }

    /// How much of the task the windows read.
    #[must_use]
    pub const fn task(&self) -> TaskRead {
        self.task
    }

    /// Every window's X-Ray token logits (empty when none was asked for).
    #[must_use]
    pub fn xray(&self) -> &[XRayWindow] {
        &self.xray
    }
}

/// Score `body` (ids `tok` gave for a pre-passed content text, which
/// settled as `body_settling`) with `task` (or none) under `mode`, every
/// window through `exec`, and, with `xray`, every window's token logits
/// from the same pass.
///
/// # Errors
///
/// [`TextError::Untrained`]; [`TextError::TokenizerDigest`] for a tokenizer
/// admitted for another description; then as [`score_text`] from the task's
/// tokenization on; `Encoder(Shape)` for an X-Ray head of another width.
#[allow(
    clippy::too_many_arguments,
    reason = "one entry point: encoder, tokenizer, both texts, task rule, attribution, executor"
)]
pub fn score_ids<K: Q8Kernels + Sync, E: Executor + ?Sized>(
    bound: &CardBoundEncoder<K>,
    tok: &AdmittedTokenizer,
    task: Option<&str>,
    body: &[u32],
    body_settling: Settling,
    mode: TaskMode,
    xray: Option<&XRaySpanHead>,
    exec: &E,
) -> Result<ScoredIds, TextError> {
    let trained = bound.trained().ok_or(TextError::Untrained)?;
    if tok.digest != trained.tokenizer {
        return Err(TextError::TokenizerDigest);
    }
    if tok.prepass != trained.prepass {
        return Err(TextError::PrepassMismatch);
    }
    let (task_ids, task_settling) = match task.map(|t| tok.encode(t)).transpose()? {
        Some((ids, settling)) => (Some(ids), settling),
        None => (None, Settling::Settled),
    };
    let encoder = bound.encoder();
    core_windows(
        &Bound {
            trained,
            vocab: encoder.config().vocab_size,
            widths: &head_widths(bound),
        },
        &tok.table,
        &tok.lines,
        task_ids.as_deref(),
        task_settling,
        body,
        body_settling,
        mode,
        |window| encoder.score_with_xray(window, xray, exec),
    )
}

/// [`score_ids`] for a version 4 card's encoder: the same framing, the
/// same windows and the same fold of each question's largest raw logit
/// over the windows, the heads `V1` and then `A2` from the joint head, and,
/// when `xray` is asked for and the encoder has the `FiLM` X-Ray head, each
/// window's token scores. Calibration is the caller's, after this fold
/// (`crate::card::calibrated_ppm`).
///
/// # Errors
///
/// As [`score_ids`].
#[allow(
    clippy::too_many_arguments,
    reason = "score_ids's arguments, the X-Ray head a flag of the bound encoder's own"
)]
pub fn score_ids_joint<K: Q8Kernels + Sync, E: Executor + ?Sized>(
    bound: &JointBoundEncoder<K>,
    tok: &AdmittedTokenizer,
    task: Option<&str>,
    body: &[u32],
    body_settling: Settling,
    mode: TaskMode,
    xray: bool,
    exec: &E,
) -> Result<ScoredIds, TextError> {
    score_ids_joint_with_loops(
        bound,
        tok,
        task,
        body,
        body_settling,
        mode,
        bound.default_loops(),
        xray,
        exec,
    )
}

/// [`score_ids_joint`] running an explicit recurrent-depth count `loops`
/// (`1..=bound.max_loops()`).
///
/// # Errors
///
/// As [`score_ids_joint`], plus `Encoder(EncoderError::Bound)` when `loops`
/// is zero or exceeds `bound.max_loops()`.
#[allow(
    clippy::too_many_arguments,
    reason = "score_ids_joint twin with explicit recurrent-depth loop count"
)]
pub fn score_ids_joint_with_loops<K: Q8Kernels + Sync, E: Executor + ?Sized>(
    bound: &JointBoundEncoder<K>,
    tok: &AdmittedTokenizer,
    task: Option<&str>,
    body: &[u32],
    body_settling: Settling,
    mode: TaskMode,
    loops: usize,
    xray: bool,
    exec: &E,
) -> Result<ScoredIds, TextError> {
    let trained = bound.trained();
    if tok.digest != trained.tokenizer {
        return Err(TextError::TokenizerDigest);
    }
    if tok.prepass != trained.prepass {
        return Err(TextError::PrepassMismatch);
    }
    let (task_ids, task_settling) = match task.map(|t| tok.encode(t)).transpose()? {
        Some((ids, settling)) => (Some(ids), settling),
        None => (None, Settling::Settled),
    };
    core_windows(
        &Bound {
            trained,
            vocab: bound.config().vocab_size,
            widths: &bound.head_widths(),
        },
        &tok.table,
        &tok.lines,
        task_ids.as_deref(),
        task_settling,
        body,
        body_settling,
        mode,
        |window| bound.score_window_with_loops(window, loops, xray, exec),
    )
}

/// The dynamic-option answer of a version 4 joint encoder over a document's
/// windows (`score_options_joint`): cautious-window logits, deterministic
/// two-pass softmax probabilities, and winning option index.
#[derive(Clone, Debug, PartialEq)]
pub struct ScoredOptions {
    /// The windows run.
    pub windows: usize,
    /// The winning (cautious) window's raw option logits, one per option.
    pub logits: Vec<f32>,
    /// Deterministic two-pass softmax probabilities of [`Self::logits`].
    pub probabilities: Vec<f32>,
    /// Index of the highest-scoring option in [`Self::logits`].
    pub winner: usize,
    /// Whether the pre-pass settled across question, options, task, and content.
    pub settling: Settling,
    /// Whether the task fit within `task_max` or was cut.
    pub task: TaskRead,
}

/// Maximum inner tokens encoded for a short dynamic question or option string
/// (`[CLS] + ids[..=62] + [SEP]` <= 64), matching Python `encode_short_text_vecs`.
const SHORT_POLICY_INNER_MAX: usize = 62;

/// Score a caller-defined dynamic policy question and its `options` (`2..=ENCODER_OPTIONS_MAX`)
/// against `content` (with optional `task`) through a version 4 [`JointBoundEncoder`]'s
/// isolated [`crate::joint_head::DynamicOptionHead`].
///
/// Multi-window documents are joined cautiously: each window's logits pass through
/// exact two-pass softmax (`crate::ops::softmax`), keeping the window whose option 0
/// (the nominal/benign baseline) has the lowest probability (ties keep the earliest window).
///
/// # Errors
///
/// `TextError::Shape` when the kit lacks a dynamic option head or `options.len()` is outside
/// `2..=ENCODER_OPTIONS_MAX`, or any tokenizer, framing, or encoder refusal.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "matches score_ids_joint plus short-policy encoding and cautious multi-window join"
)]
pub fn score_options_joint<K: Q8Kernels + Sync, E: Executor + ?Sized>(
    bound: &JointBoundEncoder<K>,
    tok: &AdmittedTokenizer,
    question: &str,
    options: &[&str],
    task: Option<&str>,
    content: &str,
    mode: TaskMode,
    exec: &E,
) -> Result<ScoredOptions, TextError> {
    if !bound.has_dynamic() || options.len() < 2 || options.len() > ENCODER_OPTIONS_MAX {
        return Err(TextError::Shape);
    }
    let trained = bound.trained();
    if tok.digest != trained.tokenizer {
        return Err(TextError::TokenizerDigest);
    }
    if tok.prepass != trained.prepass {
        return Err(TextError::PrepassMismatch);
    }
    let vocab = bound.config().vocab_size;
    let outside = |id: u32| !usize::try_from(id).is_ok_and(|id| id < vocab);
    let Framing::TaskLineContentLineShortLast = trained.framing;

    // 1. Encode question and each option into mean-pooled backbone vectors.
    let (q_ids, q_set) = tok.encode(question)?;
    check_ids(&[&q_ids], |id| tok.table.is_special(id), outside)?;
    let mut settling = q_set;
    let mut short_buf = Vec::new();
    let mut encode_short = |ids: &[u32]| -> Result<Vec<f32>, TextError> {
        short_buf.clear();
        let take = ids.len().min(SHORT_POLICY_INNER_MAX);
        short_buf
            .try_reserve(take.saturating_add(2))
            .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
        short_buf.push(tok.lines.cls);
        if let Some(slice) = ids.get(..take) {
            short_buf.extend_from_slice(slice);
        }
        short_buf.push(tok.lines.sep);
        bound
            .mean_pool_window(&short_buf, exec)
            .map_err(|e| match e {
                EncoderError::TokenOutOfRange { .. } => TextError::OutOfVocabulary,
                other => TextError::Encoder(other),
            })
    };
    let q_vec = encode_short(&q_ids)?;
    let hidden = bound.config().hidden_size;
    let mut o_vecs = Vec::new();
    o_vecs
        .try_reserve_exact(options.len().saturating_mul(hidden))
        .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
    for opt in options {
        let (o_ids, o_set) = tok.encode(opt)?;
        check_ids(&[&o_ids], |id| tok.table.is_special(id), outside)?;
        if o_set == Settling::Unsettled {
            settling = Settling::Unsettled;
        }
        let ov = encode_short(&o_ids)?;
        o_vecs.extend_from_slice(&ov);
    }

    // 2. Encode task & content and frame exact windows.
    let (task_ids, task_set) = match task.map(|t| tok.encode(t)).transpose()? {
        Some((ids, s)) => (Some(ids), s),
        None => (None, Settling::Settled),
    };
    let (body, body_set) = tok.encode(content)?;
    if task_set == Settling::Unsettled || body_set == Settling::Unsettled {
        settling = Settling::Unsettled;
    }
    let pieces = [
        tok.lines.task_line.as_slice(),
        tok.lines.newline.as_slice(),
        tok.lines.content_line.as_slice(),
        task_ids.as_deref().unwrap_or_default(),
        body.as_slice(),
    ];
    check_ids(&pieces, |id| tok.table.is_special(id), outside)?;
    let framed = framing::frame(
        trained.profile,
        tok.lines.cls,
        tok.lines.sep,
        LineIds {
            task_line: &tok.lines.task_line,
            newline: &tok.lines.newline,
            content_line: &tok.lines.content_line,
        },
        task_ids.as_deref(),
        body.len(),
        mode,
    )
    .map_err(TextError::Framing)?;

    // 3. Score every window: binary questions keep the cautious window (lowest
    //    option-0 probability); unordered multi-way choices (`K > 2`) use the
    //    option-order-invariant sorted `(margin, top1)` key.
    let mut best: Option<(WindowSelectionKey, Vec<f32>, Vec<f32>)> = None;
    for index in 0..framed.ranges().len() {
        let window = framed
            .window(&body, tok.lines.sep, index)
            .ok_or(TextError::Encoder(EncoderError::Resource))?;
        let logits = bound
            .score_options(&window, &q_vec, &o_vecs, options.len(), exec)
            .map_err(|e| match e {
                EncoderError::TokenOutOfRange { .. } => TextError::OutOfVocabulary,
                other => TextError::Encoder(other),
            })?;
        if logits.len() != options.len() || logits.iter().any(|v| !v.is_finite()) {
            return Err(TextError::Shape);
        }
        let mut probs = logits.clone();
        ops::softmax(&mut probs).map_err(|_| TextError::Encoder(EncoderError::Nonfinite))?;
        let key = if options.len() == 2 {
            WindowSelectionKey::YesNoNegProb(probs.first().copied().ok_or(TextError::Shape)?)
        } else {
            let (m, t1) = choice_window_key(&logits)?;
            WindowSelectionKey::ChoiceMarginTop1(m, t1)
        };
        let take = match &best {
            None => true,
            Some((prev_key, _, _)) => key.is_better_than(*prev_key),
        };
        if take {
            best = Some((key, logits, probs));
        }
    }
    let (_, logits, probabilities) = best.ok_or(TextError::Shape)?;
    let mut winner = 0_usize;
    let mut best_logit = logits.first().copied().ok_or(TextError::Shape)?;
    for (idx, &val) in logits.iter().enumerate().skip(1) {
        if val > best_logit {
            best_logit = val;
            winner = idx;
        }
    }
    Ok(ScoredOptions {
        windows: framed.ranges().len(),
        logits,
        probabilities,
        winner,
        settling,
        task: framed.task(),
    })
}

/// Maximum candidate options per dynamic question (`64 <= ENCODER_OPTIONS_MAX`).
pub const DECIDE_OPTIONS_MAX: usize = 64;
/// Maximum questions scored together in one shared-context batch.
pub const DECIDE_QUESTIONS_MAX: usize = 32;

const _: () = assert!(DECIDE_OPTIONS_MAX <= ENCODER_OPTIONS_MAX);

/// The structural kind of a dynamic policy question.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuestionKind {
    /// Binary decision (`2` options; `probabilities[1]` is the calibrated `yes` probability).
    YesNo,
    /// Multi-class selection across `2..=DECIDE_OPTIONS_MAX` discrete options.
    Choice,
    /// Ordered ordinal rubric across `2..=DECIDE_OPTIONS_MAX` levels returning both
    /// per-level probabilities and a deterministic expected numeric score.
    Rubric,
}

impl QuestionKind {
    /// Canonical lowercase wire name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::YesNo => "yes_no",
            Self::Choice => "choice",
            Self::Rubric => "rubric",
        }
    }
}

/// One typed question in a shared-context [`score_question_set_joint`] request.
#[derive(Clone, Copy, Debug)]
pub struct DynamicQuestionSpec<'a> {
    /// Binary `YesNo`, multi-way `Choice`, or ordinal `Rubric`.
    pub kind: QuestionKind,
    /// Natural-language question text.
    pub question: &'a str,
    /// Candidate option strings (`2` for `YesNo`; `2..=DECIDE_OPTIONS_MAX` for `Choice`/`Rubric`).
    pub options: &'a [&'a str],
    /// Optional numeric scores per level for `QuestionKind::Rubric` (defaults to `0.0, 1.0, ...`).
    pub rubric_scores: Option<&'a [f32]>,
}

/// Calibration and abstention/escalation policy applied after raw option scoring.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecisionCalibration {
    /// Post-hoc temperature divisor (`>= 1.0`, never sharpens).
    pub temperature: f32,
    /// Abstain / flag for escalation when top-1 calibrated probability `< abstain_below`.
    pub abstain_below: Option<f32>,
    /// Abstain / flag for escalation when `(top1_prob - top2_prob) < min_margin`.
    pub min_margin: Option<f32>,
}

impl Default for DecisionCalibration {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            abstain_below: None,
            min_margin: None,
        }
    }
}

/// Whether the model made a confident local decision or abstained (escalate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecisionVerdict {
    /// Confident local decision within configured thresholds.
    Decided,
    /// Below confidence/margin threshold, an exact top-1 tie, a winner that
    /// moved with option order, or unsettled input; caller should escalate or
    /// review.
    Abstain,
}

impl DecisionVerdict {
    /// Canonical lowercase wire name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Decided => "decided",
            Self::Abstain => "abstain",
        }
    }
}

/// One question's calibrated decision output inside [`ScoredQuestionSet`].
#[derive(Clone, Debug, PartialEq)]
pub struct QuestionDecision {
    /// Question type (`yes_no`, `choice`, or `rubric`).
    pub kind: QuestionKind,
    /// Raw uncalibrated option logits from the winning cautious window.
    pub logits: Vec<f32>,
    /// Temperature-scaled logits (`logit / temperature`).
    pub calibrated_logits: Vec<f32>,
    /// Deterministic two-pass softmax probabilities of [`Self::calibrated_logits`].
    pub probabilities: Vec<f32>,
    /// Index of the highest-probability option (earliest index on exact tie;
    /// such a tie always abstains).
    pub winner: usize,
    /// Top-1 calibrated probability (`probabilities[winner]`).
    pub confidence: f32,
    /// Margin between top-1 and top-2 calibrated probabilities (`top1 - top2`).
    pub margin: f32,
    /// Deterministic Shannon entropy in nats (`-sum p_i * ln(p_i)` via certified `prim::log1p`).
    pub entropy: f32,
    /// Expected ordinal score (`sum p_i * score_i`) when `kind == QuestionKind::Rubric`.
    pub expected_score: Option<f32>,
    /// `Decided` or `Abstain` (escalate).
    pub verdict: DecisionVerdict,
    /// Closed reason code when `verdict == DecisionVerdict::Abstain`.
    pub abstain_reason: Option<&'static str>,
}

/// Result of scoring a batch of typed dynamic questions over ONE shared document context.
#[derive(Clone, Debug, PartialEq)]
pub struct ScoredQuestionSet {
    /// Document windows encoded (each window ran through the backbone exactly once).
    pub windows: usize,
    /// Per-question calibrated decisions, in the caller's question order.
    pub decisions: Vec<QuestionDecision>,
    /// `true` if any question returned [`DecisionVerdict::Abstain`].
    pub any_abstained: bool,
    /// Whether the pre-pass settled across every question, option, task, and content.
    pub settling: Settling,
    /// Whether the task fit within `task_max` or was cut.
    pub task: TaskRead,
}

fn validate_calibration(cal: DecisionCalibration) -> Result<(), TextError> {
    if !cal.temperature.is_finite() || cal.temperature < 1.0 {
        return Err(TextError::Shape);
    }
    if let Some(p) = cal.abstain_below
        && (!p.is_finite() || !(0.0..=1.0).contains(&p))
    {
        return Err(TextError::Shape);
    }
    if let Some(m) = cal.min_margin
        && (!m.is_finite() || !(0.0..=1.0).contains(&m))
    {
        return Err(TextError::Shape);
    }
    Ok(())
}

/// Why a question's own numbers make it abstain, once settling and order
/// consistency have passed.
///
/// An exact top-1/top-2 tie abstains whether or not `min_margin` was asked:
/// the model then prefers neither option, and [`QuestionDecision::winner`]
/// is only the one listed first. It reports the margin reason (its margin
/// is 0), so the closed set of reasons and their wire codes stay as they are.
fn threshold_abstain_reason(
    top1: f32,
    margin: f32,
    cal: DecisionCalibration,
) -> Option<&'static str> {
    if cal.abstain_below.is_some_and(|thr| top1 < thr) {
        Some("confidence_below_threshold")
    } else if margin <= 0.0_f32 || cal.min_margin.is_some_and(|thr| margin < thr) {
        Some("margin_below_threshold")
    } else {
        None
    }
}

fn shannon_entropy_nats(probs: &[f32]) -> Result<f32, TextError> {
    let mut ent = 0.0_f32;
    for &p in probs {
        if !p.is_finite() || p < 0.0 || p > 1.000_01_f32 {
            return Err(TextError::Encoder(EncoderError::Nonfinite));
        }
        // Sum `-p * ln(p)` via certified `prim::log1p(p - 1.0)` over every `p > 0`
        // where `p - 1.0 > -1.0` in IEEE-754 binary32 (below 2^-25, p * ln(p) -> 0).
        let x = p - 1.0_f32;
        if p > 0.0_f32 && x > -1.0_f32 {
            let ln_p = prim::log1p(x).map_err(|_| TextError::Encoder(EncoderError::Nonfinite))?;
            if !ln_p.is_finite() {
                return Err(TextError::Encoder(EncoderError::Nonfinite));
            }
            ent -= p * ln_p;
        }
    }
    if !ent.is_finite() || ent < -1.0e-6_f32 {
        return Err(TextError::Encoder(EncoderError::Nonfinite));
    }
    if ent < 0.0_f32 {
        ent = 0.0_f32;
    }
    Ok(ent)
}

/// Maximum characters of user task text placed into a `decide_lora` header.
const LORA_TASK_CHAR_LIMIT: usize = 180;

/// Plan covering content windows sized to a `decide_lora` layout's exact
/// document token budget `doc_rem`, failing closed if `doc_rem == 0` or the
/// document exceeds `WINDOWS_MAX`.
fn plan_lora_windows(
    body_len: usize,
    doc_rem: usize,
    overlap: usize,
) -> Result<Vec<Range<usize>>, TextError> {
    let eff_overlap = overlap.min(doc_rem.saturating_sub(1));
    window::plan(doc_rem, 0, body_len, eff_overlap).map_err(|e| match e {
        WindowError::Context | WindowError::Shape => TextError::Framing(FramingError::Room),
        WindowError::TooMany => TextError::Encoder(EncoderError::Bound),
    })
}

/// First `LORA_TASK_CHAR_LIMIT` Unicode scalar values of `s`, plus whether any
/// character was dropped.
fn slice_lora_chars(s: &str) -> (&str, bool) {
    match s.char_indices().nth(LORA_TASK_CHAR_LIMIT) {
        Some((byte_idx, _)) => (s.get(..byte_idx).unwrap_or(s), true),
        None => (s, false),
    }
}

/// Determine honest [`TaskRead`] accounting (and enforce [`TaskMode::Refuse`])
/// for a `decide_lora` header/prefix that truncates `task` at
/// `LORA_TASK_CHAR_LIMIT` chars and/or `prefix_cap` tokens.
fn resolve_lora_task_read(
    tok: &AdmittedTokenizer,
    task: Option<&str>,
    full_task_ids_len: usize,
    prefix_len_after_chars: usize,
    prefix_cap: usize,
    mode: TaskMode,
) -> Result<TaskRead, TextError> {
    let Some(raw_task) = task else {
        return Ok(TaskRead::None);
    };
    if raw_task.is_empty() {
        return Ok(TaskRead::Whole { ids: 0 });
    }
    let (task_cut, char_cut) = slice_lora_chars(raw_task);
    let kept_after_chars = if char_cut {
        let (cut_ids, _) = tok.encode(task_cut)?;
        cut_ids.len().min(full_task_ids_len)
    } else {
        full_task_ids_len
    };
    let tok_cut = prefix_len_after_chars > prefix_cap;
    let kept_ids = if tok_cut {
        let overhead = prefix_len_after_chars.saturating_sub(kept_after_chars);
        let tok_limit = prefix_cap.saturating_sub(overhead);
        kept_after_chars.min(tok_limit)
    } else {
        kept_after_chars
    };
    if char_cut || tok_cut {
        match mode {
            TaskMode::Refuse => {
                if kept_ids < full_task_ids_len {
                    return Err(TextError::Framing(FramingError::TaskTooLong {
                        len: full_task_ids_len,
                        limit: kept_ids,
                    }));
                }
                let char_len = raw_task.chars().count();
                return Err(TextError::Framing(FramingError::TaskTooLong {
                    len: if char_cut {
                        char_len
                    } else {
                        prefix_len_after_chars
                    },
                    limit: if char_cut {
                        LORA_TASK_CHAR_LIMIT
                    } else {
                        prefix_cap
                    },
                }));
            }
            TaskMode::CutAsTrained => {
                return Ok(TaskRead::Cut {
                    had: full_task_ids_len,
                    read: kept_ids.min(full_task_ids_len),
                });
            }
        }
    }
    Ok(TaskRead::Whole {
        ids: full_task_ids_len,
    })
}

struct LegacyQuestionPlan {
    header_ids: Vec<u32>,
    max_len: usize,
    ranges: Vec<Range<usize>>,
}

/// Option-order-invariant selection key `(margin, top1)` for `QuestionKind::Choice`.
///
/// Sorts a scratch copy of `cal_logits` descending before running certified
/// [`ops::softmax`] so every permutation of the same multiset of logits yields
/// the exact bit-identical `(margin, top1)` key, avoiding 1-ULP summation-order
/// tie-flips across permutations.
fn choice_window_key(cal_logits: &[f32]) -> Result<(f32, f32), TextError> {
    let mut sorted = Vec::new();
    sorted
        .try_reserve_exact(cal_logits.len())
        .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
    sorted.extend_from_slice(cal_logits);
    sorted.sort_unstable_by(|a, b| b.total_cmp(a));
    ops::softmax(&mut sorted).map_err(|_| TextError::Encoder(EncoderError::Nonfinite))?;
    let top1 = sorted.first().copied().ok_or(TextError::Shape)?;
    let top2 = sorted.get(1).copied().ok_or(TextError::Shape)?;
    let margin = (top1 - top2).max(0.0_f32);
    if !margin.is_finite() || !top1.is_finite() {
        return Err(TextError::Encoder(EncoderError::Nonfinite));
    }
    Ok((margin, top1))
}

fn rubric_expected_score(probs: &[f32], rubric_scores: Option<&[f32]>) -> Result<f32, TextError> {
    let mut acc = 0.0_f32;
    for (idx, &p) in probs.iter().enumerate() {
        #[allow(
            clippy::cast_precision_loss,
            reason = "idx < DECIDE_OPTIONS_MAX (64), exact in f32"
        )]
        let level_val = rubric_scores
            .and_then(|s| s.get(idx).copied())
            .unwrap_or(idx as f32);
        acc += p * level_val;
    }
    if !acc.is_finite() {
        return Err(TextError::Encoder(EncoderError::Nonfinite));
    }
    Ok(acc)
}

#[derive(Clone, Copy, Debug)]
enum WindowSelectionKey {
    /// Binary `YesNo`: lower option-0 (`"no"`) probability is more cautious.
    YesNoNegProb(f32),
    /// Unordered `Choice`: higher option-order-invariant `(margin, top1)` wins.
    ChoiceMarginTop1(f32, f32),
    /// Ordinal `Rubric`: higher expected rubric score wins.
    RubricExpected(f32),
}

impl WindowSelectionKey {
    fn compute(
        kind: QuestionKind,
        cal_logits: &[f32],
        probs: &[f32],
        rubric_scores: Option<&[f32]>,
    ) -> Result<Self, TextError> {
        match kind {
            QuestionKind::YesNo => Ok(Self::YesNoNegProb(
                probs.first().copied().ok_or(TextError::Shape)?,
            )),
            QuestionKind::Choice => {
                let (margin, top1) = choice_window_key(cal_logits)?;
                Ok(Self::ChoiceMarginTop1(margin, top1))
            }
            QuestionKind::Rubric => Ok(Self::RubricExpected(rubric_expected_score(
                probs,
                rubric_scores,
            )?)),
        }
    }

    fn is_better_than(self, prev: Self) -> bool {
        match (self, prev) {
            (Self::YesNoNegProb(a), Self::YesNoNegProb(b)) => a < b,
            (Self::ChoiceMarginTop1(m_a, t_a), Self::ChoiceMarginTop1(m_b, t_b)) => m_a
                .total_cmp(&m_b)
                .then_with(|| t_a.total_cmp(&t_b))
                .is_gt(),
            (Self::RubricExpected(a), Self::RubricExpected(b)) => a > b,
            _ => false,
        }
    }
}

struct SelectedWindow {
    key: WindowSelectionKey,
    logits: Vec<f32>,
    calibrated_logits: Vec<f32>,
    probabilities: Vec<f32>,
}

struct SelectedVerifiedWindow {
    window: SelectedWindow,
    check: OrderCheck,
}

fn calibrate_and_softmax(
    raw_logits: &[f32],
    temperature: f32,
) -> Result<(Vec<f32>, Vec<f32>), TextError> {
    let mut cal_logits = Vec::new();
    cal_logits
        .try_reserve_exact(raw_logits.len())
        .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
    for &v in raw_logits {
        let scaled = v / temperature;
        if !scaled.is_finite() {
            return Err(TextError::Encoder(EncoderError::Nonfinite));
        }
        cal_logits.push(scaled);
    }
    let mut probs = Vec::new();
    probs
        .try_reserve_exact(cal_logits.len())
        .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
    probs.extend_from_slice(&cal_logits);
    ops::softmax(&mut probs).map_err(|_| TextError::Encoder(EncoderError::Nonfinite))?;
    Ok((cal_logits, probs))
}

fn argmax_top1_top2(probabilities: &[f32]) -> Result<(usize, f32, f32), TextError> {
    let mut winner = 0_usize;
    let mut top1 = probabilities.first().copied().ok_or(TextError::Shape)?;
    let mut top2 = 0.0_f32;
    for (idx, &p) in probabilities.iter().enumerate().skip(1) {
        if p > top1 {
            top2 = top1;
            top1 = p;
            winner = idx;
        } else if p > top2 {
            top2 = p;
        }
    }
    Ok((winner, top1, top2))
}

/// Per-window raw uncalibrated option logits for a batch of dynamic questions
/// prior to cross-window joining.
///
/// `per_question_windows[q][w]` holds the `K_q` raw logits for question `q` on
/// document window `w`, enabling exact per-window `--verify-order` pairing
/// before cross-window aggregation via [`merge_order_verified_window_logits`].
#[derive(Clone, Debug, PartialEq)]
pub struct WindowedQuestionSet {
    /// Maximum number of document windows scored across the batch.
    pub windows: usize,
    /// Per-question per-window raw logits (`[question][window][option]`).
    pub per_question_windows: Vec<Vec<Vec<f32>>>,
    /// Combined pre-pass settling state across questions, options, task, and content.
    pub settling: Settling,
    /// Whether the task fit within its limit or was cut.
    pub task: TaskRead,
}

/// One pre-encoded question + candidate option vectors ready for zero-overhead
/// reuse across multiple documents against the same admitted [`JointBoundEncoder`].
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedQuestion {
    /// Question type (`YesNo`, `Choice`, or `Rubric`).
    pub kind: QuestionKind,
    /// Mean-pooled backbone vector for the question prompt (`hidden_size`), empty when using `decide_lora`.
    pub question: Vec<f32>,
    /// Row-major mean-pooled backbone vectors for the options (`option_count * hidden_size`), empty when using `decide_lora`.
    pub options: Vec<f32>,
    /// Original question text (used for packed `decide_lora` header framing).
    pub question_text: String,
    /// Tokenized question IDs (used for `state_sees_no_questions` shared-state packing).
    pub question_ids: Vec<u32>,
    /// Tokenized option IDs (used for packed `decide_lora` spans and symbolic copy-pointer features).
    pub option_ids: Vec<Vec<u32>>,
    /// Candidate option count (`2..=DECIDE_OPTIONS_MAX`).
    pub option_count: usize,
    /// Optional ordinal numeric scores for [`QuestionKind::Rubric`].
    pub rubric_scores: Option<Vec<f32>>,
}

/// Pre-encoded batch of `1..=DECIDE_QUESTIONS_MAX` typed policy questions that
/// can be cached across calls (e.g. inside `redeyed`) without re-running the
/// encoder on static rubric or tool-catalog option strings.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedQuestionSet {
    /// Prepared questions in caller order.
    pub questions: Vec<PreparedQuestion>,
    /// Combined pre-pass settling state of all question and option strings.
    pub settling: Settling,
    /// Tokenizer digest binding these vectors to one admitted encoder/tokenizer pair.
    pub tokenizer: [u8; 32],
    /// Hidden size of the encoder that produced these vectors.
    pub hidden_size: usize,
}

/// Pre-encode `1..=DECIDE_QUESTIONS_MAX` typed dynamic policy questions and their
/// candidate options into a reusable [`PreparedQuestionSet`].
///
/// Scoring any document with [`score_prepared_question_set_joint`] produces the
/// exact same 0-ULP binary32 logits and probabilities as [`score_question_set_joint`].
///
/// # Errors
///
/// `TextError::Shape` on missing dynamic head, empty/oversized question or option
/// counts, or invalid `Rubric` scores; plus any tokenizer or encoder refusal.
#[allow(
    clippy::too_many_lines,
    reason = "validates question specs and pre-encodes question/option vectors once"
)]
pub fn prepare_question_set_joint<K: Q8Kernels + Sync, E: Executor + ?Sized>(
    bound: &JointBoundEncoder<K>,
    tok: &AdmittedTokenizer,
    questions: &[DynamicQuestionSpec<'_>],
    exec: &E,
) -> Result<PreparedQuestionSet, TextError> {
    if (!bound.has_dynamic() && !bound.has_decide_lora())
        || questions.is_empty()
        || questions.len() > DECIDE_QUESTIONS_MAX
    {
        return Err(TextError::Shape);
    }
    for spec in questions {
        if spec.question.is_empty() {
            return Err(TextError::Shape);
        }
        match spec.kind {
            QuestionKind::YesNo => {
                if spec.options.len() != 2 || spec.rubric_scores.is_some() {
                    return Err(TextError::Shape);
                }
            }
            QuestionKind::Choice => {
                if spec.options.len() < 2
                    || spec.options.len() > DECIDE_OPTIONS_MAX
                    || spec.rubric_scores.is_some()
                {
                    return Err(TextError::Shape);
                }
            }
            QuestionKind::Rubric => {
                if spec.options.len() < 2 || spec.options.len() > DECIDE_OPTIONS_MAX {
                    return Err(TextError::Shape);
                }
                if let Some(scores) = spec.rubric_scores
                    && (scores.len() != spec.options.len() || scores.iter().any(|v| !v.is_finite()))
                {
                    return Err(TextError::Shape);
                }
            }
        }
        if spec.options.iter().any(|o| o.is_empty()) {
            return Err(TextError::Shape);
        }
    }

    let trained = bound.trained();
    if tok.digest != trained.tokenizer {
        return Err(TextError::TokenizerDigest);
    }
    if tok.prepass != trained.prepass {
        return Err(TextError::PrepassMismatch);
    }
    let vocab = bound.config().vocab_size;
    let outside = |id: u32| !usize::try_from(id).is_ok_and(|id| id < vocab);
    let Framing::TaskLineContentLineShortLast = trained.framing;

    let mut settling = Settling::Settled;
    let hidden = bound.config().hidden_size;
    let mut short_buf = Vec::new();
    let mut encode_short = |ids: &[u32]| -> Result<Vec<f32>, TextError> {
        short_buf.clear();
        let take = ids.len().min(SHORT_POLICY_INNER_MAX);
        short_buf
            .try_reserve(take.saturating_add(2))
            .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
        short_buf.push(tok.lines.cls);
        if let Some(slice) = ids.get(..take) {
            short_buf.extend_from_slice(slice);
        }
        short_buf.push(tok.lines.sep);
        bound
            .mean_pool_window(&short_buf, exec)
            .map_err(|e| match e {
                EncoderError::TokenOutOfRange { .. } => TextError::OutOfVocabulary,
                other => TextError::Encoder(other),
            })
    };

    let use_lora = bound.has_decide_lora();
    let mut prepared = Vec::new();
    prepared
        .try_reserve_exact(questions.len())
        .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
    for spec in questions {
        let (q_ids, q_set) = tok.encode(spec.question)?;
        check_ids(&[&q_ids], |id| tok.table.is_special(id), outside)?;
        if q_set == Settling::Unsettled {
            settling = Settling::Unsettled;
        }
        let q_vec = if use_lora {
            Vec::new()
        } else {
            encode_short(&q_ids)?
        };
        let mut o_vecs = Vec::new();
        if !use_lora {
            o_vecs
                .try_reserve_exact(spec.options.len().saturating_mul(hidden))
                .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
        }
        let mut option_ids = Vec::new();
        option_ids
            .try_reserve_exact(spec.options.len())
            .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
        for opt in spec.options {
            let (o_ids, o_set) = tok.encode(opt)?;
            check_ids(&[&o_ids], |id| tok.table.is_special(id), outside)?;
            if o_set == Settling::Unsettled {
                settling = Settling::Unsettled;
            }
            if !use_lora {
                let ov = encode_short(&o_ids)?;
                o_vecs.extend_from_slice(&ov);
            }
            option_ids.push(o_ids);
        }
        let mut question_text = String::new();
        question_text
            .try_reserve(spec.question.len())
            .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
        question_text.push_str(spec.question);
        let rubric_scores = match spec.rubric_scores {
            Some(scores) => {
                let mut v = Vec::new();
                v.try_reserve_exact(scores.len())
                    .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
                v.extend_from_slice(scores);
                Some(v)
            }
            None => None,
        };
        prepared.push(PreparedQuestion {
            kind: spec.kind,
            question: q_vec,
            options: o_vecs,
            question_text,
            question_ids: q_ids,
            option_ids,
            option_count: spec.options.len(),
            rubric_scores,
        });
    }

    Ok(PreparedQuestionSet {
        questions: prepared,
        settling,
        tokenizer: tok.digest,
        hidden_size: hidden,
    })
}

/// Score a [`PreparedQuestionSet`] against `content` (with optional `task`),
/// returning every window's raw uncalibrated option logits per question before
/// cross-window joining.
///
/// # Errors
///
/// `TextError::Shape` on mismatched prepared vectors or missing dynamic head;
/// plus any tokenizer, framing, or encoder refusal.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single-pass per-window scoring across SharedState, LegacyBidirectional, and DynamicOptionHead"
)]
pub fn score_prepared_question_set_joint_windows<K: Q8Kernels + Sync, E: Executor + ?Sized>(
    bound: &JointBoundEncoder<K>,
    tok: &AdmittedTokenizer,
    prepared: &PreparedQuestionSet,
    task: Option<&str>,
    content: &str,
    mode: TaskMode,
    exec: &E,
) -> Result<WindowedQuestionSet, TextError> {
    let use_lora = bound.has_decide_lora();
    if (!bound.has_dynamic() && !use_lora)
        || prepared.questions.is_empty()
        || prepared.questions.len() > DECIDE_QUESTIONS_MAX
    {
        return Err(TextError::Shape);
    }
    let trained = bound.trained();
    if tok.digest != trained.tokenizer || prepared.tokenizer != tok.digest {
        return Err(TextError::TokenizerDigest);
    }
    if tok.prepass != trained.prepass {
        return Err(TextError::PrepassMismatch);
    }
    let hidden = bound.config().hidden_size;
    if prepared.hidden_size != hidden {
        return Err(TextError::Shape);
    }
    for pq in &prepared.questions {
        let vecs_ok = if use_lora {
            pq.option_ids.len() == pq.option_count && !pq.question_text.is_empty()
        } else {
            pq.question.len() == hidden
                && pq.options.len() == pq.option_count.saturating_mul(hidden)
        };
        if pq.option_count < 2 || pq.option_count > DECIDE_OPTIONS_MAX || !vecs_ok {
            return Err(TextError::Shape);
        }
        match pq.kind {
            QuestionKind::YesNo => {
                if pq.option_count != 2 || pq.rubric_scores.is_some() {
                    return Err(TextError::Shape);
                }
            }
            QuestionKind::Choice => {
                if pq.rubric_scores.is_some() {
                    return Err(TextError::Shape);
                }
            }
            QuestionKind::Rubric => {
                if let Some(scores) = pq.rubric_scores.as_deref()
                    && (scores.len() != pq.option_count || scores.iter().any(|v| !v.is_finite()))
                {
                    return Err(TextError::Shape);
                }
            }
        }
    }

    let vocab = bound.config().vocab_size;
    let outside = |id: u32| !usize::try_from(id).is_ok_and(|id| id < vocab);
    let Framing::TaskLineContentLineShortLast = trained.framing;

    let encoded_refs: Vec<EncodedQuestion<'_>> = prepared
        .questions
        .iter()
        .map(|pq| EncodedQuestion {
            question: pq.question.as_slice(),
            options: pq.options.as_slice(),
            option_count: pq.option_count,
        })
        .collect();

    // Encode shared task & content ONCE.
    let mut settling = prepared.settling;
    let (task_ids, task_set) = match task.map(|t| tok.encode(t)).transpose()? {
        Some((ids, s)) => (Some(ids), s),
        None => (None, Settling::Settled),
    };
    let (body, body_set) = tok.encode(content)?;
    if task_set == Settling::Unsettled || body_set == Settling::Unsettled {
        settling = Settling::Unsettled;
    }
    let pieces = [
        tok.lines.task_line.as_slice(),
        tok.lines.newline.as_slice(),
        tok.lines.content_line.as_slice(),
        task_ids.as_deref().unwrap_or_default(),
        body.as_slice(),
    ];
    check_ids(&pieces, |id| tok.table.is_special(id), outside)?;

    let mut per_question_windows: Vec<Vec<Vec<f32>>> = Vec::new();
    per_question_windows
        .try_reserve_exact(prepared.questions.len())
        .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
    per_question_windows.resize_with(prepared.questions.len(), Vec::new);

    let windows_run: usize;
    let task_read: TaskRead;

    if let Some(lora_layout) = bound.decide_lora_layout() {
        let overlap = usize::try_from(trained.profile.overlap)
            .map_err(|_| TextError::Framing(FramingError::Profile))?;
        let full_task_ids_len = task_ids.as_ref().map_or(0, Vec::len);
        let (opt_prefix_ids, _) = tok.encode("Option: ")?;
        let (doc_prefix_ids, _) = tok.encode("Content:\n")?;
        let (q_prefix_ids, _) = tok.encode("Question: ")?;
        check_ids(
            &[&opt_prefix_ids, &doc_prefix_ids, &q_prefix_ids],
            |id| tok.table.is_special(id),
            outside,
        )?;
        let mut special_buf = [tok.lines.cls, tok.lines.sep, tok.lines.sep];
        let special_ids: &[u32] = if let Some(pad) = tok.table.pad_id() {
            special_buf[2] = pad;
            &special_buf
        } else {
            &special_buf[..2]
        };
        let task_str = match task {
            Some(t) if !t.is_empty() => t,
            _ => "Evaluate this payload.",
        };
        let (task_cut, _) = slice_lora_chars(task_str);
        let mut header_buf = String::new();

        match lora_layout {
            DecideLayoutKind::SharedStateNoQuestions => {
                header_buf.clear();
                let _ = write!(&mut header_buf, "Task: {task_cut}\nContent:\n");
                let (state_prefix_ids, sp_set) = tok.encode(&header_buf)?;
                check_ids(&[&state_prefix_ids], |id| tok.table.is_special(id), outside)?;
                if sp_set == Settling::Unsettled {
                    settling = Settling::Unsettled;
                }
                let max_seq = bound.config().max_seq_len;
                let (doc_rem, prefix_cap) =
                    shared_state_doc_budget(state_prefix_ids.len(), max_seq)
                        .map_err(TextError::Encoder)?;
                task_read = resolve_lora_task_read(
                    tok,
                    task,
                    full_task_ids_len,
                    state_prefix_ids.len(),
                    prefix_cap,
                    mode,
                )?;
                let ranges = plan_lora_windows(body.len(), doc_rem, overlap)?;
                windows_run = ranges.len();
                for q_wins in &mut per_question_windows {
                    q_wins
                        .try_reserve_exact(windows_run)
                        .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
                }

                let opt_slice_storage: Vec<Vec<&[u32]>> = prepared
                    .questions
                    .iter()
                    .map(|pq| pq.option_ids.iter().map(Vec::as_slice).collect())
                    .collect();
                let q_specs: Vec<(&[u32], &[&[u32]])> = prepared
                    .questions
                    .iter()
                    .zip(&opt_slice_storage)
                    .map(|(pq, opts)| (pq.question_ids.as_slice(), opts.as_slice()))
                    .collect();

                for range in &ranges {
                    let body_win = body.get(range.clone()).unwrap_or(&[]);
                    let chunks = pack_shared_state_chunks(
                        tok.lines.cls,
                        tok.lines.sep,
                        &state_prefix_ids,
                        body_win,
                        &q_prefix_ids,
                        &opt_prefix_ids,
                        &q_specs,
                        max_seq,
                        64,
                    )
                    .map_err(TextError::Encoder)?;
                    for chunk in &chunks {
                        let batch_out = bound
                            .score_packed_lora_shared_state_chunk(chunk, special_ids, exec)
                            .map_err(|e| match e {
                                EncoderError::TokenOutOfRange { .. } => TextError::OutOfVocabulary,
                                other => TextError::Encoder(other),
                            })?;
                        for (q_idx, raw_logits) in batch_out {
                            let pq = prepared.questions.get(q_idx).ok_or(TextError::Shape)?;
                            if raw_logits.len() != pq.option_count
                                || raw_logits.iter().any(|v| !v.is_finite())
                            {
                                return Err(TextError::Shape);
                            }
                            let q_wins = per_question_windows
                                .get_mut(q_idx)
                                .ok_or(TextError::Shape)?;
                            q_wins.push(raw_logits);
                        }
                    }
                }
            }
            DecideLayoutKind::LegacyBidirectional => {
                // Measure the task-prefix token length once so task truncation is reported
                // accurately against each question's header cap.
                header_buf.clear();
                let _ = write!(&mut header_buf, "Task: {task_cut}");
                let (task_hdr_ids, _) = tok.encode(&header_buf)?;
                let mut min_header_cap = usize::MAX;
                let mut max_q_windows = 0_usize;

                let mut plans = Vec::new();
                plans
                    .try_reserve_exact(prepared.questions.len())
                    .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
                for pq in &prepared.questions {
                    header_buf.clear();
                    let (q_cut, _) = slice_lora_chars(&pq.question_text);
                    let _ = write!(&mut header_buf, "Task: {task_cut}\nQuestion: {q_cut}");
                    let (header_ids, hdr_set) = tok.encode(&header_buf)?;
                    check_ids(&[&header_ids], |id| tok.table.is_special(id), outside)?;
                    if hdr_set == Settling::Unsettled {
                        settling = Settling::Unsettled;
                    }
                    let opt_slices: Vec<&[u32]> = pq.option_ids.iter().map(Vec::as_slice).collect();
                    let seq_cap = if pq.option_count > 16 { 1024 } else { 896 };
                    let max_len = bound.config().max_seq_len.min(seq_cap);
                    let (doc_rem, header_cap) = legacy_decision_doc_budget(
                        header_ids.len(),
                        opt_prefix_ids.len(),
                        &opt_slices,
                        doc_prefix_ids.len(),
                        max_len,
                        64,
                    )
                    .map_err(TextError::Encoder)?;
                    min_header_cap = min_header_cap.min(header_cap);
                    let ranges = plan_lora_windows(body.len(), doc_rem, overlap)?;
                    max_q_windows = max_q_windows.max(ranges.len());
                    plans.push(LegacyQuestionPlan {
                        header_ids,
                        max_len,
                        ranges,
                    });
                }
                task_read = resolve_lora_task_read(
                    tok,
                    task,
                    full_task_ids_len,
                    task_hdr_ids.len(),
                    min_header_cap,
                    mode,
                )?;
                windows_run = max_q_windows;

                for ((q_wins, pq), plan) in per_question_windows
                    .iter_mut()
                    .zip(&prepared.questions)
                    .zip(&plans)
                {
                    q_wins
                        .try_reserve_exact(plan.ranges.len())
                        .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
                    let opt_slices: Vec<&[u32]> = pq.option_ids.iter().map(Vec::as_slice).collect();
                    for range in &plan.ranges {
                        let body_win = body.get(range.clone()).unwrap_or(&[]);
                        let packed = pack_decision_tokens(
                            tok.lines.cls,
                            tok.lines.sep,
                            &plan.header_ids,
                            &opt_prefix_ids,
                            &opt_slices,
                            &doc_prefix_ids,
                            body_win,
                            plan.max_len,
                            64,
                        )
                        .map_err(TextError::Encoder)?;
                        let raw_logits = bound
                            .score_packed_lora_question(&packed, special_ids, exec)
                            .map_err(|e| match e {
                                EncoderError::TokenOutOfRange { .. } => TextError::OutOfVocabulary,
                                other => TextError::Encoder(other),
                            })?;
                        if raw_logits.len() != pq.option_count
                            || raw_logits.iter().any(|v| !v.is_finite())
                        {
                            return Err(TextError::Shape);
                        }
                        q_wins.push(raw_logits);
                    }
                }
            }
        }
    } else {
        let framed = framing::frame(
            trained.profile,
            tok.lines.cls,
            tok.lines.sep,
            LineIds {
                task_line: &tok.lines.task_line,
                newline: &tok.lines.newline,
                content_line: &tok.lines.content_line,
            },
            task_ids.as_deref(),
            body.len(),
            mode,
        )
        .map_err(TextError::Framing)?;
        windows_run = framed.ranges().len();
        task_read = framed.task();
        for q_wins in &mut per_question_windows {
            q_wins
                .try_reserve_exact(windows_run)
                .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
        }
        for index in 0..windows_run {
            let window = framed
                .window(&body, tok.lines.sep, index)
                .ok_or(TextError::Encoder(EncoderError::Resource))?;
            let batch_logits = bound
                .score_question_batch_window(&window, &encoded_refs, exec)
                .map_err(|e| match e {
                    EncoderError::TokenOutOfRange { .. } => TextError::OutOfVocabulary,
                    other => TextError::Encoder(other),
                })?;
            if batch_logits.len() != prepared.questions.len() {
                return Err(TextError::Shape);
            }
            for ((q_wins, raw_logits), pq) in per_question_windows
                .iter_mut()
                .zip(batch_logits)
                .zip(&prepared.questions)
            {
                if raw_logits.len() != pq.option_count || raw_logits.iter().any(|v| !v.is_finite())
                {
                    return Err(TextError::Shape);
                }
                q_wins.push(raw_logits);
            }
        }
    }

    if per_question_windows.iter().any(Vec::is_empty) {
        return Err(TextError::Shape);
    }

    Ok(WindowedQuestionSet {
        windows: windows_run,
        per_question_windows,
        settling,
        task: task_read,
    })
}

/// Join per-window raw option logits from a single-order [`WindowedQuestionSet`]
/// into a calibrated [`ScoredQuestionSet`].
fn finalize_windowed_question_set(
    windowed: &WindowedQuestionSet,
    questions: &[PreparedQuestion],
    cal: DecisionCalibration,
) -> Result<ScoredQuestionSet, TextError> {
    validate_calibration(cal)?;
    if windowed.per_question_windows.len() != questions.len() {
        return Err(TextError::Shape);
    }
    let mut decisions = Vec::new();
    decisions
        .try_reserve_exact(questions.len())
        .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
    let mut any_abstained = false;

    for (q_wins, pq) in windowed.per_question_windows.iter().zip(questions) {
        if q_wins.is_empty() {
            return Err(TextError::Shape);
        }
        let mut best: Option<SelectedWindow> = None;
        for raw_logits in q_wins {
            if raw_logits.len() != pq.option_count || raw_logits.iter().any(|v| !v.is_finite()) {
                return Err(TextError::Shape);
            }
            let (cal_logits, probs) = calibrate_and_softmax(raw_logits, cal.temperature)?;
            let key = WindowSelectionKey::compute(
                pq.kind,
                &cal_logits,
                &probs,
                pq.rubric_scores.as_deref(),
            )?;
            let take = match &best {
                None => true,
                Some(prev) => key.is_better_than(prev.key),
            };
            if take {
                let mut owned_raw = Vec::new();
                owned_raw
                    .try_reserve_exact(raw_logits.len())
                    .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
                owned_raw.extend_from_slice(raw_logits);
                best = Some(SelectedWindow {
                    key,
                    logits: owned_raw,
                    calibrated_logits: cal_logits,
                    probabilities: probs,
                });
            }
        }
        let SelectedWindow {
            logits,
            calibrated_logits,
            probabilities,
            ..
        } = best.ok_or(TextError::Shape)?;
        let (winner, top1, top2) = argmax_top1_top2(&probabilities)?;
        let margin = (top1 - top2).max(0.0_f32);
        let entropy = shannon_entropy_nats(&probabilities)?;
        let expected_score = if pq.kind == QuestionKind::Rubric {
            Some(rubric_expected_score(
                &probabilities,
                pq.rubric_scores.as_deref(),
            )?)
        } else {
            None
        };

        let abstain_reason = if windowed.settling == Settling::Unsettled {
            Some("unsettled_input")
        } else {
            threshold_abstain_reason(top1, margin, cal)
        };
        let verdict = if abstain_reason.is_some() {
            any_abstained = true;
            DecisionVerdict::Abstain
        } else {
            DecisionVerdict::Decided
        };

        decisions.push(QuestionDecision {
            kind: pq.kind,
            logits,
            calibrated_logits,
            probabilities,
            winner,
            confidence: top1,
            margin,
            entropy,
            expected_score,
            verdict,
            abstain_reason,
        });
    }

    Ok(ScoredQuestionSet {
        windows: windowed.windows,
        decisions,
        any_abstained,
        settling: windowed.settling,
        task: windowed.task,
    })
}

/// Score a [`PreparedQuestionSet`] against `content` (with optional `task`),
/// encoding each document window through the backbone **exactly once** and
/// skipping question/option re-encoding entirely.
///
/// # Errors
///
/// `TextError::Shape` on mismatched prepared vectors, missing dynamic head, or
/// invalid calibration (`temperature < 1.0` or out-of-range thresholds); plus
/// any tokenizer, framing, or encoder refusal.
#[allow(
    clippy::too_many_arguments,
    reason = "single-pass window scoring over prepared vectors plus deterministic calibration/abstention"
)]
pub fn score_prepared_question_set_joint<K: Q8Kernels + Sync, E: Executor + ?Sized>(
    bound: &JointBoundEncoder<K>,
    tok: &AdmittedTokenizer,
    prepared: &PreparedQuestionSet,
    task: Option<&str>,
    content: &str,
    mode: TaskMode,
    cal: DecisionCalibration,
    exec: &E,
) -> Result<ScoredQuestionSet, TextError> {
    validate_calibration(cal)?;
    let windowed =
        score_prepared_question_set_joint_windows(bound, tok, prepared, task, content, mode, exec)?;
    finalize_windowed_question_set(&windowed, &prepared.questions, cal)
}

/// Merge per-window forward and reversed [`WindowedQuestionSet`] logits by
/// pairing **window `w` forward with window `w` reversed** BEFORE joining
/// across windows.
///
/// For each question `q` and window `w`, option `i` receives the exact binary32
/// midpoint `f32::midpoint(fwd[q][w][i], rev[q][w][K - 1 - i])`, then windows
/// are joined using the question kind's rule (`YesNo`: min symmetrized `probs[0]`,
/// `Choice`: option-order-invariant sorted `(margin, top1)`, `Rubric`: max
/// expected score). Whenever forward and reversed winners on the selected window
/// disagree (`!order_consistent`), the question fails closed with
/// [`DecisionVerdict::Abstain`] and `abstain_reason = Some("order_inconsistent")`.
///
/// # Errors
///
/// `TextError::Shape` on mismatched question, window, or option counts or
/// invalid calibration; `TextError::Encoder` on non-finite logits or allocation
/// failure.
#[allow(
    clippy::too_many_lines,
    reason = "single certified per-window symmetrization and cross-window join pass"
)]
pub fn merge_order_verified_window_logits(
    fwd: &WindowedQuestionSet,
    rev: &WindowedQuestionSet,
    specs: &[DynamicQuestionSpec<'_>],
    cal: DecisionCalibration,
) -> Result<(ScoredQuestionSet, Vec<OrderCheck>), TextError> {
    validate_calibration(cal)?;
    if fwd.per_question_windows.len() != rev.per_question_windows.len()
        || fwd.per_question_windows.len() != specs.len()
    {
        return Err(TextError::Shape);
    }

    let settling = if fwd.settling == Settling::Unsettled || rev.settling == Settling::Unsettled {
        Settling::Unsettled
    } else {
        Settling::Settled
    };

    let mut decisions = Vec::new();
    decisions
        .try_reserve_exact(specs.len())
        .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
    let mut checks = Vec::new();
    checks
        .try_reserve_exact(specs.len())
        .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
    let mut any_abstained = false;

    for ((fwd_q, rev_q), spec) in fwd
        .per_question_windows
        .iter()
        .zip(&rev.per_question_windows)
        .zip(specs)
    {
        let k = spec.options.len();
        if k < 2 || fwd_q.is_empty() || fwd_q.len() != rev_q.len() {
            return Err(TextError::Shape);
        }

        let mut best: Option<SelectedVerifiedWindow> = None;
        for (fwd_w, rev_w) in fwd_q.iter().zip(rev_q) {
            if fwd_w.len() != k
                || rev_w.len() != k
                || fwd_w.iter().any(|v| !v.is_finite())
                || rev_w.iter().any(|v| !v.is_finite())
            {
                return Err(TextError::Shape);
            }
            let (_, fwd_probs) = calibrate_and_softmax(fwd_w, cal.temperature)?;
            let (_, rev_probs) = calibrate_and_softmax(rev_w, cal.temperature)?;
            let (fwd_winner, _, _) = argmax_top1_top2(&fwd_probs)?;
            let (rev_winner, _, _) = argmax_top1_top2(&rev_probs)?;
            let mapped_rev_winner = k.saturating_sub(1).saturating_sub(rev_winner);
            let order_consistent = fwd_winner == mapped_rev_winner;

            let mut max_prob_delta = 0.0_f32;
            let mut sym_logits = Vec::new();
            sym_logits
                .try_reserve_exact(k)
                .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
            for i in 0..k {
                let ri = k.saturating_sub(1).saturating_sub(i);
                let fl = fwd_w.get(i).copied().ok_or(TextError::Shape)?;
                let rl = rev_w.get(ri).copied().ok_or(TextError::Shape)?;
                let fp = fwd_probs.get(i).copied().ok_or(TextError::Shape)?;
                let rp = rev_probs.get(ri).copied().ok_or(TextError::Shape)?;
                let delta = (fp - rp).abs();
                if !delta.is_finite() {
                    return Err(TextError::Encoder(EncoderError::Nonfinite));
                }
                if delta > max_prob_delta {
                    max_prob_delta = delta;
                }
                let sym = f32::midpoint(fl, rl);
                if !sym.is_finite() {
                    return Err(TextError::Encoder(EncoderError::Nonfinite));
                }
                sym_logits.push(sym);
            }
            let (sym_cal, sym_probs) = calibrate_and_softmax(&sym_logits, cal.temperature)?;
            let key =
                WindowSelectionKey::compute(spec.kind, &sym_cal, &sym_probs, spec.rubric_scores)?;
            let take = match &best {
                None => true,
                Some(prev) => key.is_better_than(prev.window.key),
            };
            if take {
                best = Some(SelectedVerifiedWindow {
                    window: SelectedWindow {
                        key,
                        logits: sym_logits,
                        calibrated_logits: sym_cal,
                        probabilities: sym_probs,
                    },
                    check: OrderCheck {
                        order_consistent,
                        max_prob_delta,
                    },
                });
            }
        }

        let SelectedVerifiedWindow {
            window:
                SelectedWindow {
                    logits,
                    calibrated_logits,
                    probabilities,
                    ..
                },
            check,
        } = best.ok_or(TextError::Shape)?;
        let (winner, top1, top2) = argmax_top1_top2(&probabilities)?;
        let margin = (top1 - top2).max(0.0_f32);
        let entropy = shannon_entropy_nats(&probabilities)?;
        let expected_score = if spec.kind == QuestionKind::Rubric {
            Some(rubric_expected_score(&probabilities, spec.rubric_scores)?)
        } else {
            None
        };

        let abstain_reason = if settling == Settling::Unsettled {
            Some("unsettled_input")
        } else if !check.order_consistent {
            Some("order_inconsistent")
        } else {
            threshold_abstain_reason(top1, margin, cal)
        };
        let verdict = if abstain_reason.is_some() {
            any_abstained = true;
            DecisionVerdict::Abstain
        } else {
            DecisionVerdict::Decided
        };

        decisions.push(QuestionDecision {
            kind: spec.kind,
            logits,
            calibrated_logits,
            probabilities,
            winner,
            confidence: top1,
            margin,
            entropy,
            expected_score,
            verdict,
            abstain_reason,
        });
        checks.push(check);
    }

    Ok((
        ScoredQuestionSet {
            windows: fwd.windows.max(rev.windows),
            decisions,
            any_abstained,
            settling,
            task: fwd.task,
        },
        checks,
    ))
}

/// Score pre-encoded forward and reversed [`PreparedQuestionSet`]s against
/// `content`, symmetrizing every document window `w` BEFORE cross-window
/// joining.
///
/// # Errors
///
/// `TextError::Shape` on mismatched forward/reversed prepared sets or invalid
/// calibration; plus any tokenizer, framing, or encoder refusal.
#[allow(
    clippy::too_many_arguments,
    reason = "pairs pre-encoded forward and reversed prepared sets per document window"
)]
pub fn score_prepared_question_set_joint_order_verified<
    K: Q8Kernels + Sync,
    E: Executor + ?Sized,
>(
    bound: &JointBoundEncoder<K>,
    tok: &AdmittedTokenizer,
    fwd_prepared: &PreparedQuestionSet,
    rev_prepared: &PreparedQuestionSet,
    specs: &[DynamicQuestionSpec<'_>],
    task: Option<&str>,
    content: &str,
    mode: TaskMode,
    cal: DecisionCalibration,
    exec: &E,
) -> Result<(ScoredQuestionSet, Vec<OrderCheck>), TextError> {
    validate_calibration(cal)?;
    if fwd_prepared.questions.len() != rev_prepared.questions.len()
        || fwd_prepared.questions.len() != specs.len()
    {
        return Err(TextError::Shape);
    }
    let fwd_win = score_prepared_question_set_joint_windows(
        bound,
        tok,
        fwd_prepared,
        task,
        content,
        mode,
        exec,
    )?;
    let rev_win = score_prepared_question_set_joint_windows(
        bound,
        tok,
        rev_prepared,
        task,
        content,
        mode,
        exec,
    )?;
    merge_order_verified_window_logits(&fwd_win, &rev_win, specs, cal)
}

/// Score `1..=DECIDE_QUESTIONS_MAX` typed dynamic policy questions in both
/// forward and reversed option orders, pairing and symmetrizing each document
/// window `w` BEFORE cross-window joining.
///
/// # Errors
///
/// As [`score_question_set_joint`] and [`merge_order_verified_window_logits`].
#[allow(
    clippy::too_many_arguments,
    reason = "end-to-end per-window order-verified dynamic question scoring"
)]
pub fn score_question_set_joint_order_verified<K: Q8Kernels + Sync, E: Executor + ?Sized>(
    bound: &JointBoundEncoder<K>,
    tok: &AdmittedTokenizer,
    questions: &[DynamicQuestionSpec<'_>],
    task: Option<&str>,
    content: &str,
    mode: TaskMode,
    cal: DecisionCalibration,
    exec: &E,
) -> Result<(ScoredQuestionSet, Vec<OrderCheck>), TextError> {
    validate_calibration(cal)?;
    let fwd_prepared = prepare_question_set_joint(bound, tok, questions, exec)?;
    let mut rev_opt_storage: Vec<Vec<&str>> = Vec::new();
    rev_opt_storage
        .try_reserve_exact(questions.len())
        .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
    let mut rev_rubric_storage: Vec<Option<Vec<f32>>> = Vec::new();
    rev_rubric_storage
        .try_reserve_exact(questions.len())
        .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
    for spec in questions {
        let mut ro = Vec::new();
        ro.try_reserve_exact(spec.options.len())
            .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
        ro.extend(spec.options.iter().rev().copied());
        rev_opt_storage.push(ro);
        let rr = match spec.rubric_scores {
            Some(scores) => {
                let mut v = Vec::new();
                v.try_reserve_exact(scores.len())
                    .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
                v.extend(scores.iter().rev().copied());
                Some(v)
            }
            None => None,
        };
        rev_rubric_storage.push(rr);
    }
    let rev_specs: Vec<DynamicQuestionSpec<'_>> = questions
        .iter()
        .zip(&rev_opt_storage)
        .zip(&rev_rubric_storage)
        .map(|((spec, opts), rub)| DynamicQuestionSpec {
            kind: spec.kind,
            question: spec.question,
            options: opts.as_slice(),
            rubric_scores: rub.as_deref(),
        })
        .collect();
    let rev_prepared = prepare_question_set_joint(bound, tok, &rev_specs, exec)?;
    score_prepared_question_set_joint_order_verified(
        bound,
        tok,
        &fwd_prepared,
        &rev_prepared,
        questions,
        task,
        content,
        mode,
        cal,
        exec,
    )
}

/// Per-question order-invariance diagnostic produced by [`merge_order_verified_decisions`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrderCheck {
    /// Whether forward and reversed option orderings agreed on the winning option.
    pub order_consistent: bool,
    /// Maximum absolute probability shift across options between forward and reversed passes.
    pub max_prob_delta: f32,
}

/// Merge a forward-ordered [`ScoredQuestionSet`] and its reversed-option-order
/// counterpart into a symmetric, position-debiased [`ScoredQuestionSet`].
///
/// For each question with `K` options, option `i` receives the exact binary32
/// midpoint `0.5 * (fwd_logit[i] + rev_logit[K - 1 - i])`, re-normalized via
/// certified `#![no_std]` softmax at `cal.temperature`. Whenever forward and
/// reversed argmax winners disagree (`!order_consistent`), the question fails
/// closed with [`DecisionVerdict::Abstain`] and
/// `abstain_reason = Some("order_inconsistent")`.
///
/// # Errors
///
/// `TextError::Shape` on mismatched question/option counts or invalid
/// calibration (`temperature < 1.0`, non-finite thresholds); `TextError::Encoder`
/// on non-finite logits or allocation failure.
#[allow(
    clippy::too_many_lines,
    reason = "single certified binary32 symmetric merge and recalibration pass"
)]
pub fn merge_order_verified_decisions(
    fwd: &ScoredQuestionSet,
    rev: &ScoredQuestionSet,
    specs: &[DynamicQuestionSpec<'_>],
    cal: DecisionCalibration,
) -> Result<(ScoredQuestionSet, Vec<OrderCheck>), TextError> {
    if !cal.temperature.is_finite() || cal.temperature < 1.0 {
        return Err(TextError::Shape);
    }
    if let Some(thr) = cal.abstain_below
        && (!thr.is_finite() || !(0.0..=1.0).contains(&thr))
    {
        return Err(TextError::Shape);
    }
    if let Some(thr) = cal.min_margin
        && (!thr.is_finite() || !(0.0..=1.0).contains(&thr))
    {
        return Err(TextError::Shape);
    }
    if fwd.decisions.len() != rev.decisions.len() || fwd.decisions.len() != specs.len() {
        return Err(TextError::Shape);
    }

    let settling = if fwd.settling == Settling::Unsettled || rev.settling == Settling::Unsettled {
        Settling::Unsettled
    } else {
        Settling::Settled
    };

    let mut decisions = Vec::new();
    decisions
        .try_reserve_exact(specs.len())
        .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
    let mut checks = Vec::new();
    checks
        .try_reserve_exact(specs.len())
        .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
    let mut any_abstained = false;

    for ((fd, rd), spec) in fwd.decisions.iter().zip(&rev.decisions).zip(specs) {
        let k = spec.options.len();
        if fd.logits.len() != k
            || rd.logits.len() != k
            || fd.probabilities.len() != k
            || rd.probabilities.len() != k
            || k < 2
        {
            return Err(TextError::Shape);
        }

        let mapped_rev_winner = k.saturating_sub(1).saturating_sub(rd.winner);
        let order_consistent = fd.winner == mapped_rev_winner;
        let mut max_prob_delta = 0.0_f32;
        let mut logits = Vec::new();
        logits
            .try_reserve_exact(k)
            .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
        let mut calibrated_logits = Vec::new();
        calibrated_logits
            .try_reserve_exact(k)
            .map_err(|_| TextError::Encoder(EncoderError::Resource))?;

        for i in 0..k {
            let ri = k.saturating_sub(1).saturating_sub(i);
            let fl = fd.logits.get(i).copied().ok_or(TextError::Shape)?;
            let rl = rd.logits.get(ri).copied().ok_or(TextError::Shape)?;
            let fp = fd.probabilities.get(i).copied().ok_or(TextError::Shape)?;
            let rp = rd.probabilities.get(ri).copied().ok_or(TextError::Shape)?;
            let delta = (fp - rp).abs();
            if !delta.is_finite() {
                return Err(TextError::Encoder(EncoderError::Nonfinite));
            }
            if delta > max_prob_delta {
                max_prob_delta = delta;
            }
            let sym = f32::midpoint(fl, rl);
            let cal_l = sym / cal.temperature;
            if !sym.is_finite() || !cal_l.is_finite() {
                return Err(TextError::Encoder(EncoderError::Nonfinite));
            }
            logits.push(sym);
            calibrated_logits.push(cal_l);
        }

        let mut probabilities = Vec::new();
        probabilities
            .try_reserve_exact(k)
            .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
        probabilities.extend_from_slice(&calibrated_logits);
        ops::softmax(&mut probabilities)
            .map_err(|_| TextError::Encoder(EncoderError::Nonfinite))?;

        let mut winner = 0_usize;
        let mut top1 = probabilities.first().copied().ok_or(TextError::Shape)?;
        let mut top2 = 0.0_f32;
        for (idx, &p) in probabilities.iter().enumerate().skip(1) {
            if p > top1 {
                top2 = top1;
                top1 = p;
                winner = idx;
            } else if p > top2 {
                top2 = p;
            }
        }
        let margin = (top1 - top2).max(0.0_f32);
        let entropy = shannon_entropy_nats(&probabilities)?;
        let expected_score = if spec.kind == QuestionKind::Rubric {
            let mut acc = 0.0_f32;
            for (idx, &p) in probabilities.iter().enumerate() {
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "idx < DECIDE_OPTIONS_MAX (64), exact in f32"
                )]
                let level_val = spec
                    .rubric_scores
                    .and_then(|s| s.get(idx).copied())
                    .unwrap_or(idx as f32);
                acc += p * level_val;
            }
            if !acc.is_finite() {
                return Err(TextError::Encoder(EncoderError::Nonfinite));
            }
            Some(acc)
        } else {
            None
        };

        let abstain_reason = if settling == Settling::Unsettled {
            Some("unsettled_input")
        } else if !order_consistent {
            Some("order_inconsistent")
        } else {
            threshold_abstain_reason(top1, margin, cal)
        };
        let verdict = if abstain_reason.is_some() {
            any_abstained = true;
            DecisionVerdict::Abstain
        } else {
            DecisionVerdict::Decided
        };

        decisions.push(QuestionDecision {
            kind: spec.kind,
            logits,
            calibrated_logits,
            probabilities,
            winner,
            confidence: top1,
            margin,
            entropy,
            expected_score,
            verdict,
            abstain_reason,
        });
        checks.push(OrderCheck {
            order_consistent,
            max_prob_delta,
        });
    }

    Ok((
        ScoredQuestionSet {
            windows: fwd.windows.max(rev.windows),
            decisions,
            any_abstained,
            settling,
            task: fwd.task,
        },
        checks,
    ))
}

/// Score `1..=DECIDE_QUESTIONS_MAX` typed dynamic policy questions (`YesNo`,
/// `Choice`, `Rubric`) over a shared `content` (with optional `task`), encoding
/// each document window through the backbone **exactly once** and applying
/// optional never-sharpening temperature scaling and confidence/margin abstention.
///
/// # Errors
///
/// `TextError::Shape` on missing dynamic head, empty/oversized question or option
/// counts, invalid calibration (`temperature < 1.0` or out-of-range thresholds),
/// or invalid `Rubric` scores; plus any tokenizer, framing, or encoder refusal.
#[allow(
    clippy::too_many_arguments,
    reason = "delegates cleanly to prepare_question_set_joint + score_prepared_question_set_joint"
)]
pub fn score_question_set_joint<K: Q8Kernels + Sync, E: Executor + ?Sized>(
    bound: &JointBoundEncoder<K>,
    tok: &AdmittedTokenizer,
    questions: &[DynamicQuestionSpec<'_>],
    task: Option<&str>,
    content: &str,
    mode: TaskMode,
    cal: DecisionCalibration,
    exec: &E,
) -> Result<ScoredQuestionSet, TextError> {
    validate_calibration(cal)?;
    let prepared = prepare_question_set_joint(bound, tok, questions, exec)?;
    score_prepared_question_set_joint(bound, tok, &prepared, task, content, mode, cal, exec)
}

/// What the windowing core reads of a bound encoder.
struct Bound<'a> {
    trained: &'a Trained,
    vocab: usize,
    widths: &'a [usize],
}

/// Each head's count of logits, in the encoder's order.
fn head_widths<K: Q8Kernels>(bound: &CardBoundEncoder<K>) -> Vec<usize> {
    let encoder = bound.encoder();
    (0..encoder.head_count())
        .filter_map(|index| encoder.head(index).map(|(_, n)| n))
        .collect()
}

fn run<K: Q8Kernels>(
    bound: &CardBoundEncoder<K>,
    artifact: &[u8],
    task: Option<&str>,
    content: &str,
    mode: TaskMode,
) -> Result<(WholeScores, TaskRead), TextError> {
    let trained = bound.trained().ok_or(TextError::Untrained)?;
    if digest(1, artifact) != trained.tokenizer {
        return Err(TextError::TokenizerDigest);
    }
    let tokenizer = EncoderBpe::new(artifact).map_err(|_| TextError::TokenizerArtifact)?;
    let encoder = bound.encoder();
    let vocab = encoder.config().vocab_size;
    let lines = lines_of(&tokenizer, vocab)?;
    let (task_ids, task_settling) = match task
        .map(|t| encode_piece(&tokenizer, trained.prepass, t))
        .transpose()?
    {
        Some((ids, settling)) => (Some(ids), settling),
        None => (None, Settling::Settled),
    };
    let (body, content_settling) = encode_piece(&tokenizer, trained.prepass, content)?;
    let scored = core_windows(
        &Bound {
            trained,
            vocab,
            widths: &head_widths(bound),
        },
        &tokenizer,
        &lines,
        task_ids.as_deref(),
        task_settling,
        &body,
        content_settling,
        mode,
        |window| encoder.score(window).map(|heads| (heads, None)),
    )?;
    Ok((
        WholeScores {
            windows: scored.windows,
            heads: scored.heads,
            settling: scored.settling,
        },
        scored.task,
    ))
}

/// Check every piece's ids, cut the windows, and run each through
/// `score_window`, folding the heads' largest logits.
#[allow(
    clippy::too_many_arguments,
    reason = "the shared core of the text and the id entry points"
)]
fn core_windows<S>(
    bound: &Bound<'_>,
    tokenizer: &EncoderBpe<'_>,
    lines: &Lines,
    task_ids: Option<&[u32]>,
    task_settling: Settling,
    body: &[u32],
    body_settling: Settling,
    mode: TaskMode,
    mut score_window: S,
) -> Result<ScoredIds, TextError>
where
    S: FnMut(&[u32]) -> Result<(Vec<Vec<f32>>, Option<Vec<f32>>), EncoderError>,
{
    let trained = bound.trained;
    let vocab = bound.vocab;
    let outside = |id: u32| !usize::try_from(id).is_ok_and(|id| id < vocab);
    // The one framing this build cuts; another is a new variant, and so a
    // compile error here before it is a wrong window.
    let Framing::TaskLineContentLineShortLast = trained.framing;
    let settling = match (task_settling, body_settling) {
        (Settling::Settled, Settling::Settled) => Settling::Settled,
        _ => Settling::Unsettled,
    };
    let pieces = [
        lines.task_line.as_slice(),
        lines.newline.as_slice(),
        lines.content_line.as_slice(),
        task_ids.unwrap_or_default(),
        body,
    ];
    check_ids(&pieces, |id| tokenizer.is_special(id), outside)?;
    let framed = framing::frame(
        trained.profile,
        lines.cls,
        lines.sep,
        LineIds {
            task_line: &lines.task_line,
            newline: &lines.newline,
            content_line: &lines.content_line,
        },
        task_ids,
        body.len(),
        mode,
    )
    .map_err(TextError::Framing)?;
    let mut best: Option<Vec<Vec<f32>>> = None;
    let mut xray = Vec::new();
    for (index, range) in framed.ranges().iter().enumerate() {
        let window = framed
            .window(body, lines.sep, index)
            .ok_or(TextError::Encoder(EncoderError::Resource))?;
        let (logits, tokens) = score_window(&window).map_err(|error| match error {
            EncoderError::TokenOutOfRange { .. } => TextError::OutOfVocabulary,
            other => TextError::Encoder(other),
        })?;
        fold_window(&mut best, logits).map_err(|error| match error {
            RunnerError::Encoder(error) => TextError::Encoder(error),
            _ => TextError::Shape,
        })?;
        if let Some(logits) = tokens {
            xray.try_reserve(1)
                .map_err(|_| TextError::Encoder(EncoderError::Resource))?;
            xray.push(XRayWindow {
                range: range.clone(),
                head_len: framed.head().len(),
                logits,
            });
        }
    }
    let heads = best.ok_or(TextError::Shape)?;
    if heads.len() != bound.widths.len()
        || heads
            .iter()
            .zip(bound.widths)
            .any(|(logits, width)| logits.len() != *width)
    {
        return Err(TextError::Shape);
    }
    Ok(ScoredIds {
        windows: framed.ranges().len(),
        heads,
        settling,
        task: framed.task(),
        xray,
    })
}

#[cfg(test)]
mod tests {
    use super::{TextError, check_ids};

    /// Redeye's tokenizer never produces a special id from text, so the check
    /// is held here with a stand-in: ids 7 and 9 are "special", ids from 20
    /// are past the vocabulary.
    #[test]
    fn a_special_id_in_any_piece_is_refused_and_never_replaced() {
        let special = |id: u32| id == 7 || id == 9;
        let outside = |id: u32| id >= 20;
        assert_eq!(check_ids(&[&[1, 2], &[], &[3]], special, outside), Ok(()));
        for pieces in [
            [&[7_u32][..], &[][..], &[][..]],
            [&[1][..], &[2, 9][..], &[][..]],
            [&[1][..], &[2][..], &[3, 4, 7][..]],
        ] {
            assert_eq!(
                check_ids(&pieces, special, outside),
                Err(TextError::SpecialId)
            );
        }
        assert_eq!(
            check_ids(&[&[1], &[20]], special, outside),
            Err(TextError::OutOfVocabulary)
        );
    }

    #[test]
    fn merge_order_verified_decisions_averages_symmetric_logits_and_abstains_on_flip()
    -> Result<(), TextError> {
        use super::{
            DecisionCalibration, DecisionVerdict, DynamicQuestionSpec, QuestionDecision,
            QuestionKind, ScoredQuestionSet, Settling, TaskRead, merge_order_verified_decisions,
        };
        let cal = DecisionCalibration {
            temperature: 1.0,
            abstain_below: None,
            min_margin: None,
        };
        let spec = DynamicQuestionSpec {
            kind: QuestionKind::Rubric,
            question: "Rate risk",
            options: &["low", "med", "high"],
            rubric_scores: Some(&[0.0, 1.0, 2.0]),
        };
        let make_set = |logits: alloc::vec::Vec<f32>,
                        probs: alloc::vec::Vec<f32>,
                        winner: usize,
                        settling: Settling| ScoredQuestionSet {
            windows: 1,
            decisions: alloc::vec![QuestionDecision {
                kind: QuestionKind::Rubric,
                calibrated_logits: logits.clone(),
                logits,
                probabilities: probs,
                winner,
                confidence: 0.9,
                margin: 0.8,
                entropy: 0.3,
                expected_score: Some(1.0),
                verdict: DecisionVerdict::Decided,
                abstain_reason: None,
            }],
            any_abstained: false,
            settling,
            task: TaskRead::None,
        };

        let fwd_ok = make_set(
            alloc::vec![-2.0, 0.0, 3.0],
            alloc::vec![0.0064, 0.0471, 0.9465],
            2,
            Settling::Settled,
        );
        let rev_ok = make_set(
            alloc::vec![2.6, 0.2, -1.8],
            alloc::vec![0.906, 0.082, 0.012],
            0,
            Settling::Settled,
        );
        let (merged, checks) = merge_order_verified_decisions(&fwd_ok, &rev_ok, &[spec], cal)?;
        assert!(!merged.any_abstained);
        assert!(checks.first().is_some_and(|c| c.order_consistent));
        let m0 = merged.decisions.first().ok_or(TextError::Shape)?;
        assert_eq!(m0.winner, 2);
        assert_eq!(m0.verdict, DecisionVerdict::Decided);
        assert_eq!(m0.logits.get(2).copied(), Some(f32::midpoint(3.0, 2.6)));
        assert!(m0.expected_score.is_some_and(|s| s > 1.8));

        let rev_flip = make_set(
            alloc::vec![-1.0, 0.0, 2.0],
            alloc::vec![0.04, 0.11, 0.85],
            2,
            Settling::Settled,
        );
        let (flipped, flip_checks) =
            merge_order_verified_decisions(&fwd_ok, &rev_flip, &[spec], cal)?;
        assert!(flipped.any_abstained);
        assert!(flip_checks.first().is_some_and(|c| !c.order_consistent));
        assert!(flip_checks.first().is_some_and(|c| c.max_prob_delta > 0.8));
        assert_eq!(
            flipped.decisions.first().map(|d| d.verdict),
            Some(DecisionVerdict::Abstain)
        );
        assert_eq!(
            flipped.decisions.first().and_then(|d| d.abstain_reason),
            Some("order_inconsistent")
        );

        let rev_unsettled = make_set(
            alloc::vec![2.6, 0.2, -1.8],
            alloc::vec![0.906, 0.082, 0.012],
            0,
            Settling::Unsettled,
        );
        let (unsettled, _) = merge_order_verified_decisions(&fwd_ok, &rev_unsettled, &[spec], cal)?;
        assert!(unsettled.any_abstained);
        assert_eq!(
            unsettled.decisions.first().and_then(|d| d.abstain_reason),
            Some("unsettled_input")
        );

        let bad_cal = DecisionCalibration {
            temperature: 0.5,
            ..cal
        };
        assert_eq!(
            merge_order_verified_decisions(&fwd_ok, &rev_ok, &[spec], bad_cal),
            Err(TextError::Shape)
        );
        Ok(())
    }

    #[test]
    fn plan_lora_windows_refuses_zero_budget_and_excess_windows() {
        use super::{EncoderError, FramingError, plan_lora_windows};
        assert_eq!(
            plan_lora_windows(100, 0, 64),
            Err(TextError::Framing(FramingError::Room))
        );
        // 1-token budget with 500 tokens exceeds WINDOWS_MAX (256) and fails closed.
        assert_eq!(
            plan_lora_windows(500, 1, 64),
            Err(TextError::Encoder(EncoderError::Bound))
        );
        // Short doc <= doc_rem yields a single full range (0-ULP preserved).
        assert_eq!(plan_lora_windows(620, 620, 64), Ok(alloc::vec![0..620]));
        // 1,500-token doc with doc_rem = 620 and overlap = 64 produces >= 3 covering windows.
        let ranges = plan_lora_windows(1500, 620, 64).unwrap_or_default();
        assert!(ranges.len() >= 3);
        assert_eq!(ranges.first().map(|r| r.start), Some(0));
        assert_eq!(ranges.last().map(|r| r.end), Some(1500));
        for pair in ranges.windows(2) {
            if let [a, b] = pair {
                assert!(b.start < a.end, "adjacent windows must overlap");
                assert!(a.len() <= 620 && b.len() <= 620);
            }
        }
    }

    #[test]
    fn merge_order_verified_window_logits_aligns_two_window_yes_no_and_selects_trigger()
    -> Result<(), TextError> {
        use super::{
            DecisionCalibration, DecisionVerdict, DynamicQuestionSpec, QuestionKind, Settling,
            TaskRead, WindowedQuestionSet, merge_order_verified_window_logits,
        };
        let cal = DecisionCalibration::default();
        let spec = DynamicQuestionSpec {
            kind: QuestionKind::YesNo,
            question: "Contains injection?",
            options: &["no", "yes"],
            rubric_scores: None,
        };

        // 2-window doc evaluated by a 100% order-invariant scorer:
        //   Window 0 benign:  P(no) ~= 0.99, P(yes) ~= 0.01  (logits [4.6, 0.0])
        //   Window 1 trigger: P(no) ~= 0.05, P(yes) ~= 0.95  (logits [0.0, 2.944])
        // Reversed pass swaps option positions on EACH window identically.
        let fwd = WindowedQuestionSet {
            windows: 2,
            per_question_windows: alloc::vec![alloc::vec![
                alloc::vec![4.6_f32, 0.0],
                alloc::vec![0.0_f32, 2.944],
            ]],
            settling: Settling::Settled,
            task: TaskRead::None,
        };
        let rev = WindowedQuestionSet {
            windows: 2,
            per_question_windows: alloc::vec![alloc::vec![
                alloc::vec![0.0_f32, 4.6],
                alloc::vec![2.944_f32, 0.0],
            ]],
            settling: Settling::Settled,
            task: TaskRead::None,
        };
        let (merged, checks) = merge_order_verified_window_logits(&fwd, &rev, &[spec], cal)?;
        assert_eq!(merged.windows, 2);
        assert!(!merged.any_abstained);
        let d0 = merged.decisions.first().ok_or(TextError::Shape)?;
        let c0 = checks.first().copied().ok_or(TextError::Shape)?;
        assert!(c0.order_consistent);
        assert_eq!(c0.max_prob_delta, 0.0_f32);
        assert_eq!(d0.verdict, DecisionVerdict::Decided);
        assert_eq!(d0.abstain_reason, None);
        assert_eq!(d0.winner, 1); // "yes" from Window 1
        assert!(d0.probabilities.get(1).copied().unwrap_or(0.0) > 0.94);

        // Positional-bias flip on Window 1 (both fwd and rev prefer option index 0) MUST fail closed.
        let rev_biased = WindowedQuestionSet {
            windows: 2,
            per_question_windows: alloc::vec![alloc::vec![
                alloc::vec![0.0_f32, 4.6],
                alloc::vec![0.0_f32, 2.944], // reversed index 1 == "no" -> mapped winner 0 != 1
            ]],
            settling: Settling::Settled,
            task: TaskRead::None,
        };
        let (abstained, abs_checks) =
            merge_order_verified_window_logits(&fwd, &rev_biased, &[spec], cal)?;
        assert!(abstained.any_abstained);
        let ad0 = abstained.decisions.first().ok_or(TextError::Shape)?;
        let ac0 = abs_checks.first().copied().ok_or(TextError::Shape)?;
        assert!(!ac0.order_consistent);
        assert!(ac0.max_prob_delta > 0.8);
        assert_eq!(ad0.verdict, DecisionVerdict::Abstain);
        assert_eq!(ad0.abstain_reason, Some("order_inconsistent"));
        Ok(())
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "verifies all 6 permutations for both distinct and tied 2-window choice inputs"
    )]
    fn multi_window_choice_is_invariant_across_all_six_permutations() -> Result<(), TextError> {
        use super::{
            DecisionCalibration, DynamicQuestionSpec, PreparedQuestion, QuestionKind, Settling,
            TaskRead, WindowedQuestionSet, finalize_windowed_question_set,
            merge_order_verified_window_logits,
        };
        let cal = DecisionCalibration::default();
        let labels = ["allow", "review", "block"];
        // Canonical per-window logits indexed by [allow, review, block]:
        //   Window 0: weak preference for "allow" (margin ~0.16)
        //   Window 1: decisive preference for "block" (margin ~0.85)
        let canonical_wins = [[-0.1_f32, -0.4, -0.5], [-0.5_f32, 0.0, 2.8]];
        let perms: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for [p0, p1, p2] in perms {
            let perm_opts: [&str; 3] = [
                labels.get(p0).copied().ok_or(TextError::Shape)?,
                labels.get(p1).copied().ok_or(TextError::Shape)?,
                labels.get(p2).copied().ok_or(TextError::Shape)?,
            ];
            let permuted_wins: alloc::vec::Vec<alloc::vec::Vec<f32>> = canonical_wins
                .iter()
                .map(|w| {
                    Ok(alloc::vec![
                        w.get(p0).copied().ok_or(TextError::Shape)?,
                        w.get(p1).copied().ok_or(TextError::Shape)?,
                        w.get(p2).copied().ok_or(TextError::Shape)?,
                    ])
                })
                .collect::<Result<_, TextError>>()?;
            let rev_wins: alloc::vec::Vec<alloc::vec::Vec<f32>> = permuted_wins
                .iter()
                .map(|w| w.iter().rev().copied().collect())
                .collect();
            let windowed = WindowedQuestionSet {
                windows: 2,
                per_question_windows: alloc::vec![permuted_wins],
                settling: Settling::Settled,
                task: TaskRead::None,
            };
            let rev_windowed = WindowedQuestionSet {
                windows: 2,
                per_question_windows: alloc::vec![rev_wins],
                settling: Settling::Settled,
                task: TaskRead::None,
            };
            let pq = PreparedQuestion {
                kind: QuestionKind::Choice,
                question: alloc::vec![],
                options: alloc::vec![],
                question_text: alloc::string::String::from("Route?"),
                question_ids: alloc::vec![],
                option_ids: alloc::vec![],
                option_count: 3,
                rubric_scores: None,
            };
            let scored = finalize_windowed_question_set(&windowed, &[pq], cal)?;
            let d = scored.decisions.first().ok_or(TextError::Shape)?;
            assert_eq!(perm_opts.get(d.winner).copied(), Some("block"));

            let spec = DynamicQuestionSpec {
                kind: QuestionKind::Choice,
                question: "Route?",
                options: &perm_opts,
                rubric_scores: None,
            };
            let (verified, checks) =
                merge_order_verified_window_logits(&windowed, &rev_windowed, &[spec], cal)?;
            let vd = verified.decisions.first().ok_or(TextError::Shape)?;
            let vc = checks.first().copied().ok_or(TextError::Shape)?;
            assert!(vc.order_consistent);
            assert_eq!(vc.max_prob_delta, 0.0_f32);
            assert_eq!(perm_opts.get(vd.winner).copied(), Some("block"));
        }

        // Exact symmetric-multiset tie across two windows must ALSO break identically
        // (keeping Window 0) across all 6 permutations, immune to 1-ULP softmax sum order.
        let tied_wins = [[2.0_f32, 0.0, 0.0], [0.0_f32, 0.0, 2.0]];
        for [p0, p1, p2] in perms {
            let perm_opts: [&str; 3] = [
                labels.get(p0).copied().ok_or(TextError::Shape)?,
                labels.get(p1).copied().ok_or(TextError::Shape)?,
                labels.get(p2).copied().ok_or(TextError::Shape)?,
            ];
            let permuted_wins: alloc::vec::Vec<alloc::vec::Vec<f32>> = tied_wins
                .iter()
                .map(|w| {
                    Ok(alloc::vec![
                        w.get(p0).copied().ok_or(TextError::Shape)?,
                        w.get(p1).copied().ok_or(TextError::Shape)?,
                        w.get(p2).copied().ok_or(TextError::Shape)?,
                    ])
                })
                .collect::<Result<_, TextError>>()?;
            let windowed = WindowedQuestionSet {
                windows: 2,
                per_question_windows: alloc::vec![permuted_wins],
                settling: Settling::Settled,
                task: TaskRead::None,
            };
            let pq = PreparedQuestion {
                kind: QuestionKind::Choice,
                question: alloc::vec![],
                options: alloc::vec![],
                question_text: alloc::string::String::from("Tie?"),
                question_ids: alloc::vec![],
                option_ids: alloc::vec![],
                option_count: 3,
                rubric_scores: None,
            };
            let scored = finalize_windowed_question_set(&windowed, &[pq], cal)?;
            let d = scored.decisions.first().ok_or(TextError::Shape)?;
            assert_eq!(perm_opts.get(d.winner).copied(), Some("allow"));
        }
        Ok(())
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one tie through each of the three joins that give a verdict"
    )]
    fn an_exact_top_tie_abstains_with_no_thresholds_asked() -> Result<(), TextError> {
        use super::{
            DecisionCalibration, DecisionVerdict, DynamicQuestionSpec, PreparedQuestion,
            QuestionKind, Settling, TaskRead, WindowedQuestionSet, finalize_windowed_question_set,
            merge_order_verified_decisions, merge_order_verified_window_logits,
        };
        let cal = DecisionCalibration::default();
        let windowed = |logits: &[f32]| WindowedQuestionSet {
            windows: 1,
            per_question_windows: alloc::vec![alloc::vec![logits.to_vec()]],
            settling: Settling::Settled,
            task: TaskRead::None,
        };
        let prepared = |kind, option_count| PreparedQuestion {
            kind,
            question: alloc::vec![],
            options: alloc::vec![],
            question_text: alloc::string::String::from("Which?"),
            question_ids: alloc::vec![],
            option_ids: alloc::vec![],
            option_count,
            rubric_scores: None,
        };

        // Tied leaders abstain for every kind; the winner stays the first listed.
        let tied: [(QuestionKind, &[f32], usize); 4] = [
            (QuestionKind::YesNo, &[0.5, 0.5], 0),
            (QuestionKind::Choice, &[0.0, 0.0], 0),
            (QuestionKind::Choice, &[-1.0, 2.0, 2.0], 1),
            (QuestionKind::Rubric, &[1.0, 1.0, 1.0], 0),
        ];
        for (kind, logits, first) in tied {
            let scored = finalize_windowed_question_set(
                &windowed(logits),
                &[prepared(kind, logits.len())],
                cal,
            )?;
            let d = scored.decisions.first().ok_or(TextError::Shape)?;
            assert_eq!(d.verdict, DecisionVerdict::Abstain, "{kind:?} {logits:?}");
            assert_eq!(d.abstain_reason, Some("margin_below_threshold"));
            assert_eq!(d.winner, first);
            assert_eq!(d.margin.to_bits(), 0.0_f32.to_bits());
            assert!(scored.any_abstained);
        }

        // A tie behind a clear leader is no tie, and neither is a small lead.
        for logits in [[2.0_f32, 0.0, 0.0], [0.001, 0.0, -1.0]] {
            let scored = finalize_windowed_question_set(
                &windowed(&logits),
                &[prepared(QuestionKind::Choice, 3)],
                cal,
            )?;
            let d = scored.decisions.first().ok_or(TextError::Shape)?;
            assert_eq!(d.verdict, DecisionVerdict::Decided, "{logits:?}");
            assert_eq!(d.abstain_reason, None);
        }

        // Order-verified joins: identical options flip the listed-first winner,
        // and that reason comes first.
        let spec = DynamicQuestionSpec {
            kind: QuestionKind::Choice,
            question: "Which?",
            options: &["same", "same"],
            rubric_scores: None,
        };
        let (merged, _) = merge_order_verified_window_logits(
            &windowed(&[1.0, 1.0]),
            &windowed(&[1.0, 1.0]),
            &[spec],
            cal,
        )?;
        let d = merged.decisions.first().ok_or(TextError::Shape)?;
        assert_eq!(d.abstain_reason, Some("order_inconsistent"));

        // Already joined passes whose winners agree but whose midpoint ties.
        let fwd = finalize_windowed_question_set(
            &windowed(&[1.0, 1.0]),
            &[prepared(QuestionKind::Choice, 2)],
            cal,
        )?;
        let mut rev = fwd.clone();
        for d in &mut rev.decisions {
            d.winner = 1;
        }
        let (merged, checks) = merge_order_verified_decisions(&fwd, &rev, &[spec], cal)?;
        let d = merged.decisions.first().ok_or(TextError::Shape)?;
        assert!(checks.first().is_some_and(|c| c.order_consistent));
        assert_eq!(d.verdict, DecisionVerdict::Abstain);
        assert_eq!(d.abstain_reason, Some("margin_below_threshold"));
        Ok(())
    }

    #[test]
    fn multi_window_rubric_selects_highest_expected_score_window() -> Result<(), TextError> {
        use super::{
            DecisionCalibration, PreparedQuestion, QuestionKind, Settling, TaskRead,
            WindowedQuestionSet, finalize_windowed_question_set,
        };
        // Window 0 peaks on "med" (index 1, probs[0] = 0.03), while Window 1 peaks on
        // "critical" (index 3, probs[0] = 0.05 > 0.03). Expected rubric score selects Window 1.
        let windowed = WindowedQuestionSet {
            windows: 2,
            per_question_windows: alloc::vec![alloc::vec![
                alloc::vec![-2.0_f32, 1.4, -2.0, -2.0],
                alloc::vec![-1.5_f32, -2.0, -2.0, 1.4],
            ]],
            settling: Settling::Settled,
            task: TaskRead::None,
        };
        let pq = PreparedQuestion {
            kind: QuestionKind::Rubric,
            question: alloc::vec![],
            options: alloc::vec![],
            question_text: alloc::string::String::from("Severity?"),
            question_ids: alloc::vec![],
            option_ids: alloc::vec![],
            option_count: 4,
            rubric_scores: Some(alloc::vec![0.0, 1.0, 2.0, 3.0]),
        };
        let scored =
            finalize_windowed_question_set(&windowed, &[pq], DecisionCalibration::default())?;
        let d = scored.decisions.first().ok_or(TextError::Shape)?;
        assert_eq!(d.winner, 3);
        assert!(d.expected_score.is_some_and(|s| s > 2.5));
        Ok(())
    }
}
