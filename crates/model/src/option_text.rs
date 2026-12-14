//! A custom policy question with its own options, compiled once, then raw
//! text in and the cautious window's answer out, over an option encoder
//! `redeye-native-model` admitted whole. Dormant.
//!
//! [`compile_question`] takes the encoder, the tokenizer, an
//! [`OptionTextProfile`], the question's instructions, two to
//! `ENCODER_OPTIONS_MAX` option texts and the side the question is cautious
//! on. It applies the profile's pre-pass to the question and to each option
//! by itself, checks every id, builds each option's sequence as the trainer
//! did, `[CLS] ids("OPTION\n") option [SEP]`, and encodes every option once,
//! so a call is scored against cached vectors.
//!
//! [`score_option_text`] takes the compiled question, the task's text or
//! none, and the content's text. In this order:
//!
//! 1. the pre-pass is applied to the task and the content, each by itself;
//! 2. each piece is tokenized by itself: the prefix is `[CLS]`, then, for a
//!    task, `ids("TASK\n")`, the task and `ids("\n")`, then
//!    `ids("QUESTION\n")`, the question, `[SEP]` and `ids("CONTENT\n")`. No
//!    task (`None`) has no task line; an empty task (`Some("")`) is a task;
//! 3. no piece may hold the CLS or SEP id, a special id, or an id outside the
//!    encoder's vocabulary: refused, never replaced;
//! 4. the windows come from [`crate::window::plan`] at the profile's window,
//!    behind the prefix and the closing `[SEP]`: they cover every content id,
//!    the last one is a full window ending at the content's end, and past
//!    `WINDOWS_MAX` the content is refused whole. Each window is
//!    `prefix + content[s..e] + [SEP]`;
//! 5. every window is run, one at a time: each is built, scored against the
//!    cached options and folded into the running answer before the next, so
//!    memory does not grow with their count. Every logit must be finite;
//! 6. the windows are joined toward the question's cautious side. With two
//!    options, a window's log-odds is `logits[1] - logits[0]` (option 1 is
//!    the restricting one), and [`Caution::High`] keeps the largest,
//!    [`Caution::Low`] the smallest. With three or more, each window's
//!    logits go through the two-pass softmax (`crate::ops`), and
//!    the window kept is the one whose option 0 (the benign one) is least
//!    likely under [`Caution::High`], most likely under [`Caution::Low`]; on
//!    a tie the earliest window is kept. Its likeliest option is the answer.
//!
//! **Cut text is a type of its own.** The trainer read the first `task_max`
//! ids of a task, the first `question_max` of a question and the first
//! `option_max` of each option. [`compile_question`] cuts the question and
//! the options as the trainer did and records it ([`PolicyRead`]);
//! [`score_option_text`] refuses a task past `task_max` and a question whose
//! policy was cut, and returns a [`WholeOptionScore`]. Only
//! [`score_option_text_cutting_task`] reads cut text, and its result is an
//! [`OptionTextScore`]: [`OptionTextScore::Whole`] when nothing was cut,
//! [`OptionTextScore::Cut`] (a [`CutOptionScore`] with every length) when
//! the task, the question or an option was. There is no conversion from a
//! [`CutOptionScore`] to a [`WholeOptionScore`].
//!
//! **Settling is never dropped.** Every result carries [`Settling`]:
//! `Unsettled` when the question, any option, the task or the content was
//! still changing after three passes of `decode-v4`, always `Settled` under
//! `boundary` (settling rule).
//!
//! **The caller's duty.** A compiled question is scored with the encoder and
//! the tokenizer it was compiled with: the cached vectors are that
//! encoder's, the question's ids that tokenizer's.
//!
//! No error value holds text or a token id.
//!
//! Note: nothing selects it, and nothing calls it outside tests.

use alloc::vec::Vec;
use core::ops::Range;

use crate::encoder::EncoderError;
use crate::encoder_bundle::{AdmittedOptionEncoder, EncodedOptions};
use crate::ops;
use crate::prim;
use crate::quant_i8::Q8Kernels;
use redeye_core::bounds::encoder::{ENCODER_OPTIONS_MAX, ENCODER_SEQ_MAX};
use redeye_text::{EncoderBpe, Refusal};

use crate::card::log_odds_to_ppm;
pub use crate::encoder_text::Settling;
pub use crate::encoder_text::{CONTENT_LINE, NEWLINE, TASK_LINE};
use crate::identity::Prepass;
pub use crate::question::Caution;
use crate::window::{WindowError, plan};

/// The line that opens every option's sequence.
pub const OPTION_LINE: &str = "OPTION\n";
/// The line that opens the question, in every window.
pub const QUESTION_LINE: &str = "QUESTION\n";
/// The question ids the trainer read.
pub const QUESTION_MAX_DEFAULT: usize = 128; // not-a-redeye-bound: the trainer's question cut
/// The option ids the trainer read.
pub const OPTION_MAX_DEFAULT: usize = 96; // not-a-redeye-bound: the trainer's option cut

/// The binary log-odds the probability is taken at, either side: the
/// trainer's clamp.
const ODDS_CLAMP: f32 = 60.0;

/// How an option encoder reads text: its pre-pass, its windows, the cuts it
/// was trained with and its framing ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptionTextProfile {
    /// The pre-pass applied to every text piece.
    pub prepass: Prepass,
    /// Every window's ids, prefix and closing SEP included: at most
    /// `ENCODER_SEQ_MAX` and the encoder's own sequence bound.
    pub window: usize,
    /// The content ids neighbouring windows share: less than `window`.
    pub overlap: usize,
    /// The task ids the trainer read.
    pub task_max: usize,
    /// The question ids the trainer read: at least one.
    pub question_max: usize,
    /// The option ids the trainer read: at least one.
    pub option_max: usize,
    /// The CLS id: the tokenizer's, inside the encoder's vocabulary.
    pub cls_id: u32,
    /// The SEP id: the tokenizer's, inside the encoder's vocabulary, not CLS.
    pub sep_id: u32,
}

/// What [`compile_question`] read of the policy: the question's ids and
/// how many options were cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PolicyRead {
    /// The ids the question had.
    pub question_had: usize,
    /// The ids of the question the windows read: at most `question_max`.
    pub question_read: usize,
    /// The options longer than `option_max`, each cut to its first
    /// `option_max` ids.
    pub options_cut: usize,
}

impl PolicyRead {
    /// Whether nothing was cut.
    #[must_use]
    pub const fn is_whole(&self) -> bool {
        self.question_had == self.question_read && self.options_cut == 0
    }
}

/// A policy question compiled once: its profile, its question's ids, its
/// options' cached vectors and its cautious side.
#[derive(Debug, PartialEq)]
pub struct CompiledDynamicQuestion {
    profile: OptionTextProfile,
    question_ids: Vec<u32>,
    options: EncodedOptions,
    caution: Caution,
    settling: Settling,
    read: PolicyRead,
}

impl CompiledDynamicQuestion {
    /// The profile it was compiled at.
    #[must_use]
    pub const fn profile(&self) -> &OptionTextProfile {
        &self.profile
    }

    /// The question's ids every window reads.
    #[must_use]
    pub fn question_ids(&self) -> &[u32] {
        &self.question_ids
    }

    /// The options' cached vectors.
    #[must_use]
    pub const fn options(&self) -> &EncodedOptions {
        &self.options
    }

    /// How many options.
    #[must_use]
    pub fn option_count(&self) -> usize {
        self.options.len()
    }

    /// The side the question is cautious on.
    #[must_use]
    pub const fn caution(&self) -> Caution {
        self.caution
    }

    /// Whether the pre-pass settled on the question and every option.
    #[must_use]
    pub const fn settling(&self) -> Settling {
        self.settling
    }

    /// What was read of the policy.
    #[must_use]
    pub const fn read(&self) -> PolicyRead {
        self.read
    }
}

/// A two-option question's answer: the kept window's log-odds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BinaryAnswer {
    log_odds: f32,
    prob_true: f32,
    prob_ppm: u32,
    window: usize,
}

impl BinaryAnswer {
    /// The kept log-odds, `logits[1] - logits[0]`: the largest over the
    /// windows under [`Caution::High`], the smallest under [`Caution::Low`].
    #[must_use]
    pub const fn log_odds(&self) -> f32 {
        self.log_odds
    }

    /// `1 / (1 + exp(-odds))`, the odds clamped to the trainer's sixty
    /// either side, `exp` being `crate::prim::exp`.
    #[must_use]
    pub const fn prob_true(&self) -> f32 {
        self.prob_true
    }

    /// The probability in parts per million, as
    /// [`crate::card::log_odds_to_ppm`] gives it.
    #[must_use]
    pub const fn prob_ppm(&self) -> u32 {
        self.prob_ppm
    }

    /// The window the log-odds was kept from: the earliest of equals.
    #[must_use]
    pub const fn window(&self) -> usize {
        self.window
    }
}

/// A question of three or more options: the kept window's distribution.
#[derive(Clone, Debug, PartialEq)]
pub struct ChoiceAnswer {
    best: usize,
    window: usize,
    probabilities: Vec<f32>,
    logits: Vec<f32>,
}

impl ChoiceAnswer {
    /// The kept window's likeliest option: the earliest of equals.
    #[must_use]
    pub const fn best_option_index(&self) -> usize {
        self.best
    }

    /// The window kept.
    #[must_use]
    pub const fn window(&self) -> usize {
        self.window
    }

    /// The kept window's probability for each option, in order.
    #[must_use]
    pub fn probabilities(&self) -> &[f32] {
        &self.probabilities
    }

    /// The kept window's logit for each option, in order.
    #[must_use]
    pub fn raw_logits(&self) -> &[f32] {
        &self.logits
    }
}

/// The answer, by the question's number of options.
#[derive(Clone, Debug, PartialEq)]
pub enum OptionAnswer {
    /// Two options.
    Binary(BinaryAnswer),
    /// Three or more.
    Choice(ChoiceAnswer),
}

/// The cautious window's answer over the whole text: nothing was cut.
#[derive(Clone, Debug, PartialEq)]
pub struct WholeOptionScore {
    windows: usize,
    input_tokens: usize,
    answer: OptionAnswer,
    settling: Settling,
}

impl WholeOptionScore {
    /// The windows run.
    #[must_use]
    pub const fn windows(&self) -> usize {
        self.windows
    }

    /// The content's ids.
    #[must_use]
    pub const fn input_tokens(&self) -> usize {
        self.input_tokens
    }

    /// The answer.
    #[must_use]
    pub const fn answer(&self) -> &OptionAnswer {
        &self.answer
    }

    /// Whether the pre-pass settled on the question, every option, the task
    /// and the content.
    #[must_use]
    pub const fn settling(&self) -> Settling {
        self.settling
    }
}

/// The cautious window's answer over a text whose task, question or
/// options were cut as the trainer did. Not an answer on the whole text: it
/// has no conversion to [`WholeOptionScore`].
#[derive(Clone, Debug, PartialEq)]
pub struct CutOptionScore {
    windows: usize,
    input_tokens: usize,
    answer: OptionAnswer,
    settling: Settling,
    task: Option<(usize, usize)>,
    policy: PolicyRead,
}

impl CutOptionScore {
    /// The windows run.
    #[must_use]
    pub const fn windows(&self) -> usize {
        self.windows
    }

    /// The content's ids.
    #[must_use]
    pub const fn input_tokens(&self) -> usize {
        self.input_tokens
    }

    /// The answer over the cut text.
    #[must_use]
    pub const fn answer(&self) -> &OptionAnswer {
        &self.answer
    }

    /// Whether the pre-pass settled on every piece.
    #[must_use]
    pub const fn settling(&self) -> Settling {
        self.settling
    }

    /// For a cut task, the ids it had and the ids the windows read; `None`
    /// when the task, if any, was read whole.
    #[must_use]
    pub const fn task_cut(&self) -> Option<(usize, usize)> {
        self.task
    }

    /// What was read of the policy.
    #[must_use]
    pub const fn policy(&self) -> PolicyRead {
        self.policy
    }
}

/// What [`score_option_text_cutting_task`] read: every use must match on it.
#[derive(Clone, Debug, PartialEq)]
pub enum OptionTextScore {
    /// Nothing was cut.
    Whole(WholeOptionScore),
    /// The task, the question or an option was cut.
    Cut(CutOptionScore),
}

impl OptionTextScore {
    /// Whether the pre-pass settled on every piece.
    #[must_use]
    pub const fn settling(&self) -> Settling {
        match self {
            OptionTextScore::Whole(score) => score.settling(),
            OptionTextScore::Cut(score) => score.settling(),
        }
    }
}

/// Why a question was not compiled or a text gave no answer. No variant
/// holds text or a token id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptionTextError {
    /// A window of no ids, past `ENCODER_SEQ_MAX` or the encoder's sequence
    /// bound, an overlap of the whole window, or a cut of no ids.
    Profile,
    /// CLS and SEP equal, outside the encoder's vocabulary, or not the
    /// tokenizer's own.
    FramingIds,
    /// Fewer than two options, or more than `ENCODER_OPTIONS_MAX`.
    Options,
    /// A question of no text.
    EmptyQuestion,
    /// An option of no text, or of no id after its pre-pass.
    EmptyOption,
    /// A text past the tokenizer's input bound.
    AnnotationInputTooLarge,
    /// The tokenizer refused a piece (an uncovered code point, a resource).
    Tokenize,
    /// A piece holds the CLS or SEP id or another special id.
    SpecialId,
    /// A piece holds an id outside the encoder's vocabulary.
    OutOfVocabulary,
    /// An option's sequence longer than the profile's window.
    OptionTooLong,
    /// A task longer than the profile's `task_max`, in
    /// [`score_option_text`].
    TaskTooLong {
        /// Its ids.
        len: usize,
        /// The profile's `task_max`.
        limit: usize,
    },
    /// A question compiled from cut text, in [`score_option_text`].
    PolicyCut,
    /// The windows could not be laid out.
    Window(WindowError),
    /// The encoder refused an option or a window.
    Encoder(EncoderError),
    /// Logits of another number than the options.
    Shape,
    /// A logit, a log-odds or a probability that is NaN or infinite.
    NonFinite,
    /// `crate::prim::exp` could not certify its result.
    Primitive,
    /// An allocation failed.
    Resource,
}

impl OptionTextError {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            OptionTextError::Profile => "redeye-model-option-text-profile",
            OptionTextError::FramingIds => "redeye-model-option-text-framing-ids",
            OptionTextError::Options => "redeye-model-option-text-options",
            OptionTextError::EmptyQuestion => "redeye-model-option-text-empty-question",
            OptionTextError::EmptyOption => "redeye-model-option-text-empty-option",
            OptionTextError::AnnotationInputTooLarge => "redeye-model-option-text-too-large",
            OptionTextError::Tokenize => "redeye-model-option-text-tokenize",
            OptionTextError::SpecialId => "redeye-model-option-text-special-id",
            OptionTextError::OutOfVocabulary => "redeye-model-option-text-out-of-vocabulary",
            OptionTextError::OptionTooLong => "redeye-model-option-text-option-too-long",
            OptionTextError::TaskTooLong { .. } => "redeye-model-option-text-task-too-long",
            OptionTextError::PolicyCut => "redeye-model-option-text-policy-cut",
            OptionTextError::Window(error) => error.name(),
            OptionTextError::Encoder(_) => "redeye-model-option-text-encoder",
            OptionTextError::Shape => "redeye-model-option-text-shape",
            OptionTextError::NonFinite => "redeye-model-option-text-non-finite",
            OptionTextError::Primitive => "redeye-model-option-text-primitive",
            OptionTextError::Resource => "redeye-model-option-text-resource",
        }
    }
}

/// A tokenizer refusal, with what it holds of the text dropped.
const fn tokenize_error(refusal: Refusal) -> OptionTextError {
    match refusal {
        Refusal::AnnotationInputTooLarge => OptionTextError::AnnotationInputTooLarge,
        _ => OptionTextError::Tokenize,
    }
}

/// An encoder refusal, with any token id it holds dropped.
const fn encoder_error(error: EncoderError) -> OptionTextError {
    match error {
        EncoderError::TokenOutOfRange { .. } => OptionTextError::OutOfVocabulary,
        other => OptionTextError::Encoder(other),
    }
}

/// Both settled, or unsettled.
const fn both(a: Settling, b: Settling) -> Settling {
    match (a, b) {
        (Settling::Settled, Settling::Settled) => Settling::Settled,
        _ => Settling::Unsettled,
    }
}

/// The checked profile, the tokenizer and the encoder's vocabulary.
struct Reader<'p, 't, 'a> {
    profile: &'p OptionTextProfile,
    tokenizer: &'t EncoderBpe<'a>,
    vocab: usize,
}

impl Reader<'_, '_, '_> {
    /// The profile checked against the encoder and the tokenizer.
    fn new<'p, 't, 'a, K: Q8Kernels>(
        encoder: &AdmittedOptionEncoder<K>,
        tokenizer: &'t EncoderBpe<'a>,
        profile: &'p OptionTextProfile,
    ) -> Result<Reader<'p, 't, 'a>, OptionTextError> {
        let config = encoder.config();
        if profile.window == 0
            || profile.window > ENCODER_SEQ_MAX
            || profile.window > config.max_seq_len
            || profile.overlap >= profile.window
            || profile.question_max == 0
            || profile.option_max == 0
        {
            return Err(OptionTextError::Profile);
        }
        let vocab = config.vocab_size;
        let inside = |id: u32| usize::try_from(id).is_ok_and(|id| id < vocab);
        let (cls, sep) = (profile.cls_id, profile.sep_id);
        if cls == sep
            || !inside(cls)
            || !inside(sep)
            || tokenizer.cls_id() != Some(cls)
            || tokenizer.sep_id() != Some(sep)
        {
            return Err(OptionTextError::FramingIds);
        }
        Ok(Reader {
            profile,
            tokenizer,
            vocab,
        })
    }

    /// A fixed line's ids, with no pre-pass.
    fn line(&self, line: &str) -> Result<Vec<u32>, OptionTextError> {
        let ids = self
            .tokenizer
            .encode_ordinary(line)
            .map_err(tokenize_error)?;
        self.check(&ids)?;
        Ok(ids)
    }

    /// A text piece's ids after the profile's pre-pass, and its settling.
    fn text(&self, piece: &str) -> Result<(Vec<u32>, Settling), OptionTextError> {
        let (ids, settling) = match self.profile.prepass {
            Prepass::Boundary => self
                .tokenizer
                .encode_ordinary_sanitized(piece)
                .map(|ids| (ids, Settling::Settled))
                .map_err(tokenize_error)?,
            Prepass::DecodeV4 => self
                .tokenizer
                .encode_ordinary_decoded(piece)
                .map(|decoded| (decoded.value, decoded.settling))
                .map_err(tokenize_error)?,
            Prepass::DecodeV5 => self
                .tokenizer
                .encode_ordinary_decoded_v5(piece)
                .map(|decoded| (decoded.value, decoded.settling))
                .map_err(tokenize_error)?,
            Prepass::DecodeV6 => self
                .tokenizer
                .encode_ordinary_decoded_v6(piece)
                .map(|decoded| (decoded.value, decoded.settling))
                .map_err(tokenize_error)?,
        };
        self.check(&ids)?;
        Ok((ids, settling))
    }

    /// Every id of a piece: none the CLS or SEP id or another special id
    /// (Redeye's tokenizer cannot produce one, so one is refused, never
    /// replaced), and none outside the encoder's vocabulary.
    fn check(&self, ids: &[u32]) -> Result<(), OptionTextError> {
        check_ids(
            ids,
            |id| {
                id == self.profile.cls_id
                    || id == self.profile.sep_id
                    || self.tokenizer.is_special(id)
            },
            |id| !usize::try_from(id).is_ok_and(|id| id < self.vocab),
        )
    }
}

fn check_ids(
    ids: &[u32],
    special: impl Fn(u32) -> bool,
    outside: impl Fn(u32) -> bool,
) -> Result<(), OptionTextError> {
    for &id in ids {
        if special(id) {
            return Err(OptionTextError::SpecialId);
        }
        if outside(id) {
            return Err(OptionTextError::OutOfVocabulary);
        }
    }
    Ok(())
}

/// The pieces' ids joined into one fallibly reserved list.
fn joined(pieces: &[&[u32]], extra: usize) -> Result<Vec<u32>, OptionTextError> {
    let total = pieces
        .iter()
        .try_fold(extra, |total, piece| total.checked_add(piece.len()))
        .ok_or(OptionTextError::Resource)?;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| OptionTextError::Resource)?;
    for piece in pieces {
        out.extend_from_slice(piece);
    }
    Ok(out)
}

/// Compile a policy question: the pre-pass on the question and on each
/// option by itself, every id checked, each option's sequence
/// `[CLS] ids("OPTION\n") option[..option_max] [SEP]` encoded once, and the
/// question's ids cut to `question_max` as the trainer did (the cut is
/// recorded in [`CompiledDynamicQuestion::read`]).
///
/// # Errors
///
/// In this order, each by name: [`OptionTextError::Profile`] and
/// [`OptionTextError::FramingIds`]; [`OptionTextError::Options`];
/// [`OptionTextError::EmptyQuestion`]; [`OptionTextError::EmptyOption`]
/// for an option of no text; then, piece by piece (the fixed line, the
/// question, each option), [`OptionTextError::AnnotationInputTooLarge`]
/// and [`OptionTextError::Tokenize`] from the tokenizer,
/// [`OptionTextError::SpecialId`] and [`OptionTextError::OutOfVocabulary`],
/// [`OptionTextError::EmptyOption`] for an option of no id and
/// [`OptionTextError::OptionTooLong`]; then [`OptionTextError::Encoder`].
pub fn compile_question<K: Q8Kernels>(
    encoder: &AdmittedOptionEncoder<K>,
    tokenizer: &EncoderBpe<'_>,
    profile: &OptionTextProfile,
    question: &str,
    options: &[&str],
    caution: Caution,
) -> Result<CompiledDynamicQuestion, OptionTextError> {
    let reader = Reader::new(encoder, tokenizer, profile)?;
    if options.len() < 2 || options.len() > ENCODER_OPTIONS_MAX {
        return Err(OptionTextError::Options);
    }
    if question.is_empty() {
        return Err(OptionTextError::EmptyQuestion);
    }
    if options.iter().any(|option| option.is_empty()) {
        return Err(OptionTextError::EmptyOption);
    }
    let option_line = reader.line(OPTION_LINE)?;
    let (mut question_ids, mut settling) = reader.text(question)?;
    let question_had = question_ids.len();
    question_ids.truncate(profile.question_max);
    let mut sequences: Vec<Vec<u32>> = Vec::new();
    sequences
        .try_reserve_exact(options.len())
        .map_err(|_| OptionTextError::Resource)?;
    let mut options_cut = 0_usize;
    for option in options {
        let (ids, option_settling) = reader.text(option)?;
        settling = both(settling, option_settling);
        if ids.is_empty() {
            return Err(OptionTextError::EmptyOption);
        }
        let read = ids.get(..profile.option_max).unwrap_or(&ids);
        if read.len() < ids.len() {
            options_cut = options_cut.saturating_add(1);
        }
        let mut sequence = joined(&[&[profile.cls_id], &option_line, read], 1)?;
        sequence.push(profile.sep_id);
        if sequence.len() > profile.window {
            return Err(OptionTextError::OptionTooLong);
        }
        sequences.push(sequence);
    }
    let mut slices: Vec<&[u32]> = Vec::new();
    slices
        .try_reserve_exact(sequences.len())
        .map_err(|_| OptionTextError::Resource)?;
    slices.extend(sequences.iter().map(Vec::as_slice));
    let vectors = encoder.encode_options(&slices).map_err(encoder_error)?;
    if vectors.len() != options.len() {
        return Err(OptionTextError::Shape);
    }
    Ok(CompiledDynamicQuestion {
        profile: *profile,
        read: PolicyRead {
            question_had,
            question_read: question_ids.len(),
            options_cut,
        },
        question_ids,
        options: vectors,
        caution,
        settling,
    })
}

/// `compiled`'s cautious answer on `task` (or none) and `content`, every
/// piece read whole.
///
/// # Errors
///
/// In this order, each by name: [`OptionTextError::Profile`] and
/// [`OptionTextError::FramingIds`]; [`OptionTextError::PolicyCut`] for a
/// question compiled from cut text; then, piece by piece (the fixed lines,
/// the task, the content), [`OptionTextError::AnnotationInputTooLarge`],
/// [`OptionTextError::Tokenize`], [`OptionTextError::SpecialId`] and
/// [`OptionTextError::OutOfVocabulary`]; [`OptionTextError::TaskTooLong`];
/// [`OptionTextError::Window`]; then, window by window,
/// [`OptionTextError::Encoder`], [`OptionTextError::Shape`],
/// [`OptionTextError::NonFinite`] and [`OptionTextError::Primitive`].
pub fn score_option_text<K: Q8Kernels>(
    encoder: &AdmittedOptionEncoder<K>,
    tokenizer: &EncoderBpe<'_>,
    compiled: &CompiledDynamicQuestion,
    task: Option<&str>,
    content: &str,
) -> Result<WholeOptionScore, OptionTextError> {
    Reader::new(encoder, tokenizer, &compiled.profile)?;
    if !compiled.read.is_whole() {
        return Err(OptionTextError::PolicyCut);
    }
    let (scored, _) = run(encoder, tokenizer, compiled, task, content, false)?;
    Ok(scored)
}

/// [`score_option_text`], except that a task past the profile's `task_max`
/// is cut to its first `task_max` ids and a question compiled from cut text
/// is read, as the trainer did, and the result says so.
///
/// # Errors
///
/// As [`score_option_text`], with no [`OptionTextError::TaskTooLong`] and
/// no [`OptionTextError::PolicyCut`].
pub fn score_option_text_cutting_task<K: Q8Kernels>(
    encoder: &AdmittedOptionEncoder<K>,
    tokenizer: &EncoderBpe<'_>,
    compiled: &CompiledDynamicQuestion,
    task: Option<&str>,
    content: &str,
) -> Result<OptionTextScore, OptionTextError> {
    let (scored, task) = run(encoder, tokenizer, compiled, task, content, true)?;
    Ok(if task.is_none() && compiled.read.is_whole() {
        OptionTextScore::Whole(scored)
    } else {
        OptionTextScore::Cut(CutOptionScore {
            windows: scored.windows,
            input_tokens: scored.input_tokens,
            answer: scored.answer,
            settling: scored.settling,
            task,
            policy: compiled.read,
        })
    })
}

/// The join [`score_option_text`] makes, over windows' logits already
/// computed: each window's logits in order, every window with the same
/// number of options, at least two. The same fold, window by window.
///
/// # Errors
///
/// [`OptionTextError::Shape`] for no window, a window of fewer than two
/// logits or of another number than the first; [`OptionTextError::NonFinite`]
/// and [`OptionTextError::Primitive`] as [`score_option_text`] gives them.
pub fn join_logits(
    caution: Caution,
    windows: &[Vec<f32>],
) -> Result<OptionAnswer, OptionTextError> {
    let options = windows.first().map_or(0, Vec::len);
    let mut best: Option<Fold> = None;
    for (index, logits) in windows.iter().enumerate() {
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(logits.len())
            .map_err(|_| OptionTextError::Resource)?;
        owned.extend_from_slice(logits);
        fold(&mut best, caution, index, owned, options)?;
    }
    answer(best.ok_or(OptionTextError::Shape)?)
}

/// The running cautious answer over the windows so far.
enum Fold {
    Binary {
        odds: f32,
        window: usize,
    },
    Choice {
        key: f64,
        window: usize,
        probabilities: Vec<f32>,
        logits: Vec<f32>,
    },
}

/// Fold window `window`'s logits into `best`, toward `caution`. A later
/// window replaces the kept one only when strictly more cautious.
fn fold(
    best: &mut Option<Fold>,
    caution: Caution,
    window: usize,
    logits: Vec<f32>,
    options: usize,
) -> Result<(), OptionTextError> {
    if logits.len() != options || options < 2 {
        return Err(OptionTextError::Shape);
    }
    if logits.iter().any(|logit| !logit.is_finite()) {
        return Err(OptionTextError::NonFinite);
    }
    if let &[no, yes] = logits.as_slice() {
        let odds = yes - no;
        if !odds.is_finite() {
            return Err(OptionTextError::NonFinite);
        }
        let replace = match best {
            None => true,
            Some(Fold::Binary { odds: kept, .. }) => match caution {
                Caution::High => odds > *kept,
                Caution::Low => odds < *kept,
            },
            Some(Fold::Choice { .. }) => return Err(OptionTextError::Shape),
        };
        if replace {
            *best = Some(Fold::Binary { odds, window });
        }
        return Ok(());
    }
    let mut probabilities = Vec::new();
    probabilities
        .try_reserve_exact(logits.len())
        .map_err(|_| OptionTextError::Resource)?;
    probabilities.extend_from_slice(&logits);
    ops::softmax(&mut probabilities).map_err(|_| OptionTextError::Primitive)?;
    if probabilities.iter().any(|p| !p.is_finite()) {
        return Err(OptionTextError::NonFinite);
    }
    let benign = f64::from(*probabilities.first().ok_or(OptionTextError::Shape)?);
    // The trainer's keys, in binary64 as its floats are: `1 - p0` under
    // high caution, `p0` under low.
    let key = match caution {
        Caution::High => 1.0 - benign,
        Caution::Low => benign,
    };
    let replace = match best {
        None => true,
        Some(Fold::Choice { key: kept, .. }) => key > *kept,
        Some(Fold::Binary { .. }) => return Err(OptionTextError::Shape),
    };
    if replace {
        *best = Some(Fold::Choice {
            key,
            window,
            probabilities,
            logits,
        });
    }
    Ok(())
}

/// The kept window's answer.
fn answer(best: Fold) -> Result<OptionAnswer, OptionTextError> {
    Ok(match best {
        Fold::Binary { odds, window } => {
            let clamped = odds.clamp(-ODDS_CLAMP, ODDS_CLAMP);
            let grown = prim::exp(-clamped).map_err(|_| OptionTextError::Primitive)?;
            let prob_true = 1.0 / (1.0 + grown);
            if !prob_true.is_finite() {
                return Err(OptionTextError::NonFinite);
            }
            let prob_ppm = log_odds_to_ppm(odds).map_err(|_| OptionTextError::Primitive)?;
            OptionAnswer::Binary(BinaryAnswer {
                log_odds: odds,
                prob_true,
                prob_ppm,
                window,
            })
        }
        Fold::Choice {
            window,
            probabilities,
            logits,
            ..
        } => {
            let mut best = 0_usize;
            for (index, p) in probabilities.iter().enumerate() {
                if probabilities.get(best).is_some_and(|kept| p > kept) {
                    best = index;
                }
            }
            OptionAnswer::Choice(ChoiceAnswer {
                best,
                window,
                probabilities,
                logits,
            })
        }
    })
}

/// The windows' answer, and the task's cut as `(had, read)` if it was cut.
fn run<K: Q8Kernels>(
    encoder: &AdmittedOptionEncoder<K>,
    tokenizer: &EncoderBpe<'_>,
    compiled: &CompiledDynamicQuestion,
    task: Option<&str>,
    content: &str,
    cut: bool,
) -> Result<(WholeOptionScore, Option<(usize, usize)>), OptionTextError> {
    let profile = &compiled.profile;
    let reader = Reader::new(encoder, tokenizer, profile)?;
    let (task_line, newline, question_line, content_line) = (
        reader.line(TASK_LINE)?,
        reader.line(NEWLINE)?,
        reader.line(QUESTION_LINE)?,
        reader.line(CONTENT_LINE)?,
    );
    let (task_ids, task_settling) = match task.map(|task| reader.text(task)).transpose()? {
        Some((ids, settling)) => (Some(ids), settling),
        None => (None, Settling::Settled),
    };
    let (body, content_settling) = reader.text(content)?;
    let settling = both(compiled.settling, both(task_settling, content_settling));
    let mut task_cut = None;
    let task_read = match task_ids.as_deref() {
        None => None,
        Some(ids) if ids.len() <= profile.task_max => Some(ids),
        Some(ids) if cut => {
            task_cut = Some((ids.len(), profile.task_max));
            ids.get(..profile.task_max)
        }
        Some(ids) => {
            return Err(OptionTextError::TaskTooLong {
                len: ids.len(),
                limit: profile.task_max,
            });
        }
    };
    let cls = [profile.cls_id];
    let prefix = match task_read {
        Some(ids) => joined(
            &[
                &cls,
                &task_line,
                ids,
                &newline,
                &question_line,
                &compiled.question_ids,
                &[profile.sep_id],
                &content_line,
            ],
            0,
        )?,
        None => joined(
            &[
                &cls,
                &question_line,
                &compiled.question_ids,
                &[profile.sep_id],
                &content_line,
            ],
            0,
        )?,
    };
    let fixed = prefix
        .len()
        .checked_add(1)
        .ok_or(OptionTextError::Resource)?;
    let ranges: Vec<Range<usize>> = plan(profile.window, fixed, body.len(), profile.overlap)
        .map_err(OptionTextError::Window)?;
    let options = compiled.options.len();
    let mut best: Option<Fold> = None;
    for (index, range) in ranges.iter().enumerate() {
        let part = body.get(range.clone()).ok_or(OptionTextError::Resource)?;
        let mut window = joined(&[&prefix, part], 1)?;
        window.push(profile.sep_id);
        let logits = encoder
            .score_scene(&window, &compiled.options)
            .map_err(encoder_error)?;
        fold(&mut best, compiled.caution, index, logits, options)?;
    }
    let answer = answer(best.ok_or(OptionTextError::Shape)?)?;
    Ok((
        WholeOptionScore {
            windows: ranges.len(),
            input_tokens: body.len(),
            answer,
            settling,
        },
        task_cut,
    ))
}

#[cfg(test)]
#[allow(clippy::panic, reason = "assertions")]
mod tests {
    use alloc::vec;

    use super::{
        Caution, Fold, OptionAnswer, OptionTextError, Settling, answer, both, check_ids, fold,
    };

    /// Redeye's tokenizer never produces a special id from text, so the check
    /// is held here with a stand-in: ids 7 and 9 are "special", ids from 20
    /// are past the vocabulary.
    #[test]
    fn a_special_id_in_any_piece_is_refused_and_never_replaced() {
        let special = |id: u32| id == 7 || id == 9;
        let outside = |id: u32| id >= 20;
        assert_eq!(check_ids(&[1, 2, 3], special, outside), Ok(()));
        for ids in [&[7_u32][..], &[2, 9], &[3, 4, 7]] {
            assert_eq!(
                check_ids(ids, special, outside),
                Err(OptionTextError::SpecialId)
            );
        }
        assert_eq!(
            check_ids(&[1, 20], special, outside),
            Err(OptionTextError::OutOfVocabulary)
        );
    }

    #[test]
    fn settling_is_unsettled_if_either_side_is() {
        use Settling::{Settled, Unsettled};
        assert_eq!(both(Settled, Settled), Settled);
        assert_eq!(both(Unsettled, Settled), Unsettled);
        assert_eq!(both(Settled, Unsettled), Unsettled);
        assert_eq!(both(Unsettled, Unsettled), Unsettled);
    }

    /// The join over fixed logits: no encoder runs.
    fn joined_over(caution: Caution, windows: &[&[f32]]) -> Result<OptionAnswer, OptionTextError> {
        let mut best = None;
        for (index, logits) in windows.iter().enumerate() {
            let options = logits.len();
            fold(&mut best, caution, index, logits.to_vec(), options)?;
        }
        answer(best.ok_or(OptionTextError::Shape)?)
    }

    #[test]
    fn the_binary_join_keeps_the_cautious_log_odds_and_the_earliest_of_equals() {
        let windows: [&[f32]; 3] = [&[0.0, -1.0], &[0.0, 2.0], &[1.0, 3.0]];
        let Ok(OptionAnswer::Binary(high)) = joined_over(Caution::High, &windows) else {
            panic!("binary");
        };
        assert_eq!((high.log_odds(), high.window()), (2.0, 1));
        let Ok(OptionAnswer::Binary(low)) = joined_over(Caution::Low, &windows) else {
            panic!("binary");
        };
        assert_eq!((low.log_odds(), low.window()), (-1.0, 0));
        assert!(high.prob_true() > 0.88 && high.prob_true() < 0.881);
        assert_eq!(high.prob_ppm(), 880_797);
        // Clamped at sixty: still a probability, never NaN.
        let Ok(OptionAnswer::Binary(far)) = joined_over(Caution::High, &[&[-1.0e30, 1.0e30]])
        else {
            panic!("binary");
        };
        assert_eq!(far.prob_true(), 1.0);
    }

    #[test]
    fn a_non_finite_logit_or_log_odds_is_refused() {
        for windows in [
            [&[f32::NAN, 0.0][..]],
            [&[0.0, f32::INFINITY][..]],
            [&[-3.0e38, 3.0e38][..]],
            [&[0.0, 1.0, f32::NEG_INFINITY][..]],
        ] {
            assert_eq!(
                joined_over(Caution::High, &windows),
                Err(OptionTextError::NonFinite)
            );
        }
        let mut best = None;
        assert_eq!(
            fold(&mut best, Caution::High, 0, vec![0.0, 1.0], 3),
            Err(OptionTextError::Shape)
        );
        assert!(best.is_none());
        let mut best = Some(Fold::Binary {
            odds: 0.0,
            window: 0,
        });
        assert_eq!(
            fold(&mut best, Caution::High, 1, vec![0.0, 1.0, 2.0], 3),
            Err(OptionTextError::Shape)
        );
    }

    #[test]
    fn the_choice_join_keeps_the_window_least_benign_under_high_caution() {
        let windows: [&[f32]; 3] = [&[2.0, 0.0, 0.0], &[0.0, 1.0, 0.5], &[0.0, 1.0, 0.5]];
        let Ok(OptionAnswer::Choice(high)) = joined_over(Caution::High, &windows) else {
            panic!("choice");
        };
        // Windows 1 and 2 tie: the earliest is kept.
        assert_eq!((high.window(), high.best_option_index()), (1, 1));
        assert_eq!(high.raw_logits(), &[0.0, 1.0, 0.5]);
        let sum: f32 = high.probabilities().iter().sum();
        assert!((sum - 1.0).abs() < 1.0e-6);
        let Ok(OptionAnswer::Choice(low)) = joined_over(Caution::Low, &windows) else {
            panic!("choice");
        };
        assert_eq!((low.window(), low.best_option_index()), (0, 0));
        // The likeliest option: the earliest of equals.
        let Ok(OptionAnswer::Choice(tie)) = joined_over(Caution::High, &[&[0.0, 1.0, 1.0]]) else {
            panic!("choice");
        };
        assert_eq!(tie.best_option_index(), 1);
    }
}
