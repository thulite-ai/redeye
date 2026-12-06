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
//! Note: nothing selects it, and nothing calls it outside tests.

use alloc::vec::Vec;

use crate::encoder::EncoderError;
use crate::quant_i8::Q8Kernels;
use redeye_core::hash::digest;
pub use redeye_text::Settling;
use redeye_text::{EncoderBpe, Refusal};

use crate::encoder_annotate::CardBoundEncoder;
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
    let outside = |id: u32| !usize::try_from(id).is_ok_and(|id| id < vocab);
    let (Some(cls), Some(sep)) = (tokenizer.cls_id(), tokenizer.sep_id()) else {
        return Err(TextError::FramingIds);
    };
    if cls == sep || outside(cls) || outside(sep) {
        return Err(TextError::FramingIds);
    }
    // The one framing this build cuts; another is a new variant, and so a
    // compile error here before it is a wrong window.
    let Framing::TaskLineContentLineShortLast = trained.framing;
    let fixed = |line: &str| tokenizer.encode_ordinary(line).map_err(tokenize_error);
    let text = |piece: &str| match trained.prepass {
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
    };
    let (task_line, newline, content_line) =
        (fixed(TASK_LINE)?, fixed(NEWLINE)?, fixed(CONTENT_LINE)?);
    let (task_ids, task_settling) = match task.map(text).transpose()? {
        Some((ids, settling)) => (Some(ids), settling),
        None => (None, Settling::Settled),
    };
    let (body, content_settling) = text(content)?;
    let settling = match (task_settling, content_settling) {
        (Settling::Settled, Settling::Settled) => Settling::Settled,
        _ => Settling::Unsettled,
    };
    let pieces = [
        task_line.as_slice(),
        newline.as_slice(),
        content_line.as_slice(),
        task_ids.as_deref().unwrap_or_default(),
        body.as_slice(),
    ];
    check_ids(&pieces, |id| tokenizer.is_special(id), outside)?;
    let framed = framing::frame(
        trained.profile,
        cls,
        sep,
        LineIds {
            task_line: &task_line,
            newline: &newline,
            content_line: &content_line,
        },
        task_ids.as_deref(),
        body.len(),
        mode,
    )
    .map_err(TextError::Framing)?;
    let mut best: Option<Vec<Vec<f32>>> = None;
    for index in 0..framed.ranges().len() {
        let window = framed
            .window(&body, sep, index)
            .ok_or(TextError::Encoder(EncoderError::Resource))?;
        let logits = encoder.score(&window).map_err(|error| match error {
            EncoderError::TokenOutOfRange { .. } => TextError::OutOfVocabulary,
            other => TextError::Encoder(other),
        })?;
        fold_window(&mut best, logits).map_err(|error| match error {
            RunnerError::Encoder(error) => TextError::Encoder(error),
            _ => TextError::Shape,
        })?;
    }
    let heads = best.ok_or(TextError::Shape)?;
    if heads.len() != encoder.head_count()
        || heads
            .iter()
            .enumerate()
            .any(|(index, logits)| encoder.head(index).map(|(_, n)| n) != Some(logits.len()))
    {
        return Err(TextError::Shape);
    }
    Ok((
        WholeScores {
            windows: framed.ranges().len(),
            heads,
            settling,
        },
        framed.task(),
    ))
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
}
