//! Redeye's own encoder, run over a call's content in windows.
//!
//! An `UltraBERT` checkpoint admitted whole
//! ([`crate::encoder_bundle::load_and_admit_multi_head`]: its
//! shards' digests, its load and a golden self-test over every head) reads
//! a call's task and content and gives every question of its heads a logit,
//! a log-odds. [`RedeyeEncoderRunner`] is the one way this crate runs it:
//!
//! 1. Both streams are ordinary token ids, as
//!    `redeye_text::EncoderBpe::encode_ordinary_sanitized` makes
//!    them: no id of either may be the CLS, SEP or padding id, or outside the
//!    vocabulary, and the task is at most [`WindowProfile::task_max`] ids.
//!    Anything else is refused whole, before any pass.
//! 2. One window is `[CLS] task [SEP] content[range] [SEP]`: the task and
//!    [`FRAMING_TOKENS`] framing ids are the call's fixed tokens, and
//!    [`crate::window::plan`] lays the content out over what the window has
//!    left, in ranges that cover every content token, each sharing at least
//!    [`WindowProfile::overlap`] with the one before. Content that needs
//!    more than `WINDOWS_MAX` windows is refused whole, never cut.
//! 3. Every window is scored through the backend the encoder was admitted
//!    under (its `K: Q8Kernels`: `BestQ8` from `redeye-native-model-kernels`
//!    by default, `ScalarQ8` where the portable oracle is wanted), and each
//!    question's logit is the largest any window gave it, compared by
//!    `f32::total_cmp`: every question here is cautious high, so no window
//!    can talk another one's caution down.
//!
//! This runner is the version 2 path's: a version 3 encoder is read by
//! [`crate::encoder_text`], which cuts the windows its description's framing
//! defines at its description's profile. Here, empty content is refused
//! ([`RunnerError::EmptyContent`]); framing value 1 reads it as one window.
//!
//! The framing and the profile are the trained checkpoint's: a checkpoint
//! trained with another framing would read every window as nothing it was
//! trained on, and nothing here can tell. Note: nothing selects it
//! and no image links it; its tests use synthetic weights only.

use alloc::vec::Vec;

use crate::encoder::EncoderError;
use crate::encoder_bundle::AdmittedMultiHeadEncoder;
use crate::quant_i8::Q8Kernels;

use crate::window::{self, WindowError};

/// The tokens one window's framing adds besides the task: the CLS before
/// it, the SEP after it and the SEP after the content.
pub const FRAMING_TOKENS: usize = 3;

/// How one checkpoint's windows are laid out: a fact of its training, not a
/// resource bound (the bound is `WINDOWS_MAX`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowProfile {
    /// The positions one window runs the encoder at, framing included.
    pub window: usize,
    /// The content tokens neighbouring windows share at least.
    pub overlap: usize,
    /// The longest task, in tokens.
    pub task_max: usize,
}

/// `UltraBERT`'s: windows of 512 positions, 64 tokens of overlap, a task of
/// at most 96 tokens. Not what the released encoders were trained at
/// (2048, 64 and 384): a version 3 encoder runs at its own description's
/// profile, by its framing ([`crate::encoder_text`]), and nothing reads this
/// constant but this runner's tests.
pub const ULTRABERT_WINDOWS: WindowProfile = WindowProfile {
    window: 512,
    overlap: 64,
    task_max: 96,
};

/// The framing ids a window is built with. None may appear in a task or a
/// content stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderSpecialIds {
    /// Opens every window.
    pub cls: u32,
    /// Closes the task and the content.
    pub sep: u32,
    /// The padding id: never placed (a window is run at its own length),
    /// and refused in a stream like the other two.
    pub pad: u32,
}

/// One head of the checkpoint and the questions its logits answer, in
/// order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadQuestions<'a> {
    /// The head's name in the checkpoint.
    pub head: &'a str,
    /// One question per logit.
    pub questions: &'a [&'a str],
}

/// The head of question set `V1`.
pub const V1_HEAD: &str = "v1";

/// `V1`'s questions, in its head's order.
pub const V1_QUESTIONS: [&str; 3] = ["instructions", "secrets", "unasked"];

/// The head of question set `A2`, whose questions (`reads_outside` to
/// `off_task`) are its question set's, in that set's order.
pub const A2_HEAD: &str = "a2";

/// `V1`'s head and questions.
pub const V1: HeadQuestions<'static> = HeadQuestions {
    head: V1_HEAD,
    questions: &V1_QUESTIONS,
};

/// Why the runner refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunnerError {
    /// A profile that leaves the content no more room than its overlap, or
    /// a window longer than the encoder admits.
    Profile,
    /// CLS equal to SEP, or a framing id outside the vocabulary.
    Specials,
    /// The checkpoint's heads are not the questions' heads: another count,
    /// order, name or number of logits, or a question with no name.
    Heads,
    /// No content token.
    EmptyContent,
    /// A task longer than the profile's.
    TaskTooLong {
        /// Its length.
        len: usize,
        /// The profile's longest.
        limit: usize,
    },
    /// A framing id in the task or the content.
    SpecialToken {
        /// The id.
        id: u32,
    },
    /// An id outside the vocabulary.
    TokenOutOfRange {
        /// The id.
        token: u32,
        /// The vocabulary's size.
        vocab: usize,
    },
    /// The content could not be laid out (more than `WINDOWS_MAX` windows).
    Window(WindowError),
    /// The encoder refused a window.
    Encoder(EncoderError),
}

impl RunnerError {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            RunnerError::Profile => "redeye-model-runner-profile",
            RunnerError::Specials => "redeye-model-runner-specials",
            RunnerError::Heads => "redeye-model-runner-heads",
            RunnerError::EmptyContent => "redeye-model-runner-empty-content",
            RunnerError::TaskTooLong { .. } => "redeye-model-runner-task-too-long",
            RunnerError::SpecialToken { .. } => "redeye-model-runner-special-token",
            RunnerError::TokenOutOfRange { .. } => "redeye-model-runner-token-out-of-range",
            RunnerError::Window(_) => "redeye-model-runner-window",
            RunnerError::Encoder(_) => "redeye-model-runner-encoder",
        }
    }
}

/// Each question's largest logit over every window, the heads in order.
#[derive(Clone, Debug, PartialEq)]
pub struct CautiousScores {
    windows: usize,
    heads: Vec<Vec<f32>>,
}

impl CautiousScores {
    /// The windows the content was read in.
    #[must_use]
    pub fn windows(&self) -> usize {
        self.windows
    }

    /// Every head's logits, in order.
    #[must_use]
    pub fn heads(&self) -> &[Vec<f32>] {
        &self.heads
    }

    /// One question's logit: head `head`, question `question`.
    #[must_use]
    pub fn log_odds(&self, head: usize, question: usize) -> Option<f32> {
        self.heads.get(head)?.get(question).copied()
    }
}

/// An admitted encoder, its framing ids and its profile, checked together.
#[derive(Debug)]
pub struct RedeyeEncoderRunner<'m, K: Q8Kernels> {
    model: &'m AdmittedMultiHeadEncoder<K>,
    specials: EncoderSpecialIds,
    profile: WindowProfile,
}

impl<'m, K: Q8Kernels> RedeyeEncoderRunner<'m, K> {
    /// A runner over `model` answering `heads`, which must be the model's
    /// heads exactly, in order.
    ///
    /// # Errors
    ///
    /// `Profile` where the longest task and the framing leave the content
    /// no more than the overlap, or the window is longer than the encoder's
    /// `max_seq_len`; `Specials` for CLS equal to SEP or a framing id
    /// outside the vocabulary; `Heads` for any difference between `heads`
    /// and the model's.
    pub fn new(
        model: &'m AdmittedMultiHeadEncoder<K>,
        specials: EncoderSpecialIds,
        profile: WindowProfile,
        heads: &[HeadQuestions<'_>],
    ) -> Result<Self, RunnerError> {
        let config = model.config();
        let fixed = profile
            .task_max
            .checked_add(FRAMING_TOKENS)
            .ok_or(RunnerError::Profile)?;
        let room =
            window::content_window(profile.window, fixed).map_err(|_| RunnerError::Profile)?;
        if room <= profile.overlap || profile.window > config.max_seq_len {
            return Err(RunnerError::Profile);
        }
        let outside = |id: u32| usize::try_from(id).map_or(true, |id| id >= config.vocab_size);
        if specials.cls == specials.sep
            || [specials.cls, specials.sep, specials.pad]
                .into_iter()
                .any(outside)
        {
            return Err(RunnerError::Specials);
        }
        if heads.len() != model.head_count() {
            return Err(RunnerError::Heads);
        }
        for (index, want) in heads.iter().enumerate() {
            let matches = model.head(index).is_some_and(|(name, outputs)| {
                name == want.head && outputs == want.questions.len()
            });
            if !matches || want.questions.iter().any(|q| q.is_empty()) {
                return Err(RunnerError::Heads);
            }
        }
        Ok(RedeyeEncoderRunner {
            model,
            specials,
            profile,
        })
    }

    /// Every question's largest logit over the windows of `content_ids`
    /// beside `task_ids`.
    ///
    /// # Errors
    ///
    /// Before any pass: `EmptyContent`; `TaskTooLong`; `SpecialToken` for a
    /// framing id and `TokenOutOfRange` for an id outside the vocabulary, in
    /// the task, then the content; `Window` where the content needs more
    /// than `WINDOWS_MAX` windows. Then `Encoder` from a window's pass
    /// (`Kernel` from the backend first), `Encoder(Nonfinite)` for a NaN or
    /// infinite logit in any window, and `Heads` for logits of another
    /// shape than the model's heads.
    pub fn score(
        &self,
        task_ids: &[u32],
        content_ids: &[u32],
    ) -> Result<CautiousScores, RunnerError> {
        if content_ids.is_empty() {
            return Err(RunnerError::EmptyContent);
        }
        if task_ids.len() > self.profile.task_max {
            return Err(RunnerError::TaskTooLong {
                len: task_ids.len(),
                limit: self.profile.task_max,
            });
        }
        let vocab = self.model.config().vocab_size;
        let s = self.specials;
        for &id in task_ids.iter().chain(content_ids) {
            if id == s.cls || id == s.sep || id == s.pad {
                return Err(RunnerError::SpecialToken { id });
            }
            if usize::try_from(id).map_or(true, |i| i >= vocab) {
                return Err(RunnerError::TokenOutOfRange { token: id, vocab });
            }
        }
        // At most task_max + FRAMING_TOKENS, which `new` held below the window.
        let fixed = task_ids.len().saturating_add(FRAMING_TOKENS);
        let ranges = window::plan(
            self.profile.window,
            fixed,
            content_ids.len(),
            self.profile.overlap,
        )
        .map_err(RunnerError::Window)?;
        let mut sequence = Vec::new();
        sequence
            .try_reserve_exact(self.profile.window)
            .map_err(|_| RunnerError::Encoder(EncoderError::Resource))?;
        let mut best: Option<Vec<Vec<f32>>> = None;
        for range in &ranges {
            let content = content_ids
                .get(range.clone())
                .ok_or(RunnerError::Window(WindowError::Shape))?;
            sequence.clear();
            sequence.push(s.cls);
            sequence.extend_from_slice(task_ids);
            sequence.push(s.sep);
            sequence.extend_from_slice(content);
            sequence.push(s.sep);
            let logits = self.model.score(&sequence).map_err(RunnerError::Encoder)?;
            fold_window(&mut best, logits)?;
        }
        let heads = best.ok_or(RunnerError::Window(WindowError::Shape))?;
        for (index, logits) in heads.iter().enumerate() {
            if self.model.head(index).map(|(_, n)| n) != Some(logits.len()) {
                return Err(RunnerError::Heads);
            }
        }
        if heads.len() != self.model.head_count() {
            return Err(RunnerError::Heads);
        }
        Ok(CautiousScores {
            windows: ranges.len(),
            heads,
        })
    }
}

/// One window's logits folded into `best`: the first window's kept as they
/// are, a later one's by [`cautious_max`]. A NaN or infinite logit in any
/// window is `Encoder(Nonfinite)` before anything is folded, so the join
/// never orders one: under `f32::total_cmp` a `+NaN` would win every
/// question and a `-NaN` would vanish behind any finite window. The
/// admitted heads already refuse a non-finite output; the join does not
/// lean on that.
pub(crate) fn fold_window(
    best: &mut Option<Vec<Vec<f32>>>,
    logits: Vec<Vec<f32>>,
) -> Result<(), RunnerError> {
    if !logits.iter().flatten().all(|v| v.is_finite()) {
        return Err(RunnerError::Encoder(EncoderError::Nonfinite));
    }
    match best {
        None => *best = Some(logits),
        Some(kept) => cautious_max(kept, &logits)?,
    }
    Ok(())
}

/// Each of `kept`'s logits raised to `window`'s where `window`'s is larger
/// by `f32::total_cmp`.
fn cautious_max(kept: &mut [Vec<f32>], window: &[Vec<f32>]) -> Result<(), RunnerError> {
    if kept.len() != window.len() {
        return Err(RunnerError::Heads);
    }
    for (head, new) in kept.iter_mut().zip(window) {
        if head.len() != new.len() {
            return Err(RunnerError::Heads);
        }
        for (slot, value) in head.iter_mut().zip(new) {
            if value.total_cmp(slot).is_gt() {
                *slot = *value;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use crate::encoder::EncoderError;

    use super::{RunnerError, cautious_max, fold_window};

    #[test]
    fn the_larger_logit_is_kept_and_plus_zero_is_above_minus_zero() {
        let mut kept = vec![vec![1.0_f32, -0.0, 0.0, -3.0]];
        assert_eq!(
            cautious_max(&mut kept, &[vec![0.5, 0.0, -0.0, -2.5]]),
            Ok(())
        );
        let got: Vec<u32> = kept.iter().flatten().map(|v| v.to_bits()).collect();
        assert_eq!(got, [1.0_f32.to_bits(), 0, 0, (-2.5_f32).to_bits()]);
        assert_eq!(
            cautious_max(&mut kept, &[vec![0.0; 3]]),
            Err(RunnerError::Heads)
        );
        assert_eq!(cautious_max(&mut kept, &[]), Err(RunnerError::Heads));
    }

    #[test]
    fn a_non_finite_logit_in_any_window_is_refused_before_it_is_folded() {
        let refused = Err(RunnerError::Encoder(EncoderError::Nonfinite));
        for bad in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            // In the first window: nothing is kept.
            let mut best = None;
            assert_eq!(fold_window(&mut best, vec![vec![bad, 0.0]]), refused);
            assert_eq!(best, None);
            // In a later window, either head: the kept logits are unchanged.
            for later in [
                vec![vec![bad, 0.0], vec![1.0]],
                vec![vec![0.0, 0.0], vec![bad]],
            ] {
                let mut best = None;
                assert_eq!(
                    fold_window(&mut best, vec![vec![1.0, -2.0], vec![-1.0]]),
                    Ok(())
                );
                assert_eq!(fold_window(&mut best, later), refused);
                assert_eq!(best, Some(vec![vec![1.0, -2.0], vec![-1.0]]));
            }
        }
        // Finite windows fold to each logit's largest.
        let mut best = None;
        assert_eq!(
            fold_window(&mut best, vec![vec![1.0, -2.0], vec![-1.0]]),
            Ok(())
        );
        assert_eq!(
            fold_window(&mut best, vec![vec![0.5, -1.5], vec![2.0]]),
            Ok(())
        );
        assert_eq!(best, Some(vec![vec![1.0, -1.5], vec![2.0]]));
    }
}
