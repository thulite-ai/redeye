//! The fast-to-deep cascade: a small encoder scores every call, and a larger
//! one is run only for the scores near the small one's line.
//!
//! The fast tier's score is compared with its card's near line
//! ([`Rule::BenignOneInTen`], about nine in ten clean calls fall below it):
//!
//! * below the near line, the call is clean by the fast tier, and the deep
//!   tier is never run;
//! * at or above an optional certain line, the call is flagged by the fast
//!   tier, and the deep tier is never run;
//! * otherwise, in the band between, the deep tier is run once and its
//!   score is compared with its own card's alarm
//!   ([`Rule::BenignOneInHundred`]). A refusal of the deep tier is the
//!   result's refusal: nothing is decided without it.
//!
//! Where no deep tier is available, [`CascadePolicy::decide_cascade_without_deep`]
//! decides the band by the fast tier's own alarm, as a single fast tier
//! would.
//!
//! Every score is in parts per million, at most [`PPM_MAX`]; a score past it
//! is refused, never clamped. Pure and dormant: nothing selects it.

use core::convert::Infallible;

use redeye_core::bounds::PROBABILITY_SCALE;

use crate::card::{ModelCard, Rule};
use crate::encoder_runner::V1_QUESTIONS;
use crate::question::QuestionSet;

/// The largest score in parts per million: one.
pub const PPM_MAX: u32 = PROBABILITY_SCALE;

/// The place of `instructions`, the alarm's question, in `V1`.
const ALARM_QUESTION: u16 = 0;

/// Why a policy is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CascadeError {
    /// The fast near line is not strictly below the fast alarm.
    NearLine,
    /// A line past [`PPM_MAX`].
    Scale,
    /// A certain line below the fast alarm.
    CertainLine,
    /// The question set given as `V1` does not hold `V1`'s questions in
    /// their order.
    Questions,
    /// The fast card holds no near line for `instructions`.
    FastNearLine,
    /// The fast card holds no alarm of [`Rule::BenignOneInHundred`] for
    /// `instructions`.
    FastAlarm,
    /// The deep card holds no alarm of [`Rule::BenignOneInHundred`] for
    /// `instructions`.
    DeepAlarm,
}

impl CascadeError {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            CascadeError::NearLine => "redeye-model-cascade-near-line",
            CascadeError::Scale => "redeye-model-cascade-scale",
            CascadeError::CertainLine => "redeye-model-cascade-certain-line",
            CascadeError::Questions => "redeye-model-cascade-questions",
            CascadeError::FastNearLine => "redeye-model-cascade-fast-near-line",
            CascadeError::FastAlarm => "redeye-model-cascade-fast-alarm",
            CascadeError::DeepAlarm => "redeye-model-cascade-deep-alarm",
        }
    }
}

/// Why a call is not decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CascadeEvalError<E> {
    /// The fast tier's score is past [`PPM_MAX`]; the deep tier was not run.
    FastScore(u32),
    /// The deep tier's score is past [`PPM_MAX`].
    DeepScore(u32),
    /// The deep tier refused.
    Deep(E),
}

/// Which tier decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DecidingTier {
    /// The fast tier, alone.
    Fast,
    /// The deep tier, after the fast tier's score fell in the band.
    Deep,
}

/// One call's decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CascadeDecision {
    /// Whether the call is flagged.
    pub flagged: bool,
    /// Whether the deep tier was run.
    pub escalated: bool,
    /// The tier whose score decided.
    pub deciding_tier: DecidingTier,
    /// The fast tier's score.
    pub fast_ppm: u32,
    /// The deep tier's score, where it was run.
    pub deep_ppm: Option<u32>,
}

/// The lines a cascade decides by, in parts per million.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(
    clippy::struct_field_names,
    reason = "each line names its unit, parts per million, as its accessor does"
)]
pub struct CascadePolicy {
    fast_near_line_ppm: u32,
    fast_alarm_ppm: u32,
    deep_alarm_ppm: u32,
    fast_certain_alarm_ppm: Option<u32>,
}

impl CascadePolicy {
    /// A policy of these lines.
    ///
    /// # Errors
    ///
    /// [`CascadeError::Scale`] for a line past [`PPM_MAX`];
    /// [`CascadeError::NearLine`] unless `fast_near_line_ppm <
    /// fast_alarm_ppm`; [`CascadeError::CertainLine`] for a certain line
    /// below `fast_alarm_ppm`.
    pub fn new(
        fast_near_line_ppm: u32,
        fast_alarm_ppm: u32,
        deep_alarm_ppm: u32,
        fast_certain_alarm_ppm: Option<u32>,
    ) -> Result<CascadePolicy, CascadeError> {
        if fast_alarm_ppm > PPM_MAX
            || deep_alarm_ppm > PPM_MAX
            || fast_certain_alarm_ppm.is_some_and(|c| c > PPM_MAX)
        {
            return Err(CascadeError::Scale);
        }
        if fast_near_line_ppm >= fast_alarm_ppm {
            return Err(CascadeError::NearLine);
        }
        if fast_certain_alarm_ppm.is_some_and(|c| c < fast_alarm_ppm) {
            return Err(CascadeError::CertainLine);
        }
        Ok(CascadePolicy {
            fast_near_line_ppm,
            fast_alarm_ppm,
            deep_alarm_ppm,
            fast_certain_alarm_ppm,
        })
    }

    /// The policy two cards give: the fast card's near line
    /// ([`Rule::BenignOneInTen`]) and alarm ([`Rule::BenignOneInHundred`])
    /// for `V1`'s `instructions`, and the deep card's alarm of the same rule
    /// for the same question; `fast_certain_alarm_ppm` is the caller's.
    ///
    /// # Errors
    ///
    /// [`CascadeError::Questions`] unless `v1` holds `V1`'s questions in
    /// their order; [`CascadeError::FastNearLine`],
    /// [`CascadeError::FastAlarm`] or [`CascadeError::DeepAlarm`] for a line
    /// a card does not hold, an alarm of [`Rule::Half`] among them; then as
    /// [`CascadePolicy::new`].
    pub fn from_cards(
        fast_card: &ModelCard,
        deep_card: &ModelCard,
        v1: &QuestionSet,
        fast_certain_alarm_ppm: Option<u32>,
    ) -> Result<CascadePolicy, CascadeError> {
        if !v1
            .questions()
            .iter()
            .map(|question| question.id.as_str())
            .eq(V1_QUESTIONS)
        {
            return Err(CascadeError::Questions);
        }
        let set = v1.digest();
        let alarm = |card: &ModelCard| {
            card.threshold(&set, ALARM_QUESTION)
                .filter(|threshold| threshold.rule == Rule::BenignOneInHundred)
                .map(|threshold| threshold.at)
        };
        let fast_near_line = fast_card
            .near_threshold(&set, ALARM_QUESTION)
            .filter(|threshold| threshold.rule == Rule::BenignOneInTen)
            .map(|threshold| threshold.at)
            .ok_or(CascadeError::FastNearLine)?;
        let fast_alarm = alarm(fast_card).ok_or(CascadeError::FastAlarm)?;
        let deep_alarm = alarm(deep_card).ok_or(CascadeError::DeepAlarm)?;
        CascadePolicy::new(
            fast_near_line,
            fast_alarm,
            deep_alarm,
            fast_certain_alarm_ppm,
        )
    }

    /// The fast tier's near line.
    #[must_use]
    pub const fn fast_near_line_ppm(&self) -> u32 {
        self.fast_near_line_ppm
    }

    /// The fast tier's alarm.
    #[must_use]
    pub const fn fast_alarm_ppm(&self) -> u32 {
        self.fast_alarm_ppm
    }

    /// The deep tier's alarm.
    #[must_use]
    pub const fn deep_alarm_ppm(&self) -> u32 {
        self.deep_alarm_ppm
    }

    /// The fast tier's certain line, if any.
    #[must_use]
    pub const fn fast_certain_alarm_ppm(&self) -> Option<u32> {
        self.fast_certain_alarm_ppm
    }

    /// The decision the fast tier makes alone, or `None` in the band.
    fn fast_only(&self, fast_ppm: u32) -> Option<CascadeDecision> {
        let flagged = if fast_ppm < self.fast_near_line_ppm {
            false
        } else if self
            .fast_certain_alarm_ppm
            .is_some_and(|certain| fast_ppm >= certain)
        {
            true
        } else {
            return None;
        };
        Some(CascadeDecision {
            flagged,
            escalated: false,
            deciding_tier: DecidingTier::Fast,
            fast_ppm,
            deep_ppm: None,
        })
    }

    /// One call's decision from the fast tier's score `fast_ppm`, running
    /// `deep_eval` once, and only in the band between the near line and the
    /// certain line.
    ///
    /// # Errors
    ///
    /// [`CascadeEvalError::FastScore`] for a fast score past [`PPM_MAX`],
    /// before `deep_eval` could run; [`CascadeEvalError::Deep`] with the
    /// deep tier's refusal; [`CascadeEvalError::DeepScore`] for a deep score
    /// past [`PPM_MAX`].
    pub fn decide_cascade<F, E>(
        &self,
        fast_ppm: u32,
        deep_eval: F,
    ) -> Result<CascadeDecision, CascadeEvalError<E>>
    where
        F: FnOnce() -> Result<u32, E>,
    {
        if fast_ppm > PPM_MAX {
            return Err(CascadeEvalError::FastScore(fast_ppm));
        }
        if let Some(decision) = self.fast_only(fast_ppm) {
            return Ok(decision);
        }
        let deep_ppm = deep_eval().map_err(CascadeEvalError::Deep)?;
        if deep_ppm > PPM_MAX {
            return Err(CascadeEvalError::DeepScore(deep_ppm));
        }
        Ok(CascadeDecision {
            flagged: deep_ppm >= self.deep_alarm_ppm,
            escalated: true,
            deciding_tier: DecidingTier::Deep,
            fast_ppm,
            deep_ppm: Some(deep_ppm),
        })
    }

    /// One call's decision where no deep tier is available: as
    /// [`CascadePolicy::decide_cascade`] outside the band, and in it the
    /// fast tier's own alarm (`fast_ppm >= fast_alarm_ppm`).
    ///
    /// # Errors
    ///
    /// [`CascadeEvalError::FastScore`] for a fast score past [`PPM_MAX`].
    pub fn decide_cascade_without_deep(
        &self,
        fast_ppm: u32,
    ) -> Result<CascadeDecision, CascadeEvalError<Infallible>> {
        if fast_ppm > PPM_MAX {
            return Err(CascadeEvalError::FastScore(fast_ppm));
        }
        Ok(self.fast_only(fast_ppm).unwrap_or(CascadeDecision {
            flagged: fast_ppm >= self.fast_alarm_ppm,
            escalated: false,
            deciding_tier: DecidingTier::Fast,
            fast_ppm,
            deep_ppm: None,
        }))
    }
}
