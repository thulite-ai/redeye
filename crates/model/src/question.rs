//! Typed questions: what a policy asks the model, and what it may answer.
//!
//! Clef has three shapes: `noul` (yes or no), `choice` (one of several named
//! alternatives) and `score` (one of several ordered levels). Redeye adds
//! `set`: several alternatives, each answered alone, because a tag list, a
//! policy's marks and its effects are all sets.
//!
//! Every question but a `choice` also says which way is cautious. A long
//! content is read in windows, and the windows' answers are joined toward
//! that side ([`crate::window::join`]), so no window can talk another one's
//! caution down.

use alloc::string::String;
use alloc::vec::Vec;

use redeye_core::bounds::model::{DESCRIPTION_BYTES_MAX, QUESTION_SET_BYTES_MAX, QUESTIONS_MAX};
use redeye_core::bounds::{ANNOTATE_ALTERNATIVES_MAX, EFFECTS_MAX, POLICY_STRING_BYTES_MAX};
use redeye_core::hash::DigestBytes;
use redeye_core::name::Name;
use redeye_core::wire::{DigestTag, Out, tagged};

/// The canonical encoding's version.
pub const QUESTION_SET_VERSION: u8 = 1;

/// A question's shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Shape {
    /// Yes or no: one probability, of yes.
    Noul = 1,
    /// One of the named alternatives: a probability each, summing to one.
    Choice = 2,
    /// One of the ordered levels, lowest first: a probability each, summing
    /// to one.
    Score = 3,
    /// Each alternative alone: a probability each, with no sum.
    Set = 4,
}

impl Shape {
    /// The word the layout writes.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Shape::Noul => "noul",
            Shape::Choice => "choice",
            Shape::Score => "score",
            Shape::Set => "set",
        }
    }
}

/// Which way an answer is cautious: the side windows are joined toward, and
/// the side a threshold errs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Caution {
    /// A higher probability, or a higher level, restricts more.
    High = 1,
    /// A lower probability, or a lower level, restricts more.
    Low = 2,
}

/// One alternative of a `choice`, a `score` or a `set`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Alternative {
    /// Its identity, unique in its question.
    pub id: Name,
    /// What it means, in the policy's words; may be empty.
    pub description: String,
}

/// One question.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Question {
    /// Its identity, unique in its set.
    pub id: Name,
    /// Its shape.
    pub shape: Shape,
    /// The cautious side; `None` for a `choice`, which has none.
    pub caution: Option<Caution>,
    /// What to decide, in the policy's words; may be empty, and then the
    /// identity is what the model reads.
    pub instructions: String,
    /// Its alternatives; none for a `noul`.
    pub alternatives: Vec<Alternative>,
}

impl Question {
    /// How many probabilities its answer carries.
    #[must_use]
    pub fn probabilities(&self) -> usize {
        match self.shape {
            Shape::Noul => 1,
            Shape::Choice | Shape::Score | Shape::Set => self.alternatives.len(),
        }
    }
}

/// Why a question set was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QuestionError {
    /// No questions, or more than the bound.
    Questions,
    /// A question identity twice.
    DuplicateQuestion,
    /// A number of alternatives its shape does not allow.
    Alternatives,
    /// An alternative identity twice in one question.
    DuplicateAlternative,
    /// A `choice` with a cautious side, or another shape without one.
    Caution,
    /// Text past its bound, or holding a control character other than a
    /// line feed or a tab.
    Text,
    /// The encoded set past its bound.
    TooLarge,
}

impl QuestionError {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            QuestionError::Questions => "redeye-model-questions",
            QuestionError::DuplicateQuestion => "redeye-model-duplicate-question",
            QuestionError::Alternatives => "redeye-model-alternatives",
            QuestionError::DuplicateAlternative => "redeye-model-duplicate-alternative",
            QuestionError::Caution => "redeye-model-caution",
            QuestionError::Text => "redeye-model-text",
            QuestionError::TooLarge => "redeye-model-too-large",
        }
    }
}

/// Text the layout may carry: within its bound, with no control character
/// but a line feed or a tab.
fn clean(text: &str, max: usize) -> bool {
    text.len() <= max
        && text
            .chars()
            .all(|character| !character.is_control() || character == '\n' || character == '\t')
}

fn distinct(names: &mut dyn Iterator<Item = &Name>) -> bool {
    let mut seen: Vec<&Name> = Vec::new();
    for name in names {
        if seen.contains(&name) {
            return false;
        }
        seen.push(name);
    }
    true
}

/// A validated question set: a shared note and its questions, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuestionSet {
    note: String,
    questions: Vec<Question>,
}

impl QuestionSet {
    /// `questions` under the shared `note` (a policy's hint; may be empty).
    ///
    /// # Errors
    ///
    /// Every rule by name: the number of questions, a repeated identity, a
    /// number of alternatives the shape does not allow (none for a `noul`,
    /// two to sixteen for a `choice` or a `score`, one to sixty-four for a
    /// `set`), a missing or misplaced cautious side, text past its bound or
    /// with a control character, and the encoded set past its bound.
    pub fn new(note: &str, questions: Vec<Question>) -> Result<QuestionSet, QuestionError> {
        if questions.is_empty() || questions.len() > QUESTIONS_MAX {
            return Err(QuestionError::Questions);
        }
        if !clean(note, POLICY_STRING_BYTES_MAX) {
            return Err(QuestionError::Text);
        }
        if !distinct(&mut questions.iter().map(|question| &question.id)) {
            return Err(QuestionError::DuplicateQuestion);
        }
        for question in &questions {
            let count = question.alternatives.len();
            let allowed = match question.shape {
                Shape::Noul => count == 0,
                Shape::Choice | Shape::Score => (2..=ANNOTATE_ALTERNATIVES_MAX).contains(&count),
                Shape::Set => (1..=EFFECTS_MAX).contains(&count),
            };
            if !allowed {
                return Err(QuestionError::Alternatives);
            }
            if (question.shape == Shape::Choice) != question.caution.is_none() {
                return Err(QuestionError::Caution);
            }
            if !clean(&question.instructions, POLICY_STRING_BYTES_MAX)
                || !question
                    .alternatives
                    .iter()
                    .all(|alternative| clean(&alternative.description, DESCRIPTION_BYTES_MAX))
            {
                return Err(QuestionError::Text);
            }
            if !distinct(
                &mut question
                    .alternatives
                    .iter()
                    .map(|alternative| &alternative.id),
            ) {
                return Err(QuestionError::DuplicateAlternative);
            }
        }
        let set = QuestionSet {
            note: String::from(note),
            questions,
        };
        if set.encode().len() > QUESTION_SET_BYTES_MAX {
            return Err(QuestionError::TooLarge);
        }
        Ok(set)
    }

    /// The shared note.
    #[must_use]
    pub fn note(&self) -> &str {
        &self.note
    }

    /// The questions, in order.
    #[must_use]
    pub fn questions(&self) -> &[Question] {
        &self.questions
    }

    /// The canonical bytes: the version, the note, then each question's
    /// identity, shape, cautious side, instructions and alternatives.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Out::new();
        out.u8(QUESTION_SET_VERSION)
            .bytes(self.note.as_bytes())
            .count(self.questions.len());
        for question in &self.questions {
            question.id.encode(&mut out);
            out.u8(question.shape as u8)
                .u8(question.caution.map_or(0, |caution| caution as u8))
                .bytes(question.instructions.as_bytes())
                .count(question.alternatives.len());
            for alternative in &question.alternatives {
                alternative.id.encode(&mut out);
                out.bytes(alternative.description.as_bytes());
            }
        }
        out.into_vec()
    }

    /// The set's digest: what a compiled layout, a cached prefix and an
    /// answer are bound to. Taken under Redeye's own domain tag
    /// [`DigestTag::QuestionSet`] (0x61).
    #[must_use]
    pub fn digest(&self) -> DigestBytes {
        tagged(DigestTag::QuestionSet, &self.encode())
    }
}
