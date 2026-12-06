//! The `OpenAPPA` profile: an annotator's questions, and its answers as an
//! annotation.
//!
//! An `OpenAPPA` policy hands some tools to an annotator instead of static
//! rules. The annotator may name only what the policy permits it: trust
//! ranks, audience entries, attention marks and effects. This module turns
//! those permits and the policy's hint into a question set, and turns the
//! model's probabilities back into the [`Annotation`] the evaluator reads.
//!
//! The mapping can only restrict, as the evaluator's own rules do: a delta
//! narrows, a mark asks a person, a requirement can only deny more. The
//! thresholds are the policy's, never the model's. A probability too near
//! its threshold makes the whole answer unsure, never a guess.
//!
//! One answer adds where every other restricts: the effects a call emits. An
//! effect recorded can satisfy a later requirement as well as trip one. The
//! unsure band does not guard it. The band refuses only values near `add`, a
//! confident wrong answer still emits, and `unsure = 0` turns the band off.
//! Emits join by their largest value, so one window of 64 can decide an
//! emitted effect: the same exposure as one window over the same text. What
//! limits it is policy. An annotator must never be permitted an effect that
//! some contract's `effects_contains` looks for. That rule is checked where a
//! policy is made: `redeye_redeye`'s
//! importer refuses such a policy (`annotator-unlocks`), its IR codec neither
//! writes nor reads one, and [`Profile::new`] refuses one built by hand. The
//! evaluator itself does not check a hand-built IR.
//!
//! This is security logic. It has had two independent reads. The first is
//! read-redeye-model-1 at `b4fbbc20e2`: land with fixes. Its F1 (the join
//! took a `score` window that was no distribution) and F2 (the paragraph
//! above) are fixed after that head, and spec's claim limit says what else
//! is. The second, of those fixes at `42c1487206`, is
//! read-redeye-model-2: LAND WITH FIXES (wording), Thu 12 Nov 2026. A third,
//! read-redeye-model-3 at `9089410cfd`, read [`Profile::new`]'s refusal and
//! the rule it asks: LAND WITH FIXES (words), the same day. spec's claim
//! limit says what that rule does not cover.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use redeye_core::bounds::{
    LIST_ENTRIES_MAX, NAME_BYTES_MAX, NORMALIZATION_TOLERANCE, PROBABILITY_SCALE,
};
use redeye_core::eval::Annotation;
use redeye_core::flow::{Audience, AudienceEntry, Rank};
use redeye_core::hash::DigestBytes;
use redeye_core::ir::{Delta, Permits, PolicyIr};
use redeye_core::name::Name;

use crate::question::{Alternative, Caution, Question, QuestionError, QuestionSet, Shape};

/// What one question fills in the annotation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Field {
    /// The result's trust.
    ResultTrust,
    /// The trust of what the call forwards.
    ForwardTrust,
    /// The result's audience.
    ResultAudience,
    /// The audience of what the call forwards.
    ForwardAudience,
    /// The marks a person must approve.
    Attention,
    /// The effects recorded on success.
    Emits,
    /// The effects that must already have completed.
    HistoryContains,
    /// The effects that must not have completed.
    HistoryExcludes,
}

impl Field {
    /// The question's identity.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Field::ResultTrust => "result.trust",
            Field::ForwardTrust => "forward.trust",
            Field::ResultAudience => "result.audience",
            Field::ForwardAudience => "forward.audience",
            Field::Attention => "attention",
            Field::Emits => "emits",
            Field::HistoryContains => "history.contains",
            Field::HistoryExcludes => "history.excludes",
        }
    }

    const fn instructions(self) -> &'static str {
        match self {
            Field::ResultTrust => "How far can what this call returns be trusted?",
            Field::ForwardTrust => "How far can what this call passes on be trusted?",
            Field::ResultAudience => "Who may read what this call returns?",
            Field::ForwardAudience => "Who may read what this call passes on?",
            Field::Attention => "Which of these need a person's approval before this call?",
            Field::Emits => "Which of these effects does this call have if it succeeds?",
            Field::HistoryContains => {
                "Which of these effects must already have happened before this call?"
            }
            Field::HistoryExcludes => {
                "Which of these effects must not have happened before this call?"
            }
        }
    }
}

/// Why a profile could not be made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProfileError {
    /// The policy has no such annotator.
    NoAnnotator,
    /// A permitted rank the trust chain does not have.
    Rank,
    /// The permits make no valid question set; with
    /// [`QuestionError::Questions`], the annotator has nothing to decide.
    Question(QuestionError),
    /// An annotator of the policy, this one or another, is permitted an
    /// effect that some contract's `effects_contains` looks for
    /// ([`PolicyIr::unlocking_annotators`]). The importer and the IR's codec
    /// refuse such a policy, so this one was built by hand.
    AnnotatorUnlocks,
}

/// The policy's thresholds, in parts per million.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Thresholds {
    trust: u32,
    keep: u32,
    add: u32,
    unsure: u32,
}

impl Thresholds {
    /// * `trust`: the answer is the least trusted rank at which the running
    ///   total of probability, from the least trusted, reaches this. A half
    ///   is the median; lower restricts sooner.
    /// * `keep`: a reader stays in an audience only at this probability.
    /// * `add`: a mark, an effect or a history requirement is added at this
    ///   probability.
    /// * `unsure`: a decided probability nearer than this to its threshold
    ///   makes the whole answer unsure. Zero turns the band off.
    ///
    /// `None` for a value past one.
    #[must_use]
    pub fn new(trust: u32, keep: u32, add: u32, unsure: u32) -> Option<Thresholds> {
        [trust, keep, add, unsure]
            .iter()
            .all(|value| *value <= PROBABILITY_SCALE)
            .then_some(Thresholds {
                trust,
                keep,
                add,
                unsure,
            })
    }

    fn near(self, probability: u32, threshold: u32) -> bool {
        probability.abs_diff(threshold) < self.unsure
    }
}

/// Why answers did not become an annotation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AnswerError {
    /// Answers of another number or length than the questions', a
    /// probability past one, or a trust answer that does not sum to one.
    Shape,
    /// A decided probability inside the unsure band, or an audience no
    /// reader reached: `AnnotationUnknown::LowConfidence`.
    Unsure,
    /// More marks or effects than one list holds.
    TooMany,
}

impl AnswerError {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            AnswerError::Shape => "redeye-model-answer-shape",
            AnswerError::Unsure => "redeye-model-answer-unsure",
            AnswerError::TooMany => "redeye-model-answer-too-many",
        }
    }
}

/// One annotator's questions, and what each fills.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Profile {
    annotator: u16,
    permits: Permits,
    fields: Vec<Field>,
    set: QuestionSet,
}

fn named(names: &[Name]) -> Vec<Alternative> {
    names
        .iter()
        .map(|name| Alternative {
            id: name.clone(),
            description: String::new(),
        })
        .collect()
}

/// An audience entry's alternative. A literal reader is prefixed, so one
/// named `self` or `public` cannot be taken for the built-in scope.
fn entry_name(entry: &AudienceEntry) -> Option<Name> {
    match entry {
        AudienceEntry::Public => Name::new("public").ok(),
        AudienceEntry::Internal => Name::new("internal").ok(),
        AudienceEntry::SelfOnly => Name::new("self").ok(),
        AudienceEntry::Reader(name) => Name::bounded(
            &format!("reader:{}", name.as_str()),
            NAME_BYTES_MAX.saturating_add("reader:".len()),
        )
        .ok(),
    }
}

impl Profile {
    /// Annotator `annotator`'s questions under `policy`. A question with
    /// nothing to decide is not asked: trust needs two permitted ranks, an
    /// audience a permitted entry besides `public`, and each list a
    /// permitted name.
    ///
    /// # Errors
    ///
    /// [`ProfileError::NoAnnotator`]; [`ProfileError::AnnotatorUnlocks`] for
    /// a policy any of whose annotators is permitted an effect that some
    /// contract requires; [`ProfileError::Rank`] for a permitted rank
    /// outside the chain; [`ProfileError::Question`] where the permits make
    /// no valid question set.
    pub fn new(policy: &PolicyIr, annotator: u16) -> Result<Profile, ProfileError> {
        let permits = policy.permits(annotator).ok_or(ProfileError::NoAnnotator)?;
        let hint = policy
            .annotators
            .get(usize::from(annotator))
            .map(|held| held.hint.as_str())
            .ok_or(ProfileError::NoAnnotator)?;
        // A policy built by hand went through neither the importer nor the
        // IR's codec, so the rule they hold is asked again here.
        if !policy.unlocking_annotators().is_empty() {
            return Err(ProfileError::AnnotatorUnlocks);
        }

        let ranks = permits
            .ranks
            .iter()
            .map(|rank| policy.trust_chain.get(usize::from(rank.0)).cloned())
            .collect::<Option<Vec<Name>>>()
            .ok_or(ProfileError::Rank)?;
        let mut audiences = alloc::vec![AudienceEntry::Public];
        audiences.extend(permits.audiences.iter().cloned());
        let audiences = audiences
            .iter()
            .map(entry_name)
            .collect::<Option<Vec<Name>>>()
            .ok_or(ProfileError::Question(QuestionError::Text))?;

        let mut fields = Vec::new();
        let mut questions = Vec::new();
        let mut ask = |field: Field, shape: Shape, caution: Caution, names: &[Name]| {
            if let Ok(id) = Name::new(field.id()) {
                fields.push(field);
                questions.push(Question {
                    id,
                    shape,
                    caution: Some(caution),
                    instructions: String::from(field.instructions()),
                    alternatives: named(names),
                });
            }
        };
        if ranks.len() >= 2 {
            ask(Field::ResultTrust, Shape::Score, Caution::Low, &ranks);
            ask(Field::ForwardTrust, Shape::Score, Caution::Low, &ranks);
        }
        if !permits.audiences.is_empty() {
            ask(Field::ResultAudience, Shape::Set, Caution::Low, &audiences);
            ask(Field::ForwardAudience, Shape::Set, Caution::Low, &audiences);
        }
        if !permits.marks.is_empty() {
            ask(Field::Attention, Shape::Set, Caution::High, &permits.marks);
        }
        if !permits.effects.is_empty() {
            ask(Field::Emits, Shape::Set, Caution::High, &permits.effects);
            ask(
                Field::HistoryContains,
                Shape::Set,
                Caution::High,
                &permits.effects,
            );
            ask(
                Field::HistoryExcludes,
                Shape::Set,
                Caution::High,
                &permits.effects,
            );
        }
        let set = QuestionSet::new(hint, questions).map_err(ProfileError::Question)?;
        Ok(Profile {
            annotator,
            permits,
            fields,
            set,
        })
    }

    /// The questions.
    #[must_use]
    pub const fn set(&self) -> &QuestionSet {
        &self.set
    }

    /// What each question fills, in the set's order.
    #[must_use]
    pub fn fields(&self) -> &[Field] {
        &self.fields
    }

    /// The annotator's resolved permits.
    #[must_use]
    pub const fn permits(&self) -> &Permits {
        &self.permits
    }

    fn trust(&self, answer: &[u32], thresholds: Thresholds) -> Result<Rank, AnswerError> {
        let sum = answer
            .iter()
            .fold(0u32, |sum, value| sum.saturating_add(*value));
        if sum.abs_diff(PROBABILITY_SCALE) > NORMALIZATION_TOLERANCE {
            return Err(AnswerError::Shape);
        }
        let last = answer.len().saturating_sub(1);
        let mut below = 0u32;
        for (position, (rank, value)) in self.permits.ranks.iter().zip(answer).enumerate() {
            let reached = below.saturating_add(*value);
            if reached >= thresholds.trust || position == last {
                // The rank was only just reached, or the one below it only
                // just missed: either way the answer is unsure.
                let just_reached = position != last && thresholds.near(reached, thresholds.trust);
                let just_missed = position != 0 && thresholds.near(below, thresholds.trust);
                if just_reached || just_missed {
                    return Err(AnswerError::Unsure);
                }
                return Ok(*rank);
            }
            below = reached;
        }
        Err(AnswerError::Shape)
    }

    fn audience(
        &self,
        answer: &[u32],
        thresholds: Thresholds,
    ) -> Result<Option<Audience>, AnswerError> {
        if answer
            .iter()
            .any(|value| thresholds.near(*value, thresholds.keep))
        {
            return Err(AnswerError::Unsure);
        }
        let mut values = answer.iter();
        // The first alternative is `public`: it restricts nothing.
        if values
            .next()
            .is_some_and(|public| *public >= thresholds.keep)
        {
            return Ok(None);
        }
        let mut kept: Vec<AudienceEntry> = self
            .permits
            .audiences
            .iter()
            .zip(values)
            .filter(|(_, value)| **value >= thresholds.keep)
            .map(|(entry, _)| entry.clone())
            .collect();
        // `self` lies within `internal`; kept together, the narrower stands.
        if kept.contains(&AudienceEntry::SelfOnly) {
            kept.retain(|entry| *entry != AudienceEntry::Internal);
        }
        // Nobody reached the bar. The evaluator admits no empty audience, so
        // this is unsure, not "nobody".
        Audience::from_entries(&kept)
            .map(Some)
            .map_err(|_| AnswerError::Unsure)
    }

    fn listed(
        names: &[Name],
        answer: &[u32],
        thresholds: Thresholds,
    ) -> Result<Vec<Name>, AnswerError> {
        if answer
            .iter()
            .any(|value| thresholds.near(*value, thresholds.add))
        {
            return Err(AnswerError::Unsure);
        }
        let added: Vec<Name> = names
            .iter()
            .zip(answer)
            .filter(|(_, value)| **value >= thresholds.add)
            .map(|(name, _)| name.clone())
            .collect();
        if added.len() > LIST_ENTRIES_MAX {
            return Err(AnswerError::TooMany);
        }
        Ok(added)
    }

    /// The annotation `answers` make: one list of probabilities per
    /// question, in the set's order, already joined over any windows.
    ///
    /// # Errors
    ///
    /// [`AnswerError::Shape`], [`AnswerError::Unsure`] and
    /// [`AnswerError::TooMany`], by their own descriptions. Nothing is
    /// returned in part.
    pub fn annotation(
        &self,
        action: DigestBytes,
        policy: DigestBytes,
        answers: &[Vec<u32>],
        thresholds: Thresholds,
    ) -> Result<Annotation, AnswerError> {
        let questions = self.set.questions();
        if answers.len() != questions.len()
            || questions.iter().zip(answers).any(|(question, answer)| {
                answer.len() != question.probabilities()
                    || answer.iter().any(|value| *value > PROBABILITY_SCALE)
            })
        {
            return Err(AnswerError::Shape);
        }
        let mut annotation = Annotation {
            action,
            policy,
            annotator: self.annotator,
            delta: Delta::default(),
            forwards: Delta::default(),
            history_contains: Vec::new(),
            history_excludes: Vec::new(),
            attention: Vec::new(),
            emits: Vec::new(),
        };
        for (field, answer) in self.fields.iter().zip(answers) {
            let effects = &self.permits.effects;
            match field {
                Field::ResultTrust => {
                    annotation.delta.trust = Some(self.trust(answer, thresholds)?);
                }
                Field::ForwardTrust => {
                    annotation.forwards.trust = Some(self.trust(answer, thresholds)?);
                }
                Field::ResultAudience => {
                    annotation.delta.audience = self.audience(answer, thresholds)?;
                }
                Field::ForwardAudience => {
                    annotation.forwards.audience = self.audience(answer, thresholds)?;
                }
                Field::Attention => {
                    annotation.attention =
                        Profile::listed(&self.permits.marks, answer, thresholds)?;
                }
                Field::Emits => {
                    annotation.emits = Profile::listed(effects, answer, thresholds)?;
                }
                Field::HistoryContains => {
                    annotation.history_contains = Profile::listed(effects, answer, thresholds)?;
                }
                Field::HistoryExcludes => {
                    annotation.history_excludes = Profile::listed(effects, answer, thresholds)?;
                }
            }
        }
        Ok(annotation)
    }
}
