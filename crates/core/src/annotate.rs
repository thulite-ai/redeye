//! `AnnotateV1`: the bounded question-and-answer protocol between Redeye and
//! an annotator model, local or remote.
//!
//! A request names the action, the policy, the selected model profile, the
//! input slices it commits to and at most eight policy-owned questions; a
//! choice offers at most sixteen alternatives. The inputs' tokens are
//! counted together and refused past 4,096 as
//! [`AnnotateError::InputTooLarge`]: never truncated, because what would be
//! cut is exactly what might be the injection being classified. A response
//! is judged against 64 KiB before a byte is parsed, then every answer
//! against its question. Probabilities are canonical fixed point (parts per
//! million); a threshold reads only the canonical value, and the raw
//! answer's digest is kept for audit. No free-form model text has a field
//! here.

use alloc::vec::Vec;

use crate::bounds::{
    ANNOTATE_ALTERNATIVES_MAX, ANNOTATE_INPUT_SLICES_MAX, ANNOTATE_INPUT_TOKENS_MAX,
    ANNOTATE_QUESTIONS_MAX, ANNOTATE_REQUEST_BYTES_MAX, ANNOTATE_RESPONSE_BYTES_MAX,
    NORMALIZATION_TOLERANCE, PROBABILITY_SCALE,
};
use crate::hash::DigestBytes;

use crate::wire::{DigestTag, In, ModelIdentity, Out, WireError, tagged};

/// The protocol's version.
pub const ANNOTATE_VERSION: u8 = 1;

/// Why an `AnnotateV1` message was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AnnotateError {
    /// The inputs' tokens past 4,096.
    InputTooLarge,
    /// No questions, or more than eight.
    Questions,
    /// A choice with fewer than two alternatives or more than sixteen.
    Alternatives,
    /// More input slices than the bound.
    Slices,
    /// A request past its byte bound.
    RequestTooLarge,
    /// A response past 64 KiB, before it was parsed.
    ResponseTooLarge,
    /// A question identity twice.
    DuplicateQuestion,
    /// An answer to a question not asked.
    UnknownQuestion,
    /// A question with no answer.
    MissingAnswer,
    /// An answer of another shape than its question.
    Shape,
    /// A choice answer whose alternatives are not the question's.
    MissingAlternatives,
    /// A probability past one.
    Range,
    /// A probability that is not a finite number.
    NonFinite,
    /// A choice whose probabilities do not sum to one.
    Normalization,
    /// A response to another request.
    RequestMismatch,
    /// A response from another model than the selected profile names.
    ModelMismatch,
    /// Another protocol version.
    Version,
    /// The bytes did not decode.
    Wire(WireError),
}

impl AnnotateError {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            AnnotateError::InputTooLarge => "AnnotationInputTooLarge",
            AnnotateError::Questions => "annotation-questions-bound",
            AnnotateError::Alternatives => "annotation-alternatives-bound",
            AnnotateError::Slices => "annotation-slices-bound",
            AnnotateError::RequestTooLarge => "annotation-request-bound",
            AnnotateError::ResponseTooLarge => "annotation-response-bound",
            AnnotateError::DuplicateQuestion => "annotation-duplicate-question",
            AnnotateError::UnknownQuestion => "annotation-unknown-question",
            AnnotateError::MissingAnswer => "annotation-missing-answer",
            AnnotateError::Shape => "annotation-shape",
            AnnotateError::MissingAlternatives => "annotation-missing-alternatives",
            AnnotateError::Range => "annotation-probability-range",
            AnnotateError::NonFinite => "annotation-probability-non-finite",
            AnnotateError::Normalization => "annotation-normalization",
            AnnotateError::RequestMismatch => "annotation-request-mismatch",
            AnnotateError::ModelMismatch => "annotation-model-mismatch",
            AnnotateError::Version => "annotation-version",
            AnnotateError::Wire(error) => error.name(),
        }
    }
}

impl From<WireError> for AnnotateError {
    fn from(error: WireError) -> AnnotateError {
        AnnotateError::Wire(error)
    }
}

/// An input slice the request commits to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slice {
    /// The slice's content commitment.
    pub commitment: DigestBytes,
    /// Its tokens under the selected profile's tokenizer.
    pub tokens: u32,
}

/// A question's shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Shape {
    /// One of `n` alternatives, each with a probability.
    Choice(u8),
    /// One score in [0, 1].
    Score,
}

/// One policy-owned question.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Question {
    /// Its identity, unique in the request.
    pub id: u16,
    /// Its shape.
    pub shape: Shape,
    /// The digest of its policy-owned criteria text.
    pub criteria: DigestBytes,
}

/// An `AnnotateV1` request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    /// The action.
    pub action: DigestBytes,
    /// The policy.
    pub policy: DigestBytes,
    /// The selected model profile's identity: the model asked to answer.
    pub profile: ModelIdentity,
    /// The input slices.
    pub slices: Vec<Slice>,
    /// The questions.
    pub questions: Vec<Question>,
}

/// One canonical answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    /// Each alternative's probability, parts per million.
    Choice(Vec<u32>),
    /// The score, parts per million.
    Score(u32),
}

/// An `AnnotateV1` response.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Response {
    /// The request's digest.
    pub request: DigestBytes,
    /// The answering model's reported identity.
    pub model: ModelIdentity,
    /// Each question's answer, in the request's order.
    pub answers: Vec<(u16, Answer)>,
}

impl Request {
    fn validate(&self) -> Result<(), AnnotateError> {
        if self.slices.len() > ANNOTATE_INPUT_SLICES_MAX {
            return Err(AnnotateError::Slices);
        }
        let mut tokens: u32 = 0;
        for slice in &self.slices {
            tokens = tokens
                .checked_add(slice.tokens)
                .ok_or(AnnotateError::InputTooLarge)?;
        }
        if tokens > ANNOTATE_INPUT_TOKENS_MAX {
            return Err(AnnotateError::InputTooLarge);
        }
        if self.questions.is_empty() || self.questions.len() > ANNOTATE_QUESTIONS_MAX {
            return Err(AnnotateError::Questions);
        }
        for (index, question) in self.questions.iter().enumerate() {
            if let Shape::Choice(count) = question.shape
                && (count < 2 || usize::from(count) > ANNOTATE_ALTERNATIVES_MAX)
            {
                return Err(AnnotateError::Alternatives);
            }
            let earlier = self.questions.get(..index).unwrap_or_default();
            if earlier.iter().any(|held| held.id == question.id) {
                return Err(AnnotateError::DuplicateQuestion);
            }
        }
        Ok(())
    }

    /// Its bytes.
    ///
    /// # Errors
    ///
    /// Every bound and rule, by name, before anything is written.
    pub fn encode(&self) -> Result<Vec<u8>, AnnotateError> {
        self.validate()?;
        let mut out = Out::new();
        out.u8(ANNOTATE_VERSION)
            .digest(&self.action)
            .digest(&self.policy)
            .digest(self.profile.as_bytes())
            .count(self.slices.len());
        for slice in &self.slices {
            out.digest(&slice.commitment).u32(slice.tokens);
        }
        out.count(self.questions.len());
        for question in &self.questions {
            out.u16(question.id);
            match question.shape {
                Shape::Choice(count) => out.u8(1).u8(count),
                Shape::Score => out.u8(2).u8(0),
            };
            out.digest(&question.criteria);
        }
        if out.len() > ANNOTATE_REQUEST_BYTES_MAX {
            return Err(AnnotateError::RequestTooLarge);
        }
        Ok(out.into_vec())
    }

    /// Its digest, which the response names.
    ///
    /// # Errors
    ///
    /// As [`Request::encode`].
    pub fn digest(&self) -> Result<DigestBytes, AnnotateError> {
        Ok(tagged(DigestTag::AnnotateRequest, &self.encode()?))
    }

    /// Read a request.
    ///
    /// # Errors
    ///
    /// Every bound, judged before anything is allocated from it, and every
    /// rule [`Request::encode`] holds.
    pub fn decode(bytes: &[u8]) -> Result<Request, AnnotateError> {
        if bytes.len() > ANNOTATE_REQUEST_BYTES_MAX {
            return Err(AnnotateError::RequestTooLarge);
        }
        let mut input = In::new(bytes);
        if input.u8()? != ANNOTATE_VERSION {
            return Err(AnnotateError::Version);
        }
        let action = input.digest()?;
        let policy = input.digest()?;
        let profile = ModelIdentity::from_unverified_bytes(input.digest()?);
        let count = input
            .count(ANNOTATE_INPUT_SLICES_MAX)
            .map_err(|_| AnnotateError::Slices)?;
        let mut slices = Vec::with_capacity(count);
        for _ in 0..count {
            slices.push(Slice {
                commitment: input.digest()?,
                tokens: input.u32()?,
            });
        }
        let count = input
            .count(ANNOTATE_QUESTIONS_MAX)
            .map_err(|_| AnnotateError::Questions)?;
        let mut questions = Vec::with_capacity(count);
        for _ in 0..count {
            let id = input.u16()?;
            let shape = match (input.u8()?, input.u8()?) {
                (1, count) => Shape::Choice(count),
                (2, 0) => Shape::Score,
                _ => return Err(WireError::Reserved.into()),
            };
            questions.push(Question {
                id,
                shape,
                criteria: input.digest()?,
            });
        }
        input.finish()?;
        let request = Request {
            action,
            policy,
            profile,
            slices,
            questions,
        };
        request.validate()?;
        Ok(request)
    }
}

impl Response {
    /// Its bytes.
    ///
    /// # Errors
    ///
    /// [`AnnotateError::ResponseTooLarge`] past 64 KiB.
    pub fn encode(&self) -> Result<Vec<u8>, AnnotateError> {
        let mut out = Out::new();
        out.u8(ANNOTATE_VERSION)
            .digest(&self.request)
            .digest(self.model.as_bytes())
            .count(self.answers.len());
        for (id, answer) in &self.answers {
            out.u16(*id);
            match answer {
                Answer::Choice(probabilities) => {
                    out.u8(1).count(probabilities.len());
                    for probability in probabilities {
                        out.u32(*probability);
                    }
                }
                Answer::Score(score) => {
                    out.u8(2).u32(*score);
                }
            }
        }
        if out.len() > ANNOTATE_RESPONSE_BYTES_MAX {
            return Err(AnnotateError::ResponseTooLarge);
        }
        Ok(out.into_vec())
    }

    /// Its digest, the raw answer's audit commitment.
    ///
    /// # Errors
    ///
    /// As [`Response::encode`].
    pub fn digest(&self) -> Result<DigestBytes, AnnotateError> {
        Ok(tagged(DigestTag::AnnotateResponse, &self.encode()?))
    }

    /// Read a response to `request` from the model `model` names, judging
    /// its length before a byte is parsed and every answer against its
    /// question.
    ///
    /// # Errors
    ///
    /// An [`AnnotateError`] by name.
    pub fn decode(
        bytes: &[u8],
        request: &Request,
        model: &ModelIdentity,
    ) -> Result<Response, AnnotateError> {
        if bytes.len() > ANNOTATE_RESPONSE_BYTES_MAX {
            return Err(AnnotateError::ResponseTooLarge);
        }
        let mut input = In::new(bytes);
        if input.u8()? != ANNOTATE_VERSION {
            return Err(AnnotateError::Version);
        }
        let digest = input.digest()?;
        if digest != request.digest()? {
            return Err(AnnotateError::RequestMismatch);
        }
        let reported = ModelIdentity::from_unverified_bytes(input.digest()?);
        if reported != *model {
            return Err(AnnotateError::ModelMismatch);
        }
        let count = input
            .count(ANNOTATE_QUESTIONS_MAX)
            .map_err(|_| AnnotateError::Questions)?;
        let mut answers: Vec<(u16, Answer)> = Vec::with_capacity(count);
        for _ in 0..count {
            let id = input.u16()?;
            if answers.iter().any(|(held, _)| *held == id) {
                return Err(AnnotateError::DuplicateQuestion);
            }
            let question = request
                .questions
                .iter()
                .find(|question| question.id == id)
                .ok_or(AnnotateError::UnknownQuestion)?;
            let answer = match (input.u8()?, question.shape) {
                (1, Shape::Choice(alternatives)) => {
                    let count = input
                        .count(ANNOTATE_ALTERNATIVES_MAX)
                        .map_err(|_| AnnotateError::Alternatives)?;
                    if count != usize::from(alternatives) {
                        return Err(AnnotateError::MissingAlternatives);
                    }
                    let mut probabilities = Vec::with_capacity(count);
                    for _ in 0..count {
                        probabilities.push(input.u32()?);
                    }
                    check_choice(&probabilities)?;
                    Answer::Choice(probabilities)
                }
                (2, Shape::Score) => {
                    let score = input.u32()?;
                    if score > PROBABILITY_SCALE {
                        return Err(AnnotateError::Range);
                    }
                    Answer::Score(score)
                }
                (1 | 2, _) => return Err(AnnotateError::Shape),
                _ => return Err(WireError::Reserved.into()),
            };
            answers.push((id, answer));
        }
        input.finish()?;
        if answers.len() != request.questions.len() {
            return Err(AnnotateError::MissingAnswer);
        }
        Ok(Response {
            request: digest,
            model: reported,
            answers,
        })
    }
}

fn check_choice(probabilities: &[u32]) -> Result<(), AnnotateError> {
    let mut sum: u64 = 0;
    for probability in probabilities {
        if *probability > PROBABILITY_SCALE {
            return Err(AnnotateError::Range);
        }
        sum = sum.saturating_add(u64::from(*probability));
    }
    if sum.abs_diff(u64::from(PROBABILITY_SCALE)) > u64::from(NORMALIZATION_TOLERANCE) {
        return Err(AnnotateError::Normalization);
    }
    Ok(())
}

/// A provider's probability as canonical fixed point: refused if it is not
/// finite or lies outside [0, 1], rounded half up otherwise.
///
/// # Errors
///
/// [`AnnotateError::NonFinite`] or [`AnnotateError::Range`].
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is finite and in [0, PROBABILITY_SCALE + 0.5) when cast"
)]
pub fn canonical_probability(value: f64) -> Result<u32, AnnotateError> {
    if !value.is_finite() {
        return Err(AnnotateError::NonFinite);
    }
    if !(0.0..=1.0).contains(&value) {
        return Err(AnnotateError::Range);
    }
    let scaled = value * f64::from(PROBABILITY_SCALE) + 0.5;
    Ok((scaled as u32).min(PROBABILITY_SCALE))
}

/// A provider's choice as canonical fixed point, each probability checked
/// and the whole normalised within the tolerance.
///
/// # Errors
///
/// As [`canonical_probability`], [`AnnotateError::Alternatives`] past the
/// bound, and [`AnnotateError::Normalization`].
pub fn canonical_choice(values: &[f64]) -> Result<Vec<u32>, AnnotateError> {
    if values.len() < 2 || values.len() > ANNOTATE_ALTERNATIVES_MAX {
        return Err(AnnotateError::Alternatives);
    }
    let mut out = Vec::with_capacity(values.len());
    for value in values {
        out.push(canonical_probability(*value)?);
    }
    check_choice(&out)?;
    Ok(out)
}
