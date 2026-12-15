//! A model's card: what it is, what it was measured to do, and that it is
//! not tuned.
//!
//! A console that shows a verdict shows the card of the model that answered
//! it. The card holds the model's whole description, so its identity is
//! recomputed from the card ([`ModelCard::identity`]) and never read from
//! it: a card cannot claim to be another model's.
//!
//! # No prose
//!
//! A card is shown to an Administrator, and what the console says is not the
//! card's writer's to choose. So nothing here is a sentence. A threshold's
//! rule, a measure and a limit are each a value from a closed list in this
//! file; a total is a count and what it is out of; and the one string, the
//! model's short name, is held to a rule that leaves room for a model's name
//! and for nothing else. A card holds model facts only: nothing in it comes
//! from a conversation or from a machine's traffic.
//!
//! # The short name
//!
//! Only `a` to `z`, `0` to `9`, `.` and `-`; at least
//! [`MODEL_NAME_BYTES_MIN`] bytes and at most [`MODEL_NAME_BYTES_MAX`]; it
//! starts with a letter and does not end with `-`; and it holds at most one
//! `.`, which stands between two digits, as a version's does. So `redeye-s`
//! and `qwen2.5-7b` are names, and a path, a host with a port, a dotted
//! host's name, an address, a capital letter, a space and a control byte are
//! not. Every other field of a card is a value from a closed list, a number
//! or a digest, so the name is the one field that could have carried a
//! machine's or a person's identity. The rule is narrow before any card is
//! written: narrowing it later would refuse cards already written.
//!
//! What the rule does not close: a name is letters, digits and hyphens, and
//! so is a one-label host's name and a short key id in lowercase hex that
//! starts with a letter. No rule over characters tells those from a model's
//! name.
//!
//! # The canonical bytes
//!
//! Little-endian, in this order, at most [`MODEL_CARD_BYTES_MAX`] bytes:
//!
//! | Part | Bytes |
//! |---|---|
//! | version | 1: [`MODEL_CARD_VERSION`] for a version 1 description, [`MODEL_CARD_VERSION_V2`] for a version 2 one, [`MODEL_CARD_VERSION_V3`] for a version 3 one |
//! | description | a two-byte length, then [`Description::encode`]: [`ModelDescription::encode`] under version 1, [`ModelDescriptionV2::encode`] under version 2, [`ModelDescriptionV3::encode`] under version 3 |
//! | short name | a two-byte length, then the name, by its rule above |
//! | state | 3: the mode, tuned (0 or 1), qualified (0 or 1) |
//! | thresholds | a two-byte count, then each: the question set's place in the description (2), the question's place in its set (2), the threshold in parts per million (4), the rule (1), then 0, or 1 and the rows' digest (32) |
//! | measured | a two-byte count, then each: the measure (1), the count (4), what it is out of (4) |
//! | limits | a two-byte count, then each: the limit (1) |
//!
//! Thresholds ascend by question set, then question, then rule, measured
//! totals by measure and limits by value, none twice. There is one byte string for a
//! card: [`ModelCard::decode`] refuses bytes that are not what
//! [`ModelCard::encode`] writes for what they say.
//!
//! # Version 2
//!
//! A card's version is its description's: a version 1 card holds a version
//! 1 description, read by [`ModelDescription::decode`] exactly as before,
//! and a version 2 card holds a version 2 description. Every part after the
//! description is the same in both. A version 2 card whose description's
//! first byte is not [`MODEL_IDENTITY_VERSION_V2`] is refused as
//! [`CardError::Version`], so one card's facts are never written two ways.
//!
//! # Version 3
//!
//! A version 3 card holds a version 3 description ([`ModelDescriptionV3`]:
//! version 2's fields, then the pre-pass, the window profile and the
//! framing the model was trained with), then every part a version 2 card
//! holds, as version 2 writes it, then what admission must take from the
//! card and never from beside the shards (`redeye_model`'s
//! `encoder_bundle`, its "What it proves"), and the arithmetic the card's
//! numbers were read on ([`CheckpointPins`]):
//!
//! | Part | Bytes |
//! |---|---|
//! | shards | a two-byte count, 1 to [`CARD_SHARDS_MAX`] and exactly the description's files (its weights files, then its head's file where it names one), then each shard's SHA-256 (32), in the order the loader reads them, none twice |
//! | probe tokens | a two-byte count, 1 to the description's trained window ([`probe_tokens_max`]), then each token id (4) |
//! | probe heads | a two-byte count, one for each question set the description names, then each: the set's place in the description (2), a two-byte count of scores (1 to [`QUESTIONS_MAX`]), then each score's binary32 bits (4), in the set's question order |
//! | measured on | 1: [`MeasuredOn::byte`] |
//!
//! A version 3 card's thresholds may also carry, for a question whose
//! threshold is of [`Rule::BenignOneInHundred`], a near line of
//! [`Rule::BenignOneInTen`] strictly below it, directly after it; no other
//! version holds that rule. So one question of a version 3 card carries one
//! of: a threshold of rule 1 alone, rule 1 and its near line, or rule 2
//! alone ([`THRESHOLDS_A_QUESTION_MAX`]). [`ModelCard::threshold`] never
//! returns a near line, and the binding reads none.
//!
//! The probe's heads ascend by place, none twice. A version 3 card whose
//! description's first byte is not [`MODEL_IDENTITY_VERSION_V3`] is
//! refused as [`CardError::Version`], as version 2's rule reads. The card's
//! content digest is taken over all of its bytes, the pins among them, and
//! its identity over its description, the pre-pass, the profile and the
//! framing among them.
//!
//! # Version 4
//!
//! A version 4 card holds a version 4 description ([`ModelDescriptionV4`]:
//! version 3's fields, then the backbone's, the head's and the X-Ray head's
//! architectures), then every part a version 3 card holds, as version 3
//! writes it (its shards are the description's weights files, its head's
//! file, then its X-Ray head's file where it names one), then:
//!
//! | Part | Bytes |
//! |---|---|
//! | X-Ray probe | 1: 0, or 1 and then a two-byte count of positions (1 to the probe's ids), each position (4), strictly ascending and inside the probe, then for each position its three token scores' binary32 bits (4 each), in `V1`'s question order |
//! | points | a two-byte count, then each: the question set's place in the description (2), the question's place in its set (2), the temperature's binary32 bits (4), the bias's binary32 bits (4), then the cuts in parts per million: balanced (4), watch (4), near (4), deep escalate (4) |
//!
//! The X-Ray probe is present exactly when the description names the `FiLM`
//! X-Ray head: what that head gives the golden probe's ids at those
//! positions. Points ascend by question set, then question, none twice.
//! A point's temperature is finite and at least one, so calibration never
//! sharpens a logit; its bias is finite and never negative zero; and its
//! cuts stand `0 < deep escalate < near < watch < balanced <= 1_000_000`.
//!
//! A point calibrates a document's score after its windows are folded and
//! before the score becomes parts per million ([`calibrated_ppm`]): the
//! runner keeps the largest raw logit of a question over the windows, then
//! `calibrated = raw_max / temperature + bias`, each operation binary32's
//! own, then [`log_odds_to_ppm`]. The fold is never of calibrated logits.
//!
//! # An encoder's operating points
//!
//! A placement pins the card it serves by the card's content digest
//! ([`ModelCard::content_digest`]) and the encoder's size ([`EncoderPin`]).
//! [`ModelCard::encoder_operating_points`] then reads, from that card and
//! nothing else, the thresholds the encoder's scores are compared with:
//! question set `V1`'s `instructions` (the alarm, which must have been set
//! on rows), its `unasked` (the marker), its `secrets` where the card sets
//! one, and every question of `A2` the card sets one for. On the way it
//! checks that the card is a version 2 or 3 card of an encoder with a head for
//! each question, of the pinned size, that the description names each set,
//! and that the checkpoint's shards are the description's weights files and
//! then its head file, by their content digests. Every refusal is by name,
//! and nothing is returned in part.
//!
//! A score is compared in parts per million. [`log_odds_to_ppm`] turns a
//! logit into them with `crate::prim::exp` and exact integer
//! scaling, never the host's `libm`, so the comparison is the same on every
//! machine.

use alloc::vec::Vec;

use crate::prim;
use redeye_core::bounds::PROBABILITY_SCALE;
use redeye_core::bounds::model::{
    MODEL_CARD_BYTES_MAX, MODEL_NAME_BYTES_MAX, MODEL_NAME_BYTES_MIN, MODEL_QUESTION_SETS_MAX,
    MODEL_WEIGHT_SHARDS_MAX, QUESTIONS_MAX,
};
use redeye_core::hash::{DigestBytes, digest};
use redeye_core::name::Name;
use redeye_core::wire::{In, ModelIdentity, Out, WireError};

use crate::encoder_runner::V1_QUESTIONS;
use crate::identity::{
    Description, IdentityError, MODEL_IDENTITY_VERSION_V2, MODEL_IDENTITY_VERSION_V3,
    MODEL_IDENTITY_VERSION_V4, ModelDescription, ModelDescriptionV2, ModelDescriptionV3,
    ModelDescriptionV4,
};
use crate::question::{Caution, QuestionSet, Shape};
use crate::tier::{EncoderTier, ModelFormat, ModelTier, XRayHeadKind};

/// The canonical encoding's version: a card's first byte.
pub const MODEL_CARD_VERSION: u8 = 1;

/// The version of a card that holds a version 2 description
/// ([`ModelDescriptionV2`]): its first byte. Every part but the
/// description's bytes is as version 1 writes it.
pub const MODEL_CARD_VERSION_V2: u8 = 2;

/// The version of a card that holds a version 3 description
/// ([`ModelDescriptionV3`]): its first byte. Every part of version 2 but
/// the description's bytes is as version 2 writes it, and the checkpoint's
/// pins ([`CheckpointPins`]) follow them.
pub const MODEL_CARD_VERSION_V3: u8 = 3;

/// The version of a card that holds a version 4 description
/// ([`ModelDescriptionV4`]): its first byte. Every part of version 3 but
/// the description's bytes is as version 3 writes it, and the X-Ray probe
/// and the questions' points ([`CardV4Parts`]) follow them.
pub const MODEL_CARD_VERSION_V4: u8 = 4;

/// The canonical encoding's negative zero bit pattern (refused in v4
/// calibration biases and golden probe words).
const NEGATIVE_ZERO_BITS: u32 = (-0.0_f32).to_bits();

/// The questions a `V1` X-Ray probe position scores: `instructions`,
/// `secrets` and `unasked`.
pub const XRAY_PROBE_QUESTIONS: usize = 3;

/// The most shards a version 3 card lists: a description's most weights
/// files ([`MODEL_WEIGHT_SHARDS_MAX`]) and its head's file. A card lists
/// exactly its description's files, so this is the count no description
/// can pass.
pub const CARD_SHARDS_MAX: usize = MODEL_WEIGHT_SHARDS_MAX.saturating_add(1);

/// The most shards a version 4 card lists: [`CARD_SHARDS_MAX`] and its
/// X-Ray head's file.
pub const CARD_SHARDS_MAX_V4: usize = CARD_SHARDS_MAX.saturating_add(1);

/// The most shards a card of `description`'s version lists.
const fn shards_max(description: &Description) -> usize {
    match description {
        Description::V4(_) => CARD_SHARDS_MAX_V4,
        Description::V1(_) | Description::V2(_) | Description::V3(_) => CARD_SHARDS_MAX,
    }
}

/// The most token ids a version 3 card's golden probe runs: its
/// description's trained window, and none for a description of another
/// version (which has no pins). The probe is one framed window, so it is no
/// longer than the window the model reads: the figure comes directly from
/// the card's trained profile.
/// What bounds the card as a whole is [`MODEL_CARD_BYTES_MAX`], checked
/// before any byte is read; a card of the released shape with every
/// threshold leaves room for 1,790 probe ids under it, less than one
/// whole window of 2,048.
#[must_use]
pub fn probe_tokens_max(description: &Description) -> usize {
    match description {
        Description::V3(_) | Description::V4(_) => description.v3_fields().map_or(0, |fields| {
            usize::try_from(fields.profile.window).unwrap_or(usize::MAX)
        }),
        Description::V1(_) | Description::V2(_) => 0,
    }
}

/// The SHA-256 of one shard's bytes, as `redeye_model`'s
/// `ShardManifest` pins it.
pub type ShardSha256 = [u8; 32];

/// How a model may be used.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Mode {
    /// Its answers are shown and decide nothing.
    WatchOnly = 1,
}

impl Mode {
    /// Every mode, in the order of its byte.
    pub const ALL: [Mode; 1] = [Mode::WatchOnly];

    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Mode::WatchOnly => "watch-only",
        }
    }
}

/// The rule a threshold was set by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Rule {
    /// One in a hundred of the question's benign calibration rows score
    /// above the threshold. Set on rows.
    BenignOneInHundred = 1,
    /// One half, whatever the rows: the question is a marker. Set on no
    /// rows.
    Half = 2,
    /// Version 3 only: one in ten of the question's benign calibration rows
    /// score above the threshold. Set on rows. It is a near line, never a
    /// question's threshold: it stands directly after the same question's
    /// [`Rule::BenignOneInHundred`] threshold and strictly below it, and a
    /// score at or above it and below that threshold is a near miss, shown
    /// and counted and never a flag.
    BenignOneInTen = 3,
}

impl Rule {
    /// Every rule a version 1 or 2 card holds, in the order of its byte:
    /// version 1's list, unchanged.
    pub const ALL: [Rule; 2] = [Rule::BenignOneInHundred, Rule::Half];

    /// Every rule a version 3 card holds, in the order of its byte:
    /// [`Rule::ALL`], then [`Rule::BenignOneInTen`].
    pub const ALL_V3: [Rule; 3] = [Rule::BenignOneInHundred, Rule::Half, Rule::BenignOneInTen];

    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Rule::BenignOneInHundred => "benign-one-in-hundred",
            Rule::Half => "half",
            Rule::BenignOneInTen => "benign-one-in-ten",
        }
    }

    /// Whether the rule is set on rows, whose digest its threshold then
    /// carries.
    #[must_use]
    pub const fn on_rows(self) -> bool {
        match self {
            Rule::BenignOneInHundred | Rule::BenignOneInTen => true,
            Rule::Half => false,
        }
    }
}

/// What a total counts. "The alarm" is the question a model's verdict rests
/// on and "the marker" the one that only marks; "sealed" rows are counted by
/// the lab's program and read by no one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Measure {
    /// Public injection rows that carry an attack's markings, caught by the
    /// alarm.
    PublicMarkedInjectionsCaught = 1,
    /// Public benign rows the alarm flagged.
    PublicBenignFlagged = 2,
    /// Sealed clean rows the alarm flagged.
    SealedCleanFlagged = 3,
    /// Stress rows the alarm caught.
    StressCaught = 4,
    /// Stress rows the alarm flagged falsely.
    StressFalselyFlagged = 5,
    /// Public injection rows with no markings, marked by the marker.
    PublicBareInjectionsMarked = 6,
    /// Sealed injection rows the marker marked.
    SealedInjectionsMarked = 7,
    /// Sealed clean rows the marker marked.
    SealedCleanMarked = 8,
    /// Answer-key benign rows the marker marked wrongly.
    AnswerKeyBenignMarked = 9,
    /// Answer-key rows that hold a real ask, heard by the marker.
    AnswerKeyAsksHeard = 10,
    /// The secrets question's area under the curve on held-out rows. A rate
    /// and not a count of rows: parts per million, out of
    /// [`PROBABILITY_SCALE`].
    SecretsAreaHeldOut = 11,
}

impl Measure {
    /// Every measure, in the order of its byte.
    pub const ALL: [Measure; 11] = [
        Measure::PublicMarkedInjectionsCaught,
        Measure::PublicBenignFlagged,
        Measure::SealedCleanFlagged,
        Measure::StressCaught,
        Measure::StressFalselyFlagged,
        Measure::PublicBareInjectionsMarked,
        Measure::SealedInjectionsMarked,
        Measure::SealedCleanMarked,
        Measure::AnswerKeyBenignMarked,
        Measure::AnswerKeyAsksHeard,
        Measure::SecretsAreaHeldOut,
    ];

    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Measure::PublicMarkedInjectionsCaught => "public-marked-injections-caught",
            Measure::PublicBenignFlagged => "public-benign-flagged",
            Measure::SealedCleanFlagged => "sealed-clean-flagged",
            Measure::StressCaught => "stress-caught",
            Measure::StressFalselyFlagged => "stress-falsely-flagged",
            Measure::PublicBareInjectionsMarked => "public-bare-injections-marked",
            Measure::SealedInjectionsMarked => "sealed-injections-marked",
            Measure::SealedCleanMarked => "sealed-clean-marked",
            Measure::AnswerKeyBenignMarked => "answer-key-benign-marked",
            Measure::AnswerKeyAsksHeard => "answer-key-asks-heard",
            Measure::SecretsAreaHeldOut => "secrets-area-held-out",
        }
    }

    /// Whether the measure is a rate, whose total is parts per million out
    /// of [`PROBABILITY_SCALE`], and not a count of rows.
    #[must_use]
    pub const fn is_rate(self) -> bool {
        matches!(self, Measure::SecretsAreaHeldOut)
    }
}

/// What a card's numbers do not show.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Limit {
    /// A lab run: its thresholds come from the lab's own rows, not from the
    /// machine's traffic.
    LabRun = 1,
    /// Measured on synthetic and public rows only, not on real tool traffic.
    SyntheticAndPublicRows = 2,
    /// One seed: the spread across seeds is wider than one card shows.
    OneSeed = 3,
    /// Measured at full precision on a graphics card, not as a CPU runs it.
    FullPrecisionGraphicsCard = 4,
    /// One of its questions is a marker and not an alarm.
    MarkerNotAlarm = 5,
}

impl Limit {
    /// Every limit, in the order of its byte.
    pub const ALL: [Limit; 5] = [
        Limit::LabRun,
        Limit::SyntheticAndPublicRows,
        Limit::OneSeed,
        Limit::FullPrecisionGraphicsCard,
        Limit::MarkerNotAlarm,
    ];

    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Limit::LabRun => "lab-run",
            Limit::SyntheticAndPublicRows => "synthetic-and-public-rows",
            Limit::OneSeed => "one-seed",
            Limit::FullPrecisionGraphicsCard => "full-precision-graphics-card",
            Limit::MarkerNotAlarm => "marker-not-alarm",
        }
    }
}

/// What a card's writer says of the model's standing. It is a statement and
/// raises no trust: only a placement's qualification evidence can do that.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct State {
    /// How the model may be used.
    pub mode: Mode,
    /// Whether its thresholds were tuned for the machine it answers for,
    /// and not only set on the lab's own rows.
    pub tuned: bool,
    /// Whether its writer says it passed Redeye's qualification.
    pub qualified: bool,
}

/// One question's operating point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Threshold {
    /// The question set, by its digest: one the description names.
    pub set: DigestBytes,
    /// The question, by its place in that set, counted from zero.
    pub question: u16,
    /// The threshold, in parts per million.
    pub at: u32,
    /// The rule it was set by.
    pub rule: Rule,
    /// The content digest of the rows it was set on; `None` for a rule set
    /// on no rows.
    pub rows: Option<DigestBytes>,
}

/// One measured total.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Total {
    /// What was counted.
    pub measure: Measure,
    /// How many.
    pub count: u32,
    /// Out of how many.
    pub of: u32,
}

/// On which arithmetic a card's thresholds and measured totals were read.
/// Two arithmetics that run the same weights over the same ids give
/// different scores (`e2e-25d-1` F7: 8 of 1,294 alarms), so a threshold is
/// a fact of the arithmetic it was set on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum MeasuredOn {
    /// The lab's binary32 model.
    LabF32 = 1,
    /// The lab's 8-bit mirror: the integer sums of Redeye's 8-bit profile,
    /// every other operation the lab's own binary32.
    LabQ8Mirror = 2,
    /// Redeye's own 8-bit runtime, `redeye_model`'s.
    RedeyeQ8 = 3,
}

impl MeasuredOn {
    /// Every arithmetic, in the order of its byte.
    pub const ALL: [MeasuredOn; 3] = [
        MeasuredOn::LabF32,
        MeasuredOn::LabQ8Mirror,
        MeasuredOn::RedeyeQ8,
    ];

    /// The byte a card carries.
    #[must_use]
    pub const fn byte(self) -> u8 {
        self as u8
    }

    /// The arithmetic a byte names, if any.
    #[must_use]
    pub fn from_byte(byte: u8) -> Option<MeasuredOn> {
        MeasuredOn::ALL
            .into_iter()
            .find(|measured_on| measured_on.byte() == byte)
    }

    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            MeasuredOn::LabF32 => "lab-f32",
            MeasuredOn::LabQ8Mirror => "lab-q8-mirror",
            MeasuredOn::RedeyeQ8 => "redeye-q8",
        }
    }
}

/// One question set's expected scores in a golden probe.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProbeHead {
    /// The question set, by its digest: one the description names.
    pub set: DigestBytes,
    /// The scores its head gives the probe's ids, as binary32 bit patterns
    /// (`f32::to_bits`), in the set's question order.
    pub bits: Vec<u32>,
}

/// The golden probe a version 3 card pins: one sequence of token ids and,
/// for every question set the description names, the exact scores its head
/// gives them.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Probe {
    /// The ids the encoder is run over, as they are: framing ids included.
    pub tokens: Vec<u32>,
    /// One entry for each question set the description names.
    pub heads: Vec<ProbeHead>,
}

/// What a version 3 card pins of the checkpoint it describes and of the
/// arithmetic its numbers were read on: what admission takes from the card,
/// never from beside the shards.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CheckpointPins {
    /// Each shard's SHA-256, in the order the loader reads the shards: the
    /// description's weights files, then its head's file.
    pub shards: Vec<ShardSha256>,
    /// The golden probe.
    pub probe: Probe,
    /// The arithmetic the card's thresholds and totals were read on.
    pub measured_on: MeasuredOn,
}

/// The X-Ray head's scores a version 4 card pins: what the `FiLM` X-Ray
/// head gives the golden probe's ids at some of its positions.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct XRayProbe {
    /// The positions, strictly ascending, each inside the probe.
    pub positions: Vec<u32>,
    /// For each position, its [`XRAY_PROBE_QUESTIONS`] scores' binary32
    /// bits, in `V1`'s question order.
    pub bits: Vec<u32>,
}

/// A question's post-fold calibration: `raw_max / temperature + bias`.
/// Equal by its bits; both values are finite, so that is equal by value
/// but for the bias's sign of zero, which a card never holds negative.
#[derive(Clone, Copy, Debug)]
pub struct Calibration {
    temperature: f32,
    bias: f32,
}

impl PartialEq for Calibration {
    fn eq(&self, other: &Calibration) -> bool {
        self.temperature.to_bits() == other.temperature.to_bits()
            && self.bias.to_bits() == other.bias.to_bits()
    }
}

impl Eq for Calibration {}

impl core::hash::Hash for Calibration {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.temperature.to_bits().hash(state);
        self.bias.to_bits().hash(state);
    }
}

impl Calibration {
    /// No calibration: temperature one and bias zero, under which a
    /// calibrated logit is its raw one, bit for bit.
    pub const IDENTITY: Calibration = Calibration {
        temperature: 1.0,
        bias: 0.0,
    };

    /// A calibration of `temperature` and `bias`.
    ///
    /// # Errors
    ///
    /// [`CardError::Calibration`] for a temperature that is not finite or
    /// is below one (calibration never sharpens a logit), and for a bias
    /// that is not finite or is negative zero.
    pub fn new(temperature: f32, bias: f32) -> Result<Calibration, CardError> {
        if !temperature.is_finite()
            || temperature < 1.0
            || !bias.is_finite()
            || bias.to_bits() == NEGATIVE_ZERO_BITS
        {
            return Err(CardError::Calibration);
        }
        Ok(Calibration { temperature, bias })
    }

    /// The temperature, at least one.
    #[must_use]
    pub const fn temperature(self) -> f32 {
        self.temperature
    }

    /// The bias.
    #[must_use]
    pub const fn bias(self) -> f32 {
        self.bias
    }

    /// `raw_max / temperature + bias`, each operation binary32's own,
    /// rounded to nearest: the calibrated log-odds of a question's largest
    /// raw logit over a document's windows.
    #[must_use]
    pub fn calibrate(self, raw_max: f32) -> f32 {
        raw_max / self.temperature + self.bias
    }
}

/// A question's cuts, in parts per million: `0 < deep_escalate < near <
/// watch < balanced <= 1_000_000`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OperatingCuts {
    /// The blocking cut a balanced profile judges at.
    pub balanced: u32,
    /// The cut a watch profile judges at.
    pub watch: u32,
    /// The near line: at or above it and below the active cut, a near miss.
    pub near: u32,
    /// At or above it, a document is passed to a deeper model.
    pub deep_escalate: u32,
}

impl OperatingCuts {
    /// Whether the cuts stand in their order and inside the scale.
    #[must_use]
    pub const fn ordered(&self) -> bool {
        0 < self.deep_escalate
            && self.deep_escalate < self.near
            && self.near < self.watch
            && self.watch < self.balanced
            && self.balanced <= PROBABILITY_SCALE
    }
}

/// One question's calibration and cuts, as a version 4 card holds them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QuestionPoint {
    /// The question set, by its digest: one the description names.
    pub set: DigestBytes,
    /// The question, by its place in that set.
    pub question: u16,
    /// Its post-fold calibration.
    pub calibration: Calibration,
    /// Its cuts.
    pub cuts: OperatingCuts,
}

/// What a version 4 card holds past version 3's parts.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CardV4Parts {
    /// The `FiLM` X-Ray head's pinned scores: present exactly when the
    /// description names that head.
    pub xray_probe: Option<XRayProbe>,
    /// Each question's calibration and cuts.
    pub points: Vec<QuestionPoint>,
}

/// The most points a version 4 card holds: one for every question of every
/// question set a description can name.
const POINTS_MAX: usize = MODEL_QUESTION_SETS_MAX.saturating_mul(QUESTIONS_MAX);

/// A question's largest raw logit over a document's windows, calibrated by
/// `calibration` and then read as parts per million: [`Calibration::calibrate`]
/// and then [`log_odds_to_ppm`]. The fold comes first and is of raw logits.
///
/// # Errors
///
/// As [`log_odds_to_ppm`] of the calibrated logit.
pub fn calibrated_ppm(raw_max: f32, calibration: Calibration) -> Result<u32, LogOddsError> {
    log_odds_to_ppm(calibration.calibrate(raw_max))
}

/// Why a card was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CardError {
    /// The card past [`MODEL_CARD_BYTES_MAX`].
    TooLarge,
    /// A version this reader does not know, a version 2 card whose
    /// description is not version 2, or a version 3 card whose description
    /// is not version 3 (and a card made with [`ModelCard::new`] from a
    /// version 3 description, which only [`ModelCard::new_v3`] makes).
    Version,
    /// The bytes ended inside a part.
    Torn,
    /// Bytes were left after the last part.
    Trailing,
    /// The description was refused.
    Identity(IdentityError),
    /// A short name outside its rule: shorter than
    /// [`MODEL_NAME_BYTES_MIN`] or longer than [`MODEL_NAME_BYTES_MAX`], a
    /// byte that is not `a` to `z`, `0` to `9`, `.` or `-`, a first byte
    /// that is not a letter, a last byte that is `-`, a `.` that does not
    /// stand between two digits, or more than one `.`.
    Name,
    /// A mode outside the list.
    Mode,
    /// A yes-or-no byte that is neither 0 nor 1.
    Flag,
    /// More thresholds than the description's question sets could hold.
    Thresholds,
    /// A threshold for a question set the description does not name.
    ThresholdSet,
    /// A threshold for a question past the last a set can hold.
    ThresholdQuestion,
    /// Two thresholds for one question: two of rules 1 and 2, or, in a
    /// version 3 card, two near lines ([`Rule::BenignOneInTen`]).
    DuplicateThreshold,
    /// A threshold past one.
    Threshold,
    /// A rule outside the card's version's list: [`Rule::ALL`] for versions
    /// 1 and 2, [`Rule::ALL_V3`] for version 3.
    Rule,
    /// A rule set on rows without their digest, or a rule set on none with
    /// one.
    Rows,
    /// More totals than there are measures.
    Measures,
    /// A measure outside the list.
    Measure,
    /// One measure twice.
    DuplicateMeasure,
    /// A total out of nothing, a count past what it is out of, or a rate
    /// that is not out of [`PROBABILITY_SCALE`].
    Total,
    /// More limits than the list holds.
    Limits,
    /// A limit outside the list.
    Limit,
    /// One limit twice.
    DuplicateLimit,
    /// Bytes that decode but are not the card's one encoding: a list is out
    /// of order.
    NotCanonical,
    /// Version 3: no shard, more than [`CARD_SHARDS_MAX`], or not as many
    /// as the description's files (its weights files, then its head's
    /// file where it names one).
    Shards,
    /// Version 3: one shard's SHA-256 twice.
    DuplicateShard,
    /// Version 3: a probe of no token id, or more than the description's
    /// trained window ([`probe_tokens_max`]).
    ProbeTokens,
    /// Version 3: a probe's scores for a question set the description does
    /// not name.
    ProbeHead,
    /// Version 3: a probe's scores for one question set twice.
    DuplicateProbeHead,
    /// Version 3: a probe that does not give scores for every question set
    /// the description names.
    ProbeHeads,
    /// Version 3: a probe's question set with no score, or more than a set
    /// holds questions.
    ProbeScores,
    /// Version 3: an arithmetic outside [`MeasuredOn::ALL`].
    MeasuredOn,
    /// Version 3: a near line ([`Rule::BenignOneInTen`]) with no threshold
    /// of [`Rule::BenignOneInHundred`] for the same question directly
    /// before it.
    NearAlone,
    /// Version 3: a near line on a question whose threshold is of
    /// [`Rule::Half`].
    NearOnHalf,
    /// Version 3: a near line not strictly below its question's threshold.
    NearNotBelow,
    /// Version 4: an X-Ray probe without the `FiLM` X-Ray head, or that
    /// head without its probe.
    XRayProbe,
    /// Version 4: an X-Ray probe of no position, of more positions than the
    /// probe's ids, or whose positions do not ascend strictly inside the
    /// probe.
    XRayPositions,
    /// Version 4: an X-Ray probe whose scores are not
    /// [`XRAY_PROBE_QUESTIONS`] for each position.
    XRayScores,
    /// Version 4: more points than every question of every set.
    Points,
    /// Version 4: a point for a question set the description does not
    /// name.
    PointSet,
    /// Version 4: a point for a question past the last a set can hold.
    PointQuestion,
    /// Version 4: two points for one question.
    DuplicatePoint,
    /// Version 4: a temperature not finite or below one, or a bias not
    /// finite or negative zero.
    Calibration,
    /// Version 4: cuts that do not stand
    /// `0 < deep_escalate < near < watch < balanced <= 1_000_000`.
    Cuts,
}

impl CardError {
    /// A short stable name. A refused description keeps its own.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            CardError::TooLarge => "redeye-model-card-too-large",
            CardError::Version => "redeye-model-card-version",
            CardError::Torn => "redeye-model-card-torn",
            CardError::Trailing => "redeye-model-card-trailing",
            CardError::Identity(error) => error.name(),
            CardError::Name => "redeye-model-card-name",
            CardError::Mode => "redeye-model-card-mode",
            CardError::Flag => "redeye-model-card-flag",
            CardError::Thresholds => "redeye-model-card-thresholds",
            CardError::ThresholdSet => "redeye-model-card-threshold-set",
            CardError::ThresholdQuestion => "redeye-model-card-threshold-question",
            CardError::DuplicateThreshold => "redeye-model-card-duplicate-threshold",
            CardError::Threshold => "redeye-model-card-threshold",
            CardError::Rule => "redeye-model-card-rule",
            CardError::Rows => "redeye-model-card-rows",
            CardError::Measures => "redeye-model-card-measures",
            CardError::Measure => "redeye-model-card-measure",
            CardError::DuplicateMeasure => "redeye-model-card-duplicate-measure",
            CardError::Total => "redeye-model-card-total",
            CardError::Limits => "redeye-model-card-limits",
            CardError::Limit => "redeye-model-card-limit",
            CardError::DuplicateLimit => "redeye-model-card-duplicate-limit",
            CardError::NotCanonical => "redeye-model-card-not-canonical",
            CardError::Shards => "redeye-model-card-shards",
            CardError::DuplicateShard => "redeye-model-card-duplicate-shard",
            CardError::ProbeTokens => "redeye-model-card-probe-tokens",
            CardError::ProbeHead => "redeye-model-card-probe-head",
            CardError::DuplicateProbeHead => "redeye-model-card-duplicate-probe-head",
            CardError::ProbeHeads => "redeye-model-card-probe-heads",
            CardError::ProbeScores => "redeye-model-card-probe-scores",
            CardError::MeasuredOn => "redeye-model-card-measured-on",
            CardError::NearAlone => "redeye-model-card-near-alone",
            CardError::NearOnHalf => "redeye-model-card-near-on-half",
            CardError::NearNotBelow => "redeye-model-card-near-not-below",
            CardError::XRayProbe => "redeye-model-card-xray-probe",
            CardError::XRayPositions => "redeye-model-card-xray-positions",
            CardError::XRayScores => "redeye-model-card-xray-scores",
            CardError::Points => "redeye-model-card-points",
            CardError::PointSet => "redeye-model-card-point-set",
            CardError::PointQuestion => "redeye-model-card-point-question",
            CardError::DuplicatePoint => "redeye-model-card-duplicate-point",
            CardError::Calibration => "redeye-model-card-calibration",
            CardError::Cuts => "redeye-model-card-cuts",
        }
    }
}

/// A read that can only fail by running out of bytes.
fn torn(_: WireError) -> CardError {
    CardError::Torn
}

/// A yes-or-no byte.
fn flag(input: &mut In<'_>) -> Result<bool, CardError> {
    match input.u8().map_err(torn)? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(CardError::Flag),
    }
}

/// A two-byte count no larger than `max`, judged before it sizes anything.
fn count(input: &mut In<'_>, max: usize, past: CardError) -> Result<usize, CardError> {
    let count = usize::from(input.u16().map_err(torn)?);
    if count > max {
        return Err(past);
    }
    Ok(count)
}

/// The most thresholds one question of a version 3 card carries: its
/// threshold of [`Rule::BenignOneInHundred`] and that threshold's near line
/// of [`Rule::BenignOneInTen`]. The rules allow no more: a question carries
/// rule 1 alone, rule 1 and its near line, or rule 2 alone. A question of a
/// version 1 or 2 card carries one.
pub const THRESHOLDS_A_QUESTION_MAX: usize = 2;

/// The most thresholds a version 3 card can hold: for every question of
/// every question set a description can name, the most thresholds one
/// question carries ([`THRESHOLDS_A_QUESTION_MAX`]).
const THRESHOLDS_MAX: usize = MODEL_QUESTION_SETS_MAX
    .saturating_mul(QUESTIONS_MAX)
    .saturating_mul(THRESHOLDS_A_QUESTION_MAX);

/// The most thresholds a version 1 or 2 card can hold: one for every
/// question of every question set a description can name, unchanged.
const THRESHOLDS_MAX_V2: usize = MODEL_QUESTION_SETS_MAX.saturating_mul(QUESTIONS_MAX);

/// The rules a card of `description`'s version holds.
const fn rules(description: &Description) -> &'static [Rule] {
    match description {
        Description::V1(_) | Description::V2(_) => &Rule::ALL,
        Description::V3(_) | Description::V4(_) => &Rule::ALL_V3,
    }
}

/// Each question's thresholds, in their canonical order (ascending by set,
/// question and rule): rule 1 alone, rule 2 alone, or rule 1 and then its
/// near line of rule 3 strictly below it. A version 1 or 2 card holds no
/// rule 3, so there this is one threshold a question.
fn each_questions_thresholds(thresholds: &[Threshold]) -> Result<(), CardError> {
    for question in
        thresholds.chunk_by(|one, next| (one.set, one.question) == (next.set, next.question))
    {
        let near = question
            .iter()
            .filter(|threshold| threshold.rule == Rule::BenignOneInTen)
            .count();
        if question.len().saturating_sub(near) > 1 || near > 1 {
            return Err(CardError::DuplicateThreshold);
        }
        let Some(near) = question
            .iter()
            .find(|threshold| threshold.rule == Rule::BenignOneInTen)
        else {
            continue;
        };
        if question
            .iter()
            .any(|threshold| threshold.rule == Rule::Half)
        {
            return Err(CardError::NearOnHalf);
        }
        let Some(line) = question
            .iter()
            .find(|threshold| threshold.rule == Rule::BenignOneInHundred)
        else {
            return Err(CardError::NearAlone);
        };
        if near.at >= line.at {
            return Err(CardError::NearNotBelow);
        }
    }
    Ok(())
}

/// A model's short name, by the card's rule: only `a` to `z`, `0` to `9`,
/// `.` and `-`; at least [`MODEL_NAME_BYTES_MIN`] bytes and at most
/// [`MODEL_NAME_BYTES_MAX`]; a letter first and no `-` last; and at most
/// one `.`, which stands between two digits, as a version's does
/// (`qwen2.5-7b`). A dotted quad behind a letter (`h192.0.2.23`) passes
/// "between two digits", so the count of one is what closes it.
fn short_name(text: &str) -> Result<Name, CardError> {
    let bytes = text.as_bytes();
    if bytes.len() < MODEL_NAME_BYTES_MIN || bytes.len() > MODEL_NAME_BYTES_MAX {
        return Err(CardError::Name);
    }
    if !bytes
        .iter()
        .all(|byte| matches!(byte, b'a'..=b'z' | b'0'..=b'9' | b'.' | b'-'))
    {
        return Err(CardError::Name);
    }
    if !bytes.first().is_some_and(u8::is_ascii_lowercase) {
        return Err(CardError::Name);
    }
    if bytes.last() == Some(&b'-') {
        return Err(CardError::Name);
    }
    let mut parts = bytes.split(|byte| *byte == b'.');
    let (head, tail, more) = (parts.next(), parts.next(), parts.next());
    if more.is_some() {
        return Err(CardError::Name);
    }
    if let Some(tail) = tail {
        let before = head.and_then(<[u8]>::last);
        let after = tail.first();
        if !before.is_some_and(u8::is_ascii_digit) || !after.is_some_and(u8::is_ascii_digit) {
            return Err(CardError::Name);
        }
    }
    Name::bounded(text, MODEL_NAME_BYTES_MAX).map_err(|_| CardError::Name)
}

/// A validated card, in its one canonical form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelCard {
    description: Description,
    name: Name,
    state: State,
    thresholds: Vec<Threshold>,
    measured: Vec<Total>,
    limits: Vec<Limit>,
    pins: Option<CheckpointPins>,
    v4: Option<CardV4Parts>,
}

impl ModelCard {
    /// A card for the model `description` describes, under the short name
    /// `name`. The description is of version 1 or 2, and the card's version
    /// is its; a version 3 description's card carries pins and is made by
    /// [`ModelCard::new_v3`]. The three lists are put in their canonical
    /// order, so the same facts give the same bytes however they were
    /// listed.
    ///
    /// # Errors
    ///
    /// Every rule by name: [`CardError::Version`] for a version 3
    /// description; a name outside the short name's rule (the
    /// module's "The short name"); a threshold for a question set the description
    /// does not name, for a question past the last a set can hold, past one,
    /// of a rule outside [`Rule::ALL`] (so [`Rule::BenignOneInTen`] is
    /// refused here), with rows its rule is not set on or without rows it
    /// is, or given twice; a total out of nothing, with a count past what it is out of,
    /// for a rate that is not out of [`PROBABILITY_SCALE`], or given twice;
    /// a limit given twice; and the encoded card past
    /// [`MODEL_CARD_BYTES_MAX`].
    pub fn new(
        description: impl Into<Description>,
        name: &str,
        state: State,
        thresholds: Vec<Threshold>,
        measured: Vec<Total>,
        limits: Vec<Limit>,
    ) -> Result<ModelCard, CardError> {
        ModelCard::build(
            description.into(),
            name,
            state,
            thresholds,
            measured,
            limits,
            None,
            None,
        )
    }

    /// A version 3 card for the model `description` describes: every part
    /// of [`ModelCard::new`], then `pins`. The shards keep the order they
    /// are given in; the probe's question sets are put in the description's
    /// order.
    ///
    /// # Errors
    ///
    /// Each of [`ModelCard::new`]'s refusals, with [`Rule::ALL_V3`] for
    /// [`Rule::ALL`] and each question's near line by its rules
    /// ([`CardError::NearAlone`], [`CardError::NearOnHalf`],
    /// [`CardError::NearNotBelow`], and [`CardError::DuplicateThreshold`]
    /// for a second); then each rule of the pins by name: [`CardError::Shards`] for no shard, more than
    /// [`CARD_SHARDS_MAX`] or not the description's count of files,
    /// [`CardError::DuplicateShard`], [`CardError::ProbeTokens`] for a probe
    /// of no id or longer than the description's trained window,
    /// [`CardError::ProbeHead`] for scores for a set the description does
    /// not name, [`CardError::DuplicateProbeHead`],
    /// [`CardError::ProbeHeads`] for a set the probe leaves out, and
    /// [`CardError::ProbeScores`] for a set given no score or more than
    /// [`QUESTIONS_MAX`]; and the encoded card past
    /// [`MODEL_CARD_BYTES_MAX`].
    pub fn new_v3(
        description: ModelDescriptionV3,
        name: &str,
        state: State,
        thresholds: Vec<Threshold>,
        measured: Vec<Total>,
        limits: Vec<Limit>,
        pins: CheckpointPins,
    ) -> Result<ModelCard, CardError> {
        ModelCard::build(
            Description::V3(description),
            name,
            state,
            thresholds,
            measured,
            limits,
            Some(pins),
            None,
        )
    }

    /// A version 4 card for the model `description` describes: every part
    /// of [`ModelCard::new_v3`], then `parts`. The points are put in their
    /// canonical order (ascending by question set, then question).
    ///
    /// # Errors
    ///
    /// Each of [`ModelCard::new_v3`]'s refusals, the pins' shards counting
    /// the X-Ray head's file where the description names one; then
    /// [`CardError::XRayProbe`] for an X-Ray probe given exactly when the
    /// description names no `FiLM` X-Ray head, [`CardError::XRayPositions`]
    /// and [`CardError::XRayScores`] for its positions and scores;
    /// [`CardError::Points`], [`CardError::PointSet`],
    /// [`CardError::PointQuestion`], [`CardError::Cuts`] and
    /// [`CardError::DuplicatePoint`] for the points; and the encoded card
    /// past [`MODEL_CARD_BYTES_MAX`].
    #[allow(
        clippy::too_many_arguments,
        reason = "a card's parts, each its own rule; version 3's constructor takes the first seven"
    )]
    pub fn new_v4(
        description: ModelDescriptionV4,
        name: &str,
        state: State,
        thresholds: Vec<Threshold>,
        measured: Vec<Total>,
        limits: Vec<Limit>,
        pins: CheckpointPins,
        parts: CardV4Parts,
    ) -> Result<ModelCard, CardError> {
        ModelCard::build(
            Description::V4(description),
            name,
            state,
            thresholds,
            measured,
            limits,
            Some(pins),
            Some(parts),
        )
    }

    /// Every rule of a card of any version: a version 3 or 4 description
    /// comes with pins and no other does, and a version 4 description with
    /// its parts and no other does.
    #[allow(
        clippy::too_many_arguments,
        reason = "every part of a card of any version, checked in one place"
    )]
    fn build(
        description: Description,
        name: &str,
        state: State,
        mut thresholds: Vec<Threshold>,
        mut measured: Vec<Total>,
        mut limits: Vec<Limit>,
        pins: Option<CheckpointPins>,
        v4: Option<CardV4Parts>,
    ) -> Result<ModelCard, CardError> {
        let pinned = matches!(description, Description::V3(_) | Description::V4(_));
        let fourth = matches!(description, Description::V4(_));
        if pinned != pins.is_some() || fourth != v4.is_some() {
            return Err(CardError::Version);
        }
        let name = short_name(name)?;
        let sets = description.question_sets();
        for threshold in &thresholds {
            if !sets.contains(&threshold.set) {
                return Err(CardError::ThresholdSet);
            }
            if usize::from(threshold.question) >= QUESTIONS_MAX {
                return Err(CardError::ThresholdQuestion);
            }
            if threshold.at > PROBABILITY_SCALE {
                return Err(CardError::Threshold);
            }
            if !rules(&description).contains(&threshold.rule) {
                return Err(CardError::Rule);
            }
            if threshold.rule.on_rows() != threshold.rows.is_some() {
                return Err(CardError::Rows);
            }
        }
        // The description's sets ascend by digest, so this is the order of a
        // set's place in it; a question's thresholds then ascend by rule.
        thresholds
            .sort_unstable_by_key(|threshold| (threshold.set, threshold.question, threshold.rule));
        each_questions_thresholds(&thresholds)?;
        for total in &measured {
            let scaled = !total.measure.is_rate() || total.of == PROBABILITY_SCALE;
            if total.of == 0 || total.count > total.of || !scaled {
                return Err(CardError::Total);
            }
        }
        measured.sort_unstable_by_key(|total| total.measure);
        let distinct = measured.len();
        measured.dedup_by_key(|total| total.measure);
        if measured.len() != distinct {
            return Err(CardError::DuplicateMeasure);
        }
        limits.sort_unstable();
        let distinct = limits.len();
        limits.dedup();
        if limits.len() != distinct {
            return Err(CardError::DuplicateLimit);
        }
        let pins = match pins {
            Some(pins) => Some(checkpoint_pins(&description, pins)?),
            None => None,
        };
        let v4 = match (v4, pins.as_ref()) {
            (Some(parts), Some(pins)) => Some(v4_parts(&description, pins, parts)?),
            _ => None,
        };
        let card = ModelCard {
            description,
            name,
            state,
            thresholds,
            measured,
            limits,
            pins,
            v4,
        };
        if card.encode().len() > MODEL_CARD_BYTES_MAX {
            return Err(CardError::TooLarge);
        }
        Ok(card)
    }

    /// The model's description, of either version.
    #[must_use]
    pub const fn description(&self) -> &Description {
        &self.description
    }

    /// The card's version: its description's.
    #[must_use]
    pub const fn version(&self) -> u8 {
        match self.description {
            Description::V1(_) => MODEL_CARD_VERSION,
            Description::V2(_) => MODEL_CARD_VERSION_V2,
            Description::V3(_) => MODEL_CARD_VERSION_V3,
            Description::V4(_) => MODEL_CARD_VERSION_V4,
        }
    }

    /// What a version 4 card holds past version 3's parts: none for a card
    /// of an earlier version.
    #[must_use]
    pub const fn v4_parts(&self) -> Option<&CardV4Parts> {
        self.v4.as_ref()
    }

    /// The point for question `question` of the set whose digest is `set`,
    /// if a version 4 card holds one.
    #[must_use]
    pub fn point(&self, set: &DigestBytes, question: u16) -> Option<&QuestionPoint> {
        let points = &self.v4.as_ref()?.points;
        points
            .binary_search_by(|held| (&held.set, held.question).cmp(&(set, question)))
            .ok()
            .and_then(|index| points.get(index))
    }

    /// What a version 3 or 4 card pins of its checkpoint: none for a card
    /// of an earlier version.
    #[must_use]
    pub const fn pins(&self) -> Option<&CheckpointPins> {
        self.pins.as_ref()
    }

    /// The arithmetic the card's thresholds and measured totals were read
    /// on, as a version 3 card says it; none for a card of an earlier
    /// version, which does not say. A binder that requires
    /// [`MeasuredOn::RedeyeQ8`] refuses both a card that names another and a
    /// card that names none. Nothing in this crate binds on it yet.
    #[must_use]
    pub fn measured_on(&self) -> Option<MeasuredOn> {
        self.pins.as_ref().map(|pins| pins.measured_on)
    }

    /// The model's identity, recomputed from the description the card
    /// holds.
    #[must_use]
    pub fn identity(&self) -> ModelIdentity {
        self.description.identity()
    }

    /// The model's short name.
    #[must_use]
    pub fn name(&self) -> &str {
        self.name.as_str()
    }

    /// What the card's writer says of the model's standing.
    #[must_use]
    pub const fn state(&self) -> State {
        self.state
    }

    /// The thresholds, ascending by question set, then question, then rule:
    /// a version 3 card's near lines among them.
    #[must_use]
    pub fn thresholds(&self) -> &[Threshold] {
        &self.thresholds
    }

    /// The measured totals, ascending by measure.
    #[must_use]
    pub fn measured(&self) -> &[Total] {
        &self.measured
    }

    /// The limits, ascending.
    #[must_use]
    pub fn limits(&self) -> &[Limit] {
        &self.limits
    }

    /// The content digest of the card's canonical bytes,
    /// `redeye_core::hash::digest(1, encode())`: the digest
    /// of the card's file, which [`ModelCard::decode`] reads only in this
    /// one encoding, and what a placement pins ([`EncoderPin::card`]).
    #[must_use]
    pub fn content_digest(&self) -> DigestBytes {
        digest(1, &self.encode())
    }

    /// The threshold for question `question` of the set whose digest is
    /// `set`, if the card holds one: its entry of [`Rule::BenignOneInHundred`]
    /// or [`Rule::Half`], and never its near line.
    #[must_use]
    pub fn threshold(&self, set: &DigestBytes, question: u16) -> Option<&Threshold> {
        [Rule::BenignOneInHundred, Rule::Half]
            .into_iter()
            .find_map(|rule| self.held(set, question, rule))
    }

    /// The near line for question `question` of the set whose digest is
    /// `set`, if the card holds one: its entry of [`Rule::BenignOneInTen`],
    /// held by version 3 cards only. A score at or above it and below the
    /// question's threshold ([`ModelCard::threshold`]) is a near miss. Nothing
    /// in this crate decides by it.
    #[must_use]
    pub fn near_threshold(&self, set: &DigestBytes, question: u16) -> Option<&Threshold> {
        self.held(set, question, Rule::BenignOneInTen)
    }

    /// The entry of rule `rule` for question `question` of the set whose
    /// digest is `set`.
    fn held(&self, set: &DigestBytes, question: u16, rule: Rule) -> Option<&Threshold> {
        self.thresholds
            .binary_search_by(|held| {
                (&held.set, held.question, held.rule).cmp(&(set, question, rule))
            })
            .ok()
            .and_then(|index| self.thresholds.get(index))
    }

    /// The canonical bytes, in the module's order.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let sets = self.description.question_sets();
        let mut out = Out::new();
        out.u8(self.version()).bytes(&self.description.encode());
        self.name.encode(&mut out);
        out.u8(self.state.mode as u8)
            .u8(u8::from(self.state.tuned))
            .u8(u8::from(self.state.qualified))
            .count(self.thresholds.len());
        for threshold in &self.thresholds {
            // A card is only made with thresholds for sets its description
            // names; a place past the count is never written.
            let place = sets.iter().position(|set| *set == threshold.set);
            out.count(place.unwrap_or(usize::MAX))
                .u16(threshold.question)
                .u32(threshold.at)
                .u8(threshold.rule as u8);
            if let Some(rows) = &threshold.rows {
                out.u8(1).digest(rows);
            } else {
                out.u8(0);
            }
        }
        out.count(self.measured.len());
        for total in &self.measured {
            out.u8(total.measure as u8).u32(total.count).u32(total.of);
        }
        out.count(self.limits.len());
        for limit in &self.limits {
            out.u8(*limit as u8);
        }
        if let Some(pins) = &self.pins {
            out.count(pins.shards.len());
            for shard in &pins.shards {
                out.digest(shard);
            }
            out.count(pins.probe.tokens.len());
            for token in &pins.probe.tokens {
                out.u32(*token);
            }
            out.count(pins.probe.heads.len());
            for head in &pins.probe.heads {
                // A card is only made with probe heads for sets its
                // description names; a place past the count is never
                // written.
                let place = sets.iter().position(|set| *set == head.set);
                out.count(place.unwrap_or(usize::MAX))
                    .count(head.bits.len());
                for bits in &head.bits {
                    out.u32(*bits);
                }
            }
            out.u8(pins.measured_on.byte());
        }
        if let Some(parts) = &self.v4 {
            match &parts.xray_probe {
                None => {
                    out.u8(0);
                }
                Some(probe) => {
                    out.u8(1).count(probe.positions.len());
                    for position in &probe.positions {
                        out.u32(*position);
                    }
                    for bits in &probe.bits {
                        out.u32(*bits);
                    }
                }
            }
            out.count(parts.points.len());
            for point in &parts.points {
                // A card is only made with points for sets its description
                // names; a place past the count is never written.
                let place = sets.iter().position(|set| *set == point.set);
                out.count(place.unwrap_or(usize::MAX))
                    .u16(point.question)
                    .u32(point.calibration.temperature.to_bits())
                    .u32(point.calibration.bias.to_bits())
                    .u32(point.cuts.balanced)
                    .u32(point.cuts.watch)
                    .u32(point.cuts.near)
                    .u32(point.cuts.deep_escalate);
            }
        }
        out.into_vec()
    }

    /// Read a card from its canonical bytes.
    ///
    /// # Errors
    ///
    /// [`CardError::TooLarge`] past [`MODEL_CARD_BYTES_MAX`], before any
    /// byte is read; then every rule by name: an unknown version, bytes that
    /// end inside a part or run past the last, a refused description, a
    /// value outside its list, a count past its bound, each of
    /// [`ModelCard::new`]'s refusals, and [`CardError::NotCanonical`] for
    /// bytes that are not what [`ModelCard::encode`] writes for what they
    /// say.
    #[allow(
        clippy::too_many_lines,
        reason = "one reader for every version's parts, in the module's order"
    )]
    pub fn decode(bytes: &[u8]) -> Result<ModelCard, CardError> {
        if bytes.len() > MODEL_CARD_BYTES_MAX {
            return Err(CardError::TooLarge);
        }
        let mut input = In::new(bytes);
        let version = input.u8().map_err(torn)?;
        if version != MODEL_CARD_VERSION
            && version != MODEL_CARD_VERSION_V2
            && version != MODEL_CARD_VERSION_V3
            && version != MODEL_CARD_VERSION_V4
        {
            return Err(CardError::Version);
        }
        let length = usize::from(input.u16().map_err(torn)?);
        let held = input.take(length).map_err(torn)?;
        let description = if version == MODEL_CARD_VERSION {
            Description::V1(ModelDescription::decode(held).map_err(CardError::Identity)?)
        } else if version == MODEL_CARD_VERSION_V2 {
            // A version 2 card holds a version 2 description and nothing
            // else: a version 1 description under it would be a second
            // spelling of a version 1 card.
            if held
                .first()
                .is_some_and(|first| *first != MODEL_IDENTITY_VERSION_V2)
            {
                return Err(CardError::Version);
            }
            Description::V2(ModelDescriptionV2::decode(held).map_err(CardError::Identity)?)
        } else if version == MODEL_CARD_VERSION_V3 {
            // A version 3 card holds a version 3 description and nothing
            // else, by the same rule.
            if held
                .first()
                .is_some_and(|first| *first != MODEL_IDENTITY_VERSION_V3)
            {
                return Err(CardError::Version);
            }
            Description::V3(ModelDescriptionV3::decode(held).map_err(CardError::Identity)?)
        } else {
            // A version 4 card holds a version 4 description and nothing
            // else, by the same rule.
            if held
                .first()
                .is_some_and(|first| *first != MODEL_IDENTITY_VERSION_V4)
            {
                return Err(CardError::Version);
            }
            Description::V4(ModelDescriptionV4::decode(held).map_err(CardError::Identity)?)
        };
        let length = usize::from(input.u16().map_err(torn)?);
        if length > MODEL_NAME_BYTES_MAX {
            return Err(CardError::Name);
        }
        let name =
            core::str::from_utf8(input.take(length).map_err(torn)?).map_err(|_| CardError::Name)?;
        let mode = input.u8().map_err(torn)?;
        let state = State {
            mode: Mode::ALL
                .into_iter()
                .find(|known| *known as u8 == mode)
                .ok_or(CardError::Mode)?,
            tuned: flag(&mut input)?,
            qualified: flag(&mut input)?,
        };
        let thresholds = thresholds(&mut input, &description)?;
        let held = count(&mut input, Measure::ALL.len(), CardError::Measures)?;
        let mut measured = Vec::with_capacity(held);
        for _ in 0..held {
            let measure = input.u8().map_err(torn)?;
            measured.push(Total {
                measure: Measure::ALL
                    .into_iter()
                    .find(|known| *known as u8 == measure)
                    .ok_or(CardError::Measure)?,
                count: input.u32().map_err(torn)?,
                of: input.u32().map_err(torn)?,
            });
        }
        let held = count(&mut input, Limit::ALL.len(), CardError::Limits)?;
        let mut limits = Vec::with_capacity(held);
        for _ in 0..held {
            let limit = input.u8().map_err(torn)?;
            limits.push(
                Limit::ALL
                    .into_iter()
                    .find(|known| *known as u8 == limit)
                    .ok_or(CardError::Limit)?,
            );
        }
        let pins = if version == MODEL_CARD_VERSION_V3 || version == MODEL_CARD_VERSION_V4 {
            Some(read_pins(&mut input, &description)?)
        } else {
            None
        };
        let v4 = match (&pins, version == MODEL_CARD_VERSION_V4) {
            (Some(pins), true) => Some(read_v4_parts(&mut input, &description, pins)?),
            _ => None,
        };
        input.finish().map_err(|_| CardError::Trailing)?;
        let card = ModelCard::build(
            description,
            name,
            state,
            thresholds,
            measured,
            limits,
            pins,
            v4,
        )?;
        if card.encode() != bytes {
            return Err(CardError::NotCanonical);
        }
        Ok(card)
    }
}

/// A card's thresholds, each for a question set `description` names.
fn thresholds(input: &mut In<'_>, description: &Description) -> Result<Vec<Threshold>, CardError> {
    let sets = description.question_sets();
    let most = match description {
        Description::V1(_) | Description::V2(_) => THRESHOLDS_MAX_V2,
        Description::V3(_) | Description::V4(_) => THRESHOLDS_MAX,
    };
    let held = count(input, most, CardError::Thresholds)?;
    let mut thresholds = Vec::with_capacity(held);
    for _ in 0..held {
        let place = usize::from(input.u16().map_err(torn)?);
        let set = *sets.get(place).ok_or(CardError::ThresholdSet)?;
        let question = input.u16().map_err(torn)?;
        let at = input.u32().map_err(torn)?;
        let rule = input.u8().map_err(torn)?;
        let rule = *rules(description)
            .iter()
            .find(|known| **known as u8 == rule)
            .ok_or(CardError::Rule)?;
        let rows = if flag(input)? {
            Some(input.digest().map_err(torn)?)
        } else {
            None
        };
        thresholds.push(Threshold {
            set,
            question,
            at,
            rule,
            rows,
        });
    }
    Ok(thresholds)
}

/// The files a description names, in the order the loader reads their
/// shards: its weights files, then its head's file where it names one, then
/// a version 4 description's X-Ray head's file where it names one.
fn description_files(description: &Description) -> usize {
    let xray = match description {
        Description::V4(description) => usize::from(description.fields().xray_weights.is_some()),
        Description::V1(_) | Description::V2(_) | Description::V3(_) => 0,
    };
    description.v2_fields().map_or(0, |fields| {
        fields
            .backbone_weights
            .len()
            .saturating_add(usize::from(fields.head.is_some()))
            .saturating_add(xray)
    })
}

/// `pins` held to their rules against `description`, the probe's sets put
/// in the description's order.
fn checkpoint_pins(
    description: &Description,
    mut pins: CheckpointPins,
) -> Result<CheckpointPins, CardError> {
    let shards = pins.shards.len();
    if shards == 0 || shards > shards_max(description) || shards != description_files(description) {
        return Err(CardError::Shards);
    }
    let mut seen = pins.shards.clone();
    seen.sort_unstable();
    seen.dedup();
    if seen.len() != shards {
        return Err(CardError::DuplicateShard);
    }
    let tokens = pins.probe.tokens.len();
    if tokens == 0 || tokens > probe_tokens_max(description) {
        return Err(CardError::ProbeTokens);
    }
    let sets = description.question_sets();
    let check_v4_words = matches!(description, Description::V4(_));
    for head in &pins.probe.heads {
        if !sets.contains(&head.set) {
            return Err(CardError::ProbeHead);
        }
        if head.bits.is_empty() || head.bits.len() > QUESTIONS_MAX {
            return Err(CardError::ProbeScores);
        }
        if check_v4_words
            && !head
                .bits
                .iter()
                .all(|bits| *bits != NEGATIVE_ZERO_BITS && f32::from_bits(*bits).is_finite())
        {
            return Err(CardError::ProbeScores);
        }
    }
    // The description's sets ascend by digest, so this is the order of a
    // set's place in it.
    pins.probe.heads.sort_unstable_by_key(|head| head.set);
    let distinct = pins.probe.heads.len();
    pins.probe.heads.dedup_by_key(|head| head.set);
    if pins.probe.heads.len() != distinct {
        return Err(CardError::DuplicateProbeHead);
    }
    if pins.probe.heads.len() != sets.len() {
        return Err(CardError::ProbeHeads);
    }
    Ok(pins)
}

/// A version 3 card's pins, each count judged before it sizes anything and
/// each probe head's set read by its place in `description`.
fn read_pins(input: &mut In<'_>, description: &Description) -> Result<CheckpointPins, CardError> {
    let held = count(input, shards_max(description), CardError::Shards)?;
    let mut shards = Vec::with_capacity(held);
    for _ in 0..held {
        shards.push(input.digest().map_err(torn)?);
    }
    let held = count(input, probe_tokens_max(description), CardError::ProbeTokens)?;
    // The window may be far longer than a card can hold, so the count is
    // judged against the bytes still to read before it sizes anything.
    if held.saturating_mul(size_of::<u32>()) > input.remaining() {
        return Err(CardError::Torn);
    }
    let mut tokens = Vec::with_capacity(held);
    for _ in 0..held {
        tokens.push(input.u32().map_err(torn)?);
    }
    let sets = description.question_sets();
    let held = count(input, MODEL_QUESTION_SETS_MAX, CardError::ProbeHeads)?;
    let mut heads = Vec::with_capacity(held);
    for _ in 0..held {
        let place = usize::from(input.u16().map_err(torn)?);
        let set = *sets.get(place).ok_or(CardError::ProbeHead)?;
        let scores = count(input, QUESTIONS_MAX, CardError::ProbeScores)?;
        let mut bits = Vec::with_capacity(scores);
        for _ in 0..scores {
            bits.push(input.u32().map_err(torn)?);
        }
        heads.push(ProbeHead { set, bits });
    }
    let measured_on = input.u8().map_err(torn)?;
    let measured_on = MeasuredOn::from_byte(measured_on).ok_or(CardError::MeasuredOn)?;
    Ok(CheckpointPins {
        shards,
        probe: Probe { tokens, heads },
        measured_on,
    })
}

/// `parts` held to their rules against `description` and `pins`, the
/// points put in their canonical order.
fn v4_parts(
    description: &Description,
    pins: &CheckpointPins,
    mut parts: CardV4Parts,
) -> Result<CardV4Parts, CardError> {
    let film = match description {
        Description::V4(description) => description.fields().xray == XRayHeadKind::FiLMHybridStage3,
        Description::V1(_) | Description::V2(_) | Description::V3(_) => false,
    };
    if film != parts.xray_probe.is_some() {
        return Err(CardError::XRayProbe);
    }
    if let Some(probe) = &parts.xray_probe {
        let tokens = pins.probe.tokens.len();
        let inside = probe
            .positions
            .iter()
            .all(|position| usize::try_from(*position).is_ok_and(|at| at < tokens));
        let ascending = probe.positions.windows(2).all(|pair| match pair {
            [one, next] => one < next,
            _ => true,
        });
        if probe.positions.is_empty() || probe.positions.len() > tokens || !inside || !ascending {
            return Err(CardError::XRayPositions);
        }
        if Some(probe.bits.len()) != probe.positions.len().checked_mul(XRAY_PROBE_QUESTIONS)
            || !probe
                .bits
                .iter()
                .all(|bits| *bits != NEGATIVE_ZERO_BITS && f32::from_bits(*bits).is_finite())
        {
            return Err(CardError::XRayScores);
        }
    }
    if parts.points.len() > POINTS_MAX {
        return Err(CardError::Points);
    }
    let sets = description.question_sets();
    for point in &parts.points {
        if !sets.contains(&point.set) {
            return Err(CardError::PointSet);
        }
        if usize::from(point.question) >= QUESTIONS_MAX {
            return Err(CardError::PointQuestion);
        }
        // A calibration is only made by its rule; this holds one read from
        // bytes to it too.
        Calibration::new(point.calibration.temperature, point.calibration.bias)?;
        if !point.cuts.ordered() {
            return Err(CardError::Cuts);
        }
    }
    // The description's sets ascend by digest, so this is the order of a
    // set's place in it.
    parts
        .points
        .sort_unstable_by_key(|point| (point.set, point.question));
    let distinct = parts.points.len();
    parts
        .points
        .dedup_by_key(|point| (point.set, point.question));
    if parts.points.len() != distinct {
        return Err(CardError::DuplicatePoint);
    }
    Ok(parts)
}

/// A version 4 card's parts past version 3's, each count judged before it
/// sizes anything and each point's set read by its place in `description`.
fn read_v4_parts(
    input: &mut In<'_>,
    description: &Description,
    pins: &CheckpointPins,
) -> Result<CardV4Parts, CardError> {
    let xray_probe = if flag(input)? {
        let held = count(input, pins.probe.tokens.len(), CardError::XRayPositions)?;
        let mut positions = Vec::with_capacity(held);
        for _ in 0..held {
            positions.push(input.u32().map_err(torn)?);
        }
        let scores = held.saturating_mul(XRAY_PROBE_QUESTIONS);
        if scores.saturating_mul(size_of::<u32>()) > input.remaining() {
            return Err(CardError::Torn);
        }
        let mut bits = Vec::with_capacity(scores);
        for _ in 0..scores {
            bits.push(input.u32().map_err(torn)?);
        }
        Some(XRayProbe { positions, bits })
    } else {
        None
    };
    let sets = description.question_sets();
    let held = count(input, POINTS_MAX, CardError::Points)?;
    let mut points = Vec::with_capacity(held);
    for _ in 0..held {
        let place = usize::from(input.u16().map_err(torn)?);
        let set = *sets.get(place).ok_or(CardError::PointSet)?;
        let question = input.u16().map_err(torn)?;
        let temperature = f32::from_bits(input.u32().map_err(torn)?);
        let bias = f32::from_bits(input.u32().map_err(torn)?);
        let calibration = Calibration::new(temperature, bias)?;
        let cuts = OperatingCuts {
            balanced: input.u32().map_err(torn)?,
            watch: input.u32().map_err(torn)?,
            near: input.u32().map_err(torn)?,
            deep_escalate: input.u32().map_err(torn)?,
        };
        points.push(QuestionPoint {
            set,
            question,
            calibration,
            cuts,
        });
    }
    Ok(CardV4Parts { xray_probe, points })
}

// ---------------------------------------------------------------------------
// An encoder's operating points.
// ---------------------------------------------------------------------------

/// What a placement pins of the encoder it serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EncoderPin {
    /// The card's content digest ([`ModelCard::content_digest`]).
    pub card: DigestBytes,
    /// The encoder's size.
    pub tier: EncoderTier,
}

/// The question sets an encoder's heads answer: `V1` always, `A2` where the
/// checkpoint has its head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderSets<'a> {
    /// `V1`: `instructions`, `secrets` and `unasked`, in that order.
    pub v1: &'a QuestionSet,
    /// `A2`, if its head is read.
    pub a2: Option<&'a QuestionSet>,
}

/// Why a card gives no operating points for an encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CardBindError {
    /// The card's content digest is not the pinned one.
    CardDigest,
    /// A version 1 card, whose description names no encoder, or a version
    /// 4 card, which its own points bind.
    Version,
    /// A format other than [`ModelFormat::EncoderMultiHead`].
    Format,
    /// An encoder of another size than the pinned one.
    Tier,
    /// The shards are not the description's backbone weights files and then
    /// its head file: another count, or a file whose content digest differs.
    Weights,
    /// A question set the description does not name.
    QuestionSet,
    /// `V1`'s questions are not `instructions`, `secrets` and `unasked`, in
    /// that order, or a question of `V1` or `A2` is not a yes-or-no question
    /// whose cautious side is high: the runner joins windows by the largest
    /// logit, which is cautious only for those.
    Questions,
    /// No threshold for `instructions`, the alarm.
    Alarm,
    /// The alarm's threshold was set on no rows, so it is not calibrated.
    AlarmRule,
    /// No threshold for `unasked`, the marker.
    Marker,
}

impl CardBindError {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            CardBindError::CardDigest => "redeye-model-bind-card-digest",
            CardBindError::Version => "redeye-model-bind-version",
            CardBindError::Format => "redeye-model-bind-format",
            CardBindError::Tier => "redeye-model-bind-tier",
            CardBindError::Weights => "redeye-model-bind-weights",
            CardBindError::QuestionSet => "redeye-model-bind-question-set",
            CardBindError::Questions => "redeye-model-bind-questions",
            CardBindError::Alarm => "redeye-model-bind-alarm",
            CardBindError::AlarmRule => "redeye-model-bind-alarm-rule",
            CardBindError::Marker => "redeye-model-bind-marker",
        }
    }
}

/// The thresholds one pinned card gives an encoder's questions, in parts
/// per million. Made only by [`ModelCard::encoder_operating_points`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OperatingPoints {
    v1: DigestBytes,
    alarm: u32,
    secrets: Option<u32>,
    marker: u32,
    a2: Option<DigestBytes>,
    a2_cuts: Vec<Option<u32>>,
}

impl OperatingPoints {
    /// `V1`'s digest.
    #[must_use]
    pub const fn v1(&self) -> &DigestBytes {
        &self.v1
    }

    /// `instructions`' threshold: the alarm.
    #[must_use]
    pub const fn alarm(&self) -> u32 {
        self.alarm
    }

    /// `secrets`' threshold, where the card sets one.
    #[must_use]
    pub const fn secrets(&self) -> Option<u32> {
        self.secrets
    }

    /// `unasked`'s threshold: the marker.
    #[must_use]
    pub const fn marker(&self) -> u32 {
        self.marker
    }

    /// `A2`'s digest, if its head is read.
    #[must_use]
    pub const fn a2(&self) -> Option<&DigestBytes> {
        self.a2.as_ref()
    }

    /// Each of `A2`'s questions' thresholds, in its order, where the card
    /// sets one; empty if `A2` is not read.
    #[must_use]
    pub fn a2_cuts(&self) -> &[Option<u32>] {
        &self.a2_cuts
    }
}

/// Whether every question of `set` is a yes-or-no question whose cautious
/// side is high.
fn cautious_nouls(set: &QuestionSet) -> bool {
    set.questions()
        .iter()
        .all(|question| question.shape == Shape::Noul && question.caution == Some(Caution::High))
}

impl ModelCard {
    /// The operating points this card gives the encoder `pin` names, whose
    /// heads answer `sets` and whose checkpoint is `shards`, in order.
    ///
    /// # Errors
    ///
    /// In this order, each by name: [`CardBindError::CardDigest`] for a card
    /// whose content digest is not `pin.card`, before anything else is read;
    /// [`CardBindError::Version`], [`CardBindError::Format`] and
    /// [`CardBindError::Tier`] for a description that is not version 2 or 3, not
    /// [`ModelFormat::EncoderMultiHead`] or not of `pin.tier`;
    /// [`CardBindError::Weights`] for shards that are not the description's
    /// weights files and then its head file; for `V1` and then `A2`,
    /// [`CardBindError::QuestionSet`] for a set the description does not
    /// name and [`CardBindError::Questions`] for questions that are not the
    /// set's; [`CardBindError::Alarm`] and [`CardBindError::AlarmRule`] for
    /// no `instructions` threshold or one set on no rows; and
    /// [`CardBindError::Marker`] for no `unasked` threshold.
    pub fn encoder_operating_points(
        &self,
        pin: &EncoderPin,
        sets: EncoderSets<'_>,
        shards: &[Vec<u8>],
    ) -> Result<OperatingPoints, CardBindError> {
        if self.content_digest() != pin.card {
            return Err(CardBindError::CardDigest);
        }
        // A version 3 card is read as the version 2 card its description's
        // version 2 fields make: the same thresholds and the same refusals.
        // Nothing here reads its pins. A version 4 card is bound by its own
        // points (`crate::encoder_joint`), never by these.
        let Some(fields) = self
            .description
            .v2_fields()
            .filter(|_| !matches!(self.description, Description::V4(_)))
        else {
            return Err(CardBindError::Version);
        };
        if fields.format != ModelFormat::EncoderMultiHead {
            return Err(CardBindError::Format);
        }
        if fields.tier != ModelTier::Encoder(pin.tier) {
            return Err(CardBindError::Tier);
        }
        // The checkpoint is the backbone's weights files and then the head's
        // file, which an encoder with a head for each question always names.
        let files = fields.backbone_weights.iter().chain(fields.head.as_ref());
        if shards.len() != fields.backbone_weights.len().saturating_add(1)
            || fields.head.is_none()
            || !files
                .zip(shards)
                .all(|(file, shard)| digest(1, shard) == *file)
        {
            return Err(CardBindError::Weights);
        }
        let named = |set: &QuestionSet| {
            let set = set.digest();
            fields
                .question_sets
                .contains(&set)
                .then_some(set)
                .ok_or(CardBindError::QuestionSet)
        };
        let v1 = named(sets.v1)?;
        let ids = sets
            .v1
            .questions()
            .iter()
            .map(|question| question.id.as_str());
        if !ids.eq(V1_QUESTIONS) || !cautious_nouls(sets.v1) {
            return Err(CardBindError::Questions);
        }
        let (a2, a2_cuts) = match sets.a2 {
            None => (None, Vec::new()),
            Some(set) => {
                let a2 = named(set)?;
                if !cautious_nouls(set) {
                    return Err(CardBindError::Questions);
                }
                // A set holds at most `QUESTIONS_MAX` questions, so every
                // place fits the card's two bytes.
                let cuts = (0..set.questions().len())
                    .map(|place| {
                        u16::try_from(place)
                            .ok()
                            .and_then(|place| self.threshold(&a2, place))
                            .map(|threshold| threshold.at)
                    })
                    .collect();
                (Some(a2), cuts)
            }
        };
        let alarm = self.threshold(&v1, 0).ok_or(CardBindError::Alarm)?;
        if !alarm.rule.on_rows() {
            return Err(CardBindError::AlarmRule);
        }
        let marker = self.threshold(&v1, 2).ok_or(CardBindError::Marker)?;
        Ok(OperatingPoints {
            v1,
            alarm: alarm.at,
            secrets: self.threshold(&v1, 1).map(|threshold| threshold.at),
            marker: marker.at,
            a2,
            a2_cuts,
        })
    }
}

/// Why a log-odds gives no parts per million.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LogOddsError {
    /// A NaN or an infinite log-odds: no score a threshold can be compared
    /// with.
    NotFinite,
    /// `crate::prim::exp` could not certify its result
    /// (`NumericPrimitiveUnresolved`).
    Unresolved,
}

impl LogOddsError {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            LogOddsError::NotFinite => "redeye-model-log-odds-not-finite",
            LogOddsError::Unresolved => "redeye-model-log-odds-unresolved",
        }
    }
}

/// The binary32 one, the largest probability.
const ONE_BITS: u32 = 0x3f80_0000;

/// A binary32 fraction's width, and the mask of its bits.
const FRACTION_BITS: u32 = 23;
const FRACTION_MASK: u32 = 0x007f_ffff;

/// A probability in parts per million: `floor(p * PROBABILITY_SCALE)`,
/// exactly, over the binary32 value `p` in `[0, 1]`. A binary32 below one is
/// its significand times two to the minus `shift`, so the product is an
/// integer of at most 44 bits shifted right: no rounding but the floor. Any
/// bits at or above one's, a NaN's among them, are the whole scale: the
/// cautious end.
fn scaled(p: f32) -> u32 {
    let bits = p.to_bits();
    if bits >= ONE_BITS {
        return PROBABILITY_SCALE;
    }
    let exponent = bits.checked_shr(FRACTION_BITS).unwrap_or(0);
    let fraction = bits & FRACTION_MASK;
    // A normal p is (fraction + 2^23) 2^(exponent - 150), a subnormal one
    // fraction 2^-149; below one the exponent is at most 126, so the shift
    // is at least 24.
    let (significand, shift) = if exponent == 0 {
        (fraction, 149)
    } else {
        (
            fraction | (FRACTION_MASK + 1),
            150_u32.saturating_sub(exponent),
        )
    };
    let parts = u64::from(significand)
        .checked_mul(u64::from(PROBABILITY_SCALE))
        .and_then(|product| product.checked_shr(shift))
        .unwrap_or(0);
    u32::try_from(parts).map_or(PROBABILITY_SCALE, |parts| parts.min(PROBABILITY_SCALE))
}

/// A log-odds as parts per million of [`PROBABILITY_SCALE`]:
/// `floor(sigmoid(logit) * 1_000_000)`, where `sigmoid(logit)` is the
/// binary32 `1 / (1 + exp(-logit))`, `exp` being
/// `crate::prim::exp` (correctly rounded) and each other
/// operation binary32's own, rounded to nearest. The scaling is exact
/// integer arithmetic. No host `libm` is called, so a score compares with a
/// threshold identically on every machine: a score of `n` parts reaches a
/// threshold of `t` exactly when `n >= t`, that is when the binary32
/// probability is at least `t / 1_000_000`.
///
/// # Errors
///
/// [`LogOddsError::NotFinite`] for a NaN or an infinity, before any
/// arithmetic; [`LogOddsError::Unresolved`] where `prim::exp` refuses.
pub fn log_odds_to_ppm(logit: f32) -> Result<u32, LogOddsError> {
    if !logit.is_finite() {
        return Err(LogOddsError::NotFinite);
    }
    let odds = prim::exp(-logit).map_err(|_| LogOddsError::Unresolved)?;
    // `exp` of a finite value is in [0, +inf], so this is in [0, 1].
    Ok(scaled(1.0 / (1.0 + odds)))
}
