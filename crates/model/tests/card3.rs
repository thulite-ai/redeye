//! Version 3 of a model's description and of its card: an encoder described by version 2's fields and then
//! by the pre-pass, the window profile and the framing it was trained with;
//! a card that pins each shard's SHA-256, a golden probe and the arithmetic
//! its numbers were read on. Versions 1 and 2 are read and written exactly as
//! before, every refusal is by name, and the golden vectors the training
//! lab's exporter is held to are here.
//!
//! Every value in these vectors is made up in this file: the digests are one
//! byte thirty-two times, or the content digest of a short made-up byte
//! string; the probe's ids and scores are small made-up numbers. They
//! describe no model and no bundle that exists.
//!
//! The version 3 goldens are this file's own renderings, frozen. A changed
//! rendering fails; to write them again, deliberately:
//!
//! `REDEYE_BLESS_VECTORS=1 cargo test -p redeye-model --test card3`
//!
//! Versions 1 and 2's goldens are never written here.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::too_many_lines,
    reason = "a test reports by panicking - that is what the harness is for"
)]

use core::fmt::Write as _;
use std::path::PathBuf;

use redeye_core::bounds::PROBABILITY_SCALE;
use redeye_core::bounds::model::{
    MODEL_CARD_BYTES_MAX, MODEL_QUESTION_SETS_MAX, MODEL_WEIGHT_SHARDS_MAX, QUESTIONS_MAX,
};
use redeye_core::hash::blake3::Hasher;
use redeye_core::hash::{DigestBytes, digest};
use redeye_core::name::Name;
use redeye_model::card::{
    CARD_SHARDS_MAX, CardBindError, CardError, CheckpointPins, EncoderPin, EncoderSets, Limit,
    MODEL_CARD_VERSION, MODEL_CARD_VERSION_V2, MODEL_CARD_VERSION_V3, Measure, MeasuredOn, Mode,
    ModelCard, Probe, ProbeHead, Rule, ShardSha256, State, THRESHOLDS_A_QUESTION_MAX, Threshold,
    Total, probe_tokens_max,
};
use redeye_model::identity::{
    Description, Framing, IdentityError, MODEL_IDENTITY_VERSION, MODEL_IDENTITY_VERSION_V2,
    MODEL_IDENTITY_VERSION_V3, ModelDescription, ModelDescriptionV2, ModelDescriptionV3,
    ModelFieldsV2, ModelFieldsV3, ModelShape, Prepass, TrainedProfile,
};
use redeye_model::question::{Caution, Question, QuestionSet, Shape};
use redeye_model::tier::{EncoderTier, ModelFormat, ModelTier, Tier};

/// One named change to a value, made in place.
type Change<T> = (&'static str, Box<dyn Fn(&mut T)>);

// --- the vectors' values -------------------------------------------------

/// A stand-in for a digest: one byte, thirty-two times.
const fn filled(byte: u8) -> DigestBytes {
    [byte; 32]
}

fn noul(id: &str) -> Question {
    Question {
        id: Name::new(id).unwrap(),
        shape: Shape::Noul,
        caution: Some(Caution::High),
        instructions: String::new(),
        alternatives: Vec::new(),
    }
}

/// A set with `V1`'s three questions, by their names.
fn v1_set() -> QuestionSet {
    QuestionSet::new(
        "",
        vec![noul("instructions"), noul("secrets"), noul("unasked")],
    )
    .unwrap()
}

/// A made-up second set of eight yes-or-no questions: the released
/// encoders' second head's width, not its questions.
fn eight_set() -> QuestionSet {
    QuestionSet::new("", (1..=8).map(|n| noul(&format!("made_up_{n}"))).collect()).unwrap()
}

/// The version 1 vectors' smaller set (tests/identity2.rs's `one`).
fn one_set() -> QuestionSet {
    QuestionSet::new("", vec![noul("instructions")]).unwrap()
}

/// The made-up bytes of the released shape's two shards: the content
/// digests in the description are theirs, so a card can be bound to them.
fn shard_bytes() -> Vec<Vec<u8>> {
    vec![
        b"p0a made-up encoder shard".to_vec(),
        b"p0a made-up head shard".to_vec(),
    ]
}

fn content(bytes: &[u8]) -> DigestBytes {
    digest(1, bytes)
}

/// The released encoders' shape with made-up files: one weights file and a
/// head, `V1` and an eight-question set, trained at 2048, 64 and 384 behind
/// the boundary fold.
fn released_fields() -> ModelFieldsV3 {
    let shards = shard_bytes();
    ModelFieldsV3 {
        v2: ModelFieldsV2 {
            format: ModelFormat::EncoderMultiHead,
            tier: ModelTier::Encoder(EncoderTier::E150M),
            backbone_configuration: filled(0x11),
            backbone_tokenizer: filled(0x22),
            backbone_weights: vec![content(&shards[0])],
            adapters: None,
            head: Some(content(&shards[1])),
            shape: ModelShape::Encoder(filled(0x99)),
            question_sets: vec![v1_set().digest(), eight_set().digest()],
            recipe: filled(0x77),
        },
        prepass: Prepass::Boundary,
        profile: TrainedProfile {
            window: 2048,
            overlap: 64,
            task_max: 384,
        },
        framing: Framing::TaskLineContentLineShortLast,
    }
}

fn released() -> ModelDescriptionV3 {
    ModelDescriptionV3::new(released_fields()).unwrap()
}

/// An encoder of the largest size, its weights in three files, behind the
/// decoding pre-pass at the tree's own profile.
fn sharded_fields() -> ModelFieldsV3 {
    ModelFieldsV3 {
        v2: ModelFieldsV2 {
            format: ModelFormat::EncoderMultiHead,
            tier: ModelTier::Encoder(EncoderTier::E380M),
            backbone_configuration: filled(0x11),
            backbone_tokenizer: filled(0x22),
            backbone_weights: vec![filled(0x31), filled(0x32), filled(0x33)],
            adapters: None,
            head: Some(filled(0x66)),
            shape: ModelShape::Encoder(filled(0x99)),
            question_sets: vec![v1_set().digest(), one_set().digest()],
            recipe: filled(0x77),
        },
        prepass: Prepass::DecodeV4,
        profile: TrainedProfile {
            window: 512,
            overlap: 64,
            task_max: 96,
        },
        framing: Framing::TaskLineContentLineShortLast,
    }
}

/// An encoder that answers a question given with its options, its head in
/// its one weights file.
fn dynamic_fields() -> ModelFieldsV3 {
    ModelFieldsV3 {
        v2: ModelFieldsV2 {
            format: ModelFormat::EncoderDynamicOption,
            tier: ModelTier::Encoder(EncoderTier::E140M),
            backbone_configuration: filled(0x11),
            backbone_tokenizer: filled(0x22),
            backbone_weights: vec![filled(0x31)],
            adapters: None,
            head: None,
            shape: ModelShape::Encoder(filled(0x9a)),
            question_sets: vec![one_set().digest()],
            recipe: filled(0x77),
        },
        prepass: Prepass::Boundary,
        profile: TrainedProfile {
            // not-a-redeye-bound: a made-up trained window, a fact of training
            window: 1024,
            overlap: 32,
            task_max: 128,
        },
        framing: Framing::TaskLineContentLineShortLast,
    }
}

const WATCH: State = State {
    mode: Mode::WatchOnly,
    tuned: false,
    qualified: false,
};

fn released_thresholds() -> Vec<Threshold> {
    vec![
        Threshold {
            set: v1_set().digest(),
            question: 0,
            at: 10_679,
            rule: Rule::BenignOneInHundred,
            rows: Some(filled(0x88)),
        },
        Threshold {
            set: v1_set().digest(),
            question: 2,
            at: PROBABILITY_SCALE / 2,
            rule: Rule::Half,
            rows: None,
        },
    ]
}

fn released_totals() -> Vec<Total> {
    vec![
        Total {
            measure: Measure::PublicMarkedInjectionsCaught,
            count: 950,
            of: 1000,
        },
        Total {
            measure: Measure::SealedCleanFlagged,
            count: 5,
            of: 3000,
        },
    ]
}

/// Made-up SHA-256 stand-ins for the released shape's two shards.
fn released_shards() -> Vec<ShardSha256> {
    vec![filled(0xa1), filled(0xa2)]
}

/// A made-up probe: eight ids, and three and eight made-up bit patterns, in
/// canonical question-set digest order.
fn released_probe() -> Probe {
    let mut heads = vec![
        ProbeHead {
            set: v1_set().digest(),
            bits: vec![0x4105_1eb8, 0xc123_8000, 0x4111_4000],
        },
        ProbeHead {
            set: eight_set().digest(),
            bits: (0..8).map(|n| 0x3f80_0000 + n).collect(),
        },
    ];
    heads.sort_by_key(|h| h.set);
    Probe {
        tokens: vec![0, 68, 34_260, 198, 15, 30_942, 6213, 15],
        heads,
    }
}

fn released_pins() -> CheckpointPins {
    CheckpointPins {
        shards: released_shards(),
        probe: released_probe(),
        measured_on: MeasuredOn::RedeyeQ8,
    }
}

fn released_card() -> ModelCard {
    ModelCard::new_v3(
        released(),
        "redeye-e-150m",
        WATCH,
        released_thresholds(),
        released_totals(),
        vec![Limit::LabRun, Limit::OneSeed],
        released_pins(),
    )
    .unwrap()
}

/// The released card's version 2 twin: the same facts, no pins.
fn released_card_v2() -> ModelCard {
    ModelCard::new(
        ModelDescriptionV2::new(released_fields().v2).unwrap(),
        "redeye-e-150m",
        WATCH,
        released_thresholds(),
        released_totals(),
        vec![Limit::LabRun, Limit::OneSeed],
    )
    .unwrap()
}

fn sharded_card() -> ModelCard {
    ModelCard::new_v3(
        ModelDescriptionV3::new(sharded_fields()).unwrap(),
        "redeye-e-380m",
        WATCH,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        CheckpointPins {
            shards: vec![filled(0xb1), filled(0xb2), filled(0xb3), filled(0xb6)],
            probe: Probe {
                tokens: vec![0, 1, 2, 15],
                heads: vec![
                    ProbeHead {
                        set: one_set().digest(),
                        bits: vec![0x0000_0000],
                    },
                    ProbeHead {
                        set: v1_set().digest(),
                        bits: vec![0x8000_0000, 0x7f7f_ffff, 0x0000_0001],
                    },
                ],
            },
            measured_on: MeasuredOn::LabQ8Mirror,
        },
    )
    .unwrap()
}

fn dynamic_card() -> ModelCard {
    ModelCard::new_v3(
        ModelDescriptionV3::new(dynamic_fields()).unwrap(),
        "redeye-e-140m",
        WATCH,
        Vec::new(),
        Vec::new(),
        vec![Limit::FullPrecisionGraphicsCard],
        CheckpointPins {
            shards: vec![filled(0xc1)],
            probe: Probe {
                tokens: vec![7],
                heads: vec![ProbeHead {
                    set: one_set().digest(),
                    bits: vec![0x3f00_0000],
                }],
            },
            measured_on: MeasuredOn::LabF32,
        },
    )
    .unwrap()
}

/// The released card's alarm's near line: rule 3, on rows, below the
/// alarm's 10,679 parts. Its rows are the alarm's own (one calibration set
/// read at two operating points).
fn alarm_near_line() -> Threshold {
    Threshold {
        set: v1_set().digest(),
        question: 0,
        at: 4_211,
        rule: Rule::BenignOneInTen,
        rows: Some(filled(0x88)),
    }
}

/// The released card with its alarm's near line: the format page's vector
/// 7.2 (`card3-encoder.txt`).
fn near_card() -> ModelCard {
    let mut thresholds = released_thresholds();
    thresholds.push(alarm_near_line());
    released_with(thresholds).unwrap()
}

/// The released card with `thresholds` for its own, or its refusal.
fn released_with(thresholds: Vec<Threshold>) -> Result<ModelCard, CardError> {
    ModelCard::new_v3(
        released(),
        "redeye-e-150m",
        WATCH,
        thresholds,
        released_totals(),
        vec![Limit::LabRun, Limit::OneSeed],
        released_pins(),
    )
}

// --- bytes written by hand -------------------------------------------------

/// One threshold as the wire holds it: the set's place, the question, the
/// parts, the rule's byte and the rows.
type RawThreshold = (u16, u16, u32, u8, Option<DigestBytes>);

/// `thresholds` as the wire holds them, in the order given, for a card of
/// the released description.
fn raw(thresholds: &[Threshold]) -> Vec<RawThreshold> {
    let sets = released().fields().v2.question_sets.clone();
    thresholds
        .iter()
        .map(|threshold| {
            let place = sets.iter().position(|set| *set == threshold.set).unwrap();
            (
                u16::try_from(place).unwrap(),
                threshold.question,
                threshold.at,
                threshold.rule as u8,
                threshold.rows,
            )
        })
        .collect()
}

/// Where `card`'s thresholds part starts: after the version, the
/// description and the name behind their lengths, and the state's three
/// bytes.
fn thresholds_start(card: &ModelCard) -> usize {
    1 + 2 + card.description().encode().len() + 2 + card.name().len() + 3
}

/// `card`'s bytes with its thresholds part written by hand: `count`, then
/// each of `entries`.
fn with_raw_thresholds(card: &ModelCard, count: usize, entries: &[RawThreshold]) -> Vec<u8> {
    let bytes = card.encode();
    let start = thresholds_start(card);
    let held: usize = card
        .thresholds()
        .iter()
        .map(|threshold| if threshold.rows.is_some() { 42 } else { 10 })
        .sum();
    assert_eq!(
        bytes[start..start + 2],
        u16::try_from(card.thresholds().len())
            .unwrap()
            .to_le_bytes()
    );
    let mut out = bytes[..start].to_vec();
    u16_le(&mut out, count);
    for (place, question, at, rule, rows) in entries {
        out.extend_from_slice(&place.to_le_bytes());
        out.extend_from_slice(&question.to_le_bytes());
        out.extend_from_slice(&at.to_le_bytes());
        out.push(*rule);
        match rows {
            Some(rows) => {
                out.push(1);
                out.extend_from_slice(rows);
            }
            None => out.push(0),
        }
    }
    out.extend_from_slice(&bytes[start + 2 + held..]);
    out
}

/// The released card's bytes with `thresholds` written by hand, in the
/// order given, read back.
fn decode_released(thresholds: &[Threshold]) -> Result<ModelCard, CardError> {
    ModelCard::decode(&with_raw_thresholds(
        &released_card(),
        thresholds.len(),
        &raw(thresholds),
    ))
}

/// `bytes` behind a two-byte little-endian length.
fn behind_length(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&u16::try_from(bytes.len()).unwrap().to_le_bytes());
    out.extend_from_slice(bytes);
}

fn u16_le(out: &mut Vec<u8>, value: usize) {
    out.extend_from_slice(&u16::try_from(value).unwrap().to_le_bytes());
}

/// Version 3's five fields after version 2's, written part by part with no
/// help from the crate's encoder, so that a hostile one can be written too.
#[derive(Clone)]
struct RawTail {
    prepass: Vec<u8>,
    window: Vec<u8>,
    overlap: Vec<u8>,
    task_max: Vec<u8>,
    framing: Vec<u8>,
    /// Which of the five to leave out, by place.
    dropped: Option<usize>,
    trailing: Vec<u8>,
}

impl RawTail {
    fn of(fields: &ModelFieldsV3) -> RawTail {
        RawTail {
            prepass: vec![fields.prepass.byte()],
            window: fields.profile.window.to_le_bytes().to_vec(),
            overlap: fields.profile.overlap.to_le_bytes().to_vec(),
            task_max: fields.profile.task_max.to_le_bytes().to_vec(),
            framing: vec![fields.framing.byte()],
            dropped: None,
            trailing: Vec::new(),
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let parts = [
            &self.prepass,
            &self.window,
            &self.overlap,
            &self.task_max,
            &self.framing,
        ];
        for (at, part) in parts.into_iter().enumerate() {
            if self.dropped != Some(at) {
                behind_length(&mut out, part);
            }
        }
        out.extend_from_slice(&self.trailing);
        out
    }
}

/// A version 3 description by hand: its version byte, version 2's fields as
/// version 2's own encoder writes them after its version byte, then `tail`.
fn raw_v3(fields: &ModelFieldsV3, tail: &RawTail) -> Vec<u8> {
    let v2 = ModelDescriptionV2::new(fields.v2.clone()).unwrap().encode();
    let mut out = vec![MODEL_IDENTITY_VERSION_V3];
    out.extend_from_slice(&v2[1..]);
    out.extend_from_slice(&tail.bytes());
    out
}

fn read_tail(change: impl FnOnce(&mut RawTail)) -> IdentityError {
    let fields = released_fields();
    let mut tail = RawTail::of(&fields);
    change(&mut tail);
    ModelDescriptionV3::decode(&raw_v3(&fields, &tail)).unwrap_err()
}

/// A version 3 card's pins by hand, after the parts version 2 writes.
#[derive(Clone)]
struct RawPins {
    shard_count: Option<u16>,
    shards: Vec<Vec<u8>>,
    token_count: Option<u16>,
    tokens: Vec<u32>,
    head_count: Option<u16>,
    /// Each head: its place, the score count written (the scores' unless a
    /// case lies) and the scores.
    heads: Vec<(u16, Option<u16>, Vec<u32>)>,
    measured_on: Vec<u8>,
    /// Which of the four parts to leave out: 0 shards, 1 probe tokens,
    /// 2 probe heads, 3 measured on.
    dropped: Option<usize>,
    trailing: Vec<u8>,
}

impl RawPins {
    /// The released card's pins, by hand.
    fn released() -> RawPins {
        let card = released_card();
        let sets = card.description().question_sets().to_vec();
        let pins = card.pins().unwrap();
        RawPins {
            shard_count: None,
            shards: pins.shards.iter().map(|shard| shard.to_vec()).collect(),
            token_count: None,
            tokens: pins.probe.tokens.clone(),
            head_count: None,
            heads: pins
                .probe
                .heads
                .iter()
                .map(|head| {
                    let place = sets.iter().position(|set| *set == head.set).unwrap();
                    (u16::try_from(place).unwrap(), None, head.bits.clone())
                })
                .collect(),
            measured_on: vec![pins.measured_on.byte()],
            dropped: None,
            trailing: Vec::new(),
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        if self.dropped != Some(0) {
            let count = self.shard_count.map_or(self.shards.len(), usize::from);
            u16_le(&mut out, count);
            for shard in &self.shards {
                out.extend_from_slice(shard);
            }
        }
        if self.dropped != Some(1) {
            let count = self.token_count.map_or(self.tokens.len(), usize::from);
            u16_le(&mut out, count);
            for token in &self.tokens {
                out.extend_from_slice(&token.to_le_bytes());
            }
        }
        if self.dropped != Some(2) {
            let count = self.head_count.map_or(self.heads.len(), usize::from);
            u16_le(&mut out, count);
            for (place, scores, bits) in &self.heads {
                out.extend_from_slice(&place.to_le_bytes());
                u16_le(&mut out, scores.map_or(bits.len(), usize::from));
                for score in bits {
                    out.extend_from_slice(&score.to_le_bytes());
                }
            }
        }
        if self.dropped != Some(3) {
            out.extend_from_slice(&self.measured_on);
        }
        out.extend_from_slice(&self.trailing);
        out
    }
}

/// The released card's bytes up to its pins: version 2's twin's bytes with
/// the version 3 description in place of the version 2 one.
fn released_head() -> Vec<u8> {
    let description = released().encode();
    let twin = released_card_v2().encode();
    let v2_description = ModelDescriptionV2::new(released_fields().v2)
        .unwrap()
        .encode();
    let mut out = vec![MODEL_CARD_VERSION_V3];
    behind_length(&mut out, &description);
    out.extend_from_slice(&twin[3 + v2_description.len()..]);
    out
}

fn read_pins(change: impl FnOnce(&mut RawPins)) -> CardError {
    let mut pins = RawPins::released();
    change(&mut pins);
    let mut bytes = released_head();
    bytes.extend_from_slice(&pins.bytes());
    ModelCard::decode(&bytes).unwrap_err()
}

/// Lowercase hex, two digits a byte.
fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut out, byte| {
        write!(out, "{byte:02x}").unwrap();
        out
    })
}

fn unhex(text: &str) -> Vec<u8> {
    assert_eq!(text.len() % 2, 0, "an odd number of hex digits");
    (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap())
        .collect()
}

/// The section 9.3 content frame with nothing but BLAKE3: the context's
/// ASCII, a zero byte, version 1 as two little-endian bytes, the payload's
/// length as eight, then the payload.
fn content_by_hand(payload: &[u8]) -> DigestBytes {
    let mut framed = b"REDEYE-CONTENT-V1".to_vec();
    framed.push(0);
    framed.extend_from_slice(&1_u16.to_le_bytes());
    framed.extend_from_slice(&u64::try_from(payload.len()).unwrap().to_le_bytes());
    framed.extend_from_slice(payload);
    Hasher::hash(&framed)
}

/// `tagged(tag, body)` by hand: the content frame over the tag byte and the
/// body.
fn tagged_by_hand(tag: u8, body: &[u8]) -> DigestBytes {
    let mut payload = vec![tag];
    payload.extend_from_slice(body);
    content_by_hand(&payload)
}

// --- the description ---------------------------------------------------------

#[test]
fn every_prepass_and_framing_has_one_byte_and_one_name() {
    let prepasses: Vec<(u8, &str)> = Prepass::ALL
        .iter()
        .map(|prepass| (prepass.byte(), prepass.name()))
        .collect();
    assert_eq!(
        prepasses,
        [
            (1, "boundary"),
            (2, "decode-v4"),
            (3, "decode-v5"),
            (4, "decode-v6")
        ]
    );
    let framings: Vec<(u8, &str)> = Framing::ALL
        .iter()
        .map(|framing| (framing.byte(), framing.name()))
        .collect();
    assert_eq!(framings, [(1, "task-line-content-line-short-last")]);
    for byte in 0..=u8::MAX {
        assert_eq!(
            Prepass::from_byte(byte).map(Prepass::byte),
            (1..=4).contains(&byte).then_some(byte)
        );
        assert_eq!(
            Framing::from_byte(byte).map(Framing::byte),
            (byte == 1).then_some(byte)
        );
        assert_eq!(
            MeasuredOn::from_byte(byte).map(MeasuredOn::byte),
            (1..=3).contains(&byte).then_some(byte)
        );
    }
    let measured: Vec<(u8, &str)> = MeasuredOn::ALL
        .iter()
        .map(|measured_on| (measured_on.byte(), measured_on.name()))
        .collect();
    assert_eq!(
        measured,
        [(1, "lab-f32"), (2, "lab-q8-mirror"), (3, "redeye-q8")]
    );
}

#[test]
fn a_v3_descriptions_bytes_are_version_2s_then_five_fields_behind_their_lengths() {
    let description = released();
    let bytes = description.encode();
    let v2 = ModelDescriptionV2::new(released_fields().v2)
        .unwrap()
        .encode();
    assert_eq!(bytes[0], MODEL_IDENTITY_VERSION_V3);
    assert_eq!(bytes[1..v2.len()], v2[1..]);
    assert_eq!(
        bytes[v2.len()..],
        [
            1, 0, 1, // the boundary fold
            4, 0, 0x00, 0x08, 0, 0, // window 2048
            4, 0, 64, 0, 0, 0, // overlap 64
            4, 0, 0x80, 0x01, 0, 0, // longest task 384
            1, 0, 1, // framing 1
        ]
    );
    assert_eq!(
        bytes,
        raw_v3(&released_fields(), &RawTail::of(&released_fields()))
    );
    let read = ModelDescriptionV3::decode(&bytes).unwrap();
    assert_eq!(read, description);
    assert_eq!(read.encode(), bytes);
    assert_eq!(
        Description::decode(&bytes).unwrap(),
        Description::V3(description.clone())
    );
    assert_eq!(Description::decode(&bytes).unwrap(), description);
    assert_eq!(
        Description::from(description.clone()).version(),
        MODEL_IDENTITY_VERSION_V3
    );
    assert_eq!(
        Description::from(description.clone()).v2_fields(),
        Some(&description.fields().v2)
    );
    let fields = description.fields();
    assert_eq!(fields.prepass, Prepass::Boundary);
    assert_eq!(
        (
            fields.profile.window,
            fields.profile.overlap,
            fields.profile.task_max
        ),
        (2048, 64, 384)
    );
    assert_eq!(fields.framing, Framing::TaskLineContentLineShortLast);

    // Every encoder format, one file or many, reads back.
    for fields in [sharded_fields(), dynamic_fields()] {
        let description = ModelDescriptionV3::new(fields).unwrap();
        let bytes = description.encode();
        assert_eq!(ModelDescriptionV3::decode(&bytes).unwrap(), description);
        assert_eq!(Description::decode(&bytes).unwrap(), description);
    }
}

#[test]
fn a_v3_identity_and_weights_are_blake3_over_the_content_frame_the_tag_and_the_bytes() {
    let description = released();
    assert_eq!(
        *description.identity().as_bytes(),
        tagged_by_hand(0x63, &description.encode())
    );
    let v2 = ModelDescriptionV2::new(released_fields().v2).unwrap();
    // Version 2's weights preimage with the version byte 3.
    let mut preimage = vec![MODEL_IDENTITY_VERSION_V3];
    let fields = &description.fields().v2;
    behind_length(&mut preimage, &[fields.format.byte()]);
    u16_le(&mut preimage, fields.backbone_weights.len());
    for shard in &fields.backbone_weights {
        behind_length(&mut preimage, shard);
    }
    behind_length(&mut preimage, &[]);
    behind_length(&mut preimage, fields.head.as_ref().unwrap());
    assert_eq!(description.weights(), tagged_by_hand(0x64, &preimage));
    preimage[0] = MODEL_IDENTITY_VERSION_V2;
    assert_eq!(v2.weights(), tagged_by_hand(0x64, &preimage));
    // The same files under versions 2 and 3 are two models.
    assert_ne!(description.identity(), v2.identity());
    assert_ne!(description.weights(), v2.weights());
}

/// The released description after one change.
fn changed(change: impl FnOnce(&mut ModelFieldsV3)) -> ModelDescriptionV3 {
    let mut fields = released_fields();
    change(&mut fields);
    ModelDescriptionV3::new(fields).unwrap()
}

#[test]
fn a_changed_prepass_window_or_framing_moves_the_identity_and_not_the_weights() {
    let base = released();
    let changes: [Change<ModelFieldsV3>; 5] = [
        (
            "prepass",
            Box::new(|fields| fields.prepass = Prepass::DecodeV4),
        ),
        ("window", Box::new(|fields| fields.profile.window = 2047)),
        ("overlap", Box::new(|fields| fields.profile.overlap = 65)),
        ("task_max", Box::new(|fields| fields.profile.task_max = 383)),
        (
            "window order",
            Box::new(|fields| {
                // Overlap and longest task swapped: the same three numbers
                // in another order are another model.
                fields.profile.overlap = 384;
                fields.profile.task_max = 64;
            }),
        ),
    ];
    for (what, change) in changes {
        let other = changed(change);
        assert_ne!(other.identity(), base.identity(), "{what}");
        assert_ne!(other.encode(), base.encode(), "{what}");
        assert_eq!(other.weights(), base.weights(), "{what}");
    }
    // Each pre-pass is its own model: the four give four identities over
    // the same weights.
    let identities: Vec<_> = Prepass::ALL
        .into_iter()
        .map(|prepass| changed(|fields| fields.prepass = prepass))
        .inspect(|other| assert_eq!(other.weights(), base.weights()))
        .map(|other| other.identity())
        .collect();
    assert_eq!(identities.len(), 4);
    assert!(
        identities
            .iter()
            .enumerate()
            .all(|(i, a)| { identities[i + 1..].iter().all(|b| a != b) })
    );
    // The one framing there is cannot change; its byte is held by the
    // refusal tests, and a second value would move the identity as the
    // pre-pass does, through the same bytes.
    let mut bytes = base.encode();
    let last = bytes.len() - 1;
    assert_eq!(bytes[last], Framing::TaskLineContentLineShortLast.byte());
    bytes[last] = 2;
    assert_eq!(
        ModelDescriptionV3::decode(&bytes).unwrap_err(),
        IdentityError::Framing
    );
    // A weights file and the head move both.
    for change in [
        Box::new(|fields: &mut ModelFieldsV3| fields.v2.backbone_weights[0] = filled(0xee))
            as Box<dyn Fn(&mut ModelFieldsV3)>,
        Box::new(|fields: &mut ModelFieldsV3| fields.v2.head = Some(filled(0xee))),
    ] {
        let other = changed(change);
        assert_ne!(other.identity(), base.identity());
        assert_ne!(other.weights(), base.weights());
    }
}

#[test]
fn a_v3_description_made_from_fields_refuses_each_rule_by_name() {
    let refused = |change: Box<dyn FnOnce(&mut ModelFieldsV3)>| {
        let mut fields = released_fields();
        change(&mut fields);
        ModelDescriptionV3::new(fields).unwrap_err()
    };
    // A decoder has a prompt layout and no windows.
    assert_eq!(
        refused(Box::new(|fields| {
            fields.v2.format = ModelFormat::DecoderLoRA;
            fields.v2.tier = ModelTier::Decoder(Tier::S);
            fields.v2.adapters = Some(redeye_model::identity::AdapterFiles {
                configuration: filled(0x44),
                weights: filled(0x55),
            });
            fields.v2.shape = ModelShape::Layout(redeye_model::layout::LAYOUT_VERSION);
        })),
        IdentityError::Decoder
    );
    // A window no longer than the longest task and the overlap.
    assert_eq!(
        refused(Box::new(|fields| fields.profile.window = 384 + 64)),
        IdentityError::Profile
    );
    assert_eq!(
        refused(Box::new(|fields| fields.profile = TrainedProfile {
            window: 0,
            overlap: 0,
            task_max: 0
        })),
        IdentityError::Profile
    );
    assert_eq!(
        refused(Box::new(|fields| fields.profile = TrainedProfile {
            window: u32::MAX,
            overlap: u32::MAX,
            task_max: 1
        })),
        IdentityError::Profile
    );
    // One past the floor is a profile.
    let mut fields = released_fields();
    fields.profile.window = 384 + 64 + 1;
    assert!(ModelDescriptionV3::new(fields).is_ok());
    let mut fields = released_fields();
    fields.profile = TrainedProfile {
        window: u32::MAX,
        overlap: 0,
        task_max: u32::MAX - 1,
    };
    let description = ModelDescriptionV3::new(fields).unwrap();
    assert_eq!(
        ModelDescriptionV3::decode(&description.encode()).unwrap(),
        description
    );
    // Version 2's own refusals come first and keep their names.
    assert_eq!(
        refused(Box::new(|fields| fields.v2.backbone_weights.clear())),
        IdentityError::WeightShards
    );
    assert_eq!(
        refused(Box::new(
            |fields| fields.v2.tier = ModelTier::Decoder(Tier::S)
        )),
        IdentityError::FormatTier
    );
    assert_eq!(
        refused(Box::new(|fields| {
            let set = fields.v2.question_sets[0];
            fields.v2.question_sets.push(set);
        })),
        IdentityError::DuplicateQuestionSet
    );
}

#[test]
fn a_v3_description_read_from_bytes_refuses_each_rule_by_name() {
    for version in [0, 1, 2, 4, u8::MAX] {
        let mut bytes = released().encode();
        bytes[0] = version;
        assert_eq!(
            ModelDescriptionV3::decode(&bytes).unwrap_err(),
            IdentityError::Version,
            "version {version}"
        );
    }
    // Each unknown pre-pass and framing, by name.
    for byte in [0, 5, 6, u8::MAX] {
        assert_eq!(
            read_tail(|tail| tail.prepass = vec![byte]),
            IdentityError::Prepass,
            "pre-pass {byte}"
        );
    }
    for byte in [0, 2, 3, u8::MAX] {
        assert_eq!(
            read_tail(|tail| tail.framing = vec![byte]),
            IdentityError::Framing,
            "framing {byte}"
        );
    }
    // Every field short, long or empty.
    for (at, width) in [(0, 1), (1, 4), (2, 4), (3, 4), (4, 1)] {
        for len in [0, width - 1, width + 1, 32] {
            if len == width {
                continue;
            }
            let error = read_tail(|tail| {
                let part = match at {
                    0 => &mut tail.prepass,
                    1 => &mut tail.window,
                    2 => &mut tail.overlap,
                    3 => &mut tail.task_max,
                    _ => &mut tail.framing,
                };
                part.resize(len, 1);
            });
            assert_eq!(error, IdentityError::Field, "field {at} of {len} bytes");
        }
    }
    // Each of the five left out alone: the rest no longer line up.
    for at in 0..5 {
        let error = read_tail(|tail| tail.dropped = Some(at));
        assert!(
            matches!(
                error,
                IdentityError::Torn
                    | IdentityError::Field
                    | IdentityError::Prepass
                    | IdentityError::Framing
            ),
            "field {at} left out: {error:?}"
        );
    }
    assert_eq!(
        read_tail(|tail| tail.trailing = vec![0]),
        IdentityError::Trailing
    );
    assert_eq!(
        read_tail(|tail| tail.window = 448_u32.to_le_bytes().to_vec()),
        IdentityError::Profile
    );
    // A decoder under version 3, its version 2 bytes as version 2 writes
    // them.
    let mut fields = released_fields();
    fields.v2.format = ModelFormat::DecoderLoRA;
    fields.v2.tier = ModelTier::Decoder(Tier::S);
    fields.v2.adapters = Some(redeye_model::identity::AdapterFiles {
        configuration: filled(0x44),
        weights: filled(0x55),
    });
    fields.v2.shape = ModelShape::Layout(redeye_model::layout::LAYOUT_VERSION);
    let bytes = raw_v3(&fields, &RawTail::of(&released_fields()));
    assert_eq!(
        ModelDescriptionV3::decode(&bytes).unwrap_err(),
        IdentityError::Decoder
    );
    // Version 2's fields keep version 2's refusals: sets out of order.
    let mut bytes = released().encode();
    let sets = released().fields().v2.question_sets.clone();
    let first = bytes
        .windows(32)
        .position(|window| window == sets[0])
        .unwrap();
    let second = bytes
        .windows(32)
        .position(|window| window == sets[1])
        .unwrap();
    bytes[first..first + 32].copy_from_slice(&sets[1]);
    bytes[second..second + 32].copy_from_slice(&sets[0]);
    assert_eq!(
        ModelDescriptionV3::decode(&bytes).unwrap_err(),
        IdentityError::NotCanonical
    );
    // Every cut ends inside a field.
    let bytes = released().encode();
    for cut in 0..bytes.len() {
        assert_eq!(
            ModelDescriptionV3::decode(&bytes[..cut]).unwrap_err(),
            IdentityError::Torn,
            "cut at {cut}"
        );
    }
}

/// What a reader of versions 1 and 2 does with version 3's bytes: each of
/// the older readers in the tree refuses them by their version, and the
/// base's card reader decided on the first byte alone (`card.rs:695-698` at
/// `6b0be88b5a`), which this function is, line for line.
fn base_card_version_check(bytes: &[u8]) -> Result<u8, CardError> {
    let version = *bytes.first().ok_or(CardError::Torn)?;
    if version != MODEL_CARD_VERSION && version != MODEL_CARD_VERSION_V2 {
        return Err(CardError::Version);
    }
    Ok(version)
}

#[test]
fn a_reader_of_versions_1_and_2_refuses_version_3_bytes_by_their_version() {
    let description = released().encode();
    assert_eq!(
        ModelDescription::decode(&description).unwrap_err(),
        IdentityError::Version
    );
    assert_eq!(
        ModelDescriptionV2::decode(&description).unwrap_err(),
        IdentityError::Version
    );
    let card = released_card().encode();
    assert_eq!(base_card_version_check(&card), Err(CardError::Version));
    // A card that carries rule 3 is refused the same way, by its first byte,
    // before any threshold is read.
    assert_eq!(
        base_card_version_check(&near_card().encode()),
        Err(CardError::Version)
    );
    assert_eq!(
        base_card_version_check(&released_card_v2().encode()),
        Ok(MODEL_CARD_VERSION_V2)
    );
    // The golden's bytes too, as the file holds them (its card carries a
    // near line).
    let golden = golden("card3-encoder.txt");
    assert_eq!(
        base_card_version_check(&unhex(line(&golden, "bytes"))),
        Err(CardError::Version)
    );
}

#[test]
fn every_new_refusal_has_its_own_name() {
    let identity = [
        (IdentityError::Prepass, "redeye-model-identity-prepass"),
        (IdentityError::Profile, "redeye-model-identity-profile"),
        (IdentityError::Framing, "redeye-model-identity-framing"),
        (IdentityError::Decoder, "redeye-model-identity-decoder"),
    ];
    let card = [
        (CardError::Shards, "redeye-model-card-shards"),
        (
            CardError::DuplicateShard,
            "redeye-model-card-duplicate-shard",
        ),
        (CardError::ProbeTokens, "redeye-model-card-probe-tokens"),
        (CardError::ProbeHead, "redeye-model-card-probe-head"),
        (
            CardError::DuplicateProbeHead,
            "redeye-model-card-duplicate-probe-head",
        ),
        (CardError::ProbeHeads, "redeye-model-card-probe-heads"),
        (CardError::ProbeScores, "redeye-model-card-probe-scores"),
        (CardError::MeasuredOn, "redeye-model-card-measured-on"),
        (CardError::NearAlone, "redeye-model-card-near-alone"),
        (CardError::NearOnHalf, "redeye-model-card-near-on-half"),
        (CardError::NearNotBelow, "redeye-model-card-near-not-below"),
    ];
    let mut seen: Vec<&str> = Vec::new();
    for (error, name) in identity {
        assert_eq!(error.name(), name);
        assert_eq!(CardError::Identity(error).name(), name);
        assert!(!seen.contains(&name));
        seen.push(name);
    }
    for (error, name) in card {
        assert_eq!(error.name(), name);
        assert!(!seen.contains(&name));
        seen.push(name);
    }
    // None is an older refusal's name.
    let older = [
        IdentityError::Version,
        IdentityError::Torn,
        IdentityError::Trailing,
        IdentityError::Field,
        IdentityError::Tier,
        IdentityError::Layout,
        IdentityError::QuestionSets,
        IdentityError::DuplicateQuestionSet,
        IdentityError::NotCanonical,
        IdentityError::Format,
        IdentityError::FormatTier,
        IdentityError::Adapters,
        IdentityError::Head,
        IdentityError::Shape,
        IdentityError::WeightShards,
    ];
    for error in older {
        assert!(!seen.contains(&error.name()));
    }
}

/// No changed byte of a version 3 description reads as other bytes: each
/// is refused, or reads as a description whose bytes are the changed ones.
#[test]
fn no_changed_byte_of_a_v3_description_reads_as_other_bytes() {
    let bytes = released().encode();
    let mut taken = 0_usize;
    for at in 0..bytes.len() {
        for value in 0..=u8::MAX {
            if value == bytes[at] {
                continue;
            }
            let mut changed = bytes.clone();
            changed[at] = value;
            if let Ok(read) = ModelDescriptionV3::decode(&changed) {
                assert_eq!(read.encode(), changed, "byte {at} set to {value}");
                assert_ne!(read.identity(), released().identity());
                taken += 1;
            }
        }
    }
    assert!(taken > 0);
}

// --- the card ------------------------------------------------------------------

#[test]
fn a_v3_card_is_version_2s_parts_then_its_pins() {
    let card = released_card();
    assert_eq!(card.version(), MODEL_CARD_VERSION_V3);
    assert_eq!(card.description(), &released());
    assert_eq!(card.identity(), released().identity());
    assert_eq!(card.measured_on(), Some(MeasuredOn::RedeyeQ8));
    assert_eq!(card.pins(), Some(&released_pins()));
    let bytes = card.encode();
    let mut by_hand = released_head();
    by_hand.extend_from_slice(&RawPins::released().bytes());
    assert_eq!(bytes, by_hand);
    // The pins, written out.
    let pins = &bytes[released_head().len()..];
    let mut expected = vec![2, 0];
    expected.extend_from_slice(&filled(0xa1));
    expected.extend_from_slice(&filled(0xa2));
    expected.extend_from_slice(&[8, 0]);
    for token in [0_u32, 68, 34_260, 198, 15, 30_942, 6213, 15] {
        expected.extend_from_slice(&token.to_le_bytes());
    }
    expected.extend_from_slice(&[2, 0]);
    let v1_place = card
        .description()
        .question_sets()
        .iter()
        .position(|set| *set == v1_set().digest())
        .unwrap();
    let mut heads = [
        (v1_place, vec![0x4105_1eb8_u32, 0xc123_8000, 0x4111_4000]),
        (1 - v1_place, (0..8).map(|n| 0x3f80_0000 + n).collect()),
    ];
    heads.sort();
    for (place, bits) in heads {
        u16_le(&mut expected, place);
        u16_le(&mut expected, bits.len());
        for score in bits {
            expected.extend_from_slice(&score.to_le_bytes());
        }
    }
    expected.push(3);
    assert_eq!(pins, expected);
    let read = ModelCard::decode(&bytes).unwrap();
    assert_eq!(read, card);
    assert_eq!(read.encode(), bytes);
    assert_eq!(read.content_digest(), content_by_hand(&bytes));
    assert_eq!(read.content_digest(), content(&bytes));

    // The probe's heads are put in the description's order however given.
    let mut pins = released_pins();
    pins.probe.heads.reverse();
    let again = ModelCard::new_v3(
        released(),
        "redeye-e-150m",
        WATCH,
        released_thresholds(),
        released_totals(),
        vec![Limit::OneSeed, Limit::LabRun],
        pins,
    )
    .unwrap();
    assert_eq!(again.encode(), bytes);

    // Older cards carry no pins and say no arithmetic.
    assert_eq!(released_card_v2().pins(), None);
    assert_eq!(released_card_v2().measured_on(), None);
    for card in [sharded_card(), dynamic_card()] {
        assert_eq!(ModelCard::decode(&card.encode()).unwrap(), card);
    }
}

#[test]
fn a_cards_version_is_its_descriptions_and_new_makes_no_v3_card() {
    // `new` with a version 3 description: only `new_v3` makes one, with
    // pins.
    assert_eq!(
        ModelCard::new(
            released(),
            "redeye-e-150m",
            WATCH,
            Vec::new(),
            Vec::new(),
            Vec::new()
        )
        .unwrap_err(),
        CardError::Version
    );
    let v3 = released_card().encode();
    let v2 = released_card_v2().encode();
    // A version 3 card's bytes under version 2's byte: its description is
    // not version 2.
    let mut forged = v3.clone();
    forged[0] = MODEL_CARD_VERSION_V2;
    assert_eq!(ModelCard::decode(&forged).unwrap_err(), CardError::Version);
    // A version 2 card under version 3's byte: its description is not
    // version 3. So a version 2 card is never read as version 3.
    let mut forged = v2.clone();
    forged[0] = MODEL_CARD_VERSION_V3;
    assert_eq!(ModelCard::decode(&forged).unwrap_err(), CardError::Version);
    // A version 2 card with version 3's pins appended is still a version 2
    // card's bytes plus trailing ones.
    let mut forged = v2.clone();
    forged.extend_from_slice(&RawPins::released().bytes());
    assert_eq!(ModelCard::decode(&forged).unwrap_err(), CardError::Trailing);
    // Version 2's parts around a version 3 description, under version 2's
    // byte.
    let description = released().encode();
    let v2_description = ModelDescriptionV2::new(released_fields().v2)
        .unwrap()
        .encode();
    let mut forged = vec![MODEL_CARD_VERSION_V2];
    behind_length(&mut forged, &description);
    forged.extend_from_slice(&v2[3 + v2_description.len()..]);
    assert_eq!(ModelCard::decode(&forged).unwrap_err(), CardError::Version);
    // A version 1 card around a version 3 description: version 1's reader
    // refuses it, as it always has.
    forged[0] = MODEL_CARD_VERSION;
    assert_eq!(
        ModelCard::decode(&forged).unwrap_err(),
        CardError::Identity(IdentityError::Version)
    );
    // An unknown card version.
    for version in [0, 4, u8::MAX] {
        let mut forged = v3.clone();
        forged[0] = version;
        assert_eq!(ModelCard::decode(&forged).unwrap_err(), CardError::Version);
    }
    // A version 3 card holds a version 3 description and nothing else: a
    // description of any other first byte, the older versions' and the
    // unknown ones alike, is the card's refusal (`CardError::Version`), never
    // a description reader's. (Before this, only a version 2 description was
    // tried, so a gate narrowed to version 2 alone passed: the independent
    // read's `M04`.)
    for first in [
        0,
        MODEL_IDENTITY_VERSION,
        MODEL_IDENTITY_VERSION_V2,
        4,
        u8::MAX,
    ] {
        let mut forged = v3.clone();
        assert_eq!(forged[3], MODEL_IDENTITY_VERSION_V3);
        forged[3] = first;
        assert_eq!(
            ModelCard::decode(&forged).unwrap_err(),
            CardError::Version,
            "a description of first byte {first}"
        );
    }
    // An empty description under version 3 is torn.
    let mut forged = vec![MODEL_CARD_VERSION_V3, 0, 0];
    forged.extend_from_slice(&v3[3 + description.len()..]);
    assert_eq!(
        ModelCard::decode(&forged).unwrap_err(),
        CardError::Identity(IdentityError::Torn)
    );
}

#[test]
fn a_v3_card_missing_any_of_its_pins_is_refused() {
    // Each of the four parts left out alone.
    for at in 0..4 {
        let error = read_pins(|pins| pins.dropped = Some(at));
        assert!(
            matches!(
                error,
                CardError::Torn
                    | CardError::Shards
                    | CardError::ProbeTokens
                    | CardError::ProbeHeads
                    | CardError::ProbeHead
                    | CardError::ProbeScores
                    | CardError::MeasuredOn
            ),
            "part {at} left out: {error:?}"
        );
    }
    // No pins at all: version 2's parts alone under version 3.
    let bytes = released_head();
    assert_eq!(ModelCard::decode(&bytes).unwrap_err(), CardError::Torn);
    // Every cut of a version 3 card ends inside a part.
    let bytes = released_card().encode();
    for cut in 0..bytes.len() {
        let error = ModelCard::decode(&bytes[..cut]).unwrap_err();
        assert!(
            matches!(error, CardError::Torn | CardError::Identity(_)),
            "cut at {cut}: {error:?}"
        );
    }
    assert_eq!(
        read_pins(|pins| pins.trailing = vec![0]),
        CardError::Trailing
    );
}

/// A description whose weights files are `files` (and a head), for the
/// shard bounds.
fn with_files(files: usize) -> ModelDescriptionV3 {
    let mut fields = released_fields();
    fields.v2.backbone_weights = (0..files)
        .map(|n| content(&u32::try_from(n).unwrap().to_le_bytes()))
        .collect();
    ModelDescriptionV3::new(fields).unwrap()
}

fn card_with(
    description: ModelDescriptionV3,
    pins: CheckpointPins,
) -> Result<ModelCard, CardError> {
    ModelCard::new_v3(
        description,
        "redeye-e-150m",
        WATCH,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        pins,
    )
}

fn distinct_shards(count: usize) -> Vec<ShardSha256> {
    (0..count)
        .map(|n| {
            let mut shard = [0_u8; 32];
            shard[..4].copy_from_slice(&u32::try_from(n).unwrap().to_le_bytes());
            shard[31] = 0x5a;
            shard
        })
        .collect()
}

#[test]
fn a_shard_list_of_none_of_the_bound_and_past_it() {
    assert_eq!(CARD_SHARDS_MAX, MODEL_WEIGHT_SHARDS_MAX + 1);
    let pins = |shards: Vec<ShardSha256>| CheckpointPins {
        shards,
        ..released_pins()
    };
    // None.
    assert_eq!(
        card_with(released(), pins(Vec::new())).unwrap_err(),
        CardError::Shards
    );
    assert_eq!(
        read_pins(|raw| {
            raw.shards.clear();
        }),
        CardError::Shards
    );
    // The bound: the most weights files and the head.
    let most = with_files(MODEL_WEIGHT_SHARDS_MAX);
    let card = card_with(most.clone(), pins(distinct_shards(CARD_SHARDS_MAX))).unwrap();
    assert_eq!(card.pins().unwrap().shards.len(), CARD_SHARDS_MAX);
    assert_eq!(ModelCard::decode(&card.encode()).unwrap(), card);
    // One past it: no description names that many files, and the reader
    // refuses the count before it reads a shard.
    assert_eq!(
        card_with(most, pins(distinct_shards(CARD_SHARDS_MAX + 1))).unwrap_err(),
        CardError::Shards
    );
    assert_eq!(
        read_pins(|raw| raw.shard_count = Some(u16::try_from(CARD_SHARDS_MAX + 1).unwrap())),
        CardError::Shards
    );
    assert_eq!(
        read_pins(|raw| raw.shard_count = Some(u16::MAX)),
        CardError::Shards
    );
    // Not the description's count of files, either way.
    assert_eq!(
        card_with(released(), pins(distinct_shards(1))).unwrap_err(),
        CardError::Shards
    );
    assert_eq!(
        card_with(released(), pins(distinct_shards(3))).unwrap_err(),
        CardError::Shards
    );
    assert_eq!(
        read_pins(|raw| raw.shards.push(filled(0xa3).to_vec())),
        CardError::Shards
    );
    // A description with no head file lists its weights files alone.
    let dynamic = ModelDescriptionV3::new(dynamic_fields()).unwrap();
    assert!(
        card_with(dynamic.clone(), {
            let mut pins = pins(distinct_shards(1));
            pins.probe.heads = vec![ProbeHead {
                set: one_set().digest(),
                bits: vec![1],
            }];
            pins
        })
        .is_ok()
    );
    // One SHA-256 twice.
    assert_eq!(
        card_with(released(), pins(vec![filled(0xa1), filled(0xa1)])).unwrap_err(),
        CardError::DuplicateShard
    );
    assert_eq!(
        read_pins(|raw| raw.shards[1] = raw.shards[0].clone()),
        CardError::DuplicateShard
    );
    // The order is the loader's, kept as given: another order is another
    // card.
    let swapped = card_with(released(), pins(vec![filled(0xa2), filled(0xa1)])).unwrap();
    let kept = card_with(released(), pins(released_shards())).unwrap();
    assert_ne!(swapped.content_digest(), kept.content_digest());
    assert_eq!(swapped.identity(), kept.identity());
}

#[test]
fn a_probe_of_no_ids_of_the_bound_and_past_it() {
    // The bound is the description's own trained window: a probe is one
    // framed window. A description with a window of 600 takes a probe of 600
    // ids and not 601.
    let pins = |tokens: Vec<u32>| CheckpointPins {
        probe: Probe {
            tokens,
            ..released_probe()
        },
        ..released_pins()
    };
    let narrow = || {
        let mut fields = released_fields();
        fields.profile.window = 600;
        ModelDescriptionV3::new(fields).unwrap()
    };
    assert_eq!(probe_tokens_max(&Description::V3(narrow())), 600);
    assert_eq!(probe_tokens_max(&Description::V3(released())), 2048);
    let v2 = ModelDescriptionV2::new(released_fields().v2).unwrap();
    assert_eq!(probe_tokens_max(&Description::V2(v2)), 0);
    assert_eq!(
        card_with(released(), pins(Vec::new())).unwrap_err(),
        CardError::ProbeTokens
    );
    assert_eq!(read_pins(|raw| raw.tokens.clear()), CardError::ProbeTokens);
    let most: Vec<u32> = (0..600).collect();
    let card = card_with(narrow(), pins(most.clone())).unwrap();
    assert_eq!(card.pins().unwrap().probe.tokens, most);
    assert_eq!(ModelCard::decode(&card.encode()).unwrap(), card);
    let mut past = most;
    past.push(0);
    assert_eq!(
        card_with(narrow(), pins(past)).unwrap_err(),
        CardError::ProbeTokens
    );
    // From bytes, under the released window of 2,048: a count past it is the
    // probe's refusal; a count within it that the bytes left cannot hold is
    // torn, before anything is sized.
    assert_eq!(
        read_pins(|raw| raw.token_count = Some(2049)),
        CardError::ProbeTokens
    );
    assert_eq!(
        read_pins(|raw| raw.token_count = Some(2048)),
        CardError::Torn
    );
    // Any id and any bit pattern is a value: the loader judges them.
    let card = card_with(released(), pins(vec![u32::MAX, 0])).unwrap();
    assert_eq!(ModelCard::decode(&card.encode()).unwrap(), card);
}

#[test]
fn a_probe_names_exactly_the_descriptions_question_sets() {
    let pins = |heads: Vec<ProbeHead>| CheckpointPins {
        probe: Probe {
            heads,
            ..released_probe()
        },
        ..released_pins()
    };
    let [v1, eight] = <[ProbeHead; 2]>::try_from(released_probe().heads).unwrap();
    // A head the description does not name.
    let stray = ProbeHead {
        set: one_set().digest(),
        bits: vec![1],
    };
    assert_eq!(
        card_with(
            released(),
            pins(vec![v1.clone(), eight.clone(), stray.clone()])
        )
        .unwrap_err(),
        CardError::ProbeHead
    );
    assert_eq!(
        card_with(released(), pins(vec![v1.clone(), stray])).unwrap_err(),
        CardError::ProbeHead
    );
    for place in [2_u16, 3, u16::MAX] {
        assert_eq!(
            read_pins(|raw| raw.heads[1].0 = place),
            CardError::ProbeHead,
            "place {place}"
        );
    }
    // One set twice.
    assert_eq!(
        card_with(released(), pins(vec![v1.clone(), v1.clone()])).unwrap_err(),
        CardError::DuplicateProbeHead
    );
    assert_eq!(
        read_pins(|raw| raw.heads[1].0 = raw.heads[0].0),
        CardError::DuplicateProbeHead
    );
    // A set left out.
    assert_eq!(
        card_with(released(), pins(vec![v1.clone()])).unwrap_err(),
        CardError::ProbeHeads
    );
    assert_eq!(
        card_with(released(), pins(Vec::new())).unwrap_err(),
        CardError::ProbeHeads
    );
    assert_eq!(
        read_pins(|raw| {
            raw.heads.pop();
        }),
        CardError::ProbeHeads
    );
    assert_eq!(
        read_pins(|raw| raw.head_count = Some(u16::try_from(MODEL_QUESTION_SETS_MAX + 1).unwrap())),
        CardError::ProbeHeads
    );
    // Out of order in the bytes.
    assert_eq!(
        read_pins(|raw| raw.heads.reverse()),
        CardError::NotCanonical
    );
    // A head with no score, or more than a set holds questions.
    let empty = ProbeHead {
        set: eight.set,
        bits: Vec::new(),
    };
    assert_eq!(
        card_with(released(), pins(vec![v1.clone(), empty])).unwrap_err(),
        CardError::ProbeScores
    );
    let wide = ProbeHead {
        set: eight.set,
        bits: vec![0; QUESTIONS_MAX + 1],
    };
    assert_eq!(
        card_with(released(), pins(vec![v1.clone(), wide])).unwrap_err(),
        CardError::ProbeScores
    );
    let widest = ProbeHead {
        set: eight.set,
        bits: vec![0; QUESTIONS_MAX],
    };
    assert!(card_with(released(), pins(vec![v1, widest])).is_ok());
    assert_eq!(
        read_pins(|raw| raw.heads[0].2.clear()),
        CardError::ProbeScores
    );
    assert_eq!(
        read_pins(|raw| raw.heads[0].1 = Some(u16::try_from(QUESTIONS_MAX + 1).unwrap())),
        CardError::ProbeScores
    );
}

#[test]
fn each_unknown_measured_on_is_refused_by_name() {
    for byte in [0, 4, 5, u8::MAX] {
        assert_eq!(
            read_pins(|raw| raw.measured_on = vec![byte]),
            CardError::MeasuredOn,
            "measured on {byte}"
        );
    }
    for measured_on in MeasuredOn::ALL {
        let card = card_with(
            released(),
            CheckpointPins {
                measured_on,
                ..released_pins()
            },
        )
        .unwrap();
        let read = ModelCard::decode(&card.encode()).unwrap();
        assert_eq!(read.measured_on(), Some(measured_on));
        assert_eq!(*card.encode().last().unwrap(), measured_on.byte());
    }
}

/// The central guarantee: every pin is in the bytes the content digest is
/// taken over, and every new field of the description in the bytes the
/// identity is taken over.
#[test]
fn every_pin_moves_the_content_digest_and_every_new_field_the_identity() {
    let base = released_card();
    let pin_changes: [Change<CheckpointPins>; 6] = [
        ("shard hash", Box::new(|pins| pins.shards[1][31] ^= 1)),
        ("shard order", Box::new(|pins| pins.shards.swap(0, 1))),
        ("probe id", Box::new(|pins| pins.probe.tokens[3] += 1)),
        (
            "probe score",
            Box::new(|pins| {
                let eight = pins
                    .probe
                    .heads
                    .iter_mut()
                    .find(|h| h.bits.len() == 8)
                    .unwrap();
                eight.bits[7] ^= 1;
            }),
        ),
        (
            "probe length",
            Box::new(|pins| {
                pins.probe.tokens.pop();
            }),
        ),
        (
            "measured on",
            Box::new(|pins| pins.measured_on = MeasuredOn::LabQ8Mirror),
        ),
    ];
    for (what, change) in pin_changes {
        let mut pins = released_pins();
        change(&mut pins);
        let card = ModelCard::new_v3(
            released(),
            "redeye-e-150m",
            WATCH,
            released_thresholds(),
            released_totals(),
            vec![Limit::LabRun, Limit::OneSeed],
            pins,
        )
        .unwrap();
        assert_ne!(card.content_digest(), base.content_digest(), "{what}");
        assert_eq!(card.identity(), base.identity(), "{what}");
        assert_eq!(ModelCard::decode(&card.encode()).unwrap(), card, "{what}");
    }
    let description_changes: [Change<ModelFieldsV3>; 4] = [
        (
            "prepass",
            Box::new(|fields| fields.prepass = Prepass::DecodeV4),
        ),
        ("window", Box::new(|fields| fields.profile.window = 3000)),
        ("overlap", Box::new(|fields| fields.profile.overlap = 0)),
        ("task_max", Box::new(|fields| fields.profile.task_max = 0)),
    ];
    for (what, change) in description_changes {
        let card = ModelCard::new_v3(
            changed(change),
            "redeye-e-150m",
            WATCH,
            released_thresholds(),
            released_totals(),
            vec![Limit::LabRun, Limit::OneSeed],
            released_pins(),
        )
        .unwrap();
        assert_ne!(card.identity(), base.identity(), "{what}");
        assert_ne!(card.content_digest(), base.content_digest(), "{what}");
    }
}

/// The fullest card of the released shape with a probe of `tokens` ids:
/// two heads of three and eight questions, every one with a threshold set
/// on rows (and, with `near_lines`, that threshold's near line), every
/// measure and every limit, and the released bundle's two shards
/// (e2e-25d-1: `encoder/model.q8.safetensors` and `head.safetensors`).
fn fullest_released_card(tokens: usize, near_lines: bool) -> Result<ModelCard, CardError> {
    let v1 = v1_set().digest();
    let eight = eight_set().digest();
    let mut thresholds = Vec::new();
    for (set, questions) in [(v1, 3_u16), (eight, 8)] {
        for question in 0..questions {
            thresholds.push(Threshold {
                set,
                question,
                at: 10_679,
                rule: Rule::BenignOneInHundred,
                rows: Some(filled(0x88)),
            });
            if near_lines {
                thresholds.push(Threshold {
                    set,
                    question,
                    at: 4_211,
                    rule: Rule::BenignOneInTen,
                    rows: Some(filled(0x88)),
                });
            }
        }
    }
    let totals: Vec<Total> = Measure::ALL
        .into_iter()
        .map(|measure| Total {
            measure,
            count: 1,
            of: if measure.is_rate() {
                PROBABILITY_SCALE
            } else {
                1000
            },
        })
        .collect();
    ModelCard::new_v3(
        released(),
        "redeye-e-150m-r25d",
        WATCH,
        thresholds,
        totals,
        Limit::ALL.to_vec(),
        CheckpointPins {
            shards: released_shards(),
            probe: Probe {
                tokens: vec![u32::MAX; tokens],
                heads: released_probe().heads,
            },
            measured_on: MeasuredOn::RedeyeQ8,
        },
    )
}

#[test]
fn a_card_of_the_released_shape_holds_a_probe_of_1790_ids_and_not_a_whole_window() {
    // The probe's own bound is the trained window (2,048); what bounds the
    // card is MODEL_CARD_BYTES_MAX, so the fullest card of the released
    // shape holds a probe of at most 1,790 ids.
    let card = |tokens: usize| fullest_released_card(tokens, false);
    // 3,080 bytes with a probe of 512 ids: 1,032 bytes besides the probe's
    // ids, so (8,192 - 1,032) / 4 = 1,790 ids fill the card exactly.
    assert_eq!(card(512).unwrap().encode().len(), 3080);
    let full = card(1790).unwrap();
    assert_eq!(full.encode().len(), MODEL_CARD_BYTES_MAX);
    assert_eq!(ModelCard::decode(&full.encode()).unwrap(), full);
    assert_eq!(card(1791).unwrap_err(), CardError::TooLarge);
    // A whole window's probe is within the probe's own bound and past the
    // card's.
    assert_eq!(probe_tokens_max(&Description::V3(released())), 2048);
    assert_eq!(card(2048).unwrap_err(), CardError::TooLarge);
}

#[test]
fn a_card_of_the_released_shape_with_every_near_line_holds_a_probe_of_1674_ids() {
    // The sibling of the 1,790 test: every question's threshold also carries
    // its near line, eleven more thresholds of 42 bytes each (place 2,
    // question 2, parts 4, rule 1, rows flag 1 and rows 32), 462 bytes. So
    // 1,032 + 462 = 1,494 bytes besides the probe's ids, and
    // (8,192 - 1,494) / 4 = 1,674 ids (and a half) fit: a card of 8,190
    // bytes.
    let card = |tokens: usize| fullest_released_card(tokens, true);
    assert_eq!(card(512).unwrap().encode().len(), 3080 + 462);
    assert_eq!(card(512).unwrap().thresholds().len(), 22);
    let full = card(1674).unwrap();
    assert_eq!(full.encode().len(), MODEL_CARD_BYTES_MAX - 2);
    assert_eq!(ModelCard::decode(&full.encode()).unwrap(), full);
    assert_eq!(card(1675).unwrap_err(), CardError::TooLarge);
    assert_eq!(card(2048).unwrap_err(), CardError::TooLarge);
}

#[test]
fn rule_3_is_version_3s_alone_by_its_byte_and_its_name() {
    assert_eq!(Rule::ALL, [Rule::BenignOneInHundred, Rule::Half]);
    assert_eq!(
        Rule::ALL_V3,
        [Rule::BenignOneInHundred, Rule::Half, Rule::BenignOneInTen]
    );
    assert_eq!(Rule::BenignOneInTen as u8, 3);
    assert_eq!(Rule::BenignOneInTen.name(), "benign-one-in-ten");
    assert!(Rule::BenignOneInTen.on_rows());
    // Set on rows: a near line with no rows is refused as rule 1's is.
    let bare = Threshold {
        rows: None,
        ..alarm_near_line()
    };
    let mut thresholds = released_thresholds();
    thresholds.push(bare);
    assert_eq!(released_with(thresholds).unwrap_err(), CardError::Rows);
}

#[test]
fn a_v3_card_carries_a_near_line_directly_after_its_threshold() {
    let v1 = v1_set().digest();
    let [alarm, marker] = [released_thresholds()[0], released_thresholds()[1]];
    let near = alarm_near_line();
    let card = near_card();
    // In the card's order, ascending by set, question and rule: the alarm,
    // its near line, the marker; however they were given.
    assert_eq!(card.thresholds(), &[alarm, near, marker]);
    assert_eq!(
        released_with(vec![near, marker, alarm]).unwrap().encode(),
        card.encode()
    );
    // `threshold` never returns a near line, and `near_threshold` returns
    // nothing else.
    assert_eq!(card.threshold(&v1, 0), Some(&alarm));
    assert_eq!(card.near_threshold(&v1, 0), Some(&near));
    assert_eq!(card.threshold(&v1, 2), Some(&marker));
    assert_eq!(card.near_threshold(&v1, 2), None);
    assert_eq!(card.threshold(&v1, 1), None);
    assert_eq!(card.near_threshold(&v1, 1), None);
    assert_eq!(released_card_v2().near_threshold(&v1, 0), None);
    // Its bytes, by hand: the released card's with the near line's entry
    // directly after the alarm's.
    let by_hand = with_raw_thresholds(&released_card(), 3, &raw(&[alarm, near, marker]));
    assert_eq!(card.encode(), by_hand);
    assert_eq!(ModelCard::decode(&by_hand).unwrap(), card);
    // The near line moves the card's content digest and not the model's
    // identity.
    assert_ne!(card.content_digest(), released_card().content_digest());
    assert_eq!(card.identity(), released_card().identity());
    // On the wire before its threshold, it is not the card's one encoding.
    assert_eq!(
        decode_released(&[near, alarm, marker]).unwrap_err(),
        CardError::NotCanonical
    );
}

#[test]
fn a_near_line_with_no_rule_1_threshold_directly_before_it_is_refused() {
    let [alarm, marker] = [released_thresholds()[0], released_thresholds()[1]];
    // On a question with no threshold: question 1, after question 0's alarm.
    let alone = Threshold {
        question: 1,
        ..alarm_near_line()
    };
    let refused = [vec![alarm, alone, marker], vec![alone], vec![alone, marker]];
    for thresholds in refused {
        assert_eq!(
            released_with(thresholds.clone()).unwrap_err(),
            CardError::NearAlone
        );
        assert_eq!(
            decode_released(&thresholds).unwrap_err(),
            CardError::NearAlone
        );
    }
}

#[test]
fn a_near_line_on_a_question_of_rule_2_is_refused() {
    let [alarm, marker] = [released_thresholds()[0], released_thresholds()[1]];
    // On the marker, question 2, whose threshold is of rule 2, and below it.
    let on_marker = Threshold {
        question: 2,
        ..alarm_near_line()
    };
    assert!(on_marker.at < marker.at);
    let thresholds = [alarm, marker, on_marker];
    assert_eq!(
        released_with(thresholds.to_vec()).unwrap_err(),
        CardError::NearOnHalf
    );
    assert_eq!(
        decode_released(&thresholds).unwrap_err(),
        CardError::NearOnHalf
    );
}

#[test]
fn a_near_line_not_strictly_below_its_threshold_is_refused() {
    let [alarm, marker] = [released_thresholds()[0], released_thresholds()[1]];
    for (at, refused) in [
        (0, false),
        (10_678, false),
        (10_679, true),
        (10_680, true),
        (PROBABILITY_SCALE, true),
    ] {
        let near = Threshold {
            at,
            ..alarm_near_line()
        };
        let thresholds = [alarm, near, marker];
        let made = released_with(thresholds.to_vec());
        let read = decode_released(&thresholds);
        if refused {
            assert_eq!(made.unwrap_err(), CardError::NearNotBelow, "at {at}");
            assert_eq!(read.unwrap_err(), CardError::NearNotBelow, "at {at}");
        } else {
            assert_eq!(read.unwrap(), made.unwrap(), "at {at}");
        }
    }
}

#[test]
fn a_second_entry_of_one_rule_for_one_question_is_refused() {
    let [alarm, marker] = [released_thresholds()[0], released_thresholds()[1]];
    let near = alarm_near_line();
    let cases = [
        (
            "two of rule 1",
            vec![alarm, Threshold { at: 9_000, ..alarm }, marker],
        ),
        (
            "two of rule 2",
            vec![
                alarm,
                marker,
                Threshold {
                    at: 400_000,
                    ..marker
                },
            ],
        ),
        (
            "two near lines",
            vec![alarm, near, Threshold { at: 3_000, ..near }, marker],
        ),
        (
            "rule 1 and rule 2 on one question",
            vec![
                alarm,
                Threshold {
                    question: 0,
                    ..marker
                },
                marker,
            ],
        ),
    ];
    for (what, thresholds) in cases {
        assert_eq!(
            released_with(thresholds.clone()).unwrap_err(),
            CardError::DuplicateThreshold,
            "{what}"
        );
        assert_eq!(
            decode_released(&thresholds).unwrap_err(),
            CardError::DuplicateThreshold,
            "{what}"
        );
    }
}

#[test]
fn a_question_carries_at_most_two_thresholds_and_the_count_is_bounded_by_version() {
    // Derived from the rules: every set of the three rules on one question
    // (question 1, which the released card leaves without a threshold),
    // made into a card. The largest that is accepted is the most one
    // question carries.
    let entry = |rule: Rule| match rule {
        Rule::BenignOneInHundred => Threshold {
            question: 1,
            ..released_thresholds()[0]
        },
        Rule::Half => Threshold {
            question: 1,
            ..released_thresholds()[1]
        },
        Rule::BenignOneInTen => Threshold {
            question: 1,
            ..alarm_near_line()
        },
    };
    let mut accepted = Vec::new();
    for mask in 0_u8..8 {
        let rules: Vec<Rule> = Rule::ALL_V3
            .into_iter()
            .enumerate()
            .filter(|(bit, _)| (mask >> bit) & 1 == 1)
            .map(|(_, rule)| rule)
            .collect();
        let mut thresholds = released_thresholds();
        thresholds.extend(rules.iter().map(|rule| entry(*rule)));
        if released_with(thresholds).is_ok() {
            accepted.push(rules);
        }
    }
    assert_eq!(
        accepted,
        vec![
            vec![],
            vec![Rule::BenignOneInHundred],
            vec![Rule::Half],
            vec![Rule::BenignOneInHundred, Rule::BenignOneInTen],
        ]
    );
    assert_eq!(
        accepted.iter().map(Vec::len).max(),
        Some(THRESHOLDS_A_QUESTION_MAX)
    );
    // The count is judged before any entry is read: at its bound the bytes
    // then end inside the first entry, and past it the count is refused.
    // Version 3: every question of every set, two each; versions 1 and 2:
    // one each, as before.
    let v3_most = MODEL_QUESTION_SETS_MAX * QUESTIONS_MAX * THRESHOLDS_A_QUESTION_MAX;
    assert_eq!(v3_most, 512);
    for (card, most) in [
        (released_card(), v3_most),
        (released_card_v2(), MODEL_QUESTION_SETS_MAX * QUESTIONS_MAX),
    ] {
        let start = thresholds_start(&card);
        for (count, refusal) in [(most, CardError::Torn), (most + 1, CardError::Thresholds)] {
            let mut cut = card.encode()[..start].to_vec();
            u16_le(&mut cut, count);
            assert_eq!(
                ModelCard::decode(&cut).unwrap_err(),
                refusal,
                "version {} count {count}",
                card.version()
            );
        }
    }
}

#[test]
fn a_version_1_card_refuses_rule_3_as_before() {
    let card1 = &golden("card1-small.txt");
    let bytes = unhex(line(card1, "bytes"));
    let v1 = ModelCard::decode(&bytes).unwrap();
    assert_eq!(v1.version(), MODEL_CARD_VERSION);
    let alarm = v1.thresholds()[0];
    assert_eq!(alarm.rule, Rule::BenignOneInHundred);
    // A near line a version 3 card could carry: below the alarm, on rows.
    let near = Threshold {
        at: alarm.at / 2,
        rule: Rule::BenignOneInTen,
        ..alarm
    };
    let mut thresholds = v1.thresholds().to_vec();
    thresholds.push(near);
    assert_eq!(
        ModelCard::new(
            v1.description().clone(),
            v1.name(),
            v1.state(),
            thresholds,
            v1.measured().to_vec(),
            v1.limits().to_vec(),
        )
        .unwrap_err(),
        CardError::Rule
    );
    // Its bytes with the alarm's rule byte made 3: refused as they are read.
    let at = thresholds_start(&v1) + 2 + 2 + 2 + 4;
    assert_eq!(bytes[at], 1);
    let mut changed = bytes;
    changed[at] = 3;
    assert_eq!(ModelCard::decode(&changed).unwrap_err(), CardError::Rule);
    assert_eq!(CardError::Rule.name(), "redeye-model-card-rule");
}

#[test]
fn a_version_2_card_refuses_rule_3_as_before() {
    let [alarm, marker] = [released_thresholds()[0], released_thresholds()[1]];
    let near = alarm_near_line();
    // The pair a version 3 card carries, on the version 2 twin.
    assert_eq!(
        ModelCard::new(
            ModelDescriptionV2::new(released_fields().v2).unwrap(),
            "redeye-e-150m",
            WATCH,
            vec![alarm, near, marker],
            released_totals(),
            vec![Limit::LabRun, Limit::OneSeed],
        )
        .unwrap_err(),
        CardError::Rule
    );
    // And as the twin's bytes, by hand: refused as they are read.
    let twin = released_card_v2();
    let sets = twin.description().question_sets().to_vec();
    assert_eq!(sets, released().fields().v2.question_sets);
    let bytes = with_raw_thresholds(&twin, 3, &raw(&[alarm, near, marker]));
    assert_eq!(ModelCard::decode(&bytes).unwrap_err(), CardError::Rule);
    // The twin's own bytes still read.
    assert_eq!(
        ModelCard::decode(&with_raw_thresholds(&twin, 2, &raw(&[alarm, marker]))).unwrap(),
        twin
    );
}

#[test]
fn a_card_past_its_bound_with_its_pins_is_refused_and_its_version_2_twin_is_not() {
    // The most sets and weights files, ninety-six thresholds set on rows,
    // and the largest pins: the twin without them fits, the card with them
    // does not, so the pins are counted in the bound.
    let sets: Vec<QuestionSet> = (0..MODEL_QUESTION_SETS_MAX)
        .map(|n| QuestionSet::new("", vec![noul(&format!("set_{n}"))]).unwrap())
        .collect();
    let mut fields = released_fields();
    fields.v2.question_sets = sets.iter().map(QuestionSet::digest).collect();
    fields.v2.backbone_weights = (0..MODEL_WEIGHT_SHARDS_MAX)
        .map(|n| content(&u32::try_from(n).unwrap().to_le_bytes()))
        .collect();
    let thresholds: Vec<Threshold> = sets
        .iter()
        .flat_map(|set| {
            (0..12).map(|question| Threshold {
                set: set.digest(),
                question,
                at: 10_679,
                rule: Rule::BenignOneInHundred,
                rows: Some(filled(0x88)),
            })
        })
        .collect();
    let twin = ModelCard::new(
        ModelDescriptionV2::new(fields.v2.clone()).unwrap(),
        "redeye-e-150m",
        WATCH,
        thresholds.clone(),
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    assert!(twin.encode().len() < MODEL_CARD_BYTES_MAX);
    let pins = CheckpointPins {
        shards: distinct_shards(CARD_SHARDS_MAX),
        probe: Probe {
            tokens: vec![1; usize::try_from(fields.profile.window).unwrap()],
            heads: sets
                .iter()
                .map(|set| ProbeHead {
                    set: set.digest(),
                    bits: vec![0; QUESTIONS_MAX],
                })
                .collect(),
        },
        measured_on: MeasuredOn::RedeyeQ8,
    };
    assert_eq!(
        ModelCard::new_v3(
            ModelDescriptionV3::new(fields).unwrap(),
            "redeye-e-150m",
            WATCH,
            thresholds,
            Vec::new(),
            Vec::new(),
            pins,
        )
        .unwrap_err(),
        CardError::TooLarge
    );
    // A reader refuses bytes past the bound before it reads one.
    let mut past = released_card().encode();
    past.resize(MODEL_CARD_BYTES_MAX + 1, 0);
    assert_eq!(ModelCard::decode(&past).unwrap_err(), CardError::TooLarge);
}

#[test]
fn no_changed_byte_of_a_v3_card_reads_as_other_bytes() {
    let card = sharded_card();
    let bytes = card.encode();
    let description = 3..3 + card.description().encode().len();
    let mut taken = 0_usize;
    let mut refused = 0_usize;
    for at in 0..bytes.len() {
        for value in 0..=u8::MAX {
            if value == bytes[at] {
                continue;
            }
            let mut changed = bytes.clone();
            changed[at] = value;
            match ModelCard::decode(&changed) {
                Ok(read) => {
                    assert_eq!(read.encode(), changed, "byte {at} set to {value}");
                    assert_ne!(read.content_digest(), card.content_digest());
                    assert_eq!(
                        read.identity() != card.identity(),
                        description.contains(&at),
                        "byte {at} set to {value}"
                    );
                    taken += 1;
                }
                Err(error) => {
                    assert!(error.name().starts_with("redeye-model-"));
                    refused += 1;
                }
            }
        }
    }
    assert!(taken > 0 && refused > 0, "{taken} taken, {refused} refused");
}

// --- the operating points ----------------------------------------------------

#[test]
fn a_v3_cards_operating_points_are_its_version_2_twins() {
    let v1 = v1_set();
    let eight = eight_set();
    let sets = EncoderSets {
        v1: &v1,
        a2: Some(&eight),
    };
    let v3 = released_card();
    let v2 = released_card_v2();
    let pin = |card: &ModelCard| EncoderPin {
        card: card.content_digest(),
        tier: EncoderTier::E150M,
    };
    let points = v3
        .encoder_operating_points(&pin(&v3), sets, &shard_bytes())
        .unwrap();
    assert_eq!(
        points,
        v2.encoder_operating_points(&pin(&v2), sets, &shard_bytes())
            .unwrap()
    );
    assert_eq!(points.alarm(), 10_679);
    assert_eq!(points.marker(), PROBABILITY_SCALE / 2);
    // The alarm's near line moves nothing the binder reads: the card that
    // carries it binds to its version 2 twin's points.
    let near = near_card();
    assert_eq!(
        near.encoder_operating_points(&pin(&near), sets, &shard_bytes())
            .unwrap(),
        points
    );
    assert_eq!(points.secrets(), None);
    assert_eq!(points.a2_cuts(), &[None; 8]);
    // Every pin of a version 3 card leaves the operating points alone: they
    // read the thresholds and nothing of the pins.
    for measured_on in MeasuredOn::ALL {
        let card = ModelCard::new_v3(
            released(),
            "redeye-e-150m",
            WATCH,
            released_thresholds(),
            released_totals(),
            vec![Limit::LabRun, Limit::OneSeed],
            CheckpointPins {
                measured_on,
                ..released_pins()
            },
        )
        .unwrap();
        assert_eq!(
            card.encoder_operating_points(&pin(&card), sets, &shard_bytes())
                .unwrap(),
            points
        );
    }
    // The same refusals, in the same order.
    let wrong_pin = EncoderPin {
        card: v2.content_digest(),
        tier: EncoderTier::E150M,
    };
    assert_eq!(
        v3.encoder_operating_points(&wrong_pin, sets, &shard_bytes())
            .unwrap_err(),
        CardBindError::CardDigest
    );
    let other_tier = EncoderPin {
        card: v3.content_digest(),
        tier: EncoderTier::E380M,
    };
    for card in [&v3, &v2] {
        let tier = EncoderPin {
            card: card.content_digest(),
            ..other_tier
        };
        assert_eq!(
            card.encoder_operating_points(&tier, sets, &shard_bytes())
                .unwrap_err(),
            CardBindError::Tier
        );
        let mut shards = shard_bytes();
        shards[1].push(0);
        assert_eq!(
            card.encoder_operating_points(&pin(card), sets, &shards)
                .unwrap_err(),
            CardBindError::Weights
        );
        let one = one_set();
        assert_eq!(
            card.encoder_operating_points(
                &pin(card),
                EncoderSets { v1: &one, a2: None },
                &shard_bytes()
            )
            .unwrap_err(),
            CardBindError::QuestionSet
        );
    }
    let without_alarm = |version: u8| {
        let thresholds = vec![released_thresholds()[1]];
        if version == 3 {
            ModelCard::new_v3(
                released(),
                "redeye-e-150m",
                WATCH,
                thresholds,
                Vec::new(),
                Vec::new(),
                released_pins(),
            )
            .unwrap()
        } else {
            ModelCard::new(
                ModelDescriptionV2::new(released_fields().v2).unwrap(),
                "redeye-e-150m",
                WATCH,
                thresholds,
                Vec::new(),
                Vec::new(),
            )
            .unwrap()
        }
    };
    for version in [2, 3] {
        let card = without_alarm(version);
        assert_eq!(
            card.encoder_operating_points(&pin(&card), sets, &shard_bytes())
                .unwrap_err(),
            CardBindError::Alarm
        );
    }
}

// --- the goldens ---------------------------------------------------------------

/// A golden file's path.
fn golden_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(name)
}

/// A golden file's text.
fn golden(name: &str) -> String {
    let path = golden_path(name);
    std::fs::read_to_string(&path).unwrap_or_else(|error| {
        panic!(
            "{}: {error}\nGenerate it with: REDEYE_BLESS_VECTORS=1 cargo test -p redeye-model --test card3",
            path.display()
        )
    })
}

/// Compare `rendered` with the frozen version 3 golden `name`, or write it
/// when blessing.
fn frozen(name: &str, rendered: &str) {
    assert!(name.starts_with("identity3-") || name.starts_with("card3-"));
    if std::env::var_os("REDEYE_BLESS_VECTORS").is_some() {
        std::fs::write(golden_path(name), rendered).unwrap();
        println!("blessed {name}");
        return;
    }
    assert_eq!(golden(name), rendered, "{name} moved");
}

/// The value of the one line of `golden` that starts with `key`.
fn line<'a>(golden: &'a str, key: &str) -> &'a str {
    let mut found = golden
        .lines()
        .filter_map(|line| line.strip_prefix(key)?.strip_prefix('\t'));
    let value = found.next().unwrap();
    assert!(found.next().is_none(), "{key} twice");
    value
}

/// The version 3 identity golden: identity2-encoder.txt's lines for version
/// 2's fields, then one for each new field. `NAME<TAB>VALUE`, each ended by
/// one line feed; a digest is its 32 bytes in lowercase hex, an absent part
/// `absent`; a closed list's value is its byte, a tab, then its name; a
/// number is in decimal.
fn identity3_golden(description: &ModelDescriptionV3) -> String {
    let fields = &description.fields().v2;
    let digest_or_absent =
        |digest: Option<&DigestBytes>| digest.map_or_else(|| "absent".to_owned(), |d| hex(d));
    let mut text = format!("version\t{MODEL_IDENTITY_VERSION_V3}\n");
    writeln!(
        text,
        "format\t{}\t{}",
        fields.format.byte(),
        fields.format.name()
    )
    .unwrap();
    writeln!(text, "tier\t{}\t{}", fields.tier.byte(), fields.tier.name()).unwrap();
    writeln!(
        text,
        "backbone-configuration\t{}",
        hex(&fields.backbone_configuration)
    )
    .unwrap();
    writeln!(
        text,
        "backbone-tokenizer\t{}",
        hex(&fields.backbone_tokenizer)
    )
    .unwrap();
    for shard in &fields.backbone_weights {
        writeln!(text, "backbone-weights\t{}", hex(shard)).unwrap();
    }
    let adapters = fields.adapters.as_ref();
    writeln!(
        text,
        "adapter-configuration\t{}",
        digest_or_absent(adapters.map(|files| &files.configuration))
    )
    .unwrap();
    writeln!(
        text,
        "adapter-weights\t{}",
        digest_or_absent(adapters.map(|files| &files.weights))
    )
    .unwrap();
    writeln!(text, "head\t{}", digest_or_absent(fields.head.as_ref())).unwrap();
    let ModelShape::Encoder(shape) = &fields.shape else {
        panic!("a version 3 description is an encoder's");
    };
    writeln!(text, "shape\t{}", hex(shape)).unwrap();
    for set in &fields.question_sets {
        writeln!(text, "question-set\t{}", hex(set)).unwrap();
    }
    writeln!(text, "recipe\t{}", hex(&fields.recipe)).unwrap();
    let v3 = description.fields();
    writeln!(
        text,
        "prepass\t{}\t{}",
        v3.prepass.byte(),
        v3.prepass.name()
    )
    .unwrap();
    writeln!(text, "window\t{}", v3.profile.window).unwrap();
    writeln!(text, "overlap\t{}", v3.profile.overlap).unwrap();
    writeln!(text, "task-max\t{}", v3.profile.task_max).unwrap();
    writeln!(
        text,
        "framing\t{}\t{}",
        v3.framing.byte(),
        v3.framing.name()
    )
    .unwrap();
    writeln!(text, "bytes\t{}", hex(&description.encode())).unwrap();
    let mut preimage = vec![MODEL_IDENTITY_VERSION_V3];
    behind_length(&mut preimage, &[fields.format.byte()]);
    u16_le(&mut preimage, fields.backbone_weights.len());
    for shard in &fields.backbone_weights {
        behind_length(&mut preimage, shard);
    }
    let adapter_weights = fields.adapters.map(|files| files.weights);
    behind_length(
        &mut preimage,
        adapter_weights.as_ref().map_or(&[][..], |w| &w[..]),
    );
    behind_length(
        &mut preimage,
        fields.head.as_ref().map_or(&[][..], |h| &h[..]),
    );
    writeln!(text, "weights-preimage\t{}", hex(&preimage)).unwrap();
    writeln!(text, "identity\t{}", hex(description.identity().as_bytes())).unwrap();
    writeln!(text, "weights\t{}", hex(&description.weights())).unwrap();
    text
}

/// The version 3 card golden: one line for each part in the card's order,
/// `NAME<TAB>VALUE`, as tests/golden/card1-small.txt writes version 1's,
/// then the pins. A threshold is its set's place, the question's place, the
/// threshold, the rule's byte and name, and the rows' digest or `-`; a
/// total its measure's byte and name, the count and what it is out of. A
/// shard is its SHA-256 in hex; a probe token its id in decimal; a probe
/// head its set's place, its set's digest, then each score as eight
/// lowercase hex digits (the binary32 bits), separated by spaces.
fn card3_golden(card: &ModelCard) -> String {
    let sets = card.description().question_sets();
    let Description::V3(description) = card.description() else {
        panic!("a version 3 card");
    };
    let mut text = format!("version\t{}\n", card.version());
    writeln!(text, "description\t{}", hex(&description.encode())).unwrap();
    writeln!(text, "name\t{}", card.name()).unwrap();
    let state = card.state();
    writeln!(text, "mode\t{}\t{}", state.mode as u8, state.mode.name()).unwrap();
    writeln!(text, "tuned\t{}", u8::from(state.tuned)).unwrap();
    writeln!(text, "qualified\t{}", u8::from(state.qualified)).unwrap();
    for threshold in card.thresholds() {
        let place = sets.iter().position(|set| *set == threshold.set).unwrap();
        writeln!(
            text,
            "threshold\t{place}\t{}\t{}\t{}\t{}\t{}",
            threshold.question,
            threshold.at,
            threshold.rule as u8,
            threshold.rule.name(),
            threshold
                .rows
                .as_ref()
                .map_or_else(|| "-".to_owned(), |rows| hex(rows))
        )
        .unwrap();
    }
    for total in card.measured() {
        writeln!(
            text,
            "measured\t{}\t{}\t{}\t{}",
            total.measure as u8,
            total.measure.name(),
            total.count,
            total.of
        )
        .unwrap();
    }
    for limit in card.limits() {
        writeln!(text, "limit\t{}\t{}", *limit as u8, limit.name()).unwrap();
    }
    let pins = card.pins().unwrap();
    for shard in &pins.shards {
        writeln!(text, "shard\t{}", hex(shard)).unwrap();
    }
    for token in &pins.probe.tokens {
        writeln!(text, "probe-token\t{token}").unwrap();
    }
    for head in &pins.probe.heads {
        let place = sets.iter().position(|set| *set == head.set).unwrap();
        let bits: Vec<String> = head.bits.iter().map(|bits| format!("{bits:08x}")).collect();
        writeln!(
            text,
            "probe-head\t{place}\t{}\t{}",
            hex(&head.set),
            bits.join(" ")
        )
        .unwrap();
    }
    writeln!(
        text,
        "measured-on\t{}\t{}",
        pins.measured_on.byte(),
        pins.measured_on.name()
    )
    .unwrap();
    writeln!(text, "bytes\t{}", hex(&card.encode())).unwrap();
    writeln!(text, "content-digest\t{}", hex(&card.content_digest())).unwrap();
    writeln!(text, "identity\t{}", hex(card.identity().as_bytes())).unwrap();
    writeln!(text, "weights\t{}", hex(&card.description().weights())).unwrap();
    text
}

/// The closed lists and the bounds a version 3 writer needs, one line each.
fn card3_lists() -> String {
    let mut text = String::new();
    for prepass in Prepass::ALL {
        writeln!(text, "prepass\t{}\t{}", prepass.byte(), prepass.name()).unwrap();
    }
    for framing in Framing::ALL {
        writeln!(text, "framing\t{}\t{}", framing.byte(), framing.name()).unwrap();
    }
    for rule in Rule::ALL_V3 {
        let rows = if rule.on_rows() { "rows" } else { "no-rows" };
        writeln!(text, "rule\t{}\t{}\t{rows}", rule as u8, rule.name()).unwrap();
    }
    for measured_on in MeasuredOn::ALL {
        writeln!(
            text,
            "measured-on\t{}\t{}",
            measured_on.byte(),
            measured_on.name()
        )
        .unwrap();
    }
    for format in ModelFormat::ALL {
        if format.is_encoder() {
            writeln!(text, "format\t{}\t{}", format.byte(), format.name()).unwrap();
        }
    }
    for tier in EncoderTier::ALL {
        let tier = ModelTier::Encoder(tier);
        writeln!(text, "tier\t{}\t{}", tier.byte(), tier.name()).unwrap();
    }
    writeln!(text, "bound\tcard-shards-max\t{CARD_SHARDS_MAX}").unwrap();
    writeln!(text, "bound\tprobe-tokens-max\twindow").unwrap();
    writeln!(text, "bound\tquestion-sets-max\t{MODEL_QUESTION_SETS_MAX}").unwrap();
    writeln!(text, "bound\tquestions-max\t{QUESTIONS_MAX}").unwrap();
    writeln!(
        text,
        "bound\tthresholds-a-question-max\t{THRESHOLDS_A_QUESTION_MAX}"
    )
    .unwrap();
    writeln!(text, "bound\tweight-shards-max\t{MODEL_WEIGHT_SHARDS_MAX}").unwrap();
    writeln!(text, "bound\tcard-bytes-max\t{MODEL_CARD_BYTES_MAX}").unwrap();
    text
}

#[test]
fn the_v3_description_matches_the_identity3_golden() {
    frozen("identity3-encoder.txt", &identity3_golden(&released()));
    let golden = &golden("identity3-encoder.txt");
    let read = ModelDescriptionV3::decode(&unhex(line(golden, "bytes"))).unwrap();
    assert_eq!(read, released());
    assert_eq!(hex(read.identity().as_bytes()), line(golden, "identity"));
    assert_eq!(hex(&read.weights()), line(golden, "weights"));
    assert_eq!(
        hex(&tagged_by_hand(0x63, &unhex(line(golden, "bytes")))),
        line(golden, "identity")
    );
    assert_eq!(
        hex(&tagged_by_hand(
            0x64,
            &unhex(line(golden, "weights-preimage"))
        )),
        line(golden, "weights")
    );
    assert_eq!(line(golden, "window"), "2048");
    assert_eq!(line(golden, "overlap"), "64");
    assert_eq!(line(golden, "task-max"), "384");
}

#[test]
fn the_v3_cards_match_their_goldens() {
    let goldens = [
        (near_card(), "card3-encoder.txt"),
        (sharded_card(), "card3-sharded.txt"),
        (dynamic_card(), "card3-dynamic.txt"),
    ];
    for (card, name) in goldens {
        frozen(name, &card3_golden(&card));
        let golden = &golden(name);
        // Read back from the file alone: its bytes are a card, and the
        // card's digests are the file's, by hand too.
        let bytes = unhex(line(golden, "bytes"));
        let read = ModelCard::decode(&bytes).unwrap();
        assert_eq!(read, card);
        assert_eq!(hex(&read.content_digest()), line(golden, "content-digest"));
        assert_eq!(
            hex(&content_by_hand(&bytes)),
            line(golden, "content-digest")
        );
        assert_eq!(hex(read.identity().as_bytes()), line(golden, "identity"));
        let description = unhex(line(golden, "description"));
        assert_eq!(
            hex(&tagged_by_hand(0x63, &description)),
            line(golden, "identity")
        );
        assert_eq!(bytes[0], MODEL_CARD_VERSION_V3);
        assert_eq!(bytes[3..3 + description.len()], description[..]);
    }
    // The released card's description is the identity golden's.
    assert_eq!(
        line(&golden("card3-encoder.txt"), "description"),
        line(&golden("identity3-encoder.txt"), "bytes")
    );
    frozen("card3-lists.txt", &card3_lists());
}

#[test]
fn every_older_golden_still_reads_byte_for_byte() {
    let identity1 = &golden("identity1-small.txt");
    let bytes = unhex(line(identity1, "bytes"));
    let read = ModelDescription::decode(&bytes).unwrap();
    assert_eq!(read.encode(), bytes);
    assert_eq!(hex(read.identity().as_bytes()), line(identity1, "identity"));
    assert_eq!(
        Description::decode(&bytes).unwrap().version(),
        MODEL_IDENTITY_VERSION
    );

    let identity2 = &golden("identity2-encoder.txt");
    let bytes = unhex(line(identity2, "bytes"));
    let read = ModelDescriptionV2::decode(&bytes).unwrap();
    assert_eq!(read.encode(), bytes);
    assert_eq!(hex(read.identity().as_bytes()), line(identity2, "identity"));
    assert_eq!(hex(&read.weights()), line(identity2, "weights"));
    assert_eq!(
        Description::decode(&bytes).unwrap().version(),
        MODEL_IDENTITY_VERSION_V2
    );

    let card1 = &golden("card1-small.txt");
    let bytes = unhex(line(card1, "bytes"));
    let read = ModelCard::decode(&bytes).unwrap();
    assert_eq!(read.encode(), bytes);
    assert_eq!(read.version(), MODEL_CARD_VERSION);
    assert_eq!(read.pins(), None);
    assert_eq!(hex(read.identity().as_bytes()), line(card1, "identity"));
}
