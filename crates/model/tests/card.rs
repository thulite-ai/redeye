//! The model's identity and its card: one description hashed one way, a
//! test for every field that it alone moves the identity, the card's
//! canonical bounded bytes, every refusal by name, and the golden vectors
//! the Python reference is held to.
//!
//! Every value in these vectors is made up for the vector. They describe no
//! model that exists.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    reason = "a test reports by panicking - that is what the harness is for"
)]

use core::fmt::Write as _;

use redeye_core::bounds::model::{
    MODEL_CARD_BYTES_MAX, MODEL_NAME_BYTES_MAX, MODEL_NAME_BYTES_MIN, MODEL_QUESTION_SETS_MAX,
    QUESTIONS_MAX,
};
use redeye_core::bounds::{NAME_BYTES_MAX, PROBABILITY_SCALE};
use redeye_core::hash::DigestBytes;
use redeye_core::hash::blake3::Hasher;
use redeye_core::name::Name;
use redeye_core::wire::{DigestTag, ModelIdentity};
use redeye_model::card::{
    CardError, Limit, MODEL_CARD_VERSION, Measure, Mode, ModelCard, Rule, State, Threshold, Total,
};
use redeye_model::identity::{
    AdapterFiles, BackboneFiles, IdentityError, MODEL_IDENTITY_VERSION, ModelDescription,
    ModelFields,
};
use redeye_model::layout::LAYOUT_VERSION;
use redeye_model::question::{Caution, Question, QuestionSet, Shape};
use redeye_model::tier::Tier;

// --- the vectors' values -------------------------------------------------

/// A stand-in for a file's content digest: one byte, thirty-two times.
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

/// The vectors' larger question set: three yes-or-no questions.
fn three() -> DigestBytes {
    QuestionSet::new(
        "",
        vec![noul("instructions"), noul("secrets"), noul("unasked")],
    )
    .unwrap()
    .digest()
}

/// The vectors' smaller question set: one question.
fn one() -> DigestBytes {
    QuestionSet::new("", vec![noul("instructions")])
        .unwrap()
        .digest()
}

fn fields() -> ModelFields {
    ModelFields {
        tier: Tier::S,
        backbone: BackboneFiles {
            configuration: filled(0x11),
            tokenizer: filled(0x22),
            weights: filled(0x33),
        },
        adapters: AdapterFiles {
            configuration: filled(0x44),
            weights: filled(0x55),
        },
        head: filled(0x66),
        layout: LAYOUT_VERSION,
        question_sets: vec![three(), one()],
        recipe: filled(0x77),
    }
}

fn description() -> ModelDescription {
    ModelDescription::new(fields()).unwrap()
}

/// Where a question set stands in the vectors' description.
fn place(set: &DigestBytes) -> u16 {
    let description = description();
    let place = description
        .fields()
        .question_sets
        .iter()
        .position(|held| held == set)
        .unwrap();
    u16::try_from(place).unwrap()
}

const WATCH: State = State {
    mode: Mode::WatchOnly,
    tuned: false,
    qualified: false,
};

fn thresholds() -> Vec<Threshold> {
    vec![
        Threshold {
            set: three(),
            question: 0,
            at: 712_796,
            rule: Rule::BenignOneInHundred,
            rows: Some(filled(0x88)),
        },
        Threshold {
            set: three(),
            question: 2,
            at: PROBABILITY_SCALE / 2,
            rule: Rule::Half,
            rows: None,
        },
    ]
}

/// A total for every measure, in the list's order.
const MEASURED: [(u32, u32); 11] = [
    (950, 1_000),
    (12, 600),
    (5, 3_000),
    (29, 30),
    (1, 30),
    (1_500, 1_700),
    (2_700, 3_000),
    (200, 3_000),
    (20, 300),
    (18, 25),
    (990_000, PROBABILITY_SCALE),
];

fn measured() -> Vec<Total> {
    Measure::ALL
        .into_iter()
        .zip(MEASURED)
        .map(|(measure, (count, of))| Total { measure, count, of })
        .collect()
}

fn card() -> ModelCard {
    ModelCard::new(
        description(),
        "redeye-s",
        WATCH,
        thresholds(),
        measured(),
        Limit::ALL.to_vec(),
    )
    .unwrap()
}

// --- bytes written by hand -----------------------------------------------

/// `bytes` behind a two-byte little-endian length.
fn behind_length(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&u16::try_from(bytes.len()).unwrap().to_le_bytes());
    out.extend_from_slice(bytes);
}

/// A description's bytes written part by part with no help from the crate's
/// encoder, so that a hostile one can be written too.
#[derive(Clone)]
struct RawDescription {
    version: u8,
    tier: Vec<u8>,
    /// Backbone configuration, tokenizer and weights; adapter configuration
    /// and weights; the head.
    files: [Vec<u8>; 6],
    layout: Vec<u8>,
    /// The count written; the number of sets unless a case lies.
    count: Option<u16>,
    sets: Vec<Vec<u8>>,
    recipe: Vec<u8>,
    trailing: Vec<u8>,
}

impl RawDescription {
    fn vector() -> RawDescription {
        let mut sets = vec![three().to_vec(), one().to_vec()];
        sets.sort();
        RawDescription {
            version: 1,
            tier: vec![1],
            files: [0x11, 0x22, 0x33, 0x44, 0x55, 0x66].map(|byte| filled(byte).to_vec()),
            layout: vec![1],
            count: None,
            sets,
            recipe: filled(0x77).to_vec(),
            trailing: Vec::new(),
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let mut out = vec![self.version];
        behind_length(&mut out, &self.tier);
        for file in &self.files {
            behind_length(&mut out, file);
        }
        behind_length(&mut out, &self.layout);
        let count = self
            .count
            .unwrap_or_else(|| u16::try_from(self.sets.len()).unwrap());
        out.extend_from_slice(&count.to_le_bytes());
        for set in &self.sets {
            behind_length(&mut out, set);
        }
        behind_length(&mut out, &self.recipe);
        out.extend_from_slice(&self.trailing);
        out
    }
}

/// One threshold as its bytes say it.
#[derive(Clone)]
struct RawThreshold {
    place: u16,
    question: u16,
    at: u32,
    rule: u8,
    /// The rows byte and whatever follows it.
    rows: Vec<u8>,
}

/// A card's bytes written part by part with no help from the crate's
/// encoder.
#[derive(Clone)]
struct RawCard {
    version: u8,
    description: Vec<u8>,
    name: Vec<u8>,
    state: [u8; 3],
    threshold_count: Option<u16>,
    thresholds: Vec<RawThreshold>,
    measured_count: Option<u16>,
    measured: Vec<(u8, u32, u32)>,
    limit_count: Option<u16>,
    limits: Vec<u8>,
    trailing: Vec<u8>,
}

impl RawCard {
    fn vector() -> RawCard {
        let mut rows = vec![1];
        rows.extend_from_slice(&filled(0x88));
        RawCard {
            version: 1,
            description: RawDescription::vector().bytes(),
            name: b"redeye-s".to_vec(),
            state: [1, 0, 0],
            threshold_count: None,
            thresholds: vec![
                RawThreshold {
                    place: place(&three()),
                    question: 0,
                    at: 712_796,
                    rule: 1,
                    rows,
                },
                RawThreshold {
                    place: place(&three()),
                    question: 2,
                    at: 500_000,
                    rule: 2,
                    rows: vec![0],
                },
            ],
            measured_count: None,
            measured: (1..=11)
                .zip(MEASURED)
                .map(|(measure, (count, of))| (measure, count, of))
                .collect(),
            limit_count: None,
            limits: vec![1, 2, 3, 4, 5],
            trailing: Vec::new(),
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let count = |stated: Option<u16>, held: usize| {
            stated
                .unwrap_or_else(|| u16::try_from(held).unwrap())
                .to_le_bytes()
        };
        let mut out = vec![self.version];
        behind_length(&mut out, &self.description);
        behind_length(&mut out, &self.name);
        out.extend_from_slice(&self.state);
        out.extend_from_slice(&count(self.threshold_count, self.thresholds.len()));
        for threshold in &self.thresholds {
            out.extend_from_slice(&threshold.place.to_le_bytes());
            out.extend_from_slice(&threshold.question.to_le_bytes());
            out.extend_from_slice(&threshold.at.to_le_bytes());
            out.push(threshold.rule);
            out.extend_from_slice(&threshold.rows);
        }
        out.extend_from_slice(&count(self.measured_count, self.measured.len()));
        for (measure, counted, of) in &self.measured {
            out.push(*measure);
            out.extend_from_slice(&counted.to_le_bytes());
            out.extend_from_slice(&of.to_le_bytes());
        }
        out.extend_from_slice(&count(self.limit_count, self.limits.len()));
        out.extend_from_slice(&self.limits);
        out.extend_from_slice(&self.trailing);
        out
    }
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

// --- the identity ----------------------------------------------------------

#[test]
fn a_descriptions_bytes_are_the_version_then_every_field_behind_its_length() {
    let bytes = description().encode();
    assert_eq!(bytes, RawDescription::vector().bytes());
    assert_eq!(bytes[0], MODEL_IDENTITY_VERSION);
    // The version, the tier, six files, the layout, the count, two sets and
    // the recipe.
    assert_eq!(bytes.len(), 1 + 3 + 6 * 34 + 3 + 2 + 2 * 34 + 34);
    assert_eq!(ModelDescription::decode(&bytes).unwrap(), description());

    // The largest: the other tier and every question set the bound allows.
    let mut largest = fields();
    largest.tier = Tier::M;
    largest.question_sets = (0..MODEL_QUESTION_SETS_MAX)
        .map(|at| filled(0xd0 + u8::try_from(at).unwrap()))
        .collect();
    let largest = ModelDescription::new(largest).unwrap();
    let bytes = largest.encode();
    assert_eq!(bytes[1..4], [1, 0, 2]);
    assert_eq!(ModelDescription::decode(&bytes).unwrap(), largest);
}

/// What `tagged` computes underneath, written out with nothing but BLAKE3:
/// the section 9.3 frame for content (the context's ASCII, a zero byte,
/// version 1 as two little-endian bytes, the payload's length as eight), then
/// the payload, which is the tag byte followed by the canonical bytes. This
/// is what the lab's Python has to reproduce.
#[test]
fn an_identity_is_blake3_over_the_content_frame_the_tag_and_the_bytes() {
    assert_eq!(DigestTag::ModelIdentity as u8, 0x63);
    assert_eq!(DigestTag::ModelWeights as u8, 0x64);
    let by_hand = |tag: u8, body: &[u8]| -> DigestBytes {
        let mut framed = b"REDEYE-CONTENT-V1".to_vec();
        framed.push(0);
        framed.extend_from_slice(&1_u16.to_le_bytes());
        framed.extend_from_slice(&(u64::try_from(body.len()).unwrap() + 1).to_le_bytes());
        framed.push(tag);
        framed.extend_from_slice(body);
        Hasher::hash(&framed)
    };

    let description = description();
    let bytes = RawDescription::vector().bytes();
    let identity = by_hand(0x63, &bytes);
    assert_eq!(*description.identity().as_bytes(), identity);
    assert_eq!(
        description.identity(),
        ModelIdentity::of_canonical_description(&bytes)
    );
    assert_eq!(
        description.identity(),
        ModelIdentity::from_unverified_bytes(identity)
    );

    // The weights: the version, then the backbone's weights, the adapters'
    // and the head, each behind its length, under the other tag.
    let mut weights = vec![MODEL_IDENTITY_VERSION];
    for byte in [0x33, 0x55, 0x66] {
        behind_length(&mut weights, &filled(byte));
    }
    assert_eq!(description.weights(), by_hand(0x64, &weights));
    assert_ne!(description.weights(), by_hand(0x63, &weights));
}

/// The vectors' description after one change, which must move the identity.
fn changed(change: impl FnOnce(&mut ModelFields)) -> ModelDescription {
    let mut changed = fields();
    change(&mut changed);
    let changed = ModelDescription::new(changed).unwrap();
    assert_ne!(
        changed.identity(),
        description().identity(),
        "the change left the identity alone"
    );
    assert_ne!(changed.encode(), description().encode());
    changed
}

#[test]
fn the_tier_alone_changes_the_identity() {
    changed(|fields| fields.tier = Tier::M);
}

#[test]
fn the_backbone_configuration_alone_changes_the_identity() {
    changed(|fields| fields.backbone.configuration = filled(0xa1));
}

#[test]
fn the_backbone_tokenizer_alone_changes_the_identity() {
    changed(|fields| fields.backbone.tokenizer = filled(0xa2));
}

#[test]
fn the_backbone_weights_alone_change_the_identity() {
    changed(|fields| fields.backbone.weights = filled(0xa3));
}

#[test]
fn the_adapter_configuration_alone_changes_the_identity() {
    changed(|fields| fields.adapters.configuration = filled(0xa4));
}

#[test]
fn the_adapter_weights_alone_change_the_identity() {
    changed(|fields| fields.adapters.weights = filled(0xa5));
}

#[test]
fn the_head_alone_changes_the_identity() {
    changed(|fields| fields.head = filled(0xa6));
}

/// Layout 1 is the only one there is, so no second description can be made
/// to compare. The test reads the layout's field where the bytes hold it,
/// changes it there, and shows the changed bytes are another identity and
/// are refused as a description.
#[test]
fn the_layout_alone_changes_the_identity() {
    let bytes = description().encode();
    // After the version, the tier and six files.
    let at = 1 + 3 + 6 * 34;
    assert_eq!(bytes[at..at + 3], [1, 0, LAYOUT_VERSION]);
    let mut other = bytes;
    other[at + 2] = LAYOUT_VERSION + 1;
    assert_ne!(
        ModelIdentity::of_canonical_description(&other),
        description().identity()
    );
    assert_eq!(
        ModelDescription::decode(&other).unwrap_err(),
        IdentityError::Layout
    );
    let mut fields = fields();
    fields.layout = LAYOUT_VERSION + 1;
    assert_eq!(
        ModelDescription::new(fields).unwrap_err(),
        IdentityError::Layout
    );
}

#[test]
fn the_question_sets_alone_change_the_identity() {
    // Another set in one's place, one set fewer and one more: three models.
    let other = changed(|fields| fields.question_sets = vec![three(), filled(0xa7)]);
    let fewer = changed(|fields| fields.question_sets = vec![three()]);
    let more = changed(|fields| fields.question_sets.push(filled(0xa7)));
    assert_ne!(other.identity(), fewer.identity());
    assert_ne!(other.identity(), more.identity());
    assert_ne!(fewer.identity(), more.identity());
}

#[test]
fn the_recipe_alone_changes_the_identity() {
    changed(|fields| fields.recipe = filled(0xa8));
}

/// A digest counts for what it is in, not for its value: the same two
/// digests the other way round are another model.
#[test]
fn the_same_digests_in_other_places_are_another_model() {
    changed(|fields| {
        core::mem::swap(
            &mut fields.backbone.configuration,
            &mut fields.backbone.tokenizer,
        );
    });
    changed(|fields| core::mem::swap(&mut fields.backbone.weights, &mut fields.adapters.weights));
    changed(|fields| core::mem::swap(&mut fields.head, &mut fields.recipe));
}

#[test]
fn question_sets_listed_in_any_order_are_one_model() {
    let mut reversed = fields();
    reversed.question_sets.reverse();
    let reversed = ModelDescription::new(reversed).unwrap();
    assert_eq!(reversed, description());
    assert_eq!(reversed.encode(), description().encode());
    assert_eq!(reversed.identity(), description().identity());
    let sets = &reversed.fields().question_sets;
    assert!(sets[0] < sets[1], "the sets do not ascend");
}

#[test]
fn the_weights_digest_moves_with_a_weight_bearing_field_and_no_other() {
    let base = description().weights();
    let bearing: [fn(&mut ModelFields); 3] = [
        |fields| fields.backbone.weights = filled(0xb1),
        |fields| fields.adapters.weights = filled(0xb2),
        |fields| fields.head = filled(0xb3),
    ];
    let mut seen = vec![base];
    for change in bearing {
        let weights = changed(change).weights();
        assert!(!seen.contains(&weights), "a weight left the digest alone");
        seen.push(weights);
    }
    let others: [fn(&mut ModelFields); 6] = [
        |fields| fields.tier = Tier::M,
        |fields| fields.backbone.configuration = filled(0xb4),
        |fields| fields.backbone.tokenizer = filled(0xb5),
        |fields| fields.adapters.configuration = filled(0xb6),
        |fields| fields.question_sets = vec![three()],
        |fields| fields.recipe = filled(0xb7),
    ];
    for change in others {
        // Another identity, the same weights.
        assert_eq!(changed(change).weights(), base);
    }
    // The three weights are told apart by place, as the identity's fields
    // are.
    let swapped = changed(|fields| {
        core::mem::swap(&mut fields.backbone.weights, &mut fields.head);
    });
    assert_ne!(swapped.weights(), base);
}

#[test]
fn a_description_made_from_fields_refuses_each_rule_by_name() {
    let refused = |change: fn(&mut ModelFields)| {
        let mut fields = fields();
        change(&mut fields);
        ModelDescription::new(fields).unwrap_err()
    };
    assert_eq!(
        refused(|fields| fields.question_sets.clear()),
        IdentityError::QuestionSets
    );
    assert_eq!(
        refused(|fields| {
            fields.question_sets = (0..=MODEL_QUESTION_SETS_MAX)
                .map(|at| filled(0xd0 + u8::try_from(at).unwrap()))
                .collect();
        }),
        IdentityError::QuestionSets
    );
    assert_eq!(
        refused(|fields| fields.question_sets = vec![three(), one(), three()]),
        IdentityError::DuplicateQuestionSet
    );
    assert_eq!(refused(|fields| fields.layout = 0), IdentityError::Layout);
}

fn read_raw(change: impl FnOnce(&mut RawDescription)) -> IdentityError {
    let mut raw = RawDescription::vector();
    change(&mut raw);
    ModelDescription::decode(&raw.bytes()).unwrap_err()
}

#[test]
fn a_description_read_from_bytes_refuses_each_rule_by_name() {
    assert_eq!(read_raw(|raw| raw.version = 0), IdentityError::Version);
    assert_eq!(read_raw(|raw| raw.version = 2), IdentityError::Version);
    assert_eq!(
        read_raw(|raw| raw.trailing = vec![0]),
        IdentityError::Trailing
    );
    assert_eq!(read_raw(|raw| raw.tier = vec![0]), IdentityError::Tier);
    assert_eq!(read_raw(|raw| raw.tier = vec![3]), IdentityError::Tier);
    assert_eq!(read_raw(|raw| raw.tier = vec![1, 0]), IdentityError::Field);
    assert_eq!(read_raw(|raw| raw.tier = Vec::new()), IdentityError::Field);
    assert_eq!(read_raw(|raw| raw.layout = vec![2]), IdentityError::Layout);
    assert_eq!(
        read_raw(|raw| raw.layout = vec![1, 1]),
        IdentityError::Field
    );
    for file in 0..6 {
        // One byte short, then one byte long.
        assert_eq!(
            read_raw(|raw| raw.files[file].truncate(31)),
            IdentityError::Field
        );
        assert_eq!(
            read_raw(|raw| raw.files[file].push(0)),
            IdentityError::Field
        );
    }
    assert_eq!(read_raw(|raw| raw.sets[1].push(0)), IdentityError::Field);
    assert_eq!(
        read_raw(|raw| raw.recipe.truncate(31)),
        IdentityError::Field
    );

    assert_eq!(
        read_raw(|raw| raw.sets.clear()),
        IdentityError::QuestionSets
    );
    // A count past the bound is refused as a count before any set is read:
    // here nothing follows it at all.
    let past = u16::try_from(MODEL_QUESTION_SETS_MAX).unwrap() + 1;
    assert_eq!(
        read_raw(|raw| {
            raw.count = Some(past);
            raw.sets.clear();
            raw.recipe.clear();
        }),
        IdentityError::QuestionSets
    );
    assert_eq!(
        read_raw(|raw| raw.count = Some(u16::MAX)),
        IdentityError::QuestionSets
    );
    assert_eq!(
        read_raw(|raw| raw.sets[1] = raw.sets[0].clone()),
        IdentityError::DuplicateQuestionSet
    );
    assert_eq!(
        read_raw(|raw| raw.sets.reverse()),
        IdentityError::NotCanonical
    );

    // Every cut is torn, wherever it falls.
    let bytes = description().encode();
    for cut in 0..bytes.len() {
        assert_eq!(
            ModelDescription::decode(&bytes[..cut]).unwrap_err(),
            IdentityError::Torn,
            "cut at {cut}"
        );
    }
}

#[test]
fn every_description_refusal_has_its_own_name() {
    let names = [
        (IdentityError::Version, "redeye-model-identity-version"),
        (IdentityError::Torn, "redeye-model-identity-torn"),
        (IdentityError::Trailing, "redeye-model-identity-trailing"),
        (IdentityError::Field, "redeye-model-identity-field"),
        (IdentityError::Tier, "redeye-model-identity-tier"),
        (IdentityError::Layout, "redeye-model-identity-layout"),
        (
            IdentityError::QuestionSets,
            "redeye-model-identity-question-sets",
        ),
        (
            IdentityError::DuplicateQuestionSet,
            "redeye-model-identity-duplicate-question-set",
        ),
        (
            IdentityError::NotCanonical,
            "redeye-model-identity-not-canonical",
        ),
    ];
    let mut seen = Vec::new();
    for (error, name) in names {
        assert_eq!(error.name(), name);
        assert!(!seen.contains(&name), "{name} twice");
        seen.push(name);
    }
}

// --- the card --------------------------------------------------------------

#[test]
fn a_cards_bytes_are_its_parts_in_the_modules_order() {
    let card = card();
    let bytes = card.encode();
    assert_eq!(bytes, RawCard::vector().bytes());
    assert_eq!(bytes[0], MODEL_CARD_VERSION);
    assert_eq!(ModelCard::decode(&bytes).unwrap(), card);

    assert_eq!(card.name(), "redeye-s");
    assert_eq!(card.state(), WATCH);
    assert_eq!(card.thresholds(), thresholds());
    assert_eq!(card.measured(), measured());
    assert_eq!(card.limits(), Limit::ALL);
    assert_eq!(card.description(), &description());
}

/// The card holds the description and not the identity: the identity is
/// worked out from what the card says the model is, so a card cannot name a
/// model it does not describe.
#[test]
fn a_cards_identity_is_recomputed_from_the_description_it_holds() {
    let card = card();
    let bytes = card.encode();
    assert_eq!(card.identity(), description().identity());
    let identity = *card.identity().as_bytes();
    assert!(
        !bytes
            .windows(identity.len())
            .any(|window| window == identity),
        "the card carries its identity"
    );

    // The same card for a model with another head is another identity.
    let mut other = fields();
    other.head = filled(0xc1);
    let other = ModelCard::new(
        ModelDescription::new(other).unwrap(),
        "redeye-s",
        WATCH,
        thresholds(),
        measured(),
        Limit::ALL.to_vec(),
    )
    .unwrap();
    assert_ne!(other.identity(), card.identity());

    // And a changed threshold is the same model.
    let mut moved = thresholds();
    moved[0].at -= 1;
    let moved = ModelCard::new(
        description(),
        "redeye-s",
        WATCH,
        moved,
        measured(),
        Limit::ALL.to_vec(),
    )
    .unwrap();
    assert_ne!(moved.encode(), bytes);
    assert_eq!(moved.identity(), card.identity());
}

#[test]
fn a_cards_lists_given_in_any_order_are_one_card() {
    let mut thresholds = thresholds();
    thresholds.reverse();
    // A threshold in the other set too, given first though it may sort last.
    let lone = Threshold {
        set: one(),
        question: 0,
        at: 1,
        rule: Rule::Half,
        rows: None,
    };
    let mut ordered = self::thresholds();
    ordered.push(lone);
    thresholds.insert(0, lone);
    let mut measured = measured();
    measured.reverse();
    let mut limits = Limit::ALL.to_vec();
    limits.rotate_left(2);

    let shuffled = ModelCard::new(
        description(),
        "redeye-s",
        WATCH,
        thresholds,
        measured,
        limits,
    )
    .unwrap();
    let straight = ModelCard::new(
        description(),
        "redeye-s",
        WATCH,
        ordered,
        self::measured(),
        Limit::ALL.to_vec(),
    )
    .unwrap();
    assert_eq!(shuffled, straight);
    assert_eq!(shuffled.encode(), straight.encode());
    let places: Vec<(u16, u16)> = shuffled
        .thresholds()
        .iter()
        .map(|threshold| (place(&threshold.set), threshold.question))
        .collect();
    assert!(places.is_sorted(), "{places:?}");
    assert!(shuffled.measured().is_sorted_by_key(|total| total.measure));
    assert!(shuffled.limits().is_sorted());
}

/// A card with nothing measured, no threshold and no limit is still a card.
#[test]
fn a_card_may_hold_empty_lists_and_any_state() {
    let state = State {
        mode: Mode::WatchOnly,
        tuned: true,
        qualified: true,
    };
    let bare = ModelCard::new(
        description(),
        "red",
        state,
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let bytes = bare.encode();
    let read = ModelCard::decode(&bytes).unwrap();
    assert_eq!(read, bare);
    assert_eq!(read.state(), state);
    assert!(read.thresholds().is_empty() && read.measured().is_empty() && read.limits().is_empty());
    // The state is three bytes after the name, which is three bytes here.
    let at = 1 + 2 + description().encode().len() + 2 + 3;
    assert_eq!(bytes[at..at + 3], [1, 1, 1]);
}

fn made(
    name: &str,
    thresholds: Vec<Threshold>,
    measured: Vec<Total>,
    limits: Vec<Limit>,
) -> Result<ModelCard, CardError> {
    ModelCard::new(description(), name, WATCH, thresholds, measured, limits)
}

/// Whether `byte` may stand in a short name at all.
fn in_alphabet(byte: u8) -> bool {
    byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'.' || byte == b'-'
}

/// The vectors' card read back under the raw short name `name`.
fn read_named(name: &[u8]) -> Result<ModelCard, CardError> {
    let mut raw = RawCard::vector();
    raw.name = name.to_vec();
    ModelCard::decode(&raw.bytes())
}

/// A card made under the short name `name`, and the same name read back.
fn named(name: &str) -> Result<ModelCard, CardError> {
    let made = made(name, Vec::new(), Vec::new(), Vec::new());
    let read = read_named(name.as_bytes());
    assert_eq!(
        made.as_ref().map(ModelCard::name).map_err(|error| *error),
        read.as_ref().map(ModelCard::name).map_err(|error| *error),
        "made and read differ on {name:?}"
    );
    made
}

/// The one string is a model's short name and has room for nothing else
/// (the independent read's M3, and the re-read's finding 4): only `a` to
/// `z`, `0` to `9`, `.` and `-`, three bytes to thirty-two, a letter first,
/// no `-` last, and at most one `.`, which stands between two digits as a
/// version's does. So a dotted host's name is no short name, and neither is
/// an address behind a letter. It is this narrow before any card is written.
#[test]
fn a_cards_short_name_is_a_models_name_and_nothing_else() {
    assert_eq!(MODEL_NAME_BYTES_MIN, 3);
    assert_eq!(MODEL_NAME_BYTES_MAX, 32);
    const { assert!(MODEL_NAME_BYTES_MAX < NAME_BYTES_MAX) };
    let longest = "n".repeat(MODEL_NAME_BYTES_MAX);
    let longest_versioned = format!("{}1.2", "n".repeat(MODEL_NAME_BYTES_MAX - 3));
    assert_eq!(longest_versioned.len(), MODEL_NAME_BYTES_MAX);
    for name in [
        // The two tiers' names.
        "redeye-s",
        "redeye-m",
        // The shortest and the longest.
        "abc",
        longest.as_str(),
        // Every kind of byte, and each at an end it may stand at.
        "a0z",
        "a-b",
        "r2-d2-v1",
        "redeye-s-2026-11",
        "z99",
        "a--b",
        // One dot between two digits: a version.
        "qwen2.5-7b",
        "phi3.5",
        "mistral-7b-v0.3",
        "a1.2",
        "a1.2b",
        "a-1.2-b",
        longest_versioned.as_str(),
    ] {
        let card = named(name).unwrap_or_else(|error| panic!("{name:?}: {error:?}"));
        assert_eq!(card.name(), name);
        assert_eq!(ModelCard::decode(&card.encode()).unwrap(), card);
    }
    let too_long = "n".repeat(MODEL_NAME_BYTES_MAX + 1);
    let old_bound = "n".repeat(NAME_BYTES_MAX);
    for name in [
        // Its length.
        "",
        "a",
        "ab",
        too_long.as_str(),
        old_bound.as_str(),
        // A capital letter, and the bytes a path, a host with a port, an
        // address and a key's name are made with.
        "Redeye-s",
        "redeye-S",
        "REDEYE",
        "redeye_s",
        "models/redeye-s",
        "redeye\\s",
        "host:8080",
        "user@host",
        "sha256:abc",
        "redeye+s",
        "redeye~s",
        "redeye,s",
        "redeye=s",
        // A space and control bytes: none reaches a console through it.
        "redeye s",
        " redeye",
        "redeye\ns",
        "redeye\ts",
        "redeye\u{1b}[31ms",
        "redeye\u{0}s",
        "redeye\u{7f}s",
        // Not ASCII.
        "r\u{e9}deye",
        "redeye\u{2010}s",
        // Its first byte is a letter.
        "0redeye",
        "9ab",
        "-redeye",
        ".redeye",
        // Its last byte is a letter or a digit.
        "redeye-",
        "redeye.",
        "ab-",
        "ab.",
        "ab1.",
        // A dot that does not stand between two digits: a host's name, a
        // domain's, a file's.
        "host.example.com",
        "example.com",
        "model.bin",
        "a.b",
        "a..b",
        "a.-9",
        "r2-d2.v1",
        "redeye-s.2026-11",
        // A digit on one side only.
        "qwen2.b",
        "qwen.5b",
        "a1.-2",
        "a1-.2",
        "a1..2",
        // More than one dot, each between two digits: an address behind a
        // letter, and a three-part version. A dotted quad passes "between
        // two digits", so the count of one is what closes it; a three-part
        // version is refused with it, the narrow side while nothing writes
        // a card.
        "h192.0.2.23",
        "a1.2.3.4",
        "v1.2.3",
        "a1.2-3.4",
    ] {
        assert_eq!(named(name).unwrap_err(), CardError::Name, "{name:?}");
    }
}

/// Every byte value at each place of a short name, made and read: a letter
/// first, a letter or a digit last, the alphabet without the dot between
/// letters, and the dot between two digits alone; nothing else anywhere.
#[test]
fn every_byte_of_a_short_name_is_judged_by_its_place() {
    let judged = |name: &[u8], allowed: bool| {
        let read = read_named(name);
        if allowed {
            assert_eq!(read.unwrap().name().as_bytes(), name, "{name:?}");
        } else {
            assert_eq!(read.unwrap_err(), CardError::Name, "{name:?}");
        }
        if let Ok(text) = core::str::from_utf8(name) {
            let made = made(text, Vec::new(), Vec::new(), Vec::new());
            assert_eq!(made.is_ok(), allowed, "{name:?}");
            assert!(made.is_ok() || made == Err(CardError::Name), "{name:?}");
        }
    };
    let mut allowed = [0usize; 6];
    for byte in 0..=u8::MAX {
        let first = byte.is_ascii_lowercase();
        let middle = in_alphabet(byte) && byte != b'.';
        let last = byte.is_ascii_lowercase() || byte.is_ascii_digit();
        // The dot stands between two digits, and with a letter on either
        // side it does not.
        let versioned = in_alphabet(byte);
        judged(&[byte, b'a', b'a'], first);
        judged(&[b'a', byte, b'a'], middle);
        judged(&[b'a', b'a', byte], last);
        judged(&[b'a', b'1', byte, b'1'], versioned);
        judged(&[b'a', b'1', byte, b'a'], middle);
        judged(&[b'a', b'a', byte, b'1'], middle);
        for (count, allowed_here) in allowed
            .iter_mut()
            .zip([first, middle, last, versioned, middle, middle])
        {
            *count += usize::from(allowed_here);
        }
    }
    assert_eq!(allowed, [26, 37, 36, 38, 37, 37]);
}

/// Every length from nothing to past the bound, made and read: three bytes
/// to thirty-two are names, and no other length is.
#[test]
fn a_short_name_is_three_bytes_to_thirty_two() {
    for length in 0..=MODEL_NAME_BYTES_MAX + 8 {
        let name = "n".repeat(length);
        let allowed = (MODEL_NAME_BYTES_MIN..=MODEL_NAME_BYTES_MAX).contains(&length);
        match named(&name) {
            Ok(card) => assert!(allowed && card.name() == name, "{length}"),
            Err(error) => assert!(!allowed && error == CardError::Name, "{length}"),
        }
    }
    // The ends are judged at each length: the last byte is the name's last,
    // not the thirty-second.
    for length in MODEL_NAME_BYTES_MIN..=MODEL_NAME_BYTES_MAX {
        let body = "n".repeat(length - 1);
        assert_eq!(named(&format!("{body}-")).unwrap_err(), CardError::Name);
        assert_eq!(named(&format!("{body}.")).unwrap_err(), CardError::Name);
        assert!(named(&format!("{body}9")).is_ok());
        assert_eq!(named(&format!("9{body}")).unwrap_err(), CardError::Name);
    }
}

fn with_threshold(change: impl FnOnce(&mut Threshold)) -> Result<ModelCard, CardError> {
    let mut thresholds = thresholds();
    change(&mut thresholds[0]);
    made("redeye-s", thresholds, Vec::new(), Vec::new())
}

#[test]
fn a_threshold_made_from_parts_refuses_each_rule_by_name() {
    assert_eq!(
        with_threshold(|threshold| threshold.set = filled(0xe1)).unwrap_err(),
        CardError::ThresholdSet
    );
    let past = u16::try_from(QUESTIONS_MAX).unwrap();
    assert!(with_threshold(|threshold| threshold.question = past - 1).is_ok());
    assert_eq!(
        with_threshold(|threshold| threshold.question = past).unwrap_err(),
        CardError::ThresholdQuestion
    );
    assert!(with_threshold(|threshold| threshold.at = 0).is_ok());
    assert!(with_threshold(|threshold| threshold.at = PROBABILITY_SCALE).is_ok());
    assert_eq!(
        with_threshold(|threshold| threshold.at = PROBABILITY_SCALE + 1).unwrap_err(),
        CardError::Threshold
    );
    // A rule set on rows names them, and a rule set on none names none.
    assert_eq!(
        with_threshold(|threshold| threshold.rows = None).unwrap_err(),
        CardError::Rows
    );
    assert_eq!(
        with_threshold(|threshold| threshold.rule = Rule::Half).unwrap_err(),
        CardError::Rows
    );
    // One question twice, with other words or the same.
    assert_eq!(
        with_threshold(|threshold| threshold.question = 2).unwrap_err(),
        CardError::DuplicateThreshold
    );
    let mut twice = thresholds();
    twice.push(twice[0]);
    assert_eq!(
        made("redeye-s", twice, Vec::new(), Vec::new()).unwrap_err(),
        CardError::DuplicateThreshold
    );
}

#[test]
fn a_total_and_a_limit_made_from_parts_refuse_each_rule_by_name() {
    let total = |measure: Measure, count: u32, of: u32| {
        made(
            "redeye-s",
            Vec::new(),
            vec![Total { measure, count, of }],
            Vec::new(),
        )
    };
    assert!(total(Measure::StressCaught, 0, 1).is_ok());
    assert!(total(Measure::StressCaught, 30, 30).is_ok());
    assert!(total(Measure::StressCaught, u32::MAX, u32::MAX).is_ok());
    assert_eq!(
        total(Measure::StressCaught, 0, 0).unwrap_err(),
        CardError::Total
    );
    assert_eq!(
        total(Measure::StressCaught, 31, 30).unwrap_err(),
        CardError::Total
    );
    // A rate is out of the scale and nothing else; a count of rows may be
    // out of any number, the scale's too.
    let scale = PROBABILITY_SCALE;
    assert!(total(Measure::SecretsAreaHeldOut, 0, scale).is_ok());
    assert!(total(Measure::SecretsAreaHeldOut, scale, scale).is_ok());
    assert_eq!(
        total(Measure::SecretsAreaHeldOut, 99, 100).unwrap_err(),
        CardError::Total
    );
    assert_eq!(
        total(Measure::SecretsAreaHeldOut, scale + 1, scale).unwrap_err(),
        CardError::Total
    );
    assert!(total(Measure::StressCaught, 1, scale).is_ok());

    let mut twice = measured();
    twice.push(Total {
        measure: Measure::StressCaught,
        count: 1,
        of: 2,
    });
    assert_eq!(
        made("redeye-s", Vec::new(), twice, Vec::new()).unwrap_err(),
        CardError::DuplicateMeasure
    );
    assert_eq!(
        made(
            "redeye-s",
            Vec::new(),
            Vec::new(),
            vec![Limit::OneSeed, Limit::LabRun, Limit::OneSeed]
        )
        .unwrap_err(),
        CardError::DuplicateLimit
    );
}

fn read(change: impl FnOnce(&mut RawCard)) -> CardError {
    let mut raw = RawCard::vector();
    change(&mut raw);
    ModelCard::decode(&raw.bytes()).unwrap_err()
}

fn read_description(change: impl FnOnce(&mut RawDescription)) -> CardError {
    let mut description = RawDescription::vector();
    change(&mut description);
    read(|raw| raw.description = description.bytes())
}

#[test]
fn a_card_read_from_bytes_refuses_its_version_description_name_and_state_by_name() {
    for version in [0, 2, u8::MAX] {
        assert_eq!(read(|raw| raw.version = version), CardError::Version);
    }
    assert_eq!(read(|raw| raw.trailing = vec![0]), CardError::Trailing);

    // The description keeps its own refusals and their names.
    assert_eq!(
        read_description(|description| description.sets.reverse()),
        CardError::Identity(IdentityError::NotCanonical)
    );
    assert_eq!(
        read_description(|description| description.version = 2),
        CardError::Identity(IdentityError::Version)
    );
    assert_eq!(
        read_description(|description| description.trailing = vec![0]),
        CardError::Identity(IdentityError::Trailing)
    );
    assert_eq!(
        read(|raw| raw.description.truncate(40)),
        CardError::Identity(IdentityError::Torn)
    );

    // The name: judged by its stated length before it is taken, then by
    // every byte.
    assert_eq!(read(|raw| raw.name = Vec::new()), CardError::Name);
    assert_eq!(
        read(|raw| raw.name = vec![b'n'; MODEL_NAME_BYTES_MAX + 1]),
        CardError::Name
    );
    let mut stated_long = RawCard::vector().bytes();
    let at = 1 + 2 + RawDescription::vector().bytes().len();
    stated_long[at..at + 2].copy_from_slice(&u16::MAX.to_le_bytes());
    assert_eq!(
        ModelCard::decode(&stated_long).unwrap_err(),
        CardError::Name
    );
    // One byte past the bound is refused for the name where the bytes end
    // at the stated length: nothing of it was taken. At the bound the name
    // is taken, and the same bytes are torn.
    let stated = |length: usize| {
        let mut bytes = RawCard::vector().bytes();
        bytes.truncate(at);
        bytes.extend_from_slice(&u16::try_from(length).unwrap().to_le_bytes());
        ModelCard::decode(&bytes).unwrap_err()
    };
    assert_eq!(stated(MODEL_NAME_BYTES_MAX + 1), CardError::Name);
    assert_eq!(stated(MODEL_NAME_BYTES_MAX), CardError::Torn);
    assert_eq!(stated(MODEL_NAME_BYTES_MIN), CardError::Torn);
    for name in [
        &b"redeye s"[..],
        b"redeye\ns",
        b"redeye\x1b[2Js",
        b"redeye\x00",
        b"r\xc3\xa9deye",
        b"redeye\xff",
        b"Redeye-s",
        b"redeye_s",
        b"redeye/s",
        b"re",
        b"0redeye",
        b"redeye-",
        b"redeye.",
    ] {
        assert_eq!(read(|raw| raw.name = name.to_vec()), CardError::Name);
    }

    assert_eq!(read(|raw| raw.state[0] = 0), CardError::Mode);
    assert_eq!(read(|raw| raw.state[0] = 2), CardError::Mode);
    assert_eq!(read(|raw| raw.state[1] = 2), CardError::Flag);
    assert_eq!(read(|raw| raw.state[2] = u8::MAX), CardError::Flag);

    // Every cut is torn, wherever it falls.
    let bytes = card().encode();
    for cut in 0..bytes.len() {
        assert_eq!(
            ModelCard::decode(&bytes[..cut]).unwrap_err(),
            CardError::Torn,
            "cut at {cut}"
        );
    }
}

#[test]
fn a_threshold_read_from_bytes_refuses_each_rule_by_name() {
    let most = u16::try_from(MODEL_QUESTION_SETS_MAX * QUESTIONS_MAX).unwrap();
    assert_eq!(
        read(|raw| raw.threshold_count = Some(most + 1)),
        CardError::Thresholds
    );
    // At the count's bound the count passes, and the bytes that are not
    // there are what is refused.
    assert_eq!(
        read(|raw| {
            raw.threshold_count = Some(most);
            raw.thresholds.clear();
            raw.measured.clear();
            raw.limits.clear();
        }),
        CardError::Torn
    );
    assert_eq!(
        read(|raw| raw.thresholds[0].place = 2),
        CardError::ThresholdSet
    );
    let past = u16::try_from(QUESTIONS_MAX).unwrap();
    assert_eq!(
        read(|raw| raw.thresholds[0].question = past),
        CardError::ThresholdQuestion
    );
    assert_eq!(
        read(|raw| raw.thresholds[0].at = PROBABILITY_SCALE + 1),
        CardError::Threshold
    );
    assert_eq!(read(|raw| raw.thresholds[0].rule = 0), CardError::Rule);
    assert_eq!(read(|raw| raw.thresholds[0].rule = 3), CardError::Rule);
    assert_eq!(read(|raw| raw.thresholds[0].rows[0] = 2), CardError::Flag);
    assert_eq!(
        read(|raw| raw.thresholds[0].rows = vec![0]),
        CardError::Rows
    );
    assert_eq!(read(|raw| raw.thresholds[1].rule = 1), CardError::Rows);
    assert_eq!(
        read(|raw| raw.thresholds[1].question = 0),
        CardError::DuplicateThreshold
    );
    assert_eq!(
        read(|raw| raw.thresholds.reverse()),
        CardError::NotCanonical
    );
}

#[test]
fn a_total_and_a_limit_read_from_bytes_refuse_each_rule_by_name() {
    assert_eq!(
        read(|raw| raw.measured_count = Some(12)),
        CardError::Measures
    );
    assert_eq!(read(|raw| raw.measured[0].0 = 0), CardError::Measure);
    assert_eq!(read(|raw| raw.measured[10].0 = 12), CardError::Measure);
    assert_eq!(read(|raw| raw.measured[3].1 = 31), CardError::Total);
    assert_eq!(read(|raw| raw.measured[3].2 = 0), CardError::Total);
    assert_eq!(read(|raw| raw.measured[10].2 -= 1), CardError::Total);
    assert_eq!(
        read(|raw| raw.measured[1].0 = 1),
        CardError::DuplicateMeasure
    );
    assert_eq!(read(|raw| raw.measured.swap(0, 1)), CardError::NotCanonical);

    assert_eq!(read(|raw| raw.limit_count = Some(6)), CardError::Limits);
    assert_eq!(read(|raw| raw.limits[4] = 6), CardError::Limit);
    assert_eq!(read(|raw| raw.limits[0] = 0), CardError::Limit);
    assert_eq!(read(|raw| raw.limits[1] = 1), CardError::DuplicateLimit);
    assert_eq!(read(|raw| raw.limits.swap(3, 4)), CardError::NotCanonical);
}

#[test]
fn every_card_refusal_has_its_own_name() {
    let names = [
        (CardError::TooLarge, "redeye-model-card-too-large"),
        (CardError::Version, "redeye-model-card-version"),
        (CardError::Torn, "redeye-model-card-torn"),
        (CardError::Trailing, "redeye-model-card-trailing"),
        (
            CardError::Identity(IdentityError::Tier),
            "redeye-model-identity-tier",
        ),
        (CardError::Name, "redeye-model-card-name"),
        (CardError::Mode, "redeye-model-card-mode"),
        (CardError::Flag, "redeye-model-card-flag"),
        (CardError::Thresholds, "redeye-model-card-thresholds"),
        (CardError::ThresholdSet, "redeye-model-card-threshold-set"),
        (
            CardError::ThresholdQuestion,
            "redeye-model-card-threshold-question",
        ),
        (
            CardError::DuplicateThreshold,
            "redeye-model-card-duplicate-threshold",
        ),
        (CardError::Threshold, "redeye-model-card-threshold"),
        (CardError::Rule, "redeye-model-card-rule"),
        (CardError::Rows, "redeye-model-card-rows"),
        (CardError::Measures, "redeye-model-card-measures"),
        (CardError::Measure, "redeye-model-card-measure"),
        (
            CardError::DuplicateMeasure,
            "redeye-model-card-duplicate-measure",
        ),
        (CardError::Total, "redeye-model-card-total"),
        (CardError::Limits, "redeye-model-card-limits"),
        (CardError::Limit, "redeye-model-card-limit"),
        (
            CardError::DuplicateLimit,
            "redeye-model-card-duplicate-limit",
        ),
        (CardError::NotCanonical, "redeye-model-card-not-canonical"),
    ];
    let mut seen = Vec::new();
    for (error, name) in names {
        assert_eq!(error.name(), name);
        assert!(!seen.contains(&name), "{name} twice");
        seen.push(name);
    }
}

/// A description of every question set the bound allows, and a card for it
/// with `thresholds` thresholds, each with its rows, and `totals` measured
/// totals, under a name of `name` bytes.
fn sized(name: usize, thresholds: usize, totals: usize) -> Result<ModelCard, CardError> {
    let mut fields = fields();
    fields.question_sets = (0..MODEL_QUESTION_SETS_MAX)
        .map(|at| filled(0xd0 + u8::try_from(at).unwrap()))
        .collect();
    let thresholds = (0..thresholds)
        .map(|at| Threshold {
            set: fields.question_sets[at / QUESTIONS_MAX],
            question: u16::try_from(at % QUESTIONS_MAX).unwrap(),
            at: 1,
            rule: Rule::BenignOneInHundred,
            rows: Some(filled(0x99)),
        })
        .collect();
    ModelCard::new(
        ModelDescription::new(fields).unwrap(),
        &"n".repeat(name),
        WATCH,
        thresholds,
        measured().into_iter().take(totals).collect(),
        Vec::new(),
    )
}

#[test]
fn a_card_at_its_bound_is_taken_and_one_byte_past_it_is_refused_unread() {
    // Each threshold with rows is 42 bytes and each measured total 9; the
    // name, which is short, makes up the rest and keeps a byte to grow by.
    let shortest = sized(MODEL_NAME_BYTES_MIN, 0, 0).unwrap().encode().len();
    assert_eq!(
        sized(MODEL_NAME_BYTES_MIN, 1, 1).unwrap().encode().len(),
        shortest + 42 + 9
    );
    let thresholds = (MODEL_CARD_BYTES_MAX - shortest) / 42;
    let rest = (MODEL_CARD_BYTES_MAX - shortest) % 42;
    let room = MODEL_NAME_BYTES_MAX - 1 - MODEL_NAME_BYTES_MIN;
    let (totals, rest) = if rest <= room {
        (0, rest)
    } else {
        (2, rest - 18)
    };
    let name = MODEL_NAME_BYTES_MIN + rest;
    assert!(
        name < MODEL_NAME_BYTES_MAX,
        "no room to add a byte to the name"
    );
    assert!(thresholds < MODEL_QUESTION_SETS_MAX * QUESTIONS_MAX);

    let at_bound = sized(name, thresholds, totals).unwrap();
    let bytes = at_bound.encode();
    assert_eq!(bytes.len(), MODEL_CARD_BYTES_MAX);
    assert_eq!(ModelCard::decode(&bytes).unwrap(), at_bound);

    // One byte more is refused where it is made, and nothing is cut to fit.
    assert_eq!(
        sized(name + 1, thresholds, totals).unwrap_err(),
        CardError::TooLarge
    );
    assert_eq!(
        sized(name, thresholds + 1, totals).unwrap_err(),
        CardError::TooLarge
    );

    // And where it is read: the same card with one more byte of name is
    // well formed in every other way, and is refused for its size.
    let mut past = Vec::with_capacity(bytes.len() + 1);
    let name_at = 1 + 2 + at_bound.description().encode().len();
    past.extend_from_slice(&bytes[..name_at]);
    past.extend_from_slice(&u16::try_from(name + 1).unwrap().to_le_bytes());
    past.push(b'n');
    past.extend_from_slice(&bytes[name_at + 2..]);
    assert_eq!(past.len(), MODEL_CARD_BYTES_MAX + 1);
    assert_eq!(ModelCard::decode(&past).unwrap_err(), CardError::TooLarge);

    // The size is judged before the first byte is: bytes that are nothing
    // like a card are refused for their size past the bound, and for their
    // version at it.
    let noise = vec![u8::MAX; MODEL_CARD_BYTES_MAX + 1];
    assert_eq!(ModelCard::decode(&noise).unwrap_err(), CardError::TooLarge);
    assert_eq!(
        ModelCard::decode(&noise[..MODEL_CARD_BYTES_MAX]).unwrap_err(),
        CardError::Version
    );
}

/// The crate's codecs have no fuzz harness, so the card's reader gets a
/// sweep: every single byte of the vectors' card set to every other value.
/// Each result is either a refusal with a name or a card whose bytes are
/// exactly the changed bytes. Nothing decodes to other bytes than it was
/// read from, and the identity moves exactly when the description does.
#[test]
fn no_changed_byte_of_a_card_reads_as_other_bytes() {
    let bytes = card().encode();
    let identity = card().identity();
    let description = 3..3 + description().encode().len();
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
                Ok(card) => {
                    assert_eq!(card.encode(), changed, "byte {at} set to {value}");
                    assert_eq!(
                        card.identity() != identity,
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
    // Both happen: a digest's byte may be anything, a list's may not.
    assert!(taken > 0 && refused > 0, "{taken} taken, {refused} refused");

    // And no longer or shorter input reads as the card.
    let mut longer = bytes.clone();
    longer.push(0);
    assert_eq!(ModelCard::decode(&longer).unwrap_err(), CardError::Trailing);
    assert!(ModelCard::decode(&[]).is_err());
}

// --- the closed lists --------------------------------------------------------

/// The four closed lists as one text: `LIST<TAB>BYTE<TAB>NAME`, and for a
/// rule `rows` or `no-rows`, for a measure `count` or `rate`. One line for
/// each value, in the order of its byte, each ended by one line feed. The
/// bytes are the ones a card carries; the names are stable and are not what
/// a console says.
fn lists() -> String {
    let mut text = String::new();
    for mode in Mode::ALL {
        writeln!(text, "mode\t{}\t{}", mode as u8, mode.name()).unwrap();
    }
    for rule in Rule::ALL {
        let rows = if rule.on_rows() { "rows" } else { "no-rows" };
        writeln!(text, "rule\t{}\t{}\t{rows}", rule as u8, rule.name()).unwrap();
    }
    for measure in Measure::ALL {
        let kind = if measure.is_rate() { "rate" } else { "count" };
        writeln!(
            text,
            "measure\t{}\t{}\t{kind}",
            measure as u8,
            measure.name()
        )
        .unwrap();
    }
    for limit in Limit::ALL {
        writeln!(text, "limit\t{}\t{}", limit as u8, limit.name()).unwrap();
    }
    text
}

#[test]
fn the_closed_lists_match_the_lists_golden() {
    assert_eq!(lists(), include_str!("golden/card1-lists.txt"));

    // Each list counts from one with no gap, and no name is used twice or
    // could be mistaken for prose.
    let bytes = |list: &str| -> Vec<u8> {
        lists()
            .lines()
            .filter_map(|line| line.strip_prefix(list)?.strip_prefix('\t'))
            .map(|rest| rest.split('\t').next().unwrap().parse().unwrap())
            .collect()
    };
    for (list, count) in [("mode", 1), ("rule", 2), ("measure", 11), ("limit", 5)] {
        assert_eq!(bytes(list), (1..=count).collect::<Vec<u8>>(), "{list}");
    }
    let lists = lists();
    let names: Vec<&str> = lists
        .lines()
        .map(|line| line.split('\t').nth(2).unwrap())
        .collect();
    for (at, name) in names.iter().enumerate() {
        assert!(!names[..at].contains(name), "{name} twice");
        assert!(
            name.bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte == b'-'),
            "{name}"
        );
    }
    // The only rate is the last measure.
    assert_eq!(
        Measure::ALL.map(Measure::is_rate),
        [
            false, false, false, false, false, false, false, false, false, false, true
        ]
    );
}

// --- the golden vectors ------------------------------------------------------

/// The identity golden, which the Python reference is held to: one
/// description, field by field, then its bytes and its two digests.
///
/// The file's format: one line for each field, in the order the bytes hold
/// them; fields separated by one tab; every line, the last too, ended by one
/// line feed. A number is decimal. Bytes are lowercase hex, two digits a
/// byte.
///
/// * `version`, `layout`: the number.
/// * `tier`: the byte, then the tier's name.
/// * `backbone-configuration`, `backbone-tokenizer`, `backbone-weights`,
///   `adapter-configuration`, `adapter-weights`, `head`, `recipe`: the 32
///   bytes.
/// * `question-set`: one line for each, ascending: the 32 bytes.
/// * `bytes`: the canonical bytes, [`ModelDescription::encode`].
/// * `identity`: [`ModelDescription::identity`].
/// * `weights`: [`ModelDescription::weights`].
fn identity_golden() -> String {
    let description = description();
    let fields = description.fields();
    let bytes = description.encode();
    let mut text = format!("version\t{MODEL_IDENTITY_VERSION}\n");
    writeln!(text, "tier\t{}\t{}", bytes[3], fields.tier.name()).unwrap();
    for (name, digest) in [
        ("backbone-configuration", &fields.backbone.configuration),
        ("backbone-tokenizer", &fields.backbone.tokenizer),
        ("backbone-weights", &fields.backbone.weights),
        ("adapter-configuration", &fields.adapters.configuration),
        ("adapter-weights", &fields.adapters.weights),
        ("head", &fields.head),
    ] {
        writeln!(text, "{name}\t{}", hex(digest)).unwrap();
    }
    writeln!(text, "layout\t{}", fields.layout).unwrap();
    for set in &fields.question_sets {
        writeln!(text, "question-set\t{}", hex(set)).unwrap();
    }
    writeln!(text, "recipe\t{}", hex(&fields.recipe)).unwrap();
    writeln!(text, "bytes\t{}", hex(&bytes)).unwrap();
    writeln!(text, "identity\t{}", hex(description.identity().as_bytes())).unwrap();
    writeln!(text, "weights\t{}", hex(&description.weights())).unwrap();
    text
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

#[test]
fn the_description_matches_the_identity_golden() {
    let golden = include_str!("golden/identity1-small.txt");
    assert_eq!(identity_golden(), golden);

    // Read back from the file alone: its bytes are a description, and the
    // description's digests are the file's.
    let read = ModelDescription::decode(&unhex(line(golden, "bytes"))).unwrap();
    assert_eq!(read, description());
    assert_eq!(hex(read.identity().as_bytes()), line(golden, "identity"));
    assert_eq!(hex(&read.weights()), line(golden, "weights"));
    assert_eq!(line(golden, "tier"), "1\tredeye-s");
}

/// The card golden: one card, part by part, then its bytes and the identity
/// recomputed from them. The format is the identity golden's.
///
/// * `version`, `tuned`, `qualified`: the number.
/// * `description`: the description's canonical bytes, the identity
///   golden's `bytes`.
/// * `name`: the short name, as text.
/// * `mode`: the byte, then its name.
/// * `threshold`: one line for each, in the card's order: the question
///   set's place in the description, the question's place in its set, the
///   threshold in parts per million, the rule's byte, the rule's name, and
///   the rows' 32 bytes or `-` for none.
/// * `measured`: one line for each: the measure's byte, its name, the count
///   and what it is out of.
/// * `limit`: one line for each: the byte, then its name.
/// * `bytes`: the canonical bytes, [`ModelCard::encode`].
/// * `identity`: [`ModelCard::identity`].
fn card_golden() -> String {
    let card = card();
    let mut text = format!("version\t{MODEL_CARD_VERSION}\n");
    writeln!(text, "description\t{}", hex(&card.description().encode())).unwrap();
    writeln!(text, "name\t{}", card.name()).unwrap();
    let state = card.state();
    writeln!(text, "mode\t{}\t{}", state.mode as u8, state.mode.name()).unwrap();
    writeln!(text, "tuned\t{}", u8::from(state.tuned)).unwrap();
    writeln!(text, "qualified\t{}", u8::from(state.qualified)).unwrap();
    for threshold in card.thresholds() {
        let rows = threshold
            .rows
            .map_or_else(|| String::from("-"), |rows| hex(&rows));
        writeln!(
            text,
            "threshold\t{}\t{}\t{}\t{}\t{}\t{rows}",
            place(&threshold.set),
            threshold.question,
            threshold.at,
            threshold.rule as u8,
            threshold.rule.name(),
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
    writeln!(text, "bytes\t{}", hex(&card.encode())).unwrap();
    writeln!(text, "identity\t{}", hex(card.identity().as_bytes())).unwrap();
    text
}

#[test]
fn the_card_matches_the_card_golden() {
    let golden = include_str!("golden/card1-small.txt");
    assert_eq!(card_golden(), golden);

    // Read back from the file alone.
    let read = ModelCard::decode(&unhex(line(golden, "bytes"))).unwrap();
    assert_eq!(read, card());
    assert_eq!(hex(read.identity().as_bytes()), line(golden, "identity"));
    // The card's description and identity are the identity golden's.
    let identity = include_str!("golden/identity1-small.txt");
    assert_eq!(line(golden, "description"), line(identity, "bytes"));
    assert_eq!(line(golden, "identity"), line(identity, "identity"));
}

/// The hostile cards, each the vectors' card with one thing wrong, and the
/// refusal each must get.
fn hostile() -> Vec<(&'static str, Vec<u8>)> {
    let raw = |change: fn(&mut RawCard)| {
        let mut raw = RawCard::vector();
        change(&mut raw);
        raw.bytes()
    };
    let mut descending = RawDescription::vector();
    descending.sets.reverse();
    let mut misdescribed = RawCard::vector();
    misdescribed.description = descending.bytes();
    let mut cut = RawCard::vector().bytes();
    cut.pop();
    vec![
        // A version this reader does not know.
        ("redeye-model-card-version", raw(|raw| raw.version = 2)),
        // A line feed in the short name.
        (
            "redeye-model-card-name",
            raw(|raw| raw.name = b"redeye\n-s".to_vec()),
        ),
        // A terminal escape in the short name.
        (
            "redeye-model-card-name",
            raw(|raw| raw.name = b"\x1b[2Jredeye-s".to_vec()),
        ),
        // A capital letter in the short name.
        (
            "redeye-model-card-name",
            raw(|raw| raw.name = b"Redeye-s".to_vec()),
        ),
        // A path for a short name.
        (
            "redeye-model-card-name",
            raw(|raw| raw.name = b"models/redeye-s".to_vec()),
        ),
        // An address for a short name.
        (
            "redeye-model-card-name",
            raw(|raw| raw.name = b"user@host".to_vec()),
        ),
        // A short name of two bytes.
        (
            "redeye-model-card-name",
            raw(|raw| raw.name = b"re".to_vec()),
        ),
        // A short name of thirty-three bytes.
        (
            "redeye-model-card-name",
            raw(|raw| raw.name = [b'n'; 33].to_vec()),
        ),
        // A short name that starts with a digit.
        (
            "redeye-model-card-name",
            raw(|raw| raw.name = b"0redeye-s".to_vec()),
        ),
        // A short name that ends with a hyphen.
        (
            "redeye-model-card-name",
            raw(|raw| raw.name = b"redeye-".to_vec()),
        ),
        // A short name that ends with a dot.
        (
            "redeye-model-card-name",
            raw(|raw| raw.name = b"redeye.".to_vec()),
        ),
        // A host's name for a short name.
        (
            "redeye-model-card-name",
            raw(|raw| raw.name = b"host.example.com".to_vec()),
        ),
        // An address behind a letter: every dot between two digits.
        (
            "redeye-model-card-name",
            raw(|raw| raw.name = b"h192.0.2.23".to_vec()),
        ),
        // A limit outside the list: no value stands for words of the
        // writer's own.
        ("redeye-model-card-limit", raw(|raw| raw.limits[4] = 6)),
        // A measure outside the list.
        (
            "redeye-model-card-measure",
            raw(|raw| raw.measured[10].0 = 12),
        ),
        // More caught than there were.
        ("redeye-model-card-total", raw(|raw| raw.measured[3].1 = 31)),
        // A threshold for a question set the description does not name.
        (
            "redeye-model-card-threshold-set",
            raw(|raw| raw.thresholds[0].place = 2),
        ),
        // The limits out of order: the same facts in other bytes.
        (
            "redeye-model-card-not-canonical",
            raw(|raw| raw.limits.swap(0, 1)),
        ),
        // The description's question sets out of order.
        ("redeye-model-identity-not-canonical", misdescribed.bytes()),
        // One byte after the last part.
        (
            "redeye-model-card-trailing",
            raw(|raw| raw.trailing = vec![0]),
        ),
        // The last byte missing.
        ("redeye-model-card-torn", cut),
    ]
}

/// The hostile golden: `REFUSAL<TAB>BYTES`, one line for each card, every
/// line ended by one line feed. REFUSAL is the stable name the card must be
/// refused with; BYTES is the card, in lowercase hex. A port of the reader
/// must refuse every one.
#[test]
fn every_hostile_card_is_refused_by_the_name_the_golden_gives() {
    let golden = include_str!("golden/card1-hostile.txt");
    let mut built = String::new();
    for (name, bytes) in hostile() {
        writeln!(built, "{name}\t{}", hex(&bytes)).unwrap();
    }
    assert_eq!(built, golden);

    let mut refused = 0;
    for line in golden.lines() {
        let (name, bytes) = line.split_once('\t').unwrap();
        let error = ModelCard::decode(&unhex(bytes)).unwrap_err();
        assert_eq!(error.name(), name);
        refused += 1;
    }
    assert_eq!(refused, 21);
}
