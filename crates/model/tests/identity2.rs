//! Version 2 of a model's description, and the card that holds one: the
//! encoder formats beside the decoder, the backbone's weights in one file or
//! several, every refusal by name, the identity and the weights digest kept
//! apart as version 1 keeps them, version 1 read exactly as before, and the
//! golden vector the Python reference is held to.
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

use redeye_core::bounds::PROBABILITY_SCALE;
use redeye_core::bounds::model::{MODEL_QUESTION_SETS_MAX, MODEL_WEIGHT_SHARDS_MAX};
use redeye_core::hash::DigestBytes;
use redeye_core::hash::blake3::Hasher;
use redeye_core::name::Name;
use redeye_core::wire::ModelIdentity;
use redeye_model::card::{
    CardError, Limit, MODEL_CARD_VERSION, MODEL_CARD_VERSION_V2, Mode, ModelCard, Rule, State,
    Threshold,
};
use redeye_model::identity::{
    AdapterFiles, BackboneFiles, Description, IdentityError, MODEL_IDENTITY_VERSION,
    MODEL_IDENTITY_VERSION_V2, ModelDescription, ModelDescriptionV2, ModelFields, ModelFieldsV2,
    ModelShape,
};
use redeye_model::layout::LAYOUT_VERSION;
use redeye_model::question::{Caution, Question, QuestionSet, Shape};
use redeye_model::tier::{EncoderTier, ModelFormat, ModelTier, Tier};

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

/// The version 1 vectors' larger question set, the same here.
fn three() -> DigestBytes {
    QuestionSet::new(
        "",
        vec![noul("instructions"), noul("secrets"), noul("unasked")],
    )
    .unwrap()
    .digest()
}

/// The version 1 vectors' smaller question set, the same here.
fn one() -> DigestBytes {
    QuestionSet::new("", vec![noul("instructions")])
        .unwrap()
        .digest()
}

/// The golden: an encoder of the largest size with a head for each
/// question, its weights in three files.
fn encoder_fields() -> ModelFieldsV2 {
    ModelFieldsV2 {
        format: ModelFormat::EncoderMultiHead,
        tier: ModelTier::Encoder(EncoderTier::E380M),
        backbone_configuration: filled(0x11),
        backbone_tokenizer: filled(0x22),
        backbone_weights: vec![filled(0x31), filled(0x32), filled(0x33)],
        adapters: None,
        head: Some(filled(0x66)),
        shape: ModelShape::Encoder(filled(0x99)),
        question_sets: vec![three(), one()],
        recipe: filled(0x77),
    }
}

/// A decoder with adapters under version 2: version 1's vector, its
/// backbone's weights in one file.
fn decoder_fields() -> ModelFieldsV2 {
    ModelFieldsV2 {
        format: ModelFormat::DecoderLoRA,
        tier: ModelTier::Decoder(Tier::S),
        backbone_configuration: filled(0x11),
        backbone_tokenizer: filled(0x22),
        backbone_weights: vec![filled(0x33)],
        adapters: Some(AdapterFiles {
            configuration: filled(0x44),
            weights: filled(0x55),
        }),
        head: Some(filled(0x66)),
        shape: ModelShape::Layout(LAYOUT_VERSION),
        question_sets: vec![three(), one()],
        recipe: filled(0x77),
    }
}

/// An encoder that answers a question given with its options, its head in
/// its backbone's one weights file.
fn dynamic_fields() -> ModelFieldsV2 {
    ModelFieldsV2 {
        format: ModelFormat::EncoderDynamicOption,
        tier: ModelTier::Encoder(EncoderTier::E140M),
        backbone_configuration: filled(0x11),
        backbone_tokenizer: filled(0x22),
        backbone_weights: vec![filled(0x31)],
        adapters: None,
        head: None,
        shape: ModelShape::Encoder(filled(0x9a)),
        question_sets: vec![one()],
        recipe: filled(0x77),
    }
}

fn encoder() -> ModelDescriptionV2 {
    ModelDescriptionV2::new(encoder_fields()).unwrap()
}

/// Version 1's own vector, as tests/card.rs builds it.
fn v1_fields() -> ModelFields {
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

fn v1() -> ModelDescription {
    ModelDescription::new(v1_fields()).unwrap()
}

// --- bytes written by hand -----------------------------------------------

/// `bytes` behind a two-byte little-endian length.
fn behind_length(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&u16::try_from(bytes.len()).unwrap().to_le_bytes());
    out.extend_from_slice(bytes);
}

/// A version 2 description's bytes written part by part with no help from
/// the crate's encoder, so that a hostile one can be written too.
#[derive(Clone)]
struct RawV2 {
    version: u8,
    format: Vec<u8>,
    tier: Vec<u8>,
    configuration: Vec<u8>,
    tokenizer: Vec<u8>,
    /// The count written; the number of files unless a case lies.
    shard_count: Option<u16>,
    shards: Vec<Vec<u8>>,
    adapter_configuration: Vec<u8>,
    adapter_weights: Vec<u8>,
    head: Vec<u8>,
    shape: Vec<u8>,
    /// The count written; the number of sets unless a case lies.
    set_count: Option<u16>,
    sets: Vec<Vec<u8>>,
    recipe: Vec<u8>,
    trailing: Vec<u8>,
}

impl RawV2 {
    /// The golden encoder, by hand.
    fn encoder() -> RawV2 {
        let mut sets = vec![three().to_vec(), one().to_vec()];
        sets.sort();
        RawV2 {
            version: 2,
            format: vec![2],
            tier: vec![13],
            configuration: filled(0x11).to_vec(),
            tokenizer: filled(0x22).to_vec(),
            shard_count: None,
            shards: [0x31, 0x32, 0x33]
                .map(|byte| filled(byte).to_vec())
                .to_vec(),
            adapter_configuration: Vec::new(),
            adapter_weights: Vec::new(),
            head: filled(0x66).to_vec(),
            shape: filled(0x99).to_vec(),
            set_count: None,
            sets,
            recipe: filled(0x77).to_vec(),
            trailing: Vec::new(),
        }
    }

    /// The decoder, by hand.
    fn decoder() -> RawV2 {
        RawV2 {
            format: vec![1],
            tier: vec![1],
            shards: vec![filled(0x33).to_vec()],
            adapter_configuration: filled(0x44).to_vec(),
            adapter_weights: filled(0x55).to_vec(),
            shape: vec![1],
            ..RawV2::encoder()
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let mut out = vec![self.version];
        behind_length(&mut out, &self.format);
        behind_length(&mut out, &self.tier);
        behind_length(&mut out, &self.configuration);
        behind_length(&mut out, &self.tokenizer);
        let count = self
            .shard_count
            .unwrap_or_else(|| u16::try_from(self.shards.len()).unwrap());
        out.extend_from_slice(&count.to_le_bytes());
        for shard in &self.shards {
            behind_length(&mut out, shard);
        }
        behind_length(&mut out, &self.adapter_configuration);
        behind_length(&mut out, &self.adapter_weights);
        behind_length(&mut out, &self.head);
        behind_length(&mut out, &self.shape);
        let count = self
            .set_count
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

/// What `tagged` computes underneath, with nothing but BLAKE3: the section
/// 9.3 frame for content (the context's ASCII, a zero byte, version 1 as two
/// little-endian bytes, the payload's length as eight), then the payload,
/// which is the tag byte followed by the body.
fn by_hand(tag: u8, body: &[u8]) -> DigestBytes {
    let mut framed = b"REDEYE-CONTENT-V1".to_vec();
    framed.push(0);
    framed.extend_from_slice(&1_u16.to_le_bytes());
    framed.extend_from_slice(&(u64::try_from(body.len()).unwrap() + 1).to_le_bytes());
    framed.push(tag);
    framed.extend_from_slice(body);
    Hasher::hash(&framed)
}

/// The weights digest's preimage for version 2, by hand: the version, then
/// behind their lengths the format, the files' count and each file, the
/// adapter weights and the head, an absent one as no bytes.
fn weights_preimage(fields: &ModelFieldsV2) -> Vec<u8> {
    let mut out = vec![2];
    behind_length(&mut out, &[fields.format.byte()]);
    out.extend_from_slice(
        &u16::try_from(fields.backbone_weights.len())
            .unwrap()
            .to_le_bytes(),
    );
    for shard in &fields.backbone_weights {
        behind_length(&mut out, shard);
    }
    let adapter_weights = fields.adapters.map(|files| files.weights);
    behind_length(
        &mut out,
        adapter_weights.as_ref().map_or(&[][..], |w| &w[..]),
    );
    behind_length(&mut out, fields.head.as_ref().map_or(&[][..], |h| &h[..]));
    out
}

// --- the sizes and formats ---------------------------------------------------

#[test]
fn every_format_and_size_has_one_byte_and_one_name() {
    assert_eq!(
        ModelFormat::ALL.map(ModelFormat::byte),
        [1, 2, 3],
        "the format bytes"
    );
    assert_eq!(
        ModelFormat::ALL.map(ModelFormat::name),
        [
            "decoder-lora",
            "encoder-multi-head",
            "encoder-dynamic-option"
        ]
    );
    assert_eq!(EncoderTier::ALL.map(EncoderTier::byte), [9, 10, 11, 12, 13]);
    assert_eq!(
        EncoderTier::ALL.map(EncoderTier::name),
        [
            "redeye-e-25m",
            "redeye-e-140m",
            "redeye-e-150m",
            "redeye-e-308m",
            "redeye-e-380m"
        ]
    );
    assert_eq!(
        ModelTier::ALL.map(ModelTier::byte),
        [1, 2, 9, 10, 11, 12, 13]
    );
    assert_eq!(
        ModelTier::ALL.map(ModelTier::name),
        [
            "redeye-s",
            "redeye-m",
            "redeye-e-25m",
            "redeye-e-140m",
            "redeye-e-150m",
            "redeye-e-308m",
            "redeye-e-380m"
        ]
    );
    // Every byte names at most one value, and only the listed ones name any.
    for byte in 0..=u8::MAX {
        assert_eq!(
            ModelFormat::from_byte(byte),
            ModelFormat::ALL.into_iter().find(|f| f.byte() == byte)
        );
        assert_eq!(
            ModelTier::from_byte(byte).is_some(),
            [1, 2, 9, 10, 11, 12, 13].contains(&byte),
            "tier byte {byte}"
        );
        assert_eq!(
            EncoderTier::from_byte(byte).is_some(),
            (9..=13).contains(&byte),
            "encoder byte {byte}"
        );
    }
    for tier in ModelTier::ALL {
        assert_eq!(ModelTier::from_byte(tier.byte()), Some(tier));
    }
    // Only the decoder has adapters; only the dynamic encoder may have no
    // head file.
    assert_eq!(
        ModelFormat::ALL.map(|f| (f.is_encoder(), f.has_adapters(), f.requires_head())),
        [
            (false, true, true),
            (true, false, true),
            (true, false, false)
        ]
    );
}

/// A decoder's size is written as version 1 writes its tier, so the two
/// versions say the same size with the same byte.
#[test]
fn a_decoders_size_is_the_byte_version_one_writes() {
    for tier in Tier::ALL {
        let mut fields = v1_fields();
        fields.tier = tier;
        let bytes = ModelDescription::new(fields).unwrap().encode();
        assert_eq!(bytes[1..4], [1, 0, ModelTier::Decoder(tier).byte()]);
        assert!(!ModelTier::Decoder(tier).is_encoder());
        assert_eq!(ModelTier::Decoder(tier).name(), tier.name());
    }
    // Tier keeps its two values and its backbones.
    assert_eq!(Tier::ALL, [Tier::S, Tier::M]);
    for tier in EncoderTier::ALL {
        assert!(ModelTier::Encoder(tier).is_encoder());
    }
}

// --- the bytes ---------------------------------------------------------------

#[test]
fn a_v2_descriptions_bytes_are_the_version_then_every_field_behind_its_length() {
    let bytes = encoder().encode();
    assert_eq!(bytes, RawV2::encoder().bytes());
    assert_eq!(bytes[0], MODEL_IDENTITY_VERSION_V2);
    // The version, the format, the tier, two files, the count and three
    // weights files, two absent adapter files, the head, the shape, the
    // count and two sets, and the recipe.
    assert_eq!(
        bytes.len(),
        1 + 3 + 3 + 2 * 34 + 2 + 3 * 34 + 2 + 2 + 34 + 34 + 2 + 2 * 34 + 34
    );
    assert_eq!(bytes[1..7], [1, 0, 2, 1, 0, 13]);

    let decoder = ModelDescriptionV2::new(decoder_fields()).unwrap();
    assert_eq!(decoder.encode(), RawV2::decoder().bytes());
    // The decoder's shape is its layout's one byte.
    let raw = RawV2::decoder();
    assert_eq!(raw.shape, [LAYOUT_VERSION]);
}

#[test]
fn every_format_reads_back_from_its_bytes_with_one_file_or_many() {
    let largest_sets: Vec<DigestBytes> = (0..MODEL_QUESTION_SETS_MAX)
        .map(|at| filled(0xd0 + u8::try_from(at).unwrap()))
        .collect();
    let shards = |count: usize| -> Vec<DigestBytes> {
        (0..count)
            .map(|at| filled(0x30 + u8::try_from(at).unwrap()))
            .collect()
    };
    let mut cases = Vec::new();
    for base in [encoder_fields(), decoder_fields(), dynamic_fields()] {
        for count in [1, 2, MODEL_WEIGHT_SHARDS_MAX] {
            let mut fields = base.clone();
            fields.backbone_weights = shards(count);
            cases.push(fields.clone());
            fields.question_sets.clone_from(&largest_sets);
            cases.push(fields);
        }
    }
    // The dynamic encoder with a head file, and every encoder size.
    let mut with_head = dynamic_fields();
    with_head.head = Some(filled(0x67));
    cases.push(with_head);
    for tier in EncoderTier::ALL {
        let mut fields = encoder_fields();
        fields.tier = ModelTier::Encoder(tier);
        cases.push(fields);
    }
    let mut medium = decoder_fields();
    medium.tier = ModelTier::Decoder(Tier::M);
    cases.push(medium);

    let mut identities = Vec::new();
    for fields in cases {
        let description = ModelDescriptionV2::new(fields.clone()).unwrap();
        let bytes = description.encode();
        let read = ModelDescriptionV2::decode(&bytes).unwrap();
        assert_eq!(read, description);
        assert_eq!(read.encode(), bytes);
        assert_eq!(read.identity(), description.identity());
        assert_eq!(read.weights(), description.weights());
        assert_eq!(read.fields().backbone_weights, fields.backbone_weights);
        // And through the reader of either version.
        assert_eq!(
            Description::decode(&bytes).unwrap(),
            Description::V2(description.clone())
        );
        assert!(
            !identities.contains(&description.identity()),
            "two cases share an identity"
        );
        identities.push(description.identity());
    }
}

/// Two weights files with the same bytes may both be named, and they keep
/// their places.
#[test]
fn the_weights_files_keep_the_order_they_are_given_in() {
    let mut fields = encoder_fields();
    fields.backbone_weights = vec![filled(0x39), filled(0x31), filled(0x39)];
    let description = ModelDescriptionV2::new(fields.clone()).unwrap();
    assert_eq!(
        description.fields().backbone_weights,
        fields.backbone_weights
    );
    let read = ModelDescriptionV2::decode(&description.encode()).unwrap();
    assert_eq!(read.fields().backbone_weights, fields.backbone_weights);

    let mut swapped = fields;
    swapped.backbone_weights.swap(0, 1);
    let swapped = ModelDescriptionV2::new(swapped).unwrap();
    assert_ne!(swapped.identity(), description.identity());
    assert_ne!(swapped.weights(), description.weights());
}

#[test]
fn a_v2_identity_and_weights_are_blake3_over_the_content_frame_the_tag_and_the_bytes() {
    for fields in [encoder_fields(), decoder_fields(), dynamic_fields()] {
        let description = ModelDescriptionV2::new(fields.clone()).unwrap();
        let bytes = description.encode();
        assert_eq!(*description.identity().as_bytes(), by_hand(0x63, &bytes));
        assert_eq!(
            description.identity(),
            ModelIdentity::of_canonical_description(&bytes)
        );
        let preimage = weights_preimage(&fields);
        assert_eq!(description.weights(), by_hand(0x64, &preimage));
        assert_ne!(description.weights(), by_hand(0x63, &preimage));
    }
    // The dynamic encoder's absent adapters and head are fields of no bytes
    // in the weights digest: version, format, count, one file, two zero
    // lengths.
    let preimage = weights_preimage(&dynamic_fields());
    assert_eq!(preimage.len(), 1 + 3 + 2 + 34 + 2 + 2);
    assert_eq!(preimage[preimage.len() - 4..], [0, 0, 0, 0]);
}

// --- the identity and the weights, apart ---------------------------------------

/// The golden's fields after one change, which must move the identity.
fn changed(change: impl FnOnce(&mut ModelFieldsV2)) -> ModelDescriptionV2 {
    let mut fields = encoder_fields();
    change(&mut fields);
    let changed = ModelDescriptionV2::new(fields).unwrap();
    assert_ne!(
        changed.identity(),
        encoder().identity(),
        "the change left the identity alone"
    );
    assert_ne!(changed.encode(), encoder().encode());
    changed
}

#[test]
fn a_v2_field_that_bears_no_weights_moves_the_identity_and_not_the_weights() {
    let same: [fn(&mut ModelFieldsV2); 7] = [
        |fields| fields.backbone_configuration = filled(0xa1),
        |fields| fields.backbone_tokenizer = filled(0xa2),
        |fields| fields.shape = ModelShape::Encoder(filled(0xa3)),
        |fields| fields.question_sets = vec![one()],
        |fields| fields.recipe = filled(0xa4),
        |fields| fields.tier = ModelTier::Encoder(EncoderTier::E140M),
        |fields| fields.question_sets = vec![three()],
    ];
    for change in same {
        let moved = changed(change);
        assert_eq!(moved.weights(), encoder().weights());
    }
    // A decoder's adapter configuration bears no weights either.
    let decoder = ModelDescriptionV2::new(decoder_fields()).unwrap();
    let mut fields = decoder_fields();
    fields.adapters = Some(AdapterFiles {
        configuration: filled(0xa5),
        weights: filled(0x55),
    });
    let moved = ModelDescriptionV2::new(fields).unwrap();
    assert_ne!(moved.identity(), decoder.identity());
    assert_eq!(moved.weights(), decoder.weights());
}

#[test]
fn the_v2_weights_digest_moves_with_every_weights_file_and_the_head() {
    let changes: [fn(&mut ModelFieldsV2); 5] = [
        |fields| fields.backbone_weights[0] = filled(0xb1),
        |fields| fields.backbone_weights[2] = filled(0xb3),
        |fields| fields.backbone_weights.push(filled(0xb4)),
        |fields| fields.backbone_weights.truncate(2),
        |fields| fields.head = Some(filled(0xb6)),
    ];
    for change in changes {
        let moved = changed(change);
        assert_ne!(moved.weights(), encoder().weights());
    }
}

/// The mutant that leaves the head out of the weights digest dies here: the
/// head alone moves both digests, and its absence is not its presence.
#[test]
fn the_v2_weights_digest_moves_with_the_head() {
    let moved = changed(|fields| fields.head = Some(filled(0x67)));
    assert_ne!(moved.weights(), encoder().weights());

    let with_head = {
        let mut fields = dynamic_fields();
        fields.head = Some(filled(0x66));
        ModelDescriptionV2::new(fields).unwrap()
    };
    let without = ModelDescriptionV2::new(dynamic_fields()).unwrap();
    assert_ne!(with_head.identity(), without.identity());
    assert_ne!(with_head.weights(), without.weights());
}

#[test]
fn the_v2_weights_digest_moves_with_the_adapter_weights_and_the_format() {
    let decoder = ModelDescriptionV2::new(decoder_fields()).unwrap();
    let mut fields = decoder_fields();
    fields.adapters = Some(AdapterFiles {
        configuration: filled(0x44),
        weights: filled(0xc5),
    });
    let moved = ModelDescriptionV2::new(fields).unwrap();
    assert_ne!(moved.identity(), decoder.identity());
    assert_ne!(moved.weights(), decoder.weights());

    // The same files under the other encoder format are other weights.
    let mut fields = encoder_fields();
    fields.format = ModelFormat::EncoderDynamicOption;
    let other = ModelDescriptionV2::new(fields).unwrap();
    assert_ne!(other.identity(), encoder().identity());
    assert_ne!(other.weights(), encoder().weights());
}

/// The same files under version 1 and under version 2 are two descriptions:
/// the version byte keeps both digests apart, and neither reader takes the
/// other's bytes.
#[test]
fn the_two_versions_never_share_a_digest_or_bytes() {
    let old = v1();
    let new = ModelDescriptionV2::new(decoder_fields()).unwrap();
    assert_ne!(old.identity(), new.identity());
    assert_ne!(old.weights(), new.weights());
    assert_eq!(
        ModelDescription::decode(&new.encode()).unwrap_err(),
        IdentityError::Version
    );
    assert_eq!(
        ModelDescriptionV2::decode(&old.encode()).unwrap_err(),
        IdentityError::Version
    );
    // The reader of either version reads each as its own.
    assert_eq!(
        Description::decode(&old.encode()).unwrap(),
        Description::V1(old.clone())
    );
    assert_eq!(Description::decode(&old.encode()).unwrap(), old);
    assert_eq!(Description::decode(&new.encode()).unwrap(), new);
    assert_ne!(Description::decode(&new.encode()).unwrap(), old);
    // Versions 3 and 4 are known: a version 2 description under either
    // byte is torn short of its fields (tests/card3.rs).
    for version in [3, 4] {
        let mut bytes = new.encode();
        bytes[0] = version;
        assert_eq!(
            Description::decode(&bytes).unwrap_err(),
            IdentityError::Torn
        );
    }
    for version in [0, 5, u8::MAX] {
        let mut bytes = new.encode();
        bytes[0] = version;
        assert_eq!(
            Description::decode(&bytes).unwrap_err(),
            IdentityError::Version
        );
    }
    assert_eq!(Description::decode(&[]).unwrap_err(), IdentityError::Torn);

    // Version 1 through the reader of either version: every digest is
    // version 1's own.
    let either = Description::from(old.clone());
    assert_eq!(either.version(), MODEL_IDENTITY_VERSION);
    assert_eq!(either.encode(), old.encode());
    assert_eq!(either.identity(), old.identity());
    assert_eq!(either.weights(), old.weights());
    assert_eq!(either.question_sets(), &old.fields().question_sets[..]);
    let either = Description::from(new.clone());
    assert_eq!(either.version(), MODEL_IDENTITY_VERSION_V2);
    assert_eq!(either.identity(), new.identity());
    assert_eq!(either.weights(), new.weights());
}

// --- refusals ------------------------------------------------------------------

fn refused(base: ModelFieldsV2, change: impl FnOnce(&mut ModelFieldsV2)) -> IdentityError {
    let mut fields = base;
    change(&mut fields);
    ModelDescriptionV2::new(fields).unwrap_err()
}

/// The mutant that lets an encoder carry adapters dies here, from fields and
/// from bytes.
#[test]
fn an_encoder_with_adapters_is_refused_from_fields_and_from_bytes() {
    let adapters = Some(AdapterFiles {
        configuration: filled(0x44),
        weights: filled(0x55),
    });
    assert_eq!(
        refused(encoder_fields(), |fields| fields.adapters = adapters),
        IdentityError::Adapters
    );
    assert_eq!(
        refused(dynamic_fields(), |fields| fields.adapters = adapters),
        IdentityError::Adapters
    );
    let mut raw = RawV2::encoder();
    raw.adapter_configuration = filled(0x44).to_vec();
    raw.adapter_weights = filled(0x55).to_vec();
    assert_eq!(
        ModelDescriptionV2::decode(&raw.bytes()).unwrap_err(),
        IdentityError::Adapters
    );
}

/// The mutant that takes a description with no weights file dies here, from
/// fields and from bytes.
#[test]
fn a_v2_description_with_no_weights_file_is_refused() {
    for base in [encoder_fields(), decoder_fields(), dynamic_fields()] {
        assert_eq!(
            refused(base, |fields| fields.backbone_weights.clear()),
            IdentityError::WeightShards
        );
    }
    let mut raw = RawV2::encoder();
    raw.shards.clear();
    assert_eq!(
        ModelDescriptionV2::decode(&raw.bytes()).unwrap_err(),
        IdentityError::WeightShards
    );
}

/// The mutant that skips the canonical check dies here: the question sets
/// out of order read as no description.
#[test]
fn a_v2_description_with_its_question_sets_out_of_order_is_not_canonical() {
    let mut raw = RawV2::encoder();
    raw.sets.reverse();
    assert_eq!(
        ModelDescriptionV2::decode(&raw.bytes()).unwrap_err(),
        IdentityError::NotCanonical
    );
    // The same sets in order read.
    raw.sets.reverse();
    assert_eq!(ModelDescriptionV2::decode(&raw.bytes()).unwrap(), encoder());
}

#[test]
fn a_v2_description_made_from_fields_refuses_each_rule_by_name() {
    // The format decides the tier's kind.
    assert_eq!(
        refused(encoder_fields(), |fields| fields.tier =
            ModelTier::Decoder(Tier::S)),
        IdentityError::FormatTier
    );
    assert_eq!(
        refused(dynamic_fields(), |fields| fields.tier =
            ModelTier::Decoder(Tier::M)),
        IdentityError::FormatTier
    );
    assert_eq!(
        refused(decoder_fields(), |fields| fields.tier =
            ModelTier::Encoder(EncoderTier::E380M)),
        IdentityError::FormatTier
    );
    // The decoder must have adapters.
    assert_eq!(
        refused(decoder_fields(), |fields| fields.adapters = None),
        IdentityError::Adapters
    );
    // A head where the format requires one.
    assert_eq!(
        refused(decoder_fields(), |fields| fields.head = None),
        IdentityError::Head
    );
    assert_eq!(
        refused(encoder_fields(), |fields| fields.head = None),
        IdentityError::Head
    );
    // The shape's kind is the format's, and a decoder's layout is the one
    // this crate writes.
    assert_eq!(
        refused(encoder_fields(), |fields| fields.shape =
            ModelShape::Layout(LAYOUT_VERSION)),
        IdentityError::Shape
    );
    assert_eq!(
        refused(dynamic_fields(), |fields| fields.shape =
            ModelShape::Layout(LAYOUT_VERSION)),
        IdentityError::Shape
    );
    assert_eq!(
        refused(decoder_fields(), |fields| fields.shape =
            ModelShape::Encoder(filled(0x99))),
        IdentityError::Shape
    );
    for layout in [0, 2, u8::MAX] {
        assert_eq!(
            refused(decoder_fields(), |fields| fields.shape =
                ModelShape::Layout(layout)),
            IdentityError::Layout
        );
    }
    // One weights file to the bound.
    assert_eq!(
        refused(encoder_fields(), |fields| fields.backbone_weights =
            vec![filled(0x31); MODEL_WEIGHT_SHARDS_MAX + 1]),
        IdentityError::WeightShards
    );
    let mut at_bound = encoder_fields();
    at_bound.backbone_weights = vec![filled(0x31); MODEL_WEIGHT_SHARDS_MAX];
    ModelDescriptionV2::new(at_bound).unwrap();
    // The question sets, as version 1's.
    assert_eq!(
        refused(encoder_fields(), |fields| fields.question_sets.clear()),
        IdentityError::QuestionSets
    );
    assert_eq!(
        refused(encoder_fields(), |fields| fields.question_sets = (0
            ..=MODEL_QUESTION_SETS_MAX)
            .map(|at| filled(u8::try_from(at).unwrap()))
            .collect()),
        IdentityError::QuestionSets
    );
    assert_eq!(
        refused(encoder_fields(), |fields| fields.question_sets =
            vec![one(), three(), one()]),
        IdentityError::DuplicateQuestionSet
    );
    // Question sets in any order are one description.
    let mut reversed = encoder_fields();
    reversed.question_sets.reverse();
    let reversed = ModelDescriptionV2::new(reversed).unwrap();
    assert_eq!(reversed, encoder());
    let sets = &reversed.fields().question_sets;
    assert!(sets[0] < sets[1]);
}

fn read_raw(raw: &RawV2, change: impl FnOnce(&mut RawV2)) -> IdentityError {
    let mut raw = raw.clone();
    change(&mut raw);
    ModelDescriptionV2::decode(&raw.bytes()).unwrap_err()
}

#[test]
fn a_v2_description_read_from_bytes_refuses_each_rule_by_name() {
    let encoder = RawV2::encoder();
    let decoder = RawV2::decoder();
    for version in [0, 1, 3, u8::MAX] {
        assert_eq!(
            read_raw(&encoder, |raw| raw.version = version),
            IdentityError::Version
        );
    }
    assert_eq!(
        read_raw(&encoder, |raw| raw.trailing = vec![0]),
        IdentityError::Trailing
    );
    // The format and the tier: unknown bytes, then a field's length.
    for format in [0, 4, u8::MAX] {
        assert_eq!(
            read_raw(&encoder, |raw| raw.format = vec![format]),
            IdentityError::Format
        );
    }
    assert_eq!(
        read_raw(&encoder, |raw| raw.format = vec![2, 0]),
        IdentityError::Field
    );
    assert_eq!(
        read_raw(&encoder, |raw| raw.format = Vec::new()),
        IdentityError::Field
    );
    for tier in [0, 3, 8, 14, u8::MAX] {
        assert_eq!(
            read_raw(&encoder, |raw| raw.tier = vec![tier]),
            IdentityError::Tier
        );
    }
    assert_eq!(
        read_raw(&encoder, |raw| raw.tier = vec![13, 0]),
        IdentityError::Field
    );
    assert_eq!(
        read_raw(&encoder, |raw| raw.tier = vec![1]),
        IdentityError::FormatTier
    );
    assert_eq!(
        read_raw(&decoder, |raw| raw.tier = vec![13]),
        IdentityError::FormatTier
    );
    // The digests' lengths.
    assert_eq!(
        read_raw(&encoder, |raw| {
            raw.configuration.pop();
        }),
        IdentityError::Field
    );
    assert_eq!(
        read_raw(&encoder, |raw| raw.tokenizer.push(0)),
        IdentityError::Field
    );
    assert_eq!(
        read_raw(&encoder, |raw| raw.recipe = Vec::new()),
        IdentityError::Field
    );
}

#[test]
fn a_v2_descriptions_files_read_from_bytes_refuse_each_rule_by_name() {
    let encoder = RawV2::encoder();
    let decoder = RawV2::decoder();
    // The weights files: a count past the bound is refused before it sizes
    // anything, none is refused, and each file is thirty-two bytes.
    assert_eq!(
        read_raw(&encoder, |raw| raw.shard_count = Some(u16::MAX)),
        IdentityError::WeightShards
    );
    assert_eq!(
        read_raw(&encoder, |raw| raw.shards =
            vec![filled(0x31).to_vec(); MODEL_WEIGHT_SHARDS_MAX + 1]),
        IdentityError::WeightShards
    );
    assert_eq!(
        read_raw(&encoder, |raw| raw.shard_count = Some(0)),
        IdentityError::Field
    );
    assert_eq!(
        read_raw(&encoder, |raw| {
            raw.shards[1].pop();
        }),
        IdentityError::Field
    );
    assert_eq!(
        read_raw(&encoder, |raw| raw.shards[2] = Vec::new()),
        IdentityError::Field
    );
    // The adapters: both or neither, as the format says.
    assert_eq!(
        read_raw(&encoder, |raw| raw.adapter_configuration =
            filled(0x44).to_vec()),
        IdentityError::Adapters
    );
    assert_eq!(
        read_raw(&encoder, |raw| raw.adapter_weights = filled(0x55).to_vec()),
        IdentityError::Adapters
    );
    assert_eq!(
        read_raw(&decoder, |raw| raw.adapter_weights = Vec::new()),
        IdentityError::Adapters
    );
    assert_eq!(
        read_raw(&decoder, |raw| {
            raw.adapter_configuration = Vec::new();
            raw.adapter_weights = Vec::new();
        }),
        IdentityError::Adapters
    );
    assert_eq!(
        read_raw(&decoder, |raw| raw.adapter_configuration = vec![0x44; 16]),
        IdentityError::Field
    );
    // The head.
    assert_eq!(
        read_raw(&encoder, |raw| raw.head = Vec::new()),
        IdentityError::Head
    );
    assert_eq!(
        read_raw(&decoder, |raw| raw.head = Vec::new()),
        IdentityError::Head
    );
    assert_eq!(
        read_raw(&encoder, |raw| raw.head = vec![0x66; 33]),
        IdentityError::Field
    );
}

#[test]
fn a_v2_descriptions_shape_and_sets_read_from_bytes_refuse_each_rule_by_name() {
    let encoder = RawV2::encoder();
    let decoder = RawV2::decoder();
    // The shape: one byte for a decoder's layout, thirty-two for an
    // encoder's file, and nothing between.
    assert_eq!(
        read_raw(&encoder, |raw| raw.shape = vec![1]),
        IdentityError::Shape
    );
    assert_eq!(
        read_raw(&decoder, |raw| raw.shape = filled(0x99).to_vec()),
        IdentityError::Shape
    );
    assert_eq!(
        read_raw(&decoder, |raw| raw.shape = vec![2]),
        IdentityError::Layout
    );
    for length in [0, 2, 31, 33] {
        assert_eq!(
            read_raw(&encoder, |raw| raw.shape = vec![0x99; length]),
            IdentityError::Field,
            "a shape of {length} bytes"
        );
    }
    // The question sets, as version 1's.
    assert_eq!(
        read_raw(&encoder, |raw| raw.set_count = Some(u16::MAX)),
        IdentityError::QuestionSets
    );
    assert_eq!(
        read_raw(&encoder, |raw| raw.sets.clear()),
        IdentityError::QuestionSets
    );
    assert_eq!(
        read_raw(&encoder, |raw| raw.sets[1] = raw.sets[0].clone()),
        IdentityError::DuplicateQuestionSet
    );
    assert_eq!(
        read_raw(&encoder, |raw| raw.sets.reverse()),
        IdentityError::NotCanonical
    );

    // Every cut ends inside a field.
    let bytes = encoder.bytes();
    for cut in 0..bytes.len() {
        assert_eq!(
            ModelDescriptionV2::decode(&bytes[..cut]).unwrap_err(),
            IdentityError::Torn,
            "cut at {cut}"
        );
    }
}

#[test]
fn every_description_refusal_of_either_version_has_its_own_name() {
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
        (IdentityError::Format, "redeye-model-identity-format"),
        (
            IdentityError::FormatTier,
            "redeye-model-identity-format-tier",
        ),
        (IdentityError::Adapters, "redeye-model-identity-adapters"),
        (IdentityError::Head, "redeye-model-identity-head"),
        (IdentityError::Shape, "redeye-model-identity-shape"),
        (
            IdentityError::WeightShards,
            "redeye-model-identity-weight-shards",
        ),
    ];
    let mut seen = Vec::new();
    for (error, name) in names {
        assert_eq!(error.name(), name);
        assert_eq!(CardError::Identity(error).name(), name);
        assert!(!seen.contains(&name), "{name} twice");
        seen.push(name);
    }
}

/// No changed byte of a version 2 description reads as other bytes: each
/// is refused, or reads as a description whose bytes are the changed ones.
#[test]
fn no_changed_byte_of_a_v2_description_reads_as_other_bytes() {
    for bytes in [RawV2::encoder().bytes(), RawV2::decoder().bytes()] {
        let mut taken = 0_usize;
        for at in 0..bytes.len() {
            for value in 0..=u8::MAX {
                if value == bytes[at] {
                    continue;
                }
                let mut changed = bytes.clone();
                changed[at] = value;
                if let Ok(read) = ModelDescriptionV2::decode(&changed) {
                    assert_eq!(read.encode(), changed, "byte {at} set to {value}");
                    taken += 1;
                }
            }
        }
        assert!(taken > 0);
    }
}

// --- the card --------------------------------------------------------------------

const WATCH: State = State {
    mode: Mode::WatchOnly,
    tuned: false,
    qualified: false,
};

fn thresholds() -> Vec<Threshold> {
    vec![
        Threshold {
            set: three(),
            question: 1,
            at: 640_000,
            rule: Rule::BenignOneInHundred,
            rows: Some(filled(0x88)),
        },
        Threshold {
            set: one(),
            question: 0,
            at: PROBABILITY_SCALE / 2,
            rule: Rule::Half,
            rows: None,
        },
    ]
}

fn card() -> ModelCard {
    ModelCard::new(
        encoder(),
        "redeye-e-380m",
        WATCH,
        thresholds(),
        Vec::new(),
        vec![Limit::LabRun, Limit::OneSeed],
    )
    .unwrap()
}

#[test]
fn a_card_holding_a_v2_description_is_version_2_and_reads_back() {
    let card = card();
    assert_eq!(card.version(), MODEL_CARD_VERSION_V2);
    assert_eq!(card.description(), &encoder());
    assert_eq!(card.identity(), encoder().identity());
    let bytes = card.encode();
    assert_eq!(bytes[0], MODEL_CARD_VERSION_V2);
    let description = encoder().encode();
    assert_eq!(
        bytes[1..3],
        u16::try_from(description.len()).unwrap().to_le_bytes()
    );
    assert_eq!(bytes[3..3 + description.len()], description[..]);
    let read = ModelCard::decode(&bytes).unwrap();
    assert_eq!(read, card);
    assert_eq!(read.identity(), encoder().identity());
    assert_eq!(read.encode(), bytes);
    // The thresholds name the description's sets by place.
    assert_eq!(read.thresholds(), card.thresholds());

    // A version 1 description still makes a version 1 card, byte for byte
    // as before.
    let old = ModelCard::new(v1(), "redeye-s", WATCH, Vec::new(), Vec::new(), Vec::new()).unwrap();
    assert_eq!(old.version(), MODEL_CARD_VERSION);
    assert_eq!(old.encode()[0], MODEL_CARD_VERSION);
    assert_eq!(old.description(), &v1());
    assert_eq!(old.identity(), v1().identity());
    assert_eq!(ModelCard::decode(&old.encode()).unwrap(), old);

    // Every format makes a card.
    for fields in [decoder_fields(), dynamic_fields()] {
        let description = ModelDescriptionV2::new(fields).unwrap();
        let card = ModelCard::new(
            description.clone(),
            "redeye-x",
            WATCH,
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        assert_eq!(ModelCard::decode(&card.encode()).unwrap(), card);
        assert_eq!(card.identity(), description.identity());
    }
}

/// One card's facts are never written two ways: a version 2 card holds a
/// version 2 description and a version 1 card a version 1 description.
#[test]
fn a_cards_version_is_its_descriptions() {
    let v2_card = card().encode();
    let v1_card = ModelCard::new(v1(), "redeye-s", WATCH, Vec::new(), Vec::new(), Vec::new())
        .unwrap()
        .encode();

    // A version 2 card around a version 1 description.
    let mut forged = v1_card.clone();
    forged[0] = MODEL_CARD_VERSION_V2;
    assert_eq!(ModelCard::decode(&forged).unwrap_err(), CardError::Version);
    // A version 1 card around a version 2 description: version 1's reader
    // refuses it, as it always has.
    let mut forged = v2_card.clone();
    forged[0] = MODEL_CARD_VERSION;
    assert_eq!(
        ModelCard::decode(&forged).unwrap_err(),
        CardError::Identity(IdentityError::Version)
    );
    // Any other version.
    for version in [0, 3, u8::MAX] {
        let mut forged = v2_card.clone();
        forged[0] = version;
        assert_eq!(ModelCard::decode(&forged).unwrap_err(), CardError::Version);
    }
    // A version 2 card's description keeps its own refusals.
    let mut raw = RawV2::encoder();
    raw.adapter_weights = filled(0x55).to_vec();
    raw.adapter_configuration = filled(0x44).to_vec();
    let description = raw.bytes();
    let mut forged = vec![MODEL_CARD_VERSION_V2];
    behind_length(&mut forged, &description);
    forged.extend_from_slice(&v2_card[3 + encoder().encode().len()..]);
    assert_eq!(
        ModelCard::decode(&forged).unwrap_err(),
        CardError::Identity(IdentityError::Adapters)
    );
    // An empty description under version 2 is torn, not another version.
    let mut forged = vec![MODEL_CARD_VERSION_V2, 0, 0];
    forged.extend_from_slice(&v2_card[3 + encoder().encode().len()..]);
    assert_eq!(
        ModelCard::decode(&forged).unwrap_err(),
        CardError::Identity(IdentityError::Torn)
    );
}

#[test]
fn a_v2_cards_thresholds_name_only_its_descriptions_sets() {
    let mut stray = thresholds();
    stray[0].set = filled(0xee);
    assert_eq!(
        ModelCard::new(
            encoder(),
            "redeye-e-380m",
            WATCH,
            stray,
            Vec::new(),
            Vec::new()
        )
        .unwrap_err(),
        CardError::ThresholdSet
    );
    // A place past the description's sets.
    let mut bytes = card().encode();
    let at = 3 + encoder().encode().len() + 2 + "redeye-e-380m".len() + 3 + 2;
    assert_eq!(bytes[at..at + 2], [0, 0]);
    bytes[at] = 2;
    assert_eq!(
        ModelCard::decode(&bytes).unwrap_err(),
        CardError::ThresholdSet
    );
}

#[test]
fn no_changed_byte_of_a_v2_card_reads_as_other_bytes() {
    let bytes = card().encode();
    let identity = card().identity();
    let description = 3..3 + encoder().encode().len();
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
    assert!(taken > 0 && refused > 0, "{taken} taken, {refused} refused");
}

// --- the golden ------------------------------------------------------------------

/// The version 2 identity golden, which the Python reference port of the
/// description is held to. One line for each field, in the description's
/// order, as `NAME<TAB>VALUE`, each ended by one line feed; a digest is its
/// 32 bytes in lowercase hex, an absent part is `absent`.
///
/// * `version`: the number.
/// * `format`, `tier`: the byte, then the name.
/// * `backbone-weights`: one line for each file, in the description's
///   order.
/// * `shape`: the encoder's shape file's 32 bytes.
/// * `question-set`: one line for each, ascending.
/// * `bytes`: the canonical bytes, [`ModelDescriptionV2::encode`].
/// * `weights-preimage`: what the weights digest is taken over.
/// * `identity`: [`ModelDescriptionV2::identity`].
/// * `weights`: [`ModelDescriptionV2::weights`].
fn identity2_golden() -> String {
    let description = encoder();
    let fields = description.fields();
    let digest_or_absent =
        |digest: Option<&DigestBytes>| digest.map_or_else(|| "absent".to_owned(), |d| hex(d));
    let mut text = format!("version\t{MODEL_IDENTITY_VERSION_V2}\n");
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
        panic!("the golden is an encoder's");
    };
    writeln!(text, "shape\t{}", hex(shape)).unwrap();
    for set in &fields.question_sets {
        writeln!(text, "question-set\t{}", hex(set)).unwrap();
    }
    writeln!(text, "recipe\t{}", hex(&fields.recipe)).unwrap();
    writeln!(text, "bytes\t{}", hex(&description.encode())).unwrap();
    writeln!(text, "weights-preimage\t{}", hex(&weights_preimage(fields))).unwrap();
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
fn the_v2_description_matches_the_identity2_golden() {
    let golden = include_str!("golden/identity2-encoder.txt");
    assert_eq!(identity2_golden(), golden);

    // Read back from the file alone: its bytes are a description, and the
    // description's digests are the file's.
    let read = ModelDescriptionV2::decode(&unhex(line(golden, "bytes"))).unwrap();
    assert_eq!(read, encoder());
    assert_eq!(hex(read.identity().as_bytes()), line(golden, "identity"));
    assert_eq!(hex(&read.weights()), line(golden, "weights"));
    assert_eq!(
        hex(&by_hand(0x64, &unhex(line(golden, "weights-preimage")))),
        line(golden, "weights")
    );
    assert_eq!(
        hex(&by_hand(0x63, &unhex(line(golden, "bytes")))),
        line(golden, "identity")
    );
    assert_eq!(line(golden, "format"), "2\tencoder-multi-head");
    assert_eq!(line(golden, "tier"), "13\tredeye-e-380m");

    // Its question sets are version 1's golden's, so a port that reads one
    // reads the other.
    let v1_golden = include_str!("golden/identity1-small.txt");
    let sets = |golden: &str| -> Vec<String> {
        golden
            .lines()
            .filter_map(|line| line.strip_prefix("question-set\t"))
            .map(str::to_owned)
            .collect()
    };
    assert_eq!(sets(golden), sets(v1_golden));
    assert_eq!(sets(golden).len(), 2);
}
