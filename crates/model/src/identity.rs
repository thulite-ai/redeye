//! What a model is: the description its identity is taken over.
//!
//! A verdict has to name the model that answered it by a value that is the
//! same wherever it appears: an annotation record's `model`, an `AnnotateV1`
//! request's `profile`, a placement and the model card.
//! That value is a [`ModelIdentity`]. The type lives in `redeye-core`'s
//! `wire`, beside the tag it is taken under, because that crate's records and
//! `AnnotateV1` must name it and this crate depends on that one. What is
//! hashed is defined here and nowhere else.
//!
//! # The canonical bytes
//!
//! One version byte, [`MODEL_IDENTITY_VERSION`], then the fields in this
//! order, every one behind a two-byte little-endian length:
//!
//! | Field | Bytes | What it is |
//! |---|---|---|
//! | tier | 1 | 1 for `redeye-s`, 2 for `redeye-m` |
//! | backbone configuration | 32 | the configuration the backbone's weights are read under |
//! | backbone tokenizer | 32 | the tokenizer the model is trained and run with |
//! | backbone weights | 32 | the backbone's own weights, before any adapter |
//! | adapter configuration | 32 | how the adapters are applied to the backbone |
//! | adapter weights | 32 | the adapters' own weights |
//! | head | 32 | the head's weights |
//! | layout | 1 | the prompt layout's version |
//! | question sets | 2, then 34 each | a count, then each set's digest behind its own length, ascending, none twice |
//! | recipe | 32 | the training recipe |
//!
//! The identity is `tagged(DigestTag::ModelIdentity, bytes)`: the digest
//! every Redeye structure uses, under a tag of its own (0x63). No text and no
//! JSON is hashed.
//!
//! Every 32-byte field but a question set's is the content digest of one
//! file's bytes, `redeye_core::hash::digest(1, bytes)`: the
//! framing `tagged` itself uses, so the lab and the tree need one primitive.
//! A question set's is [`crate::question::QuestionSet::digest`]. The fields
//! are in the order of what each is for, never of what a file is called.
//!
//! The tier names the backbone, so the description
//! carries no backbone name: a name beside the tier could only repeat it or
//! contradict it, and the three content digests are what bind the backbone's
//! bytes. The layout's version and a question set's digest together give
//! that set's compiled layout digest ([`crate::layout::Compiled::digest`]),
//! so the description names every prompt the model reads without holding
//! one.
//!
//! # What is not in it
//!
//! Thresholds, measured totals, the state (tuned, qualified), a date and a
//! run's name are the card's ([`crate::card`]). A changed threshold is not a
//! different model.
//!
//! # The weights
//!
//! An annotation record also carries `weights`. For one of Redeye's own
//! models that is [`ModelDescription::weights`]: the digest, under
//! [`DigestTag::ModelWeights`] (0x64), of the version byte and the three
//! weight-bearing fields alone (backbone weights, adapter weights, head),
//! each behind its length. So the identity fixes the weights, and the weights
//! do not fix the identity: two models that differ only in a tokenizer, a
//! configuration, a layout, their question sets or a recipe share their
//! weights digest and never their identity.
//!
//! # Limits of version 1
//!
//! One file for each part. A backbone whose weights are split across files,
//! or a model with no adapters, needs a later version: version 2.
//!
//! # Version 2
//!
//! [`ModelDescriptionV2`] describes a model by its [`ModelFormat`]: a
//! decoder with adapters, as version 1 does, or a bidirectional encoder
//! trained whole, with no adapters. Version 1 is unchanged, byte for byte:
//! [`ModelDescription`] reads and writes version 1 alone, and refuses a
//! version 2 description as [`IdentityError::Version`]. [`Description`] is
//! either, read by its first byte.
//!
//! One version byte, [`MODEL_IDENTITY_VERSION_V2`], then the fields in this
//! order, every one behind a two-byte little-endian length, as version 1's
//! are. An absent part is a field of no bytes: its length, zero, and
//! nothing after it.
//!
//! | Field | Bytes | What it is |
//! |---|---|---|
//! | format | 1 | [`ModelFormat::byte`]: 1 decoder with adapters, 2 encoder with a head for each question, 3 encoder that answers a question given with its options |
//! | tier | 1 | [`ModelTier::byte`]: 1 `redeye-s` and 2 `redeye-m` (decoders), 10 to 13 the encoder sizes |
//! | backbone configuration | 32 | the configuration the backbone's weights are read under |
//! | backbone tokenizer | 32 | the tokenizer the model is trained and run with |
//! | backbone weights | 2, then 34 each | a count, 1 to [`MODEL_WEIGHT_SHARDS_MAX`], then each weights file's digest behind its own length, in ascending order of the files' names |
//! | adapter configuration | 32 or 0 | present for a format with adapters, absent for any other |
//! | adapter weights | 32 or 0 | present exactly when the adapter configuration is |
//! | head | 32 or 0 | the head's weights; absent only for [`ModelFormat::EncoderDynamicOption`], whose head is in the backbone's weights |
//! | shape | 1 or 32 | a decoder's prompt layout version (1 byte, [`crate::layout::LAYOUT_VERSION`]), or an encoder's shape file's content digest (32): what the model reads its input by |
//! | question sets | 2, then 34 each | as version 1's: a count, then each set's digest behind its own length, ascending, none twice |
//! | recipe | 32 | the training recipe |
//!
//! The format decides the tier's kind, the adapters, whether a head may be
//! absent and the shape's kind, and every other combination is refused by
//! name: so there is one byte string for each version 2 description, as
//! there is for each version 1 one.
//!
//! The weights files are not sorted here. Their order is the order of the
//! files' names, which the writer gives, and it is part of the model: the
//! same files listed in another order are another description. Two files
//! with the same bytes may both be named.
//!
//! The identity is `tagged(DigestTag::ModelIdentity, bytes)`, as version
//! 1's: the first byte keeps the two versions' bytes apart under the one
//! tag.
//!
//! The weights digest ([`ModelDescriptionV2::weights`]) is taken, under
//! [`DigestTag::ModelWeights`] (0x64), over the version byte, then behind
//! their lengths the format, the backbone's weights (their count, then each
//! file's digest), the adapter weights and the head, an absent one as a
//! field of no bytes. So, as in version 1, two models that differ only in a
//! tokenizer, a configuration, an adapter configuration, a shape, their
//! tier, their question sets or a recipe share their weights digest and
//! never their identity, and any weights file, the adapter weights or the
//! head moves both.
//!
//! # Version 3
//!
//! [`ModelDescriptionV3`] describes an encoder by version 2's fields and
//! then by what it reads its text by: the pre-pass the text was folded by
//! before the tokenizer split it, the window profile it was trained at and
//! how its windows were framed. Two models that differ in any of the three
//! give different answers to the same text, so each is in the identity,
//! never on the card. Versions 1 and 2 are unchanged, byte for byte.
//!
//! One version byte, [`MODEL_IDENTITY_VERSION_V3`], then version 2's fields
//! exactly as version 2 writes them after its own version byte, then these,
//! every one behind a two-byte little-endian length:
//!
//! | Field | Bytes | What it is |
//! |---|---|---|
//! | pre-pass | 1 | [`Prepass::byte`]: 1 `boundary`, 2 `decode-v4`, 3 `decode-v5` |
//! | window | 4 | [`TrainedProfile::window`], little-endian |
//! | overlap | 4 | [`TrainedProfile::overlap`], little-endian |
//! | longest task | 4 | [`TrainedProfile::task_max`], little-endian |
//! | framing | 1 | [`Framing::byte`]: 1 `task-line-content-line-short-last` |
//!
//! Version 2's rules hold, and the format is an encoder's: a decoder reads
//! its prompt by a layout, not in windows. The window must be longer than
//! the longest task and the overlap together. An unknown pre-pass or
//! framing is refused by name.
//!
//! The identity is `tagged(DigestTag::ModelIdentity, bytes)`, as the other
//! versions'. The weights digest ([`ModelDescriptionV3::weights`]) is taken
//! over the version byte, 3, then version 2's weight-bearing fields as
//! version 2 writes them: the pre-pass, the profile and the framing move the
//! identity and not the weights.
//!
//! # Version 4
//!
//! [`ModelDescriptionV4`] describes an encoder by version 3's fields and
//! then by how its parts compute: the backbone's architecture, the head's,
//! and its per-token X-Ray head with that head's weights. Versions 1 to 3
//! are unchanged, byte for byte.
//!
//! One version byte, [`MODEL_IDENTITY_VERSION_V4`], then version 3's fields
//! exactly as version 3 writes them after its own version byte, then these,
//! every one behind a two-byte little-endian length:
//!
//! | Field | Bytes | What it is |
//! |---|---|---|
//! | backbone | 1 | [`BackboneArch::byte`]: 1 `UltraBERT`, 2 `ModernBERT`, 3 `RedeyeBaseV1` |
//! | head | 1 | [`HeadArch::byte`]: 1 one linear head a set, 2 the joint field head, 3 the joint field head and the dynamic option head |
//! | X-Ray | 1 | [`XRayHeadKind::byte`]: 0 none, 1 the span head, 2 the `FiLM` hybrid head |
//! | X-Ray weights | 32 or 0 | the X-Ray head's file's content digest: present exactly when there is an X-Ray head |
//!
//! Version 3's rules hold, and the format is [`ModelFormat::EncoderMultiHead`]:
//! every head of version 4 is in the one head file. The `FiLM` X-Ray head
//! reads the joint field head's field vectors, so it needs a joint head.
//! An unknown tag is refused by name.
//!
//! The identity is `tagged(DigestTag::ModelIdentity, bytes)`, as the other
//! versions'. The weights digest ([`ModelDescriptionV4::weights`]) is taken
//! over the version byte, 4, then version 2's weight-bearing fields as
//! version 2 writes them, then the X-Ray weights field: the tags move the
//! identity and not the weights, and the X-Ray head's file moves both.

use alloc::vec::Vec;

use redeye_core::bounds::model::{MODEL_QUESTION_SETS_MAX, MODEL_WEIGHT_SHARDS_MAX};
use redeye_core::hash::DigestBytes;
use redeye_core::wire::{DigestTag, In, ModelIdentity, Out, WireError, tagged};

use crate::layout::LAYOUT_VERSION;
use crate::tier::{BackboneArch, HeadArch, ModelFormat, ModelTier, Tier, XRayHeadKind};

/// The canonical description's version: its first byte, and the first byte
/// of what the weights digest is taken over.
pub const MODEL_IDENTITY_VERSION: u8 = 1;

/// The version 2 description's version: its first byte, and the first byte
/// of what its weights digest is taken over (the module's "Version 2").
pub const MODEL_IDENTITY_VERSION_V2: u8 = 2;

/// The version 3 description's version: its first byte, and the first byte
/// of what its weights digest is taken over (the module's "Version 3").
pub const MODEL_IDENTITY_VERSION_V3: u8 = 3;

/// The version 4 description's version: its first byte, and the first byte
/// of what its weights digest is taken over (the module's "Version 4").
pub const MODEL_IDENTITY_VERSION_V4: u8 = 4;

/// The files a model reads from its backbone, each by its content digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BackboneFiles {
    /// The configuration the backbone's weights are read under.
    pub configuration: DigestBytes,
    /// The tokenizer the model is trained and run with.
    pub tokenizer: DigestBytes,
    /// The backbone's own weights, before any adapter.
    pub weights: DigestBytes,
}

/// The adapters trained onto the backbone, each file by its content digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AdapterFiles {
    /// How the adapters are applied to the backbone.
    pub configuration: DigestBytes,
    /// The adapters' own weights.
    pub weights: DigestBytes,
}

/// A description's fields, as its writer gives them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelFields {
    /// The size, which names the backbone.
    pub tier: Tier,
    /// The backbone's files.
    pub backbone: BackboneFiles,
    /// The adapters' files.
    pub adapters: AdapterFiles,
    /// The head's weights, by their content digest.
    pub head: DigestBytes,
    /// The prompt layout's version.
    pub layout: u8,
    /// The question sets the model was trained to answer, each by its
    /// digest, in any order.
    pub question_sets: Vec<DigestBytes>,
    /// The training recipe, by its content digest.
    pub recipe: DigestBytes,
}

/// Why a description was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IdentityError {
    /// A version this reader does not know.
    Version,
    /// The bytes ended inside a field.
    Torn,
    /// Bytes were left after the last field.
    Trailing,
    /// A field that is not the length its place requires.
    Field,
    /// A tier outside the defined sizes.
    Tier,
    /// A prompt layout version this crate does not write.
    Layout,
    /// No question set, or more than the bound.
    QuestionSets,
    /// A question set named twice.
    DuplicateQuestionSet,
    /// Bytes that decode but are not the description's one encoding: the
    /// question sets are out of order.
    NotCanonical,
    /// Version 2: a format outside [`ModelFormat::ALL`].
    Format,
    /// Version 2: a tier of the other kind than the format's, a decoder's
    /// tier for an encoder or an encoder's for a decoder.
    FormatTier,
    /// Version 2: adapters for a format that has none, none for a format
    /// that has them, or one adapter file without the other.
    Adapters,
    /// Version 2: no head for a format that requires one.
    Head,
    /// Version 2: a shape of the other kind than the format's, a prompt
    /// layout for an encoder or an encoder's shape file for a decoder.
    Shape,
    /// Version 2: no backbone weights file, or more than
    /// [`MODEL_WEIGHT_SHARDS_MAX`].
    WeightShards,
    /// Version 3: a pre-pass outside [`Prepass::ALL`].
    Prepass,
    /// Version 3: a window profile whose window is no longer than its
    /// longest task and its overlap together, so it leaves the content no
    /// more room than the overlap before a single framing id is placed
    /// ([`TrainedProfile::leaves_room`]).
    Profile,
    /// Version 3: a framing outside [`Framing::ALL`].
    Framing,
    /// Version 3: a decoder's format. A decoder reads its prompt by a
    /// layout, not in windows, so it has no window profile or framing.
    Decoder,
    /// Version 4: a backbone, head or X-Ray tag outside its list
    /// ([`BackboneArch::ALL`], [`HeadArch::ALL`], [`XRayHeadKind::ALL`]).
    Architecture,
    /// Version 4: a format other than [`ModelFormat::EncoderMultiHead`].
    HeadFormat,
    /// Version 4: X-Ray weights without an X-Ray head or an X-Ray head
    /// without its weights, or the `FiLM` X-Ray head without a joint head.
    XRay,
}

impl IdentityError {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            IdentityError::Version => "redeye-model-identity-version",
            IdentityError::Torn => "redeye-model-identity-torn",
            IdentityError::Trailing => "redeye-model-identity-trailing",
            IdentityError::Field => "redeye-model-identity-field",
            IdentityError::Tier => "redeye-model-identity-tier",
            IdentityError::Layout => "redeye-model-identity-layout",
            IdentityError::QuestionSets => "redeye-model-identity-question-sets",
            IdentityError::DuplicateQuestionSet => "redeye-model-identity-duplicate-question-set",
            IdentityError::NotCanonical => "redeye-model-identity-not-canonical",
            IdentityError::Format => "redeye-model-identity-format",
            IdentityError::FormatTier => "redeye-model-identity-format-tier",
            IdentityError::Adapters => "redeye-model-identity-adapters",
            IdentityError::Head => "redeye-model-identity-head",
            IdentityError::Shape => "redeye-model-identity-shape",
            IdentityError::WeightShards => "redeye-model-identity-weight-shards",
            IdentityError::Prepass => "redeye-model-identity-prepass",
            IdentityError::Profile => "redeye-model-identity-profile",
            IdentityError::Framing => "redeye-model-identity-framing",
            IdentityError::Decoder => "redeye-model-identity-decoder",
            IdentityError::Architecture => "redeye-model-identity-architecture",
            IdentityError::HeadFormat => "redeye-model-identity-head-format",
            IdentityError::XRay => "redeye-model-identity-xray",
        }
    }
}

/// The byte a tier is written as.
const fn tier_code(tier: Tier) -> u8 {
    match tier {
        Tier::S => 1,
        Tier::M => 2,
    }
}

/// The tier a byte names, if any.
fn tier_of(code: u8) -> Option<Tier> {
    Tier::ALL.into_iter().find(|tier| tier_code(*tier) == code)
}

/// One field of exactly `N` bytes behind its length.
fn field<const N: usize>(input: &mut In<'_>) -> Result<[u8; N], IdentityError> {
    let bytes = input.bytes(N).map_err(|error| {
        if error == WireError::Bound {
            IdentityError::Field
        } else {
            IdentityError::Torn
        }
    })?;
    bytes.try_into().map_err(|_| IdentityError::Field)
}

/// A validated description of one model: every field that makes it that
/// model, in its one canonical form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelDescription(ModelFields);

impl ModelDescription {
    /// `fields` as a description. The question sets are put in ascending
    /// order, so the same sets give the same bytes however they were listed.
    ///
    /// # Errors
    ///
    /// [`IdentityError::Layout`] for a layout version this crate does not
    /// write, [`IdentityError::QuestionSets`] for no question set or more
    /// than [`MODEL_QUESTION_SETS_MAX`], and
    /// [`IdentityError::DuplicateQuestionSet`] for one named twice.
    pub fn new(mut fields: ModelFields) -> Result<ModelDescription, IdentityError> {
        if fields.layout != LAYOUT_VERSION {
            return Err(IdentityError::Layout);
        }
        let count = fields.question_sets.len();
        if count == 0 || count > MODEL_QUESTION_SETS_MAX {
            return Err(IdentityError::QuestionSets);
        }
        fields.question_sets.sort_unstable();
        fields.question_sets.dedup();
        if fields.question_sets.len() != count {
            return Err(IdentityError::DuplicateQuestionSet);
        }
        Ok(ModelDescription(fields))
    }

    /// The fields, the question sets ascending.
    #[must_use]
    pub const fn fields(&self) -> &ModelFields {
        &self.0
    }

    /// The canonical bytes: the version, then every field behind its length,
    /// in the module's order.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let fields = &self.0;
        let mut out = Out::new();
        out.u8(MODEL_IDENTITY_VERSION)
            .bytes(&[tier_code(fields.tier)])
            .bytes(&fields.backbone.configuration)
            .bytes(&fields.backbone.tokenizer)
            .bytes(&fields.backbone.weights)
            .bytes(&fields.adapters.configuration)
            .bytes(&fields.adapters.weights)
            .bytes(&fields.head)
            .bytes(&[fields.layout])
            .count(fields.question_sets.len());
        for set in &fields.question_sets {
            out.bytes(set);
        }
        out.bytes(&fields.recipe);
        out.into_vec()
    }

    /// Read a description from its canonical bytes.
    ///
    /// # Errors
    ///
    /// Every rule by name: an unknown version, bytes that end inside a field
    /// or run past the last, a field of the wrong length, an unknown tier,
    /// each of [`ModelDescription::new`]'s refusals, and
    /// [`IdentityError::NotCanonical`] for bytes that are not what
    /// [`ModelDescription::encode`] writes for what they say.
    pub fn decode(bytes: &[u8]) -> Result<ModelDescription, IdentityError> {
        let mut input = In::new(bytes);
        if input.u8().map_err(|_| IdentityError::Torn)? != MODEL_IDENTITY_VERSION {
            return Err(IdentityError::Version);
        }
        let [tier] = field::<1>(&mut input)?;
        let tier = tier_of(tier).ok_or(IdentityError::Tier)?;
        let backbone = BackboneFiles {
            configuration: field(&mut input)?,
            tokenizer: field(&mut input)?,
            weights: field(&mut input)?,
        };
        let adapters = AdapterFiles {
            configuration: field(&mut input)?,
            weights: field(&mut input)?,
        };
        let head = field(&mut input)?;
        let [layout] = field::<1>(&mut input)?;
        // The count is judged before it sizes the list; none at all is
        // refused with the fields.
        let count = usize::from(input.u16().map_err(|_| IdentityError::Torn)?);
        if count > MODEL_QUESTION_SETS_MAX {
            return Err(IdentityError::QuestionSets);
        }
        let mut question_sets = Vec::with_capacity(count);
        for _ in 0..count {
            question_sets.push(field(&mut input)?);
        }
        let recipe = field(&mut input)?;
        input.finish().map_err(|_| IdentityError::Trailing)?;
        let description = ModelDescription::new(ModelFields {
            tier,
            backbone,
            adapters,
            head,
            layout,
            question_sets,
            recipe,
        })?;
        if description.encode() != bytes {
            return Err(IdentityError::NotCanonical);
        }
        Ok(description)
    }

    /// The model's identity: the digest of [`ModelDescription::encode`]
    /// under [`DigestTag::ModelIdentity`] (0x63). This is the definition of
    /// a model's identity. A [`ModelIdentity`] that came any other way is a
    /// claim, to be compared with this one.
    #[must_use]
    pub fn identity(&self) -> ModelIdentity {
        ModelIdentity::of_canonical_description(&self.encode())
    }

    /// The model's weights digest, what an annotation record's `weights`
    /// holds for it: the version and the three weight-bearing fields alone,
    /// under [`DigestTag::ModelWeights`] (0x64).
    #[must_use]
    pub fn weights(&self) -> DigestBytes {
        let fields = &self.0;
        let mut out = Out::new();
        out.u8(MODEL_IDENTITY_VERSION)
            .bytes(&fields.backbone.weights)
            .bytes(&fields.adapters.weights)
            .bytes(&fields.head);
        tagged(DigestTag::ModelWeights, out.as_slice())
    }
}

/// What a model reads its input by, as a version 2 description names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModelShape {
    /// A decoder's prompt layout, by its version: what version 1's `layout`
    /// is, and only [`LAYOUT_VERSION`]. Written as one byte.
    Layout(u8),
    /// An encoder's shape file, by its content digest: its window and
    /// overlap, the room it gives a task and a user's content, its pooling
    /// and its heads. Written as thirty-two bytes.
    Encoder(DigestBytes),
}

/// A version 2 description's fields, as its writer gives them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelFieldsV2 {
    /// How the model is built.
    pub format: ModelFormat,
    /// The size: a decoder's for [`ModelFormat::DecoderLoRA`], an
    /// encoder's for the others.
    pub tier: ModelTier,
    /// The configuration the backbone's weights are read under, by its
    /// content digest.
    pub backbone_configuration: DigestBytes,
    /// The tokenizer the model is trained and run with, by its content
    /// digest.
    pub backbone_tokenizer: DigestBytes,
    /// The backbone's weights: one content digest for each file they are
    /// split across, 1 to [`MODEL_WEIGHT_SHARDS_MAX`], in ascending order of
    /// the files' names. Kept in the order given, never sorted: the order is
    /// part of the model.
    pub backbone_weights: Vec<DigestBytes>,
    /// The adapters' files: present for a format that has adapters
    /// ([`ModelFormat::has_adapters`]) and absent for any other.
    pub adapters: Option<AdapterFiles>,
    /// The head's weights, by their content digest: present for a format
    /// that requires one ([`ModelFormat::requires_head`]), and either for
    /// [`ModelFormat::EncoderDynamicOption`].
    pub head: Option<DigestBytes>,
    /// What the model reads its input by: a layout for a decoder, a shape
    /// file for an encoder.
    pub shape: ModelShape,
    /// The question sets the model was trained to answer, each by its
    /// digest, in any order.
    pub question_sets: Vec<DigestBytes>,
    /// The training recipe, by its content digest.
    pub recipe: DigestBytes,
}

/// One field of no bytes or exactly thirty-two behind its length: an
/// absent or a present digest.
fn optional_field(input: &mut In<'_>) -> Result<Option<DigestBytes>, IdentityError> {
    let bytes = input.bytes(32).map_err(|error| {
        if error == WireError::Bound {
            IdentityError::Field
        } else {
            IdentityError::Torn
        }
    })?;
    if bytes.is_empty() {
        return Ok(None);
    }
    bytes.try_into().map(Some).map_err(|_| IdentityError::Field)
}

/// An absent or a present digest behind its length.
fn write_optional(out: &mut Out, digest: Option<&DigestBytes>) {
    match digest {
        Some(digest) => out.bytes(digest),
        None => out.bytes(&[]),
    };
}

/// A validated version 2 description of one model: every field that makes
/// it that model, in its one canonical form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelDescriptionV2(ModelFieldsV2);

impl ModelDescriptionV2 {
    /// `fields` as a version 2 description. The question sets are put in
    /// ascending order, so the same sets give the same bytes however they
    /// were listed; the weights files keep the order they were given in.
    ///
    /// # Errors
    ///
    /// Every rule by name: [`IdentityError::FormatTier`] for a tier of the
    /// other kind than the format's, [`IdentityError::Adapters`] for
    /// adapters the format does not have or none where it has them,
    /// [`IdentityError::Head`] for no head where the format requires one,
    /// [`IdentityError::Shape`] for a shape of the other kind than the
    /// format's, [`IdentityError::Layout`] for a layout version this crate
    /// does not write, [`IdentityError::WeightShards`] for no weights file or
    /// more than [`MODEL_WEIGHT_SHARDS_MAX`], and version 1's refusals of
    /// the question sets.
    pub fn new(mut fields: ModelFieldsV2) -> Result<ModelDescriptionV2, IdentityError> {
        let format = fields.format;
        if format.is_encoder() != fields.tier.is_encoder() {
            return Err(IdentityError::FormatTier);
        }
        if format.has_adapters() != fields.adapters.is_some() {
            return Err(IdentityError::Adapters);
        }
        if format.requires_head() && fields.head.is_none() {
            return Err(IdentityError::Head);
        }
        match (format.is_encoder(), fields.shape) {
            (false, ModelShape::Layout(layout)) => {
                if layout != LAYOUT_VERSION {
                    return Err(IdentityError::Layout);
                }
            }
            (true, ModelShape::Encoder(_)) => {}
            (false, ModelShape::Encoder(_)) | (true, ModelShape::Layout(_)) => {
                return Err(IdentityError::Shape);
            }
        }
        let shards = fields.backbone_weights.len();
        if shards == 0 || shards > MODEL_WEIGHT_SHARDS_MAX {
            return Err(IdentityError::WeightShards);
        }
        let count = fields.question_sets.len();
        if count == 0 || count > MODEL_QUESTION_SETS_MAX {
            return Err(IdentityError::QuestionSets);
        }
        fields.question_sets.sort_unstable();
        fields.question_sets.dedup();
        if fields.question_sets.len() != count {
            return Err(IdentityError::DuplicateQuestionSet);
        }
        Ok(ModelDescriptionV2(fields))
    }

    /// The fields, the question sets ascending.
    #[must_use]
    pub const fn fields(&self) -> &ModelFieldsV2 {
        &self.0
    }

    /// The canonical bytes: the version, then every field behind its length,
    /// in the module's order for version 2.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Out::new();
        out.u8(MODEL_IDENTITY_VERSION_V2);
        write_v2_fields(&mut out, &self.0);
        out.into_vec()
    }

    /// Read a version 2 description from its canonical bytes.
    ///
    /// # Errors
    ///
    /// Every rule by name: a version other than
    /// [`MODEL_IDENTITY_VERSION_V2`], bytes that end inside a field or run
    /// past the last, a field of the wrong length, an unknown format or
    /// tier, a weights count past [`MODEL_WEIGHT_SHARDS_MAX`] (judged before
    /// it sizes anything), one adapter file without the other, each of
    /// [`ModelDescriptionV2::new`]'s refusals, and
    /// [`IdentityError::NotCanonical`] for bytes that are not what
    /// [`ModelDescriptionV2::encode`] writes for what they say.
    pub fn decode(bytes: &[u8]) -> Result<ModelDescriptionV2, IdentityError> {
        let mut input = In::new(bytes);
        if input.u8().map_err(|_| IdentityError::Torn)? != MODEL_IDENTITY_VERSION_V2 {
            return Err(IdentityError::Version);
        }
        let fields = read_v2_fields(&mut input)?;
        input.finish().map_err(|_| IdentityError::Trailing)?;
        let description = ModelDescriptionV2::new(fields)?;
        if description.encode() != bytes {
            return Err(IdentityError::NotCanonical);
        }
        Ok(description)
    }

    /// The model's identity: the digest of [`ModelDescriptionV2::encode`]
    /// under [`DigestTag::ModelIdentity`] (0x63), as version 1's is. Its
    /// first byte keeps it apart from every version 1 description's.
    #[must_use]
    pub fn identity(&self) -> ModelIdentity {
        ModelIdentity::of_canonical_description(&self.encode())
    }

    /// The model's weights digest, what an annotation record's `weights`
    /// holds for it: under [`DigestTag::ModelWeights`] (0x64), the version,
    /// then behind their lengths the format, the backbone's weights files
    /// (their count, then each), the adapter weights and the head, an
    /// absent one as a field of no bytes.
    #[must_use]
    pub fn weights(&self) -> DigestBytes {
        let mut out = Out::new();
        out.u8(MODEL_IDENTITY_VERSION_V2);
        write_v2_weights(&mut out, &self.0);
        tagged(DigestTag::ModelWeights, out.as_slice())
    }
}

/// Version 2's fields after its version byte, in the module's order for
/// version 2: what version 2 writes and version 3 writes first.
fn write_v2_fields(out: &mut Out, fields: &ModelFieldsV2) {
    out.bytes(&[fields.format.byte()])
        .bytes(&[fields.tier.byte()])
        .bytes(&fields.backbone_configuration)
        .bytes(&fields.backbone_tokenizer)
        .count(fields.backbone_weights.len());
    for shard in &fields.backbone_weights {
        out.bytes(shard);
    }
    let adapters = fields.adapters.as_ref();
    write_optional(out, adapters.map(|files| &files.configuration));
    write_optional(out, adapters.map(|files| &files.weights));
    write_optional(out, fields.head.as_ref());
    match &fields.shape {
        ModelShape::Layout(layout) => out.bytes(&[*layout]),
        ModelShape::Encoder(digest) => out.bytes(digest),
    };
    out.count(fields.question_sets.len());
    for set in &fields.question_sets {
        out.bytes(set);
    }
    out.bytes(&fields.recipe);
}

/// Version 2's weight-bearing fields after the version byte: the format,
/// the backbone's weights files (their count, then each), the adapter
/// weights and the head, an absent one as a field of no bytes.
fn write_v2_weights(out: &mut Out, fields: &ModelFieldsV2) {
    out.bytes(&[fields.format.byte()])
        .count(fields.backbone_weights.len());
    for shard in &fields.backbone_weights {
        out.bytes(shard);
    }
    write_optional(out, fields.adapters.as_ref().map(|files| &files.weights));
    write_optional(out, fields.head.as_ref());
}

/// Version 2's fields after its version byte, read in the module's order
/// for version 2 with every rule of its own that a field's bytes alone can
/// break; [`ModelDescriptionV2::new`]'s rules are the caller's to apply.
fn read_v2_fields(input: &mut In<'_>) -> Result<ModelFieldsV2, IdentityError> {
    let [format] = field::<1>(input)?;
    let format = ModelFormat::from_byte(format).ok_or(IdentityError::Format)?;
    let [tier] = field::<1>(input)?;
    let tier = ModelTier::from_byte(tier).ok_or(IdentityError::Tier)?;
    let backbone_configuration = field(input)?;
    let backbone_tokenizer = field(input)?;
    // The count is judged before it sizes the list; none at all is
    // refused with the fields.
    let shards = usize::from(input.u16().map_err(|_| IdentityError::Torn)?);
    if shards > MODEL_WEIGHT_SHARDS_MAX {
        return Err(IdentityError::WeightShards);
    }
    let mut backbone_weights = Vec::with_capacity(shards);
    for _ in 0..shards {
        backbone_weights.push(field(input)?);
    }
    let adapters = match (optional_field(input)?, optional_field(input)?) {
        (Some(configuration), Some(weights)) => Some(AdapterFiles {
            configuration,
            weights,
        }),
        (None, None) => None,
        (Some(_), None) | (None, Some(_)) => return Err(IdentityError::Adapters),
    };
    let head = optional_field(input)?;
    let shape = input.bytes(32).map_err(|error| {
        if error == WireError::Bound {
            IdentityError::Field
        } else {
            IdentityError::Torn
        }
    })?;
    let shape = match shape {
        [layout] => ModelShape::Layout(*layout),
        digest => ModelShape::Encoder(digest.try_into().map_err(|_| IdentityError::Field)?),
    };
    let count = usize::from(input.u16().map_err(|_| IdentityError::Torn)?);
    if count > MODEL_QUESTION_SETS_MAX {
        return Err(IdentityError::QuestionSets);
    }
    let mut question_sets = Vec::with_capacity(count);
    for _ in 0..count {
        question_sets.push(field(input)?);
    }
    let recipe = field(input)?;
    Ok(ModelFieldsV2 {
        format,
        tier,
        backbone_configuration,
        backbone_tokenizer,
        backbone_weights,
        adapters,
        head,
        shape,
        question_sets,
        recipe,
    })
}

pub use redeye_core::prepass::Prepass;

/// How each window a model reads is framed and placed over a call's task
/// and content: a fact of its training, as the window profile is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Framing {
    /// A task line and a content line in every window, and a short last
    /// window; no user line. Each piece is tokenized by itself, with no
    /// special token added, and the id lists are joined (never the texts).
    /// `[CLS]` is the tokenizer's CLS id, or its BOS id where it names no
    /// CLS; `[SEP]` its SEP id, or its EOS id. The head is `[CLS]`, the ids
    /// of `"TASK\n"`, the first [`TrainedProfile::task_max`] ids of the
    /// task, the ids of `"\n"`, `[SEP]` and the ids of `"CONTENT\n"`. With
    /// no task (none given, which is not an empty one), `[CLS] [SEP]` and
    /// the ids of `"CONTENT\n"`; an empty task is a task, its head the task
    /// line and `"\n"` with no ids between. With `room` the window less the
    /// head and one id, a window is the head, the next `room` content ids
    /// and `[SEP]`; the first starts at the content's first id, each next
    /// one `room` less the overlap later, and the last is the one that
    /// reaches the content's end, however short. No content gives one
    /// window, the head and `[SEP]`. A `room` no larger than the overlap is
    /// refused. There is no cap on the number of windows. Each window is run
    /// at its own length, unpadded.
    TaskLineContentLineShortLast = 1,
}

impl Framing {
    /// Every framing, in the order of its byte.
    pub const ALL: [Framing; 1] = [Framing::TaskLineContentLineShortLast];

    /// The byte a description carries.
    #[must_use]
    pub const fn byte(self) -> u8 {
        self as u8
    }

    /// The framing a byte names, if any.
    #[must_use]
    pub fn from_byte(byte: u8) -> Option<Framing> {
        Framing::ALL
            .into_iter()
            .find(|framing| framing.byte() == byte)
    }

    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Framing::TaskLineContentLineShortLast => "task-line-content-line-short-last",
        }
    }
}

/// The window profile a model was trained at: the three numbers
/// `crate::encoder_runner::WindowProfile` holds, in its order and under its
/// names, each as four little-endian bytes. The released 150M encoder's is
/// 2048, 64 and 384.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TrainedProfile {
    /// The positions one window runs the encoder at, framing included.
    pub window: u32,
    /// The content ids neighbouring windows share.
    pub overlap: u32,
    /// The most task ids a window holds.
    pub task_max: u32,
}

impl TrainedProfile {
    /// Whether the window is longer than the longest task and the overlap
    /// together: the least a profile must be before any framing id is
    /// counted. A framing's own ids, which depend on the tokenizer, are the
    /// runner's to count against the rest.
    #[must_use]
    pub fn leaves_room(&self) -> bool {
        u64::from(self.task_max).saturating_add(u64::from(self.overlap)) < u64::from(self.window)
    }
}

/// A version 3 description's fields, as its writer gives them: version 2's,
/// then what the model reads its text by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelFieldsV3 {
    /// Version 2's fields, held to version 2's rules; the format is an
    /// encoder's.
    pub v2: ModelFieldsV2,
    /// The pre-pass the model was trained behind.
    pub prepass: Prepass,
    /// The window profile the model was trained at.
    pub profile: TrainedProfile,
    /// How its windows were framed and placed.
    pub framing: Framing,
}

/// A validated version 3 description of one model: every field that makes
/// it that model, in its one canonical form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelDescriptionV3(ModelFieldsV3);

impl ModelDescriptionV3 {
    /// `fields` as a version 3 description. Version 2's fields are put in
    /// version 2's canonical form.
    ///
    /// # Errors
    ///
    /// Every rule by name: each of [`ModelDescriptionV2::new`]'s refusals,
    /// then [`IdentityError::Decoder`] for a decoder's format and
    /// [`IdentityError::Profile`] for a profile that leaves no room
    /// ([`TrainedProfile::leaves_room`]).
    pub fn new(fields: ModelFieldsV3) -> Result<ModelDescriptionV3, IdentityError> {
        let ModelFieldsV3 {
            v2,
            prepass,
            profile,
            framing,
        } = fields;
        let ModelDescriptionV2(v2) = ModelDescriptionV2::new(v2)?;
        if !v2.format.is_encoder() {
            return Err(IdentityError::Decoder);
        }
        if !profile.leaves_room() {
            return Err(IdentityError::Profile);
        }
        Ok(ModelDescriptionV3(ModelFieldsV3 {
            v2,
            prepass,
            profile,
            framing,
        }))
    }

    /// The fields, version 2's in their canonical form.
    #[must_use]
    pub const fn fields(&self) -> &ModelFieldsV3 {
        &self.0
    }

    /// The canonical bytes: the version, version 2's fields as version 2
    /// writes them, then the pre-pass, the window, the overlap, the longest
    /// task and the framing, each behind its length (the module's
    /// "Version 3").
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Out::new();
        out.u8(MODEL_IDENTITY_VERSION_V3);
        write_v3_fields(&mut out, &self.0);
        out.into_vec()
    }

    /// Read a version 3 description from its canonical bytes.
    ///
    /// # Errors
    ///
    /// Every rule by name: a version other than
    /// [`MODEL_IDENTITY_VERSION_V3`], each of version 2's refusals of its
    /// fields' bytes, a field of the wrong length, an unknown pre-pass or
    /// framing, bytes that end inside a field or run past the last, each of
    /// [`ModelDescriptionV3::new`]'s refusals, and
    /// [`IdentityError::NotCanonical`] for bytes that are not what
    /// [`ModelDescriptionV3::encode`] writes for what they say.
    pub fn decode(bytes: &[u8]) -> Result<ModelDescriptionV3, IdentityError> {
        let mut input = In::new(bytes);
        if input.u8().map_err(|_| IdentityError::Torn)? != MODEL_IDENTITY_VERSION_V3 {
            return Err(IdentityError::Version);
        }
        let fields = read_v3_fields(&mut input)?;
        input.finish().map_err(|_| IdentityError::Trailing)?;
        let description = ModelDescriptionV3::new(fields)?;
        if description.encode() != bytes {
            return Err(IdentityError::NotCanonical);
        }
        Ok(description)
    }

    /// The model's identity: the digest of [`ModelDescriptionV3::encode`]
    /// under [`DigestTag::ModelIdentity`] (0x63), as the other versions'
    /// are. Its first byte keeps it apart from theirs, and every field of
    /// version 3, the pre-pass, the profile and the framing among them, is
    /// in the bytes it is taken over.
    #[must_use]
    pub fn identity(&self) -> ModelIdentity {
        ModelIdentity::of_canonical_description(&self.encode())
    }

    /// The model's weights digest: under [`DigestTag::ModelWeights`]
    /// (0x64), the version, then version 2's weight-bearing fields as
    /// version 2 writes them. The pre-pass, the profile and the framing
    /// bear no weights: they move the identity and not the weights.
    #[must_use]
    pub fn weights(&self) -> DigestBytes {
        let mut out = Out::new();
        out.u8(MODEL_IDENTITY_VERSION_V3);
        write_v2_weights(&mut out, &self.0.v2);
        tagged(DigestTag::ModelWeights, out.as_slice())
    }
}

/// Version 3's fields after its version byte: version 2's, then the
/// pre-pass, the window, the overlap, the longest task and the framing.
fn write_v3_fields(out: &mut Out, fields: &ModelFieldsV3) {
    write_v2_fields(out, &fields.v2);
    out.bytes(&[fields.prepass.byte()])
        .bytes(&fields.profile.window.to_le_bytes())
        .bytes(&fields.profile.overlap.to_le_bytes())
        .bytes(&fields.profile.task_max.to_le_bytes())
        .bytes(&[fields.framing.byte()]);
}

/// Version 3's fields after its version byte, each byte's value named.
fn read_v3_fields(input: &mut In<'_>) -> Result<ModelFieldsV3, IdentityError> {
    let v2 = read_v2_fields(input)?;
    let [prepass] = field::<1>(input)?;
    let prepass = Prepass::from_byte(prepass).ok_or(IdentityError::Prepass)?;
    let profile = TrainedProfile {
        window: u32::from_le_bytes(field(input)?),
        overlap: u32::from_le_bytes(field(input)?),
        task_max: u32::from_le_bytes(field(input)?),
    };
    let [framing] = field::<1>(input)?;
    let framing = Framing::from_byte(framing).ok_or(IdentityError::Framing)?;
    Ok(ModelFieldsV3 {
        v2,
        prepass,
        profile,
        framing,
    })
}

/// A version 4 description's fields, as its writer gives them: version
/// 3's, then how its parts compute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelFieldsV4 {
    /// Version 3's fields, held to version 3's rules; the format is
    /// [`ModelFormat::EncoderMultiHead`].
    pub v3: ModelFieldsV3,
    /// The backbone's architecture.
    pub backbone: BackboneArch,
    /// The head's architecture.
    pub head: HeadArch,
    /// The per-token X-Ray head, if any.
    pub xray: XRayHeadKind,
    /// The X-Ray head's file, by its content digest: present exactly when
    /// `xray` is not [`XRayHeadKind::None`].
    pub xray_weights: Option<DigestBytes>,
}

/// A validated version 4 description of one model: every field that makes
/// it that model, in its one canonical form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelDescriptionV4(ModelFieldsV4);

impl ModelDescriptionV4 {
    /// `fields` as a version 4 description. Version 3's fields are put in
    /// version 3's canonical form.
    ///
    /// # Errors
    ///
    /// Every rule by name: each of [`ModelDescriptionV3::new`]'s refusals,
    /// then [`IdentityError::HeadFormat`] for a format other than
    /// [`ModelFormat::EncoderMultiHead`], and [`IdentityError::XRay`] for
    /// X-Ray weights given exactly when there is no X-Ray head, or the
    /// `FiLM` X-Ray head beside a head that is not a joint head.
    pub fn new(fields: ModelFieldsV4) -> Result<ModelDescriptionV4, IdentityError> {
        let ModelFieldsV4 {
            v3,
            backbone,
            head,
            xray,
            xray_weights,
        } = fields;
        let ModelDescriptionV3(v3) = ModelDescriptionV3::new(v3)?;
        if v3.v2.format != ModelFormat::EncoderMultiHead {
            return Err(IdentityError::HeadFormat);
        }
        if (xray == XRayHeadKind::None) != xray_weights.is_none() {
            return Err(IdentityError::XRay);
        }
        if xray == XRayHeadKind::FiLMHybridStage3 && !head.is_joint() {
            return Err(IdentityError::XRay);
        }
        Ok(ModelDescriptionV4(ModelFieldsV4 {
            v3,
            backbone,
            head,
            xray,
            xray_weights,
        }))
    }

    /// The fields, version 3's in their canonical form.
    #[must_use]
    pub const fn fields(&self) -> &ModelFieldsV4 {
        &self.0
    }

    /// The canonical bytes: the version, version 3's fields as version 3
    /// writes them, then the backbone, the head, the X-Ray head and its
    /// weights, each behind its length (the module's "Version 4").
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let fields = &self.0;
        let mut out = Out::new();
        out.u8(MODEL_IDENTITY_VERSION_V4);
        write_v3_fields(&mut out, &fields.v3);
        out.bytes(&[fields.backbone.byte()])
            .bytes(&[fields.head.byte()])
            .bytes(&[fields.xray.byte()]);
        write_optional(&mut out, fields.xray_weights.as_ref());
        out.into_vec()
    }

    /// Read a version 4 description from its canonical bytes.
    ///
    /// # Errors
    ///
    /// Every rule by name: a version other than
    /// [`MODEL_IDENTITY_VERSION_V4`], each of version 3's refusals of its
    /// fields' bytes, a field of the wrong length,
    /// [`IdentityError::Architecture`] for an unknown tag, bytes that end
    /// inside a field or run past the last, each of
    /// [`ModelDescriptionV4::new`]'s refusals, and
    /// [`IdentityError::NotCanonical`] for bytes that are not what
    /// [`ModelDescriptionV4::encode`] writes for what they say.
    pub fn decode(bytes: &[u8]) -> Result<ModelDescriptionV4, IdentityError> {
        let mut input = In::new(bytes);
        if input.u8().map_err(|_| IdentityError::Torn)? != MODEL_IDENTITY_VERSION_V4 {
            return Err(IdentityError::Version);
        }
        let v3 = read_v3_fields(&mut input)?;
        let [backbone] = field::<1>(&mut input)?;
        let backbone = BackboneArch::from_byte(backbone).ok_or(IdentityError::Architecture)?;
        let [head] = field::<1>(&mut input)?;
        let head = HeadArch::from_byte(head).ok_or(IdentityError::Architecture)?;
        let [xray] = field::<1>(&mut input)?;
        let xray = XRayHeadKind::from_byte(xray).ok_or(IdentityError::Architecture)?;
        let xray_weights = optional_field(&mut input)?;
        input.finish().map_err(|_| IdentityError::Trailing)?;
        let description = ModelDescriptionV4::new(ModelFieldsV4 {
            v3,
            backbone,
            head,
            xray,
            xray_weights,
        })?;
        if description.encode() != bytes {
            return Err(IdentityError::NotCanonical);
        }
        Ok(description)
    }

    /// The model's identity: the digest of [`ModelDescriptionV4::encode`]
    /// under [`DigestTag::ModelIdentity`] (0x63), as the other versions'
    /// are. Its first byte keeps it apart from theirs.
    #[must_use]
    pub fn identity(&self) -> ModelIdentity {
        ModelIdentity::of_canonical_description(&self.encode())
    }

    /// The model's weights digest: under [`DigestTag::ModelWeights`]
    /// (0x64), the version, then version 2's weight-bearing fields as
    /// version 2 writes them, then the X-Ray weights field. The tags bear
    /// no weights: they move the identity and not the weights.
    #[must_use]
    pub fn weights(&self) -> DigestBytes {
        let mut out = Out::new();
        out.u8(MODEL_IDENTITY_VERSION_V4);
        write_v2_weights(&mut out, &self.0.v3.v2);
        write_optional(&mut out, self.0.xray_weights.as_ref());
        tagged(DigestTag::ModelWeights, out.as_slice())
    }
}

/// A model's description of any version, as a card holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Description {
    /// Version 1: a decoder with adapters, one file for each part.
    V1(ModelDescription),
    /// Version 2: a decoder with adapters or an encoder trained whole, the
    /// backbone's weights in one file or several.
    V2(ModelDescriptionV2),
    /// Version 3: an encoder, version 2's fields, then the pre-pass, the
    /// window profile and the framing it was trained with.
    V3(ModelDescriptionV3),
    /// Version 4: version 3's fields, then the backbone's, the head's and
    /// the X-Ray head's architectures and the X-Ray head's weights.
    V4(ModelDescriptionV4),
}

impl Description {
    /// Read a description of either version, by its first byte.
    ///
    /// # Errors
    ///
    /// [`IdentityError::Torn`] for no bytes, [`IdentityError::Version`] for
    /// a first byte that is no version, and that version's own refusals.
    pub fn decode(bytes: &[u8]) -> Result<Description, IdentityError> {
        match bytes.first() {
            None => Err(IdentityError::Torn),
            Some(&MODEL_IDENTITY_VERSION) => ModelDescription::decode(bytes).map(Description::V1),
            Some(&MODEL_IDENTITY_VERSION_V2) => {
                ModelDescriptionV2::decode(bytes).map(Description::V2)
            }
            Some(&MODEL_IDENTITY_VERSION_V3) => {
                ModelDescriptionV3::decode(bytes).map(Description::V3)
            }
            Some(&MODEL_IDENTITY_VERSION_V4) => {
                ModelDescriptionV4::decode(bytes).map(Description::V4)
            }
            Some(_) => Err(IdentityError::Version),
        }
    }

    /// The description's version: its first byte.
    #[must_use]
    pub const fn version(&self) -> u8 {
        match self {
            Description::V1(_) => MODEL_IDENTITY_VERSION,
            Description::V2(_) => MODEL_IDENTITY_VERSION_V2,
            Description::V3(_) => MODEL_IDENTITY_VERSION_V3,
            Description::V4(_) => MODEL_IDENTITY_VERSION_V4,
        }
    }

    /// The canonical bytes of the version it is.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        match self {
            Description::V1(description) => description.encode(),
            Description::V2(description) => description.encode(),
            Description::V3(description) => description.encode(),
            Description::V4(description) => description.encode(),
        }
    }

    /// The model's identity, by the definition of the version it is.
    #[must_use]
    pub fn identity(&self) -> ModelIdentity {
        match self {
            Description::V1(description) => description.identity(),
            Description::V2(description) => description.identity(),
            Description::V3(description) => description.identity(),
            Description::V4(description) => description.identity(),
        }
    }

    /// The model's weights digest, by the definition of the version it is.
    #[must_use]
    pub fn weights(&self) -> DigestBytes {
        match self {
            Description::V1(description) => description.weights(),
            Description::V2(description) => description.weights(),
            Description::V3(description) => description.weights(),
            Description::V4(description) => description.weights(),
        }
    }

    /// The question sets the model was trained to answer, ascending.
    #[must_use]
    pub fn question_sets(&self) -> &[DigestBytes] {
        match self {
            Description::V1(description) => &description.fields().question_sets,
            Description::V2(description) => &description.fields().question_sets,
            Description::V3(description) => &description.fields().v2.question_sets,
            Description::V4(description) => &description.fields().v3.v2.question_sets,
        }
    }

    /// Version 2's fields, of a version 2 description or of the version 3
    /// or 4 description that holds them; none for version 1.
    #[must_use]
    pub const fn v2_fields(&self) -> Option<&ModelFieldsV2> {
        match self {
            Description::V1(_) => None,
            Description::V2(description) => Some(description.fields()),
            Description::V3(description) => Some(&description.fields().v2),
            Description::V4(description) => Some(&description.fields().v3.v2),
        }
    }

    /// Version 3's fields, of a version 3 description or of the version 4
    /// description that holds them; none for versions 1 and 2.
    #[must_use]
    pub const fn v3_fields(&self) -> Option<&ModelFieldsV3> {
        match self {
            Description::V1(_) | Description::V2(_) => None,
            Description::V3(description) => Some(description.fields()),
            Description::V4(description) => Some(&description.fields().v3),
        }
    }
}

impl From<ModelDescription> for Description {
    fn from(description: ModelDescription) -> Description {
        Description::V1(description)
    }
}

impl From<ModelDescriptionV2> for Description {
    fn from(description: ModelDescriptionV2) -> Description {
        Description::V2(description)
    }
}

impl From<ModelDescriptionV3> for Description {
    fn from(description: ModelDescriptionV3) -> Description {
        Description::V3(description)
    }
}

impl From<ModelDescriptionV4> for Description {
    fn from(description: ModelDescriptionV4) -> Description {
        Description::V4(description)
    }
}

/// A description of either version is a version 1 description exactly when
/// it holds that one.
impl PartialEq<ModelDescription> for Description {
    fn eq(&self, other: &ModelDescription) -> bool {
        matches!(self, Description::V1(description) if description == other)
    }
}

/// A description of either version is a version 2 description exactly when
/// it holds that one.
impl PartialEq<ModelDescriptionV2> for Description {
    fn eq(&self, other: &ModelDescriptionV2) -> bool {
        matches!(self, Description::V2(description) if description == other)
    }
}

/// A description of any version is a version 3 description exactly when it
/// holds that one.
impl PartialEq<ModelDescriptionV3> for Description {
    fn eq(&self, other: &ModelDescriptionV3) -> bool {
        matches!(self, Description::V3(description) if description == other)
    }
}

/// A description of any version is a version 4 description exactly when it
/// holds that one.
impl PartialEq<ModelDescriptionV4> for Description {
    fn eq(&self, other: &ModelDescriptionV4) -> bool {
        matches!(self, Description::V4(description) if description == other)
    }
}
