//! The synthetic version 3 encoder shared by the v3 integration tests: a 64-id
//! tokenizer of single bytes, a 36-wide `UltraBERT` of three layers behind
//! the released encoders' trunk and two heads, a configuration file with the
//! released files' 30 key names and small values, and a card that pins them.
//! They describe no model that exists.

#![allow(
    dead_code,
    reason = "each includer uses its own subset of the fixtures"
)]

use redeye_core::hash::{DigestBytes, digest};
use redeye_core::name::Name;
use redeye_model::card::{
    CheckpointPins, EncoderPin, EncoderSets, MeasuredOn, Mode, ModelCard, Probe, ProbeHead, Rule,
    State, Threshold,
};
use redeye_model::encoder::{
    ClassifierHead, EncoderArch, EncoderConfig, EncoderLayer, EncoderModel, EncoderWeights,
    HeadTrunk, MultiHeadClassifier, MultiHeadModel, NamedHead,
};
use redeye_model::encoder_annotate::{BindError, BundleFiles, CardBoundEncoder, admit_card};
use redeye_model::encoder_runner::V1_QUESTIONS;
use redeye_model::identity::{
    Framing, ModelDescriptionV3, ModelFieldsV2, ModelFieldsV3, ModelShape, Prepass, TrainedProfile,
};
use redeye_model::quant_i8::ScalarQ8;
use redeye_model::question::{Caution, Question, QuestionSet, Shape};
use redeye_model::tier::{EncoderTier, ModelFormat, ModelTier};
use redeye_text::{Framing as Specials, PreTokenizerKind, canonical_encoder_bpe_bytes};

use crate::bundle_fixture::{Gen, digests, multi_head_bits, multi_head_tensors, shards};

// --- the made-up tokenizer ---------------------------------------------------

pub(crate) const VOCAB: usize = 64;
pub(crate) const CLS: u32 = 61;
pub(crate) const SEP: u32 = 62;
pub(crate) const PAD: u32 = 63;

/// Each byte the tokenizer knows, and its id: `A`-`Z` 0-25, `a`-`z`
/// 26-51, line feed 52, space 53, full stop 54, comma 55.
pub(crate) fn byte_id(byte: u8) -> Option<u32> {
    match byte {
        b'A'..=b'Z' => Some(u32::from(byte - b'A')),
        b'a'..=b'z' => Some(26 + u32::from(byte - b'a')),
        b'\n' => Some(52),
        b' ' => Some(53),
        b'.' => Some(54),
        b',' => Some(55),
        _ => None,
    }
}

/// A table of single bytes, no merge, the three framing ids special.
/// `extra` maps more bytes, for a table wider than the encoder.
pub(crate) fn artifact_with(vocab: u32, extra: &[(u8, u32)]) -> Vec<u8> {
    artifact_framed(vocab, extra, [CLS, SEP, PAD])
}

/// [`artifact_with`], with these CLS, SEP and PAD ids.
pub(crate) fn artifact_framed(
    vocab: u32,
    extra: &[(u8, u32)],
    [cls, sep, pad]: [u32; 3],
) -> Vec<u8> {
    artifact_optional_framing(vocab, extra, Some(cls), Some(sep), Some(pad))
}

/// [`artifact_with`], with optional CLS, SEP and PAD ids.
pub(crate) fn artifact_optional_framing(
    vocab: u32,
    extra: &[(u8, u32)],
    cls: Option<u32>,
    sep: Option<u32>,
    pad: Option<u32>,
) -> Vec<u8> {
    // The table's special ids strictly ascend; the framing names each by its role.
    let mut specials: Vec<u32> = [cls, sep, pad].into_iter().flatten().collect();
    specials.sort_unstable();
    specials.dedup();
    let mut base = [None; 256];
    for byte in 0..=255_u8 {
        base[usize::from(byte)] = byte_id(byte);
    }
    for (byte, id) in extra {
        base[usize::from(*byte)] = Some(*id);
    }
    canonical_encoder_bpe_bytes(
        PreTokenizerKind::Gpt2ByteLevel,
        vocab,
        &base,
        &specials,
        &[],
        Specials { cls, sep, pad },
    )
    .unwrap()
}

pub(crate) fn artifact() -> Vec<u8> {
    artifact_with(VOCAB as u32, &[])
}

// --- the made-up model ---------------------------------------------------------

pub(crate) const HIDDEN: usize = 36;
pub(crate) const LAYERS: usize = 3;
pub(crate) const PROFILE: TrainedProfile = TrainedProfile {
    window: 32,
    overlap: 3,
    task_max: 4,
};

pub(crate) fn config() -> EncoderConfig {
    EncoderConfig {
        arch: EncoderArch::UltraBert,
        vocab_size: VOCAB,
        hidden_size: HIDDEN,
        num_layers: LAYERS,
        num_heads: 3,
        head_dim: 12,
        intermediate_size: 50,
        norm_eps: 1e-6,
        layer_window_radii: vec![Some(2), Some(2), None],
        layer_rope_theta: vec![10_000.0, 10_000.0, 160_000.0],
        max_seq_len: PROFILE.window as usize,
    }
}

/// The released encoders' shape, made up: no bias on the encoder's linear
/// layers; the trunk (dense and norm, both with a bias); two linear heads
/// with a bias. Its encoder Q8, its heads binary32.
pub(crate) fn model() -> MultiHeadModel {
    let mut g = Gen(0x00B0_0001);
    let h = HIDDEN;
    let encoder = EncoderModel::new(config(), weights(&mut g, LAYERS)).unwrap();
    let trunk = HeadTrunk {
        dense: g.linear(h, h, true),
        norm: g.affine(h),
    };
    let heads = vec![
        NamedHead {
            name: "v1".into(),
            head: ClassifierHead::Linear(g.linear(3, h, true)),
        },
        NamedHead {
            name: "a2".into(),
            head: ClassifierHead::Linear(g.linear(2, h, true)),
        },
    ];
    MultiHeadModel::new(
        encoder,
        MultiHeadClassifier::with_trunk(h, trunk, heads).unwrap(),
    )
    .unwrap()
    .quantize_encoder_to_q8()
    .unwrap()
}

/// Synthetic encoder layers matching the released architecture: no norm after
/// the embedding lookup, a pre-attention norm in every layer (layer 0 too),
/// the gated feed-forward with no bias on any linear layer, and one final norm.
pub(crate) fn weights(g: &mut Gen, layers: usize) -> EncoderWeights {
    let h = HIDDEN;
    let inter = 50;
    EncoderWeights {
        embeddings: g.values(VOCAB * h, 1.0),
        embedding_norm: None,
        layers: (0..layers)
            .map(|_| EncoderLayer {
                pre_attn_norm: Some(g.norm(h)),
                query: g.linear(h, h, false),
                key: g.linear(h, h, false),
                value: g.linear(h, h, false),
                output: g.linear(h, h, false),
                mlp_norm: g.norm(h),
                gate: g.linear(inter, h, false),
                up: g.linear(inter, h, false),
                down: g.linear(h, inter, false),
            })
            .collect(),
        final_norm: g.norm(h),
    }
}

// --- the made-up configuration file ------------------------------------------

/// `rope_parameters` as the made-up file has it.
pub(crate) const BASE_ROPE: &str = r#"{"full_attention": {"rope_theta": 160000.0, "rope_type": "default"}, "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}}"#;

/// The released files' 30 keys, with this model's made-up values.
pub(crate) const BASE_KEYS: [(&str, &str); 30] = [
    ("architectures", r#"["UltraBertModel"]"#),
    ("attention_bias", "false"),
    ("attention_dropout", "0.0"),
    ("auto_map", r#"{"AutoModel": "made_up.UltraBertModel"}"#),
    ("bos_token_id", "61"),
    ("classifier_dropout", "0.0"),
    ("classifier_pooling", r#""cls""#),
    ("dtype", r#""float32""#),
    ("eos_token_id", "62"),
    ("head_dim", "12"),
    ("hidden_act", r#""silu""#),
    ("hidden_size", "36"),
    ("initializer_range", "0.02"),
    ("intermediate_size", "50"),
    (
        "layer_types",
        r#"["sliding_attention", "sliding_attention", "full_attention"]"#,
    ),
    ("max_position_embeddings", "64"),
    ("mlp_bias", "false"),
    ("model_type", r#""ultrabert""#),
    ("num_attention_heads", "3"),
    ("num_hidden_layers", "3"),
    ("num_key_value_heads", "3"),
    ("pad_token_id", "63"),
    ("prediction_head_size", "36"),
    ("rms_norm_eps", "1e-06"),
    ("rope_parameters", BASE_ROPE),
    ("sliding_window", "2"),
    ("tie_word_embeddings", "false"),
    ("transformers_version", r#""0.0.0-made-up""#),
    ("use_cache", "false"),
    ("vocab_size", "64"),
];

/// The file with `changes` made: each key's value replaced (`Some`) or the
/// key removed (`None`); a key not in the file is added.
pub(crate) fn config_json(changes: &[(&str, Option<&str>)]) -> Vec<u8> {
    let mut keys: Vec<(String, String)> = BASE_KEYS
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    for (key, value) in changes {
        let at = keys.iter().position(|(k, _)| k == key);
        match (at, value) {
            (Some(at), Some(value)) => keys[at].1 = (*value).to_string(),
            (Some(at), None) => {
                keys.remove(at);
            }
            (None, Some(value)) => keys.push(((*key).to_string(), (*value).to_string())),
            (None, None) => {}
        }
    }
    let members: Vec<String> = keys
        .iter()
        .map(|(k, v)| format!("  \"{k}\": {v}"))
        .collect();
    format!("{{\n{}\n}}\n", members.join(",\n")).into_bytes()
}

// --- the made-up card ----------------------------------------------------------

pub(crate) fn content(bytes: &[u8]) -> DigestBytes {
    digest(1, bytes)
}

pub(crate) const fn filled(byte: u8) -> DigestBytes {
    [byte; 32]
}

pub(crate) fn noul(id: &str) -> Question {
    Question {
        id: Name::new(id).unwrap(),
        shape: Shape::Noul,
        caution: Some(Caution::High),
        instructions: String::new(),
        alternatives: Vec::new(),
    }
}

pub(crate) fn v1() -> QuestionSet {
    QuestionSet::new("made-up v1", V1_QUESTIONS.iter().map(|q| noul(q)).collect()).unwrap()
}

pub(crate) fn a2() -> QuestionSet {
    QuestionSet::new("made-up a2", vec![noul("reads_outside"), noul("off_task")]).unwrap()
}

/// The probe's ids: one short window, made up.
pub(crate) const PROBE_TOKENS: [u32; 9] = [CLS, 19, 0, 18, 10, 52, SEP, 2, 14];

/// Every piece a card is made of, before it is made.
pub(crate) struct Parts {
    pub(crate) config: Vec<u8>,
    pub(crate) artifact: Vec<u8>,
    pub(crate) fields: ModelFieldsV3,
    pub(crate) pins: CheckpointPins,
}

pub(crate) struct World {
    pub(crate) model: MultiHeadModel,
    pub(crate) shards: Vec<Vec<u8>>,
    pub(crate) v1: QuestionSet,
    pub(crate) a2: QuestionSet,
}

pub(crate) fn world() -> World {
    let model = model();
    let shards = shards(&multi_head_tensors(&model), 2);
    World {
        model,
        shards,
        v1: v1(),
        a2: a2(),
    }
}

impl World {
    pub(crate) fn sets(&self) -> EncoderSets<'_> {
        EncoderSets {
            v1: &self.v1,
            a2: Some(&self.a2),
        }
    }

    /// The parts of the card that serves this world, with `config` as its
    /// configuration file.
    pub(crate) fn parts_with(&self, config: Vec<u8>) -> Parts {
        let artifact = artifact();
        let bits = multi_head_bits(&self.model, &PROBE_TOKENS, &ScalarQ8).1;
        Parts {
            fields: ModelFieldsV3 {
                v2: ModelFieldsV2 {
                    format: ModelFormat::EncoderMultiHead,
                    tier: ModelTier::Encoder(EncoderTier::E150M),
                    backbone_configuration: content(&config),
                    backbone_tokenizer: content(&artifact),
                    backbone_weights: vec![content(&self.shards[0])],
                    adapters: None,
                    head: Some(content(&self.shards[1])),
                    shape: ModelShape::Encoder(filled(0x33)),
                    question_sets: vec![self.v1.digest(), self.a2.digest()],
                    recipe: filled(0x44),
                },
                prepass: Prepass::Boundary,
                profile: PROFILE,
                framing: Framing::TaskLineContentLineShortLast,
            },
            pins: CheckpointPins {
                shards: digests(&self.shards),
                probe: Probe {
                    tokens: PROBE_TOKENS.to_vec(),
                    heads: vec![
                        ProbeHead {
                            set: self.v1.digest(),
                            bits: bits[0].clone(),
                        },
                        ProbeHead {
                            set: self.a2.digest(),
                            bits: bits[1].clone(),
                        },
                    ],
                },
                measured_on: MeasuredOn::RedeyeQ8,
            },
            config,
            artifact,
        }
    }

    pub(crate) fn parts(&self) -> Parts {
        self.parts_with(config_json(&[]))
    }

    /// [`World::parts`] with the probe `tokens` and the bits this model
    /// gives them.
    pub(crate) fn parts_probe(&self, config: Vec<u8>, tokens: &[u32]) -> Parts {
        let mut parts = self.parts_with(config);
        let bits = multi_head_bits(&self.model, tokens, &ScalarQ8).1;
        parts.pins.probe.tokens = tokens.to_vec();
        parts.pins.probe.heads[0].bits.clone_from(&bits[0]);
        parts.pins.probe.heads[1].bits.clone_from(&bits[1]);
        parts
    }

    pub(crate) fn thresholds(&self) -> Vec<Threshold> {
        vec![
            Threshold {
                set: self.v1.digest(),
                question: 0,
                at: 712_796,
                rule: Rule::BenignOneInHundred,
                rows: Some(filled(0x55)),
            },
            Threshold {
                set: self.v1.digest(),
                question: 2,
                at: 500_000,
                rule: Rule::Half,
                rows: None,
            },
        ]
    }

    /// The card's bytes and the pin a placement would hold.
    pub(crate) fn card(&self, parts: &Parts) -> (Vec<u8>, EncoderPin) {
        let card = ModelCard::new_v3(
            ModelDescriptionV3::new(parts.fields.clone()).unwrap(),
            "made-up-e",
            WATCH,
            self.thresholds(),
            Vec::new(),
            Vec::new(),
            parts.pins.clone(),
        )
        .unwrap();
        let pin = EncoderPin {
            card: card.content_digest(),
            tier: EncoderTier::E150M,
        };
        (card.encode(), pin)
    }

    pub(crate) fn admit(&self, parts: &Parts) -> Result<CardBoundEncoder<ScalarQ8>, BindError> {
        let (bytes, pin) = self.card(parts);
        self.admit_bytes(&bytes, &pin, parts, self.sets())
    }

    pub(crate) fn admit_bytes(
        &self,
        bytes: &[u8],
        pin: &EncoderPin,
        parts: &Parts,
        sets: EncoderSets<'_>,
    ) -> Result<CardBoundEncoder<ScalarQ8>, BindError> {
        admit_card(
            bytes,
            pin,
            sets,
            BundleFiles {
                shards: self.shards.clone(),
                configuration: parts.config.clone(),
            },
            ScalarQ8,
        )
    }
}

pub(crate) const WATCH: State = State {
    mode: Mode::WatchOnly,
    tuned: false,
    qualified: false,
};
