//! A version 4 kit made from the vendored micro fixtures: the
//! `RedeyeBaseV1` micro backbone, the joint field head (alone, or with the
//! dynamic option head in one file), the `FiLM` X-Ray head, a
//! `redeye_base_v1` configuration file, a tokenizer of single bytes, and a
//! card that pins them. It describes no model that exists.
#![allow(dead_code, reason = "each includer uses its own subset")]

use redeye_core::hash::{DigestBytes, digest};
use redeye_core::name::Name;
use redeye_model::card::{
    Calibration, CardV4Parts, CheckpointPins, EncoderPin, EncoderSets, MeasuredOn, Mode, ModelCard,
    OperatingCuts, Probe, ProbeHead, QuestionPoint, State, XRayProbe,
};
use redeye_model::encoder::{EncoderModel, WeightLoadMode};
use redeye_model::encoder_annotate::BundleFiles;
use redeye_model::encoder_bundle::{EncoderLayout, load_redeye_base, shard_digest};
use redeye_model::encoder_config::read_redeye_base_configuration;
use redeye_model::encoder_joint::{JointBindError, JointBoundEncoder, admit_joint_card};
use redeye_model::encoder_runner::V1_QUESTIONS;
use redeye_model::identity::{
    Framing, ModelDescriptionV4, ModelFieldsV2, ModelFieldsV3, ModelFieldsV4, ModelShape, Prepass,
    TrainedProfile,
};
use redeye_model::joint_head::{CANONICAL_FIELDS, JOINT_HEADS, JointFieldHead, V1_FIELDS};
use redeye_model::quant_i8::ScalarQ8;
use redeye_model::question::{Caution, Question, QuestionSet, Shape};
use redeye_model::safetensors::{ShardSet, TensorSpec, encode_safetensors};
use redeye_model::tier::{
    BackboneArch, EncoderTier, HeadArch, ModelFormat, ModelTier, XRayHeadKind,
};
use redeye_model::xray::FiLMHybridStage3XRayHead;
use redeye_text::{Framing as Specials, PreTokenizerKind, canonical_encoder_bpe_bytes};

use crate::b1_support::{read, vendored_dir};

/// The micro backbone's vocabulary.
pub(crate) const VOCAB: u32 = 128;
pub(crate) const CLS: u32 = 61;
pub(crate) const SEP: u32 = 62;
pub(crate) const PAD: u32 = 63;

/// The window profile the made-up card says the model was trained at.
pub(crate) const PROFILE: TrainedProfile = TrainedProfile {
    window: 32,
    overlap: 2,
    task_max: 4,
};

/// The golden probe: one full window (`probe_floor(32, 64) == 32`).
pub(crate) const PROBE_TOKENS: [u32; 32] = [
    CLS, 19, 0, 18, 10, 52, SEP, 2, 14, 40, 99, 7, 11, 23, 31, 45, 5, 8, 13, 21, 34, 55, 1, 3, 4,
    6, 9, 12, 15, 16, 17, SEP,
];

/// The X-Ray probe's positions.
pub(crate) const XRAY_POSITIONS: [u32; 3] = [0, 4, 11];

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
pub(crate) fn artifact() -> Vec<u8> {
    let mut base = [None; 256];
    for byte in 0..=255_u8 {
        base[usize::from(byte)] = byte_id(byte);
    }
    canonical_encoder_bpe_bytes(
        PreTokenizerKind::Gpt2ByteLevel,
        VOCAB,
        &base,
        &[CLS, SEP, PAD],
        &[],
        Specials {
            cls: Some(CLS),
            sep: Some(SEP),
            pad: Some(PAD),
        },
    )
    .unwrap()
}

/// The micro backbone's configuration file, `changes` made: each key's
/// value replaced (`Some`) or the key removed (`None`); a key not in the
/// file is added.
pub(crate) fn config_json(changes: &[(&str, Option<&str>)]) -> Vec<u8> {
    let mut keys: Vec<(String, String)> = [
        ("architectures", r#"["RedeyeBaseEncoder"]"#),
        ("attention_bias", "false"),
        ("dtype", r#""float32""#),
        ("global_attn_every", "4"),
        ("head_dim", "16"),
        ("hidden_act", r#""gelu""#),
        ("hidden_size", "64"),
        ("intermediate_size", "128"),
        ("layer_norm_eps", "1e-05"),
        ("local_window", "128"),
        ("max_position_embeddings", "64"),
        ("mlp_bias", "false"),
        ("model_type", r#""redeye_base_v1""#),
        ("norm_type", r#""layer_norm""#),
        ("num_attention_heads", "4"),
        ("num_hidden_layers", "2"),
        ("qk_norm", "true"),
        ("rope_theta_global", "160000.0"),
        ("rope_theta_local", "10000.0"),
        ("vocab_size", "128"),
    ]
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
    QuestionSet::new(
        "made-up a2",
        CANONICAL_FIELDS[V1_FIELDS..]
            .iter()
            .map(|q| noul(q))
            .collect(),
    )
    .unwrap()
}

/// One file holding every tensor of `files`, by name.
pub(crate) fn merged(files: &[&[u8]]) -> Vec<u8> {
    let sets: Vec<ShardSet<'_>> = files.iter().map(|f| ShardSet::single(f).unwrap()).collect();
    let mut views = Vec::new();
    for set in &sets {
        for name in set.names() {
            views.push((name.to_string(), set.tensor(name).unwrap()));
        }
    }
    views.sort_by(|a, b| a.0.cmp(&b.0));
    let specs: Vec<TensorSpec<'_>> = views
        .iter()
        .map(|(name, view)| TensorSpec {
            name,
            dtype: view.dtype(),
            shape: view.shape(),
            bytes: view.bytes(),
        })
        .collect();
    encode_safetensors(&specs).unwrap()
}

pub(crate) const fn filled(byte: u8) -> DigestBytes {
    [byte; 32]
}

/// Every piece a version 4 card is made of, before it is made, and the
/// files it pins.
#[derive(Clone)]
pub(crate) struct Kit {
    pub(crate) v1: QuestionSet,
    pub(crate) a2: QuestionSet,
    pub(crate) backbone: Vec<u8>,
    pub(crate) head: Vec<u8>,
    pub(crate) xray: Option<Vec<u8>>,
    pub(crate) config: Vec<u8>,
    pub(crate) artifact: Vec<u8>,
    pub(crate) fields: ModelFieldsV4,
    pub(crate) pins: CheckpointPins,
    pub(crate) parts: CardV4Parts,
}

/// The made-up calibration and cuts of every question.
pub(crate) fn points(v1: &QuestionSet, a2: &QuestionSet) -> Vec<QuestionPoint> {
    let calibration = Calibration::new(1.5, -0.25).unwrap();
    let cuts = OperatingCuts {
        balanced: 900_000,
        watch: 700_000,
        near: 500_000,
        deep_escalate: 300_000,
    };
    (0..3_u16)
        .map(|q| (v1.digest(), q))
        .chain((0..8_u16).map(|q| (a2.digest(), q)))
        .map(|(set, question)| QuestionPoint {
            set,
            question,
            calibration,
            cuts,
        })
        .collect()
}

/// The micro backbone, read as the configuration file reads it.
pub(crate) fn backbone_model(
    backbone: &[u8],
    config: &[u8],
    fields: &ModelFieldsV3,
) -> EncoderModel {
    let configuration = read_redeye_base_configuration(config, fields).unwrap();
    let set = ShardSet::single(backbone).unwrap();
    load_redeye_base(
        &set,
        &EncoderLayout::redeye_base(configuration.encoder, WeightLoadMode::Auto),
    )
    .unwrap()
}

impl Kit {
    /// The kit with `head` (`JointFixedV1` or `JointSchemaV1`) and, when
    /// `film`, the `FiLM` X-Ray head, answering the made-up sets.
    pub(crate) fn new(head: HeadArch, film: bool) -> Kit {
        Kit::with_sets(head, film, v1(), a2())
    }

    /// [`Kit::new`], answering `v1` and `a2`.
    pub(crate) fn with_sets(head: HeadArch, film: bool, v1: QuestionSet, a2: QuestionSet) -> Kit {
        let dir = vendored_dir();
        let backbone = read(&dir.join("redeye_base_micro.safetensors"));
        let joint = read(&dir.join("joint_field_head_micro.safetensors"));
        let head_file = match head {
            HeadArch::JointSchemaV1 => {
                merged(&[&joint, &read(&dir.join("dynamic_option_micro.safetensors"))])
            }
            _ => joint,
        };
        let xray = film.then(|| read(&dir.join("film_xray_micro.safetensors")));
        let config = config_json(&[]);
        let artifact = artifact();
        let fields = ModelFieldsV4 {
            v3: ModelFieldsV3 {
                v2: ModelFieldsV2 {
                    format: ModelFormat::EncoderMultiHead,
                    tier: ModelTier::Encoder(EncoderTier::E150M),
                    backbone_configuration: digest(1, &config),
                    backbone_tokenizer: digest(1, &artifact),
                    backbone_weights: vec![digest(1, &backbone)],
                    adapters: None,
                    head: Some(digest(1, &head_file)),
                    shape: ModelShape::Encoder(filled(0x33)),
                    question_sets: vec![v1.digest(), a2.digest()],
                    recipe: filled(0x44),
                },
                prepass: Prepass::Boundary,
                profile: PROFILE,
                framing: Framing::TaskLineContentLineShortLast,
            },
            backbone: BackboneArch::RedeyeBaseV1,
            head,
            xray: if film {
                XRayHeadKind::FiLMHybridStage3
            } else {
                XRayHeadKind::None
            },
            xray_weights: xray.as_ref().map(|x| digest(1, x)),
        };
        let mut shards = vec![shard_digest(&backbone), shard_digest(&head_file)];
        shards.extend(xray.as_ref().map(|x| shard_digest(x)));
        let mut kit = Kit {
            backbone,
            head: head_file,
            xray,
            config,
            artifact,
            pins: CheckpointPins {
                shards,
                probe: Probe {
                    tokens: PROBE_TOKENS.to_vec(),
                    heads: Vec::new(),
                },
                measured_on: MeasuredOn::RedeyeQ8,
            },
            parts: CardV4Parts {
                xray_probe: None,
                points: points(&v1, &a2),
            },
            fields,
            v1,
            a2,
        };
        kit.probe(&PROBE_TOKENS);
        kit
    }

    /// Pin the probe `tokens` and the bits this kit's parts give them,
    /// computed here through the public parts, serially, by the scalar
    /// oracle.
    pub(crate) fn probe(&mut self, tokens: &[u32]) {
        let encoder = backbone_model(&self.backbone, &self.config, &self.fields.v3);
        let states = encoder.forward_states_with_q8(tokens, &ScalarQ8).unwrap();
        let joint = match self.fields.head {
            HeadArch::JointSchemaV1 => {
                JointFieldHead::with_dynamic_from_safetensors(&self.head, JOINT_HEADS)
                    .unwrap()
                    .0
            }
            _ => JointFieldHead::from_safetensors(&self.head, JOINT_HEADS).unwrap(),
        };
        let pass = joint
            .forward_with_q8(&states, tokens.len(), &ScalarQ8)
            .unwrap();
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let (v1, a2) = (&self.v1, &self.a2);
        self.pins.probe = Probe {
            tokens: tokens.to_vec(),
            heads: vec![
                ProbeHead {
                    set: v1.digest(),
                    bits: bits(pass.v1_logits()),
                },
                ProbeHead {
                    set: a2.digest(),
                    bits: bits(pass.a2_logits()),
                },
            ],
        };
        self.parts.xray_probe = self.xray.as_ref().map(|file| {
            let head = FiLMHybridStage3XRayHead::from_safetensors(file).unwrap();
            let scores = head
                .score_tokens_with_q8(
                    &states,
                    tokens.len(),
                    pass.memory(),
                    pass.v1_fields(),
                    &ScalarQ8,
                )
                .unwrap();
            let positions: Vec<u32> = XRAY_POSITIONS
                .iter()
                .copied()
                .filter(|p| (*p as usize) < tokens.len())
                .collect();
            let at: Vec<u32> = positions
                .iter()
                .flat_map(|p| {
                    let p = *p as usize * 3;
                    scores[p..p + 3].iter().map(|v| v.to_bits())
                })
                .collect();
            XRayProbe {
                positions,
                bits: at,
            }
        });
    }

    /// The card.
    pub(crate) fn card(&self) -> ModelCard {
        ModelCard::new_v4(
            ModelDescriptionV4::new(self.fields.clone()).unwrap(),
            "made-up-b",
            State {
                mode: Mode::WatchOnly,
                tuned: false,
                qualified: false,
            },
            Vec::new(),
            Vec::new(),
            Vec::new(),
            self.pins.clone(),
            self.parts.clone(),
        )
        .unwrap()
    }

    /// The card's bytes and the pin a placement would hold.
    pub(crate) fn card_and_pin(&self) -> (Vec<u8>, EncoderPin) {
        let card = self.card();
        let pin = EncoderPin {
            card: card.content_digest(),
            tier: EncoderTier::E150M,
        };
        (card.encode(), pin)
    }

    /// The files in the loader's order.
    pub(crate) fn shards(&self) -> Vec<Vec<u8>> {
        let mut shards = vec![self.backbone.clone(), self.head.clone()];
        shards.extend(self.xray.clone());
        shards
    }

    /// Admit this kit's own card.
    pub(crate) fn admit(&self) -> Result<JointBoundEncoder<ScalarQ8>, JointBindError> {
        let (bytes, pin) = self.card_and_pin();
        self.admit_bytes(&bytes, &pin, self.shards())
    }

    /// Admit `bytes` under `pin` from `shards`.
    pub(crate) fn admit_bytes(
        &self,
        bytes: &[u8],
        pin: &EncoderPin,
        shards: Vec<Vec<u8>>,
    ) -> Result<JointBoundEncoder<ScalarQ8>, JointBindError> {
        admit_joint_card(
            bytes,
            pin,
            EncoderSets {
                v1: &self.v1,
                a2: Some(&self.a2),
            },
            BundleFiles {
                shards,
                configuration: self.config.clone(),
            },
            ScalarQ8,
        )
    }
}
