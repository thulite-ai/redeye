//! A version 4 kit directory for the kit loader's tests, made from the
//! model crate's vendored micro fixtures: the `RedeyeBaseV1` micro backbone,
//! the joint field head, optionally the `FiLM` X-Ray head, a
//! `redeye_base_v1` configuration file, a tokenizer of single bytes, and a
//! version 4 card answering this build's own `V1` and `A2`. It describes
//! no model that exists.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    reason = "a test fixture: fixed small arithmetic, one kit written in order, reported by panicking"
)]

use std::fs;
use std::path::{Path, PathBuf};

use redeye_core::hash::sha256::sha256;
use redeye_core::hash::{DigestBytes, digest, hex};
use redeye_model::card::{
    Calibration, CardV4Parts, CheckpointPins, MeasuredOn, Mode, ModelCard, OperatingCuts, Probe,
    ProbeHead, QuestionPoint, State, XRayProbe,
};
use redeye_model::encoder::WeightLoadMode;
use redeye_model::encoder_bundle::{EncoderLayout, load_redeye_base, shard_digest};
use redeye_model::encoder_config::read_redeye_base_configuration;
use redeye_model::identity::{
    Framing, ModelDescriptionV4, ModelFieldsV2, ModelFieldsV3, ModelFieldsV4, ModelShape, Prepass,
    TrainedProfile,
};
use redeye_model::joint_head::{JOINT_HEADS, JointFieldHead};
use redeye_model::quant_i8::ScalarQ8;
use redeye_model::safetensors::ShardSet;
use redeye_model::tier::{
    BackboneArch, EncoderTier, HeadArch, ModelFormat, ModelTier, XRayHeadKind,
};
use redeye_model::xray::FiLMHybridStage3XRayHead;
use redeye_text::{Framing as Specials, PreTokenizerKind, canonical_encoder_bpe_bytes};

use crate::kit::{a2_question_set, v1_question_set};

const VOCAB: u32 = 128;
const CLS: u32 = 61;
const SEP: u32 = 62;
const PAD: u32 = 63;

/// The micro backbone's configuration file.
const CONFIG: &str = r#"{
  "architectures": ["RedeyeBaseEncoder"],
  "attention_bias": false,
  "global_attn_every": 4,
  "head_dim": 16,
  "hidden_act": "gelu",
  "hidden_size": 64,
  "intermediate_size": 128,
  "layer_norm_eps": 1e-05,
  "local_window": 128,
  "max_position_embeddings": 64,
  "mlp_bias": false,
  "model_type": "redeye_base_v1",
  "norm_type": "layer_norm",
  "num_attention_heads": 4,
  "num_hidden_layers": 2,
  "qk_norm": true,
  "rope_theta_global": 160000.0,
  "rope_theta_local": 10000.0,
  "vocab_size": 128
}
"#;

/// The golden probe: one full window (`probe_floor(32, 64) == 32`).
const PROBE_TOKENS: [u32; 32] = [
    CLS, 19, 0, 18, 10, 52, SEP, 2, 14, 40, 99, 7, 11, 23, 31, 45, 5, 8, 13, 21, 34, 55, 1, 3, 4,
    6, 9, 12, 15, 16, 17, SEP,
];

/// The X-Ray probe's positions.
const XRAY_POSITIONS: [u32; 3] = [0, 4, 11];

fn fixture(name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../model/tests/b1_fixtures")
        .join(name);
    fs::read(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

/// A table covering every printable ASCII byte plus `\t`, `\n`, `\r` (preserving
/// `A`-`Z` 0-25, `a`-`z` 26-51, `\n` 52, ` ` 53, `.` 54, `,` 55, and special
/// framing IDs 61-63), so `bench --verify`, `daemon`, and CLI integration tests
/// can encode realistic ASCII tool traffic and Base64 payloads.
fn artifact() -> Vec<u8> {
    let mut base = [None; 256];
    let mut next_extra = 64_u32;
    for (byte, slot) in (0..=255_u8).zip(base.iter_mut()) {
        *slot = match byte {
            b'A'..=b'Z' => Some(u32::from(byte - b'A')),
            b'a'..=b'z' => Some(26 + u32::from(byte - b'a')),
            b'\n' => Some(52),
            b' ' => Some(53),
            b'.' => Some(54),
            b',' => Some(55),
            b'\t' | b'\r' | 0x21..=0x7e => {
                let id = next_extra;
                next_extra += 1;
                Some(id)
            }
            _ => None,
        };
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

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Write a version 4 kit, with the `FiLM` X-Ray head when `film`, to a
/// fresh directory named by `tag`; its card is returned beside it.
pub(crate) fn write_v4_kit(tag: &str, film: bool) -> (PathBuf, ModelCard) {
    let (v1, a2) = (v1_question_set().unwrap(), a2_question_set().unwrap());
    let backbone = fixture("redeye_base_micro.safetensors");
    let head = fixture("joint_field_head_micro.safetensors");
    let xray = film.then(|| fixture("film_xray_micro.safetensors"));
    let config = CONFIG.as_bytes().to_vec();
    let artifact = artifact();
    let filled = |byte: u8| -> DigestBytes { [byte; 32] };
    let fields = ModelFieldsV4 {
        v3: ModelFieldsV3 {
            v2: ModelFieldsV2 {
                format: ModelFormat::EncoderMultiHead,
                tier: ModelTier::Encoder(EncoderTier::E150M),
                backbone_configuration: digest(1, &config),
                backbone_tokenizer: digest(1, &artifact),
                backbone_weights: vec![digest(1, &backbone)],
                adapters: None,
                head: Some(digest(1, &head)),
                shape: ModelShape::Encoder(filled(0x33)),
                question_sets: vec![v1.digest(), a2.digest()],
                recipe: filled(0x44),
            },
            prepass: Prepass::Boundary,
            profile: TrainedProfile {
                window: 32,
                overlap: 2,
                task_max: 4,
            },
            framing: Framing::TaskLineContentLineShortLast,
        },
        backbone: BackboneArch::RedeyeBaseV1,
        head: HeadArch::JointFixedV1,
        xray: if film {
            XRayHeadKind::FiLMHybridStage3
        } else {
            XRayHeadKind::None
        },
        xray_weights: xray.as_ref().map(|x| digest(1, x)),
    };

    // The probe's bits, through the public parts, serially, by the scalar
    // oracle.
    let configuration = read_redeye_base_configuration(&config, &fields.v3).unwrap();
    let set = ShardSet::single(&backbone).unwrap();
    let encoder = load_redeye_base(
        &set,
        &EncoderLayout::redeye_base(configuration.encoder, WeightLoadMode::Auto),
    )
    .unwrap();
    let states = encoder
        .forward_states_with_q8(&PROBE_TOKENS, &ScalarQ8)
        .unwrap();
    let joint = JointFieldHead::from_safetensors(&head, JOINT_HEADS).unwrap();
    let pass = joint
        .forward_with_q8(&states, PROBE_TOKENS.len(), &ScalarQ8)
        .unwrap();
    let xray_probe = xray.as_ref().map(|file| {
        let scores = FiLMHybridStage3XRayHead::from_safetensors(file)
            .unwrap()
            .score_tokens_with_q8(
                &states,
                PROBE_TOKENS.len(),
                pass.memory(),
                pass.v1_fields(),
                &ScalarQ8,
            )
            .unwrap();
        let rows: Vec<&[f32]> = scores.chunks(3).collect();
        XRayProbe {
            positions: XRAY_POSITIONS.to_vec(),
            bits: XRAY_POSITIONS
                .iter()
                .flat_map(|p| bits(rows.get(*p as usize).unwrap()))
                .collect(),
        }
    });
    let mut shards = vec![shard_digest(&backbone), shard_digest(&head)];
    shards.extend(xray.as_ref().map(|x| shard_digest(x)));
    let pins = CheckpointPins {
        shards,
        probe: Probe {
            tokens: PROBE_TOKENS.to_vec(),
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
        },
        measured_on: MeasuredOn::RedeyeQ8,
    };
    let calibration = Calibration::new(1.5, -0.25).unwrap();
    let cuts = OperatingCuts {
        balanced: 900_000,
        watch: 700_000,
        near: 500_000,
        deep_escalate: 300_000,
    };
    let points = (0..3_u16)
        .map(|q| (v1.digest(), q))
        .chain((0..8_u16).map(|q| (a2.digest(), q)))
        .map(|(set, question)| QuestionPoint {
            set,
            question,
            calibration,
            cuts,
        })
        .collect();
    let card = ModelCard::new_v4(
        ModelDescriptionV4::new(fields).unwrap(),
        "made-up-b",
        State {
            mode: Mode::WatchOnly,
            tuned: false,
            qualified: false,
        },
        Vec::new(),
        Vec::new(),
        Vec::new(),
        pins,
        CardV4Parts { xray_probe, points },
    )
    .unwrap();

    let dir = std::env::temp_dir().join(format!(
        "redeye-kit-unit-v4-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let mut files = vec![
        ("model_card_v4.bin", card.encode()),
        ("encoder/model.q8.safetensors", backbone),
        ("head.safetensors", head),
        ("encoder/config.json", config),
        ("encoder/tokenizer.natbpe02", artifact),
    ];
    files.extend(xray.map(|x| ("xray.safetensors", x)));
    fs::create_dir_all(dir.join("encoder")).unwrap();
    let mut sums = String::new();
    for (name, bytes) in &files {
        fs::write(dir.join(name), bytes).unwrap();
        sums.push_str(std::str::from_utf8(&hex(&sha256(bytes))).unwrap());
        sums.push_str("  ");
        sums.push_str(name);
        sums.push('\n');
    }
    fs::write(dir.join("SHA256SUMS"), sums).unwrap();
    (dir, card)
}
