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
    ProbeHead, QuestionPoint, Rule, State, Threshold, XRayProbe,
};
use redeye_model::encoder::{
    AffineNorm, ClassifierHead, EncoderArch, EncoderConfig, EncoderLayer, EncoderModel,
    EncoderWeights, HEAD_NORM_EPS, HeadTrunk, MultiHeadClassifier, MultiHeadModel, NamedHead,
    Q8_SCALE_SUFFIX, WeightLoadMode,
};
use redeye_model::encoder_bundle::{EncoderLayout, load_redeye_base, shard_digest};
use redeye_model::encoder_config::read_redeye_base_configuration;
use redeye_model::identity::{
    Framing, ModelDescriptionV3, ModelDescriptionV4, ModelFieldsV2, ModelFieldsV3, ModelFieldsV4,
    ModelShape, Prepass, TrainedProfile,
};
use redeye_model::joint_head::{JOINT_HEADS, JointFieldHead};
use redeye_model::quant_i8::{LinearLayer, ScalarQ8};
use redeye_model::safetensors::{Dtype, ShardSet, TensorSpec, encode_safetensors};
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

fn merge_safetensors(files: &[&[u8]]) -> Vec<u8> {
    let sets: Vec<ShardSet<'_>> = files.iter().map(|f| ShardSet::single(f).unwrap()).collect();
    let mut views = Vec::new();
    for set in &sets {
        for name in set.names() {
            views.push((name.to_owned(), set.tensor(name).unwrap()));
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

/// Write a version 4 kit, with the `FiLM` X-Ray head when `film`, to a
/// fresh directory named by `tag`; its card is returned beside it.
pub(crate) fn write_v4_kit(tag: &str, film: bool) -> (PathBuf, ModelCard) {
    write_v4_kit_with_head(tag, film, false)
}

/// Write a version 4 `JointSchemaV1` kit (including `DynamicOptionHead`) to a
/// fresh directory named by `tag`; its card is returned beside it.
pub(crate) fn write_v4_schema_kit(tag: &str, film: bool) -> (PathBuf, ModelCard) {
    write_v4_kit_with_head(tag, film, true)
}

fn write_v4_kit_with_head(tag: &str, film: bool, schema: bool) -> (PathBuf, ModelCard) {
    let (v1, a2) = (v1_question_set().unwrap(), a2_question_set().unwrap());
    let backbone = fixture("redeye_base_micro.safetensors");
    let joint_bytes = fixture("joint_field_head_micro.safetensors");
    let head = if schema {
        let dyn_bytes = fixture("dynamic_option_micro.safetensors");
        merge_safetensors(&[&joint_bytes, &dyn_bytes])
    } else {
        joint_bytes
    };
    let xray = film.then(|| fixture("film_xray_micro.safetensors"));
    let config = CONFIG.as_bytes().to_vec();
    let artifact = artifact();
    let filled = |byte: u8| -> DigestBytes { [byte; 32] };
    let head_arch = if schema {
        HeadArch::JointSchemaV1
    } else {
        HeadArch::JointFixedV1
    };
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
        head: head_arch,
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
    let joint = if schema {
        JointFieldHead::with_dynamic_from_safetensors(&head, JOINT_HEADS)
            .unwrap()
            .0
    } else {
        JointFieldHead::from_safetensors(&head, JOINT_HEADS).unwrap()
    };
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

/// Write a genuine version 3 `UltraBert` Q8 kit directory (loaded into
/// `KitEngine::V3` by `LoadedKit::load`) for end-to-end v3 compatibility tests.
pub(crate) fn write_v3_kit(tag: &str) -> (PathBuf, ModelCard) {
    struct TensorBuf {
        name: String,
        dtype: Dtype,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }
    struct Rng(u64);
    impl Rng {
        fn next_f32(&mut self, scale: f32) -> f32 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                reason = "synthetic test weight generator"
            )]
            let unit = (((z ^ (z >> 31)) >> 40) as u32) as f32 / ((1_u32 << 24) as f32);
            (unit * 2.0 - 1.0) * scale
        }
        fn vals(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next_f32(scale)).collect()
        }
        fn norm(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| 1.0 + self.next_f32(0.15)).collect()
        }
        fn linear(&mut self, rows: usize, cols: usize, bias: bool) -> LinearLayer {
            let w = self.vals(rows * cols, 0.25);
            let b = bias.then(|| self.vals(rows, 0.05));
            LinearLayer::f32(w, b, rows, cols).unwrap()
        }
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    fn i8_bytes(vals: &[i8]) -> Vec<u8> {
        vals.iter().map(|v| (*v).cast_unsigned()).collect()
    }
    fn push_vec(out: &mut Vec<TensorBuf>, name: String, vals: &[f32]) {
        out.push(TensorBuf {
            name,
            dtype: Dtype::F32,
            shape: vec![vals.len()],
            bytes: f32_bytes(vals),
        });
    }
    fn push_linear(out: &mut Vec<TensorBuf>, name: &str, layer: &LinearLayer) {
        let wname = format!("{name}.weight");
        match layer {
            LinearLayer::Q8 { matrix, bias } => {
                out.push(TensorBuf {
                    name: format!("{wname}{Q8_SCALE_SUFFIX}"),
                    dtype: Dtype::F32,
                    shape: vec![matrix.rows()],
                    bytes: f32_bytes(matrix.scales()),
                });
                out.push(TensorBuf {
                    name: wname,
                    dtype: Dtype::I8,
                    shape: vec![matrix.rows(), matrix.cols()],
                    bytes: i8_bytes(matrix.weights()),
                });
                if let Some(b) = bias {
                    push_vec(out, format!("{name}.bias"), b);
                }
            }
            LinearLayer::F32 { matrix, bias } => {
                out.push(TensorBuf {
                    name: wname,
                    dtype: Dtype::F32,
                    shape: vec![matrix.rows(), matrix.cols()],
                    bytes: f32_bytes(matrix.weights()),
                });
                if let Some(b) = bias {
                    push_vec(out, format!("{name}.bias"), b);
                }
            }
        }
    }
    fn pack_shard(mut tensors: Vec<TensorBuf>) -> Vec<u8> {
        // 4-byte F32 tensors first, then I8 tensors, matching shard alignment.
        tensors.sort_by_key(|t| usize::from(t.dtype == Dtype::I8));
        let specs: Vec<TensorSpec<'_>> = tensors
            .iter()
            .map(|t| TensorSpec {
                name: &t.name,
                dtype: t.dtype,
                shape: &t.shape,
                bytes: &t.bytes,
            })
            .collect();
        encode_safetensors(&specs).unwrap()
    }

    const H: usize = 36;
    const INTER: usize = 50;
    const LAYERS: usize = 3;
    const V3_VOCAB: usize = VOCAB as usize;
    let config_json = r#"{
  "architectures": ["UltraBertModel"],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "auto_map": {"AutoModel": "made_up.UltraBertModel"},
  "bos_token_id": 61,
  "classifier_dropout": 0.0,
  "classifier_pooling": "cls",
  "dtype": "float32",
  "eos_token_id": 62,
  "head_dim": 12,
  "hidden_act": "silu",
  "hidden_size": 36,
  "initializer_range": 0.02,
  "intermediate_size": 50,
  "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
  "max_position_embeddings": 64,
  "mlp_bias": false,
  "model_type": "ultrabert",
  "num_attention_heads": 3,
  "num_hidden_layers": 3,
  "num_key_value_heads": 3,
  "pad_token_id": 63,
  "prediction_head_size": 36,
  "rms_norm_eps": 1e-06,
  "rope_parameters": {"full_attention": {"rope_theta": 160000.0, "rope_type": "default"}, "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}},
  "sliding_window": 2,
  "tie_word_embeddings": false,
  "transformers_version": "0.0.0-made-up",
  "use_cache": false,
  "vocab_size": 128
}
"#
    .as_bytes()
    .to_vec();

    let mut g = Rng(0x00B0_0001);

    let enc_cfg = EncoderConfig {
        arch: EncoderArch::UltraBert,
        vocab_size: V3_VOCAB,
        hidden_size: H,
        num_layers: LAYERS,
        num_heads: 3,
        head_dim: 12,
        intermediate_size: INTER,
        norm_eps: 1e-6,
        layer_window_radii: vec![Some(2), Some(2), None],
        layer_rope_theta: vec![10_000.0, 10_000.0, 160_000.0],
        max_seq_len: 32,
    };
    let enc_weights = EncoderWeights {
        embeddings: g.vals(V3_VOCAB * H, 0.5),
        embedding_norm: None,
        layers: (0..LAYERS)
            .map(|_| EncoderLayer {
                pre_attn_norm: Some(g.norm(H)),
                query: g.linear(H, H, false),
                key: g.linear(H, H, false),
                value: g.linear(H, H, false),
                output: g.linear(H, H, false),
                mlp_norm: g.norm(H),
                gate: g.linear(INTER, H, false),
                up: g.linear(INTER, H, false),
                down: g.linear(H, INTER, false),
            })
            .collect(),
        final_norm: g.norm(H),
    };
    let encoder = EncoderModel::new(enc_cfg, enc_weights).unwrap();
    let trunk = HeadTrunk {
        dense: g.linear(H, H, true),
        norm: AffineNorm {
            weight: g.norm(H),
            bias: g.vals(H, 0.05),
            eps: HEAD_NORM_EPS,
        },
    };
    let heads = vec![
        NamedHead {
            name: "v1".into(),
            head: ClassifierHead::Linear(g.linear(3, H, true)),
        },
        NamedHead {
            name: "a2".into(),
            head: ClassifierHead::Linear(g.linear(8, H, true)),
        },
    ];
    let model = MultiHeadModel::new(
        encoder,
        MultiHeadClassifier::with_trunk(H, trunk, heads).unwrap(),
    )
    .unwrap()
    .quantize_encoder_to_q8()
    .unwrap();

    // Serialize encoder shard and head shard separately, matching released v3 kits.
    let mut enc_t = Vec::new();
    let ew = model.encoder().weights();
    enc_t.push(TensorBuf {
        name: "embeddings.weight".into(),
        dtype: Dtype::F32,
        shape: vec![V3_VOCAB, H],
        bytes: f32_bytes(&ew.embeddings),
    });
    for (l, layer) in ew.layers.iter().enumerate() {
        let p = format!("layers.{l}");
        if let Some(n) = &layer.pre_attn_norm {
            push_vec(&mut enc_t, format!("{p}.attn_norm.weight"), n);
        }
        push_linear(&mut enc_t, &format!("{p}.attn.q"), &layer.query);
        push_linear(&mut enc_t, &format!("{p}.attn.k"), &layer.key);
        push_linear(&mut enc_t, &format!("{p}.attn.v"), &layer.value);
        push_linear(&mut enc_t, &format!("{p}.attn.Wo"), &layer.output);
        push_vec(&mut enc_t, format!("{p}.mlp_norm.weight"), &layer.mlp_norm);
        push_linear(&mut enc_t, &format!("{p}.mlp.gate"), &layer.gate);
        push_linear(&mut enc_t, &format!("{p}.mlp.up"), &layer.up);
        push_linear(&mut enc_t, &format!("{p}.mlp.Wo"), &layer.down);
    }
    push_vec(&mut enc_t, "final_norm.weight".into(), &ew.final_norm);
    let backbone = pack_shard(enc_t);

    let mut head_t = Vec::new();
    let cls = model.classifier();
    if let Some(t) = cls.trunk() {
        push_linear(&mut head_t, "trunk.dense", &t.dense);
        push_vec(&mut head_t, "trunk.norm.weight".into(), &t.norm.weight);
        push_vec(&mut head_t, "trunk.norm.bias".into(), &t.norm.bias);
    }
    for h in cls.heads() {
        let ClassifierHead::Linear(l) = &h.head else {
            panic!("expected linear head");
        };
        push_linear(&mut head_t, &format!("heads.{}", h.name), l);
    }
    let head = pack_shard(head_t);

    let (v1, a2) = (v1_question_set().unwrap(), a2_question_set().unwrap());
    let artifact = artifact();
    let probe_out = model.classify_with_q8(&PROBE_TOKENS, &ScalarQ8).unwrap();
    let fields = ModelFieldsV3 {
        v2: ModelFieldsV2 {
            format: ModelFormat::EncoderMultiHead,
            tier: ModelTier::Encoder(EncoderTier::E150M),
            backbone_configuration: digest(1, &config_json),
            backbone_tokenizer: digest(1, &artifact),
            backbone_weights: vec![digest(1, &backbone)],
            adapters: None,
            head: Some(digest(1, &head)),
            shape: ModelShape::Encoder([0x33; 32]),
            question_sets: vec![v1.digest(), a2.digest()],
            recipe: [0x44; 32],
        },
        prepass: Prepass::Boundary,
        profile: TrainedProfile {
            window: 32,
            overlap: 2,
            task_max: 4,
        },
        framing: Framing::TaskLineContentLineShortLast,
    };
    let pins = CheckpointPins {
        shards: vec![shard_digest(&backbone), shard_digest(&head)],
        probe: Probe {
            tokens: PROBE_TOKENS.to_vec(),
            heads: vec![
                ProbeHead {
                    set: v1.digest(),
                    bits: bits(probe_out.first().unwrap()),
                },
                ProbeHead {
                    set: a2.digest(),
                    bits: bits(probe_out.get(1).unwrap()),
                },
            ],
        },
        measured_on: MeasuredOn::RedeyeQ8,
    };
    let rows_digest = Some([0x55; 32]);
    let thresholds = vec![
        Threshold {
            set: v1.digest(),
            question: 0,
            at: 15_578,
            rule: Rule::BenignOneInHundred,
            rows: rows_digest,
        },
        Threshold {
            set: v1.digest(),
            question: 0,
            at: 1_000,
            rule: Rule::BenignOneInTen,
            rows: rows_digest,
        },
        Threshold {
            set: v1.digest(),
            question: 1,
            at: 251,
            rule: Rule::BenignOneInHundred,
            rows: rows_digest,
        },
        Threshold {
            set: v1.digest(),
            question: 2,
            at: 500_000,
            rule: Rule::Half,
            rows: None,
        },
    ];
    let card = ModelCard::new_v3(
        ModelDescriptionV3::new(fields).unwrap(),
        "made-up-v3",
        State {
            mode: Mode::WatchOnly,
            tuned: false,
            qualified: false,
        },
        thresholds,
        Vec::new(),
        Vec::new(),
        pins,
    )
    .unwrap();

    let dir = std::env::temp_dir().join(format!(
        "redeye-kit-unit-v3-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let files = [
        ("model_card_v3.bin", card.encode()),
        ("encoder/model.q8.safetensors", backbone),
        ("head.safetensors", head),
        ("encoder/config.json", config_json),
        ("encoder/tokenizer.natbpe02", artifact),
    ];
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
