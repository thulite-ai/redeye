//! Offline, zero-dependency version 4 model-kit sealer (`redeye kit seal`).
//!
//! Reads a kit directory holding Q8 `RedeyeBaseV1` shards, `encoder/config.json`,
//! `encoder/tokenizer.natbpe02`, `head.safetensors`, optional `xray.safetensors`
//! and `xray.json`, plus a strict closed-vocabulary `seal.json` specification.
//! Computes exact `ScalarQ8` golden probe bits under the 7 MiB scratch budget,
//! writes canonical `model_card_v4.bin` and `SHA256SUMS` atomically (never
//! following symlinks), and immediately self-verifies the sealed directory with
//! both `verify_sha256sums` and `LoadedKit::load` on the active CPU backend.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use redeye_core::hash::sha256::sha256;
use redeye_core::hash::{DigestBytes, digest};
use redeye_core::prepass::Prepass;
use redeye_model::card::{
    Calibration, CardV4Parts, CheckpointPins, Limit, Measure, MeasuredOn, Mode, ModelCard,
    OperatingCuts, Probe, ProbeHead, QuestionPoint, State, Total, XRayProbe,
};
use redeye_model::encoder::WeightLoadMode;
use redeye_model::encoder_bundle::{EncoderLayout, load_redeye_base, shard_digest};
use redeye_model::encoder_config::{probe_floor, read_redeye_base_configuration};
use redeye_model::exec::Serial;
use redeye_model::identity::{
    Framing, ModelDescriptionV4, ModelFieldsV2, ModelFieldsV3, ModelFieldsV4, ModelShape,
    TrainedProfile,
};
use redeye_model::joint_head::{
    CANONICAL_FIELDS, JOINT_FIELDS, JOINT_HEADS, JOINT_SCRATCH_BUDGET, JointFieldHead, V1_FIELDS,
};
use redeye_model::quant_i8::ScalarQ8;
use redeye_model::safetensors::ShardSet;
use redeye_model::scratch::ScratchMeter;
use redeye_model::tier::{
    BackboneArch, EncoderTier, HeadArch, ModelFormat, ModelTier, XRayHeadKind,
};
use redeye_model::xray::FiLMHybridStage3XRayHead;
use redeye_simd::BestQ8;
use redeye_text::EncoderBpe;

use crate::fsutil::write_bytes_atomic_no_backup;
use crate::json::{self, Value};
use crate::kit::{
    CARD_V3, CARD_V4, LoadedKit, a2_question_set, hex32, parse_xray_thresholds, read_regular_file,
    v1_question_set, verify_sha256sums,
};

/// Closed list of permitted root keys in `seal.json`.
const ALLOWED_ROOT_KEYS: [&str; 16] = [
    "name",
    "tier",
    "head",
    "xray",
    "prepass",
    "window",
    "overlap",
    "task_max",
    "probe_tokens",
    "xray_positions",
    "points",
    "recipe_hex",
    "shape_hex",
    "measured",
    "limits",
    "qualified",
];

/// Closed list of permitted keys in each per-question point object.
const ALLOWED_POINT_KEYS: [&str; 6] = [
    "temperature",
    "bias",
    "balanced",
    "watch",
    "near",
    "deep_escalate",
];

/// Closed list of permitted keys in each `measured` total object.
const ALLOWED_MEASURED_KEYS: [&str; 3] = ["measure", "count", "of"];

/// Summary returned after sealing and self-verifying a version 4 kit.
#[derive(Clone, Debug)]
pub(crate) struct SealSummary {
    /// Model short name written into `model_card_v4.bin`.
    pub name: String,
    /// Model identity (`64` lowercase hex).
    pub identity_hex: String,
    /// Card content digest (`64` lowercase hex).
    pub card_digest_hex: String,
    /// Number of files verified in `SHA256SUMS`.
    pub sha256sums_count: usize,
    /// Active CPU backend that passed 0-ULP self-verification against `ScalarQ8`.
    pub backend_name: &'static str,
    /// Whether an X-Ray head was sealed and verified.
    pub has_xray: bool,
    /// Number of probe tokens pinned.
    pub probe_tokens: usize,
}

struct ParsedSpec {
    name: String,
    tier: EncoderTier,
    head: HeadArch,
    xray: XRayHeadKind,
    prepass: Prepass,
    profile: TrainedProfile,
    probe_tokens: Vec<u32>,
    xray_positions: Option<Vec<u32>>,
    points: [(Calibration, OperatingCuts); JOINT_FIELDS],
    recipe_hex: Option<DigestBytes>,
    shape_hex: Option<DigestBytes>,
    measured: Vec<Total>,
    limits: Vec<Limit>,
    qualified: bool,
}

fn check_allowed_keys(
    entries: &[(String, Value)],
    allowed: &[&str],
    context: &str,
) -> Result<(), String> {
    for (k, _) in entries {
        if !allowed.iter().any(|ok| ok == k) {
            return Err(format!("{context}: unknown key `{k}`"));
        }
    }
    Ok(())
}

fn req_str<'a>(obj: &'a Value, key: &str) -> Result<&'a str, String> {
    obj.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("seal spec missing string field `{key}`"))
}

fn req_u32(obj: &Value, key: &str, context: &str) -> Result<u32, String> {
    let raw = obj
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("{context}: missing non-negative integer `{key}`"))?;
    u32::try_from(raw).map_err(|_| format!("{context}: `{key}` out of u32 range"))
}

fn req_f64(obj: &Value, key: &str, context: &str) -> Result<f64, String> {
    let val = obj
        .get(key)
        .ok_or_else(|| format!("{context}: missing number `{key}`"))?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "calibration parameters are checked for finiteness in binary64 before narrowing"
    )]
    let f = match val {
        Value::Float(v) => *v,
        Value::Int(n) => *n as f64,
        _ => return Err(format!("{context}: `{key}` must be a number")),
    };
    if !f.is_finite() {
        return Err(format!("{context}: `{key}` must be finite"));
    }
    Ok(f)
}

fn narrow_f32(val: f64, key: &str, context: &str) -> Result<f32, String> {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "calibration parameters are checked in binary64 before narrowing and validated by Calibration::new"
    )]
    let f = val as f32;
    if !f.is_finite() {
        return Err(format!("{context}: `{key}` must be finite"));
    }
    Ok(f)
}

fn parse_u32_array(val: &Value, key: &str) -> Result<Vec<u32>, String> {
    let Value::Array(items) = val else {
        return Err(format!("seal spec `{key}` must be an array of integers"));
    };
    let mut out = Vec::new();
    out.try_reserve_exact(items.len())
        .map_err(|_| format!("seal spec `{key}` allocation refused"))?;
    for (idx, item) in items.iter().enumerate() {
        let n = item
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!("seal spec `{key}[{idx}]` must be a u32 integer"))?;
        out.push(n);
    }
    Ok(out)
}

fn parse_hex32(text: &str, key: &str) -> Result<DigestBytes, String> {
    if text.len() != 64 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("seal spec `{key}` must be 64 hex characters"));
    }
    let mut out = [0_u8; 32];
    let bytes = text.as_bytes();
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(*bytes.get(i.saturating_mul(2)).unwrap_or(&0))?;
        let lo = hex_nibble(
            *bytes
                .get(i.saturating_mul(2).saturating_add(1))
                .unwrap_or(&0),
        )?;
        *slot = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, String> {
    match b {
        b'0'..=b'9' => Ok(b.saturating_sub(b'0')),
        b'a'..=b'f' => Ok(10_u8.saturating_add(b.saturating_sub(b'a'))),
        b'A'..=b'F' => Ok(10_u8.saturating_add(b.saturating_sub(b'A'))),
        _ => Err("invalid hex character".to_owned()),
    }
}

fn parse_tier(s: &str) -> Result<EncoderTier, String> {
    EncoderTier::ALL
        .into_iter()
        .find(|t| t.name() == s)
        .ok_or_else(|| format!("seal spec unknown encoder tier `{s}`"))
}

fn parse_head_arch(s: &str) -> Result<HeadArch, String> {
    match s {
        "joint-fixed-v1" => Ok(HeadArch::JointFixedV1),
        "joint-schema-v1" => Ok(HeadArch::JointSchemaV1),
        _ => Err(format!(
            "seal spec unsupported v4 head `{s}` (expected `joint-fixed-v1` or `joint-schema-v1`)"
        )),
    }
}

fn parse_xray_kind(s: &str) -> Result<XRayHeadKind, String> {
    match s {
        "none" => Ok(XRayHeadKind::None),
        "film-hybrid-stage3" => Ok(XRayHeadKind::FiLMHybridStage3),
        _ => Err(format!(
            "seal spec unsupported v4 xray `{s}` (expected `none` or `film-hybrid-stage3`)"
        )),
    }
}

fn parse_prepass(s: &str) -> Result<Prepass, String> {
    Prepass::ALL
        .into_iter()
        .find(|p| p.name() == s)
        .ok_or_else(|| format!("seal spec unknown prepass `{s}`"))
}

fn parse_points(val: &Value) -> Result<[(Calibration, OperatingCuts); JOINT_FIELDS], String> {
    let entries = val
        .as_object()
        .ok_or_else(|| "seal spec `points` must be an object".to_owned())?;
    check_allowed_keys(entries, &CANONICAL_FIELDS, "seal spec `points`")?;
    let mut out = [(
        Calibration::IDENTITY,
        OperatingCuts {
            balanced: 900_000,
            watch: 700_000,
            near: 500_000,
            deep_escalate: 300_000,
        },
    ); JOINT_FIELDS];
    for (slot, field) in out.iter_mut().zip(CANONICAL_FIELDS) {
        let ctx = format!("seal spec `points.{field}`");
        let item = val.get(field).ok_or_else(|| format!("{ctx} is required"))?;
        let item_entries = item
            .as_object()
            .ok_or_else(|| format!("{ctx} must be an object"))?;
        check_allowed_keys(item_entries, &ALLOWED_POINT_KEYS, &ctx)?;
        let temp_f64 = req_f64(item, "temperature", &ctx)?;
        if temp_f64 < 1.0 {
            return Err(format!(
                "{ctx}: invalid calibration (temperature must be >= 1.0 before binary32 narrowing)"
            ));
        }
        let bias_f64 = req_f64(item, "bias", &ctx)?;
        let temp = narrow_f32(temp_f64, "temperature", &ctx)?;
        let bias = narrow_f32(bias_f64, "bias", &ctx)?;
        let calibration = Calibration::new(temp, bias)
            .map_err(|e| format!("{ctx}: invalid calibration ({})", e.name()))?;
        let cuts = OperatingCuts {
            balanced: req_u32(item, "balanced", &ctx)?,
            watch: req_u32(item, "watch", &ctx)?,
            near: req_u32(item, "near", &ctx)?,
            deep_escalate: req_u32(item, "deep_escalate", &ctx)?,
        };
        if !cuts.ordered() {
            return Err(format!(
                "{ctx}: cuts must satisfy 0 < deep_escalate < near < watch < balanced <= 1000000"
            ));
        }
        *slot = (calibration, cuts);
    }
    Ok(out)
}

fn parse_measured(doc: &Value) -> Result<Vec<Total>, String> {
    let Some(val) = doc.get("measured") else {
        return Ok(Vec::new());
    };
    let Value::Array(items) = val else {
        return Err("seal spec `measured` must be an array".to_owned());
    };
    let mut out = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        let ctx = format!("seal spec `measured[{idx}]`");
        let entries = item
            .as_object()
            .ok_or_else(|| format!("{ctx} must be an object"))?;
        check_allowed_keys(entries, &ALLOWED_MEASURED_KEYS, &ctx)?;
        let name = req_str(item, "measure")?;
        let measure = Measure::ALL
            .into_iter()
            .find(|m| m.name() == name)
            .ok_or_else(|| format!("{ctx}: unknown measure `{name}`"))?;
        let count = req_u32(item, "count", &ctx)?;
        let of = req_u32(item, "of", &ctx)?;
        out.push(Total { measure, count, of });
    }
    Ok(out)
}

fn parse_limits(doc: &Value) -> Result<Vec<Limit>, String> {
    let Some(val) = doc.get("limits") else {
        return Ok(Vec::new());
    };
    let Value::Array(items) = val else {
        return Err("seal spec `limits` must be an array".to_owned());
    };
    let mut out = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        let name = item
            .as_str()
            .ok_or_else(|| format!("seal spec `limits[{idx}]` must be a string"))?;
        let limit = Limit::ALL
            .into_iter()
            .find(|l| l.name() == name)
            .ok_or_else(|| format!("seal spec `limits[{idx}]`: unknown limit `{name}`"))?;
        out.push(limit);
    }
    Ok(out)
}

fn parse_spec(bytes: &[u8]) -> Result<ParsedSpec, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "seal spec is not valid UTF-8".to_owned())?;
    let doc = json::parse(text).map_err(|e| format!("seal spec JSON refused: {}", e.name()))?;
    let entries = doc
        .as_object()
        .ok_or_else(|| "seal spec root must be a JSON object".to_owned())?;
    check_allowed_keys(entries, &ALLOWED_ROOT_KEYS, "seal spec")?;

    let name = req_str(&doc, "name")?.to_owned();
    let tier = parse_tier(req_str(&doc, "tier")?)?;
    let head = parse_head_arch(req_str(&doc, "head")?)?;
    let xray = parse_xray_kind(req_str(&doc, "xray")?)?;
    let prepass = parse_prepass(req_str(&doc, "prepass")?)?;
    let profile = TrainedProfile {
        window: req_u32(&doc, "window", "seal spec")?,
        overlap: req_u32(&doc, "overlap", "seal spec")?,
        task_max: req_u32(&doc, "task_max", "seal spec")?,
    };
    let probe_val = doc
        .get("probe_tokens")
        .ok_or_else(|| "seal spec missing `probe_tokens`".to_owned())?;
    let probe_tokens = parse_u32_array(probe_val, "probe_tokens")?;
    let xray_positions = match (xray, doc.get("xray_positions")) {
        (XRayHeadKind::FiLMHybridStage3, Some(val)) => {
            Some(parse_u32_array(val, "xray_positions")?)
        }
        (XRayHeadKind::FiLMHybridStage3, None) => {
            return Err(
                "seal spec `xray_positions` is required when `xray` is `film-hybrid-stage3`"
                    .to_owned(),
            );
        }
        (XRayHeadKind::None, Some(_)) => {
            return Err(
                "seal spec `xray_positions` must be omitted when `xray` is `none`".to_owned(),
            );
        }
        (XRayHeadKind::None, None) => None,
        (XRayHeadKind::SpanV21, _) => {
            return Err("seal spec unsupported v4 xray `span-v2.1`".to_owned());
        }
    };
    let points_val = doc
        .get("points")
        .ok_or_else(|| "seal spec missing `points`".to_owned())?;
    let points = parse_points(points_val)?;
    let recipe_hex = match doc.get("recipe_hex") {
        Some(v) => Some(parse_hex32(
            v.as_str()
                .ok_or_else(|| "seal spec `recipe_hex` must be a string".to_owned())?,
            "recipe_hex",
        )?),
        None => None,
    };
    let shape_hex = match doc.get("shape_hex") {
        Some(v) => Some(parse_hex32(
            v.as_str()
                .ok_or_else(|| "seal spec `shape_hex` must be a string".to_owned())?,
            "shape_hex",
        )?),
        None => None,
    };
    let measured = parse_measured(&doc)?;
    let limits = parse_limits(&doc)?;
    let qualified = match doc.get("qualified") {
        Some(v) => v
            .as_bool()
            .ok_or_else(|| "seal spec `qualified` must be a boolean".to_owned())?,
        None => false,
    };

    Ok(ParsedSpec {
        name,
        tier,
        head,
        xray,
        prepass,
        profile,
        probe_tokens,
        xray_positions,
        points,
        recipe_hex,
        shape_hex,
        measured,
        limits,
        qualified,
    })
}

fn bits_vec(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Seal a version 4 `RedeyeBaseV1` model kit directory from `spec_path`,
/// writing canonical `model_card_v4.bin` and `SHA256SUMS` atomically and
/// self-verifying the sealed kit under `backend`.
///
/// # Errors
///
/// Refuses invalid specs, non-Q8 weights, off-profile configs, invalid
/// tokenizers, short probes, scratch-budget breaches, non-regular files,
/// symlinked destinations, or any self-verification failure.
#[allow(
    clippy::too_many_lines,
    reason = "single linear seal pipeline: parse spec, read shards, compute ScalarQ8 probe, write card+manifest, self-verify"
)]
pub(crate) fn seal_v4_kit(
    dir: &Path,
    spec_path: &Path,
    backend: BestQ8,
) -> Result<SealSummary, String> {
    if fs::symlink_metadata(dir.join(CARD_V3)).is_ok() {
        return Err(format!(
            "kit directory holds `{CARD_V3}`; refusing to mix version 3 and version 4 cards"
        ));
    }
    let spec_bytes =
        read_regular_file(spec_path).map_err(|e| format!("cannot read seal spec: {e}"))?;
    let spec = parse_spec(&spec_bytes)?;

    let v1 = v1_question_set().ok_or_else(|| "internal V1 question set error".to_owned())?;
    let a2 = a2_question_set().ok_or_else(|| "internal A2 question set error".to_owned())?;

    let backbone_bytes = read_regular_file(&dir.join("encoder/model.q8.safetensors"))
        .map_err(|e| format!("cannot read encoder/model.q8.safetensors: {e}"))?;
    let head_bytes = read_regular_file(&dir.join("head.safetensors"))
        .map_err(|e| format!("cannot read head.safetensors: {e}"))?;
    let config_bytes = read_regular_file(&dir.join("encoder/config.json"))
        .map_err(|e| format!("cannot read encoder/config.json: {e}"))?;
    let tokenizer_bytes = read_regular_file(&dir.join("encoder/tokenizer.natbpe02"))
        .map_err(|e| format!("cannot read encoder/tokenizer.natbpe02: {e}"))?;

    let xray_path = dir.join("xray.safetensors");
    let xray_bytes = match spec.xray {
        XRayHeadKind::FiLMHybridStage3 => Some(
            read_regular_file(&xray_path)
                .map_err(|e| format!("cannot read xray.safetensors: {e}"))?,
        ),
        XRayHeadKind::None => match fs::symlink_metadata(&xray_path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Ok(_) => {
                return Err(
                    "seal spec declares xray `none`, but xray.safetensors is present".to_owned(),
                );
            }
            Err(e) => {
                return Err(format!("cannot inspect xray.safetensors: {e}"));
            }
        },
        XRayHeadKind::SpanV21 => {
            return Err("seal spec unsupported v4 xray `span-v2.1`".to_owned());
        }
    };

    // Optional xray.json: only permitted when an X-Ray head is declared;
    // refuse an orphan xray.json when `xray` is `none`.
    let xray_json_path = dir.join("xray.json");
    let xray_json_bytes = match (spec.xray, fs::symlink_metadata(&xray_json_path)) {
        (_, Err(e)) if e.kind() == std::io::ErrorKind::NotFound => None,
        (XRayHeadKind::None, Ok(_)) => {
            return Err("seal spec declares xray `none`, but xray.json is present".to_owned());
        }
        (_, Ok(_)) => {
            let bytes = read_regular_file(&xray_json_path)
                .map_err(|e| format!("cannot read xray.json: {e}"))?;
            let _ = parse_xray_thresholds(&bytes)?;
            Some(bytes)
        }
        (_, Err(e)) => return Err(format!("cannot inspect xray.json: {e}")),
    };

    let shape = spec.shape_hex.unwrap_or_else(|| digest(1, &config_bytes));
    let recipe = spec.recipe_hex.unwrap_or_else(|| digest(1, &spec_bytes));
    let fields = ModelFieldsV4 {
        v3: ModelFieldsV3 {
            v2: ModelFieldsV2 {
                format: ModelFormat::EncoderMultiHead,
                tier: ModelTier::Encoder(spec.tier),
                backbone_configuration: digest(1, &config_bytes),
                backbone_tokenizer: digest(1, &tokenizer_bytes),
                backbone_weights: vec![digest(1, &backbone_bytes)],
                adapters: None,
                head: Some(digest(1, &head_bytes)),
                shape: ModelShape::Encoder(shape),
                question_sets: vec![v1.digest(), a2.digest()],
                recipe,
            },
            prepass: spec.prepass,
            profile: spec.profile,
            framing: Framing::TaskLineContentLineShortLast,
        },
        backbone: BackboneArch::RedeyeBaseV1,
        head: spec.head,
        xray: spec.xray,
        xray_weights: xray_bytes.as_ref().map(|b| digest(1, b)),
    };
    let description = ModelDescriptionV4::new(fields.clone())
        .map_err(|e| format!("v4 model description refused: {}", e.name()))?;

    // Validate configuration under the strict RedeyeBaseV1 profile.
    let configuration = read_redeye_base_configuration(&config_bytes, &fields.v3)
        .map_err(|e| format!("encoder/config.json refused: {}", e.name()))?;
    let floor = probe_floor(spec.profile, configuration.sliding_window);
    if spec.probe_tokens.len() < floor {
        return Err(format!(
            "probe_tokens length {} is below the required probe floor {floor}",
            spec.probe_tokens.len()
        ));
    }
    let window_limit = usize::try_from(spec.profile.window).unwrap_or(usize::MAX);
    if spec.probe_tokens.len() > window_limit {
        return Err(format!(
            "probe_tokens length {} exceeds trained window {}",
            spec.probe_tokens.len(),
            spec.profile.window
        ));
    }

    // Validate NATBPE02 tokenizer and framing IDs against backbone vocab_size.
    let bpe = EncoderBpe::new(&tokenizer_bytes)
        .map_err(|e| format!("encoder/tokenizer.natbpe02 refused: {e:?}"))?;
    let vocab_limit = u32::try_from(configuration.encoder.vocab_size).unwrap_or(u32::MAX);
    if bpe.vocab_size() > vocab_limit {
        return Err(format!(
            "tokenizer vocab_size {} exceeds encoder vocab_size {vocab_limit}",
            bpe.vocab_size()
        ));
    }
    match (bpe.cls_id(), bpe.sep_id()) {
        (Some(cls), Some(sep)) if cls != sep && cls < vocab_limit && sep < vocab_limit => {}
        _ => return Err("tokenizer framing IDs (CLS/SEP) are missing or invalid".to_owned()),
    }
    if spec.probe_tokens.iter().any(|&id| id >= vocab_limit) {
        return Err("probe_tokens contains an id outside encoder vocab_size".to_owned());
    }

    // Strictly load Q8-only backbone, joint (+ optional dynamic) head, and optional FiLM X-Ray head.
    let shard_set = ShardSet::single(&backbone_bytes)
        .map_err(|e| format!("backbone safetensors refused: {e:?}"))?;
    let layout = EncoderLayout::redeye_base(configuration.encoder, WeightLoadMode::Q8Only);
    let encoder = load_redeye_base(&shard_set, &layout)
        .map_err(|e| format!("backbone Q8 load refused: {e:?}"))?;
    let (joint, dynamic) = if spec.head == HeadArch::JointSchemaV1 {
        let (j, d) = JointFieldHead::with_dynamic_from_safetensors_with_mode(
            &head_bytes,
            JOINT_HEADS,
            WeightLoadMode::Q8Only,
        )
        .map_err(|e| format!("head.safetensors Q8 load refused: {e:?}"))?;
        (j, Some(d))
    } else {
        let j = JointFieldHead::from_safetensors_with_mode(
            &head_bytes,
            JOINT_HEADS,
            WeightLoadMode::Q8Only,
        )
        .map_err(|e| format!("head.safetensors Q8 load refused: {e:?}"))?;
        (j, None)
    };
    let film = match &xray_bytes {
        Some(bytes) => Some(
            FiLMHybridStage3XRayHead::from_safetensors_with_mode(bytes, WeightLoadMode::Q8Only)
                .map_err(|e| format!("xray.safetensors Q8 load refused: {e:?}"))?,
        ),
        None => None,
    };
    let hidden = encoder.config().hidden_size;
    if joint.hidden() != hidden
        || dynamic.as_ref().is_some_and(|d| d.hidden() != hidden)
        || film
            .as_ref()
            .is_some_and(|h| h.hidden() != hidden || h.width() != joint.width())
    {
        return Err("head dimensions do not match backbone hidden_size/width".to_owned());
    }

    // Compute exact ScalarQ8 golden probe bits under the 7 MiB scratch budget.
    let states = encoder
        .forward_states_with_q8(&spec.probe_tokens, &ScalarQ8)
        .map_err(|e| format!("golden probe backbone pass refused: {e:?}"))?;
    let meter = ScratchMeter::with_budget(JOINT_SCRATCH_BUDGET);
    let pass = joint
        .forward_metered(&states, spec.probe_tokens.len(), &ScalarQ8, &Serial, &meter)
        .map_err(|e| format!("golden probe joint pass refused: {e:?}"))?;
    let xray_probe = match (&film, &spec.xray_positions) {
        (Some(head), Some(positions)) => {
            let scores = head
                .score_pass_metered(&states, &pass, &ScalarQ8, &Serial, &meter)
                .map_err(|e| format!("golden probe FiLM X-Ray pass refused: {e:?}"))?;
            let mut bits = Vec::new();
            for &pos in positions {
                let row_idx = usize::try_from(pos)
                    .ok()
                    .and_then(|p| p.checked_mul(V1_FIELDS))
                    .ok_or_else(|| "xray_positions index overflow".to_owned())?;
                let slice = scores
                    .get(row_idx..row_idx.saturating_add(V1_FIELDS))
                    .ok_or_else(|| format!("xray_positions entry {pos} out of probe bounds"))?;
                bits.extend(bits_vec(slice));
            }
            Some(XRayProbe {
                positions: positions.clone(),
                bits,
            })
        }
        (None, None) => None,
        _ => return Err("internal X-Ray probe mismatch".to_owned()),
    };

    let mut shards = vec![shard_digest(&backbone_bytes), shard_digest(&head_bytes)];
    if let Some(xb) = &xray_bytes {
        shards.push(shard_digest(xb));
    }
    let pins = CheckpointPins {
        shards,
        probe: Probe {
            tokens: spec.probe_tokens.clone(),
            heads: vec![
                ProbeHead {
                    set: v1.digest(),
                    bits: bits_vec(pass.v1_logits()),
                },
                ProbeHead {
                    set: a2.digest(),
                    bits: bits_vec(pass.a2_logits()),
                },
            ],
        },
        measured_on: MeasuredOn::RedeyeQ8,
    };

    let mut question_points = Vec::with_capacity(JOINT_FIELDS);
    for (idx, &(calibration, cuts)) in spec.points.iter().enumerate() {
        let (set, question) = if idx < V1_FIELDS {
            (v1.digest(), u16::try_from(idx).unwrap_or(u16::MAX))
        } else {
            (
                a2.digest(),
                u16::try_from(idx.saturating_sub(V1_FIELDS)).unwrap_or(u16::MAX),
            )
        };
        question_points.push(QuestionPoint {
            set,
            question,
            calibration,
            cuts,
        });
    }

    let card = ModelCard::new_v4(
        description,
        &spec.name,
        State {
            mode: Mode::WatchOnly,
            tuned: false,
            qualified: spec.qualified,
        },
        Vec::new(),
        spec.measured,
        spec.limits,
        pins,
        CardV4Parts {
            xray_probe,
            points: question_points,
        },
    )
    .map_err(|e| format!("model_card_v4 construction refused: {}", e.name()))?;
    let card_bytes = card.encode();
    let decoded = ModelCard::decode(&card_bytes)
        .map_err(|e| format!("model_card_v4 self-decode refused: {}", e.name()))?;
    if decoded.encode() != card_bytes {
        return Err("model_card_v4 bytes failed canonical round-trip".to_owned());
    }

    // Build SHA256SUMS over all runtime files in deterministic order.
    let mut manifest = String::new();
    let mut push_sum = |rel: &str, bytes: &[u8]| {
        let _ = writeln!(manifest, "{}  {rel}", hex32(&sha256(bytes)));
    };
    push_sum(CARD_V4, &card_bytes);
    push_sum("encoder/config.json", &config_bytes);
    push_sum("encoder/model.q8.safetensors", &backbone_bytes);
    push_sum("encoder/tokenizer.natbpe02", &tokenizer_bytes);
    push_sum("head.safetensors", &head_bytes);
    if let Some(xb) = &xray_bytes {
        push_sum("xray.safetensors", xb);
    }
    if let Some(xj) = &xray_json_bytes {
        push_sum("xray.json", xj);
    }
    for opt_name in ["decide.json", "drift.json", "intent.json", "cascade.json"] {
        let opt_path = dir.join(opt_name);
        if let Err(e) = fs::symlink_metadata(&opt_path)
            && e.kind() == std::io::ErrorKind::NotFound
        {
            continue;
        }
        let bytes = crate::kit::read_single_link_regular_bounded(&opt_path, opt_name, 65_536)?;
        push_sum(opt_name, &bytes);
    }
    {
        let lora_path = dir.join("decide_lora.safetensors");
        match fs::symlink_metadata(&lora_path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            _ => {
                let bytes = crate::kit::read_single_link_regular_bounded(
                    &lora_path,
                    "decide_lora.safetensors",
                    crate::kit::DECIDE_LORA_MAX_BYTES,
                )?;
                push_sum("decide_lora.safetensors", &bytes);
            }
        }
    }

    // Atomically write model_card_v4.bin and SHA256SUMS (refusing symlinks).
    write_bytes_atomic_no_backup(&dir.join(CARD_V4), &card_bytes)?;
    write_bytes_atomic_no_backup(&dir.join("SHA256SUMS"), manifest.as_bytes())?;

    // Immediate end-to-end self-verification under the requested backend.
    let sha256sums_count = verify_sha256sums(dir)?;
    let loaded = LoadedKit::load(dir, backend)?;
    Ok(SealSummary {
        name: loaded.card.name().to_owned(),
        identity_hex: loaded.identity_hex(),
        card_digest_hex: loaded.card_digest_hex(),
        sha256sums_count,
        backend_name: loaded.backend_name,
        has_xray: loaded.has_xray(),
        probe_tokens: spec.probe_tokens.len(),
    })
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "a test reports by panicking"
)]
mod tests {
    use super::seal_v4_kit;
    use crate::kit::{CARD_V4, KitFacts, LoadedKit, verify_sha256sums};
    use redeye_model::joint_head::CANONICAL_FIELDS;
    use redeye_simd::BestQ8;
    use std::fmt::Write as _;
    use std::fs;
    use std::path::PathBuf;

    fn fresh_unsealed_v4_dir(tag: &str, with_xray: bool) -> PathBuf {
        // Reuse kit_fixture to populate valid Q8 shards, config.json, and
        // tokenizer.natbpe02, then strip model_card_v4.bin and SHA256SUMS so
        // `seal_v4_kit` seals from raw artifacts alone.
        let (dir, _) = crate::kit_fixture::write_v4_kit(tag, with_xray);
        fs::remove_file(dir.join(CARD_V4)).unwrap();
        fs::remove_file(dir.join("SHA256SUMS")).unwrap();
        dir
    }

    fn make_spec_json(with_xray: bool, probe_len: usize) -> String {
        let probe: Vec<String> = [
            61, 19, 0, 18, 10, 52, 62, 2, 14, 40, 99, 7, 11, 23, 31, 45, 5, 8, 13, 21, 34, 55, 1,
            3, 4, 6, 9, 12, 15, 16, 17, 62,
        ]
        .iter()
        .take(probe_len)
        .map(ToString::to_string)
        .collect();
        let mut pts = String::new();
        for (i, field) in CANONICAL_FIELDS.iter().enumerate() {
            if i > 0 {
                pts.push_str(",\n");
            }
            let _ = write!(
                pts,
                r#"    "{field}": {{"temperature": 1.5, "bias": -0.25, "balanced": 900000, "watch": 700000, "near": 500000, "deep_escalate": 300000}}"#
            );
        }
        let xray_str = if with_xray {
            "film-hybrid-stage3"
        } else {
            "none"
        };
        let xray_pos = if with_xray {
            ",\n  \"xray_positions\": [0, 4, 11]"
        } else {
            ""
        };
        format!(
            concat!(
                "{{\n",
                "  \"name\": \"redeye-e-150m-0.2\",\n",
                "  \"tier\": \"redeye-e-150m\",\n",
                "  \"head\": \"joint-fixed-v1\",\n",
                "  \"xray\": \"{xray_str}\",\n",
                "  \"prepass\": \"boundary\",\n",
                "  \"window\": 32,\n",
                "  \"overlap\": 2,\n",
                "  \"task_max\": 4,\n",
                "  \"probe_tokens\": [{probe}]{xray_pos},\n",
                "  \"points\": {{\n{pts}\n  }}\n",
                "}}\n"
            ),
            xray_str = xray_str,
            probe = probe.join(", "),
            xray_pos = xray_pos,
            pts = pts
        )
    }

    #[test]
    fn seal_v4_kit_produces_canonical_card_manifest_and_passes_verification() {
        for (tag, with_xray, expected_files) in [("seal-film", true, 6), ("seal-noxray", false, 5)]
        {
            let dir = fresh_unsealed_v4_dir(tag, with_xray);
            let spec = dir.join("seal.json");
            fs::write(&spec, make_spec_json(with_xray, 32)).unwrap();

            let summary = seal_v4_kit(&dir, &spec, BestQ8::detect()).unwrap();
            assert_eq!(summary.name, "redeye-e-150m-0.2");
            assert_eq!(summary.has_xray, with_xray);
            assert_eq!(summary.sha256sums_count, expected_files);
            assert_eq!(summary.probe_tokens, 32);

            assert_eq!(verify_sha256sums(&dir).unwrap(), expected_files);
            let loaded = LoadedKit::load(&dir, BestQ8::detect()).unwrap();
            let facts = KitFacts::read(&dir).unwrap();
            assert_eq!(facts.pin, loaded.pin);
            assert_eq!(facts.xray, with_xray);
            assert_eq!(loaded.card.version(), 4);

            fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn seal_v4_kit_refuses_bad_spec_short_probe_and_orphan_xray() {
        // 1. Short probe below probe_floor(32, 64) == 32.
        let dir = fresh_unsealed_v4_dir("seal-short-probe", false);
        let spec = dir.join("seal.json");
        fs::write(&spec, make_spec_json(false, 12)).unwrap();
        let err = seal_v4_kit(&dir, &spec, BestQ8::detect()).unwrap_err();
        assert!(err.contains("probe floor"), "{err}");
        assert!(!dir.join(CARD_V4).exists());

        // 2. Unknown key in seal.json.
        let bad =
            make_spec_json(false, 32).replace("\"overlap\": 2,", "\"overlap\": 2, \"rogue\": 1,");
        fs::write(&spec, bad).unwrap();
        assert!(
            seal_v4_kit(&dir, &spec, BestQ8::detect())
                .unwrap_err()
                .contains("unknown key `rogue`")
        );

        // 2b. Duplicate key in seal.json.
        let dup =
            make_spec_json(false, 32).replace("\"overlap\": 2,", "\"overlap\": 2, \"overlap\": 2,");
        fs::write(&spec, dup).unwrap();
        assert!(
            seal_v4_kit(&dir, &spec, BestQ8::detect())
                .unwrap_err()
                .contains("json-duplicate-key")
        );

        // 3. Temperature < 1.0 refused (including values like 0.99999999 that
        //    would round up to 1.0 if narrowed to binary32 before validation).
        for bad_temp in ["0.5", "0.99999999"] {
            let cool = make_spec_json(false, 32).replace(
                "\"temperature\": 1.5",
                &format!("\"temperature\": {bad_temp}"),
            );
            fs::write(&spec, cool).unwrap();
            assert!(
                seal_v4_kit(&dir, &spec, BestQ8::detect())
                    .unwrap_err()
                    .contains("invalid calibration"),
                "temperature {bad_temp} must be refused"
            );
        }

        // 4. Orphan xray.safetensors and orphan xray.json when spec declares xray: "none".
        fs::write(&spec, make_spec_json(false, 32)).unwrap();
        fs::write(dir.join("xray.safetensors"), b"stray").unwrap();
        assert!(
            seal_v4_kit(&dir, &spec, BestQ8::detect())
                .unwrap_err()
                .contains("xray.safetensors is present")
        );
        fs::remove_file(dir.join("xray.safetensors")).unwrap();
        fs::write(
            dir.join("xray.json"),
            br#"{"calibrated_logit_thresholds":{"instructions":0.0,"secrets":0.0,"unasked":0.0}}"#,
        )
        .unwrap();
        assert!(
            seal_v4_kit(&dir, &spec, BestQ8::detect())
                .unwrap_err()
                .contains("xray.json is present")
        );
        fs::remove_dir_all(&dir).unwrap();
    }
}
