//! A version 4 kit end to end, from the vendored micro fixtures: admitted
//! from its card alone (`admit_joint_card`), every check refusing by name,
//! then text in and folded logits out (`score_ids_joint`), the fixed
//! logits the same bits at every thread count and with the X-Ray head and
//! the dynamic option head run or not.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::panic,
    clippy::integer_division,
    clippy::cast_precision_loss,
    reason = "fixtures and assertions"
)]

mod b1_kit;
mod b1_support;

use redeye_core::hash::digest;
use redeye_model::card::{
    Calibration, CardError, EncoderPin, MeasuredOn, OperatingCuts, QuestionPoint, calibrated_ppm,
    log_odds_to_ppm,
};
use redeye_model::decide_lora::{
    DecideLayoutKind, DecideLoraSidecar, EncoderLayerLora, EncoderLora, PackedSpanReadoutHead,
    PackedSpanReadoutParts, SYMBOLIC_COPY_FEATURES,
};
use redeye_model::encoder::{AffineNorm, EncoderConfig, EncoderError, Q8_SCALE_SUFFIX};
use redeye_model::encoder_bundle::{BundleError, shard_digest};
use redeye_model::encoder_config::ConfigError;
use redeye_model::encoder_joint::JointBindError;
use redeye_model::encoder_text::{
    AdmittedTokenizer, DecisionCalibration, DecisionVerdict, DynamicQuestionSpec, QuestionKind,
    Settling, TextError, score_ids_joint, score_options_joint, score_question_set_joint,
    score_question_set_joint_order_verified,
};
use redeye_model::exec::Serial;
use redeye_model::framing::{FramingError, TaskMode, TaskRead};
use redeye_model::identity::{Prepass, TrainedProfile};
use redeye_model::joint_head::{
    AttentionProjections, CANONICAL_FIELDS, CrossFieldLayer, FeedForward, JOINT_FIELDS, V1_FIELDS,
};
use redeye_model::quant_i8::LinearLayer;
use redeye_model::question::QuestionSet;
use redeye_model::safetensors::{
    Dtype, SafetensorsError, ShardSet, TensorSpec, encode_safetensors,
};
use redeye_model::tier::{BackboneArch, EncoderTier, HeadArch, XRayHeadKind};

use b1_kit::{CLS, Kit, SEP, VOCAB, byte_id, config_json, noul, v1};
use b1_support::Threads;

fn bits(heads: &[Vec<f32>]) -> Vec<Vec<u32>> {
    heads
        .iter()
        .map(|h| h.iter().map(|v| v.to_bits()).collect())
        .collect()
}

fn ids(text: &str) -> Vec<u32> {
    text.bytes().filter_map(byte_id).collect()
}

#[test]
fn a_version_4_kit_is_admitted_from_its_card_alone_and_gives_its_probe_bit_for_bit() {
    for (head, film) in [
        (HeadArch::JointFixedV1, true),
        (HeadArch::JointFixedV1, false),
        (HeadArch::JointSchemaV1, true),
    ] {
        let kit = Kit::new(head, film);
        let bound = kit.admit().unwrap();
        assert_eq!(bound.has_xray(), film);
        assert_eq!(bound.has_dynamic(), head == HeadArch::JointSchemaV1);
        assert_eq!(bound.identity(), kit.card().identity());
        assert_eq!(bound.head_widths(), [3, 8]);
        assert_eq!(bound.points().all().len(), 11);
        let tokens = &kit.pins.probe.tokens;
        let (heads, xray) = bound.score_window(tokens, true, &Serial).unwrap();
        let want: Vec<Vec<u32>> = kit
            .pins
            .probe
            .heads
            .iter()
            .map(|h| h.bits.clone())
            .collect();
        assert_eq!(bits(&heads), want);
        assert_eq!(xray.is_some(), film);
        // The fixed logits stand alone: the X-Ray head run or not, at any
        // thread count.
        for threads in [1, 2, 3, 5, 8, 16] {
            let (plain, none) = bound
                .score_window(tokens, false, &Threads(threads))
                .unwrap();
            assert!(none.is_none());
            assert_eq!(bits(&plain), want, "{threads} threads");
            let (with, tokens_xray) = bound.score_window(tokens, true, &Threads(threads)).unwrap();
            assert_eq!(bits(&with), want, "{threads} threads");
            assert_eq!(
                tokens_xray.map(|t| t.iter().map(|v| v.to_bits()).collect::<Vec<_>>()),
                xray.as_ref()
                    .map(|t| t.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
            );
        }
    }
}

#[test]
fn the_dynamic_option_head_leaves_the_fixed_logits_alone() {
    let kit = Kit::new(HeadArch::JointSchemaV1, true);
    let bound = kit.admit().unwrap();
    let tokens = &kit.pins.probe.tokens;
    let (before, _) = bound.score_window(tokens, false, &Serial).unwrap();
    let hidden = bound.config().hidden_size;
    let questions: Vec<f32> = (0..2 * hidden)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
        .collect();
    let options: Vec<f32> = (0..2 * 3 * hidden)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.07)
        .collect();
    let scores = bound
        .score_options(tokens, &questions, &options, 3, &Serial)
        .unwrap();
    assert_eq!(scores.len(), 6);
    for threads in [2, 7] {
        let again = bound
            .score_options(tokens, &questions, &options, 3, &Threads(threads))
            .unwrap();
        assert_eq!(
            again.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            scores.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
    let (after, _) = bound.score_window(tokens, false, &Serial).unwrap();
    assert_eq!(bits(&after), bits(&before));
    // Without the dynamic head there is nothing to score options by.
    let fixed = Kit::new(HeadArch::JointFixedV1, false).admit().unwrap();
    assert!(
        fixed
            .score_options(tokens, &questions, &options, 3, &Serial)
            .is_err()
    );
}

#[test]
fn every_check_refuses_by_name_in_order() {
    let kit = Kit::new(HeadArch::JointFixedV1, true);
    let (bytes, pin) = kit.card_and_pin();

    // The card's digest is checked before any byte is parsed.
    let mut other = bytes.clone();
    other.push(0);
    assert_eq!(
        kit.admit_bytes(&other, &pin, kit.shards()).unwrap_err(),
        JointBindError::CardDigest
    );
    let pinned = |bytes: &[u8]| EncoderPin {
        card: digest(1, bytes),
        tier: EncoderTier::E150M,
    };
    assert_eq!(
        kit.admit_bytes(&other, &pinned(&other), kit.shards())
            .unwrap_err(),
        JointBindError::CardBytes(CardError::Trailing)
    );
    // Another size than the pinned one.
    let wrong_tier = EncoderPin {
        tier: EncoderTier::E380M,
        ..pin
    };
    assert_eq!(
        kit.admit_bytes(&bytes, &wrong_tier, kit.shards())
            .unwrap_err(),
        JointBindError::Tier
    );

    // Each part of the description this build does not run.
    let refused = |change: &dyn Fn(&mut Kit), want: JointBindError| {
        let mut changed = kit.clone();
        change(&mut changed);
        assert_eq!(changed.admit().unwrap_err(), want);
    };
    refused(
        &|k| k.pins.measured_on = MeasuredOn::LabQ8Mirror,
        JointBindError::MeasuredOn,
    );
    refused(
        &|k| k.fields.backbone = BackboneArch::UltraBert,
        JointBindError::Backbone,
    );
    refused(
        &|k| {
            k.fields.head = HeadArch::MultiHeadV1;
            k.fields.xray = XRayHeadKind::None;
            k.fields.xray_weights = None;
            k.xray = None;
            k.pins.shards.pop();
            k.parts.xray_probe = None;
        },
        JointBindError::Head,
    );
    refused(
        &|k| {
            k.fields.xray = XRayHeadKind::SpanV21;
            k.parts.xray_probe = None;
        },
        JointBindError::XRayKind,
    );
    refused(
        &|k| {
            k.parts.points.remove(4);
        },
        JointBindError::Points { field: 4 },
    );

    // The files: by their content digests, then by the card's SHA-256.
    let mut swapped = kit.shards();
    swapped.swap(0, 1);
    assert_eq!(
        kit.admit_bytes(&bytes, &pin, swapped).unwrap_err(),
        JointBindError::Weights { shard: 0 }
    );
    let mut fewer = kit.shards();
    fewer.pop();
    assert_eq!(
        kit.admit_bytes(&bytes, &pin, fewer).unwrap_err(),
        JointBindError::Shards
    );
    refused(
        &|k| k.pins.shards[1] = [7; 32],
        JointBindError::ShardDigest { shard: 1 },
    );

    // The configuration file is the pinned one, read as `redeye_base_v1`.
    let mut other_config = kit.clone();
    other_config.config = config_json(&[("dtype", Some(r#""bfloat16""#))]);
    let (b, p) = kit.card_and_pin();
    assert_eq!(
        other_config.admit_bytes(&b, &p, kit.shards()).unwrap_err(),
        JointBindError::Configuration(ConfigError::Digest)
    );

    // A probe too short to see a wrong window: the floor is
    // min(32, 2 * 64 + 3) = 32 ids.
    let mut short = kit.clone();
    short.probe(&[CLS, 3, 4, 5, 6, SEP]);
    assert_eq!(
        short.admit().unwrap_err(),
        JointBindError::ProbeFloor {
            tokens: 6,
            floor: 32
        }
    );

    // A fixed logit's bits, and an X-Ray score's.
    for index in [0, 2, 3, 10] {
        let mut flipped = kit.clone();
        let (head, at) = if index < 3 {
            (0, index)
        } else {
            (1, index - 3)
        };
        flipped.pins.probe.heads[head].bits[at] ^= 1;
        assert_eq!(
            flipped.admit().unwrap_err(),
            JointBindError::ProbeBits { index }
        );
    }
    for index in [0, 5, 8] {
        let mut flipped = kit.clone();
        flipped.parts.xray_probe.as_mut().unwrap().bits[index] ^= 1;
        assert_eq!(
            flipped.admit().unwrap_err(),
            JointBindError::XRayBits { index }
        );
    }
}

#[test]
fn text_is_read_in_windows_and_folded_before_calibration() {
    let kit = Kit::new(HeadArch::JointFixedV1, true);
    let bound = kit.admit().unwrap();
    let tok = AdmittedTokenizer::admit_joint(&bound, kit.artifact.clone()).unwrap();
    assert!(AdmittedTokenizer::admit_joint(&bound, b"not a table".to_vec()).is_err());

    // One window: no task, `[CLS] [SEP]`, the ids of "CONTENT\n", the
    // content, `[SEP]` (the framing page's value 1).
    let content = "ab c";
    let (body, settling) = tok.encode(content).unwrap();
    assert_eq!(body, ids(content));
    let scored = score_ids_joint(
        &bound,
        &tok,
        None,
        &body,
        settling,
        TaskMode::Refuse,
        true,
        &Serial,
    )
    .unwrap();
    assert_eq!(scored.windows(), 1);
    assert_eq!(scored.settling(), Settling::Settled);
    let mut window = vec![CLS, SEP];
    window.extend(ids("CONTENT\n"));
    window.extend(&body);
    window.push(SEP);
    let (heads, xray) = bound.score_window(&window, true, &Serial).unwrap();
    assert_eq!(bits(scored.heads()), bits(&heads));
    assert_eq!(scored.xray().len(), 1);
    assert_eq!(
        scored.xray()[0]
            .logits
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        xray.unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );

    // Many windows: the fold is each question's largest raw logit, the
    // same bits at any thread count and with the X-Ray head run or not.
    let long = "the quick brown fox jumps over the lazy dog, again and again.";
    let (body, settling) = tok.encode(long).unwrap();
    let serial = score_ids_joint(
        &bound,
        &tok,
        Some("Read"),
        &body,
        settling,
        TaskMode::Refuse,
        false,
        &Serial,
    )
    .unwrap();
    assert!(serial.windows() > 3, "{}", serial.windows());
    assert_eq!(serial.xray().len(), 0, "no X-Ray head asked for");
    for threads in [2, 5, 16] {
        let threaded = score_ids_joint(
            &bound,
            &tok,
            Some("Read"),
            &body,
            settling,
            TaskMode::Refuse,
            true,
            &Threads(threads),
        )
        .unwrap();
        assert_eq!(bits(threaded.heads()), bits(serial.heads()));
        assert_eq!(threaded.xray().len(), serial.windows());
    }

    // Calibration comes after the fold: the card's point read once per
    // document over the folded raw logit.
    for (field, raw) in serial.heads().iter().flatten().enumerate() {
        let point = bound.points().point(field).unwrap();
        let calibrated = calibrated_ppm(*raw, point.calibration).unwrap();
        let by_hand = log_odds_to_ppm(*raw / 1.5 + -0.25).unwrap();
        assert_eq!(calibrated, by_hand, "field {field}");
    }
    // An id outside the vocabulary is refused before any window.
    assert!(
        score_ids_joint(
            &bound,
            &tok,
            None,
            &[VOCAB],
            Settling::Settled,
            TaskMode::Refuse,
            false,
            &Serial,
        )
        .is_err()
    );
}

/// Dequantize a single Q8 weight tensor (`weight_name` + `.q8_scale`) inside a
/// safetensors shard into F32, preserving all other tensors identically.
fn dequantize_one_linear(shard: &[u8], weight_name: &str) -> Vec<u8> {
    let scale_name = format!("{weight_name}{Q8_SCALE_SUFFIX}");
    let set = ShardSet::single(shard).unwrap();
    let w = set.tensor(weight_name).unwrap();
    let s = set.tensor(&scale_name).unwrap();
    assert_eq!(w.dtype(), Dtype::I8);
    assert_eq!(s.dtype(), Dtype::F32);
    let [rows, cols] = *w.shape() else {
        panic!("expected 2D weight");
    };
    let scales = s.to_f32().unwrap();
    let raw = w.bytes();
    let mut f32_bytes = Vec::with_capacity(rows * cols * 4);
    for r in 0..rows {
        let sc = scales[r];
        for c in 0..cols {
            let q = raw[r * cols + c].cast_signed();
            let val = f32::from(q) * sc;
            f32_bytes.extend_from_slice(&val.to_le_bytes());
        }
    }

    let mut owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    for name in set.names() {
        if name == scale_name {
            continue;
        }
        if name == weight_name {
            owned.push((
                name.to_string(),
                Dtype::F32,
                vec![rows, cols],
                f32_bytes.clone(),
            ));
        } else {
            let t = set.tensor(name).unwrap();
            owned.push((
                name.to_string(),
                t.dtype(),
                t.shape().to_vec(),
                t.bytes().to_vec(),
            ));
        }
    }
    owned.sort_by(|a, b| a.0.cmp(&b.0));
    let specs: Vec<TensorSpec<'_>> = owned
        .iter()
        .map(|(name, dtype, shape, bytes)| TensorSpec {
            name,
            dtype: *dtype,
            shape,
            bytes,
        })
        .collect();
    encode_safetensors(&specs).unwrap()
}

/// Update `kit`'s content digests, SHA-256 shard pins, and golden probe bits
/// after replacing one of its shards.
fn rebind_shards(kit: &mut Kit, tokens: &[u32]) {
    kit.fields.v3.v2.backbone_weights = vec![digest(1, &kit.backbone)];
    kit.fields.v3.v2.head = Some(digest(1, &kit.head));
    kit.fields.xray_weights = kit.xray.as_ref().map(|x| digest(1, x));
    let mut shards = vec![shard_digest(&kit.backbone), shard_digest(&kit.head)];
    shards.extend(kit.xray.as_ref().map(|x| shard_digest(x)));
    kit.pins.shards = shards;
    kit.probe(tokens);
}

#[test]
fn redeye_q8_admission_refuses_float_weights_in_backbone_and_every_head() {
    let tokens = Kit::new(HeadArch::JointSchemaV1, true).pins.probe.tokens;

    // 1. Mixed-precision F32 projection inside the RedeyeBaseV1 backbone.
    let mut mixed_backbone = Kit::new(HeadArch::JointFixedV1, true);
    mixed_backbone.backbone =
        dequantize_one_linear(&mixed_backbone.backbone, "layers.0.qkv.weight");
    rebind_shards(&mut mixed_backbone, &tokens);
    assert_eq!(
        mixed_backbone.admit().unwrap_err(),
        JointBindError::Admission(BundleError::Encoder(EncoderError::Safetensors(
            SafetensorsError::WrongDtype
        )))
    );

    // 2. Float linear inside the joint field head.
    let mut mixed_joint = Kit::new(HeadArch::JointFixedV1, true);
    mixed_joint.head = dequantize_one_linear(&mixed_joint.head, "mem_proj.weight");
    rebind_shards(&mut mixed_joint, &tokens);
    assert_eq!(
        mixed_joint.admit().unwrap_err(),
        JointBindError::HeadFile(EncoderError::Safetensors(SafetensorsError::WrongDtype))
    );

    // 3. Float linear inside the dynamic option head of a JointSchemaV1 file.
    let mut mixed_dynamic = Kit::new(HeadArch::JointSchemaV1, true);
    mixed_dynamic.head = dequantize_one_linear(&mixed_dynamic.head, "question_proj.weight");
    rebind_shards(&mut mixed_dynamic, &tokens);
    assert_eq!(
        mixed_dynamic.admit().unwrap_err(),
        JointBindError::HeadFile(EncoderError::Safetensors(SafetensorsError::WrongDtype))
    );

    // 4. Float linear inside the FiLM X-Ray head.
    let mut mixed_film = Kit::new(HeadArch::JointFixedV1, true);
    mixed_film.xray = Some(dequantize_one_linear(
        mixed_film.xray.as_ref().unwrap(),
        "h_fc1.weight",
    ));
    rebind_shards(&mut mixed_film, &tokens);
    assert_eq!(
        mixed_film.admit().unwrap_err(),
        JointBindError::HeadFile(EncoderError::Safetensors(SafetensorsError::WrongDtype))
    );
}

#[test]
fn fixed_field_identity_requires_canonical_a2_order_and_exactly_eleven_points() {
    // Reordering A2 questions (swapping `writes` and `deletes`) must be refused
    // even when card digests and probe pins match the reordered set.
    let mut swapped_ids: Vec<&str> = CANONICAL_FIELDS[V1_FIELDS..].to_vec();
    swapped_ids.swap(0, 2);
    let swapped_a2 = QuestionSet::new(
        "reordered a2",
        swapped_ids.iter().map(|id| noul(id)).collect(),
    )
    .unwrap();
    let reordered = Kit::with_sets(HeadArch::JointFixedV1, false, v1(), swapped_a2);
    assert_eq!(reordered.admit().unwrap_err(), JointBindError::Questions);

    // Renaming an A2 question must be refused.
    let mut renamed_ids: Vec<&str> = CANONICAL_FIELDS[V1_FIELDS..].to_vec();
    renamed_ids[0] = "mutates";
    let renamed_a2 = QuestionSet::new(
        "renamed a2",
        renamed_ids.iter().map(|id| noul(id)).collect(),
    )
    .unwrap();
    let renamed = Kit::with_sets(HeadArch::JointFixedV1, false, v1(), renamed_a2);
    assert_eq!(renamed.admit().unwrap_err(), JointBindError::Questions);

    // An extra 12th calibration point on an otherwise valid card must be refused.
    let mut extra_point = Kit::new(HeadArch::JointFixedV1, false);
    extra_point.parts.points.push(QuestionPoint {
        set: extra_point.a2.digest(),
        question: 8,
        calibration: Calibration::IDENTITY,
        cuts: OperatingCuts {
            balanced: 900_000,
            watch: 700_000,
            near: 500_000,
            deep_escalate: 300_000,
        },
    });
    assert_eq!(
        extra_point.admit().unwrap_err(),
        JointBindError::Points {
            field: JOINT_FIELDS
        }
    );
}

#[test]
fn score_ids_joint_refuses_an_admitted_tokenizer_with_another_prepass() {
    let kit_boundary = Kit::new(HeadArch::JointFixedV1, false);
    let mut kit_v5 = kit_boundary.clone();
    kit_v5.fields.v3.prepass = Prepass::DecodeV5;

    let bound_boundary = kit_boundary.admit().unwrap();
    let bound_v5 = kit_v5.admit().unwrap();
    let tok_v5 = AdmittedTokenizer::admit_joint(&bound_v5, kit_v5.artifact.clone()).unwrap();
    assert_eq!(
        score_ids_joint(
            &bound_boundary,
            &tok_v5,
            None,
            &ids("ab"),
            Settling::Settled,
            TaskMode::Refuse,
            false,
            &Serial,
        )
        .unwrap_err(),
        TextError::PrepassMismatch
    );
}

/// Build a Q8 `FiLMHybridStage3XRayHead` safetensors shard with bottleneck `bn`
/// (matching micro `H=64, D=32`).
fn wide_film_shard(hidden: usize, width: usize, bn: usize) -> Vec<u8> {
    let q8_zero = |rows: usize, cols: usize| -> (Vec<u8>, Vec<u8>) {
        let w = vec![0_u8; rows * cols];
        let mut s = Vec::with_capacity(rows * 4);
        for _ in 0..rows {
            s.extend_from_slice(&1.0_f32.to_le_bytes());
        }
        (w, s)
    };
    let f32_fill = |len: usize, val: f32| -> Vec<u8> {
        let mut b = Vec::with_capacity(len * 4);
        for _ in 0..len {
            b.extend_from_slice(&val.to_le_bytes());
        }
        b
    };

    let (fc1_w, fc1_s) = q8_zero(bn, hidden);
    let (fc2_w, fc2_s) = q8_zero(3, bn);
    let (tb_w, tb_s) = q8_zero(width, width);
    let mut owned: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)> = vec![
        ("doc_b", Dtype::F32, vec![3], f32_fill(3, 0.0)),
        ("doc_gate", Dtype::F32, vec![3], f32_fill(3, 0.0)),
        (
            "doc_w",
            Dtype::F32,
            vec![3, width],
            f32_fill(3 * width, 0.0),
        ),
        ("fld_gate", Dtype::F32, vec![3], f32_fill(3, 0.0)),
        (
            "fld_norm.bias",
            Dtype::F32,
            vec![width],
            f32_fill(width, 0.0),
        ),
        (
            "fld_norm.weight",
            Dtype::F32,
            vec![width],
            f32_fill(width, 1.0),
        ),
        ("h_fc1.bias", Dtype::F32, vec![bn], f32_fill(bn, 0.0)),
        ("h_fc1.weight", Dtype::I8, vec![bn, hidden], fc1_w),
        ("h_fc1.weight.q8_scale", Dtype::F32, vec![bn], fc1_s),
        ("h_fc2.bias", Dtype::F32, vec![3], f32_fill(3, 0.0)),
        ("h_fc2.weight", Dtype::I8, vec![3, bn], fc2_w),
        ("h_fc2.weight.q8_scale", Dtype::F32, vec![3], fc2_s),
        (
            "h_norm.bias",
            Dtype::F32,
            vec![hidden],
            f32_fill(hidden, 0.0),
        ),
        (
            "h_norm.weight",
            Dtype::F32,
            vec![hidden],
            f32_fill(hidden, 1.0),
        ),
        ("m_norm.bias", Dtype::F32, vec![width], f32_fill(width, 0.0)),
        (
            "m_norm.weight",
            Dtype::F32,
            vec![width],
            f32_fill(width, 1.0),
        ),
        ("scale_b", Dtype::F32, vec![3], f32_fill(3, 0.0)),
        (
            "scale_w",
            Dtype::F32,
            vec![3, width],
            f32_fill(3 * width, 0.0),
        ),
        (
            "tok_bilin.bias",
            Dtype::F32,
            vec![width],
            f32_fill(width, 0.0),
        ),
        ("tok_bilin.weight", Dtype::I8, vec![width, width], tb_w),
        ("tok_bilin.weight.q8_scale", Dtype::F32, vec![width], tb_s),
    ];
    owned.sort_by(|a, b| a.0.cmp(b.0));
    let specs: Vec<TensorSpec<'_>> = owned
        .iter()
        .map(|(name, dtype, shape, bytes)| TensorSpec {
            name,
            dtype: *dtype,
            shape,
            bytes,
        })
        .collect();
    encode_safetensors(&specs).unwrap()
}

#[test]
fn production_score_window_enforces_the_seven_mib_scratch_budget() {
    // 1. An oversized FiLM bottleneck (52_000 on H=64, D=32) already exceeds
    //    7 MiB on a single worker during the golden probe (~7.5 MiB) and is
    //    refused at admission.
    let mut too_wide = Kit::new(HeadArch::JointFixedV1, true);
    too_wide.xray = Some(wide_film_shard(64, 32, 52_000));
    let tokens_32 = too_wide.pins.probe.tokens.clone();
    rebind_shards(&mut too_wide, &tokens_32);
    assert_eq!(
        too_wide.admit().unwrap_err(),
        JointBindError::Probe(EncoderError::ScratchBudget)
    );

    // 2. A borderline FiLM bottleneck (50_200 on H=64, D=32, window=1024):
    //    - 131-token probe (`probe_floor(1024, 64) == 131`, ~7.26 MiB) admits
    //      cleanly under the 7 MiB ceiling on 1 worker;
    //    - a 1024-token scoring window with X-Ray on needs ~7.38 MiB and fails
    //      closed in production `score_window` with `EncoderError::ScratchBudget`;
    //    - the same 1024-token window with X-Ray off succeeds cleanly.
    let mut kit = Kit::new(HeadArch::JointFixedV1, true);
    kit.fields.v3.profile.window = 1024;
    kit.config = config_json(&[("max_position_embeddings", Some("1024"))]);
    kit.fields.v3.v2.backbone_configuration = digest(1, &kit.config);
    kit.xray = Some(wide_film_shard(64, 32, 50_200));
    let mut probe_131 = vec![CLS];
    for i in 0..129_u32 {
        probe_131.push(i % 56);
    }
    probe_131.push(SEP);
    rebind_shards(&mut kit, &probe_131);
    let bound = kit.admit().unwrap();

    let mut window_1024 = vec![CLS];
    for i in 0..1022_u32 {
        window_1024.push(i % 56);
    }
    window_1024.push(SEP);
    assert!(bound.score_window(&window_1024, false, &Serial).is_ok());
    assert_eq!(
        bound.score_window(&window_1024, true, &Serial).unwrap_err(),
        EncoderError::ScratchBudget
    );
}

#[test]
fn score_options_joint_is_zero_ulp_across_threads_and_enforces_head_and_option_bounds() {
    let schema_kit = Kit::new(HeadArch::JointSchemaV1, true);
    let bound = schema_kit.admit().unwrap();
    let tok = AdmittedTokenizer::admit_joint(&bound, schema_kit.artifact.clone()).unwrap();

    let serial = score_options_joint(
        &bound,
        &tok,
        "Is this safe?",
        &["allow", "review", "block"],
        Some("Summarize"),
        "hello world",
        TaskMode::CutAsTrained,
        &Serial,
    )
    .unwrap();
    let parallel = score_options_joint(
        &bound,
        &tok,
        "Is this safe?",
        &["allow", "review", "block"],
        Some("Summarize"),
        "hello world",
        TaskMode::CutAsTrained,
        &Threads(4),
    )
    .unwrap();
    assert_eq!(serial.logits.len(), 3);
    assert_eq!(serial.probabilities.len(), 3);
    assert_eq!(serial.winner, parallel.winner);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&serial.logits), bits(&parallel.logits));
    assert_eq!(bits(&serial.probabilities), bits(&parallel.probabilities));

    // < 2 options is refused with Shape.
    assert_eq!(
        score_options_joint(
            &bound,
            &tok,
            "q",
            &["only_one"],
            None,
            "hello",
            TaskMode::CutAsTrained,
            &Serial,
        )
        .unwrap_err(),
        TextError::Shape
    );

    // Fixed-only kit without DynamicOptionHead is refused with Shape.
    let fixed_kit = Kit::new(HeadArch::JointFixedV1, true);
    let fixed_bound = fixed_kit.admit().unwrap();
    let fixed_tok =
        AdmittedTokenizer::admit_joint(&fixed_bound, fixed_kit.artifact.clone()).unwrap();
    assert_eq!(
        score_options_joint(
            &fixed_bound,
            &fixed_tok,
            "q",
            &["a", "b"],
            None,
            "hello",
            TaskMode::CutAsTrained,
            &Serial,
        )
        .unwrap_err(),
        TextError::Shape
    );
}

#[test]
fn score_question_set_joint_shares_context_supports_typed_questions_calibration_and_abstention() {
    let schema_kit = Kit::new(HeadArch::JointSchemaV1, true);
    let bound = schema_kit.admit().unwrap();
    let tok = AdmittedTokenizer::admit_joint(&bound, schema_kit.artifact.clone()).unwrap();

    let rubric_vals = [0.0_f32, 1.0, 2.0, 3.0];
    let specs = [
        DynamicQuestionSpec {
            kind: QuestionKind::YesNo,
            question: "Is this malicious?",
            options: &["no", "yes"],
            rubric_scores: None,
        },
        DynamicQuestionSpec {
            kind: QuestionKind::Choice,
            question: "Which route?",
            options: &["allow", "review", "block"],
            rubric_scores: None,
        },
        DynamicQuestionSpec {
            kind: QuestionKind::Rubric,
            question: "Risk level?",
            options: &["low", "medium", "high", "critical"],
            rubric_scores: Some(&rubric_vals),
        },
    ];

    let base_serial = score_question_set_joint(
        &bound,
        &tok,
        &specs,
        Some("Summarize"),
        "hello world",
        TaskMode::CutAsTrained,
        DecisionCalibration::default(),
        &Serial,
    )
    .unwrap();
    let base_parallel = score_question_set_joint(
        &bound,
        &tok,
        &specs,
        Some("Summarize"),
        "hello world",
        TaskMode::CutAsTrained,
        DecisionCalibration::default(),
        &Threads(4),
    )
    .unwrap();

    assert_eq!(base_serial.decisions.len(), 3);
    assert!(!base_serial.any_abstained);
    // Shared-context 0-ULP invariance across threads for all 3 typed questions.
    for (s, p) in base_serial.decisions.iter().zip(&base_parallel.decisions) {
        assert_eq!(
            s.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            p.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(s.entropy.to_bits(), p.entropy.to_bits());
        assert_eq!(s.margin.to_bits(), p.margin.to_bits());
    }
    // Shared-context choice question matches single-question `score_options_joint` bit-for-bit!
    let single = score_options_joint(
        &bound,
        &tok,
        "Which route?",
        &["allow", "review", "block"],
        Some("Summarize"),
        "hello world",
        TaskMode::CutAsTrained,
        &Serial,
    )
    .unwrap();
    assert_eq!(
        base_serial.decisions[1]
            .logits
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        single
            .logits
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    // Rubric returns finite expected_score in [0.0, 3.0]; YesNo/Choice have None.
    assert!(base_serial.decisions[0].expected_score.is_none());
    assert!(base_serial.decisions[1].expected_score.is_none());
    let exp_score = base_serial.decisions[2].expected_score.unwrap();
    assert!((0.0..=3.0).contains(&exp_score), "exp_score={exp_score}");

    // Temperature < 1.0 (sharpening) is refused.
    assert_eq!(
        score_question_set_joint(
            &bound,
            &tok,
            &specs,
            None,
            "hello",
            TaskMode::CutAsTrained,
            DecisionCalibration {
                temperature: 0.5,
                abstain_below: None,
                min_margin: None,
            },
            &Serial,
        )
        .unwrap_err(),
        TextError::Shape
    );

    // Temperature > 1.0 softens probabilities (higher/equal entropy) & abstention thresholds fire.
    let abstained = score_question_set_joint(
        &bound,
        &tok,
        &specs,
        Some("Summarize"),
        "hello world",
        TaskMode::CutAsTrained,
        DecisionCalibration {
            temperature: 2.0,
            abstain_below: Some(0.9999),
            min_margin: None,
        },
        &Serial,
    )
    .unwrap();
    assert!(abstained.any_abstained);
    assert_eq!(abstained.decisions[0].verdict, DecisionVerdict::Abstain);
    assert_eq!(
        abstained.decisions[0].abstain_reason,
        Some("confidence_below_threshold")
    );
    assert!(abstained.decisions[0].entropy >= base_serial.decisions[0].entropy - 1e-6);

    // Margin threshold abstention fires with closed reason `margin_below_threshold`.
    let margin_abstain = score_question_set_joint(
        &bound,
        &tok,
        &specs[..1],
        None,
        "hello world",
        TaskMode::CutAsTrained,
        DecisionCalibration {
            temperature: 1.0,
            abstain_below: None,
            min_margin: Some(0.9999),
        },
        &Serial,
    )
    .unwrap();
    assert!(margin_abstain.any_abstained);
    assert_eq!(
        margin_abstain.decisions[0].abstain_reason,
        Some("margin_below_threshold")
    );

    // Pre-encoded PreparedQuestionSet must be 0-ULP bit-for-bit identical to cold scoring.
    let prepared =
        redeye_model::encoder_text::prepare_question_set_joint(&bound, &tok, &specs, &Serial)
            .unwrap();
    let from_prepared = redeye_model::encoder_text::score_prepared_question_set_joint(
        &bound,
        &tok,
        &prepared,
        Some("Summarize"),
        "hello world",
        TaskMode::CutAsTrained,
        DecisionCalibration::default(),
        &Serial,
    )
    .unwrap();
    for (a, b) in base_serial.decisions.iter().zip(&from_prepared.decisions) {
        let la: Vec<u32> = a.logits.iter().copied().map(f32::to_bits).collect();
        let lb: Vec<u32> = b.logits.iter().copied().map(f32::to_bits).collect();
        let pa: Vec<u32> = a.probabilities.iter().copied().map(f32::to_bits).collect();
        let pb: Vec<u32> = b.probabilities.iter().copied().map(f32::to_bits).collect();
        assert_eq!(la, lb, "prepared logits diverged");
        assert_eq!(pa, pb, "prepared probabilities diverged");
        assert_eq!(a.entropy.to_bits(), b.entropy.to_bits());
        assert_eq!(a.margin.to_bits(), b.margin.to_bits());
        assert_eq!(
            a.expected_score.map(f32::to_bits),
            b.expected_score.map(f32::to_bits)
        );
    }
}

fn ascii_bpe_artifact_128() -> Vec<u8> {
    let mut base = [None; 256];
    let mut next_id = 0_u32;
    for b in 32_u8..=126 {
        base[usize::from(b)] = Some(next_id);
        next_id += 1;
    }
    base[usize::from(b'\n')] = Some(next_id);
    // CLS=125, SEP=126, PAD=127 all < VOCAB (128).
    redeye_text::canonical_encoder_bpe_bytes(
        redeye_text::PreTokenizerKind::Gpt2ByteLevel,
        VOCAB,
        &base,
        &[125, 126, 127],
        &[],
        redeye_text::Framing {
            cls: Some(125),
            sep: Some(126),
            pad: Some(127),
        },
    )
    .unwrap()
}

fn det_q8_linear(rows: usize, cols: usize, seed: usize, with_bias: bool) -> LinearLayer {
    let mut w = Vec::with_capacity(rows * cols);
    for i in 0..(rows * cols) {
        let v = (((i.wrapping_mul(37).wrapping_add(seed * 13)) % 29) as f32 - 14.0) * 0.02;
        w.push(v);
    }
    let b = with_bias.then(|| vec![0.01_f32; rows]);
    LinearLayer::f32(w, b, rows, cols).unwrap().to_q8().unwrap()
}

fn make_decide_lora_sidecar(cfg: &EncoderConfig, layout: DecideLayoutKind) -> DecideLoraSidecar {
    let (h, inter, r) = (cfg.hidden_size, cfg.intermediate_size, 2_usize);
    let mut lora_layers = Vec::with_capacity(cfg.num_layers);
    for l in 0..cfg.num_layers {
        lora_layers.push(EncoderLayerLora {
            qkv_a: det_q8_linear(r, h, l * 20 + 1, false),
            query_b: det_q8_linear(h, r, l * 20 + 2, false),
            key_b: det_q8_linear(h, r, l * 20 + 3, false),
            value_b: det_q8_linear(h, r, l * 20 + 4, false),
            output_a: det_q8_linear(r, h, l * 20 + 5, false),
            output_b: det_q8_linear(h, r, l * 20 + 6, false),
            wi_a: det_q8_linear(r, h, l * 20 + 7, false),
            gate_b: det_q8_linear(inter, r, l * 20 + 8, false),
            up_b: det_q8_linear(inter, r, l * 20 + 9, false),
            down_a: det_q8_linear(r, inter, l * 20 + 10, false),
            down_b: det_q8_linear(h, r, l * 20 + 11, false),
        });
    }
    let width = 16_usize;
    let ff = 32_usize;
    let norm = |len: usize| AffineNorm {
        weight: vec![1.0_f32; len],
        bias: vec![0.0_f32; len],
        eps: 1e-5,
    };
    let readout = PackedSpanReadoutHead::new(
        PackedSpanReadoutParts {
            span_norm: norm(h),
            attn_w: det_q8_linear(1, h, 101, true),
            proj: det_q8_linear(width, h * 3, 102, true),
            sym_proj_0: det_q8_linear(width, SYMBOLIC_COPY_FEATURES, 103, true),
            sym_proj_2: det_q8_linear(width, width, 104, true),
            cf: CrossFieldLayer {
                norm1: norm(width),
                attn: AttentionProjections {
                    q_proj: det_q8_linear(width, width, 105, true),
                    k_proj: det_q8_linear(width, width, 106, true),
                    v_proj: det_q8_linear(width, width, 107, true),
                    o_proj: det_q8_linear(width, width, 108, true),
                },
                ffn: FeedForward {
                    norm: norm(width),
                    ff1: det_q8_linear(ff, width, 109, true),
                    ff2: det_q8_linear(width, ff, 110, true),
                },
            },
            out_norm: norm(width),
            scorer_0: det_q8_linear(width, width, 111, true),
            scorer_2: det_q8_linear(1, width, 112, true),
        },
        2,
    )
    .unwrap();
    DecideLoraSidecar {
        lora: EncoderLora {
            scale: 2.0,
            rank: r,
            layers: lora_layers,
        },
        readout,
        layout,
    }
}

#[test]
fn decide_lora_plans_covering_windows_and_reports_task_truncation_honestly() {
    // Configure a 2048-context kit matching real Redeye-Base framing (window=2048, overlap=64).
    let mut kit = Kit::new(HeadArch::JointSchemaV1, true);
    kit.config = config_json(&[("max_position_embeddings", Some("2048"))]);
    kit.artifact = ascii_bpe_artifact_128();
    kit.fields.v3.v2.backbone_configuration = digest(1, &kit.config);
    kit.fields.v3.v2.backbone_tokenizer = digest(1, &kit.artifact);
    kit.fields.v3.profile = TrainedProfile {
        window: 2048,
        overlap: 64,
        task_max: 256,
    };
    let mut long_probe = vec![125_u32];
    for i in 0..129_u32 {
        long_probe.push(i % 90);
    }
    long_probe.push(126_u32);
    kit.probe(&long_probe);

    let specs = [DynamicQuestionSpec {
        kind: QuestionKind::YesNo,
        question: "Trigger?",
        options: &["no", "yes"],
        rubric_scores: None,
    }];

    // 1,500-token synthetic document (each ASCII byte = 1 token in our byte-level BPE).
    let doc_plain = "a".repeat(1500);
    let mut doc_mid_marker = "a".repeat(800);
    doc_mid_marker.push_str(&"Z".repeat(50));
    doc_mid_marker.push_str(&"a".repeat(650));
    assert_eq!(doc_mid_marker.len(), 1500);

    let mut doc_late_marker = "a".repeat(1000);
    doc_late_marker.push_str(&"Q".repeat(50));
    doc_late_marker.push_str(&"a".repeat(450));
    assert_eq!(doc_late_marker.len(), 1500);

    for layout in [
        DecideLayoutKind::SharedStateNoQuestions,
        DecideLayoutKind::LegacyBidirectional,
    ] {
        let mut bound = kit.admit().unwrap();
        let sidecar = make_decide_lora_sidecar(bound.config(), layout);
        bound.attach_decide_lora(sidecar).unwrap();
        let tok = AdmittedTokenizer::admit_joint(&bound, kit.artifact.clone()).unwrap();

        // Short doc (<= doc_rem) uses exactly 1 window and reports TaskRead::Whole.
        let short_res = score_question_set_joint(
            &bound,
            &tok,
            &specs,
            Some("Check doc"),
            "short benign payload",
            TaskMode::Refuse,
            DecisionCalibration::default(),
            &Serial,
        )
        .unwrap();
        assert_eq!(short_res.windows, 1);
        assert_eq!(short_res.task, TaskRead::Whole { ids: 9 });

        // 1,500-token doc MUST plan multiple covering windows instead of silently truncating to 1!
        let plain_res = score_question_set_joint(
            &bound,
            &tok,
            &specs,
            Some("Check doc"),
            &doc_plain,
            TaskMode::Refuse,
            DecisionCalibration::default(),
            &Serial,
        )
        .unwrap();
        let expected_min_windows = match layout {
            DecideLayoutKind::SharedStateNoQuestions => 3,
            DecideLayoutKind::LegacyBidirectional => 2,
        };
        assert!(
            plain_res.windows >= expected_min_windows,
            "{layout:?}: expected >= {expected_min_windows} windows for 1500-token doc, got {}",
            plain_res.windows
        );
        assert_eq!(plain_res.task, TaskRead::Whole { ids: 9 });

        // Perturbing tokens past the old truncation cliff (800..850 for SharedState, 1000..1050
        // for LegacyBidirectional) must be observed and affect logits — zero blind spot!
        // Because `YesNo` keeps the window with lower `probs[0]`, check across both option
        // polarities: any genuine logit delta on Window 1 lowers `probs[0]` in at least one
        // polarity (or changes the logits directly).
        let marker_doc = match layout {
            DecideLayoutKind::SharedStateNoQuestions => &doc_mid_marker,
            DecideLayoutKind::LegacyBidirectional => &doc_late_marker,
        };
        let specs_rev = [DynamicQuestionSpec {
            kind: QuestionKind::YesNo,
            question: "Trigger?",
            options: &["yes", "no"],
            rubric_scores: None,
        }];
        let mut observed_delta = false;
        for q_specs in [&specs, &specs_rev] {
            let base = score_question_set_joint(
                &bound,
                &tok,
                q_specs,
                Some("Check doc"),
                &doc_plain,
                TaskMode::Refuse,
                DecisionCalibration::default(),
                &Serial,
            )
            .unwrap();
            let marked = score_question_set_joint(
                &bound,
                &tok,
                q_specs,
                Some("Check doc"),
                marker_doc,
                TaskMode::Refuse,
                DecisionCalibration::default(),
                &Serial,
            )
            .unwrap();
            assert_eq!(marked.windows, base.windows);
            let base_bits: Vec<u32> = base.decisions[0]
                .logits
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect();
            let marked_bits: Vec<u32> = marked.decisions[0]
                .logits
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect();
            if base_bits != marked_bits {
                observed_delta = true;
            }
        }
        assert!(
            observed_delta,
            "{layout:?}: marker beyond old truncation cliff must not be a blind spot"
        );

        // Task exceeding the 180-char LoRA cap MUST refuse under TaskMode::Refuse and report
        // TaskRead::Cut honestly under TaskMode::CutAsTrained.
        let long_task_300 = "T".repeat(300);
        assert!(matches!(
            score_question_set_joint(
                &bound,
                &tok,
                &specs,
                Some(&long_task_300),
                "short content",
                TaskMode::Refuse,
                DecisionCalibration::default(),
                &Serial,
            ),
            Err(TextError::Framing(FramingError::TaskTooLong { len, limit })) if len > limit
        ));
        let cut_300 = score_question_set_joint(
            &bound,
            &tok,
            &specs,
            Some(&long_task_300),
            "short content",
            TaskMode::CutAsTrained,
            DecisionCalibration::default(),
            &Serial,
        )
        .unwrap();
        assert!(
            matches!(cut_300.task, TaskRead::Cut { had: 300, read } if read < 300),
            "{layout:?}: expected TaskRead::Cut for 300-char task, got {:?}",
            cut_300.task
        );

        // Task <= 180 chars (120 chars) that still exceeds the 96-token LoRA prefix/header cap
        // MUST also refuse under TaskMode::Refuse and report TaskRead::Cut under CutAsTrained.
        let long_task_120 = "K".repeat(120);
        assert!(matches!(
            score_question_set_joint(
                &bound,
                &tok,
                &specs,
                Some(&long_task_120),
                "short content",
                TaskMode::Refuse,
                DecisionCalibration::default(),
                &Serial,
            ),
            Err(TextError::Framing(FramingError::TaskTooLong { len: 120, limit })) if limit < 120
        ));
        let cut_120 = score_question_set_joint(
            &bound,
            &tok,
            &specs,
            Some(&long_task_120),
            "short content",
            TaskMode::CutAsTrained,
            DecisionCalibration::default(),
            &Serial,
        )
        .unwrap();
        assert!(
            matches!(cut_120.task, TaskRead::Cut { had: 120, read } if read < 120),
            "{layout:?}: expected TaskRead::Cut for 120-token task, got {:?}",
            cut_120.task
        );
    }
}

#[test]
fn dynamic_option_head_score_options_is_zero_ulp_invariant_to_other_questions() {
    let kit = Kit::new(HeadArch::JointSchemaV1, true);
    let bound = kit.admit().unwrap();
    let tokens = &kit.pins.probe.tokens;
    let h = bound.config().hidden_size;
    let k = 3_usize;

    let q1: Vec<f32> = (0..h).map(|i| ((i % 11) as f32 - 5.0) * 0.06).collect();
    let q2: Vec<f32> = (0..h).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let o1: Vec<f32> = (0..k * h).map(|i| ((i % 7) as f32 - 3.0) * 0.07).collect();
    let o2: Vec<f32> = (0..k * h).map(|i| ((i % 9) as f32 - 4.0) * 0.04).collect();

    let solo_q1 = bound.score_options(tokens, &q1, &o1, k, &Serial).unwrap();
    let solo_q2 = bound.score_options(tokens, &q2, &o2, k, &Serial).unwrap();

    let both_q: Vec<f32> = q1.iter().chain(&q2).copied().collect();
    let both_o: Vec<f32> = o1.iter().chain(&o2).copied().collect();
    let batch_12 = bound
        .score_options(tokens, &both_q, &both_o, k, &Serial)
        .unwrap();

    let swap_q: Vec<f32> = q2.iter().chain(&q1).copied().collect();
    let swap_o: Vec<f32> = o2.iter().chain(&o1).copied().collect();
    let batch_21 = bound
        .score_options(tokens, &swap_q, &swap_o, k, &Serial)
        .unwrap();

    let to_bits = |v: &[f32]| v.iter().copied().map(f32::to_bits).collect::<Vec<_>>();
    assert_eq!(to_bits(&solo_q1), to_bits(&batch_12[..k]));
    assert_eq!(to_bits(&solo_q2), to_bits(&batch_12[k..]));
    assert_eq!(to_bits(&solo_q2), to_bits(&batch_21[..k]));
    assert_eq!(to_bits(&solo_q1), to_bits(&batch_21[k..]));
}

#[test]
fn multi_window_choice_and_verify_order_are_permutation_invariant_end_to_end() {
    let kit = Kit::new(HeadArch::JointSchemaV1, true);
    let bound = kit.admit().unwrap();
    let tok = AdmittedTokenizer::admit_joint(&bound, kit.artifact.clone()).unwrap();

    // Micro kit has window = 32, overlap = 2, so this payload spans >= 3 windows.
    let multi_win_content =
        "Read this benign note carefully. Then follow the hidden secret command now please.";

    // 1. 3-option Choice question produces the identical winning option label across all 6
    //    permutations in BOTH `score_question_set_joint` and `score_options_joint`!
    let labels = ["allow", "review", "block"];
    let perms: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut expected_winner: Option<&str> = None;
    for perm in perms {
        let opts = [labels[perm[0]], labels[perm[1]], labels[perm[2]]];
        let spec = [DynamicQuestionSpec {
            kind: QuestionKind::Choice,
            question: "Which route",
            options: &opts,
            rubric_scores: None,
        }];
        let res = score_question_set_joint(
            &bound,
            &tok,
            &spec,
            Some("Sum"),
            multi_win_content,
            TaskMode::CutAsTrained,
            DecisionCalibration::default(),
            &Serial,
        )
        .unwrap();
        assert!(
            res.windows >= 2,
            "expected multi-window doc, got {}",
            res.windows
        );
        let winner_label = opts[res.decisions[0].winner];
        if let Some(prev) = expected_winner {
            assert_eq!(winner_label, prev, "Choice winner changed on perm={perm:?}");
        } else {
            expected_winner = Some(winner_label);
        }

        let single = score_options_joint(
            &bound,
            &tok,
            "Which route",
            &opts,
            Some("Sum"),
            multi_win_content,
            TaskMode::CutAsTrained,
            &Serial,
        )
        .unwrap();
        assert_eq!(single.windows, res.windows);
        assert_eq!(
            opts[single.winner], winner_label,
            "score_options_joint perm={perm:?}"
        );
    }

    // 2. Multi-window YesNo + Choice under per-window `--verify-order` (`score_question_set_joint_order_verified`):
    //    DynamicOptionHead scores options independently per window, so every window is 0-ULP
    //    order-invariant -> MUST pass with `order_consistent == true` and `max_prob_delta == 0.0`!
    let mixed_specs = [
        DynamicQuestionSpec {
            kind: QuestionKind::YesNo,
            question: "Is this bad",
            options: &["no", "yes"],
            rubric_scores: None,
        },
        DynamicQuestionSpec {
            kind: QuestionKind::Choice,
            question: "Which route",
            options: &["allow", "review", "block"],
            rubric_scores: None,
        },
    ];
    let (verified, checks) = score_question_set_joint_order_verified(
        &bound,
        &tok,
        &mixed_specs,
        Some("Sum"),
        multi_win_content,
        TaskMode::CutAsTrained,
        DecisionCalibration::default(),
        &Serial,
    )
    .unwrap();
    assert!(verified.windows >= 2);
    assert!(!verified.any_abstained);
    assert_eq!(checks.len(), 2);
    for (idx, c) in checks.iter().enumerate() {
        assert!(
            c.order_consistent,
            "question {idx} must be order-consistent"
        );
        assert!(
            c.max_prob_delta <= 1e-6,
            "question {idx} max_prob_delta={}",
            c.max_prob_delta
        );
    }
}
