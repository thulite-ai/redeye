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

use redeye_model::card::{CardError, EncoderPin, MeasuredOn, calibrated_ppm, log_odds_to_ppm};
use redeye_model::encoder_config::ConfigError;
use redeye_model::encoder_joint::JointBindError;
use redeye_model::encoder_text::{AdmittedTokenizer, Settling, score_ids_joint};
use redeye_model::exec::Serial;
use redeye_model::framing::TaskMode;
use redeye_model::tier::{BackboneArch, EncoderTier, HeadArch, XRayHeadKind};

use b1_kit::{CLS, Kit, SEP, VOCAB, byte_id, config_json};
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
        card: redeye_core::hash::digest(1, bytes),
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
    // min(32, 2 * 2 + 3) = 7 ids.
    let mut short = kit.clone();
    short.probe(&[CLS, 3, 4, 5, 6, SEP]);
    assert_eq!(
        short.admit().unwrap_err(),
        JointBindError::ProbeFloor {
            tokens: 6,
            floor: 7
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
