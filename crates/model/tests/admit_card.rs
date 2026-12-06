//! A version 3 encoder admitted from its card's own bytes and its bundle's
//! files alone (`admit_card`): the shard manifest, the golden probe, the
//! layout and the configuration all from the card and the file it pins, and
//! every refusal by name; the configuration file's reader, its three closed
//! groups and the released encoders' layout. Everything is made up
//! (`v3_fixture`).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::panic,
    reason = "fixtures and assertions"
)]

// The reference's fixtures, read in place from its tests: one copy.
#[allow(clippy::pedantic, reason = "the reference's fixtures, linted there")]
mod bundle_fixture;
mod v3_fixture;

use bundle_fixture::Gen;
use redeye_model::card::{
    CardBindError, CardError, EncoderPin, EncoderSets, MeasuredOn, ModelCard,
};
use redeye_model::encoder::EncoderModel;
use redeye_model::encoder_annotate::BindError;
use redeye_model::encoder_config::{
    ConfigError, ConfigKey, IGNORED_KEYS, LayoutError, probe_floor, read_configuration,
    released_heads,
};
use redeye_model::identity::{
    Framing, IdentityError, ModelDescriptionV2, ModelDescriptionV3, Prepass, TrainedProfile,
};
use redeye_model::tier::{EncoderTier, ModelFormat};
use v3_fixture::{
    BASE_KEYS, BASE_ROPE, HIDDEN, PROBE_TOKENS, PROFILE, Parts, WATCH, config, config_json,
    content, weights, world,
};

// --- admission from the card -----------------------------------------------------

#[test]
fn a_version_3_card_admits_its_bundle_from_its_own_pins() {
    let w = world();
    let parts = w.parts();
    let bound = w.admit(&parts).unwrap();
    let trained = bound.trained().unwrap();
    assert_eq!(trained.profile, PROFILE);
    assert_eq!(trained.prepass, Prepass::Boundary);
    assert_eq!(trained.framing, Framing::TaskLineContentLineShortLast);
    assert_eq!(trained.tokenizer, content(&parts.artifact));
    // The loader's own copy of the card's SHA-256 list, in order.
    assert_eq!(
        bound.encoder().shard_digests(),
        parts.pins.shards.as_slice()
    );
    assert_eq!(bound.encoder().head(0), Some(("v1", 3)));
    assert_eq!(bound.encoder().head(1), Some(("a2", 2)));
    // The configuration the loader read is the file's.
    assert_eq!(bound.encoder().config(), &config());
}

#[test]
fn a_version_2_card_is_refused_as_unpinned() {
    let w = world();
    let parts = w.parts();
    let card = ModelCard::new(
        ModelDescriptionV2::new(parts.fields.v2.clone()).unwrap(),
        "made-up-e",
        WATCH,
        w.thresholds(),
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let pin = EncoderPin {
        card: card.content_digest(),
        tier: EncoderTier::E150M,
    };
    assert_eq!(
        w.admit_bytes(&card.encode(), &pin, &parts, w.sets())
            .map(|_| ()),
        Err(BindError::Unpinned)
    );
}

#[test]
fn numbers_not_measured_on_redeye_q8_are_refused() {
    let w = world();
    for measured_on in [MeasuredOn::LabF32, MeasuredOn::LabQ8Mirror] {
        let mut parts = w.parts();
        parts.pins.measured_on = measured_on;
        assert_eq!(
            w.admit(&parts).map(|_| ()),
            Err(BindError::MeasuredOn),
            "{measured_on:?}"
        );
    }
}

#[test]
fn a_shard_whose_sha_256_is_not_the_cards_is_refused_by_its_place() {
    let w = world();
    for shard in 0..2 {
        let mut parts = w.parts();
        parts.pins.shards[shard][7] ^= 0x10;
        assert_eq!(
            w.admit(&parts).map(|_| ()),
            Err(BindError::ShardDigest { shard })
        );
    }
}

#[test]
fn a_probe_whose_bits_differ_is_refused_by_its_place() {
    let w = world();
    // v1's three values are places 0 to 2, a2's two are 3 and 4.
    for (head, value, place) in [(0, 1, 1), (1, 0, 3), (1, 1, 4)] {
        let mut parts = w.parts();
        parts.pins.probe.heads[head].bits[value] ^= 1;
        assert_eq!(
            w.admit(&parts).map(|_| ()),
            Err(BindError::ProbeBits { index: place }),
            "head {head} value {value}"
        );
    }
}

#[test]
fn a_probe_head_of_another_width_than_its_head_is_refused() {
    let w = world();
    let mut parts = w.parts();
    let v1 = w.v1.digest();
    let head = parts
        .pins
        .probe
        .heads
        .iter_mut()
        .find(|h| h.set == v1)
        .unwrap();
    head.bits.pop();
    assert_eq!(w.admit(&parts).map(|_| ()), Err(BindError::ProbeWidth));
}

/// The probe's floor, `min(window, 2 * sliding_window + 3)`: the made-up
/// file's `sliding_window` of 2 gives 7 under a window of 32. A probe of 7
/// ids is admitted and one of 6 is refused, each with the bits this model
/// gives it, so the floor is the only thing between them.
#[test]
fn a_probe_shorter_than_its_floor_is_refused_and_one_at_it_admitted() {
    let w = world();
    assert_eq!(probe_floor(PROFILE, 2), 7);
    let at = w.parts_probe(config_json(&[]), &PROBE_TOKENS[..7]);
    assert!(w.admit(&at).is_ok());
    let below = w.parts_probe(config_json(&[]), &PROBE_TOKENS[..6]);
    assert_eq!(
        w.admit(&below).map(|_| ()),
        Err(BindError::ProbeFloor {
            tokens: 6,
            floor: 7
        })
    );
    // Past the window, the floor is the window: a sliding window of 20 asks
    // 43 ids, more than the window of 32, so 31 ids are refused and a whole
    // window is not (this model's radius is 2, so its bits then differ).
    let wide = || config_json(&[("sliding_window", Some("20"))]);
    assert_eq!(probe_floor(PROFILE, 20), 32);
    let short: Vec<u32> = (0..31).map(|i| PROBE_TOKENS[i % 9]).collect();
    assert_eq!(
        w.admit(&w.parts_probe(wide(), &short)).map(|_| ()),
        Err(BindError::ProbeFloor {
            tokens: 31,
            floor: 32
        })
    );
    let whole: Vec<u32> = (0..32).map(|i| PROBE_TOKENS[i % 9]).collect();
    let got = w.admit(&w.parts_probe(wide(), &whole)).map(|_| ());
    assert!(matches!(got, Err(BindError::ProbeBits { .. })), "{got:?}");
}

#[test]
fn unpinned_malformed_card_bytes_are_refused_by_pin_before_decode() {
    let w = world();
    let parts = w.parts();
    let (bytes, pin) = w.card(&parts);
    let mut flipped = bytes;
    flipped[0] ^= 0xff;
    for bad in [b"" as &[u8], b"hostile-unpinned-bytes", flipped.as_slice()] {
        assert_eq!(
            w.admit_bytes(bad, &pin, &parts, w.sets()).map(|_| ()),
            Err(BindError::Card(CardBindError::CardDigest))
        );
    }
}

#[test]
fn an_unknown_prepass_or_framing_byte_in_the_cards_bytes_is_refused_by_name() {
    let w = world();
    let parts = w.parts();
    let (bytes, pin) = w.card(&parts);
    let description = ModelDescriptionV3::new(parts.fields.clone())
        .unwrap()
        .encode();
    let at = bytes
        .windows(description.len())
        .position(|piece| piece == description.as_slice())
        .unwrap();
    // The description ends with the pre-pass behind its length, three
    // four-byte numbers behind theirs, and the framing behind its length.
    let prepass = at + description.len() - 22;
    let framing = at + description.len() - 1;
    assert_eq!(bytes[prepass], Prepass::Boundary.byte());
    assert_eq!(bytes[framing], Framing::TaskLineContentLineShortLast.byte());
    for (place, refusal) in [
        (prepass, IdentityError::Prepass),
        (framing, IdentityError::Framing),
    ] {
        let mut changed = bytes.clone();
        changed[place] = 0x7f;
        let changed_pin = EncoderPin {
            card: content(&changed),
            tier: pin.tier,
        };
        assert_eq!(
            w.admit_bytes(&changed, &changed_pin, &parts, w.sets())
                .map(|_| ()),
            Err(BindError::CardBytes(CardError::Identity(refusal)))
        );
    }
}

#[test]
fn a_configuration_file_other_than_the_pinned_one_is_refused_before_it_is_read() {
    let w = world();
    let parts = w.parts();
    let (bytes, pin) = w.card(&parts);
    let mut other = parts.config.clone();
    other.push(b' ');
    let changed = Parts {
        config: other,
        ..w.parts()
    };
    assert_eq!(
        w.admit_bytes(&bytes, &pin, &changed, w.sets()).map(|_| ()),
        Err(BindError::Configuration(ConfigError::Digest))
    );
}

#[test]
fn every_value_the_layout_cannot_honour_is_refused_by_its_key() {
    let w = world();
    let unsupported = |key: ConfigKey| Err(BindError::Configuration(ConfigError::Unsupported(key)));
    let cases: [(&str, Option<&str>, Result<(), BindError>); 16] = [
        (
            "attention_bias",
            Some("true"),
            unsupported(ConfigKey::AttentionBias),
        ),
        ("mlp_bias", Some("true"), unsupported(ConfigKey::MlpBias)),
        (
            "hidden_act",
            Some(r#""gelu""#),
            unsupported(ConfigKey::HiddenAct),
        ),
        (
            "model_type",
            Some(r#""modernbert""#),
            unsupported(ConfigKey::ModelType),
        ),
        (
            "num_key_value_heads",
            Some("1"),
            unsupported(ConfigKey::NumKeyValueHeads),
        ),
        ("head_dim", Some("6"), unsupported(ConfigKey::HeadDim)),
        (
            "vocab_size",
            Some("64.0"),
            unsupported(ConfigKey::VocabSize),
        ),
        (
            "hidden_size",
            Some("-36"),
            unsupported(ConfigKey::HiddenSize),
        ),
        (
            "rms_norm_eps",
            Some("0"),
            unsupported(ConfigKey::RmsNormEps),
        ),
        (
            "layer_types",
            Some(r#"["sliding_attention", "full_attention"]"#),
            unsupported(ConfigKey::LayerTypes),
        ),
        (
            "layer_types",
            Some(r#"["sliding_attention", "chunked_attention", "full_attention"]"#),
            unsupported(ConfigKey::LayerTypes),
        ),
        (
            "rope_parameters",
            Some(
                r#"{"full_attention": {"rope_theta": 160000.0, "rope_type": "linear"}, "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}}"#,
            ),
            unsupported(ConfigKey::RopeParameters),
        ),
        (
            "rope_parameters",
            Some(r#"{"full_attention": {"rope_theta": 160000.0, "rope_type": "default"}}"#),
            unsupported(ConfigKey::RopeParameters),
        ),
        (
            "max_position_embeddings",
            Some("31"),
            unsupported(ConfigKey::MaxPositionEmbeddings),
        ),
        (
            "sliding_window",
            Some("0"),
            unsupported(ConfigKey::SlidingWindow),
        ),
        (
            "sliding_window",
            None,
            Err(BindError::Configuration(ConfigError::Missing(
                ConfigKey::SlidingWindow,
            ))),
        ),
    ];
    for (key, value, want) in cases {
        let parts = w.parts_with(config_json(&[(key, value)]));
        assert_eq!(w.admit(&parts).map(|_| ()), want, "{key} = {value:?}");
    }
    // A configuration that reads but is not the checkpoint's (a vocabulary of
    // 63 for a 64-row embedding) is the loader's refusal, not the reader's.
    let parts = w.parts_with(config_json(&[("vocab_size", Some("63"))]));
    let got = w.admit(&parts).map(|_| ());
    assert!(matches!(got, Err(BindError::Admission(_))), "{got:?}");
}

#[test]
fn a_key_outside_the_closed_lists_is_refused_naming_only_its_length() {
    let w = world();
    for (changes, len) in [
        (vec![("made_up_key", Some("1"))], "made_up_key".len()),
        (
            vec![("Model_type", Some(r#""ultrabert""#))],
            "Model_type".len(),
        ),
        // Longer than every key of the lists, by one byte and by many.
        (
            vec![("max_position_embeddings_", Some("1"))],
            "max_position_embeddings_".len(),
        ),
        (vec![("k".repeat(300).leak() as &str, Some("1"))], 300),
        (
            vec![(
                "rope_parameters",
                Some(
                    r#"{"full_attention": {"rope_theta": 160000.0, "rope_type": "default", "factor": 2}, "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}}"#,
                ),
            )],
            "factor".len(),
        ),
        (
            vec![(
                "rope_parameters",
                Some(
                    r#"{"full_attention": {"rope_theta": 160000.0, "rope_type": "default"}, "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}, "chunked": {}}"#,
                ),
            )],
            "chunked".len(),
        ),
    ] {
        let parts = w.parts_with(config_json(&changes));
        assert_eq!(
            w.admit(&parts).map(|_| ()),
            Err(BindError::Configuration(ConfigError::UnknownKey { len })),
            "{changes:?}"
        );
    }
}

/// The radius is the file's `sliding_window` unchanged
/// (`abs(q_idx - kv_idx) <= sliding_window`): in a sliding layer read from a
/// file of `sliding_window` 128, a token moves every query within 128 of it
/// and none at 129.
#[test]
fn a_sliding_window_of_128_reads_distance_128_and_not_129() {
    let w = world();
    let bytes = config_json(&[
        ("num_hidden_layers", Some("1")),
        ("layer_types", Some(r#"["sliding_attention"]"#)),
        ("sliding_window", Some("128")),
        ("max_position_embeddings", Some("300")),
    ]);
    let mut fields = w.parts().fields;
    fields.v2.backbone_configuration = content(&bytes);
    fields.profile = TrainedProfile {
        window: 300,
        overlap: 3,
        task_max: 4,
    };
    let read = read_configuration(&bytes, &fields).unwrap();
    assert_eq!(read.sliding_window, 128);
    let config = read.encoder;
    assert_eq!(config.layer_window_radii, vec![Some(128)]);
    let encoder = EncoderModel::new(config, weights(&mut Gen(0x00B0_0002), 1)).unwrap();
    let n = 260;
    let ids: Vec<u32> = (0..n).map(|i| (i % 50) as u32).collect();
    let before = encoder.forward_states(&ids).unwrap();
    for (at, moved) in [(0_usize, 0..=128_usize), (200, 72..=259)] {
        let mut other = ids.clone();
        other[at] = 60;
        let after = encoder.forward_states(&other).unwrap();
        let changed: Vec<usize> = (0..n)
            .filter(|&i| {
                let row = i * HIDDEN..(i + 1) * HIDDEN;
                before[row.clone()]
                    .iter()
                    .zip(&after[row])
                    .any(|(a, b)| a.to_bits() != b.to_bits())
            })
            .collect();
        assert_eq!(changed, moved.collect::<Vec<_>>(), "token {at}");
    }
}

#[test]
fn the_ignored_keys_are_ignored_by_name_and_each_may_be_absent() {
    let w = world();
    assert_eq!(IGNORED_KEYS.len(), 14);
    let none: Vec<(&str, Option<&str>)> = IGNORED_KEYS.iter().map(|(k, _)| (*k, None)).collect();
    let bare = w.parts_with(config_json(&none));
    assert!(w.admit(&bare).is_ok());
    for (key, _) in IGNORED_KEYS {
        let parts = w.parts_with(config_json(&[(
            key,
            Some(r#"{"anything": [1, "two", null]}"#),
        )]));
        assert!(w.admit(&parts).is_ok(), "{key}");
    }
    // Every key the file has is read or ignored by name: 16 read, 14 ignored.
    assert_eq!(ConfigKey::ALL.len() + IGNORED_KEYS.len(), BASE_KEYS.len());
    for (key, _) in BASE_KEYS {
        let read = ConfigKey::ALL.iter().any(|k| k.key() == key);
        let ignored = IGNORED_KEYS.iter().any(|(k, _)| *k == key);
        assert!(read != ignored, "{key}");
    }
}

#[test]
fn a_file_that_is_not_one_json_object_is_refused() {
    let w = world();
    let fields = w.parts().fields;
    let read = |bytes: &[u8]| {
        let mut f = fields.clone();
        f.v2.backbone_configuration = content(bytes);
        read_configuration(bytes, &f).map(|_| ())
    };
    let base = config_json(&[]);
    let text = String::from_utf8(base.clone()).unwrap();
    for bad in [
        String::new(),
        "[]".to_string(),
        format!("{text} {{}}"),
        text.replacen("\"model_type\"", "\"model_type\" \"x\"", 1),
        text.replacen(",\n  \"use_cache\"", "\n  \"use_cache\"", 1),
        text.replacen("1e-06", "1e-", 1),
        text.replacen("1e-06", "01", 1),
        text.replacen("\"silu\"", "\"si\u{1}lu\"", 1),
        text.replacen("\"silu\"", "\"si\\qlu\"", 1),
    ] {
        assert_eq!(read(bad.as_bytes()), Err(ConfigError::Syntax), "{bad:?}");
    }
    assert_eq!(
        read(
            text.replacen(
                "\"use_cache\": false",
                "\"use_cache\": false,\n  \"use_cache\": true",
                1
            )
            .as_bytes()
        ),
        Err(ConfigError::Duplicate)
    );
    let rope = |inner: &str| text.replacen(BASE_ROPE, inner, 1);
    for twice in [
        text.replacen(
            "\"model_type\": \"ultrabert\"",
            "\"model_type\": \"ultrabert\",\n  \"model_type\": \"ultrabert\"",
            1,
        ),
        rope(&BASE_ROPE.replacen(
            "\"sliding_attention\"",
            "\"full_attention\": {\"rope_theta\": 1.0, \"rope_type\": \"default\"}, \"sliding_attention\"",
            1,
        )),
        rope(&BASE_ROPE.replacen(
            "\"rope_theta\": 10000.0,",
            "\"rope_theta\": 10000.0, \"rope_theta\": 2.0,",
            1,
        )),
        rope(&BASE_ROPE.replacen(
            "\"rope_type\": \"default\"}}",
            "\"rope_type\": \"default\", \"rope_type\": \"default\"}}",
            1,
        )),
    ] {
        assert_ne!(twice, text);
        assert_eq!(read(twice.as_bytes()), Err(ConfigError::Duplicate), "{twice}");
    }
    // No length of its own: an ignored value of 20,000 bytes is read past.
    let long = text.replacen(
        "\"made_up.UltraBertModel\"",
        &format!("\"{}\"", "a".repeat(20_000)),
        1,
    );
    assert_eq!(read(long.as_bytes()), Ok(()));
    // Nesting: 4 levels are read (the ignored-keys test's values), a fifth is
    // deeper than any key of the closed lists holds a value.
    assert_eq!(
        read(
            text.replacen("\"made_up.UltraBertModel\"", "[[1]]", 1)
                .as_bytes()
        ),
        Err(ConfigError::Syntax)
    );
    // A read string longer than the longest one accepted is refused by its key.
    assert_eq!(
        read(
            text.replacen("\"silu\"", &format!("\"silu{}\"", "x".repeat(14)), 1)
                .as_bytes()
        ),
        Err(ConfigError::Unsupported(ConfigKey::HiddenAct))
    );
    // Escapes are read: the same file with `silu` spelled by escapes.
    assert_eq!(
        read(
            text.replacen("\"silu\"", "\"\\u0073il\\u0075\"", 1)
                .as_bytes()
        ),
        Ok(())
    );
    assert_eq!(read(&base), Ok(()));
}

#[test]
fn missing_rope_type_overflowing_numbers_and_config_prefixes_are_refused() {
    let w = world();
    let fields = w.parts().fields;
    let read = |bytes: &[u8]| {
        let mut f = fields.clone();
        f.v2.backbone_configuration = content(bytes);
        read_configuration(bytes, &f).map(|_| ())
    };
    // Missing rope_type inside rope_parameters (either layer type).
    for rope in [
        r#"{"full_attention": {"rope_theta": 160000.0}, "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}}"#,
        r#"{"full_attention": {"rope_theta": 160000.0, "rope_type": "default"}, "sliding_attention": {"rope_theta": 10000.0}}"#,
    ] {
        let parts = w.parts_with(config_json(&[("rope_parameters", Some(rope))]));
        assert_eq!(
            w.admit(&parts).map(|_| ()),
            Err(BindError::Configuration(ConfigError::Unsupported(
                ConfigKey::RopeParameters
            ))),
            "{rope}"
        );
    }
    // A number that overflows f32 to +inf is refused in positive_number by its key.
    let overflow_eps = w.parts_with(config_json(&[("rms_norm_eps", Some("1e40"))]));
    assert_eq!(
        w.admit(&overflow_eps).map(|_| ()),
        Err(BindError::Configuration(ConfigError::Unsupported(
            ConfigKey::RmsNormEps
        )))
    );
    // Even on an all-full-attention model where sliding_theta is unused in layer_rope_theta,
    // an overflowing sliding_attention.rope_theta is still refused by positive_number.
    let overflow_unused_rope = config_json(&[
        (
            "layer_types",
            Some(r#"["full_attention", "full_attention", "full_attention"]"#),
        ),
        (
            "rope_parameters",
            Some(
                r#"{"full_attention": {"rope_theta": 160000.0, "rope_type": "default"}, "sliding_attention": {"rope_theta": 1e40, "rope_type": "default"}}"#,
            ),
        ),
    ]);
    assert_eq!(
        read(&overflow_unused_rope),
        Err(ConfigError::Unsupported(ConfigKey::RopeParameters))
    );
    // Every proper prefix of a small valid configuration file is refused by a
    // named error, none is accepted, and none panics.
    let none: Vec<(&str, Option<&str>)> = IGNORED_KEYS.iter().map(|(k, _)| (*k, None)).collect();
    let minimal = config_json(&none);
    let trimmed = minimal.trim_ascii_end();
    assert_eq!(trimmed.last(), Some(&b'}'));
    assert_eq!(read(trimmed), Ok(()));
    for len in 0..trimmed.len() {
        let err = read(&trimmed[..len]).unwrap_err();
        assert!(
            err.name().starts_with("redeye-model-config-"),
            "prefix len {len}: {}",
            err.name()
        );
        assert_eq!(err, ConfigError::Syntax, "prefix len {len}");
    }
}

#[test]
fn sets_that_are_not_the_descriptions_are_refused_as_the_layouts() {
    let w = world();
    let parts = w.parts();
    let (bytes, pin) = w.card(&parts);
    let v1_only = EncoderSets {
        v1: &w.v1,
        a2: None,
    };
    assert_eq!(
        w.admit_bytes(&bytes, &pin, &parts, v1_only).map(|_| ()),
        Err(BindError::Layout(LayoutError::Sets))
    );
    // Counts must agree even when both directions of set containment pass:
    // a description naming `[v1]` against `EncoderSets { v1, a2: Some(v1) }`.
    let mut single = parts.fields.clone();
    single.v2.question_sets = vec![w.v1.digest()];
    let duplicate = EncoderSets {
        v1: &w.v1,
        a2: Some(&w.v1),
    };
    assert_eq!(released_heads(&single, duplicate), Err(LayoutError::Sets));
    // And a description naming `[v1, v1]` against `EncoderSets { v1, a2: Some(a2) }`.
    let mut doubled = parts.fields;
    doubled.v2.question_sets = vec![w.v1.digest(), w.v1.digest()];
    assert_eq!(released_heads(&doubled, w.sets()), Err(LayoutError::Sets));
}

#[test]
fn a_set_named_twice_cannot_stand_in_for_a_missing_set() {
    let w = world();
    let parts = w.parts();
    let (bytes, pin) = w.card(&parts);
    let duplicate = EncoderSets {
        v1: &w.v1,
        a2: Some(&w.v1),
    };
    assert_eq!(
        released_heads(&parts.fields, duplicate),
        Err(LayoutError::Sets)
    );
    assert_eq!(
        w.admit_bytes(&bytes, &pin, &parts, duplicate).map(|_| ()),
        Err(BindError::Layout(LayoutError::Sets))
    );
}

#[test]
fn a_format_other_than_the_multi_head_encoders_has_no_layout() {
    let w = world();
    let mut fields = w.parts().fields;
    assert!(released_heads(&fields, w.sets()).is_ok());
    for format in [ModelFormat::DecoderLoRA, ModelFormat::EncoderDynamicOption] {
        fields.v2.format = format;
        assert_eq!(
            released_heads(&fields, w.sets()).map(|_| ()),
            Err(LayoutError::Format),
            "{format:?}"
        );
    }
}

#[test]
fn every_new_refusal_has_its_own_name() {
    let names = [
        BindError::Unpinned.name(),
        BindError::MeasuredOn.name(),
        BindError::ProbeWidth.name(),
        BindError::ProbeFloor {
            tokens: 0,
            floor: 0,
        }
        .name(),
        BindError::ShardDigest { shard: 0 }.name(),
        BindError::ProbeBits { index: 0 }.name(),
        BindError::Layout(LayoutError::Format).name(),
        BindError::Layout(LayoutError::Sets).name(),
        ConfigError::Digest.name(),
        ConfigError::Syntax.name(),
        ConfigError::Duplicate.name(),
        ConfigError::UnknownKey { len: 0 }.name(),
        ConfigError::Missing(ConfigKey::HiddenAct).name(),
        ConfigError::Unsupported(ConfigKey::HiddenAct).name(),
    ];
    for (i, a) in names.iter().enumerate() {
        assert!(a.starts_with("redeye-model-"), "{a}");
        for b in &names[i + 1..] {
            assert_ne!(a, b);
        }
    }
}
