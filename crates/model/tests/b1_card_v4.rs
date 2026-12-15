//! Version 4 of the description and the card, and the `redeye_base_v1`
//! configuration file: canonical bytes, every refusal by name, versions 1
//! to 3 untouched, and the post-fold calibration.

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
    Calibration, CardError, CardV4Parts, MODEL_CARD_VERSION_V4, Mode, ModelCard, OperatingCuts,
    State, calibrated_ppm, log_odds_to_ppm,
};
use redeye_model::encoder::{ConfigFault, EncoderArch, EncoderError};
use redeye_model::encoder_config::{
    ConfigError, ConfigKey, read_configuration, read_redeye_base_configuration,
};
use redeye_model::identity::{
    Description, IdentityError, MODEL_IDENTITY_VERSION_V4, ModelDescriptionV3, ModelDescriptionV4,
};
use redeye_model::tier::{BackboneArch, HeadArch, ModelFormat, XRayHeadKind};

use b1_kit::{Kit, config_json};

const WATCH: State = State {
    mode: Mode::WatchOnly,
    tuned: false,
    qualified: false,
};

fn card(kit: &Kit) -> Result<ModelCard, CardError> {
    ModelCard::new_v4(
        ModelDescriptionV4::new(kit.fields.clone()).unwrap(),
        "made-up-b",
        WATCH,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        kit.pins.clone(),
        kit.parts.clone(),
    )
}

#[test]
fn a_version_4_description_round_trips_and_every_tag_moves_its_identity() {
    let kit = Kit::new(HeadArch::JointFixedV1, true);
    let description = ModelDescriptionV4::new(kit.fields.clone()).unwrap();
    let bytes = description.encode();
    assert_eq!(bytes[0], MODEL_IDENTITY_VERSION_V4);
    assert_eq!(ModelDescriptionV4::decode(&bytes).unwrap(), description);
    assert_eq!(
        Description::decode(&bytes).unwrap(),
        Description::V4(description.clone())
    );
    // Version 3's fields after the version byte, exactly as version 3
    // writes them, then the four new fields.
    let v3 = ModelDescriptionV3::new(kit.fields.v3.clone()).unwrap();
    assert_eq!(bytes[1..v3.encode().len()], v3.encode()[1..]);
    assert_ne!(description.identity(), v3.identity());
    assert_ne!(description.weights(), v3.weights());

    // The tags move the identity and not the weights; the X-Ray file moves
    // both.
    let mut schema = kit.fields.clone();
    schema.head = HeadArch::JointSchemaV1;
    let schema = ModelDescriptionV4::new(schema).unwrap();
    assert_ne!(schema.identity(), description.identity());
    assert_eq!(schema.weights(), description.weights());
    let mut other_xray = kit.fields.clone();
    other_xray.xray_weights = Some([9; 32]);
    let other_xray = ModelDescriptionV4::new(other_xray).unwrap();
    assert_ne!(other_xray.identity(), description.identity());
    assert_ne!(other_xray.weights(), description.weights());

    // Every rule by name.
    let refused = |change: &dyn Fn(&mut redeye_model::identity::ModelFieldsV4)| {
        let mut fields = kit.fields.clone();
        change(&mut fields);
        ModelDescriptionV4::new(fields).unwrap_err()
    };
    assert_eq!(refused(&|f| f.xray_weights = None), IdentityError::XRay);
    assert_eq!(
        refused(&|f| f.xray = XRayHeadKind::None),
        IdentityError::XRay
    );
    assert_eq!(
        refused(&|f| f.head = HeadArch::MultiHeadV1),
        IdentityError::XRay
    );
    assert_eq!(
        refused(&|f| {
            f.v3.v2.format = ModelFormat::EncoderDynamicOption;
        }),
        IdentityError::HeadFormat
    );
    // A span head beside a multi-head model is a description; a FiLM head
    // there is not.
    let mut span = kit.fields.clone();
    span.head = HeadArch::MultiHeadV1;
    span.xray = XRayHeadKind::SpanV21;
    assert!(ModelDescriptionV4::new(span).is_ok());

    // An unknown tag, a torn tail, a trailing byte, a non-canonical
    // spelling.
    let tags_at = v3.encode().len();
    for (offset, byte) in [(2, 0), (2, 4), (5, 0), (5, 4), (8, 3)] {
        let mut bad = bytes.clone();
        bad[tags_at + offset] = byte;
        assert_eq!(
            ModelDescriptionV4::decode(&bad).unwrap_err(),
            IdentityError::Architecture,
            "{offset} {byte}"
        );
    }
    assert_eq!(
        ModelDescriptionV4::decode(&bytes[..bytes.len() - 1]).unwrap_err(),
        IdentityError::Torn
    );
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert_eq!(
        ModelDescriptionV4::decode(&trailing).unwrap_err(),
        IdentityError::Trailing
    );
    assert_eq!(
        ModelDescriptionV4::decode(&v3.encode()).unwrap_err(),
        IdentityError::Version
    );
    assert_eq!(
        ModelDescriptionV3::decode(&bytes).unwrap_err(),
        IdentityError::Version
    );
}

#[test]
fn a_version_4_card_round_trips_and_holds_its_parts_to_their_rules() {
    let kit = Kit::new(HeadArch::JointFixedV1, true);
    let made = card(&kit).unwrap();
    let bytes = made.encode();
    assert_eq!(bytes[0], MODEL_CARD_VERSION_V4);
    assert_eq!(made.version(), MODEL_CARD_VERSION_V4);
    let read = ModelCard::decode(&bytes).unwrap();
    assert_eq!(read, made);
    assert_eq!(read.content_digest(), digest(1, &bytes));
    assert_eq!(read.v4_parts().unwrap().points.len(), 11);
    let v1 = b1_kit::v1().digest();
    let a2 = b1_kit::a2().digest();
    assert_eq!(read.point(&a2, 7).unwrap().cuts.deep_escalate, 300_000);
    assert!(read.point(&a2, 8).is_none());
    assert_eq!(read.point(&v1, 0).unwrap().calibration.temperature(), 1.5);
    // A version 4 card is bound by its own points, never by version 3's
    // operating points.
    assert!(
        read.encoder_operating_points(
            &redeye_model::card::EncoderPin {
                card: read.content_digest(),
                tier: redeye_model::tier::EncoderTier::E150M,
            },
            redeye_model::card::EncoderSets {
                v1: &b1_kit::v1(),
                a2: Some(&b1_kit::a2()),
            },
            &kit.shards(),
        )
        .is_err()
    );

    // The points are put in their order: listed backwards, the same bytes.
    let mut backwards = kit.clone();
    backwards.parts.points.reverse();
    assert_eq!(card(&backwards).unwrap().encode(), bytes);

    let refused = |change: &dyn Fn(&mut Kit)| {
        let mut changed = kit.clone();
        change(&mut changed);
        card(&changed).unwrap_err()
    };
    assert_eq!(
        refused(&|k| k.parts.points.push(k.parts.points[0])),
        CardError::DuplicatePoint
    );
    assert_eq!(
        refused(&|k| k.parts.points[3].set = [1; 32]),
        CardError::PointSet
    );
    assert_eq!(
        refused(&|k| k.parts.points[3].question = u16::MAX),
        CardError::PointQuestion
    );
    for cuts in [
        (900_000, 700_000, 500_000, 0),
        (900_000, 700_000, 300_000, 300_000),
        (900_000, 500_000, 500_000, 300_000),
        (700_000, 700_000, 500_000, 300_000),
        (1_000_001, 700_000, 500_000, 300_000),
    ] {
        let (balanced, watch, near, deep_escalate) = cuts;
        assert_eq!(
            refused(&|k| k.parts.points[5].cuts = OperatingCuts {
                balanced,
                watch,
                near,
                deep_escalate,
            }),
            CardError::Cuts,
            "{cuts:?}"
        );
    }
    assert_eq!(
        refused(&|k| k.parts.xray_probe = None),
        CardError::XRayProbe
    );
    assert_eq!(
        refused(&|k| k.parts.xray_probe.as_mut().unwrap().positions.reverse()),
        CardError::XRayPositions
    );
    assert_eq!(
        refused(&|k| k.parts.xray_probe.as_mut().unwrap().positions[2] = 32),
        CardError::XRayPositions
    );
    assert_eq!(
        refused(&|k| {
            k.parts.xray_probe.as_mut().unwrap().bits.pop();
        }),
        CardError::XRayScores
    );
    let none = Kit::new(HeadArch::JointFixedV1, false);
    let mut stray = none.clone();
    stray.parts.xray_probe = kit.parts.xray_probe.clone();
    assert_eq!(card(&stray).unwrap_err(), CardError::XRayProbe);
    // The pins count the X-Ray head's file.
    assert_eq!(
        refused(&|k| {
            k.pins.shards.pop();
        }),
        CardError::Shards
    );

    // Version 4 probe words (fixed heads and FiLM X-Ray) refuse NaN,
    // infinities, and negative zero at both construction and decode, while +0.0
    // is accepted.
    let mut zero_probe = kit.clone();
    zero_probe.pins.probe.heads[0].bits[0] = 0.0_f32.to_bits();
    zero_probe.parts.xray_probe.as_mut().unwrap().bits[0] = 0.0_f32.to_bits();
    let zero_bytes = card(&zero_probe).unwrap().encode();
    assert!(ModelCard::decode(&zero_bytes).is_ok());

    let bad_words = [
        f32::NAN.to_bits(),
        0x7fc0_0001_u32,
        0x7f80_0001_u32,
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
        (-0.0_f32).to_bits(),
    ];
    for word in bad_words {
        assert_eq!(
            refused(&|k| k.pins.probe.heads[0].bits[0] = word),
            CardError::ProbeScores,
            "fixed probe construction {word:#010x}"
        );
        assert_eq!(
            refused(&|k| k.parts.xray_probe.as_mut().unwrap().bits[0] = word),
            CardError::XRayScores,
            "xray probe construction {word:#010x}"
        );

        // Also mutate raw encoded card bytes directly and confirm decode refuses.
        let fixed_needle = kit.pins.probe.heads[0].bits[0].to_le_bytes();
        let fixed_at = bytes
            .windows(4)
            .position(|w| w == fixed_needle)
            .expect("fixed probe word in encoded card");
        let mut mutated_fixed = bytes.clone();
        mutated_fixed[fixed_at..fixed_at + 4].copy_from_slice(&word.to_le_bytes());
        assert_eq!(
            ModelCard::decode(&mutated_fixed).unwrap_err(),
            CardError::ProbeScores,
            "fixed probe decode {word:#010x}"
        );

        let xray_needle = kit.parts.xray_probe.as_ref().unwrap().bits[0].to_le_bytes();
        let xray_at = bytes
            .windows(4)
            .rposition(|w| w == xray_needle)
            .expect("xray probe word in encoded card");
        let mut mutated_xray = bytes.clone();
        mutated_xray[xray_at..xray_at + 4].copy_from_slice(&word.to_le_bytes());
        assert_eq!(
            ModelCard::decode(&mutated_xray).unwrap_err(),
            CardError::XRayScores,
            "xray probe decode {word:#010x}"
        );
    }

    // A version 4 card only holds a version 4 description, and the reader
    // of each version refuses the other's.
    let mut as_v3 = bytes.clone();
    as_v3[0] = 3;
    assert_eq!(ModelCard::decode(&as_v3).unwrap_err(), CardError::Version);
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert_eq!(
        ModelCard::decode(&trailing).unwrap_err(),
        CardError::Trailing
    );
    assert_eq!(
        ModelCard::decode(&bytes[..bytes.len() - 3]).unwrap_err(),
        CardError::Torn
    );
}

#[test]
fn a_calibration_never_sharpens_and_is_read_after_the_fold() {
    for (temperature, bias) in [
        (0.999_999_94, 0.0),
        (0.0, 0.0),
        (-2.0, 0.0),
        (f32::NAN, 0.0),
        (f32::INFINITY, 0.0),
        (1.0, f32::NAN),
        (1.0, f32::NEG_INFINITY),
        (1.0, -0.0),
    ] {
        assert_eq!(
            Calibration::new(temperature, bias),
            Err(CardError::Calibration),
            "{temperature} {bias}"
        );
    }
    let identity = Calibration::new(1.0, 0.0).unwrap();
    assert_eq!(identity, Calibration::IDENTITY);
    for raw in [-30.0_f32, -1.25, 0.0, 0.3, 4.5, 30.0] {
        assert_eq!(identity.calibrate(raw).to_bits(), raw.to_bits());
        assert_eq!(calibrated_ppm(raw, identity), log_odds_to_ppm(raw));
    }
    // `raw_max / T + b`, binary32's own two roundings, then parts per
    // million.
    let point = Calibration::new(2.5, 0.75).unwrap();
    let windows = [-3.0_f32, 1.0, 0.5];
    let raw_max = windows.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert_eq!(point.calibrate(raw_max), 1.0 / 2.5 + 0.75);
    assert_eq!(
        calibrated_ppm(raw_max, point).unwrap(),
        log_odds_to_ppm(1.0_f32 / 2.5 + 0.75).unwrap()
    );
    // A cooler temperature never raises a positive logit's score.
    let warm = Calibration::new(4.0, 0.0).unwrap();
    assert!(calibrated_ppm(3.0, warm).unwrap() < log_odds_to_ppm(3.0).unwrap());
    // Bytes holding a temperature below one are refused at decode.
    let kit = Kit::new(HeadArch::JointFixedV1, false);
    let bytes = card(&kit).unwrap().encode();
    let at = bytes.len() - 11 * 28 + 4;
    assert_eq!(
        bytes[at..at + 4],
        1.5_f32.to_bits().to_le_bytes(),
        "the first point's temperature"
    );
    let mut cooled = bytes.clone();
    cooled[at..at + 4].copy_from_slice(&0.5_f32.to_bits().to_le_bytes());
    assert_eq!(
        ModelCard::decode(&cooled).unwrap_err(),
        CardError::Calibration
    );
}

#[test]
fn the_redeye_base_configuration_is_read_by_its_own_closed_list() {
    let kit = Kit::new(HeadArch::JointFixedV1, false);
    let fields = kit.fields.v3.clone();
    let read = read_redeye_base_configuration(&kit.config, &fields).unwrap();
    let config = &read.encoder;
    assert_eq!(config.arch, EncoderArch::RedeyeBaseV1);
    assert_eq!(
        (
            config.vocab_size,
            config.hidden_size,
            config.num_layers,
            config.num_heads,
            config.head_dim,
            config.intermediate_size,
            config.max_seq_len,
        ),
        (128, 64, 2, 4, 16, 128, 32)
    );
    assert_eq!(config.norm_eps, 1e-5);
    // Layer 0 is global, layer 1 local, reading half the declared 128-token
    // local window (radius 64) on each side.
    assert_eq!(config.layer_window_radii, vec![None, Some(64)]);
    assert_eq!(config.layer_rope_theta, vec![160_000.0, 10_000.0]);
    assert_eq!(read.sliding_window, 64);

    let refused = |changes: &[(&str, Option<&str>)]| {
        let bytes = config_json(changes);
        let mut f = fields.clone();
        f.v2.backbone_configuration = digest(1, &bytes);
        read_redeye_base_configuration(&bytes, &f).unwrap_err()
    };
    assert_eq!(
        read_redeye_base_configuration(b"{}", &fields).unwrap_err(),
        ConfigError::Digest
    );
    for (key, value, want) in [
        ("model_type", r#""ultrabert""#, ConfigKey::ModelType),
        ("hidden_act", r#""silu""#, ConfigKey::HiddenAct),
        ("norm_type", r#""rms_norm""#, ConfigKey::NormType),
        ("qk_norm", "false", ConfigKey::QkNorm),
        ("attention_bias", "true", ConfigKey::AttentionBias),
        ("layer_norm_eps", "0", ConfigKey::LayerNormEps),
        ("layer_norm_eps", "0.125", ConfigKey::LayerNormEps),
        ("layer_norm_eps", "1e-06", ConfigKey::LayerNormEps),
        ("global_attn_every", "1", ConfigKey::GlobalAttnEvery),
        ("global_attn_every", "2", ConfigKey::GlobalAttnEvery),
        ("local_window", "2", ConfigKey::LocalWindow),
        ("local_window", "4", ConfigKey::LocalWindow),
        ("local_window", "5", ConfigKey::LocalWindow),
        ("local_window", "64", ConfigKey::LocalWindow),
        ("local_window", "256", ConfigKey::LocalWindow),
        ("rope_theta_global", "10000.0", ConfigKey::RopeThetaGlobal),
        ("rope_theta_local", "-1.0", ConfigKey::RopeThetaLocal),
        ("rope_theta_local", "160000.0", ConfigKey::RopeThetaLocal),
        ("head_dim", "8", ConfigKey::HeadDim),
        (
            "max_position_embeddings",
            "31",
            ConfigKey::MaxPositionEmbeddings,
        ),
    ] {
        assert_eq!(
            refused(&[(key, Some(value))]),
            ConfigError::Unsupported(want),
            "{key}={value}"
        );
    }
    // Huge layer counts are refused by scalar bound check before any per-layer
    // vector reservation.
    assert_eq!(
        refused(&[("num_hidden_layers", Some("1000000000"))]),
        ConfigError::Encoder(EncoderError::Config(ConfigFault::LayerCount))
    );
    // Full-size E150M configuration with an off-profile local_window=2 is
    // refused so no checkpoint can shrink the golden probe floor below 131.
    let mut e150m_fields = fields.clone();
    e150m_fields.profile.window = 2048;
    let e150m_bad = config_json(&[
        ("vocab_size", Some("32768")),
        ("hidden_size", Some("768")),
        ("num_hidden_layers", Some("24")),
        ("num_attention_heads", Some("12")),
        ("head_dim", Some("64")),
        ("intermediate_size", Some("1280")),
        ("local_window", Some("2")),
        ("max_position_embeddings", Some("2048")),
    ]);
    e150m_fields.v2.backbone_configuration = digest(1, &e150m_bad);
    assert_eq!(
        read_redeye_base_configuration(&e150m_bad, &e150m_fields).unwrap_err(),
        ConfigError::Unsupported(ConfigKey::LocalWindow)
    );
    assert_eq!(
        refused(&[("qk_norm", None)]),
        ConfigError::Missing(ConfigKey::QkNorm)
    );
    // A key of the other list is unknown here, as one of no list is.
    assert_eq!(
        refused(&[("rms_norm_eps", Some("1e-06"))]),
        ConfigError::UnknownKey { len: 12 }
    );
    assert_eq!(
        refused(&[("sliding_window", Some("2"))]),
        ConfigError::UnknownKey { len: 14 }
    );
    // And the version 3 reader refuses this file by its first unknown key.
    assert!(matches!(
        read_configuration(&kit.config, &fields),
        Err(ConfigError::UnknownKey { .. })
    ));
    let _ = (
        BackboneArch::ALL,
        CardV4Parts {
            xray_probe: None,
            points: Vec::new(),
        },
    );
}
