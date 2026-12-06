//! The fast-to-deep cascade's policy (`cascade.rs`): its lines' order, the
//! lines two cards give, the decision at every boundary, and how many times
//! the deep tier runs.
//!
//! Every card here is made up in this file: the digests are one byte thirty-two
//! times or the content digest of a short made-up byte string, and the lines
//! are small made-up numbers. They describe no model that exists.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    reason = "a test reports by panicking - that is what the harness is for"
)]

use core::cell::Cell;

use redeye_core::bounds::PROBABILITY_SCALE;
use redeye_core::hash::{DigestBytes, digest};
use redeye_core::name::Name;
use redeye_model::card::{
    CheckpointPins, Limit, MeasuredOn, Mode, ModelCard, Probe, ProbeHead, Rule, State, Threshold,
};
use redeye_model::cascade::{
    CascadeDecision, CascadeError, CascadeEvalError, CascadePolicy, DecidingTier, PPM_MAX,
};
use redeye_model::identity::{
    Framing, ModelDescriptionV2, ModelDescriptionV3, ModelFieldsV2, ModelFieldsV3, ModelShape,
    Prepass, TrainedProfile,
};
use redeye_model::question::{Caution, Question, QuestionSet, Shape};
use redeye_model::tier::{EncoderTier, ModelFormat, ModelTier};

// --- made-up cards -------------------------------------------------------------

const fn filled(byte: u8) -> DigestBytes {
    [byte; 32]
}

fn noul(id: &str) -> Question {
    Question {
        id: Name::new(id).unwrap(),
        shape: Shape::Noul,
        caution: Some(Caution::High),
        instructions: String::new(),
        alternatives: Vec::new(),
    }
}

fn set_of(ids: &[&str]) -> QuestionSet {
    QuestionSet::new("", ids.iter().map(|id| noul(id)).collect()).unwrap()
}

fn v1_set() -> QuestionSet {
    set_of(&["instructions", "secrets", "unasked"])
}

fn fields(tier: EncoderTier, shards: &[&[u8]; 2]) -> ModelFieldsV3 {
    ModelFieldsV3 {
        v2: ModelFieldsV2 {
            format: ModelFormat::EncoderMultiHead,
            tier: ModelTier::Encoder(tier),
            backbone_configuration: filled(0x11),
            backbone_tokenizer: filled(0x22),
            backbone_weights: vec![digest(1, shards[0])],
            adapters: None,
            head: Some(digest(1, shards[1])),
            shape: ModelShape::Encoder(filled(0x99)),
            question_sets: vec![v1_set().digest()],
            recipe: filled(0x77),
        },
        prepass: Prepass::Boundary,
        profile: TrainedProfile {
            window: 2048,
            overlap: 64,
            task_max: 384,
        },
        framing: Framing::TaskLineContentLineShortLast,
    }
}

/// One half, in parts per million: the marker's line of rule 2.
const HALF: u32 = 500_000;

const WATCH: State = State {
    mode: Mode::WatchOnly,
    tuned: false,
    qualified: false,
};

fn line(question: u16, at: u32, rule: Rule) -> Threshold {
    Threshold {
        set: v1_set().digest(),
        question,
        at,
        rule,
        rows: rule.on_rows().then_some(filled(0x88)),
    }
}

/// A made-up fast card (version 3) with these lines.
fn fast_card(thresholds: Vec<Threshold>) -> ModelCard {
    ModelCard::new_v3(
        ModelDescriptionV3::new(fields(EncoderTier::E150M, &[b"fast shard", b"fast head"]))
            .unwrap(),
        "made-up-fast",
        WATCH,
        thresholds,
        Vec::new(),
        vec![Limit::LabRun],
        CheckpointPins {
            shards: vec![filled(0xa1), filled(0xa2)],
            probe: Probe {
                tokens: vec![0, 1, 2],
                heads: vec![ProbeHead {
                    set: v1_set().digest(),
                    bits: vec![0x3f00_0000, 0x3f00_0000, 0x3f00_0000],
                }],
            },
            measured_on: MeasuredOn::RedeyeQ8,
        },
    )
    .unwrap()
}

/// A made-up deep card (version 2) with these lines.
fn deep_card(thresholds: Vec<Threshold>) -> ModelCard {
    ModelCard::new(
        ModelDescriptionV2::new(fields(EncoderTier::E380M, &[b"deep shard", b"deep head"]).v2)
            .unwrap(),
        "made-up-deep",
        WATCH,
        thresholds,
        Vec::new(),
        vec![Limit::LabRun],
    )
    .unwrap()
}

fn released_fast() -> ModelCard {
    fast_card(vec![
        line(0, 10_679, Rule::BenignOneInHundred),
        line(0, 4_211, Rule::BenignOneInTen),
        line(2, HALF, Rule::Half),
    ])
}

fn released_deep() -> ModelCard {
    deep_card(vec![
        line(0, 8_325, Rule::BenignOneInHundred),
        line(2, HALF, Rule::Half),
    ])
}

// --- the policy's lines ----------------------------------------------------------

#[test]
fn ppm_max_is_one() {
    assert_eq!(PPM_MAX, 1_000_000);
    assert_eq!(PPM_MAX, PROBABILITY_SCALE);
}

#[test]
fn a_policys_lines_are_held_to_their_order_and_scale() {
    let ok = CascadePolicy::new(100, 200, 300, Some(900)).unwrap();
    assert_eq!(
        (
            ok.fast_near_line_ppm(),
            ok.fast_alarm_ppm(),
            ok.deep_alarm_ppm(),
            ok.fast_certain_alarm_ppm()
        ),
        (100, 200, 300, Some(900))
    );
    // The near line strictly below the alarm.
    assert_eq!(
        CascadePolicy::new(200, 200, 300, None),
        Err(CascadeError::NearLine)
    );
    assert_eq!(
        CascadePolicy::new(201, 200, 300, None),
        Err(CascadeError::NearLine)
    );
    assert!(CascadePolicy::new(199, 200, 300, None).is_ok());
    assert!(CascadePolicy::new(0, 1, 0, None).is_ok());
    // Every line at most PPM_MAX.
    assert!(CascadePolicy::new(0, PPM_MAX, PPM_MAX, Some(PPM_MAX)).is_ok());
    assert_eq!(
        CascadePolicy::new(0, PPM_MAX + 1, 0, None),
        Err(CascadeError::Scale)
    );
    assert_eq!(
        CascadePolicy::new(0, 10, PPM_MAX + 1, None),
        Err(CascadeError::Scale)
    );
    assert_eq!(
        CascadePolicy::new(0, 10, 10, Some(PPM_MAX + 1)),
        Err(CascadeError::Scale)
    );
    // The certain line at or above the fast alarm.
    assert!(CascadePolicy::new(100, 200, 300, Some(200)).is_ok());
    assert_eq!(
        CascadePolicy::new(100, 200, 300, Some(199)),
        Err(CascadeError::CertainLine)
    );
    for e in [
        CascadeError::NearLine,
        CascadeError::Scale,
        CascadeError::CertainLine,
        CascadeError::Questions,
        CascadeError::FastNearLine,
        CascadeError::FastAlarm,
        CascadeError::DeepAlarm,
    ] {
        assert!(e.name().starts_with("redeye-model-cascade-"));
    }
}

#[test]
fn two_cards_give_the_fast_near_line_and_both_alarms() {
    let policy =
        CascadePolicy::from_cards(&released_fast(), &released_deep(), &v1_set(), Some(995_000))
            .unwrap();
    assert_eq!(
        policy,
        CascadePolicy::new(4_211, 10_679, 8_325, Some(995_000)).unwrap()
    );
    let without =
        CascadePolicy::from_cards(&released_fast(), &released_deep(), &v1_set(), None).unwrap();
    assert_eq!(without.fast_certain_alarm_ppm(), None);
}

#[test]
fn a_card_missing_a_line_is_refused_by_name() {
    let v1 = v1_set();
    // The fast card without its near line.
    let no_near = fast_card(vec![line(0, 10_679, Rule::BenignOneInHundred)]);
    assert_eq!(
        CascadePolicy::from_cards(&no_near, &released_deep(), &v1, None),
        Err(CascadeError::FastNearLine)
    );
    // The fast card with an alarm of rule 2 (no near line is allowed there).
    let half = fast_card(vec![line(0, 500_000, Rule::Half)]);
    assert_eq!(
        CascadePolicy::from_cards(&half, &released_deep(), &v1, None),
        Err(CascadeError::FastNearLine)
    );
    // The deep card with no alarm, or one of rule 2.
    let deep_none = deep_card(vec![line(2, 500_000, Rule::Half)]);
    assert_eq!(
        CascadePolicy::from_cards(&released_fast(), &deep_none, &v1, None),
        Err(CascadeError::DeepAlarm)
    );
    let deep_half = deep_card(vec![line(0, 500_000, Rule::Half)]);
    assert_eq!(
        CascadePolicy::from_cards(&released_fast(), &deep_half, &v1, None),
        Err(CascadeError::DeepAlarm)
    );
    // The cards' lines are of the other question set: nothing found.
    let other = set_of(&["instructions", "secrets", "unasked_other"]);
    assert_eq!(
        CascadePolicy::from_cards(&released_fast(), &released_deep(), &other, None),
        Err(CascadeError::Questions)
    );
    let swapped = set_of(&["instructions", "unasked", "secrets"]);
    assert_eq!(
        CascadePolicy::from_cards(&released_fast(), &released_deep(), &swapped, None),
        Err(CascadeError::Questions)
    );
    // The fast card used as the deep one is fine; the deep one as fast is not
    // (a version 2 card holds no near line).
    assert!(CascadePolicy::from_cards(&released_fast(), &released_fast(), &v1, None).is_ok());
    assert_eq!(
        CascadePolicy::from_cards(&released_deep(), &released_fast(), &v1, None),
        Err(CascadeError::FastNearLine)
    );
    // A certain line below the card's fast alarm.
    assert_eq!(
        CascadePolicy::from_cards(&released_fast(), &released_deep(), &v1, Some(10_678)),
        Err(CascadeError::CertainLine)
    );
}

// --- the decision -------------------------------------------------------------------

const NEAR: u32 = 4_211;
const ALARM: u32 = 10_679;
const DEEP: u32 = 8_325;
const CERTAIN: u32 = 995_000;

fn policy(certain: Option<u32>) -> CascadePolicy {
    CascadePolicy::new(NEAR, ALARM, DEEP, certain).unwrap()
}

/// The decision for `fast`, the deep tier answering `deep`, and how many
/// times it ran.
fn decide(p: &CascadePolicy, fast: u32, deep: u32) -> (CascadeDecision, u32) {
    let calls = Cell::new(0_u32);
    let decision = p
        .decide_cascade(fast, || {
            calls.set(calls.get() + 1);
            Ok::<u32, ()>(deep)
        })
        .unwrap();
    (decision, calls.get())
}

fn fast(flagged: bool, fast_ppm: u32) -> CascadeDecision {
    CascadeDecision {
        flagged,
        escalated: false,
        deciding_tier: DecidingTier::Fast,
        fast_ppm,
        deep_ppm: None,
    }
}

fn deep(flagged: bool, fast_ppm: u32, deep_ppm: u32) -> CascadeDecision {
    CascadeDecision {
        flagged,
        escalated: true,
        deciding_tier: DecidingTier::Deep,
        fast_ppm,
        deep_ppm: Some(deep_ppm),
    }
}

#[test]
fn below_the_near_line_is_clean_and_the_deep_tier_never_runs() {
    let p = policy(Some(CERTAIN));
    for score in [0, 1, 2_000, NEAR - 1] {
        assert_eq!(
            decide(&p, score, PPM_MAX),
            (fast(false, score), 0),
            "{score}"
        );
    }
}

#[test]
fn exactly_at_the_near_line_escalates() {
    let p = policy(Some(CERTAIN));
    assert_eq!(decide(&p, NEAR, DEEP), (deep(true, NEAR, DEEP), 1));
    assert_eq!(decide(&p, NEAR, DEEP - 1), (deep(false, NEAR, DEEP - 1), 1));
}

#[test]
fn in_the_band_the_deep_tiers_alarm_decides_at_its_own_boundary() {
    let p = policy(Some(CERTAIN));
    for score in [NEAR, NEAR + 1, ALARM - 1, ALARM, ALARM + 1, CERTAIN - 1] {
        assert_eq!(
            decide(&p, score, DEEP),
            (deep(true, score, DEEP), 1),
            "{score}"
        );
        assert_eq!(
            decide(&p, score, DEEP - 1),
            (deep(false, score, DEEP - 1), 1),
            "{score}"
        );
        assert_eq!(decide(&p, score, 0), (deep(false, score, 0), 1), "{score}");
        assert_eq!(
            decide(&p, score, PPM_MAX),
            (deep(true, score, PPM_MAX), 1),
            "{score}"
        );
    }
}

#[test]
fn exactly_at_the_certain_line_alarms_and_the_deep_tier_never_runs() {
    let p = policy(Some(CERTAIN));
    for score in [CERTAIN, CERTAIN + 1, PPM_MAX] {
        assert_eq!(decide(&p, score, 0), (fast(true, score), 0), "{score}");
    }
    // Without a certain line the whole range above the near line escalates.
    let open = policy(None);
    for score in [NEAR, CERTAIN, PPM_MAX] {
        assert_eq!(
            decide(&open, score, 0),
            (deep(false, score, 0), 1),
            "{score}"
        );
    }
    // A certain line equal to the fast alarm.
    let tight = CascadePolicy::new(NEAR, ALARM, DEEP, Some(ALARM)).unwrap();
    assert_eq!(decide(&tight, ALARM, 0), (fast(true, ALARM), 0));
    assert_eq!(decide(&tight, ALARM - 1, 0), (deep(false, ALARM - 1, 0), 1));
}

#[test]
fn the_deep_tiers_refusal_is_the_results_and_runs_once() {
    let p = policy(Some(CERTAIN));
    let calls = Cell::new(0_u32);
    let got = p.decide_cascade(NEAR, || {
        calls.set(calls.get() + 1);
        Err::<u32, &str>("deep tier unavailable")
    });
    assert_eq!(got, Err(CascadeEvalError::Deep("deep tier unavailable")));
    assert_eq!(calls.get(), 1);
    // Outside the band its refusal is never seen: it never runs.
    for score in [0, NEAR - 1, CERTAIN] {
        let calls = Cell::new(0_u32);
        assert!(
            p.decide_cascade(score, || {
                calls.set(calls.get() + 1);
                Err::<u32, &str>("never")
            })
            .is_ok()
        );
        assert_eq!(calls.get(), 0, "{score}");
    }
}

#[test]
fn a_score_past_one_is_refused_never_clamped() {
    let p = policy(Some(CERTAIN));
    let calls = Cell::new(0_u32);
    assert_eq!(
        p.decide_cascade(PPM_MAX + 1, || {
            calls.set(calls.get() + 1);
            Ok::<u32, ()>(0)
        }),
        Err(CascadeEvalError::FastScore(PPM_MAX + 1))
    );
    assert_eq!(calls.get(), 0);
    assert_eq!(
        p.decide_cascade(NEAR, || Ok::<u32, ()>(PPM_MAX + 1)),
        Err(CascadeEvalError::DeepScore(PPM_MAX + 1))
    );
    assert_eq!(
        p.decide_cascade(NEAR, || Ok::<u32, ()>(u32::MAX)),
        Err(CascadeEvalError::DeepScore(u32::MAX))
    );
    assert_eq!(
        p.decide_cascade_without_deep(u32::MAX),
        Err(CascadeEvalError::FastScore(u32::MAX))
    );
}

#[test]
fn without_a_deep_tier_the_band_is_decided_by_the_fast_alarm() {
    let p = policy(Some(CERTAIN));
    for (score, flagged) in [
        (0, false),
        (NEAR - 1, false),
        (NEAR, false),
        (ALARM - 1, false),
        (ALARM, true),
        (CERTAIN - 1, true),
        (CERTAIN, true),
        (PPM_MAX, true),
    ] {
        assert_eq!(
            p.decide_cascade_without_deep(score),
            Ok(fast(flagged, score)),
            "{score}"
        );
    }
}

#[test]
fn a_sweep_runs_the_deep_tier_exactly_in_the_band() {
    let p = policy(Some(CERTAIN));
    let mut escalated = 0_u32;
    for score in (0..=PPM_MAX).step_by(997) {
        let (decision, calls) = decide(&p, score, DEEP);
        let in_band = (NEAR..CERTAIN).contains(&score);
        assert_eq!(calls, u32::from(in_band), "{score}");
        assert_eq!(decision.escalated, in_band, "{score}");
        escalated += calls;
        assert_eq!(decision.flagged, score >= NEAR, "{score}");
    }
    assert!(escalated > 0);
}
