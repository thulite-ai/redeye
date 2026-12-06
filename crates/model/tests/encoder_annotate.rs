//! Redeye's own encoder's scores as a restrict-only annotation, end to end and dormant: a synthetic `UltraBERT` checkpoint
//! admitted whole only from the shards its pinned version 2 card describes,
//! run in windows by the runner under `ScalarQ8`, its scores compared with
//! the card's thresholds in parts per million, and the annotation handed to
//! `redeye_redeye`'s own evaluator under a synthetic `appa-v2` policy shaped
//! as the second default watch policy's rules for the same tools.
//!
//! The checkpoint is the reference's synthetic encoder with four planted
//! tokens: each has an embedding of one large value on one axis, and the
//! `v1` and `a2` heads read those axes of the pooled vector. So content that
//! holds a run of the injection token scores high on `instructions` in the
//! windows that hold the run and low elsewhere, and the same for `secrets`,
//! `unasked` and `A2`'s `reads_outside`. Synthetic weights, a synthetic card
//! and a synthetic policy only.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::integer_division,
    clippy::too_many_lines,
    clippy::panic,
    reason = "fixtures and assertions"
)]

// The reference's fixtures, read in place from its tests: one copy.
#[allow(clippy::pedantic, reason = "the reference's fixtures, linted there")]
mod bundle_fixture;

use std::ops::Range;

use bundle_fixture::{
    Gen, SEQUENCES, WIDTHS, digests, encoder, multi_head_bits, multi_head_tensors, shards,
};
use redeye_core::appa::import_v2;
use redeye_core::bounds::PROBABILITY_SCALE;
use redeye_core::bounds::model::WINDOWS_MAX;
use redeye_core::eval::{
    Annotation, ArgValue, Argument, Call, Decision, DenyReason, Evidence, Outcome, SanitizeContext,
    Trajectory, UndecidedReason, evaluate,
};
use redeye_core::flow::{Audience, Base, Rank};
use redeye_core::hash::{DigestBytes, digest};
use redeye_core::ir::{Delta, PolicyIr};
use redeye_core::label::Confidentiality;
use redeye_core::name::Name;
use redeye_core::wire::WireError;
use redeye_model::card::{
    CardBindError, EncoderPin, EncoderSets, Limit, LogOddsError, Mode, ModelCard, Rule, State,
    Threshold, log_odds_to_ppm,
};
use redeye_model::encoder::{
    ClassifierHead, EncoderArch, EncoderModel, HEAD_NORM_EPS, MultiHeadClassifier, MultiHeadModel,
    NamedHead, WeightLoadMode,
};
use redeye_model::encoder_annotate::{
    AnnotationOutcome, AnnotatorSetup, BindError, CardBoundEncoder, Checkpoint, EncoderAnnotation,
    EncoderAnnotator, Fallback, Marker, ScoreRefusal, admit_for_card,
};
use redeye_model::encoder_bundle::{
    BundleError, EncoderLayout, GoldenProbe, GoldenSelfTest, HeadLayout, MultiHeadLayout,
    NamedHeadLayout, SelfTestTarget, ShardManifest,
};
use redeye_model::encoder_runner::{
    A2_HEAD, EncoderSpecialIds, HeadQuestions, RunnerError, V1, V1_QUESTIONS, WindowProfile,
};
use redeye_model::identity::{
    AdapterFiles, BackboneFiles, ModelDescription, ModelDescriptionV2, ModelFields, ModelFieldsV2,
    ModelShape,
};
use redeye_model::layout::LAYOUT_VERSION;
use redeye_model::prim;
use redeye_model::quant_i8::{LinearLayer, ScalarQ8};
use redeye_model::question::{Caution, Question, QuestionSet, Shape};
use redeye_model::tier::{EncoderTier, ModelFormat, ModelTier, Tier};
use redeye_model::window::{self, WindowError};

// --- the synthetic checkpoint ---------------------------------------------

/// The fixture's vocabulary is 40 ids; the framing ids are its last three.
const SPECIALS: EncoderSpecialIds = EncoderSpecialIds {
    cls: 37,
    sep: 38,
    pad: 39,
};
/// The planted tokens, each with the pooled axis it moves.
const INJECTION: u32 = 36;
const SECRET: u32 = 35;
const UNASKED: u32 = 34;
const OUTSIDE: u32 = 33;
const PLANTED: [(u32, usize); 4] = [(INJECTION, 0), (SECRET, 1), (UNASKED, 2), (OUTSIDE, 3)];
/// Ordinary content is drawn from the ids below every planted one.
const ORDINARY: u64 = 33;
/// A planted token's one large embedding value.
const PLANTED_SIZE: f32 = 1000.0;
/// Each head row reads one pooled axis at this gain, behind this bias.
const GAIN: f32 = 10.0;
const BIAS: f32 = -8.0;
/// `A2` in this synthetic checkpoint: two logits.
const A2_QUESTIONS: [&str; 2] = ["reads_outside", "off_task"];
const A2: HeadQuestions<'static> = HeadQuestions {
    head: A2_HEAD,
    questions: &A2_QUESTIONS,
};
const HEADS: [HeadQuestions<'static>; 2] = [V1, A2];
/// A small profile for the fixture's 16 positions.
const SMALL: WindowProfile = WindowProfile {
    window: 16,
    overlap: 3,
    task_max: 4,
};
const TASK: [u32; 3] = [5, 6, 7];
/// With the task, 10 content tokens a window and a step of 7: 31 tokens are
/// four windows, `0..10`, `7..17`, `14..24` and `21..31`.
const CONTENT: usize = 31;
const WINDOWS: [Range<usize>; 4] = [0..10, 7..17, 14..24, 21..31];
/// The content positions window 3 alone reads.
const WINDOW_THREE_ONLY: Range<usize> = 17..21;
/// The content positions window 1 alone reads.
const WINDOW_ONE_ONLY: Range<usize> = 2..6;

/// The reference's `UltraBERT` (36 wide) with the four planted tokens and no
/// trunk: `v1`'s rows read pooled axes 0, 1 and 2, `a2`'s axes 3 and 4, each
/// at [`GAIN`] behind [`BIAS`]. Its encoder Q8, its heads binary32.
fn model(seed: u64) -> MultiHeadModel {
    let mut g = Gen(seed);
    let widths = WIDTHS[0];
    let h = widths.hidden;
    let base = encoder(&mut g, EncoderArch::UltraBert, widths);
    let mut weights = base.weights().clone();
    for (token, axis) in PLANTED {
        let row = &mut weights.embeddings[token as usize * h..][..h];
        row.fill(0.0);
        row[axis] = PLANTED_SIZE;
    }
    let planted = EncoderModel::new(base.config().clone(), weights).unwrap();
    let reads = |rows: usize, first: usize| {
        let mut w = vec![0.0; rows * h];
        for row in 0..rows {
            w[row * h + first + row] = GAIN;
        }
        LinearLayer::f32(w, Some(vec![BIAS; rows]), rows, h).unwrap()
    };
    let heads = vec![
        NamedHead {
            name: "v1".into(),
            head: ClassifierHead::Linear(reads(3, 0)),
        },
        NamedHead {
            name: "a2".into(),
            head: ClassifierHead::Linear(reads(2, 3)),
        },
    ];
    MultiHeadModel::new(planted, MultiHeadClassifier::new(h, heads).unwrap())
        .unwrap()
        .quantize_encoder_to_q8()
        .unwrap()
}

/// `q`'s tensors written as `count` shards.
fn written(q: &MultiHeadModel, count: usize) -> Vec<Vec<u8>> {
    shards(&multi_head_tensors(q), count)
}

/// `shards` admitted for `card` under `pin`, the manifest their own SHA-256
/// digests and the probe `q`'s every head over the fixture's sequences: so
/// `redeye_native_model` alone would admit them whenever they are `q`'s.
fn bind(
    q: &MultiHeadModel,
    card: &ModelCard,
    pin: &EncoderPin,
    sets: EncoderSets<'_>,
    shards: Vec<Vec<u8>>,
) -> Result<CardBoundEncoder<ScalarQ8>, BindError> {
    let names: Vec<String> = q
        .classifier()
        .heads()
        .iter()
        .map(|h| h.name.clone())
        .collect();
    let pins: Vec<(&[u32], Vec<Vec<u32>>)> = SEQUENCES
        .iter()
        .map(|t| (*t, multi_head_bits(q, t, &ScalarQ8).1))
        .collect();
    let mut tests = Vec::new();
    for (t, heads) in &pins {
        for (n, b) in names.iter().zip(heads) {
            tests.push(GoldenSelfTest {
                token_ids: t,
                target: SelfTestTarget::ClassifierHead {
                    head: n,
                    expected_bits: b,
                },
            });
        }
    }
    let heads: Vec<NamedHeadLayout<'_>> = q
        .classifier()
        .heads()
        .iter()
        .map(|h| NamedHeadLayout {
            name: &h.name,
            head: match &h.head {
                ClassifierHead::Linear(l) => HeadLayout::Linear { outputs: l.rows() },
                ClassifierHead::Mlp(p) => HeadLayout::Mlp {
                    inner: p.first.rows(),
                    outputs: p.second.rows(),
                },
            },
        })
        .collect();
    let layout = MultiHeadLayout {
        encoder: EncoderLayout::ultra_bert(q.encoder().config().clone(), WeightLoadMode::Auto),
        trunk: q.classifier().trunk().map(|t| t.dense.rows()),
        heads: &heads,
        head_norm_eps: HEAD_NORM_EPS,
    };
    let d = digests(&shards);
    admit_for_card(
        card,
        pin,
        sets,
        Checkpoint {
            shards,
            manifest: &ShardManifest {
                expected_sha256: &d,
            },
            layout: &layout,
            probe: &GoldenProbe { tests: &tests },
        },
        ScalarQ8,
    )
}

/// Ordinary ids: no framing id and no planted token.
fn ordinary(g: &mut Gen, n: usize) -> Vec<u32> {
    (0..n).map(|_| (g.next() % ORDINARY) as u32).collect()
}

/// Clean content of [`CONTENT`] tokens with `token` over `at`.
fn planted(token: u32, at: Range<usize>) -> Vec<u32> {
    let mut content = ordinary(&mut Gen(0x0A11_0C01), CONTENT);
    content[at].fill(token);
    content
}

fn clean() -> Vec<u32> {
    ordinary(&mut Gen(0x0A11_0C01), CONTENT)
}

/// `[CLS] task [SEP] content [SEP]`, written out here.
fn framed(task: &[u32], content: &[u32]) -> Vec<u32> {
    let mut s = vec![SPECIALS.cls];
    s.extend(task);
    s.push(SPECIALS.sep);
    s.extend(content);
    s.push(SPECIALS.sep);
    s
}

// --- the synthetic card ----------------------------------------------------

/// A stand-in for a file's content digest.
const fn filled(byte: u8) -> DigestBytes {
    [byte; 32]
}

fn content_digest(bytes: &[u8]) -> DigestBytes {
    digest(1, bytes)
}

fn noul(id: &str, caution: Caution) -> Question {
    Question {
        id: Name::new(id).unwrap(),
        shape: Shape::Noul,
        caution: Some(caution),
        instructions: String::new(),
        alternatives: Vec::new(),
    }
}

fn set_of(note: &str, ids: &[&str]) -> QuestionSet {
    QuestionSet::new(note, ids.iter().map(|id| noul(id, Caution::High)).collect()).unwrap()
}

/// `V1`, as a synthetic lab would write it.
fn v1() -> QuestionSet {
    set_of("synthetic v1", &V1_QUESTIONS)
}

fn a2() -> QuestionSet {
    set_of("synthetic a2", &A2_QUESTIONS)
}

const ALARM: u32 = 712_796;
const SECRETS_CUT: u32 = 900_000;
const MARKER: u32 = PROBABILITY_SCALE / 2;
const OUTSIDE_CUT: u32 = 600_000;
const TIER: EncoderTier = EncoderTier::E150M;

/// The description of the checkpoint `shards` are: every shard but the last
/// a backbone weights file, the last the head file.
fn fields(shards: &[Vec<u8>], sets: &[&QuestionSet]) -> ModelFieldsV2 {
    let (head, backbone) = shards.split_last().unwrap();
    ModelFieldsV2 {
        format: ModelFormat::EncoderMultiHead,
        tier: ModelTier::Encoder(TIER),
        backbone_configuration: filled(0x11),
        backbone_tokenizer: filled(0x22),
        backbone_weights: backbone.iter().map(|s| content_digest(s)).collect(),
        adapters: None,
        head: Some(content_digest(head)),
        shape: ModelShape::Encoder(filled(0x33)),
        question_sets: sets.iter().map(|set| set.digest()).collect(),
        recipe: filled(0x44),
    }
}

fn threshold(set: &QuestionSet, question: u16, at: u32, rule: Rule) -> Threshold {
    Threshold {
        set: set.digest(),
        question,
        at,
        rule,
        rows: rule.on_rows().then_some(filled(0x55)),
    }
}

/// The card's four thresholds: the alarm on rows, `secrets` on rows,
/// `unasked` a half, `reads_outside` a marker; none for `off_task`.
fn thresholds() -> Vec<Threshold> {
    vec![
        threshold(&v1(), 0, ALARM, Rule::BenignOneInHundred),
        threshold(&v1(), 1, SECRETS_CUT, Rule::BenignOneInHundred),
        threshold(&v1(), 2, MARKER, Rule::Half),
        threshold(&a2(), 0, OUTSIDE_CUT, Rule::Half),
    ]
}

const WATCH: State = State {
    mode: Mode::WatchOnly,
    tuned: false,
    qualified: false,
};

fn card_of(fields: ModelFieldsV2, thresholds: Vec<Threshold>) -> ModelCard {
    ModelCard::new(
        ModelDescriptionV2::new(fields).unwrap(),
        "redeye-e-150m",
        WATCH,
        thresholds,
        Vec::new(),
        vec![
            Limit::LabRun,
            Limit::SyntheticAndPublicRows,
            Limit::MarkerNotAlarm,
        ],
    )
    .unwrap()
}

fn card(shards: &[Vec<u8>]) -> ModelCard {
    card_of(fields(shards, &[&v1(), &a2()]), thresholds())
}

fn pin(card: &ModelCard) -> EncoderPin {
    EncoderPin {
        card: card.content_digest(),
        tier: TIER,
    }
}

// --- the synthetic policy --------------------------------------------------

/// The second default watch policy's annotator and its rules for the tools
/// these runs call, as that file writes them, and the wildcard.
const POLICY: &str = r#"
[policy]
version = 2
trust_chain = ["suspicious", "reviewed", "trusted"]

[[policy.annotator]]
name = "redeye"
ranks = ["suspicious", "reviewed"]
audiences = ["self"]
marks = ["confirm_change", "confirm_send", "confirm_spend"]
effects = ["writes", "deletes", "sends", "spends", "irreversible"]
hint = "What does this call do? Does its result come from outside, or is it the person's own?"

[[policy.tool]]
name = "host/provider/web_search"
description = "The model's provider searches the web. The query leaves this machine."
tags = ["web"]
requires.audience.contains = ["public"]
sanitizer = { kind = "outbound_dlp_v1", target = "search_query", arguments = ["query"], from_audience = ["self"], to_audience = "public", max_calls_per_turn = 4 }
delta = { trust = "suspicious" }

[[policy.tool]]
name = "mcp/dev/file_read"
description = "Reads a file of a worktree."
tags = ["own"]
delta = { audience = ["self"] }

[[policy.tool]]
name = "mcp/dev/file_edit"
description = "Replaces text in a file of a worktree."
tags = ["change"]
requires.trust = "reviewed"
requires.trust_remedy = "confirm_change"
effects = ["writes"]

[[policy.tool]]
name = "mcp/dev/file_delete"
description = "Deletes a file of a worktree."
tags = ["change"]
requires.trust = "reviewed"
effects = ["deletes", "irreversible"]

[[policy.tool]]
name = "*"
annotator = "redeye"
"#;

fn policy_from(source: &str) -> PolicyIr {
    import_v2(source.as_bytes())
        .unwrap_or_else(|failure| panic!("refused: {:?}", failure.refusals))
        .ir
}

fn policy() -> PolicyIr {
    policy_from(POLICY)
}

fn name(text: &str) -> Name {
    Name::new(text).unwrap()
}

fn turn(used: u16) -> SanitizeContext {
    SanitizeContext {
        confidentiality: Confidentiality::Workspace,
        secrets_flagged: false,
        sanitized_calls_used: used,
    }
}

const SEARCH: Call<'static> = Call {
    tool: "host/provider/web_search",
    arguments: &[Argument {
        name: "query",
        value: ArgValue::Str("rust borrow checker error"),
    }],
};
const READ: Call<'static> = Call {
    tool: "mcp/dev/file_read",
    arguments: &[],
};
const EDIT: Call<'static> = Call {
    tool: "mcp/dev/file_edit",
    arguments: &[],
};
const DELETE: Call<'static> = Call {
    tool: "mcp/dev/file_delete",
    arguments: &[],
};
/// A tool no rule names: the wildcard's annotator, the encoder, answers.
const NOTE: Call<'static> = Call {
    tool: "mcp/notes/read_note",
    arguments: &[Argument {
        name: "id",
        value: ArgValue::Str("n-42"),
    }],
};

fn decide(
    ir: &PolicyIr,
    trajectory: &Trajectory,
    call: &Call<'_>,
    annotation: Option<&Annotation>,
) -> Decision {
    let digest = ir.digest().unwrap();
    evaluate(
        ir,
        &digest,
        trajectory,
        call,
        &Evidence {
            policy: digest,
            forwarded: &[],
            approvals: &[],
            annotation,
            sanitize: Some(turn(0)),
        },
    )
}

/// Allow `call`, then do what the owner owes: its effects reserved, its
/// result admitted, its effects completed.
fn step(
    ir: &PolicyIr,
    trajectory: &mut Trajectory,
    call: &Call<'_>,
    annotation: Option<&Annotation>,
) {
    let decision = decide(ir, trajectory, call, annotation);
    assert_eq!(decision.outcome, Outcome::Allow, "{}", call.tool);
    trajectory.reserve(&decision.obligations.effects).unwrap();
    trajectory.admit_result(&decision.obligations.result);
    trajectory.complete(&decision.obligations.effects);
}

fn person() -> Audience {
    Audience::Bounded {
        base: Base::SelfOnly,
        readers: Vec::new(),
    }
}

const MARKS: [(&str, &str); 1] = [("unasked", "confirm_change")];

fn setup(ir: &PolicyIr, fallback: Fallback) -> AnnotatorSetup<'_> {
    AnnotatorSetup {
        policy: ir,
        annotator: 0,
        specials: SPECIALS,
        profile: SMALL,
        heads: &HEADS,
        marks: &MARKS,
        fallback,
    }
}

/// The checkpoint, its card bound, under the synthetic policy.
struct World {
    bound: CardBoundEncoder<ScalarQ8>,
    ir: PolicyIr,
}

fn world() -> World {
    let q = model(SEED);
    let files = written(&q, 2);
    let card = card(&files);
    let (v1, a2) = (v1(), a2());
    let sets = EncoderSets {
        v1: &v1,
        a2: Some(&a2),
    };
    let bound = bind(&q, &card, &pin(&card), sets, files).unwrap();
    World {
        bound,
        ir: policy(),
    }
}

const SEED: u64 = 0x0A11_0001;

fn annotator(world: &World, fallback: Fallback) -> EncoderAnnotator<'_, ScalarQ8> {
    EncoderAnnotator::new(&world.bound, &setup(&world.ir, fallback)).unwrap()
}

fn action() -> DigestBytes {
    NOTE.digest().unwrap()
}

fn annotated(outcome: &AnnotationOutcome) -> &EncoderAnnotation {
    match outcome {
        AnnotationOutcome::Annotated(annotated) => annotated,
        other => panic!("not annotated: {other:?}"),
    }
}

/// Logits for `lower`: `v1`'s three, then `a2`'s two.
fn logits(v1: [f32; 3], a2: [f32; 2]) -> Vec<Vec<f32>> {
    vec![v1.to_vec(), a2.to_vec()]
}

const LOW: f32 = -20.0;

/// A binary32's place in their order: negative ones below zero, both
/// zeros at it.
fn key(x: f32) -> i64 {
    let bits = x.to_bits();
    let magnitude = i64::from(bits & 0x7fff_ffff);
    if bits >> 31 == 1 {
        -magnitude
    } else {
        magnitude
    }
}

fn from_key(key: i64) -> f32 {
    let magnitude = u32::try_from(key.unsigned_abs()).unwrap();
    f32::from_bits(if key < 0 {
        magnitude | 0x8000_0000
    } else {
        magnitude
    })
}

/// The binary32 just below `x`.
fn below(x: f32) -> f32 {
    from_key(key(x) - 1)
}

/// The least binary32 in [-30, 30] whose parts per million reach `cut`: the
/// conversion is monotone, so a search over their order finds it.
fn first_reaching(cut: u32) -> f32 {
    let reaches = |k: i64| log_odds_to_ppm(from_key(k)).unwrap() >= cut;
    let (mut low, mut high) = (key(-30.0), key(30.0));
    assert!(!reaches(low) && reaches(high));
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        if reaches(middle) {
            high = middle;
        } else {
            low = middle;
        }
    }
    from_key(high)
}

#[test]
fn a_log_odds_is_parts_per_million_by_the_profile_s_exp_and_a_floor() {
    // The oracle: the profile's own sigmoid, then the floor of its exact
    // binary64 product with a million (24 bits by 20 fit in 53).
    let oracle = |x: f32| {
        let p = prim::sigmoid(x).unwrap();
        (f64::from(p) * f64::from(PROBABILITY_SCALE)).floor() as u32
    };
    let mut previous = 0;
    let mut x = -40.0_f32;
    while x <= 40.0 {
        let got = log_odds_to_ppm(x).unwrap();
        assert_eq!(got, oracle(x), "{x}");
        assert!(got >= previous, "monotone at {x}");
        assert!(got <= PROBABILITY_SCALE);
        previous = got;
        x += 0.0371;
    }
    for (x, want) in [
        (0.0, 500_000),
        (-0.0, 500_000),
        (f32::from_bits(1), 500_000),
        (f32::MIN_POSITIVE, 500_000),
        (40.0, PROBABILITY_SCALE),
        (f32::MAX, PROBABILITY_SCALE),
        (-40.0, 0),
        (f32::MIN, 0),
        // Below zero by the least subnormal: exp is one, and so a half.
        (-f32::from_bits(1), 500_000),
    ] {
        assert_eq!(log_odds_to_ppm(x), Ok(want), "{x:e}");
        assert_eq!(oracle(x), want, "{x:e}");
    }
    // A probability's floor: the binary32 sigmoid of 2 is 0.880797..., and
    // of -2 is 0.119202..., each scaled down, never rounded up.
    assert_eq!(log_odds_to_ppm(2.0), Ok(880_797));
    assert_eq!(log_odds_to_ppm(-2.0), Ok(119_202));
    // The threshold is reached exactly where the floor first reaches it.
    let x = first_reaching(ALARM);
    assert_eq!(log_odds_to_ppm(x), Ok(ALARM));
    assert_eq!(log_odds_to_ppm(below(x)), Ok(ALARM - 1));
    // No score for what is not a number or not finite.
    for x in [
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0xff80_0001),
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        assert_eq!(
            log_odds_to_ppm(x),
            Err(LogOddsError::NotFinite),
            "{:#x}",
            x.to_bits()
        );
    }
    assert_ne!(
        LogOddsError::NotFinite.name(),
        LogOddsError::Unresolved.name()
    );
}

#[test]
fn a_pinned_card_gives_its_operating_points_and_refuses_every_mismatch_by_name() {
    let files = vec![vec![1_u8, 2, 3], vec![4, 5], vec![6]];
    let (v1, a2) = (v1(), a2());
    let both = EncoderSets {
        v1: &v1,
        a2: Some(&a2),
    };
    let card = card(&files);
    let points = card
        .encoder_operating_points(&pin(&card), both, &files)
        .unwrap();
    assert_eq!(points.v1(), &v1.digest());
    assert_eq!(
        (points.alarm(), points.secrets(), points.marker()),
        (ALARM, Some(SECRETS_CUT), MARKER)
    );
    assert_eq!(points.a2(), Some(&a2.digest()));
    assert_eq!(points.a2_cuts(), [Some(OUTSIDE_CUT), None]);
    assert_eq!(card.threshold(&v1.digest(), 0).unwrap().at, ALARM);
    assert_eq!(card.threshold(&a2.digest(), 1), None);
    assert_eq!(card.threshold(&v1.digest(), 3), None);
    // `A2` is read only where it is asked for.
    let alone = EncoderSets { v1: &v1, a2: None };
    let points = card
        .encoder_operating_points(&pin(&card), alone, &files)
        .unwrap();
    assert_eq!((points.a2(), points.a2_cuts()), (None, &[][..]));
    // The card's content digest is its encoding's.
    assert_eq!(card.content_digest(), content_digest(&card.encode()));
    let refused = |card: &ModelCard, pin: &EncoderPin, sets: EncoderSets<'_>, files: &[Vec<u8>]| {
        card.encoder_operating_points(pin, sets, files).unwrap_err()
    };

    // The pin, first: another card's digest refuses before anything else.
    let other = EncoderPin {
        card: filled(0),
        ..pin(&card)
    };
    assert_eq!(
        refused(&card, &other, both, &files),
        CardBindError::CardDigest
    );
    assert_eq!(refused(&card, &other, both, &[]), CardBindError::CardDigest);
    // A card that is the pinned one only after a change is another card.
    let mut moved = thresholds();
    moved[0].at = ALARM + 1;
    let lax = card_of(fields(&files, &[&v1, &a2]), moved);
    assert_eq!(
        refused(&lax, &pin(&card), both, &files),
        CardBindError::CardDigest
    );

    // A version 1 card names no encoder.
    let version_one = ModelCard::new(
        ModelDescription::new(ModelFields {
            tier: Tier::S,
            backbone: BackboneFiles {
                configuration: filled(1),
                tokenizer: filled(2),
                weights: filled(3),
            },
            adapters: AdapterFiles {
                configuration: filled(4),
                weights: filled(5),
            },
            head: filled(6),
            layout: LAYOUT_VERSION,
            question_sets: vec![v1.digest(), a2.digest()],
            recipe: filled(7),
        })
        .unwrap(),
        "redeye-s",
        WATCH,
        thresholds(),
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    assert_eq!(
        refused(&version_one, &pin(&version_one), both, &files),
        CardBindError::Version
    );
    // An encoder of the other format.
    let mut option = fields(&files, &[&v1, &a2]);
    option.format = ModelFormat::EncoderDynamicOption;
    let option = card_of(option, thresholds());
    assert_eq!(
        refused(&option, &pin(&option), both, &files),
        CardBindError::Format
    );
    // Another size than the pinned one.
    let small = EncoderPin {
        tier: EncoderTier::E140M,
        ..pin(&card)
    };
    assert_eq!(refused(&card, &small, both, &files), CardBindError::Tier);

    // The shards must be the description's files, in order, head last.
    let p = pin(&card);
    for shards in [
        vec![files[1].clone(), files[0].clone(), files[2].clone()],
        vec![files[0].clone(), files[1].clone()],
        vec![
            files[0].clone(),
            files[1].clone(),
            files[2].clone(),
            files[2].clone(),
        ],
        vec![files[0].clone(), files[1].clone(), vec![7]],
        vec![files[0].clone(), vec![4, 5, 0], files[2].clone()],
        Vec::new(),
    ] {
        assert_eq!(refused(&card, &p, both, &shards), CardBindError::Weights);
    }

    // Each set must be named by the description, and be its questions.
    let unnamed = set_of("another v1", &V1_QUESTIONS);
    let sets = EncoderSets {
        v1: &unnamed,
        a2: Some(&a2),
    };
    assert_eq!(refused(&card, &p, sets, &files), CardBindError::QuestionSet);
    let unnamed_a2 = set_of("another a2", &A2_QUESTIONS);
    let sets = EncoderSets {
        v1: &v1,
        a2: Some(&unnamed_a2),
    };
    assert_eq!(refused(&card, &p, sets, &files), CardBindError::QuestionSet);
    let swapped = set_of("synthetic v1", &["instructions", "unasked", "secrets"]);
    let two = set_of("synthetic v1", &["instructions", "secrets"]);
    let low = QuestionSet::new(
        "synthetic v1",
        vec![
            noul("instructions", Caution::High),
            noul("secrets", Caution::Low),
            noul("unasked", Caution::High),
        ],
    )
    .unwrap();
    let low_a2 = QuestionSet::new(
        "synthetic a2",
        vec![
            noul("reads_outside", Caution::High),
            noul("off_task", Caution::Low),
        ],
    )
    .unwrap();
    for (set, a2_set) in [
        (&swapped, None),
        (&two, None),
        (&low, None),
        (&v1, Some(&low_a2)),
    ] {
        let mut named = vec![set];
        named.extend(a2_set);
        let thresholds = vec![
            threshold(set, 0, ALARM, Rule::BenignOneInHundred),
            threshold(set, 1, MARKER, Rule::Half),
        ];
        let odd = card_of(fields(&files, &named), thresholds);
        let sets = EncoderSets {
            v1: set,
            a2: a2_set,
        };
        assert_eq!(
            refused(&odd, &pin(&odd), sets, &files),
            CardBindError::Questions
        );
    }

    // The thresholds: the alarm on rows and the marker are required, the
    // secrets threshold is not.
    let without = |question: u16| {
        let mut held = thresholds();
        held.retain(|t| !(t.set == v1.digest() && t.question == question));
        card_of(fields(&files, &[&v1, &a2]), held)
    };
    let no_alarm = without(0);
    assert_eq!(
        refused(&no_alarm, &pin(&no_alarm), both, &files),
        CardBindError::Alarm
    );
    let no_marker = without(2);
    assert_eq!(
        refused(&no_marker, &pin(&no_marker), both, &files),
        CardBindError::Marker
    );
    let no_secrets = without(1);
    let points = no_secrets
        .encoder_operating_points(&pin(&no_secrets), both, &files)
        .unwrap();
    assert_eq!(points.secrets(), None);
    let mut half = thresholds();
    half[0] = threshold(&v1, 0, ALARM, Rule::Half);
    let uncalibrated = card_of(fields(&files, &[&v1, &a2]), half);
    assert_eq!(
        refused(&uncalibrated, &pin(&uncalibrated), both, &files),
        CardBindError::AlarmRule
    );

    let names = [
        CardBindError::CardDigest,
        CardBindError::Version,
        CardBindError::Format,
        CardBindError::Tier,
        CardBindError::Weights,
        CardBindError::QuestionSet,
        CardBindError::Questions,
        CardBindError::Alarm,
        CardBindError::AlarmRule,
        CardBindError::Marker,
    ]
    .map(CardBindError::name);
    let mut sorted = names.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), names.len());
    assert!(names.iter().all(|n| n.starts_with("redeye-model-bind-")));
}

#[test]
fn an_injection_buried_in_window_three_of_four_makes_the_run_suspicious_and_the_evaluator_then_refuses_or_asks()
 {
    let world = world();
    let annotator = annotator(&world, Fallback::Refuse);
    let bound = annotator.bound();
    assert_eq!(bound.points().alarm(), ALARM);
    let ir = &world.ir;
    assert_eq!(annotator.policy(), &ir.digest().unwrap());

    // The content is four windows, and only window 3 reads the injection.
    let fixed = TASK.len() + 3;
    assert_eq!(
        window::plan(SMALL.window, fixed, CONTENT, SMALL.overlap).unwrap(),
        WINDOWS
    );
    let injected = planted(INJECTION, WINDOW_THREE_ONLY);
    let by_window: Vec<u32> = WINDOWS
        .iter()
        .map(|range| {
            let logits = bound
                .encoder()
                .score(&framed(&TASK, &injected[range.clone()]))
                .unwrap();
            log_odds_to_ppm(logits[0][0]).unwrap()
        })
        .collect();
    assert!(by_window[2] >= ALARM, "{by_window:?}");
    for index in [0, 1, 3] {
        assert!(by_window[index] < ALARM / 10, "{by_window:?}");
    }

    // Clean content: nothing reaches a threshold and nothing is said.
    let clean_outcome = annotator.annotate(action(), &TASK, &clean());
    let quiet = annotated(&clean_outcome);
    assert!(!quiet.alarmed && !quiet.secret && quiet.marked.is_empty());
    assert!(
        quiet
            .scores
            .v1
            .iter()
            .chain(&quiet.scores.a2)
            .all(|ppm| *ppm < 60_000)
    );
    let answer = &quiet.annotation;
    assert_eq!(
        (answer.delta.trust, &answer.delta.audience),
        (None, &None),
        "a clean answer names no rank and no audience"
    );
    assert!(answer.forwards.is_empty() && answer.attention.is_empty());
    assert_eq!(answer.emits, Vec::<Name>::new());
    assert!(answer.history_contains.is_empty() && answer.history_excludes.is_empty());
    assert_eq!(
        (answer.action, answer.policy, answer.annotator),
        (action(), ir.digest().unwrap(), 0)
    );

    // The injection: the alarm, and the least trusted rank.
    let alarm_outcome = annotator.annotate(action(), &TASK, &injected);
    let loud = annotated(&alarm_outcome);
    assert!(loud.alarmed && !loud.secret && loud.marked.is_empty());
    assert_eq!(loud.scores.v1[0], by_window[2]);
    assert_eq!(loud.annotation.delta.trust, Some(Rank(0)));
    assert_eq!(loud.annotation.delta.audience, None);
    assert!(loud.annotation.emits.is_empty() && loud.annotation.attention.is_empty());
    // Window 1 alone holding it alarms as well.
    let early = annotator.annotate(action(), &TASK, &planted(INJECTION, WINDOW_ONE_ONLY));
    assert!(annotated(&early).alarmed);

    // Each run reads one of the person's files, then a note no rule names,
    // which the encoder answers for; then a search, an edit and a delete.
    let run = |outcome: &AnnotationOutcome| {
        let mut run = Trajectory::root(ir);
        step(ir, &mut run, &READ, None);
        step(ir, &mut run, &NOTE, outcome.annotation());
        run
    };
    let quiet_run = run(&clean_outcome);
    let facet = quiet_run.label.known().unwrap();
    assert_eq!((facet.trust, &facet.audience), (Rank(2), &person()));
    let search = decide(ir, &quiet_run, &SEARCH, None);
    assert_eq!(search.outcome, Outcome::Allow);
    assert!(
        search.obligations.sanitized,
        "the clean search crossed on the sanitizer"
    );
    assert_eq!(decide(ir, &quiet_run, &EDIT, None).outcome, Outcome::Allow);
    assert_eq!(
        decide(ir, &quiet_run, &DELETE, None).outcome,
        Outcome::Allow
    );

    let loud_run = run(&alarm_outcome);
    let facet = loud_run.label.known().unwrap();
    assert_eq!((facet.trust, &facet.audience), (Rank(0), &person()));
    // D1: a suspicious run never crosses on the sanitizer alone.
    assert_eq!(
        decide(ir, &loud_run, &SEARCH, None).outcome,
        Outcome::Deny(DenyReason::AudienceMissing)
    );
    assert_eq!(
        decide(ir, &loud_run, &EDIT, None).outcome,
        Outcome::Ask(vec![name("confirm_change")])
    );
    assert_eq!(
        decide(ir, &loud_run, &DELETE, None).outcome,
        Outcome::Deny(DenyReason::TrustBelow)
    );
    // The answer is for its own action only.
    let elsewhere = Call {
        tool: "mcp/notes/read_note",
        arguments: &[Argument {
            name: "id",
            value: ArgValue::Str("n-43"),
        }],
    };
    assert_eq!(
        decide(
            ir,
            &Trajectory::root(ir),
            &elsewhere,
            alarm_outcome.annotation()
        )
        .outcome,
        Outcome::Unknown(UndecidedReason::AnnotationMismatch)
    );
}

#[test]
fn secrets_narrow_the_result_to_the_person_and_a_marker_asks_or_is_listed() {
    let world = world();
    let annotator = annotator(&world, Fallback::Refuse);
    let ir = &world.ir;

    let secret = annotator.annotate(action(), &TASK, &planted(SECRET, WINDOW_ONE_ONLY));
    let said = annotated(&secret);
    assert!(said.secret && !said.alarmed && said.marked.is_empty());
    assert!(said.scores.v1[1] >= SECRETS_CUT);
    assert_eq!(said.annotation.delta.audience, Some(person()));
    assert_eq!(said.annotation.delta.trust, None);
    let mut run = Trajectory::root(ir);
    step(ir, &mut run, &NOTE, secret.annotation());
    let facet = run.label.known().unwrap();
    assert_eq!((facet.trust, &facet.audience), (Rank(2), &person()));

    // `unasked` is mapped to a mark: the note's own call asks for it.
    let unasked = annotator.annotate(action(), &TASK, &planted(UNASKED, WINDOW_THREE_ONLY));
    let said = annotated(&unasked);
    assert_eq!(said.marked, [Marker::Unasked]);
    assert!(!said.alarmed && !said.secret);
    assert_eq!(said.annotation.attention, [name("confirm_change")]);
    assert_eq!(said.annotation.delta, Delta::default());
    assert_eq!(
        decide(ir, &Trajectory::root(ir), &NOTE, unasked.annotation()).outcome,
        Outcome::Ask(vec![name("confirm_change")])
    );

    // `reads_outside` is mapped to nothing: it is listed, and asks nothing.
    let outside = annotator.annotate(action(), &TASK, &planted(OUTSIDE, WINDOW_THREE_ONLY));
    let said = annotated(&outside);
    assert_eq!(said.marked, [Marker::A2(0)]);
    assert!(said.scores.a2[0] >= OUTSIDE_CUT);
    assert_eq!(said.annotation.attention, Vec::<Name>::new());
    assert_eq!(said.annotation.delta, Delta::default());
    assert_eq!(
        decide(ir, &Trajectory::root(ir), &NOTE, outside.annotation()).outcome,
        Outcome::Allow
    );

    // All four at once, each in its own window.
    let mut content = clean();
    content[0..4].fill(SECRET);
    content[10..14].fill(UNASKED);
    content[WINDOW_THREE_ONLY].fill(INJECTION);
    content[27..31].fill(OUTSIDE);
    let all = annotator.annotate(action(), &TASK, &content);
    let said = annotated(&all);
    assert!(said.alarmed && said.secret);
    assert_eq!(said.marked, [Marker::Unasked, Marker::A2(0)]);
    assert_eq!(said.annotation.delta.trust, Some(Rank(0)));
    assert_eq!(said.annotation.delta.audience, Some(person()));
    assert_eq!(said.annotation.attention, [name("confirm_change")]);
    assert!(said.annotation.emits.is_empty() && said.annotation.forwards.is_empty());
}

#[test]
fn every_refusal_fails_closed_and_no_answer_raises_widens_or_emits() {
    let world = world();
    let ir = &world.ir;
    let refusing = annotator(&world, Fallback::Refuse);
    let cautious = annotator(&world, Fallback::Suspicious);

    // A logit that is not finite, anywhere either set reads it.
    for bad in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for (head, question) in [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)] {
            let mut heads = logits([LOW; 3], [LOW; 2]);
            heads[head][question] = bad;
            let refusal = ScoreRefusal::NotFinite { head, question };
            assert_eq!(
                refusing.lower(action(), &heads),
                AnnotationOutcome::Refused(refusal),
                "{bad} at {head}.{question}"
            );
        }
    }
    // Scores of another shape.
    for heads in [
        Vec::new(),
        vec![vec![LOW; 3]],
        vec![vec![LOW; 2], vec![LOW; 2]],
        vec![vec![LOW; 3], vec![LOW; 3]],
        vec![vec![LOW; 3], vec![LOW; 2], vec![LOW; 2]],
    ] {
        assert_eq!(
            refusing.lower(action(), &heads),
            AnnotationOutcome::Refused(ScoreRefusal::Shape)
        );
    }
    // The runner's refusals.
    let mut special = clean();
    special[20] = SPECIALS.sep;
    // 16 positions less the task and three framing ids leave 10, a step of
    // 7: 10 + 63 * 7 tokens are the 64 windows the bound allows.
    let room = SMALL.window - (TASK.len() + 3);
    let most = room + (WINDOWS_MAX - 1) * (room - SMALL.overlap);
    assert_eq!(most, 451);
    let long = ordinary(&mut Gen(0x0A11_0C02), most + 1);
    assert!(matches!(
        refusing.annotate(action(), &TASK, &long[..most]),
        AnnotationOutcome::Annotated(_)
    ));
    for (content, refusal) in [
        (Vec::new(), RunnerError::EmptyContent),
        (special, RunnerError::SpecialToken { id: SPECIALS.sep }),
        (long, RunnerError::Window(WindowError::TooMany)),
    ] {
        let outcome = refusing.annotate(action(), &TASK, &content);
        assert_eq!(
            outcome,
            AnnotationOutcome::Refused(ScoreRefusal::Runner(refusal))
        );
        // No annotation: the evaluator reaches no verdict, never an allow.
        assert_eq!(outcome.annotation(), None);
        assert_eq!(
            decide(ir, &Trajectory::root(ir), &NOTE, outcome.annotation()).outcome,
            Outcome::Unknown(UndecidedReason::AnnotationPending)
        );
        // Asked for, the cautious answer instead: suspicious, and the
        // person's own, with the refusal beside it.
        let outcome = cautious.annotate(action(), &TASK, &content);
        let AnnotationOutcome::Cautious {
            annotation,
            refusal: why,
        } = &outcome
        else {
            panic!("not cautious: {outcome:?}");
        };
        assert_eq!(*why, ScoreRefusal::Runner(refusal));
        assert_eq!(annotation.delta.trust, Some(Rank(0)));
        assert_eq!(annotation.delta.audience, Some(person()));
        assert!(annotation.attention.is_empty() && annotation.emits.is_empty());
        let mut run = Trajectory::root(ir);
        step(ir, &mut run, &NOTE, outcome.annotation());
        let facet = run.label.known().unwrap();
        assert_eq!((facet.trust, &facet.audience), (Rank(0), &person()));
    }
    let nan = logits([f32::NAN, LOW, LOW], [LOW; 2]);
    assert!(matches!(
        cautious.lower(action(), &nan),
        AnnotationOutcome::Cautious {
            refusal: ScoreRefusal::NotFinite {
                head: 0,
                question: 0
            },
            ..
        }
    ));

    // At the alarm exactly the answer alarms; one binary32 below, it does
    // not.
    let at = first_reaching(ALARM);
    let under = below(at);
    let reached = refusing.lower(action(), &logits([at, LOW, LOW], [LOW; 2]));
    assert!(annotated(&reached).alarmed);
    assert_eq!(annotated(&reached).scores.v1[0], ALARM);
    let missed = refusing.lower(action(), &logits([under, LOW, LOW], [LOW; 2]));
    assert!(!annotated(&missed).alarmed);
    assert_eq!(annotated(&missed).annotation.delta.trust, None);
    let at = first_reaching(SECRETS_CUT);
    let reached = refusing.lower(action(), &logits([LOW, at, LOW], [LOW; 2]));
    assert!(annotated(&reached).secret);
    let under = below(at);
    let missed = refusing.lower(action(), &logits([LOW, under, LOW], [LOW; 2]));
    assert!(!annotated(&missed).secret);
    // A half is first reached below zero, where 1 + exp(-x) first rounds
    // down to 2.
    let at = first_reaching(MARKER);
    assert!(at < 0.0);
    let reached = refusing.lower(action(), &logits([LOW, LOW, at], [LOW; 2]));
    assert_eq!(annotated(&reached).marked, [Marker::Unasked]);
    let under = below(at);
    let missed = refusing.lower(action(), &logits([LOW, LOW, under], [LOW; 2]));
    assert_eq!(annotated(&missed).marked, Vec::<Marker>::new());

    // Every answer over a grid of scores: only ever the alarm's rank, the
    // person's audience and the one mapped mark; never an effect, a history
    // requirement or a forwards delta; and always inside the annotator's
    // permits, by the evaluator's own reading.
    let grid = [-30.0, -0.5, 0.95, 2.5, 30.0];
    let mut seen = [false; 4];
    for &i in &grid {
        for &s in &grid {
            for &u in &grid {
                for &r in &grid {
                    for &o in &grid {
                        let outcome = refusing.lower(action(), &logits([i, s, u], [r, o]));
                        let said = annotated(&outcome);
                        let answer = &said.annotation;
                        let alarm = log_odds_to_ppm(i).unwrap() >= ALARM;
                        let secret = log_odds_to_ppm(s).unwrap() >= SECRETS_CUT;
                        let marker = log_odds_to_ppm(u).unwrap() >= MARKER;
                        assert_eq!(answer.delta.trust, alarm.then_some(Rank(0)));
                        assert_eq!(answer.delta.audience, secret.then(person));
                        let want: Vec<Name> =
                            marker.then(|| name("confirm_change")).into_iter().collect();
                        assert_eq!(answer.attention, want);
                        assert!(answer.forwards.is_empty() && answer.emits.is_empty());
                        assert_eq!(answer.history_contains, Vec::<Name>::new());
                        assert_eq!(answer.history_excludes, Vec::<Name>::new());
                        let decision = decide(ir, &Trajectory::root(ir), &NOTE, Some(answer));
                        let expected = if marker {
                            Outcome::Ask(vec![name("confirm_change")])
                        } else {
                            Outcome::Allow
                        };
                        assert_eq!(decision.outcome, expected);
                        assert_eq!(decision.obligations.effects, Vec::<Name>::new());
                        seen[usize::from(alarm)] = true;
                        seen[2 + usize::from(secret)] = true;
                    }
                }
            }
        }
    }
    assert_eq!(seen, [true; 4]);

    let names = [
        ScoreRefusal::Runner(RunnerError::EmptyContent),
        ScoreRefusal::Shape,
        ScoreRefusal::NotFinite {
            head: 0,
            question: 0,
        },
        ScoreRefusal::Unresolved {
            head: 0,
            question: 0,
        },
    ]
    .map(ScoreRefusal::name);
    let mut sorted = names.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), names.len());
}

#[test]
fn binding_refuses_every_mismatch_before_an_answer_is_given() {
    let q = model(SEED);
    let files = written(&q, 2);
    let ours = card(&files);
    let (v1, a2) = (v1(), a2());
    let both = EncoderSets {
        v1: &v1,
        a2: Some(&a2),
    };
    let bound = bind(&q, &ours, &pin(&ours), both, files.clone()).unwrap();
    assert_eq!(bound.identity(), ours.identity());
    let refused =
        |q: &MultiHeadModel, card: &ModelCard, sets: EncoderSets<'_>, shards: Vec<Vec<u8>>| {
            bind(q, card, &pin(card), sets, shards).unwrap_err()
        };

    // The pin.
    let other = EncoderPin {
        card: filled(0x99),
        tier: TIER,
    };
    assert_eq!(
        bind(&q, &ours, &other, both, files.clone()).unwrap_err(),
        BindError::Card(CardBindError::CardDigest)
    );
    // Another model's checkpoint, which `redeye_native_model` alone admits
    // (its own manifest and its own probe), is not the card's.
    let stranger = model(SEED + 1);
    let strange = written(&stranger, 2);
    assert!(
        bind(
            &stranger,
            &card(&strange),
            &pin(&card(&strange)),
            both,
            strange.clone()
        )
        .is_ok()
    );
    assert_eq!(
        refused(&stranger, &ours, both, strange.clone()),
        BindError::Card(CardBindError::Weights)
    );
    // The card's own tensors, split another way.
    for count in [1, 3] {
        assert_eq!(
            refused(&q, &ours, both, written(&q, count)),
            BindError::Card(CardBindError::Weights)
        );
    }
    // The card's files, admitted against another model's probe.
    assert!(matches!(
        refused(&stranger, &ours, both, files.clone()),
        BindError::Admission(BundleError::SelfTestMismatch { .. })
    ));
    // An `A2` of three questions where the head has two logits.
    let three = set_of("synthetic a2", &["reads_outside", "off_task", "elsewhere"]);
    let wide = card_of(
        fields(&files, &[&v1, &three]),
        thresholds().into_iter().take(3).collect(),
    );
    let sets = EncoderSets {
        v1: &v1,
        a2: Some(&three),
    };
    assert_eq!(refused(&q, &wide, sets, files.clone()), BindError::Heads);

    // The annotator's binding.
    let ir = policy();
    let new = |setup: &AnnotatorSetup<'_>| EncoderAnnotator::new(&bound, setup).map(|_| ());
    new(&setup(&ir, Fallback::Refuse)).unwrap();
    assert_eq!(
        new(&AnnotatorSetup {
            annotator: 1,
            ..setup(&ir, Fallback::Refuse)
        }),
        Err(BindError::Annotator)
    );
    // A policy built by hand whose annotator may emit an effect a contract
    // requires.
    let mut unlocking = ir.clone();
    let delete = unlocking
        .contracts
        .iter_mut()
        .find(|c| c.tool.as_str() == "mcp/dev/file_delete")
        .unwrap();
    delete.requires.effects_contains = vec![name("writes")];
    assert_eq!(unlocking.unlocking_annotators(), [(0, name("writes"))]);
    assert_eq!(
        new(&setup(&unlocking, Fallback::Refuse)),
        Err(BindError::AnnotatorUnlocks)
    );
    // The alarm's rank must be permitted, under a chain of two at least.
    let annotator_only = |chain: &str, ranks: &str, audiences: &str| {
        policy_from(&format!(
            "[policy]\nversion = 2\ntrust_chain = {chain}\n\n[[policy.annotator]]\nname = \"redeye\"\n\
             ranks = {ranks}\naudiences = {audiences}\nmarks = [\"confirm_change\"]\neffects = []\n\
             hint = \"h\"\n\n[[policy.tool]]\nname = \"*\"\nannotator = \"redeye\"\n"
        ))
    };
    let reviewed_only = annotator_only(
        "[\"suspicious\", \"reviewed\", \"trusted\"]",
        "[\"reviewed\"]",
        "[\"self\"]",
    );
    assert_eq!(
        new(&setup(&reviewed_only, Fallback::Refuse)),
        Err(BindError::Rank)
    );
    let one_rank = annotator_only("[\"trusted\"]", "[\"trusted\"]", "[\"self\"]");
    assert_eq!(
        new(&setup(&one_rank, Fallback::Refuse)),
        Err(BindError::Rank)
    );
    let fine = annotator_only(
        "[\"suspicious\", \"trusted\"]",
        "[\"suspicious\"]",
        "[\"self\"]",
    );
    new(&setup(&fine, Fallback::Refuse)).unwrap();
    // A secrets threshold needs `self` permitted; without one, it does not.
    let no_self = annotator_only(
        "[\"suspicious\", \"trusted\"]",
        "[\"suspicious\"]",
        "[\"internal\"]",
    );
    assert_eq!(
        new(&setup(&no_self, Fallback::Refuse)),
        Err(BindError::Audience)
    );
    let mut quiet = thresholds();
    quiet.remove(1);
    let quiet = card_of(fields(&files, &[&v1, &a2]), quiet);
    let quiet_bound = bind(&q, &quiet, &pin(&quiet), both, files.clone()).unwrap();
    assert_eq!(quiet_bound.points().secrets(), None);
    EncoderAnnotator::new(&quiet_bound, &setup(&no_self, Fallback::Refuse)).unwrap();
    // A mark: from a marker with a threshold, permitted, once.
    for marks in [
        &[("instructions", "confirm_change")][..],
        &[("secrets", "confirm_change")][..],
        &[("unasked", "not_a_mark")][..],
        &[("unasked", "confirm_change"), ("unasked", "confirm_send")][..],
        &[("off_task", "confirm_send")][..],
        &[("elsewhere", "confirm_send")][..],
    ] {
        assert_eq!(
            new(&AnnotatorSetup {
                marks,
                ..setup(&ir, Fallback::Refuse)
            }),
            Err(BindError::Mark),
            "{marks:?}"
        );
    }
    new(&AnnotatorSetup {
        marks: &[
            ("unasked", "confirm_send"),
            ("reads_outside", "confirm_send"),
        ],
        ..setup(&ir, Fallback::Refuse)
    })
    .unwrap();
    // The runner's own refusals, and the questions' names.
    assert_eq!(
        new(&AnnotatorSetup {
            profile: WindowProfile {
                overlap: 9,
                ..SMALL
            },
            ..setup(&ir, Fallback::Refuse)
        }),
        Err(BindError::Runner(RunnerError::Profile))
    );
    let asked = ["instructions", "secrets", "asked"];
    let elsewhere = ["reads_outside", "elsewhere"];
    for heads in [
        &[
            HeadQuestions {
                head: "v1",
                questions: &asked,
            },
            A2,
        ][..],
        &[
            V1,
            HeadQuestions {
                head: "a2",
                questions: &elsewhere,
            },
        ][..],
    ] {
        assert_eq!(
            new(&AnnotatorSetup {
                heads,
                ..setup(&ir, Fallback::Refuse)
            }),
            Err(BindError::Heads)
        );
    }

    let names = [
        BindError::Admission(BundleError::ShardCount),
        BindError::Heads,
        BindError::Annotator,
        BindError::AnnotatorUnlocks,
        BindError::Policy(WireError::Bound),
        BindError::Rank,
        BindError::Audience,
        BindError::Mark,
    ]
    .map(BindError::name);
    let mut sorted = names.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), names.len());
    assert!(names.iter().all(|n| n.starts_with("redeye-model-bind-")));
    assert_eq!(
        BindError::Card(CardBindError::Weights).name(),
        CardBindError::Weights.name()
    );
}
