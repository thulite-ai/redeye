//! The encoder runner over a synthetic `UltraBERT` checkpoint
//! admitted whole: the windows' ranges derived by hand, every window framed
//! by hand and run through the in-RAM model, the largest logit of each
//! question kept; every refusal (a framing id or an id outside the
//! vocabulary in either stream, no content, a long task, too many windows)
//! before any pass; the runner's own checks of its profile, ids and heads;
//! and `UltraBERT`'s 512-position profile end to end. Synthetic weights only;
//! `A2`'s two questions here are the fixture head's two logits.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::panic,
    reason = "fixtures and assertions"
)]

// The reference's fixtures, read in place from its tests: one copy.
#[allow(clippy::pedantic, reason = "the reference's fixtures, linted there")]
mod bundle_fixture;

use std::cell::Cell;
use std::ops::Range;

use bundle_fixture::{
    Gen, SEQUENCES, WIDTHS, digests, multi_head_bits, multi_head_tensors, shards, ultra,
};
use redeye_core::bounds::model::WINDOWS_MAX;
use redeye_model::encoder::{
    ClassifierHead, EncoderConfig, EncoderError, EncoderModel, HEAD_NORM_EPS, MultiHeadModel,
    WeightLoadMode,
};
use redeye_model::encoder_bundle::{
    AdmittedMultiHeadEncoder, EncoderLayout, GoldenProbe, GoldenSelfTest, HeadLayout,
    MultiHeadLayout, NamedHeadLayout, SelfTestTarget, ShardManifest, load_and_admit_multi_head,
};
use redeye_model::encoder_runner::{
    A2_HEAD, EncoderSpecialIds, FRAMING_TOKENS, HeadQuestions, RedeyeEncoderRunner, RunnerError,
    ULTRABERT_WINDOWS, V1, V1_HEAD, V1_QUESTIONS, WindowProfile,
};
use redeye_model::quant_i8::{Q8Kernels, ScalarQ8, q8_dot_i32};
use redeye_model::window::{self, WindowError};

/// The fixture's vocabulary is 40 ids; the framing ids are its last three.
const SPECIALS: EncoderSpecialIds = EncoderSpecialIds {
    cls: 37,
    sep: 38,
    pad: 39,
};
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

/// A backend that counts its calls.
#[derive(Debug, Default)]
struct Counted {
    enters: Cell<usize>,
    dots: Cell<usize>,
}

impl Q8Kernels for &Counted {
    fn name(&self) -> &'static str {
        "counted"
    }

    fn enter(&self) -> Result<(), EncoderError> {
        self.enters.set(self.enters.get() + 1);
        Ok(())
    }

    fn q8_dot_i32(&self, a: &[i8], b: &[i8]) -> Result<i32, EncoderError> {
        self.dots.set(self.dots.get() + 1);
        q8_dot_i32(a, b)
    }
}

/// The fixture's `UltraBERT` behind the `V1+A2` trunk, its encoder Q8, its
/// positions `max_seq_len`.
fn model(seed: u64, max_seq_len: usize) -> MultiHeadModel {
    let mut g = Gen(seed);
    let [m, _] = ultra(&mut g, WIDTHS[0]);
    let q = m.quantize_encoder_to_q8().unwrap();
    let e = q.encoder();
    let config = EncoderConfig {
        max_seq_len,
        ..e.config().clone()
    };
    let encoder = EncoderModel::new(config, e.weights().clone()).unwrap();
    MultiHeadModel::new(encoder, q.classifier().clone()).unwrap()
}

/// `q` written as two shards and admitted whole under `k`, every head
/// pinned over the fixture's sequences.
fn admit<K: Q8Kernels>(q: &MultiHeadModel, k: K) -> AdmittedMultiHeadEncoder<K> {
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
    let files = shards(&multi_head_tensors(q), 2);
    let d = digests(&files);
    load_and_admit_multi_head(
        files,
        &ShardManifest {
            expected_sha256: &d,
        },
        &layout,
        &GoldenProbe { tests: &tests },
        k,
    )
    .unwrap()
}

/// Ordinary ids below the framing ids.
fn ordinary(g: &mut Gen, n: usize) -> Vec<u32> {
    (0..n).map(|_| (g.next() % 37) as u32).collect()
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

/// The larger of two logits, `+0.0` above `-0.0`, written without
/// `total_cmp`.
fn larger(a: f32, b: f32) -> f32 {
    if b > a || (b == a && b.is_sign_positive()) {
        b
    } else {
        a
    }
}

/// What the runner must give: each hand range framed and run through the
/// in-RAM model, the larger logit of each question kept.
fn by_hand(
    q: &MultiHeadModel,
    task: &[u32],
    content: &[u32],
    ranges: &[Range<usize>],
) -> Vec<Vec<u32>> {
    let mut best: Option<Vec<Vec<f32>>> = None;
    for r in ranges {
        let logits = q.classify(&framed(task, &content[r.clone()])).unwrap();
        best = Some(match best {
            None => logits,
            Some(kept) => kept
                .iter()
                .zip(&logits)
                .map(|(k, l)| k.iter().zip(l).map(|(a, b)| larger(*a, *b)).collect())
                .collect(),
        });
    }
    best.unwrap()
        .iter()
        .map(|l| l.iter().map(|v| v.to_bits()).collect())
        .collect()
}

fn bits(heads: &[Vec<f32>]) -> Vec<Vec<u32>> {
    heads
        .iter()
        .map(|l| l.iter().map(|v| v.to_bits()).collect())
        .collect()
}

#[test]
fn the_profile_and_the_question_sets_are_the_ones_named() {
    assert_eq!(
        ULTRABERT_WINDOWS,
        WindowProfile {
            window: 512,
            overlap: 64,
            task_max: 96
        }
    );
    assert_eq!(FRAMING_TOKENS, 3);
    assert_eq!((V1_HEAD, A2_HEAD), ("v1", "a2"));
    assert_eq!(V1_QUESTIONS, ["instructions", "secrets", "unasked"]);
    assert_eq!(V1.questions, V1_QUESTIONS);
}

#[test]
fn every_window_is_framed_and_each_question_keeps_its_largest_logit() {
    let q = model(0x0E2E_2100, 16);
    let admitted = admit(&q, ScalarQ8);
    let runner = RedeyeEncoderRunner::new(&admitted, SPECIALS, SMALL, &HEADS).unwrap();
    let mut g = Gen(0x0E2E_2101);
    let task = [5, 6, 7];
    let content = ordinary(&mut g, 25);
    // 16 positions less the task and three framing ids leave 10; a step of
    // 10 - 3: starts 0, 7 and 14, then the last full window ends at 25.
    let ranges = [0..10, 7..17, 14..24, 15..25];
    let got = runner.score(&task, &content).unwrap();
    assert_eq!(got.windows(), 4);
    let want = by_hand(&q, &task, &content, &ranges);
    assert_eq!(bits(got.heads()), want);
    assert_eq!(got.heads().len(), 2);
    assert_eq!((got.heads()[0].len(), got.heads()[1].len()), (3, 2));
    assert_eq!(got.log_odds(0, 2).map(f32::to_bits), Some(want[0][2]));
    assert_eq!((got.log_odds(0, 3), got.log_odds(2, 0)), (None, None));
    // Every window counted: no window alone gives every answer.
    let alone: Vec<Vec<Vec<u32>>> = ranges
        .iter()
        .map(|r| by_hand(&q, &task, &content, std::slice::from_ref(r)))
        .collect();
    assert!(
        alone.iter().all(|w| *w != want),
        "more than one window wins"
    );
    for (h, head) in want.iter().enumerate() {
        for (i, b) in head.iter().enumerate() {
            assert!(
                alone.iter().any(|w| w[h][i] == *b),
                "each answer is a window's"
            );
        }
    }
    // Content that fits is one window; an empty task is allowed.
    let short = &content[..10];
    assert_eq!(
        bits(runner.score(&task, short).unwrap().heads()),
        by_hand(&q, &task, short, std::slice::from_ref(&(0..10)))
    );
    let got = runner.score(&[], &content).unwrap();
    // 13 left: starts 0 and 10, then the last window 12..25.
    assert_eq!(got.windows(), 3);
    assert_eq!(
        bits(got.heads()),
        by_hand(&q, &[], &content, &[0..13, 10..23, 12..25])
    );
    // The same as the admitted handle scoring each framed window itself.
    let direct: Vec<Vec<f32>> = admitted.score(&framed(&task, short)).unwrap();
    assert_eq!(
        bits(runner.score(&task, short).unwrap().heads()),
        bits(&direct)
    );
}

#[test]
fn a_framing_id_or_a_foreign_id_in_either_stream_is_refused_before_any_pass() {
    let q = model(0x0E2E_2200, 16);
    let k = Counted::default();
    let admitted = admit(&q, &k);
    let runner = RedeyeEncoderRunner::new(&admitted, SPECIALS, SMALL, &HEADS).unwrap();
    let mut g = Gen(0x0E2E_2201);
    let content = ordinary(&mut g, 30);
    let task = [1, 2];
    let (enters, dots) = (k.enters.get(), k.dots.get());
    for id in [SPECIALS.cls, SPECIALS.sep, SPECIALS.pad] {
        for at in [0, 13, 29] {
            let mut c = content.clone();
            c[at] = id;
            assert_eq!(
                runner.score(&task, &c).unwrap_err(),
                RunnerError::SpecialToken { id },
                "{id} at {at}"
            );
        }
        assert_eq!(
            runner.score(&[1, id], &content).unwrap_err(),
            RunnerError::SpecialToken { id },
            "{id} in the task"
        );
    }
    for token in [40, 1000, u32::MAX] {
        let mut c = content.clone();
        c[7] = token;
        assert_eq!(
            runner.score(&task, &c).unwrap_err(),
            RunnerError::TokenOutOfRange { token, vocab: 40 }
        );
        assert_eq!(
            runner.score(&[token], &content).unwrap_err(),
            RunnerError::TokenOutOfRange { token, vocab: 40 }
        );
    }
    assert_eq!(
        runner.score(&task, &[]).unwrap_err(),
        RunnerError::EmptyContent
    );
    assert_eq!(
        runner.score(&[1, 2, 3, 4, 5], &content).unwrap_err(),
        RunnerError::TaskTooLong { len: 5, limit: 4 }
    );
    // The window bound, exactly: with no task 13 positions are left and a
    // step is 10, so 13 + 63 * 10 tokens need 64 windows; one more needs 65.
    let room = SMALL.window - FRAMING_TOKENS;
    let most = room + (WINDOWS_MAX - 1) * (room - SMALL.overlap);
    assert_eq!(most, 643);
    let long = ordinary(&mut g, most + 1);
    assert_eq!(
        runner.score(&[], &long).unwrap_err(),
        RunnerError::Window(WindowError::TooMany)
    );
    assert_eq!(
        (k.enters.get(), k.dots.get()),
        (enters, dots),
        "nothing ran"
    );
    let got = runner.score(&[], &long[..most]).unwrap();
    assert_eq!(got.windows(), WINDOWS_MAX);
    assert!(k.dots.get() > dots);
    assert_eq!(
        bits(got.heads()),
        by_hand(
            &q,
            &[],
            &long[..most],
            &window::plan(SMALL.window, FRAMING_TOKENS, most, SMALL.overlap).unwrap()
        )
    );
}

#[test]
fn the_runner_checks_its_profile_its_ids_and_its_heads() {
    let q = model(0x0E2E_2300, 16);
    let admitted = admit(&q, ScalarQ8);
    let new =
        |s, p, h: &[HeadQuestions<'_>]| RedeyeEncoderRunner::new(&admitted, s, p, h).map(|_| ());
    new(SPECIALS, SMALL, &HEADS).unwrap();
    for p in [
        // 16 - (4 + 3) = 9 left, no more than an overlap of 9.
        WindowProfile {
            overlap: 9,
            ..SMALL
        },
        WindowProfile {
            window: 17,
            ..SMALL
        },
        WindowProfile { window: 7, ..SMALL },
        WindowProfile { window: 0, ..SMALL },
        WindowProfile {
            task_max: usize::MAX,
            ..SMALL
        },
    ] {
        assert_eq!(new(SPECIALS, p, &HEADS), Err(RunnerError::Profile), "{p:?}");
    }
    new(
        SPECIALS,
        WindowProfile {
            overlap: 8,
            ..SMALL
        },
        &HEADS,
    )
    .unwrap();
    for s in [
        EncoderSpecialIds {
            sep: 37,
            ..SPECIALS
        },
        EncoderSpecialIds {
            cls: 40,
            ..SPECIALS
        },
        EncoderSpecialIds {
            sep: 40,
            ..SPECIALS
        },
        EncoderSpecialIds {
            pad: u32::MAX,
            ..SPECIALS
        },
    ] {
        assert_eq!(new(s, SMALL, &HEADS), Err(RunnerError::Specials), "{s:?}");
    }
    // Padding may be CLS, as tables often have it.
    new(
        EncoderSpecialIds {
            pad: 37,
            ..SPECIALS
        },
        SMALL,
        &HEADS,
    )
    .unwrap();
    let two = ["a", "b"];
    let blank = ["instructions", "", "unasked"];
    for heads in [
        &[A2, V1][..],
        &[V1][..],
        &[V1, A2, A2][..],
        &[
            HeadQuestions {
                head: "v1",
                questions: &two,
            },
            A2,
        ][..],
        &[
            HeadQuestions {
                head: "v2",
                questions: &V1_QUESTIONS,
            },
            A2,
        ][..],
        &[
            HeadQuestions {
                head: "v1",
                questions: &blank,
            },
            A2,
        ][..],
    ] {
        assert_eq!(new(SPECIALS, SMALL, heads), Err(RunnerError::Heads));
    }
    // Every refusal has its own stable name.
    let names = [
        RunnerError::Profile,
        RunnerError::Specials,
        RunnerError::Heads,
        RunnerError::EmptyContent,
        RunnerError::TaskTooLong { len: 0, limit: 0 },
        RunnerError::SpecialToken { id: 0 },
        RunnerError::TokenOutOfRange { token: 0, vocab: 0 },
        RunnerError::Window(WindowError::TooMany),
        RunnerError::Encoder(EncoderError::Shape),
    ]
    .map(RunnerError::name);
    let mut sorted = names.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), names.len());
    assert!(names.iter().all(|n| n.starts_with("redeye-model-runner-")));
}

#[test]
fn ultrabert_s_profile_reads_512_positions_a_window() {
    let short = model(0x0E2E_2400, 511);
    let admitted = admit(&short, ScalarQ8);
    assert_eq!(
        RedeyeEncoderRunner::new(&admitted, SPECIALS, ULTRABERT_WINDOWS, &HEADS).map(|_| ()),
        Err(RunnerError::Profile),
        "a window past the encoder's positions"
    );
    let q = model(0x0E2E_2400, 512);
    let k = Counted::default();
    let admitted = admit(&q, &k);
    let runner = RedeyeEncoderRunner::new(&admitted, SPECIALS, ULTRABERT_WINDOWS, &HEADS).unwrap();
    let mut g = Gen(0x0E2E_2401);
    let task = ordinary(&mut g, 96);
    let content = ordinary(&mut g, 600);
    // 512 - (96 + 3) = 413 left; the step is 349, so one window from 0 and
    // the last, full, from 600 - 413 = 187.
    let got = runner.score(&task, &content).unwrap();
    assert_eq!(got.windows(), 2);
    assert_eq!(
        bits(got.heads()),
        by_hand(&q, &task, &content, &[0..413, 187..600])
    );
    let (enters, dots) = (k.enters.get(), k.dots.get());
    assert_eq!(
        runner.score(&ordinary(&mut g, 97), &content).unwrap_err(),
        RunnerError::TaskTooLong { len: 97, limit: 96 }
    );
    // 413 + 63 * 349 tokens need the 64 windows the bound allows; one more
    // is refused whole, before any pass.
    let most = 413 + 63 * 349;
    assert_eq!(window::plan(512, 99, most, 64).unwrap().len(), WINDOWS_MAX);
    assert_eq!(
        runner
            .score(&task, &ordinary(&mut g, most + 1))
            .unwrap_err(),
        RunnerError::Window(WindowError::TooMany)
    );
    assert_eq!(
        (k.enters.get(), k.dots.get()),
        (enters, dots),
        "nothing ran"
    );
}
