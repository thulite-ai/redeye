//! The sealed entry point: `load_and_admit_multi_head` and
//! `load_and_admit_option_model` over owned shard bytes. The probe held to
//! every head first, the digests before any parse, every parameter read by
//! the layout (each linear layer through `load_linear_as` or
//! `load_linear_slice_as`, every tensor of the checkpoint read), the golden
//! self-test, and the sealed handle's outputs bit for bit the in-RAM
//! model's. The `+0.0` against `-0.0` refusal (L2) for both admissions.
//! Synthetic weights only.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::integer_division,
    clippy::too_many_lines,
    clippy::panic,
    clippy::unreadable_literal,
    clippy::many_single_char_names,
    clippy::type_complexity,
    reason = "fixtures and assertions"
)]

mod bundle_fixture;

use std::cell::Cell;

use bundle_fixture::{
    Gen, Named, SEQUENCES, WIDTHS, digests, f32_bytes, load_multi_head, modern, multi_head_bits,
    multi_head_tensors, option_bits, option_tensors, shards, slices, ultra,
};
use redeye_model::encoder::{
    AffineNorm, ClassifierHead, EncoderError, HEAD_NORM_EPS, MultiHeadClassifier, MultiHeadModel,
    NamedHead, OptionHead, OptionModel, Q8_SCALE_SUFFIX, WeightLoadMode,
};
use redeye_model::encoder_bundle::{
    BundleError, EncoderLayout, GoldenProbe, GoldenSelfTest, HeadLayout, MultiHeadLayout,
    NamedHeadLayout, OptionGoldenProbe, OptionLayout, SelfTestTarget, ShardManifest,
    admit_multi_head, admit_option_model, load_and_admit_multi_head, load_and_admit_option_model,
    verify_shards,
};
use redeye_model::quant_i8::{LinearLayer, Q8Kernels, ScalarQ8, q8_dot_i32};
use redeye_model::refusal::{KernelFault, Refusal};
use redeye_model::safetensors::{Dtype, SafetensorsError};
use redeye_model::xray::XRaySpanHead;

use WeightLoadMode::{Auto, FloatOnly, Q8Only};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

const REFUSAL: Refusal = Refusal::KernelUnavailable(KernelFault::Mxcsr { found: 0x9f80 });

/// A backend that counts its calls; while `refuse` holds its entry check refuses.
#[derive(Debug, Default)]
struct Counted {
    refuse: Cell<bool>,
    enters: Cell<usize>,
    dots: Cell<usize>,
}

impl Q8Kernels for Counted {
    fn name(&self) -> &'static str {
        "counted"
    }

    fn enter(&self) -> Result<(), EncoderError> {
        self.enters.set(self.enters.get() + 1);
        if self.refuse.get() {
            Err(EncoderError::Kernel(REFUSAL))
        } else {
            Ok(())
        }
    }

    fn q8_dot_i32(&self, a: &[i8], b: &[i8]) -> Result<i32, EncoderError> {
        self.dots.set(self.dots.get() + 1);
        q8_dot_i32(a, b)
    }
}

/// The heads of `m` as a layout reads them.
fn head_layouts(m: &MultiHeadModel) -> Vec<NamedHeadLayout<'_>> {
    m.classifier()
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
        .collect()
}

fn multi_layout<'a>(
    m: &MultiHeadModel,
    heads: &'a [NamedHeadLayout<'a>],
    mode: WeightLoadMode,
) -> MultiHeadLayout<'a> {
    MultiHeadLayout {
        encoder: EncoderLayout::ultra_bert(m.encoder().config().clone(), mode),
        trunk: m.classifier().trunk().map(|t| t.dense.rows()),
        heads,
        head_norm_eps: HEAD_NORM_EPS,
    }
}

fn option_layout(m: &OptionModel, mode: WeightLoadMode) -> OptionLayout {
    let h = m.head();
    OptionLayout {
        encoder: EncoderLayout::modern_bert(m.encoder().config().clone(), mode),
        proj: h.proj_size(),
        scene_inner: h.scene_projection().first.rows(),
        option_inner: h.option_projection().first.rows(),
        head_norm_eps: HEAD_NORM_EPS,
    }
}

/// Every sequence's pooled vector and every head's logits, pinned from the
/// in-RAM model through `ScalarQ8`.
fn multi_pins(q: &MultiHeadModel) -> Pins {
    SEQUENCES
        .iter()
        .map(|t| {
            let (pooled, heads) = multi_head_bits(q, t, &ScalarQ8);
            let named = q
                .classifier()
                .heads()
                .iter()
                .map(|h| h.name.clone())
                .zip(heads)
                .collect();
            (*t, pooled, named)
        })
        .collect()
}

type Pins = Vec<(&'static [u32], Vec<u32>, Vec<(String, Vec<u32>)>)>;

fn multi_tests<'a>(
    pins: &'a [(&'static [u32], Vec<u32>, Vec<(String, Vec<u32>)>)],
) -> Vec<GoldenSelfTest<'a>> {
    let mut tests = Vec::new();
    for (t, pooled, heads) in pins {
        tests.push(GoldenSelfTest {
            token_ids: t,
            target: SelfTestTarget::PooledHidden(pooled),
        });
        for (name, b) in heads {
            tests.push(GoldenSelfTest {
                token_ids: t,
                target: SelfTestTarget::ClassifierHead {
                    head: name,
                    expected_bits: b,
                },
            });
        }
    }
    tests
}

/// A scene's pooled vector and its score against each sequence as the one
/// option, pinned through `ScalarQ8`.
fn option_pins(q: &OptionModel) -> (Vec<u32>, Vec<(&'static [u32], u32)>) {
    let scene = SEQUENCES[2];
    let pooled = bits(&q.encoder().forward_hidden(scene).unwrap());
    let scores = SEQUENCES
        .iter()
        .map(|o| {
            let a = q.encode_option(o).unwrap();
            (
                *o,
                q.score_scene_against_options(scene, &[a]).unwrap()[0].to_bits(),
            )
        })
        .collect();
    (pooled, scores)
}

fn option_tests<'a>(pooled: &'a [u32], scores: &[(&'a [u32], u32)]) -> Vec<GoldenSelfTest<'a>> {
    let mut tests = vec![GoldenSelfTest {
        token_ids: SEQUENCES[2],
        target: SelfTestTarget::PooledHidden(pooled),
    }];
    for (o, b) in scores {
        tests.push(GoldenSelfTest {
            token_ids: SEQUENCES[2],
            target: SelfTestTarget::OptionScore {
                option_tokens: o,
                expected_bits: *b,
            },
        });
    }
    tests
}

fn manifest(d: &[[u8; 32]]) -> ShardManifest<'_> {
    ShardManifest { expected_sha256: d }
}

#[test]
fn a_multi_head_checkpoint_is_admitted_whole_and_scores_to_the_bit() {
    for (i, w) in WIDTHS.iter().enumerate() {
        let mut g = Gen(0x0E2E_0100 + i as u64);
        for model in ultra(&mut g, *w) {
            for q in [
                model.quantize_encoder_to_q8().unwrap(),
                model.quantize_to_q8().unwrap(),
            ] {
                let pins = multi_pins(&q);
                let tests = multi_tests(&pins);
                let heads = head_layouts(&q);
                for n in [1, 3] {
                    let files = shards(&multi_head_tensors(&q), n);
                    let d = digests(&files);
                    let admitted = load_and_admit_multi_head(
                        files.clone(),
                        &manifest(&d),
                        &multi_layout(&q, &heads, Auto),
                        &GoldenProbe { tests: &tests },
                        ScalarQ8,
                    )
                    .unwrap();
                    assert_eq!(admitted.backend().name(), "scalar-q8");
                    assert_eq!(admitted.shard_digests(), d.as_slice());
                    assert_eq!(admitted.config(), q.encoder().config());
                    assert_eq!(admitted.head_count(), q.classifier().heads().len());
                    for (index, h) in heads.iter().enumerate() {
                        let outputs = match h.head {
                            HeadLayout::Linear { outputs } | HeadLayout::Mlp { outputs, .. } => {
                                outputs
                            }
                        };
                        assert_eq!(admitted.head(index), Some((h.name, outputs)));
                    }
                    assert_eq!(admitted.head(heads.len()), None);
                    for t in SEQUENCES {
                        let got: Vec<Vec<u32>> =
                            admitted.score(t).unwrap().iter().map(|l| bits(l)).collect();
                        assert_eq!(got, multi_head_bits(&q, t, &ScalarQ8).1, "{n} shards");
                    }
                    // The probe-only path over the fixture's own loader gives
                    // the same model, so the same bits.
                    let refs = slices(&files);
                    let set = verify_shards(&refs, &manifest(&d)).unwrap();
                    let probe_only = admit_multi_head(
                        load_multi_head(&set, Auto, &q).unwrap(),
                        &GoldenProbe { tests: &tests },
                        &ScalarQ8,
                    )
                    .unwrap();
                    assert_eq!(probe_only.model(), &q);
                }
            }
        }
    }
}

#[test]
fn an_option_checkpoint_is_admitted_whole_and_scores_to_the_bit() {
    for (i, w) in WIDTHS.iter().enumerate() {
        let mut g = Gen(0x0E2E_0200 + i as u64);
        let m = modern(&mut g, *w);
        for q in [
            m.quantize_encoder_to_q8().unwrap(),
            m.quantize_to_q8().unwrap(),
        ] {
            let (pooled, scores) = option_pins(&q);
            let tests = option_tests(&pooled, &scores);
            let files = shards(&option_tensors(&q), 2);
            let d = digests(&files);
            let admitted = load_and_admit_option_model(
                files,
                &manifest(&d),
                &option_layout(&q, Auto),
                &OptionGoldenProbe { tests: &tests },
                ScalarQ8,
            )
            .unwrap();
            assert_eq!(admitted.backend().name(), "scalar-q8");
            assert_eq!(admitted.shard_digests(), d.as_slice());
            assert_eq!(admitted.config(), q.encoder().config());
            let options = admitted.encode_options(&SEQUENCES).unwrap();
            assert_eq!((options.len(), options.is_empty()), (3, false));
            for (i, o) in SEQUENCES.iter().enumerate() {
                assert_eq!(
                    options.vector(i).map(bits),
                    Some(bits(&q.encode_option_with_q8(o, &ScalarQ8).unwrap())),
                    "option {i}"
                );
            }
            assert_eq!(options.vector(3), None);
            for scene in SEQUENCES {
                let got = bits(&admitted.score_scene(scene, &options).unwrap());
                assert_eq!(got, option_bits(&q, scene, &ScalarQ8).2);
            }
            assert_eq!(
                admitted.encode_options(&[]),
                Err(EncoderError::Options),
                "no option"
            );
            let too_many = vec![SEQUENCES[0]; 257];
            assert_eq!(
                admitted.encode_options(&too_many),
                Err(EncoderError::Options)
            );
        }
    }
}

/// An `UltraBERT` model, its owned shards, digests, layout heads and pins.
struct Multi {
    q: MultiHeadModel,
    files: Vec<Vec<u8>>,
    d: Vec<[u8; 32]>,
    pins: Pins,
}

fn multi(seed: u64) -> Multi {
    let mut g = Gen(seed);
    let [m, _] = ultra(&mut g, WIDTHS[0]);
    let q = m.quantize_encoder_to_q8().unwrap();
    let files = shards(&multi_head_tensors(&q), 3);
    let d = digests(&files);
    let pins = multi_pins(&q);
    Multi { q, files, d, pins }
}

#[test]
fn every_digest_is_checked_before_any_shard_is_parsed() {
    let m = multi(0x0E2E_0300);
    let tests = multi_tests(&m.pins);
    let heads = head_layouts(&m.q);
    let layout = multi_layout(&m.q, &heads, Auto);
    let admit = |files: Vec<Vec<u8>>, d: &[[u8; 32]], k: &Counted| {
        load_and_admit_multi_head(
            files,
            &manifest(d),
            &layout,
            &GoldenProbe { tests: &tests },
            Wrap(k),
        )
        .map(|_| ())
    };
    // One bit of any shard, at its start (the header length), in its header
    // and at its end, against the original manifest.
    for shard in 0..3 {
        for at in [0, 9, m.files[shard].len() - 1] {
            let mut files = m.files.clone();
            files[shard][at] ^= 1;
            let k = Counted::default();
            assert_eq!(
                admit(files, &m.d, &k),
                Err(BundleError::DigestMismatch { shard }),
                "shard {shard} byte {at}"
            );
            assert_eq!(k.dots.get(), 0, "nothing computed");
        }
    }
    // Bytes no parser could read are refused by digest, not by the parse.
    let mut junk = m.files.clone();
    junk[1] = vec![0xff; 16];
    assert_eq!(
        admit(junk.clone(), &m.d, &Counted::default()),
        Err(BundleError::DigestMismatch { shard: 1 })
    );
    // Only once the manifest names them does the parser see them.
    assert_eq!(
        admit(junk.clone(), &digests(&junk), &Counted::default()),
        Err(BundleError::Encoder(EncoderError::Safetensors(
            SafetensorsError::HeaderLength
        )))
    );
    // The right shards in the wrong order; one missing; one too many.
    let mut swapped = m.files.clone();
    swapped.swap(0, 2);
    assert_eq!(
        admit(swapped, &m.d, &Counted::default()),
        Err(BundleError::DigestMismatch { shard: 0 })
    );
    assert_eq!(
        admit(m.files[..2].to_vec(), &m.d, &Counted::default()),
        Err(BundleError::ShardCount)
    );
    assert_eq!(
        admit(m.files.clone(), &m.d[..2], &Counted::default()),
        Err(BundleError::ShardCount)
    );
    assert_eq!(
        admit(Vec::new(), &[], &Counted::default()),
        Err(BundleError::ShardCount)
    );
    // The untouched checkpoint passes under the counting backend.
    let k = Counted::default();
    admit(m.files.clone(), &m.d, &k).unwrap();
    assert!(k.dots.get() > 0);
}

/// A borrowed counting backend, owned by the handle.
#[derive(Debug)]
struct Wrap<'a>(&'a Counted);

impl Q8Kernels for Wrap<'_> {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn enter(&self) -> Result<(), EncoderError> {
        self.0.enter()
    }

    fn q8_dot_i32(&self, a: &[i8], b: &[i8]) -> Result<i32, EncoderError> {
        self.0.q8_dot_i32(a, b)
    }
}

#[test]
fn a_probe_must_pin_every_head_before_anything_is_read() {
    let m = multi(0x0E2E_0400);
    let heads = head_layouts(&m.q);
    let layout = multi_layout(&m.q, &heads, Auto);
    let all = multi_tests(&m.pins);
    // Junk shards: a coverage refusal comes before the digests.
    let junk = vec![vec![0_u8; 16]; 3];
    let refuse = |tests: &[GoldenSelfTest<'_>]| {
        let k = Counted::default();
        let got = load_and_admit_multi_head(
            junk.clone(),
            &manifest(&m.d),
            &layout,
            &GoldenProbe { tests },
            Wrap(&k),
        )
        .map(|_| ());
        assert_eq!(
            (k.enters.get(), k.dots.get()),
            (1, 0),
            "entered, nothing run"
        );
        got
    };
    assert_eq!(
        refuse(&[]),
        Err(BundleError::ProbeCoverage),
        "an empty probe"
    );
    let pooled_only: Vec<_> = all
        .iter()
        .filter(|t| matches!(t.target, SelfTestTarget::PooledHidden(_)))
        .copied()
        .collect();
    assert_eq!(refuse(&pooled_only), Err(BundleError::ProbeCoverage));
    for (name, _) in &m.pins[0].2 {
        let partial: Vec<_> = all
            .iter()
            .filter(|t| {
                !matches!(t.target, SelfTestTarget::ClassifierHead { head, .. } if head == name.as_str())
            })
            .copied()
            .collect();
        assert_eq!(
            refuse(&partial),
            Err(BundleError::ProbeCoverage),
            "no test of {name}"
        );
    }
    // A test of each head alone is enough to pass the coverage check.
    let one_each: Vec<_> = all
        .iter()
        .filter(|t| matches!(t.target, SelfTestTarget::ClassifierHead { .. }))
        .take(2)
        .copied()
        .collect();
    load_and_admit_multi_head(
        m.files.clone(),
        &manifest(&m.d),
        &layout,
        &GoldenProbe { tests: &one_each },
        ScalarQ8,
    )
    .unwrap();
    // The probe-only admission is unchanged: it admits the partial probe.
    let refs = slices(&m.files);
    let set = verify_shards(&refs, &manifest(&m.d)).unwrap();
    admit_multi_head(
        load_multi_head(&set, Auto, &m.q).unwrap(),
        &GoldenProbe {
            tests: &pooled_only,
        },
        &ScalarQ8,
    )
    .unwrap();
}

#[test]
fn an_option_probe_must_pin_the_scorer_over_two_different_options() {
    let mut g = Gen(0x0E2E_0500);
    let q = modern(&mut g, WIDTHS[0]).quantize_encoder_to_q8().unwrap();
    let (pooled, scores) = option_pins(&q);
    let files = shards(&option_tensors(&q), 2);
    let d = digests(&files);
    let layout = option_layout(&q, Auto);
    let junk = vec![vec![0_u8; 16]; 2];
    let run = |files: Vec<Vec<u8>>, tests: &[GoldenSelfTest<'_>]| {
        load_and_admit_option_model(
            files,
            &manifest(&d),
            &layout,
            &OptionGoldenProbe { tests },
            ScalarQ8,
        )
        .map(|_| ())
    };
    let all = option_tests(&pooled, &scores);
    assert_eq!(run(junk.clone(), &[]), Err(BundleError::ProbeCoverage));
    assert_eq!(
        run(junk.clone(), &all[..1]),
        Err(BundleError::ProbeCoverage),
        "pooled only"
    );
    assert_eq!(
        run(junk.clone(), &all[..2]),
        Err(BundleError::ProbeCoverage),
        "one option"
    );
    let same = [all[1], all[1]];
    assert_eq!(
        run(junk.clone(), &same),
        Err(BundleError::ProbeCoverage),
        "one option twice"
    );
    // Two different options: past coverage, to the digests.
    assert_eq!(
        run(junk, &all[1..3]),
        Err(BundleError::DigestMismatch { shard: 0 })
    );
    run(files.clone(), &all[1..3]).unwrap();
    run(files, &all).unwrap();
}

/// A classifier whose "zero" head has all-zero weights and a zero bias: its
/// logits are `+0.0` (each product `+0.0` or `-0.0`, summed from `+0.0`).
fn zero_head_model(seed: u64) -> MultiHeadModel {
    let mut g = Gen(seed);
    let [m, _] = ultra(&mut g, WIDTHS[0]);
    let q = m.quantize_encoder_to_q8().unwrap();
    let h = q.encoder().config().hidden_size;
    let zero = LinearLayer::f32(vec![0.0; 2 * h], Some(vec![0.0; 2]), 2, h).unwrap();
    let mut heads = q.classifier().heads().to_vec();
    heads.push(NamedHead {
        name: "zero".into(),
        head: ClassifierHead::Linear(zero),
    });
    let trunk = q.classifier().trunk().unwrap().clone();
    MultiHeadModel::new(
        q.encoder().clone(),
        MultiHeadClassifier::with_trunk(h, trunk, heads).unwrap(),
    )
    .unwrap()
}

/// The "zero" head's logits for `t`, pinned at `b`.
fn zero_pin<'a>(t: &'a [u32], b: &'a [u32]) -> GoldenSelfTest<'a> {
    GoldenSelfTest {
        token_ids: t,
        target: SelfTestTarget::ClassifierHead {
            head: "zero",
            expected_bits: b,
        },
    }
}

#[test]
fn plus_zero_is_refused_against_a_pinned_minus_zero_l2() {
    let q = zero_head_model(0x0E2E_0600);
    let t = SEQUENCES[1];
    let logits = q
        .classifier()
        .head_logits("zero", &q.encoder().forward_hidden(t).unwrap())
        .unwrap();
    assert_eq!(bits(&logits), [0, 0], "+0.0 exactly");
    assert!(
        logits.iter().all(|v| *v == -0.0),
        "== cannot tell them apart"
    );
    let plus = [0_u32, 0];
    let minus = [0x8000_0000_u32, 0];
    let pins = multi_pins(&q);
    let mut tests = multi_tests(&pins);
    let offset: usize = pins
        .iter()
        .map(|(_, p, hs)| p.len() + hs.iter().map(|(_, b)| b.len()).sum::<usize>())
        .sum();
    // The probe-only admission.
    tests.push(zero_pin(t, &minus));
    assert_eq!(
        admit_multi_head(q.clone(), &GoldenProbe { tests: &tests }, &ScalarQ8).unwrap_err(),
        BundleError::SelfTestMismatch {
            index: offset,
            expected_bits: 0x8000_0000,
            got_bits: 0
        }
    );
    // The sealed one, over the model's checkpoint.
    let heads = head_layouts(&q);
    let layout = multi_layout(&q, &heads, Auto);
    let files = shards(&multi_head_tensors(&q), 2);
    let d = digests(&files);
    assert_eq!(
        load_and_admit_multi_head(
            files.clone(),
            &manifest(&d),
            &layout,
            &GoldenProbe { tests: &tests },
            ScalarQ8
        )
        .unwrap_err(),
        BundleError::SelfTestMismatch {
            index: offset,
            expected_bits: 0x8000_0000,
            got_bits: 0
        }
    );
    // Pinned at +0.0, both admit.
    tests.pop();
    tests.push(zero_pin(t, &plus));
    admit_multi_head(q.clone(), &GoldenProbe { tests: &tests }, &ScalarQ8).unwrap();
    load_and_admit_multi_head(
        files,
        &manifest(&d),
        &layout,
        &GoldenProbe { tests: &tests },
        ScalarQ8,
    )
    .unwrap();
}

#[test]
fn plus_zero_is_refused_against_a_pinned_minus_zero_for_an_option_score_l2() {
    let mut g = Gen(0x0E2E_0700);
    let m = modern(&mut g, WIDTHS[0]).quantize_encoder_to_q8().unwrap();
    let h = m.head();
    let p = h.proj_size();
    let zero = LinearLayer::f32(vec![0.0; p], Some(vec![0.0]), 1, p).unwrap();
    let head = OptionHead::new(
        h.hidden(),
        h.scene_projection().clone(),
        h.option_projection().clone(),
        h.scorer_first().clone(),
        zero,
        h.norm_eps(),
    )
    .unwrap();
    let q = OptionModel::new(m.encoder().clone(), head).unwrap();
    let (pooled, scores) = option_pins(&q);
    assert!(scores.iter().all(|(_, b)| *b == 0), "every score +0.0");
    let mut tests = option_tests(&pooled, &scores);
    let last = tests.len() - 1;
    let SelfTestTarget::OptionScore { option_tokens, .. } = tests[last].target else {
        panic!("the last test is a score");
    };
    tests[last].target = SelfTestTarget::OptionScore {
        option_tokens,
        expected_bits: 0x8000_0000,
    };
    let index = pooled.len() + scores.len() - 1;
    let want = BundleError::SelfTestMismatch {
        index,
        expected_bits: 0x8000_0000,
        got_bits: 0,
    };
    assert_eq!(
        admit_option_model(q.clone(), &OptionGoldenProbe { tests: &tests }, &ScalarQ8).unwrap_err(),
        want
    );
    let files = shards(&option_tensors(&q), 2);
    let d = digests(&files);
    assert_eq!(
        load_and_admit_option_model(
            files,
            &manifest(&d),
            &option_layout(&q, Auto),
            &OptionGoldenProbe { tests: &tests },
            ScalarQ8
        )
        .unwrap_err(),
        want
    );
}

/// `named` added to `q`'s tensors, written as two shards with their digests.
/// `{base}.weight` grown by `extra` rows (each element `7` as `I8`, `0.25`
/// as binary32), and with `scale_too` its Q8 scale grown to match (each
/// `0.5`), so that every pairing and dtype check still holds.
fn grow(t: &mut [Named], base: &str, extra: usize, scale_too: bool) {
    let weight = format!("{base}.weight");
    let w = t.iter_mut().find(|n| n.name == weight).unwrap();
    let cols = w.shape[1];
    w.shape[0] += extra;
    let q8 = match w.dtype {
        Dtype::I8 => {
            w.bytes.extend(std::iter::repeat_n(7_u8, extra * cols));
            true
        }
        Dtype::F32 => {
            w.bytes.extend(f32_bytes(&vec![0.25; extra * cols]));
            false
        }
        Dtype::Bf16 => panic!("the fixture writes no BF16 weight"),
    };
    if q8 && scale_too {
        let scale = format!("{weight}{Q8_SCALE_SUFFIX}");
        let s = t.iter_mut().find(|n| n.name == scale).unwrap();
        s.shape[0] += extra;
        s.bytes.extend(f32_bytes(&vec![0.5; extra]));
    }
}

/// The read-encoder-e2e-wiring-1 reader's F1: a fused `Wqkv` or `Wi` with
/// rows past its parts was admitted, those rows never read. Every row of a
/// fused weight now belongs to one of its parts, Q8 or binary32.
#[test]
fn a_fused_weight_with_rows_past_its_parts_is_refused() {
    let fresh = || modern(&mut Gen(0x0E2E_0B00), WIDTHS[0]);
    for (q, mode) in [
        (fresh().quantize_encoder_to_q8().unwrap(), Auto),
        (fresh(), FloatOnly),
    ] {
        let (pooled, scores) = option_pins(&q);
        let tests = option_tests(&pooled, &scores);
        let layout = option_layout(&q, mode);
        let run = |t: &[Named]| {
            let files = shards(t, 2);
            let d = digests(&files);
            load_and_admit_option_model(
                files,
                &manifest(&d),
                &layout,
                &OptionGoldenProbe { tests: &tests },
                ScalarQ8,
            )
            .map(|_| ())
        };
        let whole = option_tensors(&q);
        run(&whole).unwrap();
        let last = q.encoder().config().num_layers - 1;
        for (base, extra) in [
            ("layers.0.attn.Wqkv".to_owned(), 5),
            ("layers.0.mlp.Wi".to_owned(), 9),
            (format!("layers.{last}.attn.Wqkv"), 1),
            (format!("layers.{last}.mlp.Wi"), 1),
        ] {
            // With its scale grown to match (the reader's probe), and
            // without (the scale's own row count already refuses it).
            for scale_too in [true, false] {
                let mut t = whole.clone();
                grow(&mut t, &base, extra, scale_too);
                assert_eq!(
                    run(&t),
                    Err(BundleError::Encoder(EncoderError::Shape)),
                    "{mode:?} {base} +{extra} scale {scale_too}"
                );
            }
        }
        if mode == Auto {
            // A Q8 scale longer than its weight is refused too.
            let mut t = whole.clone();
            let scale = format!("layers.0.attn.Wqkv.weight{Q8_SCALE_SUFFIX}");
            let s = t.iter_mut().find(|n| n.name == scale).unwrap();
            s.shape[0] += 3;
            s.bytes.extend(f32_bytes(&[0.5; 3]));
            assert_eq!(run(&t), Err(BundleError::Encoder(EncoderError::Shape)));
        }
    }
}

fn with_extra(q: &MultiHeadModel, extra: Named) -> (Vec<Vec<u8>>, Vec<[u8; 32]>) {
    let mut t = multi_head_tensors(q);
    t.push(extra);
    let files = shards(&t, 2);
    let d = digests(&files);
    (files, d)
}

#[test]
fn every_tensor_of_the_checkpoint_is_read_or_it_is_refused() {
    let m = multi(0x0E2E_0800);
    let tests = multi_tests(&m.pins);
    let heads = head_layouts(&m.q);
    let held = multi_head_tensors(&m.q).len();
    let run = |files: Vec<Vec<u8>>, d: &[[u8; 32]], layout: &MultiHeadLayout<'_>| {
        load_and_admit_multi_head(
            files,
            &manifest(d),
            layout,
            &GoldenProbe { tests: &tests },
            ScalarQ8,
        )
        .map(|_| ())
    };
    let layout = multi_layout(&m.q, &heads, Auto);
    // A tensor no layout names.
    let (files, d) = with_extra(
        &m.q,
        Named {
            name: "extra.weight".into(),
            dtype: Dtype::F32,
            shape: vec![3],
            bytes: f32_bytes(&[1.0, 2.0, 3.0]),
        },
    );
    assert_eq!(
        run(files, &d, &layout),
        Err(BundleError::UnreadTensors {
            held: held + 1,
            read: held
        })
    );
    // A layout that ignores the biases, or layer 0's pre-attention norm,
    // leaves them unread: refused, never dropped.
    let layers = m.q.encoder().config().num_layers;
    let mut no_bias = layout.clone();
    no_bias.encoder.linear_bias = false;
    assert_eq!(
        run(m.files.clone(), &m.d, &no_bias),
        Err(BundleError::UnreadTensors {
            held,
            read: held - 7 * layers
        })
    );
    let mut no_first_norm = layout.clone();
    no_first_norm.encoder.first_attn_norm = false;
    assert_eq!(
        run(m.files.clone(), &m.d, &no_first_norm),
        Err(BundleError::UnreadTensors {
            held,
            read: held - 1
        })
    );
    // A layout that names a tensor the checkpoint lacks, or a width it does
    // not have, is refused by the load.
    let mut with_norm = layout.clone();
    with_norm.encoder.embedding_norm = true;
    assert_eq!(
        run(m.files.clone(), &m.d, &with_norm),
        Err(BundleError::Encoder(EncoderError::Safetensors(
            SafetensorsError::Missing
        )))
    );
    let mut wide = heads.clone();
    wide[0].head = HeadLayout::Linear { outputs: 4 };
    assert_eq!(
        run(m.files.clone(), &m.d, &multi_layout(&m.q, &wide, Auto)),
        Err(BundleError::Encoder(EncoderError::Shape))
    );
    // The weights' mode is the layout's: this checkpoint's encoder is I8
    // and its heads binary32.
    for mode in [FloatOnly, Q8Only] {
        assert_eq!(
            run(m.files.clone(), &m.d, &multi_layout(&m.q, &heads, mode)),
            Err(BundleError::Encoder(EncoderError::Safetensors(
                SafetensorsError::WrongDtype
            ))),
            "{mode:?}"
        );
    }
    run(m.files.clone(), &m.d, &layout).unwrap();
}

#[test]
fn a_head_name_the_loader_cannot_read_by_name_is_refused_first() {
    let m = multi(0x0E2E_0900);
    let tests = multi_tests(&m.pins);
    let heads = head_layouts(&m.q);
    for bad in ["", "v1.first", "a/2", "a 2", "ä"] {
        let mut named = heads.clone();
        named[0].name = bad;
        assert_eq!(
            load_and_admit_multi_head(
                vec![vec![0; 16]],
                &manifest(&m.d),
                &multi_layout(&m.q, &named, Auto),
                &GoldenProbe { tests: &tests },
                ScalarQ8,
            )
            .map(|_| ()),
            Err(BundleError::Layout),
            "{bad:?}"
        );
    }
}

#[test]
fn a_refusing_backend_is_refused_before_anything_else() {
    let m = multi(0x0E2E_0A00);
    let tests = multi_tests(&m.pins);
    let heads = head_layouts(&m.q);
    let k = Counted {
        refuse: Cell::new(true),
        ..Counted::default()
    };
    assert_eq!(
        load_and_admit_multi_head(
            Vec::new(),
            &manifest(&[]),
            &multi_layout(&m.q, &[], Auto),
            &GoldenProbe { tests: &[] },
            Wrap(&k),
        )
        .map(|_| ()),
        Err(BundleError::Encoder(EncoderError::Kernel(REFUSAL)))
    );
    assert_eq!((k.enters.get(), k.dots.get()), (1, 0));
    let mut g = Gen(0x0E2E_0A01);
    let o = modern(&mut g, WIDTHS[0]);
    let k = Counted {
        refuse: Cell::new(true),
        ..Counted::default()
    };
    assert_eq!(
        load_and_admit_option_model(
            Vec::new(),
            &manifest(&[]),
            &option_layout(&o, Auto),
            &OptionGoldenProbe { tests: &[] },
            Wrap(&k),
        )
        .map(|_| ()),
        Err(BundleError::Encoder(EncoderError::Kernel(REFUSAL)))
    );
    assert_eq!((k.enters.get(), k.dots.get()), (1, 0));
    // An admitted handle runs every pass through its own backend: a
    // refusal there refuses the pass.
    let k = Counted::default();
    let admitted = load_and_admit_multi_head(
        m.files.clone(),
        &manifest(&m.d),
        &multi_layout(&m.q, &heads, Auto),
        &GoldenProbe { tests: &tests },
        Wrap(&k),
    )
    .unwrap();
    let before = k.dots.get();
    admitted.score(SEQUENCES[1]).unwrap();
    assert!(k.dots.get() > before, "the handle's backend ran the pass");
    k.refuse.set(true);
    let dots = k.dots.get();
    assert_eq!(
        admitted.score(SEQUENCES[1]),
        Err(EncoderError::Kernel(REFUSAL))
    );
    assert_eq!(k.dots.get(), dots, "nothing ran past the refusal");
    // The option handle's passes too, and its entry check comes before its
    // own argument checks: no option, or too many, is the backend's refusal.
    let mut g = Gen(0x0E2E_0A02);
    let q = modern(&mut g, WIDTHS[0]).quantize_encoder_to_q8().unwrap();
    let (pooled, scores) = option_pins(&q);
    let tests = option_tests(&pooled, &scores);
    let files = shards(&option_tensors(&q), 2);
    let d = digests(&files);
    let k = Counted::default();
    let admitted = load_and_admit_option_model(
        files,
        &manifest(&d),
        &option_layout(&q, Auto),
        &OptionGoldenProbe { tests: &tests },
        Wrap(&k),
    )
    .unwrap();
    let options = admitted.encode_options(&SEQUENCES).unwrap();
    admitted.score_scene(SEQUENCES[0], &options).unwrap();
    k.refuse.set(true);
    let dots = k.dots.get();
    let too_many = vec![SEQUENCES[0]; 257];
    for o in [&SEQUENCES[..], &[][..], &too_many[..]] {
        assert_eq!(
            admitted.encode_options(o),
            Err(EncoderError::Kernel(REFUSAL)),
            "{} options",
            o.len()
        );
    }
    assert_eq!(
        admitted.score_scene(SEQUENCES[0], &options),
        Err(EncoderError::Kernel(REFUSAL))
    );
    assert_eq!(k.dots.get(), dots, "nothing ran past the refusal");
}

#[test]
fn admitted_score_xray_runs_through_admitted_backend_with_zero_classifier_drift() {
    let m = multi(0x0E2E_0B00);
    let tests = multi_tests(&m.pins);
    let heads = head_layouts(&m.q);
    let k = Counted::default();
    let admitted = load_and_admit_multi_head(
        m.files.clone(),
        &manifest(&m.d),
        &multi_layout(&m.q, &heads, Auto),
        &GoldenProbe { tests: &tests },
        Wrap(&k),
    )
    .unwrap();
    let hidden = admitted.config().hidden_size;
    let bottleneck = 8;
    let questions = 3;
    let mut g = Gen(0x0E2E_0B01);
    let xray = XRaySpanHead::new(
        AffineNorm {
            weight: g.values(hidden, 1.0),
            bias: g.values(hidden, 0.2),
            eps: HEAD_NORM_EPS,
        },
        LinearLayer::f32(
            g.values(bottleneck * hidden, 0.5),
            Some(g.values(bottleneck, 0.1)),
            bottleneck,
            hidden,
        )
        .unwrap(),
        LinearLayer::f32(
            g.values(questions * bottleneck, 0.5),
            Some(g.values(questions, 0.1)),
            questions,
            bottleneck,
        )
        .unwrap(),
    )
    .unwrap();
    let before_logits: Vec<Vec<u32>> = admitted
        .score(SEQUENCES[1])
        .unwrap()
        .iter()
        .map(|h| bits(h))
        .collect();
    let dots_before = k.dots.get();
    let xray_logits = admitted.score_xray(SEQUENCES[1], &xray).unwrap();
    assert_eq!(xray_logits.len(), SEQUENCES[1].len() * questions);
    assert!(
        k.dots.get() > dots_before,
        "score_xray must execute through the admitted Q8 backend"
    );
    let after_logits: Vec<Vec<u32>> = admitted
        .score(SEQUENCES[1])
        .unwrap()
        .iter()
        .map(|h| bits(h))
        .collect();
    assert_eq!(
        before_logits, after_logits,
        "score_xray must leave classifier logits 0-ULP identical"
    );
    // Refusing backend refuses score_xray before any dot runs.
    k.refuse.set(true);
    let dots_refused = k.dots.get();
    assert_eq!(
        admitted.score_xray(SEQUENCES[1], &xray),
        Err(EncoderError::Kernel(REFUSAL))
    );
    assert_eq!(k.dots.get(), dots_refused, "nothing ran past the refusal");
}
