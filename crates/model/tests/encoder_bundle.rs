//! Pre-quantized checkpoints and their admission: an
//! `I8` weight and its `F32` `.q8_scale` read straight into the Q8 layer
//! `quantize_to_q8` makes, fused `ModernBERT` matrices by their rows, every
//! malformed or unpaired tensor refused by name, the shard manifest checked
//! before a byte is parsed, and the pinned golden self-test that admits a
//! model only when every bit matches. The whole pipeline: a binary32 model,
//! `quantize_encoder_to_q8` (or `quantize_to_q8`), its tensors written as
//! `.safetensors` shards, their SHA-256 manifest, `verify_shards`, the
//! direct Q8 load, `admit_*`, and inference to the bit. Synthetic weights
//! only.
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
use std::fmt::Write as _;

use bundle_fixture::{
    Gen, Named, SEQUENCES, WIDTHS, digests, encode, f32_bytes, i8_bytes, load_multi_head,
    load_option, modern, multi_head_bits, option_bits, option_tensors, shards, slices, ultra,
};
use redeye_core::bounds::encoder::{Q8_COLS_MAX, SAFETENSORS_SHARDS_MAX};
use redeye_model::bf16::Bf16;
use redeye_model::encoder::{
    EncoderError, MultiHeadModel, OptionModel, Q8_SCALE_SUFFIX, WeightLoadMode, check_q8_pairs,
    load_linear, load_linear_as, load_linear_q8, load_linear_q8_slice, load_linear_slice,
    load_linear_slice_as,
};
use redeye_model::encoder_bundle::{
    BundleError, GoldenProbe, GoldenSelfTest, OptionGoldenProbe, SelfTestTarget, ShardManifest,
    admit_multi_head, admit_option_model, shard_digest, verify_shards,
};
use redeye_model::quant_i8::{LinearLayer, Q8Kernels, Q8Matrix, ScalarQ8, q8_dot_i32};
use redeye_model::refusal::{KernelFault, Refusal};
use redeye_model::safetensors::{Dtype, SafetensorsError, ShardSet};

use WeightLoadMode::{Auto, FloatOnly, Q8Only};

const MISSING: EncoderError = EncoderError::Safetensors(SafetensorsError::Missing);
const WRONG_DTYPE: EncoderError = EncoderError::Safetensors(SafetensorsError::WrongDtype);

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn named(name: &str, dtype: Dtype, shape: &[usize], bytes: Vec<u8>) -> Named {
    Named {
        name: name.into(),
        dtype,
        shape: shape.to_vec(),
        bytes,
    }
}

fn f32_t(name: &str, shape: &[usize], v: &[f32]) -> Named {
    named(name, Dtype::F32, shape, f32_bytes(v))
}

fn i8_t(name: &str, shape: &[usize], v: &[i8]) -> Named {
    named(name, Dtype::I8, shape, i8_bytes(v))
}

fn bf16_t(name: &str, shape: &[usize], v: &[f32]) -> Named {
    let bytes = v
        .iter()
        .flat_map(|x| Bf16::from_f32_rne(*x).unwrap().to_bits().to_le_bytes())
        .collect();
    named(name, Dtype::Bf16, shape, bytes)
}

/// One file of these tensors.
fn file(tensors: &[Named]) -> Vec<u8> {
    encode(&tensors.iter().collect::<Vec<_>>())
}

/// `name` and its scale, the scale's name spelt out.
fn scale(name: &str) -> String {
    format!("{name}.q8_scale")
}

// ---------------------------------------------------------------------------
// A backend that counts its calls; with `refuse` its entry check refuses.
// ---------------------------------------------------------------------------

const REFUSAL: Refusal = Refusal::KernelUnavailable(KernelFault::Mxcsr { found: 0x9f80 });

#[derive(Debug, Default)]
struct Counted {
    refuse: bool,
    enters: Cell<usize>,
    dots: Cell<usize>,
}

impl Q8Kernels for Counted {
    fn name(&self) -> &'static str {
        "counted"
    }

    fn enter(&self) -> Result<(), EncoderError> {
        self.enters.set(self.enters.get() + 1);
        if self.refuse {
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

// ---------------------------------------------------------------------------
// Row-wise quantization: a fused matrix's rows are its parts' rows.
// ---------------------------------------------------------------------------

#[test]
fn the_scale_suffix_is_q8_scale() {
    assert_eq!(Q8_SCALE_SUFFIX, ".q8_scale");
}

#[test]
fn a_fused_matrix_quantized_whole_is_its_parts_quantized_row_for_row() {
    let mut g = Gen(0x0B0D_0001);
    let cols = 9;
    let mut parts: Vec<Vec<f32>> = [5, 7, 3].iter().map(|r| g.values(r * cols, 0.7)).collect();
    // A zero row (scale 1) and a row of one tiny value, in the middle part.
    parts[1][..cols].fill(0.0);
    parts[1][cols..2 * cols].fill(0.0);
    parts[1][cols + 4] = 3e-30;
    let fused: Vec<f32> = parts.concat();
    let whole = Q8Matrix::quantize_f32(&fused, 15, cols).unwrap();
    let mut w = Vec::new();
    let mut s = Vec::new();
    for p in &parts {
        let m = Q8Matrix::quantize_f32(p, p.len() / cols, cols).unwrap();
        w.extend_from_slice(m.weights());
        s.extend_from_slice(m.scales());
    }
    assert_eq!(whole.weights(), &w[..]);
    assert_eq!(bits(whole.scales()), bits(&s));
    assert_eq!(whole.scales()[5], 1.0, "the zero row's scale");
}

// ---------------------------------------------------------------------------
// The whole pipeline, to the bit.
// ---------------------------------------------------------------------------

fn manifest(d: &[[u8; 32]]) -> ShardManifest<'_> {
    ShardManifest { expected_sha256: d }
}

/// The checkpoint of `files` through `verify_shards`, with their own
/// manifest.
fn verified<'a>(files: &'a [&'a [u8]], d: &[[u8; 32]]) -> ShardSet<'a> {
    verify_shards(files, &manifest(d)).unwrap()
}

#[test]
fn a_pre_quantized_ultrabert_loads_to_the_bit_and_classifies_to_the_bit() {
    for (i, w) in WIDTHS.iter().enumerate() {
        let mut g = Gen(0x0B0D_0100 + i as u64);
        for model in ultra(&mut g, *w) {
            for (variant, q) in [
                ("encoder-q8", model.quantize_encoder_to_q8().unwrap()),
                ("all-q8", model.quantize_to_q8().unwrap()),
            ] {
                let tensors = bundle_fixture::multi_head_tensors(&q);
                // No binary32 copy of any encoder weight is written.
                for t in tensors.iter().filter(|t| t.name.starts_with("layers.")) {
                    if t.shape.len() == 2 {
                        assert_eq!(t.dtype, Dtype::I8, "{variant}: {}", t.name);
                    }
                }
                for n in [1, 3, SAFETENSORS_SHARDS_MAX] {
                    let files = shards(&tensors, n);
                    let d = digests(&files);
                    let refs = slices(&files);
                    let set = verified(&refs, &d);
                    assert_eq!(set.shards(), n);
                    let loaded = load_multi_head(&set, Auto, &q).unwrap();
                    assert_eq!(loaded, q, "{variant} {w:?} {n}");
                    assert!(loaded.encoder().is_q8());
                    for t in SEQUENCES {
                        assert_eq!(
                            multi_head_bits(&loaded, t, &ScalarQ8),
                            multi_head_bits(&q, t, &ScalarQ8),
                            "{variant} {w:?} {t:?}"
                        );
                        assert_eq!(
                            bits(&loaded.classify(t).unwrap().concat()),
                            bits(&q.classify(t).unwrap().concat())
                        );
                    }
                    assert_eq!(
                        load_multi_head(&set, FloatOnly, &q),
                        Err(WRONG_DTYPE),
                        "FloatOnly reads no I8 weight"
                    );
                    if variant == "all-q8" {
                        assert_eq!(load_multi_head(&set, Q8Only, &q).unwrap(), q);
                    } else {
                        assert_eq!(
                            load_multi_head(&set, Q8Only, &q),
                            Err(WRONG_DTYPE),
                            "Q8Only reads no binary32 head"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_pre_quantized_modernbert_loads_from_fused_wqkv_and_wi_to_the_bit() {
    for (i, w) in WIDTHS.iter().enumerate() {
        let mut g = Gen(0x0B0D_0200 + i as u64);
        let model = modern(&mut g, *w);
        for (variant, q) in [
            ("encoder-q8", model.quantize_encoder_to_q8().unwrap()),
            ("all-q8", model.quantize_to_q8().unwrap()),
        ] {
            let tensors = option_tensors(&q);
            let find = |n: &str| tensors.iter().find(|t| t.name == n).unwrap();
            let h = w.hidden;
            for l in 0..2 {
                let qkv = find(&format!("layers.{l}.attn.Wqkv.weight"));
                assert_eq!((qkv.dtype, &qkv.shape[..]), (Dtype::I8, &[3 * h, h][..]));
                let qkv_s = find(&format!("layers.{l}.attn.Wqkv.weight.q8_scale"));
                assert_eq!((qkv_s.dtype, &qkv_s.shape[..]), (Dtype::F32, &[3 * h][..]));
                let wi = find(&format!("layers.{l}.mlp.Wi.weight"));
                assert_eq!(
                    (wi.dtype, &wi.shape[..]),
                    (Dtype::I8, &[2 * w.inter, h][..])
                );
                let wi_s = find(&format!("layers.{l}.mlp.Wi.weight.q8_scale"));
                assert_eq!(
                    (wi_s.dtype, &wi_s.shape[..]),
                    (Dtype::F32, &[2 * w.inter][..])
                );
            }
            for n in [1, 4] {
                let files = shards(&tensors, n);
                let d = digests(&files);
                let refs = slices(&files);
                let set = verified(&refs, &d);
                let loaded = load_option(&set, Auto, &q).unwrap();
                assert_eq!(loaded, q, "{variant} {w:?} {n}");
                for scene in SEQUENCES {
                    assert_eq!(
                        option_bits(&loaded, scene, &ScalarQ8),
                        option_bits(&q, scene, &ScalarQ8),
                        "{variant} {w:?} {scene:?}"
                    );
                }
                assert_eq!(load_option(&set, FloatOnly, &q), Err(WRONG_DTYPE));
                if variant == "all-q8" {
                    assert_eq!(load_option(&set, Q8Only, &q).unwrap(), q);
                } else {
                    assert_eq!(load_option(&set, Q8Only, &q), Err(WRONG_DTYPE));
                }
            }
        }
    }
}

#[test]
fn a_binary32_checkpoint_loads_the_same_in_float_only_and_auto_modes() {
    let mut g = Gen(0x0B0D_0300);
    let w = WIDTHS[0];
    let [trunk, plain] = ultra(&mut g, w);
    let option = modern(&mut g, w);
    for m in [&trunk, &plain] {
        let files = shards(&bundle_fixture::multi_head_tensors(m), 3);
        let d = digests(&files);
        let refs = slices(&files);
        let set = verified(&refs, &d);
        for mode in [FloatOnly, Auto] {
            assert_eq!(&load_multi_head(&set, mode, m).unwrap(), m);
        }
        assert_eq!(load_multi_head(&set, Q8Only, m), Err(WRONG_DTYPE));
        // Quantizing at load and loading the pre-quantized checkpoint are
        // the same model.
        let at_load = load_multi_head(&set, FloatOnly, m)
            .unwrap()
            .quantize_encoder_to_q8()
            .unwrap();
        let q = m.quantize_encoder_to_q8().unwrap();
        let q_files = shards(&bundle_fixture::multi_head_tensors(&q), 2);
        let q_d = digests(&q_files);
        let q_refs = slices(&q_files);
        assert_eq!(
            load_multi_head(&verified(&q_refs, &q_d), Auto, &q).unwrap(),
            at_load
        );
    }
    // ModernBERT's fused binary32 Wqkv and Wi, read by their rows.
    let files = shards(&option_tensors(&option), 2);
    let d = digests(&files);
    let refs = slices(&files);
    let set = verified(&refs, &d);
    for mode in [FloatOnly, Auto] {
        assert_eq!(load_option(&set, mode, &option).unwrap(), option);
    }
    assert_eq!(load_option(&set, Q8Only, &option), Err(WRONG_DTYPE));
}

#[test]
fn the_pre_quantized_checkpoint_is_the_smaller_and_its_linear_weights_a_quarter() {
    let mut g = Gen(0x0B0D_0400);
    let model = modern(&mut g, WIDTHS[1]);
    let float = option_tensors(&model);
    let q8 = option_tensors(&model.quantize_encoder_to_q8().unwrap());
    let total = |t: &[Named]| t.iter().map(|t| t.bytes.len()).sum::<usize>();
    let linear = |t: &[Named]| {
        t.iter()
            .filter(|t| {
                t.name.starts_with("layers.")
                    && (t.shape.len() == 2 || t.name.ends_with(Q8_SCALE_SUFFIX))
            })
            .map(|t| t.bytes.len())
            .sum::<usize>()
    };
    let (f_all, q_all, f_lin, q_lin) = (total(&float), total(&q8), linear(&float), linear(&q8));
    println!("bytes: binary32 {f_all} (linear {f_lin}), Q8 {q_all} (linear {q_lin})");
    // A weight is 4 bytes in binary32 and 1 in Q8, plus 4 per row of scale.
    let params = f_lin / 4;
    let rows: usize = q8
        .iter()
        .filter(|t| t.name.starts_with("layers.") && t.name.ends_with(Q8_SCALE_SUFFIX))
        .map(|t| t.shape[0])
        .sum();
    assert_eq!(q_lin, params + 4 * rows);
    assert!(q_all < f_all);
    assert!(f_lin > 3 * q_lin, "{f_lin} {q_lin}");
}

// ---------------------------------------------------------------------------
// The direct Q8 loaders, every refusal by name.
// ---------------------------------------------------------------------------

/// A 4 by 3 pre-quantized layer `w` with a bias `b`.
fn pair() -> Vec<Named> {
    vec![
        f32_t(&scale("w"), &[4], &[0.5, 0.25, 1e-3, 2.0]),
        f32_t("b", &[4], &[0.1, -0.2, 0.3, -0.4]),
        i8_t("w", &[4, 3], &[1, -2, 3, 127, -127, 0, 5, 6, -7, 0, 0, 0]),
    ]
}

fn replaced(mut tensors: Vec<Named>, t: Named) -> Vec<Named> {
    let i = tensors.iter().position(|x| x.name == t.name).unwrap();
    tensors[i] = t;
    tensors
}

fn without(tensors: Vec<Named>, name: &str) -> Vec<Named> {
    tensors.into_iter().filter(|t| t.name != name).collect()
}

fn with(mut tensors: Vec<Named>, t: Named) -> Vec<Named> {
    tensors.push(t);
    tensors
}

fn load_q8(
    tensors: &[Named],
    bias: Option<&str>,
    rows: usize,
    cols: usize,
) -> Result<LinearLayer, EncoderError> {
    let f = file(tensors);
    let set = ShardSet::single(&f).unwrap();
    load_linear_q8(&set, "w", bias, rows, cols)
}

#[test]
fn load_linear_q8_reads_the_stored_parts_exactly() {
    let want = LinearLayer::Q8 {
        matrix: Q8Matrix::from_parts(
            vec![1, -2, 3, 127, -127, 0, 5, 6, -7, 0, 0, 0],
            vec![0.5, 0.25, 1e-3, 2.0],
            4,
            3,
        )
        .unwrap(),
        bias: Some(vec![0.1, -0.2, 0.3, -0.4]),
    };
    assert_eq!(load_q8(&pair(), Some("b"), 4, 3).unwrap(), want);
    let LinearLayer::Q8 { matrix, .. } = load_q8(&pair(), None, 4, 3).unwrap() else {
        panic!("Q8");
    };
    let LinearLayer::Q8 { matrix: m, .. } = &want else {
        panic!("Q8");
    };
    assert_eq!(&matrix, m);
    // A BF16 bias is widened exactly, as load_vector reads it.
    let bf = replaced(pair(), bf16_t("b", &[4], &[0.5, -1.0, 2.0, 0.125]));
    assert_eq!(
        load_q8(&bf, Some("b"), 4, 3).unwrap().bias(),
        Some(&[0.5, -1.0, 2.0, 0.125][..])
    );
    // A positive subnormal scale is a scale, as from_parts admits it.
    let tiny = replaced(
        pair(),
        f32_t(&scale("w"), &[4], &[f32::from_bits(1), 1.0, 1.0, 1.0]),
    );
    assert!(load_q8(&tiny, None, 4, 3).is_ok());
}

#[test]
fn load_linear_q8_refuses_every_malformed_pair_by_name() {
    let s = scale("w");
    let cases: Vec<(&str, Vec<Named>, Option<&str>, usize, usize, EncoderError)> = vec![
        ("no weight", without(pair(), "w"), None, 4, 3, MISSING),
        (
            "an F32 weight",
            replaced(pair(), f32_t("w", &[4, 3], &[0.5; 12])),
            None,
            4,
            3,
            WRONG_DTYPE,
        ),
        (
            "a BF16 weight",
            replaced(pair(), bf16_t("w", &[4, 3], &[0.5; 12])),
            None,
            4,
            3,
            WRONG_DTYPE,
        ),
        ("other columns", pair(), None, 4, 4, EncoderError::Shape),
        ("other rows", pair(), None, 3, 3, EncoderError::Shape),
        ("more rows", pair(), None, 5, 3, EncoderError::Shape),
        (
            "a weight of rank one",
            replaced(pair(), i8_t("w", &[12], &[1; 12])),
            None,
            4,
            3,
            EncoderError::Shape,
        ),
        ("no scale", without(pair(), &s), None, 4, 3, MISSING),
        (
            "a BF16 scale",
            replaced(pair(), bf16_t(&s, &[4], &[0.5; 4])),
            None,
            4,
            3,
            WRONG_DTYPE,
        ),
        (
            "an I8 scale",
            replaced(pair(), i8_t(&s, &[4], &[1; 4])),
            None,
            4,
            3,
            WRONG_DTYPE,
        ),
        (
            "a short scale",
            replaced(pair(), f32_t(&s, &[3], &[0.5; 3])),
            None,
            4,
            3,
            EncoderError::Shape,
        ),
        (
            "a scale of rank two",
            replaced(pair(), f32_t(&s, &[4, 1], &[0.5; 4])),
            None,
            4,
            3,
            EncoderError::Shape,
        ),
        (
            "a stored -128, first",
            replaced(
                pair(),
                i8_t("w", &[4, 3], &[-128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            ),
            None,
            4,
            3,
            EncoderError::QuantRange,
        ),
        (
            "a stored -128, last",
            replaced(
                pair(),
                i8_t("w", &[4, 3], &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -128]),
            ),
            None,
            4,
            3,
            EncoderError::QuantRange,
        ),
        ("no bias", pair(), Some("nothing"), 4, 3, MISSING),
        (
            "a short bias",
            replaced(pair(), f32_t("b", &[3], &[0.1; 3])),
            Some("b"),
            4,
            3,
            EncoderError::Shape,
        ),
        (
            "a NaN bias",
            replaced(pair(), f32_t("b", &[4], &[0.1, 0.1, f32::NAN, 0.1])),
            Some("b"),
            4,
            3,
            EncoderError::Safetensors(SafetensorsError::Nonfinite { index: 2 }),
        ),
        (
            "a scale beside the bias",
            with(pair(), f32_t(&scale("b"), &[4], &[1.0; 4])),
            Some("b"),
            4,
            3,
            EncoderError::OrphanScale,
        ),
    ];
    for (name, tensors, bias, rows, cols, want) in cases {
        assert_eq!(load_q8(&tensors, bias, rows, cols), Err(want), "{name}");
    }
    for bad in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        -0.5,
        -f32::from_bits(1),
    ] {
        for at in [0, 3] {
            let mut v = [0.5_f32; 4];
            v[at] = bad;
            let t = replaced(pair(), f32_t(&s, &[4], &v));
            assert_eq!(
                load_q8(&t, None, 4, 3),
                Err(EncoderError::QuantScale),
                "scale {bad:e} at {at}"
            );
        }
    }
    // A zero dimension and one past the profile's bound.
    let empty = vec![f32_t(&s, &[0], &[]), i8_t("w", &[0, 3], &[])];
    assert_eq!(load_q8(&empty, None, 0, 3), Err(EncoderError::Shape));
    let wide = vec![
        f32_t(&s, &[1], &[1.0]),
        i8_t("w", &[1, Q8_COLS_MAX + 1], &vec![1; Q8_COLS_MAX + 1]),
    ];
    assert_eq!(
        load_q8(&wide, None, 1, Q8_COLS_MAX + 1),
        Err(EncoderError::Bound)
    );
}

/// A fused 9 by 4 pre-quantized layer `w` (rows 0-2, 3-5, 6-8) with a bias.
fn fused_pair() -> (Vec<i8>, Vec<f32>, Vec<f32>, Vec<Named>) {
    let w: Vec<i8> = (0..36).map(|i| ((i * 37) % 255 - 127) as i8).collect();
    let s: Vec<f32> = (0..9).map(|i| 0.01 * (i + 1) as f32).collect();
    let b: Vec<f32> = (0..9).map(|i| i as f32 - 4.0).collect();
    let t = vec![
        f32_t(&scale("w"), &[9], &s),
        f32_t("b", &[9], &b),
        i8_t("w", &[9, 4], &w),
    ];
    (w, s, b, t)
}

#[test]
fn load_linear_q8_slice_reads_each_part_and_checks_the_whole_tensor() {
    let (w, s, b, tensors) = fused_pair();
    assert!(!w.contains(&-128));
    let f = file(&tensors);
    let set = ShardSet::single(&f).unwrap();
    for (start, rows) in [(0, 3), (3, 3), (6, 3), (0, 9), (8, 1), (2, 5)] {
        let want = LinearLayer::Q8 {
            matrix: Q8Matrix::from_parts(
                w[start * 4..(start + rows) * 4].to_vec(),
                s[start..start + rows].to_vec(),
                rows,
                4,
            )
            .unwrap(),
            bias: Some(b[start..start + rows].to_vec()),
        };
        assert_eq!(
            load_linear_q8_slice(&set, "w", Some("b"), start, rows, 4).unwrap(),
            want,
            "{start} {rows}"
        );
    }
    assert_eq!(
        load_linear_q8_slice(&set, "w", None, 0, 9, 4).unwrap(),
        load_linear_q8(&set, "w", None, 9, 4).unwrap()
    );
    for (start, rows, want) in [
        (7, 3, EncoderError::Shape),
        (9, 1, EncoderError::Shape),
        (0, 0, EncoderError::Shape),
        (0, 10, EncoderError::Shape),
        (usize::MAX, 2, EncoderError::Bound),
    ] {
        assert_eq!(
            load_linear_q8_slice(&set, "w", None, start, rows, 4),
            Err(want),
            "{start} {rows}"
        );
    }
    assert_eq!(
        load_linear_q8_slice(&set, "w", None, 0, 3, 3),
        Err(EncoderError::Shape),
        "other columns"
    );
    // The whole tensor, not only the rows read: a -128 or a bad scale in
    // row 8 refuses the slice of rows 0 to 2.
    let mut bad_w = w.clone();
    bad_w[35] = -128;
    let t = replaced(tensors.clone(), i8_t("w", &[9, 4], &bad_w));
    let f = file(&t);
    assert_eq!(
        load_linear_q8_slice(&ShardSet::single(&f).unwrap(), "w", None, 0, 3, 4),
        Err(EncoderError::QuantRange)
    );
    for bad in [f32::NAN, f32::INFINITY, 0.0, -0.0, -1.0] {
        let mut bad_s = s.clone();
        bad_s[8] = bad;
        let t = replaced(tensors.clone(), f32_t(&scale("w"), &[9], &bad_s));
        let f = file(&t);
        assert_eq!(
            load_linear_q8_slice(&ShardSet::single(&f).unwrap(), "w", None, 0, 3, 4),
            Err(EncoderError::QuantScale),
            "{bad}"
        );
    }
    let t = replaced(tensors.clone(), f32_t(&scale("w"), &[8], &s[..8]));
    let f = file(&t);
    assert_eq!(
        load_linear_q8_slice(&ShardSet::single(&f).unwrap(), "w", None, 0, 3, 4),
        Err(EncoderError::Shape),
        "a scale shorter than the fused tensor"
    );
    let t = replaced(tensors, f32_t("b", &[8], &b[..8]));
    let f = file(&t);
    assert_eq!(
        load_linear_q8_slice(&ShardSet::single(&f).unwrap(), "w", Some("b"), 0, 3, 4),
        Err(EncoderError::Shape),
        "a bias shorter than the fused tensor"
    );
}

#[test]
fn load_linear_slice_reads_binary32_rows_and_checks_the_whole_tensor() {
    let mut g = Gen(0x0B0D_0500);
    let w = g.values(9 * 4, 1.0);
    let b = g.values(9, 0.1);
    let tensors = vec![f32_t("w", &[9, 4], &w), f32_t("b", &[9], &b)];
    let f = file(&tensors);
    let set = ShardSet::single(&f).unwrap();
    for (start, rows) in [(0, 3), (3, 3), (6, 3), (0, 9)] {
        let want = LinearLayer::f32(
            w[start * 4..(start + rows) * 4].to_vec(),
            Some(b[start..start + rows].to_vec()),
            rows,
            4,
        )
        .unwrap();
        assert_eq!(
            load_linear_slice(&set, "w", Some("b"), start, rows, 4).unwrap(),
            want
        );
    }
    assert_eq!(
        load_linear_slice(&set, "w", Some("b"), 0, 9, 4).unwrap(),
        load_linear(&set, "w", Some("b"), 9, 4).unwrap()
    );
    assert_eq!(
        load_linear_slice(&set, "w", None, 7, 3, 4),
        Err(EncoderError::Shape)
    );
    assert_eq!(
        load_linear_slice(&set, "nothing", None, 0, 3, 4),
        Err(MISSING)
    );
    // BF16 rows, widened exactly.
    let exact: Vec<f32> = (0..36).map(|i| (i as f32 - 18.0) / 8.0).collect();
    let f = file(&[bf16_t("w", &[9, 4], &exact)]);
    let set = ShardSet::single(&f).unwrap();
    let LinearLayer::F32 { matrix, .. } = load_linear_slice(&set, "w", None, 3, 3, 4).unwrap()
    else {
        panic!("binary32");
    };
    assert_eq!(matrix.weights(), &exact[12..24]);
    // A NaN in row 8 refuses rows 0 to 2; an I8 weight is not binary32; a
    // scale beside the weight or the bias is an orphan.
    let mut nan = w.clone();
    nan[33] = f32::NAN;
    let f = file(&[f32_t("w", &[9, 4], &nan)]);
    assert_eq!(
        load_linear_slice(&ShardSet::single(&f).unwrap(), "w", None, 0, 3, 4),
        Err(EncoderError::Safetensors(SafetensorsError::Nonfinite {
            index: 33
        }))
    );
    let (_, _, _, q) = fused_pair();
    let f = file(&q);
    assert_eq!(
        load_linear_slice(&ShardSet::single(&f).unwrap(), "w", None, 0, 3, 4),
        Err(WRONG_DTYPE)
    );
    let f = file(&with(tensors.clone(), f32_t(&scale("w"), &[9], &[1.0; 9])));
    assert_eq!(
        load_linear_slice(&ShardSet::single(&f).unwrap(), "w", None, 0, 3, 4),
        Err(EncoderError::OrphanScale)
    );
    let f = file(&with(tensors, f32_t(&scale("b"), &[9], &[1.0; 9])));
    assert_eq!(
        load_linear_slice(&ShardSet::single(&f).unwrap(), "w", Some("b"), 0, 3, 4),
        Err(EncoderError::OrphanScale)
    );
}

/// A weight, its bias, and what `FloatOnly`, `Q8Only` and `Auto` give.
type Row<'a> = (
    &'a str,
    Option<&'a str>,
    [Result<LinearLayer, EncoderError>; 3],
);

#[test]
fn each_mode_reads_only_its_own_weights_and_refuses_an_orphan_scale() {
    let mut g = Gen(0x0B0D_0600);
    let fw = g.values(12, 1.0);
    let q = Q8Matrix::quantize_f32(&g.values(12, 1.0), 4, 3).unwrap();
    let tensors = vec![
        f32_t(&scale("q"), &[4], q.scales()),
        f32_t("f", &[4, 3], &fw),
        f32_t("fb", &[4], &[0.5; 4]),
        f32_t("o", &[4, 3], &fw),
        f32_t(&scale("o"), &[4], &[1.0; 4]),
        bf16_t("bf", &[4, 3], &[0.25; 12]),
        f32_t("ob", &[4], &[0.5; 4]),
        f32_t(&scale("ob"), &[4], &[1.0; 4]),
        i8_t("q", &[4, 3], q.weights()),
    ];
    let f = file(&tensors);
    let set = ShardSet::single(&f).unwrap();
    let q8 = load_linear_q8(&set, "q", None, 4, 3).unwrap();
    let float = load_linear(&set, "f", Some("fb"), 4, 3).unwrap();
    let bf = load_linear(&set, "bf", None, 4, 3).unwrap();
    let rows: [Row<'_>; 6] = [
        (
            "q",
            None,
            [Err(WRONG_DTYPE), Ok(q8.clone()), Ok(q8.clone())],
        ),
        (
            "f",
            Some("fb"),
            [Ok(float.clone()), Err(WRONG_DTYPE), Ok(float.clone())],
        ),
        (
            "bf",
            None,
            [Ok(bf.clone()), Err(WRONG_DTYPE), Ok(bf.clone())],
        ),
        (
            "o",
            None,
            [
                Err(EncoderError::OrphanScale),
                Err(WRONG_DTYPE),
                Err(EncoderError::OrphanScale),
            ],
        ),
        (
            "f",
            Some("ob"),
            [
                Err(EncoderError::OrphanScale),
                Err(WRONG_DTYPE),
                Err(EncoderError::OrphanScale),
            ],
        ),
        ("nothing", None, [Err(MISSING), Err(MISSING), Err(MISSING)]),
    ];
    for (weight, bias, want) in rows {
        for (mode, w) in [FloatOnly, Q8Only, Auto].into_iter().zip(want) {
            assert_eq!(
                load_linear_as(&set, mode, weight, bias, 4, 3),
                w,
                "{weight} {bias:?} {mode:?}"
            );
            assert_eq!(
                load_linear_slice_as(&set, mode, weight, bias, 0, 4, 3),
                w,
                "slice {weight} {bias:?} {mode:?}"
            );
        }
    }
    // The bias of a Q8 layer: a scale beside it is an orphan in every mode.
    for mode in [Q8Only, Auto] {
        assert_eq!(
            load_linear_as(&set, mode, "q", Some("ob"), 4, 3),
            Err(EncoderError::OrphanScale)
        );
    }
    // The existing binary32 loader is unchanged: it still reads a weight
    // with a scale beside it, as before this mode existed.
    assert!(load_linear(&set, "o", None, 4, 3).is_ok());
}

#[test]
fn check_q8_pairs_refuses_every_unpaired_or_malformed_tensor() {
    let s = scale("w");
    let ok = |t: &[Named]| {
        let f = file(t);
        check_q8_pairs(&ShardSet::single(&f).unwrap())
    };
    assert_eq!(ok(&pair()), Ok(()));
    assert_eq!(
        ok(&[f32_t("w", &[2, 2], &[1.0; 4]), f32_t("n", &[2], &[1.0; 2])]),
        Ok(()),
        "a binary32 checkpoint passes unread"
    );
    let cases: Vec<(&str, Vec<Named>, EncoderError)> = vec![
        ("an I8 tensor without a scale", without(pair(), &s), MISSING),
        (
            "an I8 tensor of rank one",
            with(pair(), i8_t("v", &[3], &[1; 3])),
            EncoderError::Shape,
        ),
        (
            "an I8 tensor of rank three",
            with(pair(), i8_t("v", &[1, 1, 3], &[1; 3])),
            EncoderError::Shape,
        ),
        (
            "a stored -128",
            replaced(
                pair(),
                i8_t("w", &[4, 3], &[0, 0, 0, 0, -128, 0, 0, 0, 0, 0, 0, 0]),
            ),
            EncoderError::QuantRange,
        ),
        (
            "a scale beside nothing",
            with(pair(), f32_t(&scale("gone"), &[4], &[1.0; 4])),
            EncoderError::OrphanScale,
        ),
        (
            "a scale beside a binary32 weight",
            vec![
                f32_t("e", &[2, 2], &[1.0; 4]),
                f32_t(&scale("e"), &[2], &[1.0; 2]),
            ],
            EncoderError::OrphanScale,
        ),
        (
            "a scale beside a norm",
            with(
                with(pair(), f32_t("norm", &[3], &[1.0; 3])),
                f32_t(&scale("norm"), &[3], &[1.0; 3]),
            ),
            EncoderError::OrphanScale,
        ),
        (
            "a scale of a scale",
            with(pair(), f32_t(&scale(&s), &[4], &[1.0; 4])),
            EncoderError::OrphanScale,
        ),
        (
            "a BF16 scale",
            replaced(pair(), bf16_t(&s, &[4], &[1.0; 4])),
            WRONG_DTYPE,
        ),
        (
            "a scale of other rows",
            replaced(pair(), f32_t(&s, &[5], &[1.0; 5])),
            EncoderError::Shape,
        ),
        (
            "a NaN scale",
            replaced(pair(), f32_t(&s, &[4], &[1.0, f32::NAN, 1.0, 1.0])),
            EncoderError::QuantScale,
        ),
        (
            "a zero scale",
            replaced(pair(), f32_t(&s, &[4], &[1.0, 1.0, 1.0, 0.0])),
            EncoderError::QuantScale,
        ),
        (
            "an infinite scale",
            replaced(pair(), f32_t(&s, &[4], &[f32::INFINITY, 1.0, 1.0, 1.0])),
            EncoderError::QuantScale,
        ),
        (
            "a negative scale",
            replaced(pair(), f32_t(&s, &[4], &[1.0, -0.5, 1.0, 1.0])),
            EncoderError::QuantScale,
        ),
        (
            "a scale beside a weight of rank one",
            vec![f32_t(&s, &[4], &[1.0; 4]), i8_t("w", &[12], &[1; 12])],
            EncoderError::Shape,
        ),
    ];
    for (name, tensors, want) in cases {
        assert_eq!(ok(&tensors), Err(want), "{name}");
        // verify_shards holds the whole checkpoint to it.
        let f = file(&tensors);
        let d = [shard_digest(&f)];
        assert_eq!(
            verify_shards(&[&f[..]], &manifest(&d)),
            Err(BundleError::Encoder(want)),
            "{name}"
        );
    }
}

// ---------------------------------------------------------------------------
// The manifest.
// ---------------------------------------------------------------------------

fn hex(d: &[u8; 32]) -> String {
    d.iter().fold(String::new(), |mut s, b| {
        write!(s, "{b:02x}").unwrap();
        s
    })
}

#[test]
fn shard_digest_is_sha256() {
    assert_eq!(
        hex(&shard_digest(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex(&shard_digest(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn verify_shards_checks_the_count_and_every_digest_before_parsing() {
    let mut g = Gen(0x0B0D_0700);
    let [m, _] = ultra(&mut g, WIDTHS[0]);
    let q = m.quantize_encoder_to_q8().unwrap();
    let files = shards(&bundle_fixture::multi_head_tensors(&q), 3);
    let d = digests(&files);
    let refs = slices(&files);
    assert_eq!(verify_shards(&refs, &manifest(&d)).unwrap().shards(), 3);
    // The count, before any digest.
    assert_eq!(
        verify_shards(&[], &manifest(&[])),
        Err(BundleError::ShardCount)
    );
    assert_eq!(
        verify_shards(&refs, &manifest(&d[..2])),
        Err(BundleError::ShardCount)
    );
    let four = [d[0], d[1], d[2], d[2]];
    assert_eq!(
        verify_shards(&refs, &manifest(&four)),
        Err(BundleError::ShardCount)
    );
    assert_eq!(
        verify_shards(&refs[..2], &manifest(&d)),
        Err(BundleError::ShardCount)
    );
    let many: Vec<Vec<u8>> = (0..=SAFETENSORS_SHARDS_MAX)
        .map(|i| file(&[f32_t(&format!("t{i}"), &[1], &[1.0])]))
        .collect();
    let many_d = digests(&many);
    let many_refs = slices(&many);
    assert_eq!(
        verify_shards(&many_refs, &manifest(&many_d)),
        Err(BundleError::ShardCount),
        "past SAFETENSORS_SHARDS_MAX"
    );
    assert!(
        verify_shards(
            &many_refs[..SAFETENSORS_SHARDS_MAX],
            &manifest(&many_d[..SAFETENSORS_SHARDS_MAX])
        )
        .is_ok()
    );
    // The order.
    let swapped = [refs[1], refs[0], refs[2]];
    assert_eq!(
        verify_shards(&swapped, &manifest(&d)),
        Err(BundleError::DigestMismatch { shard: 0 })
    );
    let rotated = [refs[0], refs[2], refs[1]];
    assert_eq!(
        verify_shards(&rotated, &manifest(&d)),
        Err(BundleError::DigestMismatch { shard: 1 })
    );
    // One flipped bit anywhere in any shard: the length field, the header,
    // the data, the last byte.
    for shard in 0..3 {
        let len = files[shard].len();
        for (at, bit) in [(0, 0), (9, 3), (len / 2, 5), (len - 1, 7)] {
            let mut flipped = files.clone();
            flipped[shard][at] ^= 1 << bit;
            let r = slices(&flipped);
            assert_eq!(
                verify_shards(&r, &manifest(&d)),
                Err(BundleError::DigestMismatch { shard }),
                "shard {shard} byte {at} bit {bit}"
            );
        }
    }
    // Before parsing: bytes that are no checkpoint are refused by digest
    // when the manifest does not name them, and reach the parser only when
    // it does.
    let junk: &[u8] = &[0xff; 16];
    let junk_d = [d[0], shard_digest(junk), d[2]];
    assert_eq!(
        verify_shards(&[refs[0], junk, refs[2]], &manifest(&d)),
        Err(BundleError::DigestMismatch { shard: 1 })
    );
    assert_eq!(
        verify_shards(&[refs[0], junk, refs[2]], &manifest(&junk_d)),
        Err(BundleError::Encoder(EncoderError::Safetensors(
            SafetensorsError::HeaderLength
        )))
    );
    let twice = [d[0], d[0], d[2]];
    assert_eq!(
        verify_shards(&[refs[0], refs[0], refs[2]], &manifest(&twice)),
        Err(BundleError::Encoder(EncoderError::Safetensors(
            SafetensorsError::DuplicateTensor {
                first_shard: 0,
                second_shard: 1
            }
        ))),
        "a digest names bytes, not a role: two copies of one shard reach the parser, which refuses them"
    );
    let mut other_d = d.clone();
    other_d[2][31] ^= 1;
    assert_eq!(
        verify_shards(&refs, &manifest(&other_d)),
        Err(BundleError::DigestMismatch { shard: 2 }),
        "one bit of the manifest"
    );
}

// ---------------------------------------------------------------------------
// The golden self-test.
// ---------------------------------------------------------------------------

/// A pinned case, owning its bits.
#[derive(Clone, Debug)]
enum Pin {
    Pooled(Vec<u32>),
    Head(&'static str, Vec<u32>),
    Score(&'static [u32], u32),
}

#[derive(Clone, Debug)]
struct Case {
    tokens: &'static [u32],
    pin: Pin,
}

fn tests_of(cases: &[Case]) -> Vec<GoldenSelfTest<'_>> {
    cases
        .iter()
        .map(|c| GoldenSelfTest {
            token_ids: c.tokens,
            target: match &c.pin {
                Pin::Pooled(b) => SelfTestTarget::PooledHidden(b),
                Pin::Head(h, b) => SelfTestTarget::ClassifierHead {
                    head: h,
                    expected_bits: b,
                },
                Pin::Score(o, b) => SelfTestTarget::OptionScore {
                    option_tokens: o,
                    expected_bits: *b,
                },
            },
        })
        .collect()
}

/// Every pinned value, the cases in order.
fn flat(cases: &[Case]) -> Vec<u32> {
    cases
        .iter()
        .flat_map(|c| match &c.pin {
            Pin::Pooled(b) | Pin::Head(_, b) => b.clone(),
            Pin::Score(_, b) => vec![*b],
        })
        .collect()
}

/// The cases with the pinned value at `index` (the cases in order) changed
/// by `f`.
fn edited(cases: &[Case], index: usize, f: impl Fn(u32) -> u32) -> Vec<Case> {
    let mut out = cases.to_vec();
    let mut at = index;
    for c in &mut out {
        let n = match &c.pin {
            Pin::Pooled(b) | Pin::Head(_, b) => b.len(),
            Pin::Score(..) => 1,
        };
        if at < n {
            match &mut c.pin {
                Pin::Pooled(b) | Pin::Head(_, b) => b[at] = f(b[at]),
                Pin::Score(_, b) => *b = f(*b),
            }
            return out;
        }
        at -= n;
    }
    panic!("index {index} past the pins");
}

fn admit_mh(m: &MultiHeadModel, cases: &[Case], k: &impl Q8Kernels) -> Result<(), BundleError> {
    let tests = tests_of(cases);
    admit_multi_head(m.clone(), &GoldenProbe { tests: &tests }, k).map(|_| ())
}

fn admit_opt(m: &OptionModel, cases: &[Case], k: &impl Q8Kernels) -> Result<(), BundleError> {
    let tests = tests_of(cases);
    admit_option_model(m.clone(), &OptionGoldenProbe { tests: &tests }, k).map(|_| ())
}

/// The multi-head pins of `q`, computed in RAM through `ScalarQ8`.
fn multi_head_cases(q: &MultiHeadModel) -> Vec<Case> {
    let pooled = |t: &[u32]| bits(&q.encoder().forward_hidden(t).unwrap());
    let head = |name: &str, t: &[u32]| {
        bits(
            &q.classifier()
                .head_logits(name, &q.encoder().forward_hidden(t).unwrap())
                .unwrap(),
        )
    };
    vec![
        Case {
            tokens: SEQUENCES[1],
            pin: Pin::Pooled(pooled(SEQUENCES[1])),
        },
        Case {
            tokens: SEQUENCES[1],
            pin: Pin::Head("v1", head("v1", SEQUENCES[1])),
        },
        Case {
            tokens: SEQUENCES[2],
            pin: Pin::Head("a2", head("a2", SEQUENCES[2])),
        },
        Case {
            tokens: SEQUENCES[0],
            pin: Pin::Pooled(pooled(SEQUENCES[0])),
        },
    ]
}

/// The option-model pins of `q`: the scene's pooled vector and its score
/// against each option, computed in RAM through `ScalarQ8`.
fn option_cases(q: &OptionModel) -> Vec<Case> {
    let scene = SEQUENCES[2];
    let mut cases = vec![Case {
        tokens: scene,
        pin: Pin::Pooled(bits(&q.encoder().forward_hidden(scene).unwrap())),
    }];
    for o in SEQUENCES {
        let a = q.encode_option(o).unwrap();
        let score = q.score_scene_against_options(scene, &[a]).unwrap();
        cases.push(Case {
            tokens: scene,
            pin: Pin::Score(o, score[0].to_bits()),
        });
    }
    cases
}

/// The pipeline: `q` written as `n` shards, verified and loaded in `Auto`.
fn loaded_multi_head(q: &MultiHeadModel, n: usize) -> MultiHeadModel {
    let files = shards(&bundle_fixture::multi_head_tensors(q), n);
    let d = digests(&files);
    let refs = slices(&files);
    load_multi_head(&verified(&refs, &d), Auto, q).unwrap()
}

fn loaded_option(q: &OptionModel, n: usize) -> OptionModel {
    let files = shards(&option_tensors(q), n);
    let d = digests(&files);
    let refs = slices(&files);
    load_option(&verified(&refs, &d), Auto, q).unwrap()
}

#[test]
fn a_multi_head_model_is_admitted_only_when_every_pinned_bit_matches() {
    let mut g = Gen(0x0B0D_0800);
    let [m, _] = ultra(&mut g, WIDTHS[0]);
    let q = m.quantize_encoder_to_q8().unwrap();
    let cases = multi_head_cases(&q);
    let loaded = loaded_multi_head(&q, 3);
    let tests = tests_of(&cases);
    let admitted =
        admit_multi_head(loaded.clone(), &GoldenProbe { tests: &tests }, &ScalarQ8).unwrap();
    assert_eq!(admitted.backend(), "scalar-q8");
    assert_eq!(admitted.model(), &q);
    for t in SEQUENCES {
        assert_eq!(
            multi_head_bits(admitted.model(), t, &ScalarQ8),
            multi_head_bits(&q, t, &ScalarQ8)
        );
    }
    assert_eq!(admitted.into_inner(), q);
    let pins = flat(&cases);
    assert_eq!(pins.len(), 36 + 3 + 2 + 36);
    // Every pinned value, one bit off (the lowest, a middle one and the
    // sign), is refused, named at its position.
    for (index, got) in pins.iter().enumerate() {
        for bit in [0, 22, 31] {
            let bad = edited(&cases, index, |b| b ^ (1 << bit));
            assert_eq!(
                admit_mh(&loaded, &bad, &ScalarQ8),
                Err(BundleError::SelfTestMismatch {
                    index,
                    expected_bits: got ^ (1 << bit),
                    got_bits: *got
                }),
                "{index} bit {bit}"
            );
        }
    }
    // A length off by one either way.
    let mut short = cases.clone();
    if let Pin::Head(_, b) = &mut short[1].pin {
        b.pop();
    }
    assert_eq!(
        admit_mh(&loaded, &short, &ScalarQ8),
        Err(BundleError::SelfTestShape)
    );
    let mut long = cases.clone();
    if let Pin::Pooled(b) = &mut long[3].pin {
        b.push(0);
    }
    assert_eq!(
        admit_mh(&loaded, &long, &ScalarQ8),
        Err(BundleError::SelfTestShape)
    );
    // A probe this model cannot run, before any pass.
    let k = Counted::default();
    assert_eq!(admit_mh(&loaded, &[], &k), Err(BundleError::SelfTestShape));
    let mut option = cases.clone();
    option.push(Case {
        tokens: SEQUENCES[0],
        pin: Pin::Score(SEQUENCES[1], 0),
    });
    assert_eq!(
        admit_mh(&loaded, &option, &k),
        Err(BundleError::SelfTestShape)
    );
    assert_eq!(
        (k.enters.get(), k.dots.get()),
        (2, 0),
        "entered, nothing computed"
    );
    // A pass that refuses.
    let mut unknown = cases.clone();
    unknown[1].pin = Pin::Head("q9", vec![0; 3]);
    assert_eq!(
        admit_mh(&loaded, &unknown, &ScalarQ8),
        Err(BundleError::Encoder(EncoderError::HeadName))
    );
    let mut out_of_range = cases.clone();
    out_of_range[0].tokens = &[1, 99];
    assert_eq!(
        admit_mh(&loaded, &out_of_range, &ScalarQ8),
        Err(BundleError::Encoder(EncoderError::TokenOutOfRange {
            token: 99,
            vocab: 40
        }))
    );
    // A refusing backend, first.
    let k = Counted {
        refuse: true,
        ..Counted::default()
    };
    assert_eq!(
        admit_mh(&loaded, &cases, &k),
        Err(BundleError::Encoder(EncoderError::Kernel(REFUSAL)))
    );
    assert_eq!((k.enters.get(), k.dots.get()), (1, 0));
    // The counting backend computes what ScalarQ8 does and is admitted.
    let k = Counted::default();
    let tests = tests_of(&cases);
    let a = admit_multi_head(loaded, &GoldenProbe { tests: &tests }, &k).unwrap();
    assert_eq!(a.backend(), "counted");
    assert!(k.dots.get() > 0);
}

#[test]
fn an_option_model_is_admitted_only_when_every_pinned_bit_matches() {
    let mut g = Gen(0x0B0D_0900);
    let m = modern(&mut g, WIDTHS[0]);
    for q in [
        m.quantize_encoder_to_q8().unwrap(),
        m.quantize_to_q8().unwrap(),
    ] {
        let cases = option_cases(&q);
        let loaded = loaded_option(&q, 2);
        let tests = tests_of(&cases);
        let admitted = admit_option_model(
            loaded.clone(),
            &OptionGoldenProbe { tests: &tests },
            &ScalarQ8,
        )
        .unwrap();
        assert_eq!(admitted.backend(), "scalar-q8");
        assert_eq!(admitted.model(), &q);
        for scene in SEQUENCES {
            assert_eq!(
                option_bits(admitted.model(), scene, &ScalarQ8),
                option_bits(&q, scene, &ScalarQ8)
            );
        }
        assert_eq!(admitted.into_inner(), q);
        let pins = flat(&cases);
        assert_eq!(pins.len(), 36 + 3);
        for (index, got) in pins.iter().enumerate() {
            for bit in [0, 31] {
                let bad = edited(&cases, index, |b| b ^ (1 << bit));
                assert_eq!(
                    admit_opt(&loaded, &bad, &ScalarQ8),
                    Err(BundleError::SelfTestMismatch {
                        index,
                        expected_bits: got ^ (1 << bit),
                        got_bits: *got
                    }),
                    "{index} bit {bit}"
                );
            }
        }
        // One ulp on the last score.
        let last = pins.len() - 1;
        assert!(matches!(
            admit_opt(&loaded, &edited(&cases, last, |b| b + 1), &ScalarQ8),
            Err(BundleError::SelfTestMismatch { index, .. }) if index == last
        ));
        let mut short = cases.clone();
        if let Pin::Pooled(b) = &mut short[0].pin {
            b.pop();
        }
        assert_eq!(
            admit_opt(&loaded, &short, &ScalarQ8),
            Err(BundleError::SelfTestShape)
        );
        let k = Counted::default();
        assert_eq!(admit_opt(&loaded, &[], &k), Err(BundleError::SelfTestShape));
        let mut head = cases.clone();
        head.push(Case {
            tokens: SEQUENCES[0],
            pin: Pin::Head("v1", vec![0; 3]),
        });
        assert_eq!(
            admit_opt(&loaded, &head, &k),
            Err(BundleError::SelfTestShape)
        );
        assert_eq!((k.enters.get(), k.dots.get()), (2, 0));
        let mut empty_option = cases.clone();
        empty_option[1].pin = Pin::Score(&[], 0);
        assert_eq!(
            admit_opt(&loaded, &empty_option, &ScalarQ8),
            Err(BundleError::Encoder(EncoderError::EmptySequence))
        );
        let k = Counted {
            refuse: true,
            ..Counted::default()
        };
        assert_eq!(
            admit_opt(&loaded, &cases, &k),
            Err(BundleError::Encoder(EncoderError::Kernel(REFUSAL)))
        );
        assert_eq!((k.enters.get(), k.dots.get()), (1, 0));
    }
}

#[test]
fn a_tampered_checkpoint_with_a_rehashed_manifest_fails_the_self_test() {
    let mut g = Gen(0x0B0D_0A00);
    let m = modern(&mut g, WIDTHS[0]);
    let q = m.quantize_encoder_to_q8().unwrap();
    let cases = option_cases(&q);
    let tensors = option_tensors(&q);
    // One stored weight one step off, or one scale one ulp off; the
    // manifest recomputed over the changed bytes, so the digests pass.
    let weight = "layers.0.attn.Wqkv.weight";
    let scale_name = scale(weight);
    for (what, name, at) in [("a weight", weight, 7), ("a scale", scale_name.as_str(), 4)] {
        let mut t = tensors.clone();
        let x = t.iter_mut().find(|x| x.name == name).unwrap();
        if x.dtype == Dtype::I8 {
            let v = x.bytes[at] as i8;
            x.bytes[at] = (if v < 127 { v + 1 } else { v - 1 }) as u8;
        } else {
            let v = f32::from_le_bytes(x.bytes[at * 4..at * 4 + 4].try_into().unwrap());
            x.bytes[at * 4..at * 4 + 4]
                .copy_from_slice(&f32::from_bits(v.to_bits() + 1).to_le_bytes());
        }
        let files = shards(&t, 2);
        let d = digests(&files);
        let refs = slices(&files);
        let tampered = load_option(&verified(&refs, &d), Auto, &q).unwrap();
        assert_ne!(tampered, q, "{what}");
        assert!(
            matches!(
                admit_opt(&tampered, &cases, &ScalarQ8),
                Err(BundleError::SelfTestMismatch { .. })
            ),
            "{what}"
        );
        // Against the original manifest, the digest refuses it first.
        let original = shards(&tensors, 2);
        let od = digests(&original);
        assert!(matches!(
            verify_shards(&refs, &manifest(&od)),
            Err(BundleError::DigestMismatch { .. })
        ));
    }
}

// ---------------------------------------------------------------------------
// Frozen bits: the whole pipeline pinned as a deployment pins it, literals
// recorded from this implementation on 21 Nov 2026 (reference host). They pin this
// build's Q8 pass against later change; they are not an independent oracle.
// ---------------------------------------------------------------------------

#[test]
#[ignore = "prints the frozen bits below; run with --ignored --nocapture to regenerate them"]
fn frozen_bits_dump() {
    let mut g = Gen(0x0B0D_0B00);
    let [m, _] = ultra(&mut g, WIDTHS[0]);
    let q = m.quantize_encoder_to_q8().unwrap();
    let pooled = q.encoder().forward_hidden(SEQUENCES[1]).unwrap();
    println!("ULTRA_POOLED: {:#010x?}", bits(&pooled));
    let v1 = q.classifier().head_logits("v1", &pooled).unwrap();
    println!("ULTRA_V1: {:#010x?}", bits(&v1));
    let o = modern(&mut g, WIDTHS[0]).quantize_encoder_to_q8().unwrap();
    let scores: Vec<u32> = SEQUENCES
        .iter()
        .map(|t| {
            let a = o.encode_option(t).unwrap();
            o.score_scene_against_options(SEQUENCES[2], &[a]).unwrap()[0].to_bits()
        })
        .collect();
    println!("MODERN_SCORES: {scores:#010x?}");
}

const FROZEN_ULTRA_POOLED: [u32; 36] = [
    0xbf0e074b, 0x3eaa8618, 0x3efcd9d6, 0xbb77cc00, 0xbf620d23, 0xbef737ee, 0xbe0c287e, 0xbf23c573,
    0x3eac8051, 0x3fd6b1b2, 0x3e807eb9, 0xbdb64902, 0x3d9d2dfa, 0xbf20111a, 0x3d2fdc5e, 0xbee168db,
    0xbf5e5538, 0xbf04be50, 0x3f4632aa, 0xbf010bc0, 0xbf8f9793, 0xbf8f142e, 0xc0021163, 0x3dbb2342,
    0x3e3ac283, 0xbf9c504a, 0xbf574802, 0x3e8e0782, 0x3f2d33c3, 0xbee1271d, 0xbecd7083, 0x3f896894,
    0x3f83145d, 0x3cf68e92, 0x3f027ee9, 0xbd0309d6,
];
const FROZEN_ULTRA_V1: [u32; 3] = [0x3f9dbadd, 0xbeeaaf9b, 0x3f9eedbf];
const FROZEN_MODERN_SCORES: [u32; 3] = [0x3e8c1208, 0x3f07147c, 0xbec86d0d];

#[test]
fn the_whole_pipeline_is_admitted_against_frozen_bits() {
    let mut g = Gen(0x0B0D_0B00);
    let [m, _] = ultra(&mut g, WIDTHS[0]);
    let q = m.quantize_encoder_to_q8().unwrap();
    let tests = [
        GoldenSelfTest {
            token_ids: SEQUENCES[1],
            target: SelfTestTarget::PooledHidden(&FROZEN_ULTRA_POOLED),
        },
        GoldenSelfTest {
            token_ids: SEQUENCES[1],
            target: SelfTestTarget::ClassifierHead {
                head: "v1",
                expected_bits: &FROZEN_ULTRA_V1,
            },
        },
    ];
    let admitted = admit_multi_head(
        loaded_multi_head(&q, 3),
        &GoldenProbe { tests: &tests },
        &ScalarQ8,
    )
    .unwrap();
    assert_eq!(
        bits(
            &admitted
                .model()
                .encoder()
                .forward_hidden(SEQUENCES[1])
                .unwrap()
        ),
        FROZEN_ULTRA_POOLED
    );
    let o = modern(&mut g, WIDTHS[0]).quantize_encoder_to_q8().unwrap();
    let tests: Vec<GoldenSelfTest<'_>> = SEQUENCES
        .iter()
        .zip(FROZEN_MODERN_SCORES)
        .map(|(t, b)| GoldenSelfTest {
            token_ids: SEQUENCES[2],
            target: SelfTestTarget::OptionScore {
                option_tokens: t,
                expected_bits: b,
            },
        })
        .collect();
    let admitted = admit_option_model(
        loaded_option(&o, 2),
        &OptionGoldenProbe { tests: &tests },
        &ScalarQ8,
    )
    .unwrap();
    let options: Vec<Vec<f32>> = SEQUENCES
        .iter()
        .map(|t| admitted.model().encode_option(t).unwrap())
        .collect();
    assert_eq!(
        bits(
            &admitted
                .model()
                .score_scene_against_options(SEQUENCES[2], &options)
                .unwrap()
        ),
        FROZEN_MODERN_SCORES,
        "the scores against all three cached options at once are the ones pinned one by one"
    );
}
