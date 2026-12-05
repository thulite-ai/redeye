//! The attention seam: `Q8Kernels::attn_scores_head` and
//! `Q8Kernels::attn_weighted_sum_head`, their defaults and the scalar
//! reference (`quant_i8::attn_scores`, `quant_i8::attn_weighted_sum`)
//! against the encoder's attention loops (frozen here: each score
//! `ops::dot(q, k_j) * scale` over keys stored as rows, each output
//! coordinate `out[d] += p_j * v_j[d]` over ascending `j` from +0), every
//! output by `f32::to_bits`; inputs on which a fused multiply-add would give
//! other bits; and every refusal by name, `enter` first. The SIMD backends
//! meet the same reference in `redeye-simd`. Synthetic values only.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    reason = "fixtures and assertions"
)]

use std::cell::Cell;

use redeye_model::encoder::EncoderError;
use redeye_model::ops;
use redeye_model::quant_i8::{
    Q8Kernels, Q8Matrix, ScalarQ8, attn_scores, attn_weighted_sum, check_attn_scores,
    check_attn_weighted_sum,
};
use redeye_model::refusal::{KernelFault, Refusal};

/// `SplitMix64`'s output function (Steele, Lea and Flood, 2014).
const fn mix64(state: u64) -> u64 {
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A counter generator of adversarial binary32 values: zeros of both
/// signs, subnormals, values near 1 (cancellation), values below an ulp of
/// 1, and anything up to `2^max_exp`.
struct Gen(u64);

impl Gen {
    fn word(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix64(self.0)
    }

    fn value(&mut self, max_exp: u32) -> f32 {
        let w = self.word();
        let sign = ((w >> 63) as u32) << 31;
        let mantissa = (w as u32) & 0x007f_ffff;
        let exponent = match (w >> 56) & 0x7 {
            0 => 0,
            1 => 127,
            2 => 103 + (w >> 40) as u32 % 24,
            _ => (w >> 32) as u32 % (127 + max_exp),
        };
        f32::from_bits(sign | (exponent << 23) | mantissa)
    }

    fn values(&mut self, n: usize, max_exp: u32) -> Vec<f32> {
        (0..n).map(|_| self.value(max_exp)).collect()
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

const UNWRITTEN: u32 = 0x7fc0_beef;

fn sentinel(n: usize) -> Vec<f32> {
    vec![f32::from_bits(UNWRITTEN); n]
}

/// The encoder's scores before the seam.
fn oracle_scores(q: &[f32], rows: &[f32], first: usize, n: usize, scale: f32) -> Vec<f32> {
    let hd = q.len();
    (first..first + n)
        .map(|j| ops::dot(q, &rows[j * hd..(j + 1) * hd]) * scale)
        .collect()
}

/// The encoder's weighted sum before the seam.
fn oracle_sum(weights: &[f32], values: &[f32], stride: usize, first: usize, hd: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; hd];
    for (weight, j) in weights.iter().zip(first..) {
        for (acc, value) in out.iter_mut().zip(&values[j * stride..j * stride + hd]) {
            *acc += weight * value;
        }
    }
    out
}

/// Every window `(first, n)` of a short sequence; a spread of a long one's.
fn windows(seq: usize) -> Vec<(usize, usize)> {
    let mut w = Vec::new();
    if seq <= 9 {
        for first in 0..=seq {
            for n in 0..=seq - first {
                w.push((first, n));
            }
        }
        return w;
    }
    for n in [0, 1, 2, 15, 16, 17, seq - 1, seq] {
        w.push((0, n));
        w.push((seq - n, n));
    }
    for r in [1, 3, 8] {
        for i in (0..seq).step_by(7).chain([seq - 1]) {
            let first = i.saturating_sub(r);
            w.push((first, (i + r + 1).min(seq) - first));
        }
    }
    w
}

#[test]
fn the_scalar_scores_are_the_encoders_dot_products_bit_for_bit() {
    let mut g = Gen(0x0975_a001);
    for hd in [1, 2, 3, 4, 7, 8, 15, 16, 17, 33, 64, 65] {
        for (seq, pad, max_exp) in [(1, 0, 20), (5, 2, 20), (9, 0, 20), (40, 3, 20), (9, 1, 70)] {
            let stride = seq + pad;
            let rows = g.values(seq * hd, max_exp);
            let mut kt = g.values(hd * stride, max_exp);
            for j in 0..seq {
                for c in 0..hd {
                    kt[c * stride + j] = rows[j * hd + c];
                }
            }
            let q = g.values(hd, max_exp);
            for scale in [1.0 / (hd as f32).sqrt(), 1.0, -0.375] {
                for (first, n) in windows(seq) {
                    let want = oracle_scores(&q, &rows, first, n, scale);
                    let mut got = sentinel(n);
                    attn_scores(&q, &kt, stride, first, scale, &mut got).unwrap();
                    assert_eq!(bits(&got), bits(&want), "hd={hd} seq={seq} {first}+{n}");
                    let mut got = sentinel(n);
                    ScalarQ8
                        .attn_scores_head(&q, &kt, stride, first, scale, &mut got)
                        .unwrap();
                    assert_eq!(bits(&got), bits(&want), "default hd={hd} {first}+{n}");
                }
            }
        }
    }
}

#[test]
fn the_scalar_weighted_sums_are_the_encoders_loop_bit_for_bit() {
    let mut g = Gen(0x0975_a002);
    for hd in [1, 2, 3, 4, 7, 8, 15, 16, 17, 33, 64, 65] {
        for (seq, pad, max_exp) in [(1, 0, 20), (5, 3, 20), (9, 0, 20), (40, 5, 20), (9, 2, 70)] {
            let stride = hd + pad;
            let values = g.values(seq * stride, max_exp);
            let all = g.values(seq, max_exp);
            for (first, n) in windows(seq) {
                let weights = &all[..n];
                let want = oracle_sum(weights, &values, stride, first, hd);
                let mut got = sentinel(hd);
                attn_weighted_sum(weights, &values, stride, first, &mut got).unwrap();
                assert_eq!(bits(&got), bits(&want), "hd={hd} seq={seq} {first}+{n}");
                let mut got = sentinel(hd);
                ScalarQ8
                    .attn_weighted_sum_head(weights, &values, stride, first, &mut got)
                    .unwrap();
                assert_eq!(bits(&got), bits(&want), "default hd={hd} {first}+{n}");
            }
        }
    }
}

#[test]
fn a_fused_multiply_add_would_give_other_bits_and_the_reference_gives_the_unfused() {
    // (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24 rounds to 1 + 2^-11 (a tie, to
    // even): -(1 + 2^-11) + (1 + 2^-12)^2 is +0 multiplied then added, and
    // 2^-24 fused.
    let a = 1.0 + 1.0 / 2048.0_f32;
    let b = 1.0 + 1.0 / 4096.0_f32;
    let fused = |p: &[(f32, f32)]| p.iter().fold(0.0_f32, |acc, (x, y)| x.mul_add(*y, acc));
    let q = [-1.0, b, -1.0, b];
    let key = [a, b, a, b];
    let kt: Vec<f32> = key.iter().flat_map(|v| [*v, *v * 2.0, *v * 0.5]).collect();
    let mut got = sentinel(3);
    attn_scores(&q, &kt, 3, 0, 1.0, &mut got).unwrap();
    assert_eq!(bits(&got), [0, 0, 0]);
    let unit: Vec<(f32, f32)> = q.iter().copied().zip(key).collect();
    assert_eq!(fused(&unit).to_bits(), (2.0_f32.powi(-24)).to_bits());
    let weights = [-1.0, b];
    let values = [a, a * 4.0, b, b * 4.0];
    let mut out = sentinel(2);
    attn_weighted_sum(&weights, &values, 2, 0, &mut out).unwrap();
    assert_eq!(bits(&out), [0, 0]);
    assert_ne!(fused(&[(-1.0, a), (b, b)]).to_bits(), 0);
}

#[test]
fn every_attention_refusal_is_named_and_writes_nothing() {
    let q = [1.0_f32; 4];
    let kt = [0.5_f32; 40];
    let shape = Err(EncoderError::Shape);
    let bound = Err(EncoderError::Bound);
    assert_eq!(check_attn_scores(&q, &kt, 10, 0, 10), Ok(()));
    assert_eq!(
        check_attn_scores(&q, &kt, 10, 10, 0),
        Ok(()),
        "an empty window"
    );
    assert_eq!(
        check_attn_scores(&[], &kt, 10, 0, 1),
        shape,
        "no coordinate"
    );
    assert_eq!(check_attn_scores(&q, &kt, 0, 0, 0), shape, "a zero stride");
    assert_eq!(check_attn_scores(&q, &kt, 10, 4, 7), shape, "past the row");
    assert_eq!(check_attn_scores(&q, &kt[..39], 10, 0, 10), shape);
    assert_eq!(check_attn_scores(&q, &kt, 10, usize::MAX, 1), bound);
    assert_eq!(check_attn_scores(&q, &kt, usize::MAX, 0, 1), bound);
    let v = [0.25_f32; 30];
    assert_eq!(check_attn_weighted_sum(6, &v, 5, 0, 5), Ok(()));
    assert_eq!(
        check_attn_weighted_sum(0, &v, 5, 99, 5),
        Ok(()),
        "no weight"
    );
    assert_eq!(
        check_attn_weighted_sum(1, &v, 5, 0, 0),
        shape,
        "no coordinate"
    );
    assert_eq!(
        check_attn_weighted_sum(1, &v, 4, 0, 5),
        shape,
        "stride < head"
    );
    assert_eq!(check_attn_weighted_sum(6, &v[..29], 5, 0, 5), shape);
    assert_eq!(check_attn_weighted_sum(5, &v, 5, 1, 5), Ok(()));
    assert_eq!(
        check_attn_weighted_sum(6, &v, 5, 1, 5),
        shape,
        "past the end"
    );
    assert_eq!(check_attn_weighted_sum(2, &v, 5, usize::MAX, 5), bound);
    assert_eq!(check_attn_weighted_sum(2, &v, usize::MAX, 1, 5), bound);
    // The functions refuse as their checks do, before writing.
    let mut out = sentinel(8);
    assert_eq!(attn_scores(&q, &kt, 10, 4, 0.5, &mut out[..7]), shape);
    assert_eq!(attn_weighted_sum(&[1.0; 6], &v, 5, 1, &mut out[..5]), shape);
    assert_eq!(bits(&out), bits(&sentinel(8)));
    // No weight: +0 in every coordinate.
    attn_weighted_sum(&[], &v, 5, 0, &mut out[..5]).unwrap();
    assert_eq!(bits(&out[..5]), [0; 5]);
}

/// The refusal a refusing backend gives.
const REFUSAL: Refusal = Refusal::KernelUnavailable(KernelFault::Mxcsr { found: 0x9f80 });

/// A backend whose attention is the defaults', counting each call, and
/// optionally refusing at `enter` or moving one score or output by an ulp.
#[derive(Debug, Default)]
struct Probe {
    refuse: bool,
    nudge_score: bool,
    nudge_sum: bool,
    enters: Cell<usize>,
    scores: Cell<usize>,
    sums: Cell<usize>,
}

impl Q8Kernels for Probe {
    fn name(&self) -> &'static str {
        "attention-probe"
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
        ScalarQ8.q8_dot_i32(a, b)
    }

    fn q8_matvec_i32(&self, m: &Q8Matrix, xq: &[i8], acc: &mut [i32]) -> Result<(), EncoderError> {
        ScalarQ8.q8_matvec_i32(m, xq, acc)
    }

    fn attn_scores_head(
        &self,
        q: &[f32],
        keys_t: &[f32],
        stride: usize,
        first: usize,
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), EncoderError> {
        self.scores.set(self.scores.get() + 1);
        self.enter()?;
        attn_scores(q, keys_t, stride, first, scale, out)?;
        if self.nudge_score
            && let Some(s) = out.first_mut()
        {
            *s = f32::from_bits(s.to_bits() ^ 1);
        }
        Ok(())
    }

    fn attn_weighted_sum_head(
        &self,
        weights: &[f32],
        values: &[f32],
        stride: usize,
        first: usize,
        out: &mut [f32],
    ) -> Result<(), EncoderError> {
        self.sums.set(self.sums.get() + 1);
        self.enter()?;
        attn_weighted_sum(weights, values, stride, first, out)?;
        if self.nudge_sum
            && let Some(s) = out.last_mut()
        {
            *s = f32::from_bits(s.to_bits() ^ 1);
        }
        Ok(())
    }
}
/// A backend that keeps both attention defaults and refuses at `enter`.
#[derive(Debug)]
struct Refusing;

impl Q8Kernels for Refusing {
    fn name(&self) -> &'static str {
        "refusing"
    }

    fn enter(&self) -> Result<(), EncoderError> {
        Err(EncoderError::Kernel(REFUSAL))
    }

    fn q8_dot_i32(&self, a: &[i8], b: &[i8]) -> Result<i32, EncoderError> {
        ScalarQ8.q8_dot_i32(a, b)
    }
}

#[test]
fn the_default_attention_enters_its_backend_before_its_shapes() {
    let p = Probe {
        refuse: true,
        ..Probe::default()
    };
    let refused = Err(EncoderError::Kernel(REFUSAL));
    let mut out = sentinel(4);
    // `Probe` overrides both methods; `Refusing` keeps the defaults.
    for k in [&Refusing as &dyn Q8Kernels, &p] {
        assert_eq!(
            k.attn_scores_head(&[1.0; 2], &[1.0; 8], 4, 0, 1.0, &mut out),
            refused
        );
        assert_eq!(
            k.attn_scores_head(&[], &[], 0, 9, 1.0, &mut out),
            refused,
            "malformed"
        );
        assert_eq!(
            k.attn_weighted_sum_head(&[1.0; 2], &[1.0; 8], 4, 0, &mut out),
            refused
        );
        assert_eq!(
            k.attn_weighted_sum_head(&[1.0], &[], 0, 9, &mut out),
            refused,
            "malformed"
        );
        assert_eq!(bits(&out), bits(&sentinel(4)), "nothing written");
    }
}
