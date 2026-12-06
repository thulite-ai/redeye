//! The attention seam's SIMD backends against the scalar reference
//! ([`attn_scores`], [`attn_weighted_sum`]) and an independent oracle
//! (`ops::dot(q, k_j) * scale` over keys stored as rows, `out[d] += p_j *
//! v_j[d]` over ascending values), every output compared by `f32::to_bits`.
//! Covered: every head size from 1 to 130 and every window length from 0 to
//! 130 (so every whole-register block, single register and tail of 16, 8 and
//! 4 lanes), global and sliding windows, padded strides, subnormals, both
//! zeros, cancellation, overflow to infinity and NaN propagation, inputs on
//! which a fused multiply-add gives other bits than a multiply then an add,
//! operands flush against an inaccessible page, refusals before any kernel,
//! and MXCSR or FPCR at every attention entry.

use std::vec;
use std::vec::Vec;

use redeye_model::encoder::EncoderError;
use redeye_model::ops;
use redeye_model::quant_i8::{Q8Kernels, ScalarQ8, attn_scores, attn_weighted_sum};

use super::{Draw, bits};
use crate::BestQ8;

/// Every head size the score checks use: each lane count's tails (16, 8,
/// 4) on both sides, and two common encoder head sizes (64, 128).
const HEAD_DIMS: [usize; 16] = [1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128];

/// A NaN no kernel writes: an output left unwritten keeps it, and shows.
const UNWRITTEN: u32 = 0x7fc0_dead;

fn sentinel(n: usize) -> Vec<f32> {
    vec![f32::from_bits(UNWRITTEN); n]
}

/// `seq` keys of `hd` coordinates as rows and the same keys transposed with
/// row stride `stride >= seq` (coordinate `d` of key `j` at `d * stride + j`),
/// the padding drawn too.
fn keys(d: &mut Draw, seq: usize, hd: usize, stride: usize, max_exp: u32) -> (Vec<f32>, Vec<f32>) {
    let rows = d.values(seq * hd, max_exp);
    let mut t = d.values(hd * stride, max_exp);
    for j in 0..seq {
        for c in 0..hd {
            t[c * stride + j] = rows[j * hd + c];
        }
    }
    (rows, t)
}

/// Independent oracle for scores: `ops::dot(q, k_j) * scale`.
fn oracle_scores(q: &[f32], rows: &[f32], first: usize, n: usize, scale: f32) -> Vec<f32> {
    let hd = q.len();
    (first..first + n)
        .map(|j| ops::dot(q, &rows[j * hd..(j + 1) * hd]) * scale)
        .collect()
}

/// Independent oracle for weighted sum: from +0, `out[d] += p_j * v_j[d]`
/// over ascending `j`.
fn oracle_sum(weights: &[f32], values: &[f32], stride: usize, first: usize, hd: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; hd];
    for (weight, j) in weights.iter().zip(first..) {
        for (acc, value) in out.iter_mut().zip(&values[j * stride..j * stride + hd]) {
            *acc += weight * value;
        }
    }
    out
}

/// Windows `(first, n)` of a sequence of `seq`: every one when it is short;
/// otherwise every length from both ends, and sliding windows of radii 1, 2,
/// 7 and 64 at a spread of positions.
fn windows(seq: usize) -> Vec<(usize, usize)> {
    let mut w = Vec::new();
    if seq <= 17 {
        for first in 0..=seq {
            for n in 0..=seq - first {
                w.push((first, n));
            }
        }
        return w;
    }
    for n in 0..=seq {
        w.push((0, n));
        w.push((seq - n, n));
    }
    for r in [1, 2, 7, 64] {
        for i in (0..seq).step_by(5).chain([seq - 1]) {
            let first = i.saturating_sub(r);
            let past = (i + r + 1).min(seq);
            w.push((first, past - first));
        }
    }
    w
}

/// Scores through `k` against the reference and the oracle, every bit.
pub(crate) fn check_scores<K: Q8Kernels + ?Sized>(k: &K, seed: u64) {
    let mut d = Draw::new(seed);
    for hd in HEAD_DIMS {
        for (seq, pad, max_exp) in [
            (1, 0, 20),
            (5, 3, 20),
            (17, 0, 20),
            (65, 2, 20),
            (130, 0, 20),
            (17, 1, 70),
        ] {
            let stride = seq + pad;
            let (rows, kt) = keys(&mut d, seq, hd, stride, max_exp);
            let q = d.values(hd, max_exp);
            let scale = 1.0 / (hd as f32).sqrt();
            for (first, n) in windows(seq) {
                let oracle = oracle_scores(&q, &rows, first, n, scale);
                let mut reference = sentinel(n);
                attn_scores(&q, &kt, stride, first, scale, &mut reference).unwrap();
                assert_eq!(
                    bits(&reference),
                    bits(&oracle),
                    "reference hd={hd} seq={seq} first={first} n={n}"
                );
                let mut got = sentinel(n);
                k.attn_scores_head(&q, &kt, stride, first, scale, &mut got)
                    .unwrap();
                assert_eq!(
                    bits(&got),
                    bits(&oracle),
                    "{} hd={hd} seq={seq} first={first} n={n}",
                    k.name()
                );
            }
        }
    }
}

/// Weighted sums through `k` against the reference and the oracle, every
/// bit, at every head size from 1 to 130.
pub(crate) fn check_sums<K: Q8Kernels + ?Sized>(k: &K, seed: u64) {
    let mut d = Draw::new(seed);
    for hd in 1..=130 {
        for (seq, pad, max_exp) in [(1, 0, 20), (5, 3, 20), (17, 0, 20), (65, 7, 20), (9, 2, 70)] {
            let stride = hd + pad;
            let values = d.values(seq * stride, max_exp);
            let all_weights = d.values(seq, max_exp);
            let w = if seq <= 17 {
                windows(seq)
            } else {
                vec![
                    (0, seq),
                    (0, 1),
                    (seq - 1, 1),
                    (3, 17),
                    (seq - 33, 33),
                    (1, 64),
                ]
            };
            for (first, n) in w {
                let weights = &all_weights[..n];
                let oracle = oracle_sum(weights, &values, stride, first, hd);
                let mut reference = sentinel(hd);
                attn_weighted_sum(weights, &values, stride, first, &mut reference).unwrap();
                assert_eq!(
                    bits(&reference),
                    bits(&oracle),
                    "reference hd={hd} seq={seq} first={first} n={n}"
                );
                let mut got = sentinel(hd);
                k.attn_weighted_sum_head(weights, &values, stride, first, &mut got)
                    .unwrap();
                assert_eq!(
                    bits(&got),
                    bits(&oracle),
                    "{} hd={hd} seq={seq} first={first} n={n}",
                    k.name()
                );
            }
        }
    }
}

/// `1 + 2^-11`, `1 + 2^-12`: `(1 + 2^-12)^2 = 1 + 2^-11 + 2^-24` rounds to
/// `1 + 2^-11` (a tie, to even), so `-(1 + 2^-11) + (1 + 2^-12)^2` is `+0`
/// multiplied then added but `2^-24` fused.
const A: f32 = 1.0 + 1.0 / 2048.0;
const B: f32 = 1.0 + 1.0 / 4096.0;

/// The fused sequence of a score or a coordinate, for the check that the
/// inputs below tell the two apart.
fn fused(products: impl Iterator<Item = (f32, f32)>) -> f32 {
    products.fold(0.0_f32, |acc, (x, y)| x.mul_add(y, acc))
}

/// Inputs on which a fused multiply-add gives other bits for every output:
/// each key, and each value coordinate, scaled by its own power of two.
pub(crate) fn check_fma_sensitive<K: Q8Kernels + ?Sized>(k: &K) {
    for hd in [2, 4, 6, 16, 18, 64, 66] {
        for n in [1, 3, 7, 8, 16, 17, 33, 64, 130] {
            // Scores: the query alternates -1 and B, key j's coordinates
            // A * 2^s_j and B * 2^s_j.
            let q: Vec<f32> = (0..hd).map(|c| if c % 2 == 0 { -1.0 } else { B }).collect();
            let power = |j: usize| f32::from_bits(((117 + j % 21) as u32) << 23);
            let mut kt = vec![0.0_f32; hd * n];
            for j in 0..n {
                for c in 0..hd {
                    kt[c * n + j] = (if c % 2 == 0 { A } else { B }) * power(j);
                }
            }
            let mut want = sentinel(n);
            attn_scores(&q, &kt, n, 0, 1.0, &mut want).unwrap();
            for (j, w) in want.iter().enumerate() {
                assert_eq!(w.to_bits(), 0, "unfused key {j}: +0");
                let f = fused((0..hd).map(|c| (q[c], kt[c * n + j])));
                assert_ne!(f.to_bits(), w.to_bits(), "fused key {j} differs");
            }
            let mut got = sentinel(n);
            k.attn_scores_head(&q, &kt, n, 0, 1.0, &mut got).unwrap();
            assert_eq!(bits(&got), bits(&want), "{} scores hd={hd} n={n}", k.name());

            // Weighted sums: weights alternate -1 and B, value j's
            // coordinates A * 2^s_d or B * 2^s_d, over `2 * (n / 2 + 1)`
            // values (an even count, so every coordinate ends at +0).
            let m = 2 * (n / 2 + 1);
            let weights: Vec<f32> = (0..m).map(|j| if j % 2 == 0 { -1.0 } else { B }).collect();
            let values: Vec<f32> = (0..m * hd)
                .map(|i| (if (i / hd) % 2 == 0 { A } else { B }) * power(i % hd))
                .collect();
            let mut want = sentinel(hd);
            attn_weighted_sum(&weights, &values, hd, 0, &mut want).unwrap();
            for (c, w) in want.iter().enumerate() {
                assert_eq!(w.to_bits(), 0, "unfused coordinate {c}: +0");
                let f = fused((0..m).map(|j| (weights[j], values[j * hd + c])));
                assert_ne!(f.to_bits(), w.to_bits(), "fused coordinate {c} differs");
            }
            let mut got = sentinel(hd);
            k.attn_weighted_sum_head(&weights, &values, hd, 0, &mut got)
                .unwrap();
            assert_eq!(bits(&got), bits(&want), "{} sums hd={hd} m={m}", k.name());
        }
    }
}

/// Every operand flush against an inaccessible page: the query, the
/// transposed keys (the last coordinate's window ends the slice) and the
/// scores; the weights, the values (the last value's coordinates end it)
/// and the output. A read or write one element past any of them faults.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", target_os = "linux"))]
pub(crate) fn check_guarded<K: Q8Kernels + ?Sized>(k: &K, seed: u64) {
    use super::guard::Guarded;
    let mut d = Draw::new(seed);
    for hd in [1, 3, 4, 8, 16, 17, 31, 64, 65] {
        for n in (1..=33).chain([63, 64, 65, 127, 128, 129]) {
            let first = n % 3;
            let stride = first + n;
            let len = (hd - 1) * stride + stride;
            let kt = d.values(len, 20);
            let q = d.values(hd, 20);
            let mut want = sentinel(n);
            attn_scores(&q, &kt, stride, first, 0.25, &mut want).unwrap();
            let gq = Guarded::of(&q);
            let gk = Guarded::of(&kt);
            let mut gout = Guarded::of(&sentinel(n));
            k.attn_scores_head(
                gq.slice(),
                gk.slice(),
                stride,
                first,
                0.25,
                gout.slice_mut(),
            )
            .unwrap();
            assert_eq!(bits(gout.slice()), bits(&want), "scores hd={hd} n={n}");

            let stride = hd + n % 2;
            let len = (first + n - 1) * stride + hd;
            let values = d.values(len, 20);
            let weights = d.values(n, 20);
            let mut want = sentinel(hd);
            attn_weighted_sum(&weights, &values, stride, first, &mut want).unwrap();
            let gw = Guarded::of(&weights);
            let gv = Guarded::of(&values);
            let mut gout = Guarded::of(&sentinel(hd));
            k.attn_weighted_sum_head(gw.slice(), gv.slice(), stride, first, gout.slice_mut())
                .unwrap();
            assert_eq!(bits(gout.slice()), bits(&want), "sums hd={hd} n={n}");
        }
    }
}

/// Every refusal is the reference's, and leaves the output as it was.
pub(crate) fn check_refusals<K: Q8Kernels + ?Sized>(k: &K) {
    let q = [1.0_f32; 4];
    let kt = [0.5_f32; 40];
    let shape = Err(EncoderError::Shape);
    let bound = Err(EncoderError::Bound);
    // (query, keys, stride, first, keys scored, the answer)
    let score_cases: [(
        &[f32],
        &[f32],
        usize,
        usize,
        usize,
        Result<(), EncoderError>,
    ); 9] = [
        (&q, &kt, 10, 0, 10, Ok(())),
        (&q, &kt, 10, 3, 0, Ok(())),
        (&[], &kt, 10, 0, 4, shape),
        (&q, &kt, 0, 0, 4, shape),
        (&q, &kt, 10, 3, 8, shape),
        (&q, &kt[..39], 10, 0, 10, shape),
        (&q, &kt, 10, usize::MAX, 2, bound),
        (&q[..2], &kt, usize::MAX, 0, 1, bound),
        (&q, &kt, 13, 0, 2, shape),
    ];
    for (qq, kk, stride, first, n, want) in score_cases {
        let mut reference = sentinel(n);
        let mut got = sentinel(n);
        assert_eq!(
            attn_scores(qq, kk, stride, first, 0.5, &mut reference),
            want
        );
        assert_eq!(
            k.attn_scores_head(qq, kk, stride, first, 0.5, &mut got),
            want,
            "{} q={} stride={stride} first={first} n={n}",
            k.name(),
            qq.len()
        );
        assert_eq!(bits(&got), bits(&reference));
        if want.is_err() {
            assert_eq!(bits(&got), bits(&sentinel(n)), "a refusal writes nothing");
        }
    }
    let values = [0.25_f32; 30];
    let weights = [1.0_f32; 6];
    // (weights, values, stride, first, head size, the answer)
    let sum_cases: [(
        &[f32],
        &[f32],
        usize,
        usize,
        usize,
        Result<(), EncoderError>,
    ); 9] = [
        (&weights, &values, 5, 0, 5, Ok(())),
        (&[], &values, 5, 2, 5, Ok(())),
        (&weights, &values, 5, 0, 0, shape),
        (&weights, &values, 4, 0, 5, shape),
        (&weights, &values[..29], 5, 0, 5, shape),
        (&weights[..2], &values, 5, usize::MAX, 5, bound),
        (&weights[..2], &values, usize::MAX, 1, 5, bound),
        (&weights[..5], &values, 5, 1, 5, Ok(())),
        (&weights, &values, 5, 1, 5, shape),
    ];
    for (ww, vv, stride, first, hd, want) in sum_cases {
        let mut reference = sentinel(hd);
        let mut got = sentinel(hd);
        assert_eq!(
            attn_weighted_sum(ww, vv, stride, first, &mut reference),
            want
        );
        assert_eq!(
            k.attn_weighted_sum_head(ww, vv, stride, first, &mut got),
            want,
            "{} weights={} stride={stride} first={first} hd={hd}",
            k.name(),
            ww.len()
        );
        assert_eq!(bits(&got), bits(&reference));
        if want.is_err() {
            assert_eq!(bits(&got), bits(&sentinel(hd)), "a refusal writes nothing");
        }
    }
}

/// Both attention entries under a changed control word: refused with `want`,
/// a malformed request too (before its shapes), nothing written.
fn check_refused_under<K: Q8Kernels + ?Sized>(
    k: &K,
    want: Result<(), EncoderError>,
    run: impl Fn(&dyn Fn()),
) {
    let q = [1.0_f32; 3];
    let kt = [2.0_f32; 30];
    let weights = [0.5_f32; 4];
    let values = [3.0_f32; 40];
    run(&|| {
        let mut out = sentinel(10);
        assert_eq!(k.attn_scores_head(&q, &kt, 10, 0, 1.0, &mut out), want);
        assert_eq!(k.attn_scores_head(&[], &kt, 10, 0, 1.0, &mut out), want);
        assert_eq!(k.attn_scores_head(&q, &kt, 0, 0, 1.0, &mut out), want);
        assert_eq!(bits(&out), bits(&sentinel(10)));
        let mut out = sentinel(10);
        assert_eq!(
            k.attn_weighted_sum_head(&weights, &values, 10, 0, &mut out),
            want
        );
        assert_eq!(
            k.attn_weighted_sum_head(&weights, &values, 9, 0, &mut out),
            want
        );
        assert_eq!(
            k.attn_weighted_sum_head(&weights, &[], 10, 0, &mut out),
            want
        );
        assert_eq!(bits(&out), bits(&sentinel(10)));
    });
}

// ---------------------------------------------------------------------------
// x86-64: MXCSR, and the AVX-512, AVX2 and BestQ8 rows.
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod x86 {
    use redeye_model::encoder::EncoderError;
    use redeye_model::profile::MXCSR;
    use redeye_model::quant_i8::{Q8Kernels, ScalarQ8, attn_scores, attn_weighted_sum};
    use redeye_model::refusal::{KernelFault, Refusal};

    use super::super::{admitted, admitted_avx2};
    use super::{
        BestQ8, bits, check_fma_sensitive, check_refusals, check_refused_under, check_scores,
        check_sums, sentinel,
    };
    use crate::dispatch::{MXCSR_STICKY, read_mxcsr_avx2};
    use crate::{Avx2Q8, Avx512Q8, Avx512VnniQ8};

    fn avx512() -> Avx512Q8 {
        Avx512Q8::from_admitted(admitted())
    }

    fn avx2() -> Avx2Q8 {
        Avx2Q8::from_admitted(admitted_avx2())
    }

    fn load_mxcsr(v: u32) {
        // SAFETY: `admitted_avx2()` proved SSE before any value is loaded;
        // LDMXCSR reads 4 bytes from `v`, a live local, and no value loaded
        // here sets a reserved bit.
        unsafe {
            core::arch::asm!("ldmxcsr [{}]", in(reg) &raw const v, options(nostack, readonly));
        }
    }

    /// `f` under MXCSR `value`, restored afterwards (a failed assertion
    /// included, by the guard's drop).
    fn under(value: u32, f: &dyn Fn()) {
        struct Restore(u32);
        impl Drop for Restore {
            fn drop(&mut self) {
                load_mxcsr(self.0);
            }
        }
        let _restore = Restore(read_mxcsr_avx2(admitted_avx2()));
        load_mxcsr(value);
        f();
    }

    /// Each changed MXCSR control bit refused at both attention entries,
    /// before the shapes; the sticky flags ignored, every bit unchanged.
    fn check_mxcsr<K: Q8Kernels + ?Sized>(k: &K) {
        assert_eq!(k.enter(), Ok(()));
        for value in [
            MXCSR | 0x8000,  // flush to zero
            MXCSR | 0x0040,  // denormals are zero
            MXCSR | 0x2000,  // round down
            MXCSR | 0x4000,  // round up
            MXCSR | 0x6000,  // round toward zero
            MXCSR & !0x0080, // invalid-operation exceptions unmasked
        ] {
            let want = Err(EncoderError::Kernel(Refusal::KernelUnavailable(
                KernelFault::Mxcsr { found: value },
            )));
            check_refused_under(k, want, |f| under(value, f));
        }
        let q = [1.5_f32, -2.0, 0.25];
        let kt = [3.0_f32; 30];
        let mut want = sentinel(10);
        attn_scores(&q, &kt, 10, 0, 0.5, &mut want).unwrap();
        let weights = [0.5_f32; 4];
        let values = [1.0e-40_f32; 40];
        let mut want_sum = sentinel(10);
        attn_weighted_sum(&weights, &values, 10, 0, &mut want_sum).unwrap();
        under(MXCSR | MXCSR_STICKY, &|| {
            let mut got = sentinel(10);
            k.attn_scores_head(&q, &kt, 10, 0, 0.5, &mut got).unwrap();
            assert_eq!(bits(&got), bits(&want));
            let mut got = sentinel(10);
            k.attn_weighted_sum_head(&weights, &values, 10, 0, &mut got)
                .unwrap();
            assert_eq!(bits(&got), bits(&want_sum), "subnormal products kept");
        });
        assert_eq!(k.enter(), Ok(()), "restored");
    }

    #[test]
    #[ignore = "AVX-512 row: run with --ignored on an x86-64 AVX-512 host"]
    fn avx512_scores_are_the_scalars_bit_for_bit_at_every_width_and_window() {
        check_scores(&avx512(), 0x0975_0001);
    }

    #[test]
    #[ignore = "AVX-512 row: run with --ignored on an x86-64 AVX-512 host"]
    fn avx512_weighted_sums_are_the_scalars_bit_for_bit_at_every_width_and_window() {
        check_sums(&avx512(), 0x0975_0002);
    }

    #[test]
    #[ignore = "AVX-512 row: run with --ignored on an x86-64 AVX-512 host"]
    fn avx512_attention_gives_the_unfused_bits_where_fusing_would_not() {
        check_fma_sensitive(&avx512());
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "AVX-512 row: run with --ignored on an x86-64 AVX-512 host"]
    fn avx512_attention_reads_and_writes_nothing_past_any_operand() {
        super::check_guarded(&avx512(), 0x0975_0003);
    }

    #[test]
    #[ignore = "AVX-512 row: run with --ignored on an x86-64 AVX-512 host"]
    fn avx512_attention_refuses_as_the_reference_does() {
        check_refusals(&avx512());
    }

    #[test]
    #[ignore = "AVX-512 row: run with --ignored on an x86-64 AVX-512 host"]
    fn avx512_attention_refuses_a_changed_mxcsr_at_every_call() {
        check_mxcsr(&avx512());
    }

    #[test]
    #[ignore = "AVX2 row: run with --ignored on an x86-64 AVX2 host"]
    fn avx2_scores_are_the_scalars_bit_for_bit_at_every_width_and_window() {
        check_scores(&avx2(), 0x0975_0101);
    }

    #[test]
    #[ignore = "AVX2 row: run with --ignored on an x86-64 AVX2 host"]
    fn avx2_weighted_sums_are_the_scalars_bit_for_bit_at_every_width_and_window() {
        check_sums(&avx2(), 0x0975_0102);
    }

    #[test]
    #[ignore = "AVX2 row: run with --ignored on an x86-64 AVX2 host"]
    fn avx2_attention_gives_the_unfused_bits_where_fusing_would_not() {
        check_fma_sensitive(&avx2());
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "AVX2 row: run with --ignored on an x86-64 AVX2 host"]
    fn avx2_attention_reads_and_writes_nothing_past_any_operand() {
        super::check_guarded(&avx2(), 0x0975_0103);
    }

    #[test]
    #[ignore = "AVX2 row: run with --ignored on an x86-64 AVX2 host"]
    fn avx2_attention_refuses_as_the_reference_does() {
        check_refusals(&avx2());
    }

    #[test]
    #[ignore = "AVX2 row: run with --ignored on an x86-64 AVX2 host"]
    fn avx2_attention_refuses_a_changed_mxcsr_at_every_call() {
        check_mxcsr(&avx2());
    }

    #[test]
    #[ignore = "AVX-512 row: run with --ignored on an x86-64 AVX-512 host"]
    fn the_best_backends_attention_is_the_scalars_bit_for_bit() {
        let k = BestQ8::detect();
        check_scores(&k, 0x0975_0201);
        check_sums(&k, 0x0975_0202);
        check_fma_sensitive(&k);
        check_refusals(&k);
        check_mxcsr(&k);
    }

    #[test]
    #[ignore = "AVX-512 row: run with --ignored on an x86-64 AVX-512 host"]
    fn the_best_backend_forwards_attention_to_the_backend_it_holds() {
        let detected = BestQ8::detect();
        if let Ok(vnni) = Avx512VnniQ8::new() {
            assert_eq!(detected, BestQ8::Avx512Vnni(vnni));
            check_fma_sensitive(&BestQ8::Avx512Vnni(vnni));
            check_refusals(&BestQ8::Avx512Vnni(vnni));
            check_mxcsr(&BestQ8::Avx512Vnni(vnni));
        } else {
            assert_eq!(detected, BestQ8::Avx512(avx512()));
        }
        for k in [
            BestQ8::Avx512(avx512()),
            BestQ8::Avx2(avx2()),
            BestQ8::Scalar(ScalarQ8),
        ] {
            check_fma_sensitive(&k);
            check_refusals(&k);
            if k != BestQ8::Scalar(ScalarQ8) {
                check_mxcsr(&k);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// arm64 with NEON: FPCR, and the NEON row.
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use redeye_model::encoder::EncoderError;
    use redeye_model::quant_i8::Q8Kernels;
    use redeye_model::refusal::{KernelFault, Refusal};

    use super::{
        check_fma_sensitive, check_refusals, check_refused_under, check_scores, check_sums,
    };
    use crate::NeonQ8;
    use crate::dispatch::{FPCR_DN, FPCR_FZ, FPCR_RMODE, read_fpcr};

    fn write_fpcr(v: u64) {
        // SAFETY: NEON is this target's baseline, so MSR FPCR cannot trap; it
        // reads no memory and changes only the floating-point controls, which
        // `under` restores.
        unsafe {
            core::arch::asm!("msr fpcr, {}", in(reg) v, options(nomem, nostack, preserves_flags));
        }
    }

    /// `f` under FPCR `value`, restored afterwards (a failed assertion
    /// included, by the guard's drop).
    fn under(value: u64, f: &dyn Fn()) {
        struct Restore(u64);
        impl Drop for Restore {
            fn drop(&mut self) {
                write_fpcr(self.0);
            }
        }
        let _restore = Restore(read_fpcr());
        write_fpcr(value);
        assert_eq!(
            read_fpcr(),
            value,
            "FZ, DN and RMode are in every arm64 FPCR"
        );
        f();
    }

    #[test]
    #[ignore = "NEON row: run with --ignored on an arm64 host"]
    fn neon_scores_are_the_scalars_bit_for_bit_at_every_width_and_window() {
        check_scores(&NeonQ8::new(), 0x0975_0301);
    }

    #[test]
    #[ignore = "NEON row: run with --ignored on an arm64 host"]
    fn neon_weighted_sums_are_the_scalars_bit_for_bit_at_every_width_and_window() {
        check_sums(&NeonQ8::new(), 0x0975_0302);
    }

    #[test]
    #[ignore = "NEON row: run with --ignored on an arm64 host"]
    fn neon_attention_gives_the_unfused_bits_where_fusing_would_not() {
        check_fma_sensitive(&NeonQ8::new());
    }

    #[test]
    #[ignore = "NEON row: run with --ignored on an arm64 host"]
    fn neon_attention_refuses_as_the_reference_does() {
        check_refusals(&NeonQ8::new());
    }

    #[test]
    #[ignore = "NEON row: run with --ignored on an arm64 host"]
    fn neon_attention_refuses_a_changed_fpcr_at_every_call() {
        let k = NeonQ8::new();
        for value in [FPCR_FZ, FPCR_DN, 1 << 22, 2 << 22, FPCR_RMODE] {
            let want = Err(EncoderError::Kernel(Refusal::KernelUnavailable(
                KernelFault::Fpcr { found: value },
            )));
            check_refused_under(&k, want, |f| under(value, f));
        }
        assert_eq!(k.enter(), Ok(()), "restored");
    }
}

// ---------------------------------------------------------------------------
// Every target: the choice's scalar fallback is the reference.
// ---------------------------------------------------------------------------

#[test]
fn the_scalar_choice_gives_the_references_attention() {
    let k = BestQ8::Scalar(ScalarQ8);
    check_fma_sensitive(&k);
    check_refusals(&k);
    check_refusals(&ScalarQ8);
}
