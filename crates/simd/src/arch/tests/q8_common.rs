//! The Q8 backends' shared checks against the scalar oracle (`ScalarQ8`,
//! `q8_linear`, `q8_linear_batch_with`), generic over the backend so the
//! AVX-512 VNNI, AVX-512BW, AVX2, NEON rows and `BestQ8` run the same ones:
//! the exact `i32` sum at every tail and boundary up to `Q8_COLS_MAX` and at
//! the extremes of `i8`, every 4-row tile remainder, batched `q8_matmat_i32`,
//! and refusals before any kernel. Portable: no instruction set is named here.

use core::cell::Cell;
use std::vec;
use std::vec::Vec;

use redeye_model::encoder::EncoderError;
use redeye_model::quant_i8::{
    LinearLayer, Q8_COLS_MAX, Q8Kernels, Q8Matrix, ScalarQ8, q8_linear, q8_linear_batch_with,
    q8_linear_with,
};

use super::{Draw, bits};

/// `n` bytes over the whole of `i8`, -128 included.
pub(super) fn bytes(d: &mut Draw, n: usize) -> Vec<i8> {
    (0..n).map(|_| d.word() as i8).collect()
}

/// `n` bytes in `[-127, 127]` (symmetric Q8 weight range).
pub(super) fn q8_bytes(d: &mut Draw, n: usize) -> Vec<i8> {
    bytes(d, n)
        .into_iter()
        .map(|b| if b == i8::MIN { -127 } else { b })
        .collect()
}

/// The vectors each length is tried with: drawn, and the extremes.
pub(super) fn patterns(d: &mut Draw, n: usize) -> Vec<(&'static str, Vec<i8>)> {
    vec![
        ("random", bytes(d, n)),
        ("all-127", vec![127; n]),
        ("all-minus-127", vec![-127; n]),
        ("all-minus-128", vec![-128; n]),
        (
            "alternating-127-minus-128",
            (0..n)
                .map(|i| if i % 2 == 0 { 127 } else { -128 })
                .collect(),
        ),
    ]
}

/// The sum in `i64`, independent of both backends.
pub(super) fn wide_dot(a: &[i8], b: &[i8]) -> i64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| i64::from(*x) * i64::from(*y))
        .sum()
}

/// Lengths: every tail of the first two chunks and into a third, then the
/// encoders' widths and the bound itself.
pub(super) fn dot_lengths() -> Vec<usize> {
    let mut v: Vec<usize> = (0..=131).collect();
    v.extend([255, 256, 257, 384, 768, 1_024, 1_536, 4_096, Q8_COLS_MAX]);
    v
}

/// The row counts (every 4-row tile remainder, 0 to 3) and column counts.
pub(super) fn tile_rows() -> [usize; 11] {
    [1, 2, 3, 4, 5, 7, 8, 9, 17, 64, 768]
}

pub(super) fn tile_cols() -> Vec<usize> {
    let mut v: Vec<usize> = (1..=65).collect();
    v.extend([127, 128, 129, 384, 768, 1_024]);
    v
}

/// `k`'s dot product is the scalar's at every length of [`dot_lengths`],
/// for every pair of [`patterns`], and at both extremes of the bound.
pub(super) fn check_dot<K: Q8Kernels + ?Sized>(k: &K, seed: u64) {
    assert_eq!(k.enter(), Ok(()));
    let mut d = Draw::new(seed);
    for n in dot_lengths() {
        let ps = patterns(&mut d, n);
        for (na, a) in &ps {
            for (nb, b) in &ps {
                let want = ScalarQ8.q8_dot_i32(a, b).unwrap();
                assert_eq!(i64::from(want), wide_dot(a, b), "{n} {na} {nb}");
                assert_eq!(k.q8_dot_i32(a, b), Ok(want), "{n} {na} {nb}");
            }
        }
    }
    // The two extremes of the bound: 65,536 products of -128 * -128 is
    // 2^30, of -128 * 127 is -1,065,353,216; both exact.
    let low = vec![-128_i8; Q8_COLS_MAX];
    let high = vec![127_i8; Q8_COLS_MAX];
    assert_eq!(k.q8_dot_i32(&low, &low), Ok(1 << 30));
    assert_eq!(k.q8_dot_i32(&low, &high), Ok(-1_065_353_216));
}

/// `k` refuses a length mismatch (`Shape`) and a length past the bound
/// (`Bound`) as the oracle does, before any kernel.
pub(super) fn check_refusals<K: Q8Kernels + ?Sized>(k: &K) {
    assert_eq!(k.q8_dot_i32(&[], &[]), Ok(0));
    assert_eq!(k.q8_dot_i32(&[1, 2], &[1]), Err(EncoderError::Shape));
    assert_eq!(k.q8_dot_i32(&[], &[1]), Err(EncoderError::Shape));
    let long = vec![1_i8; 200];
    assert_eq!(k.q8_dot_i32(&long, &long[..199]), Err(EncoderError::Shape));
    let over = vec![1_i8; Q8_COLS_MAX + 1];
    assert_eq!(k.q8_dot_i32(&over, &over), Err(EncoderError::Bound));
    assert_eq!(
        ScalarQ8.q8_dot_i32(&over, &over),
        Err(EncoderError::Bound),
        "the oracle refuses the same"
    );
    // The matrix-vector form refuses a wrong `xq` or `acc` by shape.
    let m = Q8Matrix::quantize_f32(&Draw::new(3).moderates(5 * 7, 1.0), 5, 7).unwrap();
    let mut acc = vec![0; 5];
    assert_eq!(
        k.q8_matvec_i32(&m, &[1; 6], &mut acc),
        Err(EncoderError::Shape)
    );
    assert_eq!(
        k.q8_matvec_i32(&m, &[1; 7], &mut [0; 4]),
        Err(EncoderError::Shape)
    );
    assert_eq!(k.q8_matvec_i32(&m, &[1; 7], &mut acc), Ok(()));
    // Batched matrix-matrix refusals.
    let mut bad_out = vec![0_i32; 9];
    assert_eq!(
        k.q8_matmat_i32(&m, &[1; 14], 2, &mut bad_out),
        Err(EncoderError::Shape)
    );
    let mut ok_out = vec![0_i32; 10];
    assert_eq!(
        k.q8_matmat_i32(&m, &[1; 13], 2, &mut ok_out),
        Err(EncoderError::Shape)
    );
    assert_eq!(k.q8_matmat_i32(&m, &[1; 14], 2, &mut ok_out), Ok(()));
    // Row-sliced batched matrix-matrix refusals.
    assert_eq!(
        k.q8_matmat_rows_i32(&m, 4, 2, &[1; 14], 2, &mut [0; 4]),
        Err(EncoderError::Shape)
    );
    assert_eq!(
        k.q8_matmat_rows_i32(&m, 1, 3, &[1; 14], 2, &mut [0; 5]),
        Err(EncoderError::Shape)
    );
    assert_eq!(
        k.q8_matmat_rows_i32(&m, 1, 3, &[1; 13], 2, &mut [0; 6]),
        Err(EncoderError::Shape)
    );
    assert_eq!(
        k.q8_matmat_rows_i32(&m, 1, 3, &[1; 14], 2, &mut [0; 6]),
        Ok(())
    );
}

/// `k`'s matrix-vector sums and its whole Q8 layer are the scalar's over
/// `row_counts` (every 4-row tile remainder) and [`tile_cols`].
pub(super) fn check_matvec<K: Q8Kernels + ?Sized>(k: &K, seed: u64, row_counts: &[usize]) {
    let mut d = Draw::new(seed);
    for &rows in row_counts {
        for cols in tile_cols() {
            let w = d.moderates(rows * cols, 2.0);
            let m = Q8Matrix::quantize_f32(&w, rows, cols).unwrap();
            let x = d.moderates(cols, 3.0);
            // Integer sums, over a quantized vector and over every i8.
            for xq in [
                redeye_model::quant_i8::quantize_activations_i8(&x)
                    .unwrap()
                    .0,
                bytes(&mut d, cols),
            ] {
                let mut want = vec![0; rows];
                ScalarQ8.q8_matvec_i32(&m, &xq, &mut want).unwrap();
                let mut got = vec![i32::MIN; rows];
                k.q8_matvec_i32(&m, &xq, &mut got).unwrap();
                assert_eq!(got, want, "{rows}x{cols}");
            }
            // The whole layer, with and without a bias, to the bit.
            let bias = d.moderates(rows, 1.0);
            for b in [None, Some(bias.as_slice())] {
                let mut want = vec![0.0; rows];
                q8_linear(&m, &x, b, &mut want).unwrap();
                let mut got = vec![f32::NAN; rows];
                q8_linear_with(k, &m, &x, b, &mut got).unwrap();
                assert_eq!(
                    bits(&got),
                    bits(&want),
                    "{rows}x{cols} bias={}",
                    b.is_some()
                );
            }
        }
    }
    // Extreme stored weights: every row all 127 or all -127 against x of
    // both signs, so every lane's partial sums are at their largest.
    for &rows in row_counts {
        let cols = 129;
        let weights: Vec<i8> = (0..rows * cols)
            .map(|i| if (i / cols) % 2 == 0 { 127 } else { -127 })
            .collect();
        let m = Q8Matrix::from_parts(weights, vec![0.5; rows], rows, cols).unwrap();
        for xq in [vec![-128_i8; cols], vec![127; cols], bytes(&mut d, cols)] {
            let mut want = vec![0; rows];
            ScalarQ8.q8_matvec_i32(&m, &xq, &mut want).unwrap();
            let mut got = vec![0; rows];
            k.q8_matvec_i32(&m, &xq, &mut got).unwrap();
            assert_eq!(got, want, "{rows}");
        }
    }
}

/// Batched `q8_matmat_i32`, `q8_linear_batch_with`, and `LinearLayer` parity
/// against `ScalarQ8` across every 4x4 tile remainder and chunk tail.
pub(super) fn check_matmat<K: Q8Kernels + ?Sized>(k: &K, seed: u64) {
    let mut d = Draw::new(seed);
    for seq in [0_usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16] {
        for rows in [1_usize, 2, 3, 4, 5, 7, 9] {
            for cols in [1_usize, 15, 63, 64, 65, 127, 128, 129] {
                let w = q8_bytes(&mut d, rows * cols);
                let scales = vec![0.02_f32; rows];
                let m = Q8Matrix::from_parts(w, scales, rows, cols).unwrap();
                let xq = q8_bytes(&mut d, seq * cols);
                let mut got = vec![i32::MIN; seq * rows];
                let mut want = vec![i32::MIN; seq * rows];
                k.q8_matmat_i32(&m, &xq, seq, &mut got).unwrap();
                ScalarQ8.q8_matmat_i32(&m, &xq, seq, &mut want).unwrap();
                assert_eq!(got, want, "seq={seq} rows={rows} cols={cols}");
            }
        }
    }
    // Row-sliced `q8_matmat_rows_i32` across aligned/unaligned starts, counts, and 6x4/4x4/4x1 tails.
    for (rows, cols) in [(17_usize, 65_usize), (32, 129)] {
        let w = q8_bytes(&mut d, rows * cols);
        let scales = vec![0.02_f32; rows];
        let m = Q8Matrix::from_parts(w, scales, rows, cols).unwrap();
        for seq in [0_usize, 1, 4, 5, 6, 10, 16] {
            let xq = q8_bytes(&mut d, seq * cols);
            for (row_start, row_count) in [(0, 0), (0, 4), (4, 8), (3, 7), (rows - 1, 1)] {
                if row_start + row_count > rows {
                    continue;
                }
                let mut got = vec![i32::MIN; seq * row_count];
                let mut want = vec![i32::MIN; seq * row_count];
                k.q8_matmat_rows_i32(&m, row_start, row_count, &xq, seq, &mut got)
                    .unwrap();
                ScalarQ8
                    .q8_matmat_rows_i32(&m, row_start, row_count, &xq, seq, &mut want)
                    .unwrap();
                assert_eq!(
                    got, want,
                    "matmat_rows seq={seq} start={row_start} count={row_count} cols={cols}"
                );
            }
        }
    }
    // End-to-end batched Q8 linear layer (with and without bias).
    for (seq, rows, cols) in [(1, 13, 65), (5, 17, 129), (9, 32, 768)] {
        let w = d.moderates(rows * cols, 1.5);
        let bias = d.moderates(rows, 0.25);
        let xs = d.moderates(seq * cols, 2.0);
        let layer = LinearLayer::f32(w, Some(bias), rows, cols)
            .unwrap()
            .to_q8()
            .unwrap();
        let mut want = vec![0.0_f32; seq * rows];
        let mut got = vec![f32::NAN; seq * rows];
        layer
            .forward_batch_with_q8(&ScalarQ8, &xs, seq, &mut want)
            .unwrap();
        layer.forward_batch_with_q8(k, &xs, seq, &mut got).unwrap();
        assert_eq!(bits(&got), bits(&want), "batch seq={seq} {rows}x{cols}");

        if let LinearLayer::Q8 { matrix, .. } = &layer {
            let mut want_nb = vec![0.0_f32; seq * rows];
            let mut got_nb = vec![f32::NAN; seq * rows];
            q8_linear_batch_with(&ScalarQ8, matrix, &xs, seq, None, &mut want_nb).unwrap();
            q8_linear_batch_with(k, matrix, &xs, seq, None, &mut got_nb).unwrap();
            assert_eq!(
                bits(&got_nb),
                bits(&want_nb),
                "batch-nobias seq={seq} {rows}x{cols}"
            );
        }
    }
}

/// A backend, counting the matrix-vector and matrix-matrix calls that reach it.
#[derive(Debug)]
pub(super) struct Counted<K> {
    inner: K,
    calls: Cell<usize>,
}

impl<K: Q8Kernels> Counted<K> {
    pub(super) fn new(inner: K) -> Counted<K> {
        Counted {
            inner,
            calls: Cell::new(0),
        }
    }

    pub(super) fn take(&self) -> usize {
        self.calls.replace(0)
    }
}

impl<K: Q8Kernels> Q8Kernels for Counted<K> {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn enter(&self) -> Result<(), EncoderError> {
        self.inner.enter()
    }

    fn q8_dot_i32(&self, a: &[i8], b: &[i8]) -> Result<i32, EncoderError> {
        self.inner.q8_dot_i32(a, b)
    }

    fn q8_matvec_i32(&self, m: &Q8Matrix, xq: &[i8], acc: &mut [i32]) -> Result<(), EncoderError> {
        self.calls.set(self.calls.get() + 1);
        self.inner.q8_matvec_i32(m, xq, acc)
    }

    fn q8_matmat_i32(
        &self,
        m: &Q8Matrix,
        xq: &[i8],
        seq: usize,
        acc: &mut [i32],
    ) -> Result<(), EncoderError> {
        self.calls.set(self.calls.get() + 1);
        self.inner.q8_matmat_i32(m, xq, seq, acc)
    }

    fn q8_matmat_rows_i32(
        &self,
        m: &Q8Matrix,
        row_start: usize,
        row_count: usize,
        xq: &[i8],
        seq: usize,
        acc: &mut [i32],
    ) -> Result<(), EncoderError> {
        self.calls.set(self.calls.get() + 1);
        self.inner
            .q8_matmat_rows_i32(m, row_start, row_count, xq, seq, acc)
    }
}
