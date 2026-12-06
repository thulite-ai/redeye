//! [`Avx512VnniQ8`]: the AVX-512 VNNI (`vpdpbusd`) backend of the encoder's
//! Q8 integer seam (`q8-i32-sequential-v1`), plus 4x4 register-tiled batched
//! `q8_matmat_i32` reusing each 4-row weight tile across token groups.
//!
//! # Exact 0-ULP proof vs [`redeye_model::quant_i8::ScalarQ8`]
//!
//! In `q8-i32-sequential-v1`, every quantized activation `x_q[k]` and weight
//! `w_q[k]` is in `[-127, 127]` (`-128` is never produced and refused on load).
//! Shifting `u_x[k] = (x_q[k] as u8) ^ 0x80 = x_q[k] + 128` yields unsigned
//! bytes in `[1, 255]` (and `[0, 255]` for arbitrary `i8` raw-dot inputs).
//! `_mm512_dpbusd_epi32(acc, u_x, w_row)` accumulates
//! `sum_k (x_q[k] + 128) * w_q[k]` across 64 bytes per instruction into 16
//! `i32` lanes. Subtracting the exact bias vector `w128 = dpbusd(0, 128u8, w_row)`
//! per lane (`_mm512_sub_epi32(acc, w128)`) recovers the exact signed sum
//! `sum_k x_q[k] * w_q[k]` per lane.
//!
//! Overflow bound up to `Q8_COLS_MAX = 65_536`:
//! - Each of the 16 `i32` lanes sums at most `4 * (65_536 / 64) = 4_096`
//!   products of magnitude `<= 255 * 127 = 32_385` (or `<= 255 * 128 = 32_640`
//!   for arbitrary `i8`), so each lane stays within `+/- 133_693_440 << i32::MAX`.
//! - Each `w128` lane stays within `+/- 67_108_864`.
//! - After per-lane subtraction `acc - w128`, the reduced total over all 16
//!   lanes is bounded by `65_536 * 127 * 127 = 1_057_030_144 < 2^30 < i32::MAX`
//!   for `[-127, 127]` inputs (and `<= 2^30 = 1_073_741_824 < i32::MAX` for
//!   arbitrary `i8` raw-dot inputs).
//! - On tail chunks `< 64` bytes, `_mm512_maskz_loadu_epi8` zeroes disabled
//!   lanes of `w`, so disabled lanes contribute `u_x * 0 = 0` and `128 * 0 = 0`.
//!
//! Therefore every output `i32` is mathematically identical to
//! [`redeye_model::quant_i8::ScalarQ8`]. Floating-point entry points
//! (`enter`, attention, `silu_mul_slice`, `softmax_slice`, and the
//! `q8_linear*` wrappers) enforce MXCSR; direct pure-integer `q8_dot_i32`,
//! `q8_matvec_i32`, and `q8_matmat_i32` calls perform integer-only arithmetic
//! independent of MXCSR.

use core::arch::x86_64::{
    __m512i, _mm512_dpbusd_epi32, _mm512_loadu_si512, _mm512_maskz_loadu_epi8,
    _mm512_reduce_add_epi32, _mm512_set1_epi8, _mm512_setzero_si512, _mm512_sub_epi32,
    _mm512_xor_si512,
};

use redeye_model::encoder::EncoderError;
use redeye_model::quant_i8::{
    Q8_COLS_MAX, Q8Kernels, Q8Matrix, check_attn_scores, check_attn_weighted_sum,
};
use redeye_model::refusal::Refusal;

use super::dispatch::{self, AdmittedVnni};
use super::q8_avx512::{self, CHUNK, TILE, mask64};
use super::q8_avx512_elem;

/// Token tile size for 4x4 register-tiled `matmat` (16 ZMM accumulators).
const TOK_TILE: usize = 4;

macro_rules! vnni_kernel {
    ($($item:tt)*) => {
        #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
        $($item)*
    };
}

vnni_kernel! {
    #[inline]
    fn load(src: &[i8]) -> __m512i {
        let k = mask64(src.len());
        // SAFETY: mask enables lanes 0..min(len, 64) only; disabled lanes are
        // neither read nor non-zero.
        unsafe { _mm512_maskz_loadu_epi8(k, src.as_ptr()) }
    }
}

vnni_kernel! {
    #[inline]
    fn load64(src: &[i8; CHUNK]) -> __m512i {
        // SAFETY: `src` is exactly 64 bytes (`[i8; 64]`); `_mm512_loadu_si512`
        // permits arbitrary alignment and reads only those 64 bytes.
        unsafe { _mm512_loadu_si512(src.as_ptr().cast()) }
    }
}

vnni_kernel! {
    #[inline]
    fn bias128() -> __m512i {
        _mm512_set1_epi8(i8::MIN)
    }
}

vnni_kernel! {
    /// Exact signed `i32` dot product via `vpdpbusd` + `-128 * sum(b)`.
    pub(crate) fn dot_vnni(a: &[i8], b: &[i8]) -> i32 {
        let b128 = bias128();
        let mut acc = _mm512_setzero_si512();
        let mut w128 = _mm512_setzero_si512();
        for (ca, cb) in a.chunks(CHUNK).zip(b.chunks(CHUNK)) {
            let ux = _mm512_xor_si512(load(ca), b128);
            let w = load(cb);
            acc = _mm512_dpbusd_epi32(acc, ux, w);
            w128 = _mm512_dpbusd_epi32(w128, b128, w);
        }
        _mm512_reduce_add_epi32(_mm512_sub_epi32(acc, w128))
    }
}

vnni_kernel! {
    /// Four weight rows against one `xq` via `vpdpbusd`.
    pub(crate) fn matvec_vnni(weights: &[i8], cols: usize, xq: &[i8], acc: &mut [i32]) {
        let Some(tile_len) = cols.checked_mul(TILE).filter(|n| *n > 0) else {
            acc.fill(0);
            return;
        };
        let b128 = bias128();
        let (tiles, left_acc) = acc.as_chunks_mut::<TILE>();
        let blocks = weights.chunks_exact(tile_len);
        let left_rows = blocks.remainder().chunks_exact(cols);
        for (out, block) in tiles.iter_mut().zip(blocks) {
            let mut four = block.chunks_exact(cols);
            let (Some(r0), Some(r1), Some(r2), Some(r3)) =
                (four.next(), four.next(), four.next(), four.next())
            else {
                continue;
            };
            let mut a0 = _mm512_setzero_si512();
            let mut a1 = _mm512_setzero_si512();
            let mut a2 = _mm512_setzero_si512();
            let mut a3 = _mm512_setzero_si512();
            let mut b0 = _mm512_setzero_si512();
            let mut b1 = _mm512_setzero_si512();
            let mut b2 = _mm512_setzero_si512();
            let mut b3 = _mm512_setzero_si512();
            let rows = r0
                .chunks(CHUNK)
                .zip(r1.chunks(CHUNK))
                .zip(r2.chunks(CHUNK))
                .zip(r3.chunks(CHUNK));
            for (xc, (((c0, c1), c2), c3)) in xq.chunks(CHUNK).zip(rows) {
                let ux = _mm512_xor_si512(load(xc), b128);
                let w0 = load(c0);
                let w1 = load(c1);
                let w2 = load(c2);
                let w3 = load(c3);
                a0 = _mm512_dpbusd_epi32(a0, ux, w0);
                a1 = _mm512_dpbusd_epi32(a1, ux, w1);
                a2 = _mm512_dpbusd_epi32(a2, ux, w2);
                a3 = _mm512_dpbusd_epi32(a3, ux, w3);
                b0 = _mm512_dpbusd_epi32(b0, b128, w0);
                b1 = _mm512_dpbusd_epi32(b1, b128, w1);
                b2 = _mm512_dpbusd_epi32(b2, b128, w2);
                b3 = _mm512_dpbusd_epi32(b3, b128, w3);
            }
            *out = [
                _mm512_reduce_add_epi32(_mm512_sub_epi32(a0, b0)),
                _mm512_reduce_add_epi32(_mm512_sub_epi32(a1, b1)),
                _mm512_reduce_add_epi32(_mm512_sub_epi32(a2, b2)),
                _mm512_reduce_add_epi32(_mm512_sub_epi32(a3, b3)),
            ];
        }
        for (slot, row) in left_acc.iter_mut().zip(left_rows) {
            *slot = dot_vnni(xq, row);
        }
    }
}

vnni_kernel! {
    /// Precompute the four `w128 = dpbusd(0, 128u8, w)` bias accumulators once
    /// for a 4-row weight tile across all tokens.
    fn precompute_bias4(
        r0: &[i8],
        r1: &[i8],
        r2: &[i8],
        r3: &[i8],
        b128: __m512i,
    ) -> [__m512i; TILE] {
        let mut b0 = _mm512_setzero_si512();
        let mut b1 = _mm512_setzero_si512();
        let mut b2 = _mm512_setzero_si512();
        let mut b3 = _mm512_setzero_si512();
        for (((c0, c1), c2), c3) in r0
            .chunks(CHUNK)
            .zip(r1.chunks(CHUNK))
            .zip(r2.chunks(CHUNK))
            .zip(r3.chunks(CHUNK))
        {
            b0 = _mm512_dpbusd_epi32(b0, b128, load(c0));
            b1 = _mm512_dpbusd_epi32(b1, b128, load(c1));
            b2 = _mm512_dpbusd_epi32(b2, b128, load(c2));
            b3 = _mm512_dpbusd_epi32(b3, b128, load(c3));
        }
        [b0, b1, b2, b3]
    }
}

vnni_kernel! {
    /// Multiply four weight rows against four input tokens (16 ZMM accumulators)
    /// and write `[r_base..r_base + 4]` into each token's output slice.
    /// Full 64-byte chunks run branch-free with unmasked `vmovdqu8` loads and
    /// peak 22 ZMMs live (zero register spills); any `< 64`-byte tail runs once.
    #[allow(
        clippy::too_many_lines,
        reason = "unrolled 4x4 VNNI microkernel keeping all 16 ZMM accumulators live"
    )]
    fn matmat_tile4x4(
        w_rows: [&[i8]; TILE],
        toks: [&[i8]; TOK_TILE],
        bias: [__m512i; TILE],
        b128: __m512i,
        out_rows: [&mut [i32]; TOK_TILE],
    ) {
        let [r0, r1, r2, r3] = w_rows;
        let [t0, t1, t2, t3] = toks;
        let [b0, b1, b2, b3] = bias;
        let [o0, o1, o2, o3] = out_rows;

        let mut acc0 = [_mm512_setzero_si512(); TILE];
        let mut acc1 = [_mm512_setzero_si512(); TILE];
        let mut acc2 = [_mm512_setzero_si512(); TILE];
        let mut acc3 = [_mm512_setzero_si512(); TILE];

        let (rc0, w_rem0) = r0.as_chunks::<CHUNK>();
        let (rc1, w_rem1) = r1.as_chunks::<CHUNK>();
        let (rc2, w_rem2) = r2.as_chunks::<CHUNK>();
        let (rc3, w_rem3) = r3.as_chunks::<CHUNK>();
        let (tc0, tok_rem0) = t0.as_chunks::<CHUNK>();
        let (tc1, tok_rem1) = t1.as_chunks::<CHUNK>();
        let (tc2, tok_rem2) = t2.as_chunks::<CHUNK>();
        let (tc3, tok_rem3) = t3.as_chunks::<CHUNK>();

        let n_full = rc0.len();
        for idx in 0..n_full {
            let (Some(c0), Some(c1), Some(c2), Some(c3)) =
                (rc0.get(idx), rc1.get(idx), rc2.get(idx), rc3.get(idx))
            else {
                break;
            };
            let (Some(k0), Some(k1), Some(k2), Some(k3)) =
                (tc0.get(idx), tc1.get(idx), tc2.get(idx), tc3.get(idx))
            else {
                break;
            };

            let u0 = _mm512_xor_si512(load64(k0), b128);
            let u1 = _mm512_xor_si512(load64(k1), b128);
            let u2 = _mm512_xor_si512(load64(k2), b128);
            let u3 = _mm512_xor_si512(load64(k3), b128);

            let w0 = load64(c0);
            acc0[0] = _mm512_dpbusd_epi32(acc0[0], u0, w0);
            acc1[0] = _mm512_dpbusd_epi32(acc1[0], u1, w0);
            acc2[0] = _mm512_dpbusd_epi32(acc2[0], u2, w0);
            acc3[0] = _mm512_dpbusd_epi32(acc3[0], u3, w0);

            let w1 = load64(c1);
            acc0[1] = _mm512_dpbusd_epi32(acc0[1], u0, w1);
            acc1[1] = _mm512_dpbusd_epi32(acc1[1], u1, w1);
            acc2[1] = _mm512_dpbusd_epi32(acc2[1], u2, w1);
            acc3[1] = _mm512_dpbusd_epi32(acc3[1], u3, w1);

            let w2 = load64(c2);
            acc0[2] = _mm512_dpbusd_epi32(acc0[2], u0, w2);
            acc1[2] = _mm512_dpbusd_epi32(acc1[2], u1, w2);
            acc2[2] = _mm512_dpbusd_epi32(acc2[2], u2, w2);
            acc3[2] = _mm512_dpbusd_epi32(acc3[2], u3, w2);

            let w3 = load64(c3);
            acc0[3] = _mm512_dpbusd_epi32(acc0[3], u0, w3);
            acc1[3] = _mm512_dpbusd_epi32(acc1[3], u1, w3);
            acc2[3] = _mm512_dpbusd_epi32(acc2[3], u2, w3);
            acc3[3] = _mm512_dpbusd_epi32(acc3[3], u3, w3);
        }

        if !w_rem0.is_empty() {
            let u0 = _mm512_xor_si512(load(tok_rem0), b128);
            let u1 = _mm512_xor_si512(load(tok_rem1), b128);
            let u2 = _mm512_xor_si512(load(tok_rem2), b128);
            let u3 = _mm512_xor_si512(load(tok_rem3), b128);

            for (ri, rem_w) in [w_rem0, w_rem1, w_rem2, w_rem3].into_iter().enumerate() {
                let wv = load(rem_w);
                if let Some(a) = acc0.get_mut(ri) {
                    *a = _mm512_dpbusd_epi32(*a, u0, wv);
                }
                if let Some(a) = acc1.get_mut(ri) {
                    *a = _mm512_dpbusd_epi32(*a, u1, wv);
                }
                if let Some(a) = acc2.get_mut(ri) {
                    *a = _mm512_dpbusd_epi32(*a, u2, wv);
                }
                if let Some(a) = acc3.get_mut(ri) {
                    *a = _mm512_dpbusd_epi32(*a, u3, wv);
                }
            }
        }

        for (dst, acc) in [(o0, acc0), (o1, acc1), (o2, acc2), (o3, acc3)] {
            if let Some(quad) = dst.first_chunk_mut::<TILE>() {
                *quad = [
                    _mm512_reduce_add_epi32(_mm512_sub_epi32(acc[0], b0)),
                    _mm512_reduce_add_epi32(_mm512_sub_epi32(acc[1], b1)),
                    _mm512_reduce_add_epi32(_mm512_sub_epi32(acc[2], b2)),
                    _mm512_reduce_add_epi32(_mm512_sub_epi32(acc[3], b3)),
                ];
            }
        }
    }
}

vnni_kernel! {
    /// Multiply four weight rows against one input token using precomputed bias.
    fn matmat_tile4x1(
        w_rows: [&[i8]; TILE],
        tok: &[i8],
        bias: [__m512i; TILE],
        b128: __m512i,
        out_row: &mut [i32],
    ) {
        let [r0, r1, r2, r3] = w_rows;
        let [b0, b1, b2, b3] = bias;
        let mut a0 = _mm512_setzero_si512();
        let mut a1 = _mm512_setzero_si512();
        let mut a2 = _mm512_setzero_si512();
        let mut a3 = _mm512_setzero_si512();
        let w_iter = r0
            .chunks(CHUNK)
            .zip(r1.chunks(CHUNK))
            .zip(r2.chunks(CHUNK))
            .zip(r3.chunks(CHUNK));
        for (xc, (((c0, c1), c2), c3)) in tok.chunks(CHUNK).zip(w_iter) {
            let ux = _mm512_xor_si512(load(xc), b128);
            a0 = _mm512_dpbusd_epi32(a0, ux, load(c0));
            a1 = _mm512_dpbusd_epi32(a1, ux, load(c1));
            a2 = _mm512_dpbusd_epi32(a2, ux, load(c2));
            a3 = _mm512_dpbusd_epi32(a3, ux, load(c3));
        }
        if let Some(quad) = out_row.first_chunk_mut::<TILE>() {
            *quad = [
                _mm512_reduce_add_epi32(_mm512_sub_epi32(a0, b0)),
                _mm512_reduce_add_epi32(_mm512_sub_epi32(a1, b1)),
                _mm512_reduce_add_epi32(_mm512_sub_epi32(a2, b2)),
                _mm512_reduce_add_epi32(_mm512_sub_epi32(a3, b3)),
            ];
        }
    }
}

vnni_kernel! {
    /// 4x4 register-tiled `vpdpbusd` batched GEMM: streams each 4-row weight
    /// tile (only ~3 KB, hot in L1) once across all `seq` tokens in tiles of
    /// 4 tokens (16 ZMM accumulators), precomputing `w128` once per weight row.
    pub(crate) fn matmat_vnni(
        weights: &[i8],
        rows: usize,
        cols: usize,
        xq: &[i8],
        seq: usize,
        acc: &mut [i32],
    ) {
        if seq == 0 || rows == 0 || cols == 0 {
            return;
        }
        if seq == 1 {
            matvec_vnni(weights, cols, xq, acc);
            return;
        }
        let b128 = bias128();
        let Some(tile_len) = cols.checked_mul(TILE) else {
            return;
        };
        let Some(tok_in_tile) = cols.checked_mul(TOK_TILE) else {
            return;
        };
        let Some(tok_out_tile) = rows.checked_mul(TOK_TILE) else {
            return;
        };
        let blocks = weights.chunks_exact(tile_len);
        let rem_rows = blocks.remainder();
        let mut r_base = 0_usize;

        for block in blocks {
            let mut four = block.chunks_exact(cols);
            let (Some(r0), Some(r1), Some(r2), Some(r3)) =
                (four.next(), four.next(), four.next(), four.next())
            else {
                continue;
            };
            let bias = precompute_bias4(r0, r1, r2, r3, b128);
            let w_rows = [r0, r1, r2, r3];

            let mut x_tiles = xq.chunks_exact(tok_in_tile);
            let mut y_tiles = acc.chunks_exact_mut(tok_out_tile);
            for (x_quad, y_quad) in (&mut x_tiles).zip(&mut y_tiles) {
                let mut xt = x_quad.chunks_exact(cols);
                let mut yt = y_quad.chunks_exact_mut(rows);
                let (Some(t0), Some(t1), Some(t2), Some(t3)) =
                    (xt.next(), xt.next(), xt.next(), xt.next())
                else {
                    continue;
                };
                let (Some(y0), Some(y1), Some(y2), Some(y3)) =
                    (yt.next(), yt.next(), yt.next(), yt.next())
                else {
                    continue;
                };
                let (Some(o0), Some(o1), Some(o2), Some(o3)) = (
                    y0.get_mut(r_base..),
                    y1.get_mut(r_base..),
                    y2.get_mut(r_base..),
                    y3.get_mut(r_base..),
                ) else {
                    continue;
                };
                matmat_tile4x4(w_rows, [t0, t1, t2, t3], bias, b128, [o0, o1, o2, o3]);
            }

            for (tok, y_row) in x_tiles
                .remainder()
                .chunks_exact(cols)
                .zip(y_tiles.into_remainder().chunks_exact_mut(rows))
            {
                if let Some(dst) = y_row.get_mut(r_base..) {
                    matmat_tile4x1(w_rows, tok, bias, b128, dst);
                }
            }
            r_base = r_base.saturating_add(TILE);
        }

        for row in rem_rows.chunks_exact(cols) {
            let mut b0 = _mm512_setzero_si512();
            for wc in row.chunks(CHUNK) {
                b0 = _mm512_dpbusd_epi32(b0, b128, load(wc));
            }
            for (tok, y_row) in xq.chunks_exact(cols).zip(acc.chunks_exact_mut(rows)) {
                let mut a0 = _mm512_setzero_si512();
                for (xc, wc) in tok.chunks(CHUNK).zip(row.chunks(CHUNK)) {
                    a0 = _mm512_dpbusd_epi32(a0, _mm512_xor_si512(load(xc), b128), load(wc));
                }
                if let Some(slot) = y_row.get_mut(r_base) {
                    *slot = _mm512_reduce_add_epi32(_mm512_sub_epi32(a0, b0));
                }
            }
            r_base = r_base.saturating_add(1);
        }
    }
}

/// The AVX-512 VNNI Q8 backend: dispatch's proof for this processor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Avx512VnniQ8 {
    admitted: AdmittedVnni,
}

impl Avx512VnniQ8 {
    /// Admit this processor ([`dispatch::admit_vnni`]: AVX-512F + BW + VNNI + XCR0).
    ///
    /// # Errors
    ///
    /// `KernelUnavailable(FeatureMissing)`.
    pub fn new() -> Result<Avx512VnniQ8, Refusal> {
        Ok(Avx512VnniQ8::from_admitted(dispatch::admit_vnni()?))
    }

    /// The backend under a VNNI admission already made.
    #[must_use]
    pub const fn from_admitted(admitted: AdmittedVnni) -> Avx512VnniQ8 {
        Avx512VnniQ8 { admitted }
    }

    /// The admission this backend runs under.
    #[must_use]
    pub fn admitted(&self) -> AdmittedVnni {
        self.admitted
    }
}

impl Q8Kernels for Avx512VnniQ8 {
    fn name(&self) -> &'static str {
        "avx512vnni-q8"
    }

    fn enter(&self) -> Result<(), EncoderError> {
        dispatch::mxcsr_admits(dispatch::read_mxcsr(self.admitted.as_avx512()))
            .map_err(EncoderError::Kernel)
    }

    fn q8_dot_i32(&self, a: &[i8], b: &[i8]) -> Result<i32, EncoderError> {
        if a.len() != b.len() {
            return Err(EncoderError::Shape);
        }
        if a.len() > Q8_COLS_MAX {
            return Err(EncoderError::Bound);
        }
        if a.is_empty() {
            return Ok(0);
        }
        // SAFETY: `self.admitted` proves AVX-512F, BW, VNNI, and XCR0 ZMM state;
        // lengths checked equal and <= Q8_COLS_MAX; loads are masked to chunks.
        Ok(unsafe { dot_vnni(a, b) })
    }

    fn q8_matvec_i32(&self, m: &Q8Matrix, xq: &[i8], acc: &mut [i32]) -> Result<(), EncoderError> {
        if xq.len() != m.cols() || acc.len() != m.rows() {
            return Err(EncoderError::Shape);
        }
        if m.cols() > Q8_COLS_MAX {
            return Err(EncoderError::Bound);
        }
        if Some(m.weights().len()) != m.rows().checked_mul(m.cols()) {
            return Err(EncoderError::Shape);
        }
        // SAFETY: admitted; all shapes and bounds checked above.
        unsafe { matvec_vnni(m.weights(), m.cols(), xq, acc) };
        Ok(())
    }

    fn q8_matmat_i32(
        &self,
        m: &Q8Matrix,
        xq: &[i8],
        seq: usize,
        acc: &mut [i32],
    ) -> Result<(), EncoderError> {
        let cols = m.cols();
        let rows = m.rows();
        let expected_x = seq.checked_mul(cols).ok_or(EncoderError::Bound)?;
        let expected_y = seq.checked_mul(rows).ok_or(EncoderError::Bound)?;
        if xq.len() != expected_x || acc.len() != expected_y {
            return Err(EncoderError::Shape);
        }
        if cols > Q8_COLS_MAX {
            return Err(EncoderError::Bound);
        }
        if Some(m.weights().len()) != rows.checked_mul(cols) {
            return Err(EncoderError::Shape);
        }
        // SAFETY: admitted; all shapes, multiplication bounds, and Q8_COLS_MAX checked above.
        unsafe { matmat_vnni(m.weights(), rows, cols, xq, seq, acc) };
        Ok(())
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
        self.enter()?;
        check_attn_scores(q, keys_t, stride, first, out.len())?;
        if out.is_empty() {
            return Ok(());
        }
        // SAFETY: VNNI admission is a strict superset of AVX-512BW; MXCSR and shapes checked.
        unsafe { q8_avx512::attn_scores(q, keys_t, stride, first, scale, out) };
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
        self.enter()?;
        check_attn_weighted_sum(weights.len(), values, stride, first, out.len())?;
        if weights.is_empty() {
            out.fill(0.0);
            return Ok(());
        }
        // SAFETY: VNNI admission is a strict superset of AVX-512BW; MXCSR and shapes checked.
        unsafe { q8_avx512::attn_weighted_sum(weights, values, stride, first, out) };
        Ok(())
    }

    fn silu_mul_slice(&self, gate: &mut [f32], up: &[f32]) -> Result<(), EncoderError> {
        self.enter()?;
        if gate.len() != up.len() {
            return Err(EncoderError::Shape);
        }
        // SAFETY: VNNI admission is a strict superset of AVX-512BW; MXCSR checked above.
        unsafe { q8_avx512_elem::silu_mul_avx512(gate, up) }.map_err(EncoderError::Primitive)
    }

    fn softmax_slice(&self, scores: &mut [f32]) -> Result<(), EncoderError> {
        self.enter()?;
        // SAFETY: VNNI admission is a strict superset of AVX-512BW; MXCSR checked above.
        unsafe { q8_avx512_elem::softmax_avx512(scores) }.map_err(EncoderError::Primitive)
    }
}
