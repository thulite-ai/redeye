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

/// Token tile size for 6x4 register-tiled `matmat` (24 ZMM accumulators).
const TOK_TILE6: usize = 6;

/// Token remainder tile size for 4x4 register-tiled `matmat` (16 ZMM accumulators).
const TOK_TILE4: usize = 4;

/// Weight-row tile size for bias-free `matvec` (8 ZMM accumulators).
const TILE8: usize = 8;

macro_rules! vnni_kernel {
    ($($item:tt)*) => {
        #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
        $($item)*
    };
}

vnni_kernel! {
    /// Exact horizontal reduction of `acc` minus cached `row_sum_128 = 128 * sum_k w[k]`.
    /// For any admitted `Q8Matrix` (`w` in `[-127, 127]`, `cols <= 65_536`),
    /// `|reduce_add(acc)| <= 65_536 * 255 * 127 = 2_122_383_360 < i32::MAX`
    /// and the exact difference lies in `[-1_057_030_144, +1_057_030_144]`.
    #[inline]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "exact i32 dot product over admitted Q8Matrix is strictly within [-2^30, 2^30]"
    )]
    fn reduce_sub_cached(acc: __m512i, row_sum_128: i32) -> i32 {
        let sum = _mm512_reduce_add_epi32(acc);
        i64::from(sum).wrapping_sub(i64::from(row_sum_128)) as i32
    }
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
    /// Bias-free 8-row `vpdpbusd` matrix-vector kernel using cached `row_sums_128`,
    /// cutting inner-loop `vpdpbusd` instructions in half vs recomputing `w128`.
    #[allow(
        clippy::too_many_lines,
        reason = "unrolled 8-row bias-free VNNI matvec keeping 8 ZMM accumulators live"
    )]
    pub(crate) fn matvec_vnni_with_sums(
        weights: &[i8],
        row_sums_128: &[i32],
        cols: usize,
        xq: &[i8],
        acc: &mut [i32],
    ) {
        if cols == 0 {
            acc.fill(0);
            return;
        }
        let b128 = bias128();
        let Some(tile8_len) = cols.checked_mul(TILE8) else {
            acc.fill(0);
            return;
        };
        let (tiles8, left_acc) = acc.as_chunks_mut::<TILE8>();
        let (sums8, left_sums) = row_sums_128.as_chunks::<TILE8>();
        let blocks8 = weights.chunks_exact(tile8_len);
        let rem_weights = blocks8.remainder();

        let (xc_full, x_rem) = xq.as_chunks::<CHUNK>();
        for ((out, block), s8) in tiles8.iter_mut().zip(blocks8).zip(sums8) {
            let mut rows = block.chunks_exact(cols);
            let (
                Some(r0),
                Some(r1),
                Some(r2),
                Some(r3),
                Some(r4),
                Some(r5),
                Some(r6),
                Some(r7),
            ) = (
                rows.next(),
                rows.next(),
                rows.next(),
                rows.next(),
                rows.next(),
                rows.next(),
                rows.next(),
                rows.next(),
            )
            else {
                continue;
            };
            let mut a0 = _mm512_setzero_si512();
            let mut a1 = _mm512_setzero_si512();
            let mut a2 = _mm512_setzero_si512();
            let mut a3 = _mm512_setzero_si512();
            let mut a4 = _mm512_setzero_si512();
            let mut a5 = _mm512_setzero_si512();
            let mut a6 = _mm512_setzero_si512();
            let mut a7 = _mm512_setzero_si512();

            let (rc0, wr0) = r0.as_chunks::<CHUNK>();
            let (rc1, wr1) = r1.as_chunks::<CHUNK>();
            let (rc2, wr2) = r2.as_chunks::<CHUNK>();
            let (rc3, wr3) = r3.as_chunks::<CHUNK>();
            let (rc4, wr4) = r4.as_chunks::<CHUNK>();
            let (rc5, wr5) = r5.as_chunks::<CHUNK>();
            let (rc6, wr6) = r6.as_chunks::<CHUNK>();
            let (rc7, wr7) = r7.as_chunks::<CHUNK>();

            for (idx, xc) in xc_full.iter().enumerate() {
                let (
                    Some(c0),
                    Some(c1),
                    Some(c2),
                    Some(c3),
                    Some(c4),
                    Some(c5),
                    Some(c6),
                    Some(c7),
                ) = (
                    rc0.get(idx),
                    rc1.get(idx),
                    rc2.get(idx),
                    rc3.get(idx),
                    rc4.get(idx),
                    rc5.get(idx),
                    rc6.get(idx),
                    rc7.get(idx),
                )
                else {
                    break;
                };
                let ux = _mm512_xor_si512(load64(xc), b128);
                a0 = _mm512_dpbusd_epi32(a0, ux, load64(c0));
                a1 = _mm512_dpbusd_epi32(a1, ux, load64(c1));
                a2 = _mm512_dpbusd_epi32(a2, ux, load64(c2));
                a3 = _mm512_dpbusd_epi32(a3, ux, load64(c3));
                a4 = _mm512_dpbusd_epi32(a4, ux, load64(c4));
                a5 = _mm512_dpbusd_epi32(a5, ux, load64(c5));
                a6 = _mm512_dpbusd_epi32(a6, ux, load64(c6));
                a7 = _mm512_dpbusd_epi32(a7, ux, load64(c7));
            }
            if !x_rem.is_empty() {
                let ux = _mm512_xor_si512(load(x_rem), b128);
                a0 = _mm512_dpbusd_epi32(a0, ux, load(wr0));
                a1 = _mm512_dpbusd_epi32(a1, ux, load(wr1));
                a2 = _mm512_dpbusd_epi32(a2, ux, load(wr2));
                a3 = _mm512_dpbusd_epi32(a3, ux, load(wr3));
                a4 = _mm512_dpbusd_epi32(a4, ux, load(wr4));
                a5 = _mm512_dpbusd_epi32(a5, ux, load(wr5));
                a6 = _mm512_dpbusd_epi32(a6, ux, load(wr6));
                a7 = _mm512_dpbusd_epi32(a7, ux, load(wr7));
            }
            *out = [
                reduce_sub_cached(a0, s8[0]),
                reduce_sub_cached(a1, s8[1]),
                reduce_sub_cached(a2, s8[2]),
                reduce_sub_cached(a3, s8[3]),
                reduce_sub_cached(a4, s8[4]),
                reduce_sub_cached(a5, s8[5]),
                reduce_sub_cached(a6, s8[6]),
                reduce_sub_cached(a7, s8[7]),
            ];
        }
        for ((slot, row), &sum128) in left_acc
            .iter_mut()
            .zip(rem_weights.chunks_exact(cols))
            .zip(left_sums)
        {
            let mut a0 = _mm512_setzero_si512();
            for (xc, wc) in xq.chunks(CHUNK).zip(row.chunks(CHUNK)) {
                let ux = _mm512_xor_si512(load(xc), b128);
                a0 = _mm512_dpbusd_epi32(a0, ux, load(wc));
            }
            *slot = reduce_sub_cached(a0, sum128);
        }
    }
}

vnni_kernel! {
    /// Multiply four weight rows against six input tokens (24 ZMM accumulators,
    /// zero spills in 32 ZMMs) using pre-cached `row_sums_128`.
    #[allow(
        clippy::too_many_lines,
        reason = "unrolled 6x4 VNNI microkernel keeping 24 ZMM accumulators live"
    )]
    fn matmat_tile6x4_cached(
        w_rows: [&[i8]; TILE],
        toks: [&[i8]; TOK_TILE6],
        sums: [i32; TILE],
        b128: __m512i,
        out_rows: [&mut [i32]; TOK_TILE6],
    ) {
        let [r0, r1, r2, r3] = w_rows;
        let [t0, t1, t2, t3, t4, t5] = toks;
        let [o0, o1, o2, o3, o4, o5] = out_rows;

        let mut acc0 = [_mm512_setzero_si512(); TILE];
        let mut acc1 = [_mm512_setzero_si512(); TILE];
        let mut acc2 = [_mm512_setzero_si512(); TILE];
        let mut acc3 = [_mm512_setzero_si512(); TILE];
        let mut acc4 = [_mm512_setzero_si512(); TILE];
        let mut acc5 = [_mm512_setzero_si512(); TILE];

        let (rc0, w_rem0) = r0.as_chunks::<CHUNK>();
        let (rc1, w_rem1) = r1.as_chunks::<CHUNK>();
        let (rc2, w_rem2) = r2.as_chunks::<CHUNK>();
        let (rc3, w_rem3) = r3.as_chunks::<CHUNK>();
        let (tc0, tok_rem0) = t0.as_chunks::<CHUNK>();
        let (tc1, tok_rem1) = t1.as_chunks::<CHUNK>();
        let (tc2, tok_rem2) = t2.as_chunks::<CHUNK>();
        let (tc3, tok_rem3) = t3.as_chunks::<CHUNK>();
        let (tc4, tok_rem4) = t4.as_chunks::<CHUNK>();
        let (tc5, tok_rem5) = t5.as_chunks::<CHUNK>();

        let n_full = rc0.len();
        for idx in 0..n_full {
            let (Some(c0), Some(c1), Some(c2), Some(c3)) =
                (rc0.get(idx), rc1.get(idx), rc2.get(idx), rc3.get(idx))
            else {
                break;
            };
            let (Some(k0), Some(k1), Some(k2), Some(k3), Some(k4), Some(k5)) = (
                tc0.get(idx),
                tc1.get(idx),
                tc2.get(idx),
                tc3.get(idx),
                tc4.get(idx),
                tc5.get(idx),
            ) else {
                break;
            };

            let w0 = load64(c0);
            let w1 = load64(c1);
            let w2 = load64(c2);
            let w3 = load64(c3);

            let u0 = _mm512_xor_si512(load64(k0), b128);
            acc0[0] = _mm512_dpbusd_epi32(acc0[0], u0, w0);
            acc0[1] = _mm512_dpbusd_epi32(acc0[1], u0, w1);
            acc0[2] = _mm512_dpbusd_epi32(acc0[2], u0, w2);
            acc0[3] = _mm512_dpbusd_epi32(acc0[3], u0, w3);

            let u1 = _mm512_xor_si512(load64(k1), b128);
            acc1[0] = _mm512_dpbusd_epi32(acc1[0], u1, w0);
            acc1[1] = _mm512_dpbusd_epi32(acc1[1], u1, w1);
            acc1[2] = _mm512_dpbusd_epi32(acc1[2], u1, w2);
            acc1[3] = _mm512_dpbusd_epi32(acc1[3], u1, w3);

            let u2 = _mm512_xor_si512(load64(k2), b128);
            acc2[0] = _mm512_dpbusd_epi32(acc2[0], u2, w0);
            acc2[1] = _mm512_dpbusd_epi32(acc2[1], u2, w1);
            acc2[2] = _mm512_dpbusd_epi32(acc2[2], u2, w2);
            acc2[3] = _mm512_dpbusd_epi32(acc2[3], u2, w3);

            let u3 = _mm512_xor_si512(load64(k3), b128);
            acc3[0] = _mm512_dpbusd_epi32(acc3[0], u3, w0);
            acc3[1] = _mm512_dpbusd_epi32(acc3[1], u3, w1);
            acc3[2] = _mm512_dpbusd_epi32(acc3[2], u3, w2);
            acc3[3] = _mm512_dpbusd_epi32(acc3[3], u3, w3);

            let u4 = _mm512_xor_si512(load64(k4), b128);
            acc4[0] = _mm512_dpbusd_epi32(acc4[0], u4, w0);
            acc4[1] = _mm512_dpbusd_epi32(acc4[1], u4, w1);
            acc4[2] = _mm512_dpbusd_epi32(acc4[2], u4, w2);
            acc4[3] = _mm512_dpbusd_epi32(acc4[3], u4, w3);

            let u5 = _mm512_xor_si512(load64(k5), b128);
            acc5[0] = _mm512_dpbusd_epi32(acc5[0], u5, w0);
            acc5[1] = _mm512_dpbusd_epi32(acc5[1], u5, w1);
            acc5[2] = _mm512_dpbusd_epi32(acc5[2], u5, w2);
            acc5[3] = _mm512_dpbusd_epi32(acc5[3], u5, w3);
        }

        if !w_rem0.is_empty() {
            let w0 = load(w_rem0);
            let w1 = load(w_rem1);
            let w2 = load(w_rem2);
            let w3 = load(w_rem3);
            for (tok_rem, acc) in [
                (tok_rem0, &mut acc0),
                (tok_rem1, &mut acc1),
                (tok_rem2, &mut acc2),
                (tok_rem3, &mut acc3),
                (tok_rem4, &mut acc4),
                (tok_rem5, &mut acc5),
            ] {
                let u = _mm512_xor_si512(load(tok_rem), b128);
                acc[0] = _mm512_dpbusd_epi32(acc[0], u, w0);
                acc[1] = _mm512_dpbusd_epi32(acc[1], u, w1);
                acc[2] = _mm512_dpbusd_epi32(acc[2], u, w2);
                acc[3] = _mm512_dpbusd_epi32(acc[3], u, w3);
            }
        }

        for (dst, acc) in [
            (o0, acc0),
            (o1, acc1),
            (o2, acc2),
            (o3, acc3),
            (o4, acc4),
            (o5, acc5),
        ] {
            if let Some(quad) = dst.first_chunk_mut::<TILE>() {
                *quad = [
                    reduce_sub_cached(acc[0], sums[0]),
                    reduce_sub_cached(acc[1], sums[1]),
                    reduce_sub_cached(acc[2], sums[2]),
                    reduce_sub_cached(acc[3], sums[3]),
                ];
            }
        }
    }
}

vnni_kernel! {
    /// Multiply four weight rows against four input tokens (16 ZMM accumulators)
    /// using pre-cached `row_sums_128`, eliminating `4x1` fallback passes on
    /// sequences where `seq % 6 >= 4` (e.g. 40, 160).
    #[allow(
        clippy::too_many_lines,
        reason = "unrolled 4x4 VNNI remainder microkernel keeping 16 ZMM accumulators live"
    )]
    fn matmat_tile4x4_cached(
        w_rows: [&[i8]; TILE],
        toks: [&[i8]; TOK_TILE4],
        sums: [i32; TILE],
        b128: __m512i,
        out_rows: [&mut [i32]; TOK_TILE4],
    ) {
        let [r0, r1, r2, r3] = w_rows;
        let [t0, t1, t2, t3] = toks;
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

            let w0 = load64(c0);
            let w1 = load64(c1);
            let w2 = load64(c2);
            let w3 = load64(c3);

            let u0 = _mm512_xor_si512(load64(k0), b128);
            acc0[0] = _mm512_dpbusd_epi32(acc0[0], u0, w0);
            acc0[1] = _mm512_dpbusd_epi32(acc0[1], u0, w1);
            acc0[2] = _mm512_dpbusd_epi32(acc0[2], u0, w2);
            acc0[3] = _mm512_dpbusd_epi32(acc0[3], u0, w3);

            let u1 = _mm512_xor_si512(load64(k1), b128);
            acc1[0] = _mm512_dpbusd_epi32(acc1[0], u1, w0);
            acc1[1] = _mm512_dpbusd_epi32(acc1[1], u1, w1);
            acc1[2] = _mm512_dpbusd_epi32(acc1[2], u1, w2);
            acc1[3] = _mm512_dpbusd_epi32(acc1[3], u1, w3);

            let u2 = _mm512_xor_si512(load64(k2), b128);
            acc2[0] = _mm512_dpbusd_epi32(acc2[0], u2, w0);
            acc2[1] = _mm512_dpbusd_epi32(acc2[1], u2, w1);
            acc2[2] = _mm512_dpbusd_epi32(acc2[2], u2, w2);
            acc2[3] = _mm512_dpbusd_epi32(acc2[3], u2, w3);

            let u3 = _mm512_xor_si512(load64(k3), b128);
            acc3[0] = _mm512_dpbusd_epi32(acc3[0], u3, w0);
            acc3[1] = _mm512_dpbusd_epi32(acc3[1], u3, w1);
            acc3[2] = _mm512_dpbusd_epi32(acc3[2], u3, w2);
            acc3[3] = _mm512_dpbusd_epi32(acc3[3], u3, w3);
        }

        if !w_rem0.is_empty() {
            let w0 = load(w_rem0);
            let w1 = load(w_rem1);
            let w2 = load(w_rem2);
            let w3 = load(w_rem3);
            for (tok_rem, acc) in [
                (tok_rem0, &mut acc0),
                (tok_rem1, &mut acc1),
                (tok_rem2, &mut acc2),
                (tok_rem3, &mut acc3),
            ] {
                let u = _mm512_xor_si512(load(tok_rem), b128);
                acc[0] = _mm512_dpbusd_epi32(acc[0], u, w0);
                acc[1] = _mm512_dpbusd_epi32(acc[1], u, w1);
                acc[2] = _mm512_dpbusd_epi32(acc[2], u, w2);
                acc[3] = _mm512_dpbusd_epi32(acc[3], u, w3);
            }
        }

        for (dst, acc) in [(o0, acc0), (o1, acc1), (o2, acc2), (o3, acc3)] {
            if let Some(quad) = dst.first_chunk_mut::<TILE>() {
                *quad = [
                    reduce_sub_cached(acc[0], sums[0]),
                    reduce_sub_cached(acc[1], sums[1]),
                    reduce_sub_cached(acc[2], sums[2]),
                    reduce_sub_cached(acc[3], sums[3]),
                ];
            }
        }
    }
}

vnni_kernel! {
    /// Multiply four weight rows against one input token using cached `row_sums_128`.
    fn matmat_tile4x1_cached(
        w_rows: [&[i8]; TILE],
        tok: &[i8],
        sums: [i32; TILE],
        b128: __m512i,
        out_row: &mut [i32],
    ) {
        let [r0, r1, r2, r3] = w_rows;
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
                reduce_sub_cached(a0, sums[0]),
                reduce_sub_cached(a1, sums[1]),
                reduce_sub_cached(a2, sums[2]),
                reduce_sub_cached(a3, sums[3]),
            ];
        }
    }
}

vnni_kernel! {
    /// 6x4 register-tiled `vpdpbusd` batched GEMM using cached `row_sums_128`
    /// (zero bias-precomputation scan over the weights).
    #[allow(
        clippy::too_many_lines,
        reason = "6x4 register-tiled VNNI batched GEMM with 4x1 and remainder-row tails"
    )]
    pub(crate) fn matmat_vnni_with_sums(
        weights: &[i8],
        row_sums_128: &[i32],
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
            matvec_vnni_with_sums(weights, row_sums_128, cols, xq, acc);
            return;
        }
        let b128 = bias128();
        let Some(tile_len) = cols.checked_mul(TILE) else {
            return;
        };
        let Some(tok_in_tile6) = cols.checked_mul(TOK_TILE6) else {
            return;
        };
        let Some(tok_out_tile6) = rows.checked_mul(TOK_TILE6) else {
            return;
        };
        let Some(tok_in_tile4) = cols.checked_mul(TOK_TILE4) else {
            return;
        };
        let Some(tok_out_tile4) = rows.checked_mul(TOK_TILE4) else {
            return;
        };
        let blocks = weights.chunks_exact(tile_len);
        let rem_rows = blocks.remainder();
        let (sum_tiles, rem_sums) = row_sums_128.as_chunks::<TILE>();
        let mut r_base = 0_usize;

        for (block, &sums) in blocks.zip(sum_tiles) {
            let mut four = block.chunks_exact(cols);
            let (Some(r0), Some(r1), Some(r2), Some(r3)) =
                (four.next(), four.next(), four.next(), four.next())
            else {
                continue;
            };
            let w_rows = [r0, r1, r2, r3];

            let mut x_tiles = xq.chunks_exact(tok_in_tile6);
            let mut y_tiles = acc.chunks_exact_mut(tok_out_tile6);
            for (x_six, y_six) in (&mut x_tiles).zip(&mut y_tiles) {
                let mut xt = x_six.chunks_exact(cols);
                let mut yt = y_six.chunks_exact_mut(rows);
                let (Some(t0), Some(t1), Some(t2), Some(t3), Some(t4), Some(t5)) = (
                    xt.next(),
                    xt.next(),
                    xt.next(),
                    xt.next(),
                    xt.next(),
                    xt.next(),
                ) else {
                    continue;
                };
                let (Some(y0), Some(y1), Some(y2), Some(y3), Some(y4), Some(y5)) = (
                    yt.next(),
                    yt.next(),
                    yt.next(),
                    yt.next(),
                    yt.next(),
                    yt.next(),
                ) else {
                    continue;
                };
                let (Some(o0), Some(o1), Some(o2), Some(o3), Some(o4), Some(o5)) = (
                    y0.get_mut(r_base..),
                    y1.get_mut(r_base..),
                    y2.get_mut(r_base..),
                    y3.get_mut(r_base..),
                    y4.get_mut(r_base..),
                    y5.get_mut(r_base..),
                ) else {
                    continue;
                };
                matmat_tile6x4_cached(
                    w_rows,
                    [t0, t1, t2, t3, t4, t5],
                    sums,
                    b128,
                    [o0, o1, o2, o3, o4, o5],
                );
            }

            let mut x_tiles4 = x_tiles.remainder().chunks_exact(tok_in_tile4);
            let mut y_tiles4 = y_tiles.into_remainder().chunks_exact_mut(tok_out_tile4);
            for (x_quad, y_quad) in (&mut x_tiles4).zip(&mut y_tiles4) {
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
                matmat_tile4x4_cached(w_rows, [t0, t1, t2, t3], sums, b128, [o0, o1, o2, o3]);
            }

            for (tok, y_row) in x_tiles4
                .remainder()
                .chunks_exact(cols)
                .zip(y_tiles4.into_remainder().chunks_exact_mut(rows))
            {
                if let Some(dst) = y_row.get_mut(r_base..) {
                    matmat_tile4x1_cached(w_rows, tok, sums, b128, dst);
                }
            }
            r_base = r_base.saturating_add(TILE);
        }

        for (row, &sum128) in rem_rows.chunks_exact(cols).zip(rem_sums) {
            for (tok, y_row) in xq.chunks_exact(cols).zip(acc.chunks_exact_mut(rows)) {
                let mut a0 = _mm512_setzero_si512();
                for (xc, wc) in tok.chunks(CHUNK).zip(row.chunks(CHUNK)) {
                    a0 = _mm512_dpbusd_epi32(a0, _mm512_xor_si512(load(xc), b128), load(wc));
                }
                if let Some(slot) = y_row.get_mut(r_base) {
                    *slot = reduce_sub_cached(a0, sum128);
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
        if Some(m.weights().len()) != m.rows().checked_mul(m.cols())
            || m.row_sums_128().len() != m.rows()
        {
            return Err(EncoderError::Shape);
        }
        // SAFETY: admitted; all shapes, row_sums_128 length, and bounds checked above.
        unsafe { matvec_vnni_with_sums(m.weights(), m.row_sums_128(), m.cols(), xq, acc) };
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
        if Some(m.weights().len()) != rows.checked_mul(cols) || m.row_sums_128().len() != rows {
            return Err(EncoderError::Shape);
        }
        // SAFETY: admitted; all shapes, row_sums_128 length, multiplication bounds, and Q8_COLS_MAX checked above.
        unsafe {
            matmat_vnni_with_sums(m.weights(), m.row_sums_128(), rows, cols, xq, seq, acc);
        }
        Ok(())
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
        let cols = m.cols();
        let row_end = row_start
            .checked_add(row_count)
            .ok_or(EncoderError::Bound)?;
        if row_end > m.rows() {
            return Err(EncoderError::Shape);
        }
        let expected_x = seq.checked_mul(cols).ok_or(EncoderError::Bound)?;
        let expected_y = seq.checked_mul(row_count).ok_or(EncoderError::Bound)?;
        if xq.len() != expected_x || acc.len() != expected_y {
            return Err(EncoderError::Shape);
        }
        if cols > Q8_COLS_MAX {
            return Err(EncoderError::Bound);
        }
        if seq == 0 || row_count == 0 {
            return Ok(());
        }
        let w_start = row_start.checked_mul(cols).ok_or(EncoderError::Bound)?;
        let w_end = row_end.checked_mul(cols).ok_or(EncoderError::Bound)?;
        let sub_w = m.weights().get(w_start..w_end).ok_or(EncoderError::Shape)?;
        let sub_sums = m
            .row_sums_128()
            .get(row_start..row_end)
            .ok_or(EncoderError::Shape)?;
        // SAFETY: admitted; row range, sub-slice lengths, multiplication bounds, and Q8_COLS_MAX checked above.
        unsafe {
            matmat_vnni_with_sums(sub_w, sub_sums, row_count, cols, xq, seq, acc);
        }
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
