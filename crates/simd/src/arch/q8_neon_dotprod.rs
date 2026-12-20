//! [`NeonDotProdQ8`]: the arm64 NEON + `FEAT_DotProd` (`sdot` / `vdotq_s32`)
//! backend of the encoder's Q8 integer seam (`q8-i32-sequential-v1`), plus
//! 6x4 register-tiled batched `q8_matmat_i32` (24 V-register accumulators,
//! zero spills in 32 V-registers).
//!
//! Compiled strictly under `all(target_arch = "aarch64", target_feature = "neon",
//! target_feature = "dotprod")` — the built-in baseline of every Apple Silicon
//! target (`aarch64-apple-darwin`, M1–M6) and ARMv8.2+ servers compiled with
//! `+dotprod`.
//!
//! # Exact 0-ULP proof vs [`redeye_model::quant_i8::ScalarQ8`]
//!
//! Each `sdot_i8(acc, x, w)` computes 16 exact signed `i8 * i8` products and
//! adds every 4 adjacent products into its 4 `i32` lanes. Over at most
//! `Q8_COLS_MAX = 65_536` columns, every lane sum and the horizontal sum via
//! `vaddvq_s32` stay strictly within `+/- 2^30 < i32::MAX`, so integer
//! addition is exact, associative, and commutative, returning bit-for-bit the
//! exact `i32` sum of [`redeye_model::quant_i8::q8_dot_i32`]. Attention
//! delegates to [`super::q8_neon`] (unfused binary32 multiply-then-add) and
//! every floating-point entry enforces FPCR via [`dispatch::fpcr_admits`].

#![allow(
    clippy::chunks_exact_to_as_chunks,
    reason = "chunks_exact(16) explicitly splits whole vector loads from the scalar remainder"
)]

use core::arch::aarch64::{int8x16_t, int32x4_t, vaddvq_s32, vdupq_n_s32, vld1q_s8};

use redeye_model::encoder::EncoderError;
use redeye_model::quant_i8::{
    Q8_COLS_MAX, Q8Kernels, Q8Matrix, check_attn_scores, check_attn_weighted_sum,
};

use super::dispatch;
use super::q8_neon::{self, CHUNK, TILE};

/// Token tile size for 6x4 register-tiled `sdot` batched GEMM (24 V-register accumulators).
const TOK_TILE6: usize = 6;

/// Token remainder tile size for 4x4 register-tiled `sdot` batched GEMM (16 V-register accumulators).
const TOK_TILE4: usize = 4;

/// Weight-row tile size for 8-row `sdot` matrix-vector products.
const TILE8: usize = 8;

macro_rules! dotprod_kernel {
    ($($item:tt)*) => {
        #[target_feature(enable = "neon,dotprod")]
        $($item)*
    };
}

dotprod_kernel! {
    /// Exact signed `i8 * i8 -> i32` 4-lane dot-product accumulate (`sdot`).
    /// Emitted via `asm!` so `redeye-simd` retains its `1.96.0` MSRV while
    /// executing the single-instruction ARMv8.2 `FEAT_DotProd` `sdot`.
    #[inline]
    fn sdot_i8(mut acc: int32x4_t, x: int8x16_t, w: int8x16_t) -> int32x4_t {
        // SAFETY: this module is compiled only when `target_feature = "neon"`
        // and `target_feature = "dotprod"` are enabled on the target; `sdot`
        // operates purely on SIMD vector registers with no memory access or flag side effects.
        unsafe {
            core::arch::asm!(
                "sdot {acc:v}.4s, {x:v}.16b, {w:v}.16b",
                acc = inout(vreg) acc,
                x = in(vreg) x,
                w = in(vreg) w,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        acc
    }
}

dotprod_kernel! {
    /// Load 16 `i8` bytes from a `chunks_exact(16)` slice.
    ///
    /// # Safety
    ///
    /// Caller guarantees `c.len() == CHUNK` (16).
    #[inline]
    unsafe fn load(c: &[i8]) -> int8x16_t {
        debug_assert_eq!(c.len(), CHUNK);
        // SAFETY: `c` is exactly 16 bytes; `vld1q_s8` reads those 16 bytes at any alignment.
        unsafe { vld1q_s8(c.as_ptr()) }
    }
}

fn tail(a: &[i8], b: &[i8]) -> i32 {
    let mut sum = 0_i32;
    for (&x, &y) in a.iter().zip(b) {
        sum = sum.wrapping_add(i32::from(x).wrapping_mul(i32::from(y)));
    }
    sum
}

dotprod_kernel! {
    /// Exact signed `i32` dot product via `vdotq_s32` (`sdot`).
    pub(crate) fn dot(a: &[i8], b: &[i8]) -> i32 {
        debug_assert_eq!(a.len(), b.len());
        let ca = a.chunks_exact(CHUNK);
        let cb = b.chunks_exact(CHUNK);
        let rest = tail(ca.remainder(), cb.remainder());
        let mut acc = vdupq_n_s32(0);
        for (x, w) in ca.zip(cb) {
            // SAFETY: `chunks_exact(CHUNK)` yields 16-byte slices.
            let (x, w) = unsafe { (load(x), load(w)) };
            acc = sdot_i8(acc, x, w);
        }
        vaddvq_s32(acc).wrapping_add(rest)
    }
}

dotprod_kernel! {
    /// Four weight rows against one quantized token via `vdotq_s32`.
    fn dot4(xq: &[i8], rows: [&[i8]; TILE]) -> [i32; TILE] {
        let xs = xq.chunks_exact(CHUNK);
        let [w0, w1, w2, w3] = rows.map(|r| r.chunks_exact(CHUNK));
        let x_rest = xs.remainder();
        let rest = [
            tail(x_rest, w0.remainder()),
            tail(x_rest, w1.remainder()),
            tail(x_rest, w2.remainder()),
            tail(x_rest, w3.remainder()),
        ];
        let mut a0 = vdupq_n_s32(0);
        let mut a1 = vdupq_n_s32(0);
        let mut a2 = vdupq_n_s32(0);
        let mut a3 = vdupq_n_s32(0);
        for (xc, (((c0, c1), c2), c3)) in xs.zip(w0.zip(w1).zip(w2).zip(w3)) {
            // SAFETY: `chunks_exact(CHUNK)` yields 16-byte slices.
            let (x, v0, v1, v2, v3) = unsafe { (load(xc), load(c0), load(c1), load(c2), load(c3)) };
            a0 = sdot_i8(a0, x, v0);
            a1 = sdot_i8(a1, x, v1);
            a2 = sdot_i8(a2, x, v2);
            a3 = sdot_i8(a3, x, v3);
        }
        [
            vaddvq_s32(a0).wrapping_add(rest[0]),
            vaddvq_s32(a1).wrapping_add(rest[1]),
            vaddvq_s32(a2).wrapping_add(rest[2]),
            vaddvq_s32(a3).wrapping_add(rest[3]),
        ]
    }
}

dotprod_kernel! {
    /// Eight weight rows against one quantized token via `vdotq_s32`.
    #[allow(
        clippy::too_many_lines,
        reason = "unrolled 8-row SDOT matvec keeping 8 V-register accumulators live"
    )]
    pub(crate) fn matvec(weights: &[i8], cols: usize, xq: &[i8], acc: &mut [i32]) {
        let Some(tile8_len) = cols.checked_mul(TILE8).filter(|n| *n > 0) else {
            acc.fill(0);
            return;
        };
        let (tiles8, left_acc) = acc.as_chunks_mut::<TILE8>();
        let blocks8 = weights.chunks_exact(tile8_len);
        let rem_weights = blocks8.remainder();

        for (out, block) in tiles8.iter_mut().zip(blocks8) {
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
            let xs = xq.chunks_exact(CHUNK);
            let wc0 = r0.chunks_exact(CHUNK);
            let wc1 = r1.chunks_exact(CHUNK);
            let wc2 = r2.chunks_exact(CHUNK);
            let wc3 = r3.chunks_exact(CHUNK);
            let wc4 = r4.chunks_exact(CHUNK);
            let wc5 = r5.chunks_exact(CHUNK);
            let wc6 = r6.chunks_exact(CHUNK);
            let wc7 = r7.chunks_exact(CHUNK);
            let xr = xs.remainder();
            let rest = [
                tail(xr, wc0.remainder()),
                tail(xr, wc1.remainder()),
                tail(xr, wc2.remainder()),
                tail(xr, wc3.remainder()),
                tail(xr, wc4.remainder()),
                tail(xr, wc5.remainder()),
                tail(xr, wc6.remainder()),
                tail(xr, wc7.remainder()),
            ];
            let mut a0 = vdupq_n_s32(0);
            let mut a1 = vdupq_n_s32(0);
            let mut a2 = vdupq_n_s32(0);
            let mut a3 = vdupq_n_s32(0);
            let mut a4 = vdupq_n_s32(0);
            let mut a5 = vdupq_n_s32(0);
            let mut a6 = vdupq_n_s32(0);
            let mut a7 = vdupq_n_s32(0);
            let lo_w = wc0.zip(wc1).zip(wc2).zip(wc3);
            let hi_w = wc4.zip(wc5).zip(wc6).zip(wc7);
            for (xc, ((((c0, c1), c2), c3), (((c4, c5), c6), c7))) in xs.zip(lo_w.zip(hi_w)) {
                // SAFETY: `chunks_exact(CHUNK)` yields 16-byte slices.
                let x = unsafe { load(xc) };
                // SAFETY: `chunks_exact(CHUNK)` yields 16-byte slices.
                let (v0, v1, v2, v3) = unsafe { (load(c0), load(c1), load(c2), load(c3)) };
                a0 = sdot_i8(a0, x, v0);
                a1 = sdot_i8(a1, x, v1);
                a2 = sdot_i8(a2, x, v2);
                a3 = sdot_i8(a3, x, v3);
                // SAFETY: `chunks_exact(CHUNK)` yields 16-byte slices.
                let (v4, v5, v6, v7) = unsafe { (load(c4), load(c5), load(c6), load(c7)) };
                a4 = sdot_i8(a4, x, v4);
                a5 = sdot_i8(a5, x, v5);
                a6 = sdot_i8(a6, x, v6);
                a7 = sdot_i8(a7, x, v7);
            }
            *out = [
                vaddvq_s32(a0).wrapping_add(rest[0]),
                vaddvq_s32(a1).wrapping_add(rest[1]),
                vaddvq_s32(a2).wrapping_add(rest[2]),
                vaddvq_s32(a3).wrapping_add(rest[3]),
                vaddvq_s32(a4).wrapping_add(rest[4]),
                vaddvq_s32(a5).wrapping_add(rest[5]),
                vaddvq_s32(a6).wrapping_add(rest[6]),
                vaddvq_s32(a7).wrapping_add(rest[7]),
            ];
        }
        for (slot, row) in left_acc.iter_mut().zip(rem_weights.chunks_exact(cols)) {
            *slot = dot(xq, row);
        }
    }
}

dotprod_kernel! {
    /// Multiply four weight rows against six input tokens (24 V-register
    /// accumulators, zero spills in 32 V-registers) via `vdotq_s32` (`sdot`).
    #[allow(
        clippy::too_many_lines,
        reason = "unrolled 6x4 SDOT microkernel keeping 24 V-register accumulators live"
    )]
    fn matmat_tile6x4(
        w_rows: [&[i8]; TILE],
        toks: [&[i8]; TOK_TILE6],
        out_rows: [&mut [i32]; TOK_TILE6],
    ) {
        let [r0, r1, r2, r3] = w_rows;
        let [t0, t1, t2, t3, t4, t5] = toks;
        let [o0, o1, o2, o3, o4, o5] = out_rows;

        let wc0 = r0.chunks_exact(CHUNK);
        let wc1 = r1.chunks_exact(CHUNK);
        let wc2 = r2.chunks_exact(CHUNK);
        let wc3 = r3.chunks_exact(CHUNK);
        let tc0 = t0.chunks_exact(CHUNK);
        let tc1 = t1.chunks_exact(CHUNK);
        let tc2 = t2.chunks_exact(CHUNK);
        let tc3 = t3.chunks_exact(CHUNK);
        let tc4 = t4.chunks_exact(CHUNK);
        let tc5 = t5.chunks_exact(CHUNK);

        let wr = [
            wc0.remainder(),
            wc1.remainder(),
            wc2.remainder(),
            wc3.remainder(),
        ];
        let tr = [
            tc0.remainder(),
            tc1.remainder(),
            tc2.remainder(),
            tc3.remainder(),
            tc4.remainder(),
            tc5.remainder(),
        ];

        let mut a0 = [vdupq_n_s32(0); TILE];
        let mut a1 = [vdupq_n_s32(0); TILE];
        let mut a2 = [vdupq_n_s32(0); TILE];
        let mut a3 = [vdupq_n_s32(0); TILE];
        let mut a4 = [vdupq_n_s32(0); TILE];
        let mut a5 = [vdupq_n_s32(0); TILE];

        let w_iter = wc0.zip(wc1).zip(wc2).zip(wc3);
        let t_lo = tc0.zip(tc1).zip(tc2);
        let t_hi = tc3.zip(tc4).zip(tc5);
        for ((((c0, c1), c2), c3), (((k0, k1), k2), ((k3, k4), k5))) in
            w_iter.zip(t_lo.zip(t_hi))
        {
            // SAFETY: every iterator is `chunks_exact(CHUNK)` (16 bytes).
            let (w0, w1, w2, w3) = unsafe { (load(c0), load(c1), load(c2), load(c3)) };

            // SAFETY: `k0..k5` are 16-byte chunks.
            let x0 = unsafe { load(k0) };
            a0[0] = sdot_i8(a0[0], x0, w0);
            a0[1] = sdot_i8(a0[1], x0, w1);
            a0[2] = sdot_i8(a0[2], x0, w2);
            a0[3] = sdot_i8(a0[3], x0, w3);

            // SAFETY: `k1` is a 16-byte chunk.
            let x1 = unsafe { load(k1) };
            a1[0] = sdot_i8(a1[0], x1, w0);
            a1[1] = sdot_i8(a1[1], x1, w1);
            a1[2] = sdot_i8(a1[2], x1, w2);
            a1[3] = sdot_i8(a1[3], x1, w3);

            // SAFETY: `k2` is a 16-byte chunk.
            let x2 = unsafe { load(k2) };
            a2[0] = sdot_i8(a2[0], x2, w0);
            a2[1] = sdot_i8(a2[1], x2, w1);
            a2[2] = sdot_i8(a2[2], x2, w2);
            a2[3] = sdot_i8(a2[3], x2, w3);

            // SAFETY: `k3` is a 16-byte chunk.
            let x3 = unsafe { load(k3) };
            a3[0] = sdot_i8(a3[0], x3, w0);
            a3[1] = sdot_i8(a3[1], x3, w1);
            a3[2] = sdot_i8(a3[2], x3, w2);
            a3[3] = sdot_i8(a3[3], x3, w3);

            // SAFETY: `k4` is a 16-byte chunk.
            let x4 = unsafe { load(k4) };
            a4[0] = sdot_i8(a4[0], x4, w0);
            a4[1] = sdot_i8(a4[1], x4, w1);
            a4[2] = sdot_i8(a4[2], x4, w2);
            a4[3] = sdot_i8(a4[3], x4, w3);

            // SAFETY: `k5` is a 16-byte chunk.
            let x5 = unsafe { load(k5) };
            a5[0] = sdot_i8(a5[0], x5, w0);
            a5[1] = sdot_i8(a5[1], x5, w1);
            a5[2] = sdot_i8(a5[2], x5, w2);
            a5[3] = sdot_i8(a5[3], x5, w3);
        }

        for ((dst, acc), xt) in [
            (o0, a0),
            (o1, a1),
            (o2, a2),
            (o3, a3),
            (o4, a4),
            (o5, a5),
        ]
        .into_iter()
        .zip(tr)
        {
            if let Some(quad) = dst.first_chunk_mut::<TILE>() {
                *quad = [
                    vaddvq_s32(acc[0]).wrapping_add(tail(xt, wr[0])),
                    vaddvq_s32(acc[1]).wrapping_add(tail(xt, wr[1])),
                    vaddvq_s32(acc[2]).wrapping_add(tail(xt, wr[2])),
                    vaddvq_s32(acc[3]).wrapping_add(tail(xt, wr[3])),
                ];
            }
        }
    }
}

dotprod_kernel! {
    /// Multiply four weight rows against four input tokens (16 V-register
    /// accumulators) via `sdot`, eliminating `dot4` fallback passes when
    /// `seq % 6 >= 4`.
    #[allow(
        clippy::too_many_lines,
        reason = "unrolled 4x4 SDOT remainder microkernel keeping 16 V-register accumulators live"
    )]
    fn matmat_tile4x4(
        w_rows: [&[i8]; TILE],
        toks: [&[i8]; TOK_TILE4],
        out_rows: [&mut [i32]; TOK_TILE4],
    ) {
        let [r0, r1, r2, r3] = w_rows;
        let [t0, t1, t2, t3] = toks;
        let [o0, o1, o2, o3] = out_rows;

        let wc0 = r0.chunks_exact(CHUNK);
        let wc1 = r1.chunks_exact(CHUNK);
        let wc2 = r2.chunks_exact(CHUNK);
        let wc3 = r3.chunks_exact(CHUNK);
        let tc0 = t0.chunks_exact(CHUNK);
        let tc1 = t1.chunks_exact(CHUNK);
        let tc2 = t2.chunks_exact(CHUNK);
        let tc3 = t3.chunks_exact(CHUNK);

        let wr = [
            wc0.remainder(),
            wc1.remainder(),
            wc2.remainder(),
            wc3.remainder(),
        ];
        let tr = [
            tc0.remainder(),
            tc1.remainder(),
            tc2.remainder(),
            tc3.remainder(),
        ];

        let mut a0 = [vdupq_n_s32(0); TILE];
        let mut a1 = [vdupq_n_s32(0); TILE];
        let mut a2 = [vdupq_n_s32(0); TILE];
        let mut a3 = [vdupq_n_s32(0); TILE];

        let w_iter = wc0.zip(wc1).zip(wc2).zip(wc3);
        let t_iter = tc0.zip(tc1).zip(tc2).zip(tc3);
        for ((((c0, c1), c2), c3), (((k0, k1), k2), k3)) in w_iter.zip(t_iter) {
            // SAFETY: every iterator is `chunks_exact(CHUNK)` (16 bytes).
            let (w0, w1, w2, w3) = unsafe { (load(c0), load(c1), load(c2), load(c3)) };

            // SAFETY: `k0..k3` are 16-byte chunks.
            let x0 = unsafe { load(k0) };
            a0[0] = sdot_i8(a0[0], x0, w0);
            a0[1] = sdot_i8(a0[1], x0, w1);
            a0[2] = sdot_i8(a0[2], x0, w2);
            a0[3] = sdot_i8(a0[3], x0, w3);

            // SAFETY: `k1` is a 16-byte chunk.
            let x1 = unsafe { load(k1) };
            a1[0] = sdot_i8(a1[0], x1, w0);
            a1[1] = sdot_i8(a1[1], x1, w1);
            a1[2] = sdot_i8(a1[2], x1, w2);
            a1[3] = sdot_i8(a1[3], x1, w3);

            // SAFETY: `k2` is a 16-byte chunk.
            let x2 = unsafe { load(k2) };
            a2[0] = sdot_i8(a2[0], x2, w0);
            a2[1] = sdot_i8(a2[1], x2, w1);
            a2[2] = sdot_i8(a2[2], x2, w2);
            a2[3] = sdot_i8(a2[3], x2, w3);

            // SAFETY: `k3` is a 16-byte chunk.
            let x3 = unsafe { load(k3) };
            a3[0] = sdot_i8(a3[0], x3, w0);
            a3[1] = sdot_i8(a3[1], x3, w1);
            a3[2] = sdot_i8(a3[2], x3, w2);
            a3[3] = sdot_i8(a3[3], x3, w3);
        }

        for ((dst, acc), xt) in [(o0, a0), (o1, a1), (o2, a2), (o3, a3)]
            .into_iter()
            .zip(tr)
        {
            if let Some(quad) = dst.first_chunk_mut::<TILE>() {
                *quad = [
                    vaddvq_s32(acc[0]).wrapping_add(tail(xt, wr[0])),
                    vaddvq_s32(acc[1]).wrapping_add(tail(xt, wr[1])),
                    vaddvq_s32(acc[2]).wrapping_add(tail(xt, wr[2])),
                    vaddvq_s32(acc[3]).wrapping_add(tail(xt, wr[3])),
                ];
            }
        }
    }
}

dotprod_kernel! {
    /// 6x4 register-tiled `sdot` batched GEMM streaming each 4-row weight tile
    /// once across all `seq` tokens in groups of six.
    #[allow(
        clippy::too_many_lines,
        reason = "6x4 register-tiled SDOT batched GEMM with 4x1 and remainder-row tails"
    )]
    pub(crate) fn matmat(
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
            matvec(weights, cols, xq, acc);
            return;
        }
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
        let mut r_base = 0_usize;

        for block in blocks {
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
                matmat_tile6x4(w_rows, [t0, t1, t2, t3, t4, t5], [o0, o1, o2, o3, o4, o5]);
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
                matmat_tile4x4(w_rows, [t0, t1, t2, t3], [o0, o1, o2, o3]);
            }

            for (tok, y_row) in x_tiles4
                .remainder()
                .chunks_exact(cols)
                .zip(y_tiles4.into_remainder().chunks_exact_mut(rows))
            {
                if let Some(quad) = y_row
                    .get_mut(r_base..)
                    .and_then(<[i32]>::first_chunk_mut::<TILE>)
                {
                    *quad = dot4(tok, w_rows);
                }
            }
            r_base = r_base.saturating_add(TILE);
        }

        for row in rem_rows.chunks_exact(cols) {
            for (tok, y_row) in xq.chunks_exact(cols).zip(acc.chunks_exact_mut(rows)) {
                if let Some(slot) = y_row.get_mut(r_base) {
                    *slot = dot(tok, row);
                }
            }
            r_base = r_base.saturating_add(1);
        }
    }
}

/// The arm64 NEON + `FEAT_DotProd` (`sdot`) Q8 backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NeonDotProdQ8(());

impl NeonDotProdQ8 {
    /// Construct the NEON `dotprod` backend (compiled only when the target
    /// baseline enables both `neon` and `dotprod`).
    #[must_use]
    pub const fn new() -> NeonDotProdQ8 {
        NeonDotProdQ8(())
    }
}

impl Q8Kernels for NeonDotProdQ8 {
    fn name(&self) -> &'static str {
        "neondot-q8"
    }

    fn enter(&self) -> Result<(), EncoderError> {
        dispatch::fpcr_admits(dispatch::read_fpcr()).map_err(EncoderError::Kernel)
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
        // SAFETY: `neon` and `dotprod` are enabled by the target; lengths checked equal and <= Q8_COLS_MAX.
        Ok(unsafe { dot(a, b) })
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
        // SAFETY: `neon` and `dotprod` are enabled by the target; all shapes and bounds checked.
        unsafe { matvec(m.weights(), m.cols(), xq, acc) };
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
        // SAFETY: `neon` and `dotprod` are enabled by the target; all shapes and bounds checked.
        unsafe { matmat(m.weights(), rows, cols, xq, seq, acc) };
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
        // SAFETY: `neon` and `dotprod` are enabled by the target; row range and all bounds checked.
        unsafe { matmat(sub_w, row_count, cols, xq, seq, acc) };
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
        // SAFETY: NEON baseline, FPCR checked, shapes checked.
        unsafe { q8_neon::attn_scores(q, keys_t, stride, first, scale, out) }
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
        // SAFETY: NEON baseline, FPCR checked, shapes checked.
        unsafe { q8_neon::attn_weighted_sum(weights, values, stride, first, out) }
    }
}
