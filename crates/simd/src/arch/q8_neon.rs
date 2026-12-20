//! [`NeonQ8`]: the arm64 NEON backend of the encoder's Q8 integer seam
//! ([`redeye_model::quant_i8::Q8Kernels`]), profile `q8-i32-sequential-v1`,
//! for Apple silicon and ARMv8-A servers.
//!
//! # Baseline NEON, from the target itself
//!
//! This module is compiled only under `all(target_arch = "aarch64",
//! target_feature = "neon")`: a target whose every function already
//! assumes the NEON (Advanced SIMD) unit, because its hard-float ABI passes
//! floating-point values in its registers (`aarch64-unknown-uefi`,
//! `aarch64-unknown-linux-gnu`, `aarch64-apple-darwin`). So no runtime
//! feature check is needed or made, and no function here enables a further
//! feature. The kernels' intrinsics are baseline arm64 NEON integer
//! instructions only (`ld1`, `smull`, `smull2`, `sadalp`, `addv`): no `sdot`
//! intrinsic (the optional `dotprod`), no `i8mm` and no floating point (the
//! attention kernels' binary32 multiplies and adds are below). On a target
//! whose baseline itself includes `dotprod` (`aarch64-apple-darwin`), LLVM
//! may vectorize the safe scalar tail loop with `sdot`: still exact integer
//! arithmetic (four exact `i8` products into an `i32` lane), and an
//! instruction that target guarantees. The soft-float target
//! (`aarch64-unknown-none-softfloat`) builds without this module.
//!
//! # No byte past a slice is read
//!
//! NEON has no masked load, so a load never covers a partial chunk. Each
//! operand is split by `chunks_exact(16)`: every full 16-byte chunk is one
//! `vld1q_s8`, and the 0 to 15 bytes left are summed by a safe scalar loop
//! over the slices themselves.
//!
//! # Why the sums are the scalar's, bit for bit
//!
//! For each chunk, `smull` multiplies the low eight `i8` pairs into eight
//! exact `i16` and `smull2` the high eight (every product of two `i8` is in
//! `[-16_256, 16_384]`, inside `i16`); `sadalp` adds adjacent `i16` pairs
//! into four `i32` lanes and accumulates; `addv` adds the four lanes at the
//! end, and the scalar tail's sum is added. Every partial sum is a sum of
//! some of at most `Q8_COLS_MAX` (65,536) products, so its magnitude is at
//! most `2^30 < i32::MAX`: no addition overflows, and integer addition
//! without overflow is associative and commutative, so the total is exactly
//! the integer [`redeye_model::quant_i8::q8_dot_i32`] returns. The
//! binary32 tail that follows is the safe crate's own (`q8_linear_with`).
//!
//! # The floating-point environment
//!
//! The integer kernels do not depend on FPCR, but the binary32 tail and
//! the encoder around them do: [`NeonQ8::enter`] checks FPCR at every entry
//! ([`dispatch::fpcr_admits`]: every bit zero), as the x86 backends check
//! MXCSR.
//!
//! # Attention
//!
//! [`NeonQ8`] also gives the encoder's two binary32 attention products,
//! four independent outputs per Q register: four adjacent keys of a score
//! (`Q·K^T`, one coordinate row of the transposed keys, the query's
//! coordinate broadcast), four adjacent coordinates of a weighted sum
//! (`P·V`, one value's row, its weight broadcast). Each lane runs exactly
//! the scalar reference's sequence for its own output
//! ([`redeye_model::quant_i8::attn_scores`],
//! [`redeye_model::quant_i8::attn_weighted_sum`]): from +0, ascending,
//! one `fmul` (`vmulq_f32`) rounded then one `fadd` (`vaddq_f32`) rounded,
//! never a fused `fmla`, and a score's final `fmul` by the scale. No lane
//! is summed with another, so every output's bits are the scalar's under
//! FPCR's profile value (every bit zero: round to nearest even, no flush to
//! zero, no default NaN), which [`NeonQ8::enter`] checks at every attention
//! call before its shapes. Eight registers of keys (32) or of
//! coordinates (32) are carried at once, independent accumulators that
//! change no output's order. Every load is one whole four-value array; the
//! 1 to 3 keys or coordinates past the last whole register are the scalar
//! reference itself, so no load reads past a slice.

#![allow(
    clippy::chunks_exact_to_as_chunks,
    reason = "chunks_exact(16) explicitly splits whole vector loads from the scalar remainder"
)]

use core::arch::aarch64::{
    float32x4_t, int8x16_t, int32x4_t, vaddq_f32, vaddvq_s32, vdupq_n_f32, vdupq_n_s32,
    vget_low_s8, vld1q_f32, vld1q_s8, vmull_high_s8, vmull_s8, vmulq_f32, vpadalq_s16, vst1q_f32,
};

use redeye_model::encoder::EncoderError;
use redeye_model::quant_i8::{
    self, Q8_COLS_MAX, Q8Kernels, Q8Matrix, check_attn_scores, check_attn_weighted_sum,
};

use super::dispatch;

/// The bytes one load reads: a Q register.
pub(crate) const CHUNK: usize = 16;

/// Rows of the weight matrix multiplied against one pass over `xq`.
pub(crate) const TILE: usize = 4;

/// Token tile size for 4x4 register-tiled `matmat` (16 V-register accumulators).
const TOK_TILE: usize = 4;

/// The one feature every kernel is compiled with: NEON, which the target
/// itself enables (the module's documentation); nothing beyond it.
macro_rules! kernel {
    ($($item:tt)*) => {
        #[target_feature(enable = "neon")]
        $($item)*
    };
}

kernel! {
    /// The 16 bytes of `c`, by one load.
    ///
    /// # Safety
    ///
    /// `c` is [`CHUNK`] bytes long: every caller passes a chunk of
    /// `chunks_exact(CHUNK)`.
    unsafe fn load(c: &[i8]) -> int8x16_t {
        debug_assert_eq!(c.len(), CHUNK);
        // SAFETY: the caller guarantees `c` is CHUNK (16) bytes; `vld1q_s8`
        // reads exactly those 16 bytes from `c.as_ptr()`, at any alignment.
        unsafe { vld1q_s8(c.as_ptr()) }
    }
}

kernel! {
    /// `acc` plus the 16 products of one chunk: eight exact `i16` products of
    /// each half (`smull`, `smull2`), each adjacent pair added into an `i32`
    /// lane (`sadalp`).
    #[inline]
    fn chunk(acc: int32x4_t, x: int8x16_t, w: int8x16_t) -> int32x4_t {
        let lo = vmull_s8(vget_low_s8(x), vget_low_s8(w));
        let hi = vmull_high_s8(x, w);
        vpadalq_s16(vpadalq_s16(acc, lo), hi)
    }
}

/// The exact sum of the products past the last whole chunk (0 to 15 of
/// them): a safe scalar loop over the remainders themselves. No sum here
/// wraps (the module's documentation); `wrapping_` only keeps the overflow
/// check out of a loop where it cannot fire.
fn tail(a: &[i8], b: &[i8]) -> i32 {
    let mut sum = 0_i32;
    for (&x, &y) in a.iter().zip(b) {
        sum = sum.wrapping_add(i32::from(x).wrapping_mul(i32::from(y)));
    }
    sum
}

kernel! {
    /// `sum_k i32(a[k]) * i32(b[k])`. Requires `a.len() == b.len()`: the
    /// caller checked it, and `a.len() <= Q8_COLS_MAX`, so the sum is exact
    /// (the module's documentation). Unequal lengths stay memory-safe (every
    /// load is a whole chunk of its own slice) but give no meaningful sum.
    pub(crate) fn dot(a: &[i8], b: &[i8]) -> i32 {
        debug_assert_eq!(a.len(), b.len());
        let ca = a.chunks_exact(CHUNK);
        let cb = b.chunks_exact(CHUNK);
        let rest = tail(ca.remainder(), cb.remainder());
        let mut acc = vdupq_n_s32(0);
        for (x, w) in ca.zip(cb) {
            // SAFETY: `chunks_exact(CHUNK)` yields chunks exactly CHUNK long.
            let (x, w) = unsafe { (load(x), load(w)) };
            acc = chunk(acc, x, w);
        }
        vaddvq_s32(acc).wrapping_add(rest)
    }
}

kernel! {
    /// The four sums `dot(xq, rows[i])` against one pass over `xq`: each
    /// 16-byte chunk of `xq` loaded once for the four rows, then each row's
    /// scalar tail. The caller passes four rows as long as `xq`.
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
            // SAFETY: `chunks_exact(CHUNK)` yields chunks exactly CHUNK long.
            let (x, v0, v1, v2, v3) = unsafe { (load(xc), load(c0), load(c1), load(c2), load(c3)) };
            a0 = chunk(a0, x, v0);
            a1 = chunk(a1, x, v1);
            a2 = chunk(a2, x, v2);
            a3 = chunk(a3, x, v3);
        }
        [
            vaddvq_s32(a0).wrapping_add(rest[0]),
            vaddvq_s32(a1).wrapping_add(rest[1]),
            vaddvq_s32(a2).wrapping_add(rest[2]),
            vaddvq_s32(a3).wrapping_add(rest[3]),
        ]
    }
}

kernel! {
    /// `acc[r] = dot(xq, weights[r * cols..(r + 1) * cols])` for every row:
    /// four rows at a time against one pass over `xq` ([`dot4`]), then the zero
    /// to three rows left one at a time. The caller checked `xq.len() == cols
    /// <= Q8_COLS_MAX` and `weights.len() == acc.len() * cols`; a row past
    /// `weights` is never formed, and a `cols` of zero gives zero sums.
    pub(crate) fn matvec(weights: &[i8], cols: usize, xq: &[i8], acc: &mut [i32]) {
        let Some(tile_len) = cols.checked_mul(TILE).filter(|n| *n > 0) else {
            acc.fill(0);
            return;
        };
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
            *out = dot4(xq, [r0, r1, r2, r3]);
        }
        for (slot, row) in left_acc.iter_mut().zip(left_rows) {
            *slot = dot(xq, row);
        }
    }
}

kernel! {
    /// Multiply four weight rows against four input tokens (16 V-register
    /// accumulators, zero spills in 32 V-registers) reusing each 16-byte
    /// weight chunk across all four tokens.
    #[allow(
        clippy::too_many_lines,
        reason = "unrolled 4x4 NEON microkernel keeping 16 V-register accumulators live"
    )]
    fn matmat_tile4x4(
        w_rows: [&[i8]; TILE],
        toks: [&[i8]; TOK_TILE],
        out_rows: [&mut [i32]; TOK_TILE],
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
            // SAFETY: every iterator is `chunks_exact(CHUNK)` so every slice is 16 bytes.
            let (w0, w1, w2, w3, x0, x1, x2, x3) = unsafe {
                (
                    load(c0),
                    load(c1),
                    load(c2),
                    load(c3),
                    load(k0),
                    load(k1),
                    load(k2),
                    load(k3),
                )
            };
            a0[0] = chunk(a0[0], x0, w0);
            a1[0] = chunk(a1[0], x1, w0);
            a2[0] = chunk(a2[0], x2, w0);
            a3[0] = chunk(a3[0], x3, w0);

            a0[1] = chunk(a0[1], x0, w1);
            a1[1] = chunk(a1[1], x1, w1);
            a2[1] = chunk(a2[1], x2, w1);
            a3[1] = chunk(a3[1], x3, w1);

            a0[2] = chunk(a0[2], x0, w2);
            a1[2] = chunk(a1[2], x1, w2);
            a2[2] = chunk(a2[2], x2, w2);
            a3[2] = chunk(a3[2], x3, w2);

            a0[3] = chunk(a0[3], x0, w3);
            a1[3] = chunk(a1[3], x1, w3);
            a2[3] = chunk(a2[3], x2, w3);
            a3[3] = chunk(a3[3], x3, w3);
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

kernel! {
    /// 4x4 register-tiled NEON batched GEMM streaming each 4-row weight
    /// tile once across all `seq` tokens in groups of four.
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
                matmat_tile4x4(w_rows, [t0, t1, t2, t3], [o0, o1, o2, o3]);
            }

            for (tok, y_row) in x_tiles
                .remainder()
                .chunks_exact(cols)
                .zip(y_tiles.into_remainder().chunks_exact_mut(rows))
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

// ---------------------------------------------------------------------------
// Attention: four independent binary32 outputs per register.
// ---------------------------------------------------------------------------

/// Binary32 lanes of a Q register.
pub(crate) const LANES: usize = 4;

/// Registers of keys one pass over a query's coordinates carries: 32 keys.
pub(crate) const KEY_REGS: usize = 8;

/// Registers of coordinates one pass over the values carries: 32.
pub(crate) const DIM_REGS: usize = 8;

/// Outputs processed per full key block.
const KEY_BLOCK_OUTPUTS: usize = KEY_REGS * LANES;

/// Outputs processed per full coordinate block.
const DIM_BLOCK_OUTPUTS: usize = DIM_REGS * LANES;

kernel! {
    /// The four values of `c`, by one load.
    fn load4(c: &[f32; LANES]) -> float32x4_t {
        // SAFETY: `c` is exactly four binary32 values; `vld1q_f32` reads
        // those 16 bytes, at any alignment.
        unsafe { vld1q_f32(c.as_ptr()) }
    }
}

kernel! {
    /// Store all four lanes of `v` into `c`.
    fn store4(c: &mut [f32; LANES], v: float32x4_t) {
        // SAFETY: `c` is exactly four binary32 values, exclusively borrowed;
        // `vst1q_f32` writes those 16 bytes, at any alignment.
        unsafe { vst1q_f32(c.as_mut_ptr(), v) }
    }
}

kernel! {
    /// `acc + (a * b)` in every lane: one `fmul`, rounded, then one `fadd`,
    /// rounded. Never a fused `fmla`.
    fn mul_then_add(acc: float32x4_t, a: float32x4_t, b: float32x4_t) -> float32x4_t {
        vaddq_f32(acc, vmulq_f32(a, b))
    }
}

kernel! {
    /// `R * 4` scores from the key at offset `at` of every coordinate row:
    /// lane `l` of register `r` is key `at + 4r + l`, accumulating
    /// `acc + q[d] * row_d[key]` over ascending `d` from +0, then `* scale`.
    /// `rows` yields coordinate `d`'s row from the window's first key; the
    /// caller checked every row holds the window.
    fn score_regs<const R: usize>(
        q: &[f32],
        rows: core::slice::Chunks<'_, f32>,
        at: usize,
        factor: float32x4_t,
        dst: &mut [[f32; LANES]; R],
    ) {
        let mut acc = [vdupq_n_f32(0.0); R];
        for (qd, row) in q.iter().zip(rows) {
            let Some((keys, _)) = row.get(at..).map(<[f32]>::as_chunks::<LANES>) else {
                return;
            };
            let qv = vdupq_n_f32(*qd);
            // A whole array of `R` registers: a constant trip count, so the
            // accumulators stay in registers.
            let Some(regs) = keys.first_chunk::<R>() else {
                return;
            };
            for (a, c) in acc.iter_mut().zip(regs) {
                *a = mul_then_add(*a, qv, load4(c));
            }
        }
        for (o, a) in dst.iter_mut().zip(acc) {
            store4(o, vmulq_f32(a, factor));
        }
    }
}

/// `$run::<R>` over the first `R` registers of `$regs` for `R =
/// $regs.len()`, 0 to 7: the registers left after the whole blocks, in one
/// pass, by their count.
macro_rules! by_count {
    ($regs:expr, $run:ident, $($arg:expr),*) => {
        match $regs.len() {
            0 => {}
            1 => if let Some(r) = $regs.first_chunk_mut::<1>() { $run::<1>($($arg),*, r) },
            2 => if let Some(r) = $regs.first_chunk_mut::<2>() { $run::<2>($($arg),*, r) },
            3 => if let Some(r) = $regs.first_chunk_mut::<3>() { $run::<3>($($arg),*, r) },
            4 => if let Some(r) = $regs.first_chunk_mut::<4>() { $run::<4>($($arg),*, r) },
            5 => if let Some(r) = $regs.first_chunk_mut::<5>() { $run::<5>($($arg),*, r) },
            6 => if let Some(r) = $regs.first_chunk_mut::<6>() { $run::<6>($($arg),*, r) },
            _ => if let Some(r) = $regs.first_chunk_mut::<7>() { $run::<7>($($arg),*, r) },
        }
    };
}

kernel! {
    /// [`quant_i8::attn_scores`] four keys per register: blocks of
    /// [`KEY_REGS`] registers, then the 0 to 7 registers left in one pass, then the
    /// 0 to 3 keys left through the scalar reference itself. The caller checked the
    /// shapes ([`check_attn_scores`]) and that `out` is not empty.
    pub(crate) fn attn_scores(
        q: &[f32],
        keys_t: &[f32],
        stride: usize,
        first: usize,
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), EncoderError> {
        let base = keys_t
            .get(first..)
            .filter(|_| stride > 0)
            .ok_or(EncoderError::Shape)?;
        let factor = vdupq_n_f32(scale);
        let (regs, tail) = out.as_chunks_mut::<LANES>();
        let mut at = 0_usize;
        let (blocks, rest) = regs.as_chunks_mut::<KEY_REGS>();
        for block in blocks {
            score_regs::<KEY_REGS>(q, base.chunks(stride), at, factor, block);
            at = at.saturating_add(KEY_BLOCK_OUTPUTS);
        }
        by_count!(rest, score_regs, q, base.chunks(stride), at, factor);
        at = at.saturating_add(rest.len().saturating_mul(LANES));
        if tail.is_empty() {
            return Ok(());
        }
        let from = first.checked_add(at).ok_or(EncoderError::Bound)?;
        quant_i8::attn_scores(q, keys_t, stride, from, scale, tail)
    }
}

kernel! {
    /// `R * 4` coordinates of the weighted sum from coordinate `at`: lane
    /// `l` of register `r` is coordinate `at + 4r + l`, accumulating
    /// `acc + w_j * v_j[d]` over ascending `j` from +0. `rows` yields value
    /// `j`'s row from the window's first value; the caller checked every row
    /// holds the head's coordinates.
    fn sum_regs<const R: usize>(
        weights: &[f32],
        rows: core::slice::Chunks<'_, f32>,
        at: usize,
        dst: &mut [[f32; LANES]; R],
    ) {
        let mut acc = [vdupq_n_f32(0.0); R];
        for (w, row) in weights.iter().zip(rows) {
            let Some((dims, _)) = row.get(at..).map(<[f32]>::as_chunks::<LANES>) else {
                return;
            };
            let wv = vdupq_n_f32(*w);
            // A whole array of `R` registers: a constant trip count, so the
            // accumulators stay in registers.
            let Some(regs) = dims.first_chunk::<R>() else {
                return;
            };
            for (a, c) in acc.iter_mut().zip(regs) {
                *a = mul_then_add(*a, wv, load4(c));
            }
        }
        for (o, a) in dst.iter_mut().zip(acc) {
            store4(o, a);
        }
    }
}

kernel! {
    /// [`quant_i8::attn_weighted_sum`] four coordinates per register:
    /// blocks of [`DIM_REGS`] registers, then the 0 to 7 registers left in one pass, each
    /// over every weight, then the 0 to 3 coordinates left through the
    /// scalar reference itself. The caller checked the shapes
    /// ([`check_attn_weighted_sum`]) and that `weights` is not empty.
    pub(crate) fn attn_weighted_sum(
        weights: &[f32],
        values: &[f32],
        stride: usize,
        first: usize,
        out: &mut [f32],
    ) -> Result<(), EncoderError> {
        let base = first
            .checked_mul(stride)
            .and_then(|start| values.get(start..))
            .filter(|_| stride > 0)
            .ok_or(EncoderError::Shape)?;
        let (regs, tail) = out.as_chunks_mut::<LANES>();
        let mut at = 0_usize;
        let (blocks, rest) = regs.as_chunks_mut::<DIM_REGS>();
        for block in blocks {
            sum_regs::<DIM_REGS>(weights, base.chunks(stride), at, block);
            at = at.saturating_add(DIM_BLOCK_OUTPUTS);
        }
        by_count!(rest, sum_regs, weights, base.chunks(stride), at);
        at = at.saturating_add(rest.len().saturating_mul(LANES));
        if tail.is_empty() {
            return Ok(());
        }
        let shifted = values.get(at..).ok_or(EncoderError::Shape)?;
        quant_i8::attn_weighted_sum(weights, shifted, stride, first, tail)
    }
}

/// The baseline-NEON Q8 backend. It holds no admission: the target this is
/// compiled for guarantees NEON (the module's documentation), so any value
/// of it is sound to run. It holds no prepared state; any [`Q8Matrix`] runs
/// through it as stored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NeonQ8;

impl NeonQ8 {
    /// The backend. Infallible: NEON is the target's baseline, and the
    /// floating-point environment is checked at every [`Q8Kernels::enter`].
    #[must_use]
    pub const fn new() -> NeonQ8 {
        NeonQ8
    }
}

// Every call below into a kernel is `unsafe` only because the kernels are
// compiled with `neon` (Rust requires the attribute for the intrinsics even
// where the target enables the feature): this module is compiled only for a
// target whose baseline is NEON, so every processor this code runs on has it.
// Each method checks the operands' lengths against the seam's contract first.
impl Q8Kernels for NeonQ8 {
    fn name(&self) -> &'static str {
        "neon-q8"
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
        // SAFETY: NEON is the target's baseline (see above); equal lengths,
        // at most Q8_COLS_MAX, checked; every load reads one whole chunk of
        // `a` or `b`.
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
        // SAFETY: NEON is the target's baseline (see above); `xq` is `cols <=
        // Q8_COLS_MAX` long, `weights` is `rows * cols` and `acc` is `rows`,
        // all checked.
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
        // SAFETY: NEON is the target's baseline; all shapes, multiplication
        // bounds, and Q8_COLS_MAX checked above.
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
        // SAFETY: NEON is the target's baseline; row range, sub-slice length, and bounds checked.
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
        // SAFETY: NEON is the target's baseline (see above), FPCR the
        // profile's; the window of every coordinate row is inside `keys_t`
        // (checked), and each vector load reads one whole four-value array
        // of a row.
        unsafe { attn_scores(q, keys_t, stride, first, scale, out) }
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
        // SAFETY: NEON is the target's baseline (see above), FPCR the
        // profile's; every value's coordinates are inside `values` (checked),
        // and each vector load reads one whole four-value array of a row.
        unsafe { attn_weighted_sum(weights, values, stride, first, out) }
    }
}
