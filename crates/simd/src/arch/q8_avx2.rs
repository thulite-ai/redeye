//! [`Avx2Q8`]: the AVX2 backend of the encoder's Q8 integer seam
//! ([`redeye_model::quant_i8::Q8Kernels`]), profile `q8-i32-sequential-v1`,
//! for x86-64 processors with AVX2 and no AVX-512.
//!
//! Every kernel here is compiled with `avx2` alone, which Rust extends to AVX
//! and SSE through SSE4.2 and nothing more: exactly what
//! [`dispatch::AVX2_REQUIREMENTS`] admits, with OSXSAVE and XCR0's SSE and
//! AVX state. Nothing uses AVX-512, VNNI or FMA, and the integer kernels use
//! no floating-point instruction (the attention kernels' binary32 multiplies
//! and adds are below): VEX-encoded instructions only.
//!
//! # No byte past a slice is read
//!
//! AVX2 has no masked byte load, so a load never covers a partial chunk.
//! Each operand is split by `chunks_exact(32)`: every full 32-byte chunk is
//! one unaligned load (`_mm256_loadu_si256`), and the 0 to 31 bytes left
//! are summed by a safe scalar loop over the slices themselves. No load
//! starts or ends outside its chunk, so none reads a byte past any slice.
//!
//! # Why the sums are the scalar's, bit for bit
//!
//! Each loaded chunk's two 16-byte halves are sign-extended to sixteen
//! `i16` (`vpmovsxbw`), multiplied pairwise and the pairs added into eight
//! `i32` (`vpmaddwd`), and accumulated (`vpaddd`); the eight lanes are added
//! at the end and the scalar tail's sum added to them. Every product of two
//! `i8` is in `[-16_256, 16_384]`, exact in `i16` operands and an `i32`
//! result; `vpmaddwd`'s one overflowing case, `-32_768 * -32_768` twice,
//! cannot arise from sign-extended `i8`. Every partial sum, in any order and
//! in any lane or in the tail, is a sum of some of at most `Q8_COLS_MAX`
//! (65,536) products, so its magnitude is at most `65_536 * 16_384 = 2^30 <
//! i32::MAX`: no addition overflows, and integer addition without overflow
//! is associative and commutative. The total is therefore exactly
//! `sum_k i32(a[k]) * i32(b[k])`, the integer
//! [`redeye_model::quant_i8::q8_dot_i32`] returns, and the binary32 tail that
//! follows is the safe crate's own (`q8_linear_with`).
//!
//! # Attention
//!
//! [`Avx2Q8`] also gives the encoder's two binary32 attention products,
//! eight independent outputs per YMM register: eight adjacent keys of a
//! score (`Q·K^T`, one coordinate row of the transposed keys, the query's
//! coordinate broadcast), eight adjacent coordinates of a weighted sum
//! (`P·V`, one value's row, its weight broadcast). Each lane runs exactly
//! the scalar reference's sequence for its own output
//! ([`redeye_model::quant_i8::attn_scores`],
//! [`redeye_model::quant_i8::attn_weighted_sum`]): from +0, ascending,
//! one `vmulps` rounded then one `vaddps` rounded, never fused (`avx2`
//! does not even enable FMA), and a score's final `vmulps` by the scale.
//! No lane is summed with another, so every output's bits are the scalar's
//! under MXCSR's profile value, which [`Avx2Q8::enter`] checks at every
//! attention call before its shapes. Eight registers (64 keys or 64
//! coordinates) are carried at once, independent accumulators that change
//! no output's order. Every load is one whole eight-value array; the 1 to 7
//! keys or coordinates past the last whole register are the scalar
//! reference itself, over those outputs alone, so no load reads past a
//! slice.
//!
//! # Safety
//!
//! [`Avx2Q8`] holds dispatch's [`AdmittedAvx2`], made only from this
//! processor's CPUID and XCR0; every trait method checks every length
//! against the seam's contract before calling a kernel, and every vector
//! load reads one whole chunk of `chunks_exact(32)` or one whole
//! eight-value array.

#![allow(
    clippy::chunks_exact_to_as_chunks,
    reason = "chunks_exact(32) explicitly splits whole vector loads from the scalar remainder"
)]

use core::arch::x86_64::{
    __m256, __m256i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_shuffle_epi32, _mm256_add_epi32,
    _mm256_add_ps, _mm256_castsi256_si128, _mm256_cvtepi8_epi16, _mm256_extracti128_si256,
    _mm256_loadu_ps, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_mul_ps, _mm256_set1_ps,
    _mm256_setzero_ps, _mm256_setzero_si256, _mm256_storeu_ps,
};

use redeye_model::encoder::EncoderError;
use redeye_model::quant_i8::{
    self, Q8_COLS_MAX, Q8Kernels, Q8Matrix, check_attn_scores, check_attn_weighted_sum,
};
use redeye_model::refusal::Refusal;

use super::dispatch::{self, AdmittedAvx2};

/// The bytes one load reads: a YMM register.
pub(crate) const CHUNK: usize = 32;

/// Rows of the weight matrix multiplied against one pass over `xq`.
pub(crate) const TILE: usize = 4;

/// Token tile size for 4x2 register-tiled AVX2 `matmat` (8 YMM accumulators).
const TOK_TILE: usize = 2;

/// The one feature every kernel is compiled with; dispatch checks it (and
/// what Rust implies by it) before any kernel is called.
macro_rules! kernel {
    ($($item:tt)*) => {
        #[target_feature(enable = "avx2")]
        $($item)*
    };
}

kernel! {
    /// The 32 bytes of `c`, by one unaligned load.
    ///
    /// # Safety
    ///
    /// `c` is [`CHUNK`] bytes long: every caller passes a chunk of
    /// `chunks_exact(CHUNK)`.
    #[allow(
        clippy::cast_ptr_alignment,
        reason = "_mm256_loadu_si256 (vmovdqu) is an unaligned load"
    )]
    unsafe fn load(c: &[i8]) -> __m256i {
        debug_assert_eq!(c.len(), CHUNK);
        // SAFETY: the caller guarantees `c` is CHUNK (32) bytes; the load
        // reads exactly those 32 bytes from `c.as_ptr()`, and an unaligned
        // address is permitted.
        unsafe { _mm256_loadu_si256(c.as_ptr().cast::<__m256i>()) }
    }
}

kernel! {
    /// The 32 bytes of `v` sign-extended to `i16`: the low 16 bytes, then
    /// the high 16.
    fn widen(v: __m256i) -> (__m256i, __m256i) {
        (
            _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v)),
            _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(v)),
        )
    }
}

kernel! {
    /// `acc` plus the 32 products of one chunk, `x` already widened to its
    /// two halves of `i16`: `vpmaddwd` adds adjacent pairs into `i32` lanes.
    fn chunk(acc: __m256i, x: (__m256i, __m256i), w: __m256i) -> __m256i {
        let (w_lo, w_hi) = widen(w);
        let lo = _mm256_madd_epi16(x.0, w_lo);
        let hi = _mm256_madd_epi16(x.1, w_hi);
        _mm256_add_epi32(_mm256_add_epi32(acc, lo), hi)
    }
}

kernel! {
    /// The sum of the eight `i32` lanes of `v`: the high 128 bits added to
    /// the low, then the two 64-bit halves, then the two lanes left.
    fn hsum8(v: __m256i) -> i32 {
        let four = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let two = _mm_add_epi32(four, _mm_shuffle_epi32::<0b0100_1110>(four));
        let one = _mm_add_epi32(two, _mm_shuffle_epi32::<0b1011_0001>(two));
        _mm_cvtsi128_si32(one)
    }
}

/// The exact sum of the products past the last whole chunk (0 to 31 of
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
        let mut acc = _mm256_setzero_si256();
        for (x, w) in ca.zip(cb) {
            // SAFETY: `chunks_exact(CHUNK)` yields chunks exactly CHUNK long.
            let (x, w) = unsafe { (load(x), load(w)) };
            acc = chunk(acc, widen(x), w);
        }
        hsum8(acc).wrapping_add(rest)
    }
}

kernel! {
    /// The four sums `dot(xq, rows[i])` against one pass over `xq`: each
    /// 32-byte chunk of `xq` loaded and widened once for the four rows, then
    /// each row's scalar tail. The caller passes four rows as long as `xq`.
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
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut a2 = _mm256_setzero_si256();
        let mut a3 = _mm256_setzero_si256();
        for (xc, (((c0, c1), c2), c3)) in xs.zip(w0.zip(w1).zip(w2).zip(w3)) {
            // SAFETY: `chunks_exact(CHUNK)` yields chunks exactly CHUNK long.
            let (x, v0, v1, v2, v3) = unsafe { (load(xc), load(c0), load(c1), load(c2), load(c3)) };
            let x = widen(x);
            a0 = chunk(a0, x, v0);
            a1 = chunk(a1, x, v1);
            a2 = chunk(a2, x, v2);
            a3 = chunk(a3, x, v3);
        }
        [
            hsum8(a0).wrapping_add(rest[0]),
            hsum8(a1).wrapping_add(rest[1]),
            hsum8(a2).wrapping_add(rest[2]),
            hsum8(a3).wrapping_add(rest[3]),
        ]
    }
}

kernel! {
    /// `acc[r] = dot(xq, weights[r * cols..(r + 1) * cols])` for every row:
    /// four rows at a time against one pass over `xq` ([`dot4`]), then the
    /// zero to three rows left one at a time. The caller checked `xq.len()
    /// == cols <= Q8_COLS_MAX` and `weights.len() == acc.len() * cols`; a
    /// row past `weights` is never formed, and a `cols` of zero gives zero
    /// sums.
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
    /// Multiply four weight rows against two input tokens (8 YMM accumulators,
    /// zero spills in 16 YMMs), widening each 32-byte weight chunk once for
    /// both tokens.
    fn matmat_tile4x2(
        w_rows: [&[i8]; TILE],
        toks: [&[i8]; TOK_TILE],
        out_rows: [&mut [i32]; TOK_TILE],
    ) {
        let [r0, r1, r2, r3] = w_rows;
        let [t0, t1] = toks;
        let [o0, o1] = out_rows;

        let wc0 = r0.chunks_exact(CHUNK);
        let wc1 = r1.chunks_exact(CHUNK);
        let wc2 = r2.chunks_exact(CHUNK);
        let wc3 = r3.chunks_exact(CHUNK);
        let tc0 = t0.chunks_exact(CHUNK);
        let tc1 = t1.chunks_exact(CHUNK);

        let wr = [
            wc0.remainder(),
            wc1.remainder(),
            wc2.remainder(),
            wc3.remainder(),
        ];
        let tr = [tc0.remainder(), tc1.remainder()];

        let mut a0 = [_mm256_setzero_si256(); TILE];
        let mut a1 = [_mm256_setzero_si256(); TILE];

        let w_iter = wc0.zip(wc1).zip(wc2).zip(wc3);
        let t_iter = tc0.zip(tc1);
        for ((((c0, c1), c2), c3), (k0, k1)) in w_iter.zip(t_iter) {
            // SAFETY: every iterator is `chunks_exact(CHUNK)` so every slice is 32 bytes.
            let (x0, x1) = unsafe { (widen(load(k0)), widen(load(k1))) };
            for (ri, wc) in [c0, c1, c2, c3].into_iter().enumerate() {
                // SAFETY: `wc` is 32 bytes from `chunks_exact(CHUNK)`.
                let (w_lo, w_hi) = widen(unsafe { load(wc) });
                if let Some(acc) = a0.get_mut(ri) {
                    let lo = _mm256_madd_epi16(x0.0, w_lo);
                    let hi = _mm256_madd_epi16(x0.1, w_hi);
                    *acc = _mm256_add_epi32(_mm256_add_epi32(*acc, lo), hi);
                }
                if let Some(acc) = a1.get_mut(ri) {
                    let lo = _mm256_madd_epi16(x1.0, w_lo);
                    let hi = _mm256_madd_epi16(x1.1, w_hi);
                    *acc = _mm256_add_epi32(_mm256_add_epi32(*acc, lo), hi);
                }
            }
        }

        for ((dst, acc), xt) in [(o0, a0), (o1, a1)].into_iter().zip(tr) {
            if let Some(quad) = dst.first_chunk_mut::<TILE>() {
                *quad = [
                    hsum8(acc[0]).wrapping_add(tail(xt, wr[0])),
                    hsum8(acc[1]).wrapping_add(tail(xt, wr[1])),
                    hsum8(acc[2]).wrapping_add(tail(xt, wr[2])),
                    hsum8(acc[3]).wrapping_add(tail(xt, wr[3])),
                ];
            }
        }
    }
}

kernel! {
    /// 4x2 register-tiled AVX2 batched GEMM streaming each 4-row weight tile
    /// once across all `seq` tokens in pairs.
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
            for (x_pair, y_pair) in (&mut x_tiles).zip(&mut y_tiles) {
                let mut xt = x_pair.chunks_exact(cols);
                let mut yt = y_pair.chunks_exact_mut(rows);
                let (Some(t0), Some(t1)) = (xt.next(), xt.next()) else {
                    continue;
                };
                let (Some(y0), Some(y1)) = (yt.next(), yt.next()) else {
                    continue;
                };
                let (Some(o0), Some(o1)) = (y0.get_mut(r_base..), y1.get_mut(r_base..)) else {
                    continue;
                };
                matmat_tile4x2(w_rows, [t0, t1], [o0, o1]);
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
// Attention: eight independent binary32 outputs per register.
// ---------------------------------------------------------------------------

/// Binary32 lanes of a YMM register.
pub(crate) const LANES: usize = 8;

/// Registers of keys, or of coordinates, one pass carries: 64 outputs.
pub(crate) const REGS: usize = 8;

/// Outputs processed per full multi-register block.
const BLOCK_OUTPUTS: usize = REGS * LANES;

kernel! {
    /// The eight values of `c`, by one unaligned load.
    fn load8(c: &[f32; LANES]) -> __m256 {
        // SAFETY: `c` is exactly eight binary32 values; the load reads those
        // 32 bytes and an unaligned address is permitted.
        unsafe { _mm256_loadu_ps(c.as_ptr()) }
    }
}

kernel! {
    /// Store all eight lanes of `v` into `c`.
    fn store8(c: &mut [f32; LANES], v: __m256) {
        // SAFETY: `c` is exactly eight binary32 values, exclusively
        // borrowed; the store writes those 32 bytes, at any alignment.
        unsafe { _mm256_storeu_ps(c.as_mut_ptr(), v) }
    }
}

kernel! {
    /// `acc + (a * b)` in every lane: one `vmulps`, rounded, then one
    /// `vaddps`, rounded. Never a fused multiply-add.
    fn mul_then_add(acc: __m256, a: __m256, b: __m256) -> __m256 {
        _mm256_add_ps(acc, _mm256_mul_ps(a, b))
    }
}

kernel! {
    /// `R * 8` scores from the key at offset `at` of every coordinate row:
    /// lane `l` of register `r` is key `at + 8r + l`, accumulating
    /// `acc + q[d] * row_d[key]` over ascending `d` from +0, then `* scale`.
    /// `rows` yields coordinate `d`'s row from the window's first key; the
    /// caller checked every row holds the window.
    fn score_regs<const R: usize>(
        q: &[f32],
        rows: core::slice::Chunks<'_, f32>,
        at: usize,
        factor: __m256,
        dst: &mut [[f32; LANES]; R],
    ) {
        let mut acc = [_mm256_setzero_ps(); R];
        for (qd, row) in q.iter().zip(rows) {
            let Some((keys, _)) = row.get(at..).map(<[f32]>::as_chunks::<LANES>) else {
                return;
            };
            let qv = _mm256_set1_ps(*qd);
            // A whole array of `R` registers: a constant trip count, so the
            // accumulators stay in registers.
            let Some(regs) = keys.first_chunk::<R>() else {
                return;
            };
            for (a, c) in acc.iter_mut().zip(regs) {
                *a = mul_then_add(*a, qv, load8(c));
            }
        }
        for (o, a) in dst.iter_mut().zip(acc) {
            store8(o, _mm256_mul_ps(a, factor));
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
    /// [`quant_i8::attn_scores`] eight keys per register: blocks of
    /// [`REGS`] registers, then the 0 to 7 registers left in one pass, then the
    /// 0 to 7 keys left through the scalar reference itself. The caller checked the shapes
    /// ([`check_attn_scores`]) and that `out` is not empty.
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
        let factor = _mm256_set1_ps(scale);
        let (regs, tail) = out.as_chunks_mut::<LANES>();
        let mut at = 0_usize;
        let (blocks, rest) = regs.as_chunks_mut::<REGS>();
        for block in blocks {
            score_regs::<REGS>(q, base.chunks(stride), at, factor, block);
            at = at.saturating_add(BLOCK_OUTPUTS);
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
    /// `R * 8` coordinates of the weighted sum from coordinate `at`: lane
    /// `l` of register `r` is coordinate `at + 8r + l`, accumulating
    /// `acc + w_j * v_j[d]` over ascending `j` from +0. `rows` yields value
    /// `j`'s row from the window's first value; the caller checked every row
    /// holds the head's coordinates.
    fn sum_regs<const R: usize>(
        weights: &[f32],
        rows: core::slice::Chunks<'_, f32>,
        at: usize,
        dst: &mut [[f32; LANES]; R],
    ) {
        let mut acc = [_mm256_setzero_ps(); R];
        for (w, row) in weights.iter().zip(rows) {
            let Some((dims, _)) = row.get(at..).map(<[f32]>::as_chunks::<LANES>) else {
                return;
            };
            let wv = _mm256_set1_ps(*w);
            // A whole array of `R` registers: a constant trip count, so the
            // accumulators stay in registers.
            let Some(regs) = dims.first_chunk::<R>() else {
                return;
            };
            for (a, c) in acc.iter_mut().zip(regs) {
                *a = mul_then_add(*a, wv, load8(c));
            }
        }
        for (o, a) in dst.iter_mut().zip(acc) {
            store8(o, a);
        }
    }
}

kernel! {
    /// [`quant_i8::attn_weighted_sum`] eight coordinates per register:
    /// blocks of [`REGS`] registers, then the 0 to 7 registers left in one pass, each
    /// over every weight, then the 0 to 7 coordinates left through the
    /// scalar reference itself. The caller checked the shapes ([`check_attn_weighted_sum`])
    /// and that `weights` is not empty.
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
        let (blocks, rest) = regs.as_chunks_mut::<REGS>();
        for block in blocks {
            sum_regs::<REGS>(weights, base.chunks(stride), at, block);
            at = at.saturating_add(BLOCK_OUTPUTS);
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

/// The AVX2 Q8 backend: dispatch's AVX2 proof for this processor. It holds
/// no prepared state; any [`Q8Matrix`] runs through it as stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Avx2Q8 {
    admitted: AdmittedAvx2,
}

impl Avx2Q8 {
    /// Admit this processor ([`dispatch::admit_avx2`]: CPUID and XCR0,
    /// [`dispatch::AVX2_REQUIREMENTS`]).
    ///
    /// # Errors
    ///
    /// `KernelUnavailable(FeatureMissing)` naming the first missing feature.
    pub fn new() -> Result<Avx2Q8, Refusal> {
        Ok(Avx2Q8::from_admitted(dispatch::admit_avx2()?))
    }

    /// The backend under an admission already made.
    #[must_use]
    pub const fn from_admitted(admitted: AdmittedAvx2) -> Avx2Q8 {
        Avx2Q8 { admitted }
    }

    /// The admission this backend runs under.
    #[must_use]
    pub fn admitted(&self) -> AdmittedAvx2 {
        self.admitted
    }
}

// Every call below into a kernel is `unsafe` only because the kernels are
// compiled with `avx2`: `self.admitted` is dispatch's proof, read from this
// processor, that CPUID reports AVX2 (and all Rust implies by it) and XCR0
// has its register state enabled. Each method checks the operands' lengths
// against the seam's contract first.
impl Q8Kernels for Avx2Q8 {
    fn name(&self) -> &'static str {
        "avx2-q8"
    }

    fn enter(&self) -> Result<(), EncoderError> {
        dispatch::mxcsr_admits(dispatch::read_mxcsr_avx2(self.admitted))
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
        // SAFETY: admitted (see above); equal lengths, at most Q8_COLS_MAX,
        // checked; every load reads one whole chunk of `a` or `b`.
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
        // SAFETY: admitted (see above); `xq` is `cols <= Q8_COLS_MAX` long,
        // `weights` is `rows * cols` and `acc` is `rows`, all checked.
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
        // SAFETY: admitted (see above); all shapes, multiplication bounds,
        // and Q8_COLS_MAX checked above.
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
        // SAFETY: admitted (see above); row range, sub-slice length, and bounds checked.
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
        // SAFETY: admitted (see above), MXCSR the profile's; the window of
        // every coordinate row is inside `keys_t` (checked), and each vector
        // load reads one whole eight-value array of a row.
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
        // SAFETY: admitted (see above), MXCSR the profile's; every value's
        // coordinates are inside `values` (checked), and each vector load
        // reads one whole eight-value array of a row.
        unsafe { attn_weighted_sum(weights, values, stride, first, out) }
    }
}
