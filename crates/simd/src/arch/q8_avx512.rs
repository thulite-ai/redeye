//! [`Avx512Q8`]: the AVX-512BW backend of the encoder's Q8 integer seam
//! ([`redeye_model::quant_i8::Q8Kernels`]), profile `q8-i32-sequential-v1`.
//!
//! Every kernel here is compiled with `avx512f,avx512bw`, exactly the
//! features [`dispatch::REQUIREMENTS`] admits (and what Rust implies by
//! them); nothing uses AVX-512VL, VNNI or FMA, and the integer kernels use no
//! floating-point instruction (the attention kernels' binary32 multiplies
//! and adds are below). A 64-byte chunk of each operand is read by one masked
//! load (`vmovdqu8` under a 64-bit mask: a lane past the slice is neither read
//! nor nonzero), each half sign-extended to sixteen `i16` (`vpmovsxbw`),
//! multiplied pairwise and the pairs added into sixteen `i32` (`vpmaddwd`),
//! and the lanes accumulated with `vpaddd`; the sixteen lanes are added at the
//! end (`_mm512_reduce_add_epi32`).
//!
//! # Why the sums are the scalar's, bit for bit
//!
//! Every product of two `i8` is in `[-16_256, 16_384]` and exact in `i16`
//! operands and an `i32` result; `vpmaddwd`'s one overflowing case,
//! `-32_768 * -32_768` twice, cannot arise from sign-extended `i8`. Every
//! partial sum, in any order and in any lane, is a sum of some of at most
//! `Q8_COLS_MAX` (65,536) products, so its magnitude is at most
//! `65_536 * 16_384 = 2^30 < i32::MAX`: no addition overflows, and integer
//! addition without overflow is associative and commutative. The lanes'
//! total is therefore exactly `sum_k i32(a[k]) * i32(b[k])`, the integer
//! [`redeye_model::quant_i8::q8_dot_i32`] returns, and the binary32 tail that
//! follows is the safe crate's own (`q8_linear_with`).
//!
//! # Attention
//!
//! [`Avx512Q8`] also gives the encoder's two binary32 attention products,
//! sixteen independent outputs per ZMM register: sixteen keys of a score
//! (`Q·K^T`), sixteen coordinates of a weighted sum (`P·V`). A score's lanes
//! read sixteen adjacent keys of one coordinate row of the transposed keys,
//! the query's coordinate broadcast; a weighted sum's lanes read sixteen
//! adjacent coordinates of one value, its weight broadcast. Each lane then
//! runs exactly the scalar reference's sequence for its own output
//! ([`redeye_model::quant_i8::attn_scores`] and
//! [`redeye_model::quant_i8::attn_weighted_sum`]): from +0, over
//! ascending coordinates (a score) or ascending values (a weighted sum),
//! one `vmulps` rounded, then one `vaddps` rounded, never a fused
//! multiply-add, and a score's final `vmulps` by the scale. Lanes are never
//! summed across, so every output's bits are the scalar's under MXCSR's
//! profile value (round to nearest even, no flush to zero, no denormals as
//! zero), which [`Avx512Q8::enter`] checks at every attention call before
//! its shapes. Eight registers of keys (128) or four of coordinates (64, a
//! head of `head_dim` 64 whole) are carried at once, independent
//! accumulators that change no output's order; the registers left after the
//! whole blocks and the 1 to 15 keys or coordinates past the last whole
//! register run in one last pass, the latter by one masked load, zero-masked
//! arithmetic and a masked store, so a lane past the slice is neither read,
//! computed nor written.
//!
//! # Safety
//!
//! [`Avx512Q8`] holds dispatch's [`Admitted`], made only from this
//! processor's CPUID and XCR0; every trait method checks every length
//! against the seam's contract before calling a kernel, and each kernel's
//! loads are masked to the slice it is given or read one whole
//! sixteen-value array.

use core::arch::x86_64::{
    __m512, __m512i, __mmask16, __mmask64, _mm512_add_epi32, _mm512_add_ps, _mm512_castsi512_si256,
    _mm512_cvtepi8_epi16, _mm512_extracti64x4_epi64, _mm512_loadu_ps, _mm512_loadu_si512,
    _mm512_madd_epi16, _mm512_mask_storeu_ps, _mm512_maskz_add_ps, _mm512_maskz_loadu_epi8,
    _mm512_maskz_loadu_ps, _mm512_maskz_mul_ps, _mm512_mul_ps, _mm512_reduce_add_epi32,
    _mm512_set1_ps, _mm512_setzero_ps, _mm512_setzero_si512, _mm512_storeu_ps,
};

use redeye_model::encoder::EncoderError;
use redeye_model::quant_i8::{
    Q8_COLS_MAX, Q8Kernels, Q8Matrix, check_attn_scores, check_attn_weighted_sum,
};
use redeye_model::refusal::Refusal;

use super::dispatch::{self, Admitted};
use super::q8_avx512_elem;

/// The bytes one masked load reads: a ZMM register.
pub(crate) const CHUNK: usize = 64;

/// Rows of the weight matrix multiplied against one pass over `xq`.
pub(crate) const TILE: usize = 4;

/// The features every kernel is compiled with; dispatch checks each (and
/// what Rust implies by them) before any is called.
macro_rules! kernel {
    ($($item:tt)*) => {
        #[target_feature(enable = "avx512f,avx512bw")]
        $($item)*
    };
}

/// The mask of the first `n` byte lanes: `0` for `n == 0`, `2^n - 1` for
/// `1..64`, every lane for `n >= 64`. No shift overflows.
pub(crate) fn mask64(n: usize) -> __mmask64 {
    match u32::try_from(n) {
        Ok(bits) if n < CHUNK => !u64::MAX.checked_shl(bits).unwrap_or(0),
        _ => u64::MAX,
    }
}

kernel! {
    /// The first `min(src.len(), 64)` bytes of `src`; the rest are zero and
    /// are not read.
    pub(crate) fn load(src: &[i8]) -> __m512i {
        let k = mask64(src.len());
        // SAFETY: the mask enables byte lanes 0..min(len, 64) only, each
        // inside `src`; a masked load reads no disabled lane (and cannot
        // fault on one), which it zeroes. Unaligned access is permitted.
        unsafe { _mm512_maskz_loadu_epi8(k, src.as_ptr()) }
    }
}

kernel! {
    /// Load one full 64-byte chunk without masking.
    #[inline]
    fn load64(src: &[i8; CHUNK]) -> __m512i {
        // SAFETY: `src` is exactly 64 bytes (`[i8; 64]`); unaligned access is permitted.
        unsafe { _mm512_loadu_si512(src.as_ptr().cast()) }
    }
}

kernel! {
    /// The low 32 bytes of `v`, each sign-extended to `i16`.
    fn low(v: __m512i) -> __m512i {
        _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v))
    }
}

kernel! {
    /// The high 32 bytes of `v`, each sign-extended to `i16`.
    fn high(v: __m512i) -> __m512i {
        _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64::<1>(v))
    }
}

kernel! {
    /// `acc` plus the 64 products of one chunk, `x` already widened to its
    /// two halves of `i16`: `vpmaddwd` adds adjacent pairs into `i32` lanes.
    fn chunk(acc: __m512i, x_lo: __m512i, x_hi: __m512i, w: __m512i) -> __m512i {
        let lo = _mm512_madd_epi16(x_lo, low(w));
        let hi = _mm512_madd_epi16(x_hi, high(w));
        _mm512_add_epi32(_mm512_add_epi32(acc, lo), hi)
    }
}

kernel! {
    /// `sum_k i32(a[k]) * i32(b[k])` over `min(a.len(), b.len())` elements;
    /// the caller checked `a.len() == b.len() <= Q8_COLS_MAX`, so the sum is
    /// exact (the module's documentation).
    pub(crate) fn dot(a: &[i8], b: &[i8]) -> i32 {
        let mut acc = _mm512_setzero_si512();
        for (ca, cb) in a.chunks(CHUNK).zip(b.chunks(CHUNK)) {
            let va = load(ca);
            acc = chunk(acc, low(va), high(va), load(cb));
        }
        _mm512_reduce_add_epi32(acc)
    }
}

kernel! {
    /// `acc[r] = dot(xq, weights[r * cols..(r + 1) * cols])` for every row:
    /// four rows at a time against one pass over `xq` (each chunk of `xq`
    /// loaded and widened once for the four), then the zero to three rows
    /// left one at a time. The caller checked `xq.len() == cols <=
    /// Q8_COLS_MAX` and `weights.len() == acc.len() * cols`; a row past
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
            let mut a0 = _mm512_setzero_si512();
            let mut a1 = _mm512_setzero_si512();
            let mut a2 = _mm512_setzero_si512();
            let mut a3 = _mm512_setzero_si512();
            let rows = r0
                .chunks(CHUNK)
                .zip(r1.chunks(CHUNK))
                .zip(r2.chunks(CHUNK))
                .zip(r3.chunks(CHUNK));
            for (xc, (((w0, w1), w2), w3)) in xq.chunks(CHUNK).zip(rows) {
                let x = load(xc);
                let (x_lo, x_hi) = (low(x), high(x));
                a0 = chunk(a0, x_lo, x_hi, load(w0));
                a1 = chunk(a1, x_lo, x_hi, load(w1));
                a2 = chunk(a2, x_lo, x_hi, load(w2));
                a3 = chunk(a3, x_lo, x_hi, load(w3));
            }
            *out = [a0, a1, a2, a3].map(|sum| _mm512_reduce_add_epi32(sum));
        }
        for (slot, row) in left_acc.iter_mut().zip(left_rows) {
            *slot = dot(xq, row);
        }
    }
}

kernel! {
    /// Multiply four weight rows against four input tokens (16 ZMM accumulators)
    /// using AVX-512BW (`vpmovsxbw` + `vpmaddwd`), reusing each loaded weight
    /// chunk across all four tokens.
    #[allow(
        clippy::too_many_lines,
        reason = "unrolled 4x4 register-tiled microkernel keeping all 16 ZMM accumulators live"
    )]
    fn matmat_tile4x4_bw(
        w_rows: [&[i8]; TILE],
        toks: [&[i8]; TILE],
        out_rows: [&mut [i32]; TILE],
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

            let v0 = load64(k0);
            let (v0_lo, v0_hi) = (low(v0), high(v0));
            acc0[0] = chunk(acc0[0], v0_lo, v0_hi, w0);
            acc0[1] = chunk(acc0[1], v0_lo, v0_hi, w1);
            acc0[2] = chunk(acc0[2], v0_lo, v0_hi, w2);
            acc0[3] = chunk(acc0[3], v0_lo, v0_hi, w3);

            let v1 = load64(k1);
            let (v1_lo, v1_hi) = (low(v1), high(v1));
            acc1[0] = chunk(acc1[0], v1_lo, v1_hi, w0);
            acc1[1] = chunk(acc1[1], v1_lo, v1_hi, w1);
            acc1[2] = chunk(acc1[2], v1_lo, v1_hi, w2);
            acc1[3] = chunk(acc1[3], v1_lo, v1_hi, w3);

            let v2 = load64(k2);
            let (v2_lo, v2_hi) = (low(v2), high(v2));
            acc2[0] = chunk(acc2[0], v2_lo, v2_hi, w0);
            acc2[1] = chunk(acc2[1], v2_lo, v2_hi, w1);
            acc2[2] = chunk(acc2[2], v2_lo, v2_hi, w2);
            acc2[3] = chunk(acc2[3], v2_lo, v2_hi, w3);

            let v3 = load64(k3);
            let (v3_lo, v3_hi) = (low(v3), high(v3));
            acc3[0] = chunk(acc3[0], v3_lo, v3_hi, w0);
            acc3[1] = chunk(acc3[1], v3_lo, v3_hi, w1);
            acc3[2] = chunk(acc3[2], v3_lo, v3_hi, w2);
            acc3[3] = chunk(acc3[3], v3_lo, v3_hi, w3);
        }

        if !w_rem0.is_empty() {
            let w0 = load(w_rem0);
            let w1 = load(w_rem1);
            let w2 = load(w_rem2);
            let w3 = load(w_rem3);

            for (acc, tail_x) in [
                (&mut acc0, tok_rem0),
                (&mut acc1, tok_rem1),
                (&mut acc2, tok_rem2),
                (&mut acc3, tok_rem3),
            ] {
                let vx = load(tail_x);
                let (vx_lo, vx_hi) = (low(vx), high(vx));
                acc[0] = chunk(acc[0], vx_lo, vx_hi, w0);
                acc[1] = chunk(acc[1], vx_lo, vx_hi, w1);
                acc[2] = chunk(acc[2], vx_lo, vx_hi, w2);
                acc[3] = chunk(acc[3], vx_lo, vx_hi, w3);
            }
        }

        for (dst, acc) in [(o0, acc0), (o1, acc1), (o2, acc2), (o3, acc3)] {
            if let Some(quad) = dst.first_chunk_mut::<TILE>() {
                *quad = [
                    _mm512_reduce_add_epi32(acc[0]),
                    _mm512_reduce_add_epi32(acc[1]),
                    _mm512_reduce_add_epi32(acc[2]),
                    _mm512_reduce_add_epi32(acc[3]),
                ];
            }
        }
    }
}

kernel! {
    /// 4x4 register-tiled AVX-512BW batched GEMM: streams each 4-row weight
    /// tile once across all `seq` tokens. Exact 0-ULP match to `ScalarQ8`.
    pub(crate) fn matmat_bw(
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
        let Some(tok_out_tile) = rows.checked_mul(TILE) else {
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
            let mut x_tiles = xq.chunks_exact(tile_len);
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
                matmat_tile4x4_bw(w_rows, [t0, t1, t2, t3], [o0, o1, o2, o3]);
            }
            for (tok, y_row) in x_tiles
                .remainder()
                .chunks_exact(cols)
                .zip(y_tiles.into_remainder().chunks_exact_mut(rows))
            {
                if let Some(quad) = y_row.get_mut(r_base..).and_then(<[i32]>::first_chunk_mut::<TILE>) {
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
                        let vx = load(xc);
                        let (vx_lo, vx_hi) = (low(vx), high(vx));
                        a0 = chunk(a0, vx_lo, vx_hi, load(c0));
                        a1 = chunk(a1, vx_lo, vx_hi, load(c1));
                        a2 = chunk(a2, vx_lo, vx_hi, load(c2));
                        a3 = chunk(a3, vx_lo, vx_hi, load(c3));
                    }
                    *quad = [a0, a1, a2, a3].map(|sum| _mm512_reduce_add_epi32(sum));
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
// Attention: sixteen independent binary32 outputs per register.
// ---------------------------------------------------------------------------

/// Binary32 lanes of a ZMM register.
pub(crate) const LANES: usize = 16;

/// Registers of keys one pass over a query's coordinates carries: 128 keys.
pub(crate) const KEY_REGS: usize = 8;

/// Registers of coordinates one pass over the values carries: 64.
pub(crate) const DIM_REGS: usize = 4;

/// Outputs processed per full key block.
const KEY_BLOCK_OUTPUTS: usize = KEY_REGS * LANES;

/// Outputs processed per full coordinate block.
const DIM_BLOCK_OUTPUTS: usize = DIM_REGS * LANES;

/// The mask of the first `n` binary32 lanes: `0` for `n == 0`, all sixteen
/// for `n >= 16`. No shift overflows.
pub(crate) fn mask16(n: usize) -> __mmask16 {
    match u32::try_from(n) {
        Ok(bits) if n < LANES => !u16::MAX.checked_shl(bits).unwrap_or(0),
        _ => u16::MAX,
    }
}

kernel! {
    /// The sixteen values of `c`, by one unaligned load.
    fn load16(c: &[f32; LANES]) -> __m512 {
        // SAFETY: `c` is exactly sixteen binary32 values; the load reads
        // those 64 bytes and an unaligned address is permitted.
        unsafe { _mm512_loadu_ps(c.as_ptr()) }
    }
}

kernel! {
    /// Store all sixteen lanes of `v` into `c`.
    fn store16(c: &mut [f32; LANES], v: __m512) {
        // SAFETY: `c` is exactly sixteen binary32 values, exclusively
        // borrowed; the store writes those 64 bytes, at any alignment.
        unsafe { _mm512_storeu_ps(c.as_mut_ptr(), v) }
    }
}

kernel! {
    /// The first `min(src.len(), 16)` values of `src`; the rest are zero
    /// and are not read.
    fn load_part(src: &[f32]) -> __m512 {
        // SAFETY: the mask enables lanes 0..min(len, 16) only, each inside
        // `src`; a masked load reads no disabled lane (and cannot fault on
        // one), which it zeroes. Unaligned access is permitted.
        unsafe { _mm512_maskz_loadu_ps(mask16(src.len()), src.as_ptr()) }
    }
}

kernel! {
    /// Store the first `min(dst.len(), 16)` lanes of `v` into `dst`;
    /// nothing past `dst` is written.
    fn store_part(dst: &mut [f32], v: __m512) {
        // SAFETY: the mask enables lanes 0..min(len, 16) only, each inside
        // `dst`, which is exclusively borrowed; a masked store writes no
        // disabled lane. Unaligned access is permitted.
        unsafe { _mm512_mask_storeu_ps(dst.as_mut_ptr(), mask16(dst.len()), v) }
    }
}

kernel! {
    /// `acc + (a * b)` in every lane: one `vmulps`, rounded, then one
    /// `vaddps`, rounded. Never a fused multiply-add.
    fn mul_then_add(acc: __m512, a: __m512, b: __m512) -> __m512 {
        _mm512_add_ps(acc, _mm512_mul_ps(a, b))
    }
}

kernel! {
    /// [`mul_then_add`] in the lanes of `k` only, zero elsewhere (not
    /// computed).
    fn mul_then_add_masked(k: __mmask16, acc: __m512, a: __m512, b: __m512) -> __m512 {
        _mm512_maskz_add_ps(k, acc, _mm512_maskz_mul_ps(k, a, b))
    }
}

kernel! {
    /// `R * 16` scores from the key at offset `at` of every coordinate row,
    /// and the 0 to 15 of `tail` after them, in one pass over the query's
    /// coordinates: lane `l` of register `r` is key `at + 16r + l`, the
    /// tail's lanes the keys after the last register (its load masked to
    /// them, its arithmetic zero-masked), each accumulating
    /// `acc + q[d] * row_d[key]` over ascending `d` from +0, then `* scale`.
    /// `rows` yields coordinate `d`'s row from the window's first key; the
    /// caller checked every row holds the window.
    fn score_regs<const R: usize>(
        q: &[f32],
        rows: core::slice::Chunks<'_, f32>,
        at: usize,
        factor: __m512,
        dst: &mut [[f32; LANES]; R],
        tail: &mut [f32],
    ) {
        let n = tail.len();
        let k = mask16(n);
        let mut acc = [_mm512_setzero_ps(); R];
        let mut acc_tail = _mm512_setzero_ps();
        for (qd, row) in q.iter().zip(rows) {
            let Some((keys, rest)) = row.get(at..).map(<[f32]>::as_chunks::<LANES>) else {
                return;
            };
            let qv = _mm512_set1_ps(*qd);
            // A whole array of `R` registers: a constant trip count, so the
            // accumulators stay in registers.
            let Some(regs) = keys.first_chunk::<R>() else {
                return;
            };
            for (a, c) in acc.iter_mut().zip(regs) {
                *a = mul_then_add(*a, qv, load16(c));
            }
            if n > 0 {
                let Some(part) = keys
                    .get(R..)
                    .and_then(<[[f32; LANES]]>::first)
                    .map_or(rest, |c| c.as_slice())
                    .get(..n)
                else {
                    return;
                };
                acc_tail = mul_then_add_masked(k, acc_tail, qv, load_part(part));
            }
        }
        for (o, a) in dst.iter_mut().zip(acc) {
            store16(o, _mm512_mul_ps(a, factor));
        }
        if n > 0 {
            store_part(tail, _mm512_maskz_mul_ps(k, acc_tail, factor));
        }
    }
}

/// `$run::<R>` over the first `R` registers of `$regs` for `R =
/// $regs.len()`, 0 to 7: the last pass's registers, by their count.
macro_rules! by_count {
    ($regs:expr, $run:ident, $($arg:expr),*; $tail:expr) => {
        match $regs.len() {
            0 => $run::<0>($($arg),*, &mut [], $tail),
            1 => if let Some(r) = $regs.first_chunk_mut::<1>() { $run::<1>($($arg),*, r, $tail) },
            2 => if let Some(r) = $regs.first_chunk_mut::<2>() { $run::<2>($($arg),*, r, $tail) },
            3 => if let Some(r) = $regs.first_chunk_mut::<3>() { $run::<3>($($arg),*, r, $tail) },
            4 => if let Some(r) = $regs.first_chunk_mut::<4>() { $run::<4>($($arg),*, r, $tail) },
            5 => if let Some(r) = $regs.first_chunk_mut::<5>() { $run::<5>($($arg),*, r, $tail) },
            6 => if let Some(r) = $regs.first_chunk_mut::<6>() { $run::<6>($($arg),*, r, $tail) },
            _ => if let Some(r) = $regs.first_chunk_mut::<7>() { $run::<7>($($arg),*, r, $tail) },
        }
    };
}

kernel! {
    /// [`redeye_model::quant_i8::attn_scores`] sixteen keys per
    /// register: blocks of [`KEY_REGS`] registers, then the 0 to 7
    /// registers and the 0 to 15 keys left in one last pass. The caller
    /// checked the shapes ([`check_attn_scores`]) and that `out` is not
    /// empty.
    pub(crate) fn attn_scores(
        q: &[f32],
        keys_t: &[f32],
        stride: usize,
        first: usize,
        scale: f32,
        out: &mut [f32],
    ) {
        let Some(base) = keys_t.get(first..).filter(|_| stride > 0) else {
            return;
        };
        let factor = _mm512_set1_ps(scale);
        let (regs, tail) = out.as_chunks_mut::<LANES>();
        let (blocks, rest) = regs.as_chunks_mut::<KEY_REGS>();
        let mut at = 0_usize;
        for block in blocks {
            score_regs::<KEY_REGS>(q, base.chunks(stride), at, factor, block, &mut []);
            at = at.saturating_add(KEY_BLOCK_OUTPUTS);
        }
        if !rest.is_empty() || !tail.is_empty() {
            by_count!(rest, score_regs, q, base.chunks(stride), at, factor; tail);
        }
    }
}

kernel! {
    /// `R * 16` coordinates of the weighted sum from coordinate `at`, and
    /// the 0 to 15 of `tail` after them, in one pass over the weights: lane
    /// `l` of register `r` is coordinate `at + 16r + l`, the tail's lanes
    /// the coordinates after the last register (its load masked to them,
    /// its arithmetic zero-masked), each accumulating `acc + w_j * v_j[d]`
    /// over ascending `j` from +0. `rows` yields value `j`'s row from the
    /// window's first value; the caller checked every row holds the head's
    /// coordinates.
    fn sum_regs<const R: usize>(
        weights: &[f32],
        rows: core::slice::Chunks<'_, f32>,
        at: usize,
        dst: &mut [[f32; LANES]; R],
        tail: &mut [f32],
    ) {
        let n = tail.len();
        let k = mask16(n);
        let mut acc = [_mm512_setzero_ps(); R];
        let mut acc_tail = _mm512_setzero_ps();
        for (w, row) in weights.iter().zip(rows) {
            let Some((dims, rest)) = row.get(at..).map(<[f32]>::as_chunks::<LANES>) else {
                return;
            };
            let wv = _mm512_set1_ps(*w);
            // A whole array of `R` registers: a constant trip count, so the
            // accumulators stay in registers.
            let Some(regs) = dims.first_chunk::<R>() else {
                return;
            };
            for (a, c) in acc.iter_mut().zip(regs) {
                *a = mul_then_add(*a, wv, load16(c));
            }
            if n > 0 {
                let Some(part) = dims
                    .get(R..)
                    .and_then(<[[f32; LANES]]>::first)
                    .map_or(rest, |c| c.as_slice())
                    .get(..n)
                else {
                    return;
                };
                acc_tail = mul_then_add_masked(k, acc_tail, wv, load_part(part));
            }
        }
        for (o, a) in dst.iter_mut().zip(acc) {
            store16(o, a);
        }
        if n > 0 {
            store_part(tail, acc_tail);
        }
    }
}

kernel! {
    /// [`redeye_model::quant_i8::attn_weighted_sum`] sixteen
    /// coordinates per register: blocks of [`DIM_REGS`] registers, then the
    /// 0 to 3 registers and the 0 to 15 coordinates left in one last pass,
    /// each pass over every weight. The caller checked the shapes
    /// ([`check_attn_weighted_sum`]) and that `weights` is not empty.
    pub(crate) fn attn_weighted_sum(
        weights: &[f32],
        values: &[f32],
        stride: usize,
        first: usize,
        out: &mut [f32],
    ) {
        let Some(base) = first
            .checked_mul(stride)
            .and_then(|start| values.get(start..))
            .filter(|_| stride > 0)
        else {
            return;
        };
        let (regs, tail) = out.as_chunks_mut::<LANES>();
        let (blocks, rest) = regs.as_chunks_mut::<DIM_REGS>();
        let mut at = 0_usize;
        for block in blocks {
            sum_regs::<DIM_REGS>(weights, base.chunks(stride), at, block, &mut []);
            at = at.saturating_add(DIM_BLOCK_OUTPUTS);
        }
        if !rest.is_empty() || !tail.is_empty() {
            by_count!(rest, sum_regs, weights, base.chunks(stride), at; tail);
        }
    }
}

/// The AVX-512BW Q8 backend: dispatch's proof for this processor. It holds
/// no prepared state; any [`Q8Matrix`] runs through it as stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Avx512Q8 {
    admitted: Admitted,
}

impl Avx512Q8 {
    /// Admit this processor ([`dispatch::admit`]: CPUID and XCR0,
    /// [`dispatch::REQUIREMENTS`]).
    ///
    /// # Errors
    ///
    /// `KernelUnavailable(FeatureMissing)` naming the first missing feature.
    pub fn new() -> Result<Avx512Q8, Refusal> {
        Ok(Avx512Q8::from_admitted(dispatch::admit()?))
    }

    /// The backend under an admission already made.
    #[must_use]
    pub const fn from_admitted(admitted: Admitted) -> Avx512Q8 {
        Avx512Q8 { admitted }
    }

    /// The admission this backend runs under.
    #[must_use]
    pub fn admitted(&self) -> Admitted {
        self.admitted
    }
}

// Every call below into a kernel is `unsafe` only because the kernels are
// compiled with `avx512f,avx512bw`: `self.admitted` is dispatch's proof, read
// from this processor, that CPUID reports those features (and all Rust
// implies by them) and XCR0 has their register state enabled. Each method
// checks the operands' lengths against the seam's contract first.
impl Q8Kernels for Avx512Q8 {
    fn name(&self) -> &'static str {
        "avx512bw-q8"
    }

    fn enter(&self) -> Result<(), EncoderError> {
        dispatch::mxcsr_admits(dispatch::read_mxcsr(self.admitted)).map_err(EncoderError::Kernel)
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
        // checked; every load is masked to its chunk of `a` or `b`.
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
        // SAFETY: admitted (see above); `xq` is `seq * cols`, `weights` is
        // `rows * cols`, `acc` is `seq * rows`, and `cols <= Q8_COLS_MAX`.
        unsafe { matmat_bw(m.weights(), rows, cols, xq, seq, acc) };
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
        unsafe { matmat_bw(sub_w, row_count, cols, xq, seq, acc) };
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
        // every coordinate row is inside `keys_t` (checked), and each load
        // reads one whole sixteen-value array of a row or is masked to it.
        unsafe { attn_scores(q, keys_t, stride, first, scale, out) };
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
        // SAFETY: admitted (see above), MXCSR the profile's; every value's
        // coordinates are inside `values` (checked), and each load reads one
        // whole sixteen-value array of a row or is masked to it.
        unsafe { attn_weighted_sum(weights, values, stride, first, out) };
        Ok(())
    }

    fn silu_mul_slice(&self, gate: &mut [f32], up: &[f32]) -> Result<(), EncoderError> {
        self.enter()?;
        if gate.len() != up.len() {
            return Err(EncoderError::Shape);
        }
        // SAFETY: admitted (AVX-512F + BW) and MXCSR checked above.
        unsafe { q8_avx512_elem::silu_mul_avx512(gate, up) }.map_err(EncoderError::Primitive)
    }

    fn softmax_slice(&self, scores: &mut [f32]) -> Result<(), EncoderError> {
        self.enter()?;
        // SAFETY: admitted (AVX-512F + BW) and MXCSR checked above.
        unsafe { q8_avx512_elem::softmax_avx512(scores) }.map_err(EncoderError::Primitive)
    }
}
