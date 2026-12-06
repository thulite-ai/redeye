//! Certified 0-ULP AVX-512F elementwise kernels for the encoder's `Q8Kernels`
//! seam: 8-lane `exp8_certified`, `silu_mul_avx512`, and `softmax_avx512`.
//!
//! # Exact 0-ULP proof vs `redeye_model::prim::{exp, silu}` and `ops::softmax`
//!
//! [`exp8_certified`] computes stage one of `prim::exp` (binary64 range
//! reduction and degree-5 Taylor polynomial) across eight `f64` lanes in
//! parallel using pure AVX-512F (unfused `mul_pd`/`add_pd`/`sub_pd`, table
//! gather over `EXP2_SIXTYFOURTHS`, exact power-of-two scaling).
//! For every lane with `|x| < 87.0` and `x != 0.0`, `e^x` is guaranteed to be a
//! strictly normal positive binary32 (`2^-126 < e^x < 2^127`). The AVX-512F
//! stage-1 sequence executes the exact same unfused binary64 operations as
//! `prim::exp` stage 1 against the shared `prim::EXP2_SIXTYFOURTHS` table,
//! yielding bit-identical `hi` bits, while enforcing a stricter midpoint
//! certification margin (`|(bits & 0x1fff_ffff) - 0x1000_0000| > 4096`, >4x
//! over the `< 1025` `f64`-ULP error bound). Every uncertified lane (zeros,
//! overflows/underflows, NaNs, or values near a binary32 rounding midpoint —
//! fewer than 1 in 65,000 normal floats) falls back to scalar `prim::exp`,
//! guaranteeing bit-for-bit identity for all 2^32 `f32` inputs (subnormal
//! inputs with `0 < |x| < 87.0` evaluate on the normal vector path cleanly
//! because `e^x` is `1.0` to binary32 precision).

use core::arch::x86_64::{
    __m256, __m512, __m512d, _CMP_LT_OQ, _CMP_NEQ_OQ, _mm256_loadu_ps, _mm256_storeu_ps,
    _mm512_abs_epi64, _mm512_add_epi64, _mm512_add_pd, _mm512_add_ps, _mm512_and_si512,
    _mm512_castpd_si512, _mm512_castsi512_pd, _mm512_cmp_pd_mask, _mm512_cmpgt_epi64_mask,
    _mm512_cvtepi64_epi32, _mm512_cvtpd_ps, _mm512_cvtps_pd, _mm512_div_ps, _mm512_i32gather_pd,
    _mm512_loadu_ps, _mm512_mask_storeu_ps, _mm512_maskz_div_ps, _mm512_maskz_loadu_ps,
    _mm512_mul_pd, _mm512_mul_ps, _mm512_set1_epi64, _mm512_set1_pd, _mm512_set1_ps,
    _mm512_slli_epi64, _mm512_srai_epi64, _mm512_storeu_ps, _mm512_sub_epi64, _mm512_sub_pd,
};

use redeye_model::prim::{self, EXP2_SIXTYFOURTHS};
use redeye_model::refusal::Refusal;

use super::q8_avx512::{LANES, mask16};

const EXP_LANES: usize = 8;

const INV_LN2_64: f64 = f64::from_bits(0x3ff7_1547_652b_82fe) * 64.0;
const LN2_64_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000) / 64.0;
const LN2_64_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76) / 64.0;
const ROUND_SHIFT: f64 = f64::from_bits(0x4338_0000_0000_0000);
const C2: f64 = f64::from_bits(0x3fe0_0000_0000_0000);
const C3: f64 = f64::from_bits(0x3fc5_5555_5555_5555);
const C4: f64 = f64::from_bits(0x3fa5_5555_5555_5555);
const C5: f64 = f64::from_bits(0x3f81_1111_1111_1111);

/// Safe normal range for binary32 `e^x` (`e^-87 > f32::MIN_POSITIVE`, `e^87 < f32::MAX`).
const SAFE_ABS_X: f64 = 87.0;

/// Minimum `f64` ULP distance from the binary32 rounding midpoint (`0x1000_0000`)
/// to certify stage-1 `hi as f32` without calling scalar `prim::exp` (>4x margin).
const MIDPOINT_MARGIN: i64 = 4096;

macro_rules! elem_kernel {
    ($($item:tt)*) => {
        #[target_feature(enable = "avx512f,avx512bw")]
        $($item)*
    };
}

elem_kernel! {
    #[inline]
    fn load8(src: &[f32; EXP_LANES]) -> __m256 {
        // SAFETY: `src` is exactly 8 `f32` (32 bytes); unaligned load is permitted.
        unsafe { _mm256_loadu_ps(src.as_ptr()) }
    }
}

elem_kernel! {
    #[inline]
    fn store8(dst: &mut [f32; EXP_LANES], v: __m256) {
        // SAFETY: `dst` is exactly 8 `f32` (32 bytes), exclusively borrowed.
        unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), v) }
    }
}

elem_kernel! {
    #[inline]
    fn load16(src: &[f32; LANES]) -> __m512 {
        // SAFETY: `src` is exactly 16 `f32` (64 bytes); unaligned load is permitted.
        unsafe { _mm512_loadu_ps(src.as_ptr()) }
    }
}

elem_kernel! {
    #[inline]
    fn store16(dst: &mut [f32; LANES], v: __m512) {
        // SAFETY: `dst` is exactly 16 `f32` (64 bytes), exclusively borrowed.
        unsafe { _mm512_storeu_ps(dst.as_mut_ptr(), v) }
    }
}

elem_kernel! {
    /// Core 8-lane certified `exp`, returning `(results, fallback_mask)` where bit
    /// `i` of `fallback_mask` is set iff lane `i` fell back to scalar `prim::exp`.
    fn exp8_certified_inner(x: &[f32; EXP_LANES]) -> Result<([f32; EXP_LANES], u8), Refusal> {
        let xf: __m512d = _mm512_cvtps_pd(load8(x));

        // Mask lanes strictly inside safe normal range: `|x| < 87.0 && x != 0.0`.
        let abs_x = _mm512_castsi512_pd(_mm512_and_si512(
            _mm512_castpd_si512(xf),
            _mm512_set1_epi64(i64::MAX),
        ));
        let in_range = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(abs_x, _mm512_set1_pd(SAFE_ABS_X));
        let non_zero = _mm512_cmp_pd_mask::<_CMP_NEQ_OQ>(xf, _mm512_set1_pd(0.0));
        let range_ok = in_range & non_zero;

        // `k = nearest_even(xf * INV_LN2_64)`
        let rshift = _mm512_set1_pd(ROUND_SHIFT);
        let s = _mm512_add_pd(_mm512_mul_pd(xf, _mm512_set1_pd(INV_LN2_64)), rshift);
        let kf = _mm512_sub_pd(s, rshift);
        let s_bits = _mm512_castpd_si512(s);

        // `r = (xf - kf * LN2_64_HI) - kf * LN2_64_LO` (strictly unfused).
        let r = _mm512_sub_pd(
            _mm512_sub_pd(xf, _mm512_mul_pd(kf, _mm512_set1_pd(LN2_64_HI))),
            _mm512_mul_pd(kf, _mm512_set1_pd(LN2_64_LO)),
        );
        let r2 = _mm512_mul_pd(r, r);
        let poly_lo = _mm512_add_pd(_mm512_set1_pd(C2), _mm512_mul_pd(r, _mm512_set1_pd(C3)));
        let poly_hi = _mm512_add_pd(_mm512_set1_pd(C4), _mm512_mul_pd(r, _mm512_set1_pd(C5)));
        let expm1 = _mm512_add_pd(
            r,
            _mm512_mul_pd(r2, _mm512_add_pd(poly_lo, _mm512_mul_pd(r2, poly_hi))),
        );

        // `j = k & 63` in `[0, 63]` for every lane regardless of input value.
        let j64 = _mm512_and_si512(s_bits, _mm512_set1_epi64(63));
        let j32 = _mm512_cvtepi64_epi32(j64);
        // SAFETY: every lane of `j32` is masked with `63`, so `0 <= j < 64`,
        // inside `EXP2_SIXTYFOURTHS: [f64; 64]`; scale is `8` bytes per `f64`.
        let table = unsafe { _mm512_i32gather_pd::<8>(j32, EXP2_SIXTYFOURTHS.as_ptr()) };

        // Sign-extend low 32 bits of `s_bits` to `i64` (`k`), shift right by 6 (`m`),
        // add 1023, shift left by 52 -> `pow2(k >> 6)`.
        let k_sext = _mm512_srai_epi64::<32>(_mm512_slli_epi64::<32>(s_bits));
        let m = _mm512_srai_epi64::<6>(k_sext);
        let p2_bits = _mm512_slli_epi64::<52>(_mm512_add_epi64(m, _mm512_set1_epi64(1023)));
        let p2 = _mm512_castsi512_pd(p2_bits);

        let scaled = _mm512_mul_pd(table, p2);
        let hi = _mm512_add_pd(scaled, _mm512_mul_pd(scaled, expm1));

        // Ziv midpoint certification check: `|(hi_bits & 0x1fff_ffff) - 0x1000_0000| > 4096`.
        let hi_bits = _mm512_castpd_si512(hi);
        let low29 = _mm512_and_si512(hi_bits, _mm512_set1_epi64(0x1fff_ffff));
        let dist = _mm512_abs_epi64(_mm512_sub_epi64(low29, _mm512_set1_epi64(0x1000_0000)));
        let mid_ok = _mm512_cmpgt_epi64_mask(dist, _mm512_set1_epi64(MIDPOINT_MARGIN));

        let ok = range_ok & mid_ok;
        let mut out = [0.0_f32; EXP_LANES];
        store8(&mut out, _mm512_cvtpd_ps(hi));

        if ok != 0xff {
            const LANE_BITS: [u8; EXP_LANES] = [1, 2, 4, 8, 16, 32, 64, 128];
            for ((slot, &xv), bit) in out.iter_mut().zip(x.iter()).zip(LANE_BITS) {
                if (ok & bit) == 0 {
                    *slot = prim::exp(xv)?;
                }
            }
        }
        Ok((out, !ok))
    }
}

elem_kernel! {
    /// Eight exact, correctly rounded `prim::exp` values via 8-lane AVX-512F
    /// binary64 stage-1 + Ziv midpoint certification, with per-lane fallback to
    /// scalar `prim::exp` on any uncertified lane.
    pub(crate) fn exp8_certified(x: &[f32; EXP_LANES]) -> Result<[f32; EXP_LANES], Refusal> {
        Ok(exp8_certified_inner(x)?.0)
    }
}

#[cfg(test)]
elem_kernel! {
    /// Test-only witness returning both the 8 exact `exp` values and the
    /// bitmask of lanes that deferred to scalar `prim::exp`.
    pub(crate) fn exp8_certified_with_fallback_mask(
        x: &[f32; EXP_LANES],
    ) -> Result<([f32; EXP_LANES], u8), Refusal> {
        exp8_certified_inner(x)
    }
}

elem_kernel! {
    /// Elementwise `gate[i] = prim::silu(gate[i]) * up[i]`, 0-ULP identical to
    /// the scalar `prim::silu` loop (`x / (1.0 + exp(-x)) * u`).
    #[allow(
        clippy::arithmetic_side_effects,
        reason = "binary32 negation and multiply match the scalar profile sequence"
    )]
    pub(crate) fn silu_mul_avx512(gate: &mut [f32], up: &[f32]) -> Result<(), Refusal> {
        let one = _mm512_set1_ps(1.0);
        let (g_chunks, g_tail) = gate.as_chunks_mut::<LANES>();
        let (u_chunks, u_tail) = up.as_chunks::<LANES>();
        for (gc, uc) in g_chunks.iter_mut().zip(u_chunks.iter()) {
            let neg_lo = [
                -gc[0], -gc[1], -gc[2], -gc[3], -gc[4], -gc[5], -gc[6], -gc[7],
            ];
            let neg_hi = [
                -gc[8], -gc[9], -gc[10], -gc[11], -gc[12], -gc[13], -gc[14], -gc[15],
            ];
            let e_lo = exp8_certified(&neg_lo)?;
            let e_hi = exp8_certified(&neg_hi)?;
            let e_all: [f32; LANES] = [
                e_lo[0], e_lo[1], e_lo[2], e_lo[3], e_lo[4], e_lo[5], e_lo[6], e_lo[7],
                e_hi[0], e_hi[1], e_hi[2], e_hi[3], e_hi[4], e_hi[5], e_hi[6], e_hi[7],
            ];
            let gv = load16(gc);
            let ev = load16(&e_all);
            let uv = load16(uc);
            let silu = _mm512_div_ps(gv, _mm512_add_ps(one, ev));
            store16(gc, _mm512_mul_ps(silu, uv));
        }
        for (g, u) in g_tail.iter_mut().zip(u_tail.iter()) {
            *g = prim::silu(*g)? * u;
        }
        Ok(())
    }
}

elem_kernel! {
    /// Two-pass softmax in place, 0-ULP identical to `ops::softmax`:
    /// first maximum `m`, 8-lane certified `exp(s - m)`, sequential ascending
    /// sum from `+0.0`, then 16-lane AVX-512 division by `sum`.
    #[allow(
        clippy::arithmetic_side_effects,
        reason = "binary32 shift and ascending sum match ops::softmax bit for bit"
    )]
    pub(crate) fn softmax_avx512(scores: &mut [f32]) -> Result<(), Refusal> {
        let mut max: Option<f32> = None;
        for v in scores.iter() {
            if max.is_none_or(|m| *v > m) {
                max = Some(*v);
            }
        }
        let Some(max) = max else { return Ok(()) };
        let mut sum = 0.0_f32;
        let (chunks8, tail8) = scores.as_chunks_mut::<EXP_LANES>();
        for c in chunks8.iter_mut() {
            let shifted = [
                c[0] - max,
                c[1] - max,
                c[2] - max,
                c[3] - max,
                c[4] - max,
                c[5] - max,
                c[6] - max,
                c[7] - max,
            ];
            let exps = exp8_certified(&shifted)?;
            *c = exps;
            for ev in exps {
                sum += ev;
            }
        }
        for v in tail8.iter_mut() {
            let e = prim::exp(*v - max)?;
            *v = e;
            sum += e;
        }
        let total = _mm512_set1_ps(sum);
        let (chunks16, tail16) = scores.as_chunks_mut::<LANES>();
        for c in chunks16.iter_mut() {
            store16(c, _mm512_div_ps(load16(c), total));
        }
        if !tail16.is_empty() {
            let k = mask16(tail16.len());
            // SAFETY: masked load and masked store touch only `0..tail16.len()`.
            unsafe {
                let v = _mm512_maskz_loadu_ps(k, tail16.as_ptr());
                _mm512_mask_storeu_ps(tail16.as_mut_ptr(), k, _mm512_maskz_div_ps(k, v, total));
            }
        }
        Ok(())
    }
}
