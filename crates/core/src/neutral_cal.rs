//! Zero-float deterministic `Q16` / `Q24` / `u64` `K`-way neutral-anchor
//! debiasing, dual-pass `--verify-order` symmetrization, `T >= 1.0`
//! (`never_sharpening`) temperature scaling, ordinal rubric expected scoring,
//! and canonical `redeye-decide-v2` / `redeye-receipt-v1` commitment metadata.
//!
//! `no_std` plus `alloc`, `#![forbid(unsafe_code)]`,
//! `#![deny(clippy::float_arithmetic)]`, zero external dependencies. Reuses
//! [`crate::hash::sha256`] for FIPS 180-4 SHA-256 commitments.
//!
//! # Guarantees
//!
//! * **0-LSB cross-language parity**: exact integer arithmetic with symmetric
//!   tie-breaking ([`div_round_sym`]) and associative `u64` / `i128` reductions
//!   eliminates floating-point rounding drift across architectures.
//! * **0-LSB reversal invariance**: physically reversing an option list yields
//!   bit-identical aligned probabilities, margins, top-option deltas, rubric
//!   expected scores, and decisions.
//! * **Fail-closed safety invariants**: enforces `1 <= beta_q16 <= 65_536`
//!   (`T >= 1.0`, never sharpening), exact antisymmetry
//!   `slot_bias_odd_q16[K - 1 - s] == -slot_bias_odd_q16[s]`, strict
//!   tie-rejecting [`strict_argmax_i32`], and checked integer bounds.
//!
//! ```
//! use redeye_core::neutral_cal::{
//!     CalibrationConfigQ16, CalibrationReceiptMeta, DecideParamsQ16, DecisionQ16, Q16_ONE,
//!     fit_neutral_debiasing_q16, score_verify_order_q16,
//! };
//!
//! let anchors_fwd = [[12_000_i32, -4_000, -8_000], [10_000, -2_000, -8_000]];
//! let anchors_rev = [[-6_000_i32, -4_000, 10_000], [-8_000, -2_000, 10_000]];
//! let debias = fit_neutral_debiasing_q16(&anchors_fwd, &anchors_rev, Some(2)).expect("fit");
//! let params = DecideParamsQ16::new(43_691, 0, Q16_ONE).expect("params");
//! let cfg = CalibrationConfigQ16::from_neutral_debiasing(&debias, params).expect("cfg");
//!
//! let res = score_verify_order_q16(
//!     &[220_000, -80_000, -140_000],
//!     &[210_000, -75_000, -135_000],
//!     &cfg,
//!     None,
//! )
//! .expect("score");
//! assert_eq!(res.decision, DecisionQ16::Selected(0));
//! assert!(res.order_consistent);
//!
//! let meta = CalibrationReceiptMeta::from_verify_order(&cfg, &res).expect("receipt");
//! assert!(meta.verify_digest());
//! ```

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};

use crate::hash::sha256::{Sha256, sha256};

// ---------------------------------------------------------------------------
// Fixed-point Q16 / Q24 / ppm constants
// ---------------------------------------------------------------------------

/// Binary fractional bit shift for `Q16` fixed-point values (`1.0 == 65_536`).
pub const Q16_SHIFT: u32 = 16;

/// `1.0` in signed `Q16` fixed-point (`65_536`).
pub const Q16_ONE: i32 = 1 << Q16_SHIFT;

/// `1.0` in unsigned `Q16` fixed-point (`65_536`).
pub const Q16_ONE_U32: u32 = 1 << Q16_SHIFT;

/// Binary fractional bit shift for `Q24` fixed-point exponentials (`1.0 == 16_777_216`).
pub const Q24_SHIFT: u32 = 24;

/// `1.0` in signed `Q24` fixed-point (`16_777_216`).
pub const Q24_ONE: i64 = 1 << Q24_SHIFT;

/// `1.0` in unsigned `Q24` fixed-point (`16_777_216`).
pub const Q24_ONE_U64: u64 = 1 << Q24_SHIFT;

/// `round(ln(2) * 2^24)` in `Q24` fixed-point.
pub const LN2_Q24: i64 = 11_629_080;

/// Parts-per-million probability denominator (`1_000_000`) as `u32`.
pub const PPM_SCALE: u32 = 1_000_000;

/// Parts-per-million probability denominator (`1_000_000`) as `u64`.
pub const PPM_SCALE_U64: u64 = 1_000_000;

/// Underflow cutoff for `exp(x)` in `Q16`: inputs `<= -18.0` return `0` in `Q24`.
pub const EXP_UNDERFLOW_CUTOFF_Q16: i64 = -18 * (Q16_ONE as i64);

/// Degree-6 Taylor coefficient `round(2^24 / 6!)` for `exp(r)` on `|r| <= ln(2)/2`.
pub const EXP_C6_Q24: i64 = 23_302;
/// Degree-5 Taylor coefficient `round(2^24 / 5!)`.
pub const EXP_C5_Q24: i64 = 139_810;
/// Degree-4 Taylor coefficient `round(2^24 / 4!)`.
pub const EXP_C4_Q24: i64 = 699_051;
/// Degree-3 Taylor coefficient `round(2^24 / 3!)`.
pub const EXP_C3_Q24: i64 = 2_796_203;
/// Degree-2 Taylor coefficient `round(2^24 / 2!)`.
pub const EXP_C2_Q24: i64 = 8_388_608;
/// Degree-1 Taylor coefficient `round(2^24 / 1!)`.
pub const EXP_C1_Q24: i64 = 16_777_216;
/// Degree-0 Taylor coefficient `round(2^24 / 0!)`.
pub const EXP_C0_Q24: i64 = 16_777_216;

/// Calibration schema identifier for `K`-way neutral-anchor `Q16` scoring.
pub const SCHEMA_DECIDE_V2: &str = "redeye-decide-v2";

/// Parent receipt schema identifier for Redeye 0-ULP / 0-LSB reproducibility certificates.
pub const SCHEMA_RECEIPT_V1: &str = "redeye-receipt-v1";

/// Numeric schema version for `redeye-decide-v2` calibration metadata.
pub const CALIBRATION_RECEIPT_VERSION: u32 = 2;

/// Domain-separation prefix for [`CalibrationConfigQ16::config_digest_sha256`].
pub const CONFIG_COMMITMENT_DOMAIN: &[u8] = b"REDEYE-DECIDE-V2-CAL-CONFIG-V1\0";

/// Domain-separation prefix for [`CalibrationReceiptMeta::receipt_digest`].
pub const RECEIPT_COMMITMENT_DOMAIN: &[u8] = b"REDEYE-DECIDE-V2-CAL-RECEIPT-V1\0";

// ---------------------------------------------------------------------------
// Error enum
// ---------------------------------------------------------------------------

/// Fail-closed validation or arithmetic error during calibration fitting or scoring.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CalibrationError {
    /// Neutral anchor set was empty.
    EmptyAnchors,
    /// Option count must be at least 2 (empty or singleton option lists fail closed).
    InvalidOptionCount,
    /// Two slices that must share the same length did not match.
    LengthMismatch,
    /// Configured `abstain_idx` was out of bounds (`>= option_count`).
    InvalidAbstainIndex,
    /// `never_sharpening` violated: `beta_q16` must lie in `1..=65536` (`T >= 1.0`).
    NeverSharpeningViolated,
    /// `delta_max_q16` must be non-negative (`>= 0`).
    InvalidDeltaMax,
    /// Probability threshold in ppm must lie in `0..=1_000_000`.
    InvalidProbabilityThreshold,
    /// Calibrated logit margin threshold `min_margin_q16` must be non-negative (`>= 0`).
    InvalidMarginThreshold,
    /// `slot_bias_odd_q16` violated exact antisymmetry `p[K - 1 - s] == -p[s]`.
    NonAntisymmetricSlotBias,
    /// Division denominator must be strictly positive (`> 0`).
    InvalidDenominator,
    /// Probability vector summed to zero.
    ZeroProbabilityMass,
    /// Signed/unsigned integer overflow prevented silent wraparound.
    Overflow,
}

impl fmt::Display for CalibrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::EmptyAnchors => "neutral anchor list must be non-empty",
            Self::InvalidOptionCount => "option count must be at least 2",
            Self::LengthMismatch => "mismatched slice lengths",
            Self::InvalidAbstainIndex => "abstain_idx out of bounds",
            Self::NeverSharpeningViolated => {
                "never_sharpening violated: beta_q16 must be in 1..=65536 (T >= 1.0)"
            }
            Self::InvalidDeltaMax => "delta_max_q16 must be non-negative",
            Self::InvalidProbabilityThreshold => "probability threshold must be in 0..=1_000_000",
            Self::InvalidMarginThreshold => "min_margin_q16 must be non-negative",
            Self::NonAntisymmetricSlotBias => {
                "slot_bias_odd_q16 must satisfy exact antisymmetry p[K - 1 - s] == -p[s]"
            }
            Self::InvalidDenominator => "division denominator must be strictly positive",
            Self::ZeroProbabilityMass => "probability mass summed to zero",
            Self::Overflow => "fixed-point integer overflow",
        };
        f.write_str(msg)
    }
}

impl core::error::Error for CalibrationError {}

// ---------------------------------------------------------------------------
// Exact Q16 / Q24 / u64 fixed-point primitives
// ---------------------------------------------------------------------------

/// Exact symmetric tie-breaking integer division in `i128` (round half away
/// from zero): `div_round_sym_i128(-a, b) == -div_round_sym_i128(a, b)` for
/// every `b > 0`.
#[allow(
    clippy::integer_division,
    reason = "exact integer rounding division over verified positive denominator"
)]
fn div_round_sym_i128(num: i128, den: i128) -> Result<i128, CalibrationError> {
    if den <= 0 {
        return Err(CalibrationError::InvalidDenominator);
    }
    let half = den >> 1;
    if num >= 0 {
        let biased = num.checked_add(half).ok_or(CalibrationError::Overflow)?;
        biased.checked_div(den).ok_or(CalibrationError::Overflow)
    } else {
        let abs_num = num.checked_neg().ok_or(CalibrationError::Overflow)?;
        let biased = abs_num
            .checked_add(half)
            .ok_or(CalibrationError::Overflow)?;
        let q = biased.checked_div(den).ok_or(CalibrationError::Overflow)?;
        q.checked_neg().ok_or(CalibrationError::Overflow)
    }
}

/// Exact symmetric tie-breaking integer division (round half away from zero):
/// `div_round_sym(-a, b) == -div_round_sym(a, b)` for every `b > 0` and
/// `a != i64::MIN`.
///
/// Internally widens to `i128` so `num + (den >> 1)` and `-num` cannot overflow
/// for any `i64` inputs.
///
/// # Errors
///
/// Returns [`CalibrationError::InvalidDenominator`] if `den <= 0`, or
/// [`CalibrationError::Overflow`] if the quotient does not fit in `i64`.
pub fn div_round_sym(num: i64, den: i64) -> Result<i64, CalibrationError> {
    let q = div_round_sym_i128(i128::from(num), i128::from(den))?;
    i64::try_from(q).map_err(|_| CalibrationError::Overflow)
}

/// Multiply two signed `Q16` integers with symmetric rounding, returning `Q16` `i32`.
///
/// # Errors
///
/// Returns [`CalibrationError::Overflow`] if the rounded product falls outside
/// `i32::MIN..=i32::MAX`.
pub fn mul_q16(a_q16: i32, b_q16: i32) -> Result<i32, CalibrationError> {
    let prod = i64::from(a_q16)
        .checked_mul(i64::from(b_q16))
        .ok_or(CalibrationError::Overflow)?;
    let q = div_round_sym(prod, i64::from(Q16_ONE))?;
    i32::try_from(q).map_err(|_| CalibrationError::Overflow)
}

/// Multiply a wide `i64` `Q16` value by a signed `Q16` factor with symmetric
/// rounding, returning `Q16` `i32`.
fn mul_q16_i64(a_q16: i64, b_q16: i32) -> Result<i32, CalibrationError> {
    let prod = i128::from(a_q16)
        .checked_mul(i128::from(b_q16))
        .ok_or(CalibrationError::Overflow)?;
    let q = div_round_sym_i128(prod, i128::from(Q16_ONE))?;
    i32::try_from(q).map_err(|_| CalibrationError::Overflow)
}

/// Multiply two signed `Q24` integers with symmetric rounding, returning `Q24` `i64`.
///
/// # Errors
///
/// Returns [`CalibrationError::Overflow`] if the rounded product falls outside
/// `i64::MIN..=i64::MAX`.
pub fn mul_q24(a_q24: i64, b_q24: i64) -> Result<i64, CalibrationError> {
    let prod = i128::from(a_q24)
        .checked_mul(i128::from(b_q24))
        .ok_or(CalibrationError::Overflow)?;
    let q = div_round_sym_i128(prod, i128::from(Q24_ONE))?;
    i64::try_from(q).map_err(|_| CalibrationError::Overflow)
}

/// Subtract the symmetrically rounded mean logit from `z_q16` so every pass
/// lives in a deterministic zero-sum gauge.
///
/// Uses an exact associative `i128` sum so centering is 0-LSB
/// permutation-invariant.
///
/// # Errors
///
/// Returns [`CalibrationError::InvalidOptionCount`] if `z_q16` is empty, or
/// [`CalibrationError::Overflow`] if `z_q16[i] - mean_q16` overflows `i32`.
pub fn center_logits_q16(z_q16: &[i32]) -> Result<Vec<i32>, CalibrationError> {
    if z_q16.is_empty() {
        return Err(CalibrationError::InvalidOptionCount);
    }
    let mut total: i128 = 0;
    for &v in z_q16 {
        total = total
            .checked_add(i128::from(v))
            .ok_or(CalibrationError::Overflow)?;
    }
    let k_i128 = i128::try_from(z_q16.len()).map_err(|_| CalibrationError::Overflow)?;
    let mean_q16 = div_round_sym_i128(total, k_i128)?;

    let mut out = Vec::with_capacity(z_q16.len());
    for &v in z_q16 {
        let centered = i128::from(v)
            .checked_sub(mean_q16)
            .ok_or(CalibrationError::Overflow)?;
        out.push(i32::try_from(centered).map_err(|_| CalibrationError::Overflow)?);
    }
    Ok(out)
}

/// Pure integer `no_std` `exp(x)` for `x <= 0`: `Q16` input (`i64`) -> `Q24`
/// output in `0..=2^24`.
///
/// Performs exact range reduction `x = -k * ln(2) + r` with `|r| <= ln(2)/2`,
/// degree-6 Horner evaluation in `Q24`, and rounded right-shift by `k`.
#[must_use]
#[allow(
    clippy::integer_division,
    clippy::arithmetic_side_effects,
    reason = "range-reduced x_q16 is strictly inside (-1_179_648, 0), bounding all intermediates well within i64/u64"
)]
pub fn exp_nonpos_q16_to_q24(x_q16: i64) -> u64 {
    if x_q16 >= 0 {
        return Q24_ONE_U64;
    }
    if x_q16 <= EXP_UNDERFLOW_CUTOFF_Q16 {
        return 0;
    }

    let x_q24 = x_q16 << 8;
    let k = (-x_q24 + (LN2_Q24 >> 1)) / LN2_Q24;
    let r_q24 = x_q24 + k * LN2_Q24;

    let horner_step = |c: i64, acc: i64| -> i64 {
        let prod = i128::from(acc) * i128::from(r_q24);
        let half = i128::from(Q24_ONE) >> 1;
        let scaled = if prod >= 0 {
            (prod + half) / i128::from(Q24_ONE)
        } else {
            -((-prod + half) / i128::from(Q24_ONE))
        };
        c + i64::try_from(scaled).unwrap_or(0)
    };

    let acc = EXP_C6_Q24;
    let acc = horner_step(EXP_C5_Q24, acc);
    let acc = horner_step(EXP_C4_Q24, acc);
    let acc = horner_step(EXP_C3_Q24, acc);
    let acc = horner_step(EXP_C2_Q24, acc);
    let acc = horner_step(EXP_C1_Q24, acc);
    let acc = horner_step(EXP_C0_Q24, acc);

    if acc <= 0 || k >= 25 {
        return 0;
    }
    let acc_u64 = u64::try_from(acc).unwrap_or(0);
    if k == 0 {
        return acc_u64.min(Q24_ONE_U64);
    }
    let shift = u32::try_from(k).unwrap_or(0);
    (acc_u64 + (1_u64 << (shift - 1))) >> shift
}

/// Pure integer softmax returning probabilities in ppm (`0..=1_000_000`),
/// strictly associative and 0-LSB permutation-invariant across option
/// orderings.
///
/// # Errors
///
/// Returns [`CalibrationError::InvalidOptionCount`] if `w_q16` is empty, or
/// [`CalibrationError::Overflow`] if the `u64` exponential sum overflows.
#[allow(
    clippy::integer_division,
    reason = "exact non-negative integer half-up division by positive associative exponential sum"
)]
pub fn softmax_ppm(w_q16: &[i32]) -> Result<Vec<u32>, CalibrationError> {
    let Some(&max_w) = w_q16.iter().max() else {
        return Err(CalibrationError::InvalidOptionCount);
    };

    let mut exps = Vec::with_capacity(w_q16.len());
    let mut total: u64 = 0;
    for &w in w_q16 {
        let diff = i64::from(w)
            .checked_sub(i64::from(max_w))
            .ok_or(CalibrationError::Overflow)?;
        let e = exp_nonpos_q16_to_q24(diff);
        exps.push(e);
        total = total.checked_add(e).ok_or(CalibrationError::Overflow)?;
    }

    if total == 0 {
        return Err(CalibrationError::ZeroProbabilityMass);
    }

    let total_u128 = u128::from(total);
    let half_u128 = u128::from(total >> 1);
    let mut probs = Vec::with_capacity(exps.len());
    for e in exps {
        let num = u128::from(e)
            .checked_mul(u128::from(PPM_SCALE_U64))
            .and_then(|v| v.checked_add(half_u128))
            .ok_or(CalibrationError::Overflow)?;
        let ppm = num
            .checked_div(total_u128)
            .ok_or(CalibrationError::ZeroProbabilityMass)?;
        probs.push(u32::try_from(ppm).map_err(|_| CalibrationError::Overflow)?);
    }
    Ok(probs)
}

/// Exact permutation-invariant integer argmax: returns `None` on empty input or
/// any exact top-1 tie.
#[must_use]
pub fn strict_argmax_i32(v: &[i32]) -> Option<usize> {
    let mut iter = v.iter().enumerate();
    let (mut best_i, &first_v) = iter.next()?;
    let mut best_v = first_v;
    let mut tied = false;

    for (i, &val) in iter {
        match val.cmp(&best_v) {
            core::cmp::Ordering::Greater => {
                best_v = val;
                best_i = i;
                tied = false;
            }
            core::cmp::Ordering::Equal => {
                tied = true;
            }
            core::cmp::Ordering::Less => {}
        }
    }

    if tied { None } else { Some(best_i) }
}

/// Exact integer expected score in `Q16` for an ordinal rubric:
/// `round_sym(sum_i (probs_ppm[i] * rubric_scores_q16[i]) / sum_i probs_ppm[i])`.
///
/// Strictly associative (`i128` numerator and denominator) so reversing or
/// permuting `(probs_ppm, rubric_scores_q16)` together is 0-LSB bit-identical.
/// Normalizing by `sum(probs_ppm)` preserves convex-hull bounds even when
/// independent ppm rounding shifts `sum(probs_ppm)` by `±1..±K/2` ppm.
///
/// # Errors
///
/// Returns [`CalibrationError::InvalidOptionCount`] if inputs are empty,
/// [`CalibrationError::LengthMismatch`] if slice lengths differ,
/// [`CalibrationError::ZeroProbabilityMass`] if `sum(probs_ppm) == 0`, or
/// [`CalibrationError::Overflow`] on arithmetic overflow.
pub fn rubric_expected_score_q16(
    probs_ppm: &[u32],
    rubric_scores_q16: &[i32],
) -> Result<i32, CalibrationError> {
    if probs_ppm.is_empty() {
        return Err(CalibrationError::InvalidOptionCount);
    }
    if probs_ppm.len() != rubric_scores_q16.len() {
        return Err(CalibrationError::LengthMismatch);
    }

    let mut weighted_sum: i128 = 0;
    let mut prob_sum: i128 = 0;
    for (&p, &s) in probs_ppm.iter().zip(rubric_scores_q16.iter()) {
        let p128 = i128::from(p);
        let term = p128
            .checked_mul(i128::from(s))
            .ok_or(CalibrationError::Overflow)?;
        weighted_sum = weighted_sum
            .checked_add(term)
            .ok_or(CalibrationError::Overflow)?;
        prob_sum = prob_sum
            .checked_add(p128)
            .ok_or(CalibrationError::Overflow)?;
    }

    if prob_sum <= 0 {
        return Err(CalibrationError::ZeroProbabilityMass);
    }

    let q = div_round_sym_i128(weighted_sum, prob_sum)?;
    i32::try_from(q).map_err(|_| CalibrationError::Overflow)
}

// ---------------------------------------------------------------------------
// Neutral-anchor debiasing fit, config, and scoring
// ---------------------------------------------------------------------------

/// Compile-time neutral-anchor debiasing vectors in `Q16`.
///
/// Guarantees exact antisymmetry
/// `slot_bias_odd_q16[K - 1 - s] == -slot_bias_odd_q16[s]` bit-for-bit across
/// all slots `s in 0..K`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NeutralDebiasingQ16 {
    /// Number of canonical options `K >= 2`.
    pub option_count: usize,
    /// Optional canonical abstain option index `0..K`.
    pub abstain_idx: Option<usize>,
    /// Number of neutral anchor contexts used to fit the bias vectors.
    pub n_anchors: usize,
    /// Per-option symmetric neutral baseline (`b_i + p_even[i]`) in `Q16`.
    pub option_bias_q16: Vec<i32>,
    /// Antisymmetric presentation-slot bias (`p_odd[s]`) in `Q16`.
    pub slot_bias_odd_q16: Vec<i32>,
}

impl NeutralDebiasingQ16 {
    /// Construct the exact debiasing struct corresponding to a physically
    /// reversed option list `O' = (o_{K-1}, ..., o_0)`.
    ///
    /// In `O'`, `option_bias_q16` reverses order, `abstain_idx` maps
    /// `a -> K - 1 - a`, and `slot_bias_odd_q16` is unchanged (it belongs to
    /// presentation slots `0..K`).
    #[must_use]
    pub fn reversed_for_inverted_options(&self) -> Self {
        let k = self.option_count;
        let option_bias_q16 = self.option_bias_q16.iter().copied().rev().collect();
        let abstain_idx = self
            .abstain_idx
            .map(|a| k.saturating_sub(1).saturating_sub(a));
        Self {
            option_count: k,
            abstain_idx,
            n_anchors: self.n_anchors,
            option_bias_q16,
            slot_bias_odd_q16: self.slot_bias_odd_q16.clone(),
        }
    }
}

/// Fit zero-shot neutral-anchor debiasing vectors (`option_bias_q16`,
/// `slot_bias_odd_q16`) in pure integer `Q16` arithmetic.
///
/// Both `anchor_fwd_q16[m]` and `anchor_rev_q16[m]` must be aligned to
/// canonical option indices `0..K` (that is, `anchor_rev_q16[m][i]` is the
/// logit for canonical option `i` when presented at reversed slot `K - 1 - i`).
/// Guarantees exact antisymmetry
/// `slot_bias_odd_q16[K - 1 - s] == -slot_bias_odd_q16[s]`.
///
/// # Errors
///
/// Fails closed with:
/// * [`CalibrationError::EmptyAnchors`] if `anchor_fwd_q16` is empty;
/// * [`CalibrationError::LengthMismatch`] if forward/reverse anchor counts or
///   option lengths differ;
/// * [`CalibrationError::InvalidOptionCount`] if `K < 2`;
/// * [`CalibrationError::InvalidAbstainIndex`] if `abstain_idx >= K`;
/// * [`CalibrationError::Overflow`] if any intermediate exceeds bounds.
pub fn fit_neutral_debiasing_q16<S: AsRef<[i32]>, T: AsRef<[i32]>>(
    anchor_fwd_q16: &[S],
    anchor_rev_q16: &[T],
    abstain_idx: Option<usize>,
) -> Result<NeutralDebiasingQ16, CalibrationError> {
    let m_count = anchor_fwd_q16.len();
    if m_count == 0 {
        return Err(CalibrationError::EmptyAnchors);
    }
    if m_count != anchor_rev_q16.len() {
        return Err(CalibrationError::LengthMismatch);
    }
    let first_fwd = anchor_fwd_q16
        .first()
        .ok_or(CalibrationError::EmptyAnchors)?
        .as_ref();
    let k = first_fwd.len();
    if k < 2 {
        return Err(CalibrationError::InvalidOptionCount);
    }
    if abstain_idx.is_some_and(|a| a >= k) {
        return Err(CalibrationError::InvalidAbstainIndex);
    }

    let mut sum_f = alloc::vec![0_i128; k];
    let mut sum_r = alloc::vec![0_i128; k];
    for (zf_item, zr_item) in anchor_fwd_q16.iter().zip(anchor_rev_q16.iter()) {
        let zf = zf_item.as_ref();
        let zr = zr_item.as_ref();
        if zf.len() != k || zr.len() != k {
            return Err(CalibrationError::LengthMismatch);
        }
        let cf = center_logits_q16(zf)?;
        let cr = center_logits_q16(zr)?;
        for ((sf, sr), (&cf_i, &cr_i)) in sum_f
            .iter_mut()
            .zip(sum_r.iter_mut())
            .zip(cf.iter().zip(cr.iter()))
        {
            *sf = sf
                .checked_add(i128::from(cf_i))
                .ok_or(CalibrationError::Overflow)?;
            *sr = sr
                .checked_add(i128::from(cr_i))
                .ok_or(CalibrationError::Overflow)?;
        }
    }

    let m_i128 = i128::try_from(m_count).map_err(|_| CalibrationError::Overflow)?;
    let mut mu_f = Vec::with_capacity(k);
    let mut mu_r = Vec::with_capacity(k);
    for (&sf, &sr) in sum_f.iter().zip(sum_r.iter()) {
        mu_f.push(div_round_sym_i128(sf, m_i128)?);
        mu_r.push(div_round_sym_i128(sr, m_i128)?);
    }

    let mut option_bias_q16 = Vec::with_capacity(k);
    let mut diff = Vec::with_capacity(k);
    for (&mf, &mr) in mu_f.iter().zip(mu_r.iter()) {
        let sum_mu = mf.checked_add(mr).ok_or(CalibrationError::Overflow)?;
        let opt_b = div_round_sym_i128(sum_mu, 2)?;
        option_bias_q16.push(i32::try_from(opt_b).map_err(|_| CalibrationError::Overflow)?);
        diff.push(mf.checked_sub(mr).ok_or(CalibrationError::Overflow)?);
    }

    let mut slot_bias_odd_q16 = Vec::with_capacity(k);
    for (&d_s, &d_opp) in diff.iter().zip(diff.iter().rev()) {
        let gap = d_s.checked_sub(d_opp).ok_or(CalibrationError::Overflow)?;
        let slot_b = div_round_sym_i128(gap, 4)?;
        slot_bias_odd_q16.push(i32::try_from(slot_b).map_err(|_| CalibrationError::Overflow)?);
    }

    Ok(NeutralDebiasingQ16 {
        option_count: k,
        abstain_idx,
        n_anchors: m_count,
        option_bias_q16,
        slot_bias_odd_q16,
    })
}

/// Kit-pinned `Q16` calibration hyperparameters (`T >= 1.0` never-sharpening
/// invariant).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecideParamsQ16 {
    beta_q16: u32,
    tau_abstain_q16: i32,
    delta_max_q16: i32,
    abstain_below_ppm: Option<u32>,
    min_margin_ppm: Option<u32>,
    min_margin_q16: Option<i32>,
}

impl DecideParamsQ16 {
    /// Construct validated `Q16` decision calibration parameters.
    ///
    /// # Errors
    ///
    /// Fails closed with:
    /// * [`CalibrationError::NeverSharpeningViolated`] if
    ///   `beta_q16 == 0 || beta_q16 > 65536`;
    /// * [`CalibrationError::InvalidDeltaMax`] if `delta_max_q16 < 0`.
    pub const fn new(
        beta_q16: u32,
        tau_abstain_q16: i32,
        delta_max_q16: i32,
    ) -> Result<Self, CalibrationError> {
        if beta_q16 == 0 || beta_q16 > Q16_ONE_U32 {
            return Err(CalibrationError::NeverSharpeningViolated);
        }
        if delta_max_q16 < 0 {
            return Err(CalibrationError::InvalidDeltaMax);
        }
        Ok(Self {
            beta_q16,
            tau_abstain_q16,
            delta_max_q16,
            abstain_below_ppm: None,
            min_margin_ppm: None,
            min_margin_q16: None,
        })
    }

    /// Set optional top-1 calibrated probability abstain threshold in ppm
    /// (`0..=1_000_000`).
    ///
    /// # Errors
    ///
    /// Returns [`CalibrationError::InvalidProbabilityThreshold`] if
    /// `ppm > 1_000_000`.
    pub const fn with_abstain_below_ppm(mut self, ppm: u32) -> Result<Self, CalibrationError> {
        if ppm > PPM_SCALE {
            return Err(CalibrationError::InvalidProbabilityThreshold);
        }
        self.abstain_below_ppm = Some(ppm);
        Ok(self)
    }

    /// Set optional top-1 minus top-2 probability margin gate in ppm
    /// (`0..=1_000_000`).
    ///
    /// # Errors
    ///
    /// Returns [`CalibrationError::InvalidProbabilityThreshold`] if
    /// `ppm > 1_000_000`.
    pub const fn with_min_margin_ppm(mut self, ppm: u32) -> Result<Self, CalibrationError> {
        if ppm > PPM_SCALE {
            return Err(CalibrationError::InvalidProbabilityThreshold);
        }
        self.min_margin_ppm = Some(ppm);
        Ok(self)
    }

    /// Set optional top-1 minus top-2 calibrated logit margin gate in `Q16`
    /// (`>= 0`).
    ///
    /// # Errors
    ///
    /// Returns [`CalibrationError::InvalidMarginThreshold`] if
    /// `margin_q16 < 0`.
    pub const fn with_min_margin_q16(mut self, margin_q16: i32) -> Result<Self, CalibrationError> {
        if margin_q16 < 0 {
            return Err(CalibrationError::InvalidMarginThreshold);
        }
        self.min_margin_q16 = Some(margin_q16);
        Ok(self)
    }

    /// Inverse temperature `beta_q16` in `1..=65536`.
    #[must_use]
    pub const fn beta_q16(&self) -> u32 {
        self.beta_q16
    }

    /// Additive `Q16` logit offset applied to `abstain_idx`.
    #[must_use]
    pub const fn tau_abstain_q16(&self) -> i32 {
        self.tau_abstain_q16
    }

    /// Maximum allowed calibrated order-stability delta in `Q16` nats.
    #[must_use]
    pub const fn delta_max_q16(&self) -> i32 {
        self.delta_max_q16
    }

    /// Optional top-1 probability abstain floor in ppm.
    #[must_use]
    pub const fn abstain_below_ppm(&self) -> Option<u32> {
        self.abstain_below_ppm
    }

    /// Optional probability margin floor in ppm.
    #[must_use]
    pub const fn min_margin_ppm(&self) -> Option<u32> {
        self.min_margin_ppm
    }

    /// Optional calibrated logit margin floor in `Q16`.
    #[must_use]
    pub const fn min_margin_q16(&self) -> Option<i32> {
        self.min_margin_q16
    }
}

/// Complete, validated `Q16` calibration configuration for a `K`-option
/// question.
///
/// Construction via [`CalibrationConfigQ16::new`] or
/// [`CalibrationConfigQ16::from_neutral_debiasing`] enforces every safety
/// invariant fail-closed:
/// * `beta_q16 in 1..=65536` (`never_sharpening` / `T >= 1.0`),
/// * `option_bias_q16.len() == slot_bias_odd_q16.len() >= 2`,
/// * exact antisymmetry `slot_bias_odd_q16[K - 1 - s] == -slot_bias_odd_q16[s]`,
/// * valid `abstain_idx < K` (when `Some`),
/// * non-negative `delta_max_q16` and bounded optional abstain/margin thresholds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CalibrationConfigQ16 {
    option_bias_q16: Vec<i32>,
    slot_bias_odd_q16: Vec<i32>,
    abstain_idx: Option<usize>,
    beta_q16: u32,
    tau_abstain_q16: i32,
    delta_max_q16: i32,
    abstain_below_ppm: Option<u32>,
    min_margin_ppm: Option<u32>,
    min_margin_q16: Option<i32>,
    n_anchors: usize,
}

impl CalibrationConfigQ16 {
    /// Construct a validated `CalibrationConfigQ16` from debiasing vectors and
    /// core `Q16` parameters.
    ///
    /// # Errors
    ///
    /// Fails closed on:
    /// * `beta_q16 == 0 || beta_q16 > 65536`
    ///   ([`CalibrationError::NeverSharpeningViolated`]);
    /// * `option_bias_q16.len() != slot_bias_odd_q16.len()`
    ///   ([`CalibrationError::LengthMismatch`]);
    /// * `option_bias_q16.len() < 2` ([`CalibrationError::InvalidOptionCount`]);
    /// * `abstain_idx >= K` ([`CalibrationError::InvalidAbstainIndex`]);
    /// * `delta_max_q16 < 0` ([`CalibrationError::InvalidDeltaMax`]);
    /// * `slot_bias_odd_q16[K - 1 - s] != -slot_bias_odd_q16[s]`
    ///   ([`CalibrationError::NonAntisymmetricSlotBias`]).
    pub fn new(
        option_bias_q16: &[i32],
        slot_bias_odd_q16: &[i32],
        abstain_idx: Option<usize>,
        beta_q16: u32,
        tau_abstain_q16: i32,
        delta_max_q16: i32,
    ) -> Result<Self, CalibrationError> {
        if beta_q16 == 0 || beta_q16 > Q16_ONE_U32 {
            return Err(CalibrationError::NeverSharpeningViolated);
        }
        if delta_max_q16 < 0 {
            return Err(CalibrationError::InvalidDeltaMax);
        }
        if option_bias_q16.len() != slot_bias_odd_q16.len() {
            return Err(CalibrationError::LengthMismatch);
        }
        let k = option_bias_q16.len();
        if k < 2 {
            return Err(CalibrationError::InvalidOptionCount);
        }
        if abstain_idx.is_some_and(|a| a >= k) {
            return Err(CalibrationError::InvalidAbstainIndex);
        }
        for (&p_s, &p_opp) in slot_bias_odd_q16.iter().zip(slot_bias_odd_q16.iter().rev()) {
            if p_s.checked_neg() != Some(p_opp) {
                return Err(CalibrationError::NonAntisymmetricSlotBias);
            }
        }

        Ok(Self {
            option_bias_q16: option_bias_q16.to_vec(),
            slot_bias_odd_q16: slot_bias_odd_q16.to_vec(),
            abstain_idx,
            beta_q16,
            tau_abstain_q16,
            delta_max_q16,
            abstain_below_ppm: None,
            min_margin_ppm: None,
            min_margin_q16: None,
            n_anchors: 0,
        })
    }

    /// Construct a validated `CalibrationConfigQ16` from a compiled
    /// [`NeutralDebiasingQ16`] and validated [`DecideParamsQ16`].
    ///
    /// # Errors
    ///
    /// Propagates any validation error from [`CalibrationConfigQ16::new`].
    pub fn from_neutral_debiasing(
        debias: &NeutralDebiasingQ16,
        params: DecideParamsQ16,
    ) -> Result<Self, CalibrationError> {
        let mut cfg = Self::new(
            &debias.option_bias_q16,
            &debias.slot_bias_odd_q16,
            debias.abstain_idx,
            params.beta_q16,
            params.tau_abstain_q16,
            params.delta_max_q16,
        )?;
        cfg.abstain_below_ppm = params.abstain_below_ppm;
        cfg.min_margin_ppm = params.min_margin_ppm;
        cfg.min_margin_q16 = params.min_margin_q16;
        cfg.n_anchors = debias.n_anchors;
        Ok(cfg)
    }

    /// Attach an optional top-1 calibrated probability abstain threshold in ppm
    /// (`0..=1_000_000`).
    ///
    /// # Errors
    ///
    /// Returns [`CalibrationError::InvalidProbabilityThreshold`] if
    /// `ppm > 1_000_000`.
    pub fn with_abstain_below_ppm(mut self, ppm: u32) -> Result<Self, CalibrationError> {
        if ppm > PPM_SCALE {
            return Err(CalibrationError::InvalidProbabilityThreshold);
        }
        self.abstain_below_ppm = Some(ppm);
        Ok(self)
    }

    /// Attach an optional top-1 minus top-2 probability margin gate in ppm
    /// (`0..=1_000_000`).
    ///
    /// # Errors
    ///
    /// Returns [`CalibrationError::InvalidProbabilityThreshold`] if
    /// `ppm > 1_000_000`.
    pub fn with_min_margin_ppm(mut self, ppm: u32) -> Result<Self, CalibrationError> {
        if ppm > PPM_SCALE {
            return Err(CalibrationError::InvalidProbabilityThreshold);
        }
        self.min_margin_ppm = Some(ppm);
        Ok(self)
    }

    /// Attach an optional top-1 minus top-2 calibrated logit margin gate in
    /// `Q16` (`>= 0`).
    ///
    /// # Errors
    ///
    /// Returns [`CalibrationError::InvalidMarginThreshold`] if
    /// `margin_q16 < 0`.
    pub fn with_min_margin_q16(mut self, margin_q16: i32) -> Result<Self, CalibrationError> {
        if margin_q16 < 0 {
            return Err(CalibrationError::InvalidMarginThreshold);
        }
        self.min_margin_q16 = Some(margin_q16);
        Ok(self)
    }

    /// Record the number of compile-time neutral anchors used (for receipt
    /// provenance).
    #[must_use]
    pub const fn with_n_anchors(mut self, n_anchors: usize) -> Self {
        self.n_anchors = n_anchors;
        self
    }

    /// Produce the exact config for a physically reversed option list
    /// `O' = (o_{K-1}, ..., o_0)`.
    #[must_use]
    pub fn reversed_for_inverted_options(&self) -> Self {
        let k = self.option_bias_q16.len();
        Self {
            option_bias_q16: self.option_bias_q16.iter().copied().rev().collect(),
            slot_bias_odd_q16: self.slot_bias_odd_q16.clone(),
            abstain_idx: self
                .abstain_idx
                .map(|a| k.saturating_sub(1).saturating_sub(a)),
            beta_q16: self.beta_q16,
            tau_abstain_q16: self.tau_abstain_q16,
            delta_max_q16: self.delta_max_q16,
            abstain_below_ppm: self.abstain_below_ppm,
            min_margin_ppm: self.min_margin_ppm,
            min_margin_q16: self.min_margin_q16,
            n_anchors: self.n_anchors,
        }
    }

    /// Number of canonical options `K >= 2`.
    #[must_use]
    pub const fn option_count(&self) -> usize {
        self.option_bias_q16.len()
    }

    /// Per-option neutral baseline bias vector in `Q16`.
    #[must_use]
    pub fn option_bias_q16(&self) -> &[i32] {
        &self.option_bias_q16
    }

    /// Antisymmetric presentation-slot bias vector in `Q16`.
    #[must_use]
    pub fn slot_bias_odd_q16(&self) -> &[i32] {
        &self.slot_bias_odd_q16
    }

    /// Optional canonical abstain option index `0..K`.
    #[must_use]
    pub const fn abstain_idx(&self) -> Option<usize> {
        self.abstain_idx
    }

    /// Never-sharpening inverse temperature `beta_q16` in `1..=65536`.
    #[must_use]
    pub const fn beta_q16(&self) -> u32 {
        self.beta_q16
    }

    /// Calibrated additive `Q16` logit offset on `abstain_idx`.
    #[must_use]
    pub const fn tau_abstain_q16(&self) -> i32 {
        self.tau_abstain_q16
    }

    /// Strict order-stability bound in calibrated `Q16` nats.
    #[must_use]
    pub const fn delta_max_q16(&self) -> i32 {
        self.delta_max_q16
    }

    /// Optional top-1 probability abstain threshold in ppm.
    #[must_use]
    pub const fn abstain_below_ppm(&self) -> Option<u32> {
        self.abstain_below_ppm
    }

    /// Optional top-1 minus top-2 probability margin gate in ppm.
    #[must_use]
    pub const fn min_margin_ppm(&self) -> Option<u32> {
        self.min_margin_ppm
    }

    /// Optional top-1 minus top-2 calibrated logit margin gate in `Q16`.
    #[must_use]
    pub const fn min_margin_q16(&self) -> Option<i32> {
        self.min_margin_q16
    }

    /// Number of compile-time neutral anchors recorded for provenance (`0` if
    /// externally supplied).
    #[must_use]
    pub const fn n_anchors(&self) -> usize {
        self.n_anchors
    }

    /// Canonical SHA-256 commitment over all configuration parameters and bias
    /// vectors.
    #[must_use]
    pub fn config_digest_sha256(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(CONFIG_COMMITMENT_DOMAIN);
        let k = u32::try_from(self.option_bias_q16.len()).unwrap_or(u32::MAX);
        h.update(&k.to_le_bytes());
        match self.abstain_idx {
            None => {
                h.update(&[0]);
                h.update(&0_u32.to_le_bytes());
            }
            Some(a) => {
                h.update(&[1]);
                h.update(&u32::try_from(a).unwrap_or(u32::MAX).to_le_bytes());
            }
        }
        h.update(
            &u32::try_from(self.n_anchors)
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        h.update(&self.beta_q16.to_le_bytes());
        h.update(&self.tau_abstain_q16.to_le_bytes());
        h.update(&self.delta_max_q16.to_le_bytes());
        match self.abstain_below_ppm {
            None => {
                h.update(&[0]);
                h.update(&0_u32.to_le_bytes());
            }
            Some(v) => {
                h.update(&[1]);
                h.update(&v.to_le_bytes());
            }
        }
        match self.min_margin_ppm {
            None => {
                h.update(&[0]);
                h.update(&0_u32.to_le_bytes());
            }
            Some(v) => {
                h.update(&[1]);
                h.update(&v.to_le_bytes());
            }
        }
        match self.min_margin_q16 {
            None => {
                h.update(&[0]);
                h.update(&0_i32.to_le_bytes());
            }
            Some(v) => {
                h.update(&[1]);
                h.update(&v.to_le_bytes());
            }
        }
        for &b in &self.option_bias_q16 {
            h.update(&b.to_le_bytes());
        }
        for &p in &self.slot_bias_odd_q16 {
            h.update(&p.to_le_bytes());
        }
        h.finalize()
    }
}

/// Structured fail-closed abstain cause.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AbstainReason {
    /// Forward/reverse pass argmax disagreed, tied, or exceeded `delta_max_q16`.
    OrderInconsistent = 1,
    /// Exact top-1 tie in single-pass debiased logits.
    Tie = 2,
    /// The explicit abstain option won argmax.
    ExplicitAbstain = 3,
    /// Top-1 calibrated probability fell below `abstain_below_ppm`.
    ConfidenceBelowThreshold = 4,
    /// Top-1 minus top-2 probability or logit margin fell below configured minimum.
    MarginBelowThreshold = 5,
}

impl AbstainReason {
    /// Stable lowercase machine-readable reason name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OrderInconsistent => "order_inconsistent",
            Self::Tie => "tie",
            Self::ExplicitAbstain => "explicit_abstain",
            Self::ConfidenceBelowThreshold => "confidence_below_threshold",
            Self::MarginBelowThreshold => "margin_below_threshold",
        }
    }
}

/// Fail-closed calibrated decision output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DecisionQ16 {
    /// Decided on a non-abstain canonical option index `0..K`.
    Selected(usize),
    /// Abstained / failed closed, carrying the canonical `abstain_idx` (if any)
    /// and reason.
    Abstain {
        /// Canonical abstain option index when the question defines an explicit
        /// abstain option.
        abstain_idx: Option<usize>,
        /// Why the decision abstained.
        reason: AbstainReason,
    },
}

impl DecisionQ16 {
    /// Returns `true` when the decision abstained.
    #[must_use]
    pub const fn is_abstained(self) -> bool {
        matches!(self, Self::Abstain { .. })
    }

    /// Returns the winning canonical index if decided (`Selected`), or `None`
    /// if abstained.
    #[must_use]
    pub const fn selected_index(self) -> Option<usize> {
        match self {
            Self::Selected(idx) => Some(idx),
            Self::Abstain { .. } => None,
        }
    }

    /// Returns the canonical predicted index: `idx` on `Selected(idx)`, `a` on
    /// `Abstain { abstain_idx: Some(a), .. }`, or `-1` on
    /// `Abstain { abstain_idx: None, .. }`.
    #[must_use]
    pub fn pred_i32(self) -> i32 {
        match self {
            Self::Selected(idx) => i32::try_from(idx).unwrap_or(i32::MAX),
            Self::Abstain {
                abstain_idx: Some(a),
                ..
            } => i32::try_from(a).unwrap_or(i32::MAX),
            Self::Abstain {
                abstain_idx: None, ..
            } => -1,
        }
    }

    /// Returns the structured abstain reason when abstained, or `None` when
    /// decided.
    #[must_use]
    pub const fn abstain_reason(self) -> Option<AbstainReason> {
        match self {
            Self::Selected(_) => None,
            Self::Abstain { reason, .. } => Some(reason),
        }
    }
}

/// Result of single-pass debiased scoring ([`score_single_q16`], without
/// `--verify-order`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SingleScoreResultQ16 {
    /// Final calibrated decision (`Selected` or fail-closed `Abstain`).
    pub decision: DecisionQ16,
    /// Calibrated option probabilities in ppm (`0..=1_000_000`).
    pub probs_ppm: Vec<u32>,
    /// Zero-centered, neutral-anchor and slot-debiased logits `u_fwd` in `Q16`.
    pub u_debiased_q16: Vec<i32>,
    /// Debiased logits after applying `tau_abstain_q16` on `abstain_idx`.
    pub v_adjusted_q16: Vec<i32>,
    /// Temperature-scaled logits `w = mul_q16(v, beta_q16)` in `Q16`.
    pub w_calibrated_q16: Vec<i32>,
    /// Top-1 minus top-2 calibrated probability margin in ppm.
    pub margin_ppm: u32,
    /// Top-1 minus top-2 calibrated logit margin in `Q16` (wide `i64` to
    /// prevent wrap).
    pub logit_margin_q16: i64,
    /// Optional ordinal rubric expected score in `Q16`.
    pub rubric_expected_score_q16: Option<i32>,
}

/// Result of dual-pass `--verify-order` symmetrized scoring
/// ([`score_verify_order_q16`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyOrderResultQ16 {
    /// Final calibrated decision (`Selected` or fail-closed `Abstain`).
    pub decision: DecisionQ16,
    /// Whether forward, reversed, and symmetrized passes agreed strictly on
    /// top-1 and satisfied `top_delta_q16 <= delta_max_q16`.
    pub order_consistent: bool,
    /// Calibrated forward-vs-reverse logit gap
    /// `|u_fwd[top] - u_rev[top]| * beta_q16` in `Q16` (or `i32::MAX` when
    /// `v_sym` has a top-1 tie).
    pub top_delta_q16: i32,
    /// Maximum absolute probability shift `max_i |p_fwd_ppm[i] - p_rev_ppm[i]|`
    /// in ppm.
    pub order_max_prob_delta_ppm: u32,
    /// Symmetrized calibrated option probabilities in ppm (`0..=1_000_000`).
    pub probs_ppm: Vec<u32>,
    /// Forward-pass calibrated option probabilities in ppm (`0..=1_000_000`).
    pub probs_fwd_ppm: Vec<u32>,
    /// Reversed-pass calibrated option probabilities in ppm (`0..=1_000_000`).
    pub probs_rev_ppm: Vec<u32>,
    /// Debiased forward logits `u_fwd` in `Q16`.
    pub u_fwd_q16: Vec<i32>,
    /// Debiased reversed logits `u_rev` in `Q16`.
    pub u_rev_q16: Vec<i32>,
    /// Symmetrized debiased logits `u_sym = div_round_sym(u_fwd + u_rev, 2)` in
    /// `Q16`.
    pub u_sym_q16: Vec<i32>,
    /// Symmetrized logits after applying `tau_abstain_q16` on `abstain_idx`.
    pub v_sym_q16: Vec<i32>,
    /// Temperature-scaled symmetrized logits `w_sym = mul_q16(v_sym, beta_q16)`
    /// in `Q16`.
    pub w_sym_q16: Vec<i32>,
    /// Top-1 minus top-2 symmetrized calibrated probability margin in ppm.
    pub margin_ppm: u32,
    /// Top-1 minus top-2 symmetrized calibrated logit margin in `Q16`.
    pub logit_margin_q16: i64,
    /// Optional ordinal rubric expected score in `Q16`.
    pub rubric_expected_score_q16: Option<i32>,
}

/// Align raw logits emitted in reversed presentation-slot order
/// (`slot j -> option K - 1 - j`) back into canonical option index order `0..K`.
#[must_use]
pub fn align_reversed_pass_logits(raw_reversed_slot_logits: &[i32]) -> Vec<i32> {
    raw_reversed_slot_logits.iter().copied().rev().collect()
}

fn top_two_margin_u32(vals: &[u32]) -> u32 {
    let mut top1 = 0_u32;
    let mut top2 = 0_u32;
    for &v in vals {
        if v >= top1 {
            top2 = top1;
            top1 = v;
        } else if v > top2 {
            top2 = v;
        }
    }
    top1.saturating_sub(top2)
}

fn top_two_margin_i32(vals: &[i32]) -> i64 {
    let mut top1 = i32::MIN;
    let mut top2 = i32::MIN;
    for (idx, &v) in vals.iter().enumerate() {
        if idx == 0 {
            top1 = v;
        } else if v >= top1 {
            top2 = top1;
            top1 = v;
        } else if idx == 1 || v > top2 {
            top2 = v;
        }
    }
    if vals.len() < 2 {
        0
    } else {
        i64::from(top1).saturating_sub(i64::from(top2))
    }
}

fn apply_tau_abstain(
    u_q16: &[i32],
    abstain_idx: Option<usize>,
    tau_abstain_q16: i32,
) -> Result<Vec<i32>, CalibrationError> {
    let mut out = Vec::with_capacity(u_q16.len());
    for (i, &u_i) in u_q16.iter().enumerate() {
        if abstain_idx == Some(i) {
            let v_i = i64::from(u_i)
                .checked_add(i64::from(tau_abstain_q16))
                .ok_or(CalibrationError::Overflow)?;
            out.push(i32::try_from(v_i).map_err(|_| CalibrationError::Overflow)?);
        } else {
            out.push(u_i);
        }
    }
    Ok(out)
}

fn scale_by_beta(v_q16: &[i32], beta_u32: u32) -> Result<Vec<i32>, CalibrationError> {
    let scale_q16 = i32::try_from(beta_u32).map_err(|_| CalibrationError::Overflow)?;
    let mut out = Vec::with_capacity(v_q16.len());
    for &v in v_q16 {
        out.push(mul_q16(v, scale_q16)?);
    }
    Ok(out)
}

type DebiasedTriple = (Vec<i32>, Vec<i32>, Vec<i32>);

fn debias_fwd_rev_sym(
    z_fwd_q16: &[i32],
    z_rev_q16: &[i32],
    config: &CalibrationConfigQ16,
) -> Result<DebiasedTriple, CalibrationError> {
    let k = config.option_count();
    let centered_fwd = center_logits_q16(z_fwd_q16)?;
    let centered_rev = center_logits_q16(z_rev_q16)?;
    let opt_bias = config.option_bias_q16();
    let slot_bias = config.slot_bias_odd_q16();

    let mut u_fwd_q16 = Vec::with_capacity(k);
    let mut u_rev_q16 = Vec::with_capacity(k);
    let mut u_sym_q16 = Vec::with_capacity(k);

    for (((&cf_val, &cr_val), &bias_val), &slot_val) in centered_fwd
        .iter()
        .zip(centered_rev.iter())
        .zip(opt_bias.iter())
        .zip(slot_bias.iter())
    {
        let fwd_wide = i64::from(cf_val)
            .checked_sub(i64::from(bias_val))
            .and_then(|v| v.checked_sub(i64::from(slot_val)))
            .ok_or(CalibrationError::Overflow)?;
        let rev_wide = i64::from(cr_val)
            .checked_sub(i64::from(bias_val))
            .and_then(|v| v.checked_add(i64::from(slot_val)))
            .ok_or(CalibrationError::Overflow)?;

        let fwd_q16 = i32::try_from(fwd_wide).map_err(|_| CalibrationError::Overflow)?;
        let rev_q16 = i32::try_from(rev_wide).map_err(|_| CalibrationError::Overflow)?;
        let pair_sum = i64::from(fwd_q16)
            .checked_add(i64::from(rev_q16))
            .ok_or(CalibrationError::Overflow)?;
        let sym_q16 =
            i32::try_from(div_round_sym(pair_sum, 2)?).map_err(|_| CalibrationError::Overflow)?;

        u_fwd_q16.push(fwd_q16);
        u_rev_q16.push(rev_q16);
        u_sym_q16.push(sym_q16);
    }

    Ok((u_fwd_q16, u_rev_q16, u_sym_q16))
}

fn evaluate_threshold_gates(
    top: usize,
    probs_ppm: &[u32],
    margin_ppm: u32,
    logit_margin_q16: i64,
    config: &CalibrationConfigQ16,
) -> Result<DecisionQ16, CalibrationError> {
    let a = config.abstain_idx();
    if a == Some(top) {
        return Ok(DecisionQ16::Abstain {
            abstain_idx: a,
            reason: AbstainReason::ExplicitAbstain,
        });
    }
    let &top_prob = probs_ppm.get(top).ok_or(CalibrationError::LengthMismatch)?;
    if config.abstain_below_ppm().is_some_and(|thr| top_prob < thr) {
        return Ok(DecisionQ16::Abstain {
            abstain_idx: a,
            reason: AbstainReason::ConfidenceBelowThreshold,
        });
    }
    if config.min_margin_ppm().is_some_and(|thr| margin_ppm < thr)
        || config
            .min_margin_q16()
            .is_some_and(|thr| logit_margin_q16 < i64::from(thr))
    {
        return Ok(DecisionQ16::Abstain {
            abstain_idx: a,
            reason: AbstainReason::MarginBelowThreshold,
        });
    }
    Ok(DecisionQ16::Selected(top))
}

/// Single-pass neutral-anchor debiased `Q16` scoring without `--verify-order`.
///
/// Subtracts both `option_bias_q16[i]` and forward presentation-slot bias
/// `slot_bias_odd_q16[i]`, applies `tau_abstain_q16` on `abstain_idx`, scales
/// by `beta_q16 <= 65536`, computes associative [`softmax_ppm`], and applies
/// strict tie-rejecting argmax plus optional confidence/margin abstain gates.
///
/// # Errors
///
/// Fails closed with [`CalibrationError::LengthMismatch`] if `z_fwd_q16` or
/// `rubric_scores_q16` length disagrees with `config.option_count()`, or
/// [`CalibrationError::Overflow`] on checked integer overflow.
pub fn score_single_q16(
    z_fwd_q16: &[i32],
    config: &CalibrationConfigQ16,
    rubric_scores_q16: Option<&[i32]>,
) -> Result<SingleScoreResultQ16, CalibrationError> {
    let k = config.option_count();
    if z_fwd_q16.len() != k {
        return Err(CalibrationError::LengthMismatch);
    }
    if rubric_scores_q16.is_some_and(|rs| rs.len() != k) {
        return Err(CalibrationError::LengthMismatch);
    }

    let cf = center_logits_q16(z_fwd_q16)?;
    let b = config.option_bias_q16();
    let p = config.slot_bias_odd_q16();

    let mut u_debiased_q16 = Vec::with_capacity(k);
    for ((&cf_i, &b_i), &p_i) in cf.iter().zip(b.iter()).zip(p.iter()) {
        let val = i64::from(cf_i)
            .checked_sub(i64::from(b_i))
            .and_then(|v| v.checked_sub(i64::from(p_i)))
            .ok_or(CalibrationError::Overflow)?;
        u_debiased_q16.push(i32::try_from(val).map_err(|_| CalibrationError::Overflow)?);
    }

    let v_adjusted_q16 = apply_tau_abstain(
        &u_debiased_q16,
        config.abstain_idx(),
        config.tau_abstain_q16(),
    )?;
    let w_calibrated_q16 = scale_by_beta(&v_adjusted_q16, config.beta_q16())?;
    let probs_ppm = softmax_ppm(&w_calibrated_q16)?;
    let margin_ppm = top_two_margin_u32(&probs_ppm);
    let logit_margin_q16 = top_two_margin_i32(&w_calibrated_q16);

    let decision = match strict_argmax_i32(&v_adjusted_q16) {
        None => DecisionQ16::Abstain {
            abstain_idx: config.abstain_idx(),
            reason: AbstainReason::Tie,
        },
        Some(top) => {
            evaluate_threshold_gates(top, &probs_ppm, margin_ppm, logit_margin_q16, config)?
        }
    };

    let rubric_expected = match rubric_scores_q16 {
        Some(rs) => Some(rubric_expected_score_q16(&probs_ppm, rs)?),
        None => None,
    };

    Ok(SingleScoreResultQ16 {
        decision,
        probs_ppm,
        u_debiased_q16,
        v_adjusted_q16,
        w_calibrated_q16,
        margin_ppm,
        logit_margin_q16,
        rubric_expected_score_q16: rubric_expected,
    })
}

/// Dual-pass `--verify-order` neutral-anchor debiased and symmetrized `Q16`
/// scoring.
///
/// Both `z_fwd_q16` and `z_rev_q16` must be aligned to canonical option indices
/// `0..K` (align reversed-slot logits first with [`align_reversed_pass_logits`]).
///
/// # Errors
///
/// Fails closed with [`CalibrationError::LengthMismatch`] if any input slice
/// length disagrees with `config.option_count()`, or
/// [`CalibrationError::Overflow`] on checked integer overflow.
pub fn score_verify_order_q16(
    z_fwd_q16: &[i32],
    z_rev_q16: &[i32],
    config: &CalibrationConfigQ16,
    rubric_scores_q16: Option<&[i32]>,
) -> Result<VerifyOrderResultQ16, CalibrationError> {
    let k = config.option_count();
    if z_fwd_q16.len() != k || z_rev_q16.len() != k {
        return Err(CalibrationError::LengthMismatch);
    }
    if rubric_scores_q16.is_some_and(|rs| rs.len() != k) {
        return Err(CalibrationError::LengthMismatch);
    }

    let (u_fwd_q16, u_rev_q16, u_sym_q16) = debias_fwd_rev_sym(z_fwd_q16, z_rev_q16, config)?;

    let abstain_idx = config.abstain_idx();
    let tau = config.tau_abstain_q16();
    let v_fwd_q16 = apply_tau_abstain(&u_fwd_q16, abstain_idx, tau)?;
    let v_rev_q16 = apply_tau_abstain(&u_rev_q16, abstain_idx, tau)?;
    let v_sym_q16 = apply_tau_abstain(&u_sym_q16, abstain_idx, tau)?;

    let beta_u32 = config.beta_q16();
    let scale_q16 = i32::try_from(beta_u32).map_err(|_| CalibrationError::Overflow)?;
    let w_fwd_q16 = scale_by_beta(&v_fwd_q16, beta_u32)?;
    let w_rev_q16 = scale_by_beta(&v_rev_q16, beta_u32)?;
    let w_sym_q16 = scale_by_beta(&v_sym_q16, beta_u32)?;

    let probs_fwd_ppm = softmax_ppm(&w_fwd_q16)?;
    let probs_rev_ppm = softmax_ppm(&w_rev_q16)?;
    let probs_ppm = softmax_ppm(&w_sym_q16)?;

    let mut order_max_prob_delta_ppm = 0_u32;
    for (&pf, &pr) in probs_fwd_ppm.iter().zip(probs_rev_ppm.iter()) {
        let delta = pf.abs_diff(pr);
        if delta > order_max_prob_delta_ppm {
            order_max_prob_delta_ppm = delta;
        }
    }

    let top_fwd = strict_argmax_i32(&v_fwd_q16);
    let top_rev = strict_argmax_i32(&v_rev_q16);
    let top_sym = strict_argmax_i32(&v_sym_q16);

    let top_delta_q16 = if let Some(top) = top_sym {
        let &fwd_top = u_fwd_q16.get(top).ok_or(CalibrationError::LengthMismatch)?;
        let &rev_top = u_rev_q16.get(top).ok_or(CalibrationError::LengthMismatch)?;
        let gap = i64::from(fwd_top)
            .checked_sub(i64::from(rev_top))
            .ok_or(CalibrationError::Overflow)?;
        let abs_gap = gap.checked_abs().ok_or(CalibrationError::Overflow)?;
        mul_q16_i64(abs_gap, scale_q16)?
    } else {
        i32::MAX
    };

    let order_consistent = top_sym.is_some()
        && top_fwd == top_sym
        && top_rev == top_sym
        && top_delta_q16 <= config.delta_max_q16();

    let margin_ppm = top_two_margin_u32(&probs_ppm);
    let logit_margin_q16 = top_two_margin_i32(&w_sym_q16);

    let decision = if !order_consistent {
        DecisionQ16::Abstain {
            abstain_idx,
            reason: AbstainReason::OrderInconsistent,
        }
    } else if let Some(top) = top_sym {
        evaluate_threshold_gates(top, &probs_ppm, margin_ppm, logit_margin_q16, config)?
    } else {
        DecisionQ16::Abstain {
            abstain_idx,
            reason: AbstainReason::OrderInconsistent,
        }
    };

    let rubric_expected = match rubric_scores_q16 {
        Some(rs) => Some(rubric_expected_score_q16(&probs_ppm, rs)?),
        None => None,
    };

    Ok(VerifyOrderResultQ16 {
        decision,
        order_consistent,
        top_delta_q16,
        order_max_prob_delta_ppm,
        probs_ppm,
        probs_fwd_ppm,
        probs_rev_ppm,
        u_fwd_q16,
        u_rev_q16,
        u_sym_q16,
        v_sym_q16,
        w_sym_q16,
        margin_ppm,
        logit_margin_q16,
        rubric_expected_score_q16: rubric_expected,
    })
}

// ---------------------------------------------------------------------------
// Canonical receipt commitment metadata
// ---------------------------------------------------------------------------

/// Format a 32-byte digest as a 64-character lowercase hexadecimal string.
#[must_use]
pub fn hex_32(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Zero-float, zero-text canonical calibration commitment metadata matching
/// `redeye-decide-v2` / `redeye-receipt-v1` for cross-architecture 0-LSB audit
/// replay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CalibrationReceiptMeta {
    /// Decision calibration schema identifier (`"redeye-decide-v2"`).
    pub decide_schema: &'static str,
    /// Receipt envelope schema identifier (`"redeye-receipt-v1"`).
    pub receipt_schema: &'static str,
    /// Calibration metadata format version (`2`).
    pub version: u32,
    /// Always `true` (`1 <= beta_q16 <= 65536`, i.e., `T >= 1.0`).
    pub never_sharpening: bool,
    /// Whether dual-pass `--verify-order` symmetrization and stability gating ran.
    pub verify_order: bool,
    /// Number of canonical options `K >= 2`.
    pub option_count: u32,
    /// Optional canonical abstain option index `0..K`.
    pub abstain_idx: Option<u32>,
    /// Number of compile-time neutral anchors (`0` if bias vectors were supplied directly).
    pub n_anchors: u32,
    /// Inverse temperature `beta_q16` in `1..=65536`.
    pub beta_q16: u32,
    /// Additive `Q16` logit offset on `abstain_idx`.
    pub tau_abstain_q16: i32,
    /// Strict order-stability bound in calibrated `Q16` nats.
    pub delta_max_q16: i32,
    /// Optional top-1 probability abstain threshold in ppm (`0..=1_000_000`).
    pub abstain_below_ppm: Option<u32>,
    /// Optional top-1 minus top-2 probability margin gate in ppm (`0..=1_000_000`).
    pub min_margin_ppm: Option<u32>,
    /// Optional top-1 minus top-2 calibrated logit margin gate in `Q16`.
    pub min_margin_q16: Option<i32>,
    /// Canonical SHA-256 commitment over `CalibrationConfigQ16`.
    pub config_digest: [u8; 32],
    /// Predicted canonical index (`0..K`) or `-1` when abstaining without an explicit abstain option.
    pub decision_pred: i32,
    /// Whether the decision abstained / failed closed.
    pub abstained: bool,
    /// Structured abstain cause when `abstained == true`.
    pub abstain_reason: Option<AbstainReason>,
    /// `Some(bool)` when `verify_order == true`, `None` for single-pass scoring.
    pub order_consistent: Option<bool>,
    /// Calibrated forward-vs-reverse top-option gap in `Q16` (`Some` when `verify_order == true`).
    pub top_delta_q16: Option<i32>,
    /// Maximum forward-vs-reverse probability shift in ppm (`Some` when `verify_order == true`).
    pub order_max_prob_delta_ppm: Option<u32>,
    /// Top-1 minus top-2 calibrated probability margin in ppm.
    pub margin_ppm: u32,
    /// Top-1 minus top-2 calibrated logit margin in `Q16`.
    pub logit_margin_q16: i64,
    /// Calibrated option probabilities in ppm (`0..=1_000_000`).
    pub probs_ppm: Vec<u32>,
    /// Optional ordinal rubric expected score in `Q16`.
    pub rubric_expected_score_q16: Option<i32>,
    /// Canonical SHA-256 digest over [`Self::encode_canonical_payload`].
    pub receipt_digest: [u8; 32],
}

impl CalibrationReceiptMeta {
    /// Build a sealed receipt metadata commitment from a single-pass scoring
    /// result.
    ///
    /// # Errors
    ///
    /// Returns [`CalibrationError::LengthMismatch`] if
    /// `result.probs_ppm.len() != config.option_count()`, or
    /// [`CalibrationError::Overflow`] if counts exceed `u32::MAX`.
    pub fn from_single(
        config: &CalibrationConfigQ16,
        result: &SingleScoreResultQ16,
    ) -> Result<Self, CalibrationError> {
        if result.probs_ppm.len() != config.option_count() {
            return Err(CalibrationError::LengthMismatch);
        }
        let mut meta = Self {
            decide_schema: SCHEMA_DECIDE_V2,
            receipt_schema: SCHEMA_RECEIPT_V1,
            version: CALIBRATION_RECEIPT_VERSION,
            never_sharpening: true,
            verify_order: false,
            option_count: u32::try_from(config.option_count())
                .map_err(|_| CalibrationError::Overflow)?,
            abstain_idx: match config.abstain_idx() {
                None => None,
                Some(a) => Some(u32::try_from(a).map_err(|_| CalibrationError::Overflow)?),
            },
            n_anchors: u32::try_from(config.n_anchors()).map_err(|_| CalibrationError::Overflow)?,
            beta_q16: config.beta_q16(),
            tau_abstain_q16: config.tau_abstain_q16(),
            delta_max_q16: config.delta_max_q16(),
            abstain_below_ppm: config.abstain_below_ppm(),
            min_margin_ppm: config.min_margin_ppm(),
            min_margin_q16: config.min_margin_q16(),
            config_digest: config.config_digest_sha256(),
            decision_pred: result.decision.pred_i32(),
            abstained: result.decision.is_abstained(),
            abstain_reason: result.decision.abstain_reason(),
            order_consistent: None,
            top_delta_q16: None,
            order_max_prob_delta_ppm: None,
            margin_ppm: result.margin_ppm,
            logit_margin_q16: result.logit_margin_q16,
            probs_ppm: result.probs_ppm.clone(),
            rubric_expected_score_q16: result.rubric_expected_score_q16,
            receipt_digest: [0_u8; 32],
        };
        meta.receipt_digest = sha256(&meta.encode_canonical_payload());
        Ok(meta)
    }

    /// Build a sealed receipt metadata commitment from a dual-pass
    /// `--verify-order` result.
    ///
    /// # Errors
    ///
    /// Returns [`CalibrationError::LengthMismatch`] if
    /// `result.probs_ppm.len() != config.option_count()`, or
    /// [`CalibrationError::Overflow`] if counts exceed `u32::MAX`.
    pub fn from_verify_order(
        config: &CalibrationConfigQ16,
        result: &VerifyOrderResultQ16,
    ) -> Result<Self, CalibrationError> {
        if result.probs_ppm.len() != config.option_count() {
            return Err(CalibrationError::LengthMismatch);
        }
        let mut meta = Self {
            decide_schema: SCHEMA_DECIDE_V2,
            receipt_schema: SCHEMA_RECEIPT_V1,
            version: CALIBRATION_RECEIPT_VERSION,
            never_sharpening: true,
            verify_order: true,
            option_count: u32::try_from(config.option_count())
                .map_err(|_| CalibrationError::Overflow)?,
            abstain_idx: match config.abstain_idx() {
                None => None,
                Some(a) => Some(u32::try_from(a).map_err(|_| CalibrationError::Overflow)?),
            },
            n_anchors: u32::try_from(config.n_anchors()).map_err(|_| CalibrationError::Overflow)?,
            beta_q16: config.beta_q16(),
            tau_abstain_q16: config.tau_abstain_q16(),
            delta_max_q16: config.delta_max_q16(),
            abstain_below_ppm: config.abstain_below_ppm(),
            min_margin_ppm: config.min_margin_ppm(),
            min_margin_q16: config.min_margin_q16(),
            config_digest: config.config_digest_sha256(),
            decision_pred: result.decision.pred_i32(),
            abstained: result.decision.is_abstained(),
            abstain_reason: result.decision.abstain_reason(),
            order_consistent: Some(result.order_consistent),
            top_delta_q16: Some(result.top_delta_q16),
            order_max_prob_delta_ppm: Some(result.order_max_prob_delta_ppm),
            margin_ppm: result.margin_ppm,
            logit_margin_q16: result.logit_margin_q16,
            probs_ppm: result.probs_ppm.clone(),
            rubric_expected_score_q16: result.rubric_expected_score_q16,
            receipt_digest: [0_u8; 32],
        };
        meta.receipt_digest = sha256(&meta.encode_canonical_payload());
        Ok(meta)
    }

    /// Encode all committed receipt fields into a canonical, length-prefixed,
    /// little-endian byte frame (zero floats, zero host/timing metadata).
    #[must_use]
    pub fn encode_canonical_payload(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(RECEIPT_COMMITMENT_DOMAIN);
        push_len_prefixed_str(&mut buf, self.decide_schema);
        push_len_prefixed_str(&mut buf, self.receipt_schema);
        buf.extend_from_slice(&self.version.to_le_bytes());
        buf.push(u8::from(self.never_sharpening));
        buf.push(u8::from(self.verify_order));
        buf.extend_from_slice(&self.option_count.to_le_bytes());
        push_opt_u32(&mut buf, self.abstain_idx);
        buf.extend_from_slice(&self.n_anchors.to_le_bytes());
        buf.extend_from_slice(&self.beta_q16.to_le_bytes());
        buf.extend_from_slice(&self.tau_abstain_q16.to_le_bytes());
        buf.extend_from_slice(&self.delta_max_q16.to_le_bytes());
        push_opt_u32(&mut buf, self.abstain_below_ppm);
        push_opt_u32(&mut buf, self.min_margin_ppm);
        push_opt_i32(&mut buf, self.min_margin_q16);
        buf.extend_from_slice(&self.config_digest);
        buf.extend_from_slice(&self.decision_pred.to_le_bytes());
        buf.push(u8::from(self.abstained));
        match self.abstain_reason {
            None => buf.push(0),
            Some(r) => buf.push(r as u8),
        }
        match self.order_consistent {
            None => buf.push(0),
            Some(false) => buf.push(1),
            Some(true) => buf.push(2),
        }
        push_opt_i32(&mut buf, self.top_delta_q16);
        push_opt_u32(&mut buf, self.order_max_prob_delta_ppm);
        buf.extend_from_slice(&self.margin_ppm.to_le_bytes());
        buf.extend_from_slice(&self.logit_margin_q16.to_le_bytes());
        let probs_len = u32::try_from(self.probs_ppm.len()).unwrap_or(u32::MAX);
        buf.extend_from_slice(&probs_len.to_le_bytes());
        for &p in &self.probs_ppm {
            buf.extend_from_slice(&p.to_le_bytes());
        }
        push_opt_i32(&mut buf, self.rubric_expected_score_q16);
        buf
    }

    /// Recompute the SHA-256 digest over [`Self::encode_canonical_payload`] and
    /// verify exact equality with [`Self::receipt_digest`].
    #[must_use]
    pub fn verify_digest(&self) -> bool {
        sha256(&self.encode_canonical_payload()) == self.receipt_digest
    }

    /// Lowercase 64-hex string of [`Self::receipt_digest`].
    #[must_use]
    pub fn receipt_digest_hex(&self) -> String {
        hex_32(&self.receipt_digest)
    }

    /// Lowercase 64-hex string of [`Self::config_digest`].
    #[must_use]
    pub fn config_digest_hex(&self) -> String {
        hex_32(&self.config_digest)
    }
}

fn push_len_prefixed_str(buf: &mut Vec<u8>, s: &str) {
    let len = u32::try_from(s.len()).unwrap_or(u32::MAX);
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_opt_u32(buf: &mut Vec<u8>, val: Option<u32>) {
    match val {
        None => {
            buf.push(0);
            buf.extend_from_slice(&0_u32.to_le_bytes());
        }
        Some(v) => {
            buf.push(1);
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
}

fn push_opt_i32(buf: &mut Vec<u8>, val: Option<i32>) {
    match val {
        None => {
            buf.push(0);
            buf.extend_from_slice(&0_i32.to_le_bytes());
        }
        Some(v) => {
            buf.push(1);
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn div_round_sym_exact_antisymmetry_and_ties() {
        for den in 1_i64..=17 {
            for num in -100_i64..=100 {
                let pos = div_round_sym(num, den);
                let neg = div_round_sym(-num, den);
                assert_eq!(pos.map(|v| -v), neg, "num={num}, den={den}");
            }
        }
        assert_eq!(div_round_sym(1, 2), Ok(1));
        assert_eq!(div_round_sym(-1, 2), Ok(-1));
        assert_eq!(div_round_sym(3, 2), Ok(2));
        assert_eq!(div_round_sym(-3, 2), Ok(-2));
        assert_eq!(div_round_sym(2, 4), Ok(1));
        assert_eq!(div_round_sym(-2, 4), Ok(-1));
        assert_eq!(div_round_sym(1, 3), Ok(0));
        assert_eq!(div_round_sym(2, 3), Ok(1));
        assert_eq!(div_round_sym(i64::MIN, 1), Ok(i64::MIN));
        assert_eq!(div_round_sym(i64::MIN, 2), Ok(-(1_i64 << 62)));
        assert_eq!(
            div_round_sym(5, 0),
            Err(CalibrationError::InvalidDenominator)
        );
        assert_eq!(
            div_round_sym(5, -3),
            Err(CalibrationError::InvalidDenominator)
        );
    }

    #[test]
    fn exp_and_softmax_boundaries_and_permutation_invariance() {
        assert_eq!(exp_nonpos_q16_to_q24(0), Q24_ONE_U64);
        assert_eq!(exp_nonpos_q16_to_q24(12_345), Q24_ONE_U64);
        assert_eq!(exp_nonpos_q16_to_q24(EXP_UNDERFLOW_CUTOFF_Q16), 0);
        assert_eq!(exp_nonpos_q16_to_q24(i64::MIN), 0);

        let mut prev = Q24_ONE_U64;
        let mut x = 0_i64;
        while x >= EXP_UNDERFLOW_CUTOFF_Q16 {
            let cur = exp_nonpos_q16_to_q24(x);
            assert!(cur <= prev, "non-monotone at x={x}: {cur} > {prev}");
            prev = cur;
            x = x.saturating_sub(509);
        }

        let w = [131_072_i32, -65_536, 98_304, 0, -250_000];
        let probs_fwd = softmax_ppm(&w).unwrap_or_default();
        let w_rev = [-250_000_i32, 0, 98_304, -65_536, 131_072];
        let probs_rev = softmax_ppm(&w_rev).unwrap_or_default();
        let probs_rev_mapped: Vec<u32> = probs_rev.into_iter().rev().collect();
        assert_eq!(probs_fwd, probs_rev_mapped);
    }

    #[test]
    fn strict_argmax_rejects_ties_and_empty() {
        assert_eq!(strict_argmax_i32(&[]), None);
        assert_eq!(strict_argmax_i32(&[42]), Some(0));
        assert_eq!(strict_argmax_i32(&[5, 5]), None);
        assert_eq!(strict_argmax_i32(&[5, 10, 10]), None);
        assert_eq!(strict_argmax_i32(&[10, 5, 10]), None);
        assert_eq!(strict_argmax_i32(&[10, 5, 11]), Some(2));
        assert_eq!(strict_argmax_i32(&[i32::MIN, i32::MIN]), None);
        assert_eq!(strict_argmax_i32(&[i32::MIN, i32::MAX]), Some(1));
    }

    #[test]
    fn rubric_expected_score_convex_and_reversible() {
        let probs = [100_000_u32, 200_000, 300_000, 250_000, 150_000];
        let scores = [0_i32, 16_384, 32_768, 49_152, 65_536];
        let e1 = rubric_expected_score_q16(&probs, &scores);
        let probs_rev: Vec<u32> = probs.into_iter().rev().collect();
        let scores_rev: Vec<i32> = scores.into_iter().rev().collect();
        let e2 = rubric_expected_score_q16(&probs_rev, &scores_rev);
        assert_eq!(e1, e2);

        let p_off = [333_333_u32, 333_333, 333_333];
        let s_const = [65_536_i32, 65_536, 65_536];
        assert_eq!(rubric_expected_score_q16(&p_off, &s_const), Ok(65_536));

        assert_eq!(
            rubric_expected_score_q16(&[0, 0], &[0, 65_536]),
            Err(CalibrationError::ZeroProbabilityMass)
        );
        assert_eq!(
            rubric_expected_score_q16(&[500_000], &[0, 65_536]),
            Err(CalibrationError::LengthMismatch)
        );
    }

    #[test]
    fn config_fails_closed_on_invalid_inputs() {
        let b = [100_i32, -100, 0];
        let p = [200_i32, 0, -200];

        assert_eq!(
            CalibrationConfigQ16::new(&b, &p, Some(2), 0, 0, Q16_ONE),
            Err(CalibrationError::NeverSharpeningViolated)
        );
        assert_eq!(
            CalibrationConfigQ16::new(&b, &p, Some(2), Q16_ONE_U32.saturating_add(1), 0, Q16_ONE),
            Err(CalibrationError::NeverSharpeningViolated)
        );
        assert_eq!(
            DecideParamsQ16::new(0, 0, Q16_ONE),
            Err(CalibrationError::NeverSharpeningViolated)
        );
        assert_eq!(
            DecideParamsQ16::new(65_537, 0, Q16_ONE),
            Err(CalibrationError::NeverSharpeningViolated)
        );
        assert_eq!(
            CalibrationConfigQ16::new(&b, &p, Some(3), Q16_ONE_U32, 0, Q16_ONE),
            Err(CalibrationError::InvalidAbstainIndex)
        );
        assert_eq!(
            CalibrationConfigQ16::new(&b, &[200, -200], None, Q16_ONE_U32, 0, Q16_ONE),
            Err(CalibrationError::LengthMismatch)
        );
        assert_eq!(
            CalibrationConfigQ16::new(&[], &[], None, Q16_ONE_U32, 0, Q16_ONE),
            Err(CalibrationError::InvalidOptionCount)
        );
        assert_eq!(
            CalibrationConfigQ16::new(&[0], &[0], None, Q16_ONE_U32, 0, Q16_ONE),
            Err(CalibrationError::InvalidOptionCount)
        );
        assert_eq!(
            CalibrationConfigQ16::new(&b, &p, None, Q16_ONE_U32, 0, -1),
            Err(CalibrationError::InvalidDeltaMax)
        );
        assert_eq!(
            CalibrationConfigQ16::new(&b, &[200, 0, -199], None, Q16_ONE_U32, 0, Q16_ONE),
            Err(CalibrationError::NonAntisymmetricSlotBias)
        );
        assert_eq!(
            CalibrationConfigQ16::new(&b, &[200, 1, -200], None, Q16_ONE_U32, 0, Q16_ONE),
            Err(CalibrationError::NonAntisymmetricSlotBias)
        );

        let valid = CalibrationConfigQ16::new(&b, &p, Some(2), Q16_ONE_U32, 0, Q16_ONE);
        assert!(valid.is_ok());
        if let Ok(cfg) = valid {
            assert_eq!(
                cfg.clone()
                    .with_abstain_below_ppm(PPM_SCALE.saturating_add(1)),
                Err(CalibrationError::InvalidProbabilityThreshold)
            );
            assert_eq!(
                cfg.clone().with_min_margin_ppm(PPM_SCALE.saturating_add(1)),
                Err(CalibrationError::InvalidProbabilityThreshold)
            );
            assert_eq!(
                cfg.with_min_margin_q16(-1),
                Err(CalibrationError::InvalidMarginThreshold)
            );
        }
    }

    #[test]
    fn min_margin_q16_gate_and_receipt_tamper_detection() {
        let b = [0_i32, 0, 0];
        let p = [0_i32, 0, 0];
        let cfg = CalibrationConfigQ16::new(&b, &p, Some(2), Q16_ONE_U32, 0, Q16_ONE)
            .and_then(|c| c.with_min_margin_q16(50_000));
        assert!(cfg.is_ok());
        if let Ok(cfg) = cfg {
            let z = [100_000_i32, 60_000, -160_000];
            let single = score_single_q16(&z, &cfg, None);
            assert!(single.is_ok());
            if let Ok(s) = single {
                assert_eq!(s.logit_margin_q16, 40_000);
                assert_eq!(
                    s.decision,
                    DecisionQ16::Abstain {
                        abstain_idx: Some(2),
                        reason: AbstainReason::MarginBelowThreshold,
                    }
                );
            }
            let ver = score_verify_order_q16(&z, &z, &cfg, None);
            assert!(ver.is_ok());
            if let Ok(v) = ver {
                assert!(v.order_consistent);
                assert_eq!(v.logit_margin_q16, 40_000);
                assert_eq!(
                    v.decision,
                    DecisionQ16::Abstain {
                        abstain_idx: Some(2),
                        reason: AbstainReason::MarginBelowThreshold,
                    }
                );
            }
        }

        let cfg2 = CalibrationConfigQ16::new(
            &[1000, -1000, 0],
            &[500, 0, -500],
            Some(2),
            32_768,
            0,
            Q16_ONE,
        )
        .map(|c| c.with_n_anchors(12));
        assert!(cfg2.is_ok());
        if let Ok(cfg2) = cfg2 {
            let zf = [150_000_i32, -50_000, -100_000];
            let zr = [148_000_i32, -48_000, -100_000];
            let s = score_single_q16(&zf, &cfg2, None);
            let v = score_verify_order_q16(&zf, &zr, &cfg2, None);
            assert!(s.is_ok() && v.is_ok());
            if let (Ok(s), Ok(v)) = (s, v) {
                let ms = CalibrationReceiptMeta::from_single(&cfg2, &s);
                let mv = CalibrationReceiptMeta::from_verify_order(&cfg2, &v);
                assert!(ms.is_ok() && mv.is_ok());
                if let (Ok(ms), Ok(mut mv)) = (ms, mv) {
                    assert!(ms.verify_digest());
                    assert!(mv.verify_digest());
                    assert_eq!(ms.decide_schema, SCHEMA_DECIDE_V2);
                    assert_eq!(ms.receipt_schema, SCHEMA_RECEIPT_V1);
                    assert!(ms.never_sharpening && mv.never_sharpening);
                    assert!(!ms.verify_order && mv.verify_order);
                    assert_ne!(ms.receipt_digest, mv.receipt_digest);
                    assert_eq!(ms.config_digest, mv.config_digest);
                    assert_eq!(mv.receipt_digest_hex().len(), 64);

                    mv.margin_ppm = mv.margin_ppm.wrapping_add(1);
                    assert!(!mv.verify_digest());
                }
            }
        }
    }
}
