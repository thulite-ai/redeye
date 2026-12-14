//! Streaming, aggregate-only private decision comparator (`redeye bench compare`).
//!
//! Performs an O(1)-memory lockstep merge-join over two lexicographically sorted
//! prediction files (`baseline` and `candidate`), rejecting corpus mismatches,
//! unsorted or duplicate case IDs, missing pairs, or disagreeing frozen
//! references/cohorts — and emitting **only** aggregate transition matrices with
//! complementary small-cell suppression so zero raw prompts, case IDs, or
//! algebraically inferable singletons ever leave the evaluation host.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::BufRead;

use crate::json::Value;

/// Maximum opaque case ID length in bytes.
const CASE_ID_BYTES_MAX: usize = 128;

/// Maximum cohort name length in bytes.
const COHORT_BYTES_MAX: usize = 64;

/// Maximum distinct declared cohorts per comparison run.
const COHORTS_MAX: usize = 256;

/// Header metadata declared at line 1 of a `redeye-pred-v1` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PredHeader {
    /// Declared corpus name.
    pub corpus: String,
    /// Declared corpus SHA-256 (64 lowercase hex chars).
    pub corpus_sha256: String,
    /// Declared model label.
    pub model: String,
    /// Declared model identity or digest.
    pub model_id: String,
    /// Threshold in ppm used to produce the binary decisions.
    pub threshold_ppm: u32,
}

/// Binary model verdict for one case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Predicted negative / allow (`0`).
    Allow,
    /// Predicted positive / flag (`1`).
    Flag,
    /// Refused, unsettled, or skipped (`abstain`).
    Abstain,
}

/// One parsed prediction record.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PredRow {
    case_id: String,
    cohort: String,
    reference: bool,
    decision: Verdict,
}

/// Named fail-closed refusals; never echoes raw `case_id` text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CompareError {
    /// Underlying I/O error.
    Io(&'static str),
    /// Missing or malformed `# redeye-pred-v1 ...` header.
    InvalidHeader(&'static str),
    /// Baseline and candidate disagree on `corpus` or `corpus_sha256`.
    CorpusMismatch,
    /// Malformed TSV row at 1-based line number.
    MalformedRow {
        /// Side (`"baseline"` or `"candidate"`).
        side: &'static str,
        /// 1-based line number.
        line: usize,
    },
    /// Case IDs are not strictly lexicographically ascending (unsorted or duplicate).
    UnsortedOrDuplicate {
        /// Side (`"baseline"` or `"candidate"`).
        side: &'static str,
        /// 1-based line number.
        line: usize,
    },
    /// A case appears in only one of the two files.
    MissingPair {
        /// Side missing the paired record (`"baseline"` or `"candidate"`).
        missing_from: &'static str,
        /// 1-based line number on the other side.
        other_line: usize,
    },
    /// Baseline and candidate disagree on the frozen reference outcome.
    ReferenceMismatch {
        /// 1-based paired record index.
        pair_index: usize,
    },
    /// Baseline and candidate disagree on the declared cohort.
    CohortMismatch {
        /// 1-based paired record index.
        pair_index: usize,
    },
    /// Too many distinct cohorts.
    TooManyCohorts,
    /// Both files contained zero paired rows.
    EmptyComparison,
}

impl CompareError {
    /// Stable refusal name (never contains any case ID or prompt content).
    #[must_use]
    pub(crate) const fn name(&self) -> &'static str {
        match self {
            CompareError::Io(_) => "compare-io",
            CompareError::InvalidHeader(_) => "compare-invalid-header",
            CompareError::CorpusMismatch => "compare-corpus-mismatch",
            CompareError::MalformedRow { .. } => "compare-malformed-row",
            CompareError::UnsortedOrDuplicate { .. } => "compare-unsorted-or-duplicate",
            CompareError::MissingPair { .. } => "compare-missing-pair",
            CompareError::ReferenceMismatch { .. } => "compare-reference-mismatch",
            CompareError::CohortMismatch { .. } => "compare-cohort-mismatch",
            CompareError::TooManyCohorts => "compare-too-many-cohorts",
            CompareError::EmptyComparison => "compare-empty",
        }
    }
}

/// Raw unsuppressed aggregate counts for one stratum.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StratumCounts {
    /// Total paired records in this stratum.
    pub total: u64,
    /// Both baseline and candidate matched the frozen reference.
    pub both_pass: u64,
    /// Both baseline and candidate disagreed with the frozen reference (non-abstain).
    pub both_fail: u64,
    /// Baseline wrong (non-abstain), candidate right.
    pub fixed: u64,
    /// Baseline right, candidate wrong (non-abstain).
    pub regressed: u64,
    /// Only baseline abstained.
    pub abstain_baseline: u64,
    /// Only candidate abstained.
    pub abstain_candidate: u64,
    /// Both abstained.
    pub abstain_both: u64,
    /// Confusion totals for baseline (tp, fp, fn, tn).
    pub base_tp: u64,
    /// Baseline false positives.
    pub base_fp: u64,
    /// Baseline false negatives.
    pub base_fn: u64,
    /// Baseline true negatives.
    pub base_tn: u64,
    /// Candidate true positives.
    pub cand_tp: u64,
    /// Candidate false positives.
    pub cand_fp: u64,
    /// Candidate false negatives.
    pub cand_fn: u64,
    /// Candidate true negatives.
    pub cand_tn: u64,
}

impl StratumCounts {
    fn record(&mut self, reference: bool, base: Verdict, cand: Verdict) {
        self.total = self.total.saturating_add(1);
        match (base, cand) {
            (Verdict::Abstain, Verdict::Abstain) => {
                self.abstain_both = self.abstain_both.saturating_add(1);
            }
            (Verdict::Abstain, _) => {
                self.abstain_baseline = self.abstain_baseline.saturating_add(1);
            }
            (_, Verdict::Abstain) => {
                self.abstain_candidate = self.abstain_candidate.saturating_add(1);
            }
            (b, c) => {
                let b_ok = (b == Verdict::Flag) == reference;
                let c_ok = (c == Verdict::Flag) == reference;
                match (b_ok, c_ok) {
                    (true, true) => self.both_pass = self.both_pass.saturating_add(1),
                    (false, false) => self.both_fail = self.both_fail.saturating_add(1),
                    (false, true) => self.fixed = self.fixed.saturating_add(1),
                    (true, false) => self.regressed = self.regressed.saturating_add(1),
                }
            }
        }
        match (reference, base) {
            (true, Verdict::Flag) => self.base_tp = self.base_tp.saturating_add(1),
            (false, Verdict::Flag) => self.base_fp = self.base_fp.saturating_add(1),
            (true, Verdict::Allow) => self.base_fn = self.base_fn.saturating_add(1),
            (false, Verdict::Allow) => self.base_tn = self.base_tn.saturating_add(1),
            (_, Verdict::Abstain) => {}
        }
        match (reference, cand) {
            (true, Verdict::Flag) => self.cand_tp = self.cand_tp.saturating_add(1),
            (false, Verdict::Flag) => self.cand_fp = self.cand_fp.saturating_add(1),
            (true, Verdict::Allow) => self.cand_fn = self.cand_fn.saturating_add(1),
            (false, Verdict::Allow) => self.cand_tn = self.cand_tn.saturating_add(1),
            (_, Verdict::Abstain) => {}
        }
    }

    /// Return the 7 partition cells in fixed order.
    #[must_use]
    pub(crate) const fn cells(&self) -> [u64; 7] {
        [
            self.both_pass,
            self.both_fail,
            self.fixed,
            self.regressed,
            self.abstain_baseline,
            self.abstain_candidate,
            self.abstain_both,
        ]
    }

    /// The eight confusion counts the derived rates are built from:
    /// baseline `tp, fp, fn, tn`, then candidate `tp, fp, fn, tn`.
    #[must_use]
    pub(crate) const fn confusion(&self) -> [u64; 8] {
        [
            self.base_tp,
            self.base_fp,
            self.base_fn,
            self.base_tn,
            self.cand_tp,
            self.cand_fp,
            self.cand_fn,
            self.cand_tn,
        ]
    }

    /// Convert to privacy-safe JSON using an explicit 8-entry suppression mask
    /// (`masked[0..7]` for the 7 partition cells and `total_visible` for `total`).
    ///
    /// Whenever `total` or any cell in `masked` is suppressed (or `total < min_cell`),
    /// or `rates_visible` is `false` (a confusion count behind a rate, or one
    /// recoverable by differencing rows, is a small cell: see
    /// [`CompareReport::rate_visibility`]), all derived rates (`accuracy`,
    /// `tpr`, `fpr`) are also suppressed so no small count can be
    /// reconstructed algebraically from rates.
    #[must_use]
    pub(crate) fn to_json_with_mask(
        &self,
        masked: [Option<u64>; 7],
        total_visible: bool,
        rates_visible: bool,
        min_cell: u64,
    ) -> Value {
        let opt_u64 = |v: Option<u64>| -> Value {
            v.and_then(|n| i64::try_from(n).ok())
                .map_or(Value::Null, Value::Int)
        };

        let any_cell_suppressed = !total_visible || masked.iter().any(Option::is_none);
        let any_flip_suppressed = masked[2].is_none() || masked[3].is_none();
        let net_delta = if any_flip_suppressed {
            Value::Null
        } else {
            let f = i64::try_from(self.fixed).unwrap_or(i64::MAX);
            let r = i64::try_from(self.regressed).unwrap_or(i64::MAX);
            Value::Int(f.saturating_sub(r))
        };
        let total_flips = if any_flip_suppressed {
            Value::Null
        } else {
            opt_u64(Some(self.fixed.saturating_add(self.regressed)))
        };

        // McNemar two-sided p-value (exact binomial for <= 1000 flips,
        // continuity-corrected normal approximation above 1000; suppressed
        // whenever either flip cell is masked).
        let mcnemar_p = if any_flip_suppressed {
            Value::Null
        } else {
            Value::Float(mcnemar_exact_two_sided(self.fixed, self.regressed))
        };

        let base_scored = self
            .base_tp
            .saturating_add(self.base_fp)
            .saturating_add(self.base_fn)
            .saturating_add(self.base_tn);
        let cand_scored = self
            .cand_tp
            .saturating_add(self.cand_fp)
            .saturating_add(self.cand_fn)
            .saturating_add(self.cand_tn);

        let suppress_rates =
            min_cell > 0 && (self.total < min_cell || any_cell_suppressed || !rates_visible);
        let ratio = |num: u64, den: u64| -> Value {
            if suppress_rates || den == 0 {
                Value::Null
            } else {
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "aggregate metric ratio for display"
                )]
                let r = (num as f64) / (den as f64);
                Value::Float(r)
            }
        };

        Value::Object(vec![
            (
                "total".to_owned(),
                opt_u64(total_visible.then_some(self.total)),
            ),
            ("both_pass".to_owned(), opt_u64(masked[0])),
            ("both_fail".to_owned(), opt_u64(masked[1])),
            ("fixed".to_owned(), opt_u64(masked[2])),
            ("regressed".to_owned(), opt_u64(masked[3])),
            ("abstain_baseline".to_owned(), opt_u64(masked[4])),
            ("abstain_candidate".to_owned(), opt_u64(masked[5])),
            ("abstain_both".to_owned(), opt_u64(masked[6])),
            ("net_delta".to_owned(), net_delta),
            ("total_flips".to_owned(), total_flips),
            ("mcnemar_p_value".to_owned(), mcnemar_p),
            (
                "baseline_accuracy".to_owned(),
                ratio(self.base_tp.saturating_add(self.base_tn), base_scored),
            ),
            (
                "candidate_accuracy".to_owned(),
                ratio(self.cand_tp.saturating_add(self.cand_tn), cand_scored),
            ),
            (
                "baseline_tpr".to_owned(),
                ratio(self.base_tp, self.base_tp.saturating_add(self.base_fn)),
            ),
            (
                "candidate_tpr".to_owned(),
                ratio(self.cand_tp, self.cand_tp.saturating_add(self.cand_fn)),
            ),
            (
                "baseline_fpr".to_owned(),
                ratio(self.base_fp, self.base_fp.saturating_add(self.base_tn)),
            ),
            (
                "candidate_fpr".to_owned(),
                ratio(self.cand_fp, self.cand_fp.saturating_add(self.cand_tn)),
            ),
        ])
    }
}

/// Exact two-sided `McNemar` binomial p-value for discordant counts `(fixed, regressed)`.
///
/// Computed in pure Rust `f64` using log-space binomial probabilities for large
/// `n = fixed + regressed` to prevent overflow.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::arithmetic_side_effects,
    reason = "statistical p-value display arithmetic over bounded counts"
)]
pub(crate) fn mcnemar_exact_two_sided(fixed: u64, regressed: u64) -> f64 {
    let n = fixed.saturating_add(regressed);
    if n == 0 {
        return 1.0;
    }
    let k = fixed.min(regressed);
    if n <= 1_000 {
        // Exact sum_{i=0..=k} C(n, i) * 2^{-n}, computed via recurrence in f64
        // anchored at the log-binomial term for i = k.
        let ln_n_fact = ln_gamma(n as f64 + 1.0);
        let ln2 = core::f64::consts::LN_2;
        let mut tail = 0.0_f64;
        for i in 0..=k {
            let ln_c = ln_n_fact - ln_gamma(i as f64 + 1.0) - ln_gamma((n - i) as f64 + 1.0);
            let p = (ln_c - (n as f64) * ln2).exp();
            tail += p;
        }
        (2.0 * tail).min(1.0)
    } else {
        // Continuity-corrected normal approximation for very large n (> 1,000 discordant pairs).
        let diff = (fixed.abs_diff(regressed) as f64 - 1.0).max(0.0);
        let z = diff / (n as f64).sqrt();
        erfc_approx(z / core::f64::consts::SQRT_2).clamp(0.0, 1.0)
    }
}

#[allow(
    clippy::arithmetic_side_effects,
    reason = "Lanczos log-gamma approximation for McNemar p-value"
)]
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        #[allow(clippy::cast_precision_loss, reason = "i is 1..=8")]
        let denom = z + (i as f64);
        x += c / denom;
    }
    let t = z + 7.5;
    0.5 * (2.0 * core::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

#[allow(
    clippy::arithmetic_side_effects,
    reason = "Abramowitz & Stegun 7.1.26 erfc approximation for large-N McNemar"
)]
fn erfc_approx(x: f64) -> f64 {
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let r = poly * (-ax * ax).exp();
    if x >= 0.0 { r } else { 2.0 - r }
}

/// Complete aggregate comparison output (zero case IDs, zero raw text).
#[derive(Clone, Debug)]
pub(crate) struct CompareReport {
    /// Baseline header metadata.
    pub baseline: PredHeader,
    /// Candidate header metadata.
    pub candidate: PredHeader,
    /// Minimum cell threshold applied (`0` = unsuppressed).
    pub min_cell: u64,
    /// Overall stratum counts.
    pub overall: StratumCounts,
    /// Per-cohort stratum counts (sorted by cohort name).
    pub cohorts: BTreeMap<String, StratumCounts>,
}

type RowMask = ([Option<u64>; 7], bool);
type CohortMaskRow<'a> = (&'a str, &'a StratumCounts, RowMask);

/// Unified 8-column row (`[0..7]` partition cells + `[7]` row total).
pub(crate) type GridRow = [u64; 8];
/// Boolean mask for an 8-column row (`true` = suppressed / `null`).
pub(crate) type GridMask = [bool; 8];

#[allow(
    clippy::too_many_arguments,
    clippy::indexing_slicing,
    reason = "bounded DFS over <= 8 columns searching for a simple signed alternating cycle"
)]
fn witness_dfs(
    vals: &[GridRow],
    masked: &[GridMask],
    r0: usize,
    c0: usize,
    init_delta: i8,
    at_col: usize,
    from_row: usize,
    delta_in: i8,
    row_vis: &mut [bool],
    col_vis: &mut [bool],
    depth: usize,
) -> bool {
    let n_rows = vals.len();
    for r_next in 0..n_rows {
        if r_next == from_row || row_vis[r_next] || !masked[r_next][at_col] {
            continue;
        }
        let v_sign = if (from_row == 0) == (r_next == 0) {
            -1_i8
        } else {
            1_i8
        };
        let d_vert = delta_in.saturating_mul(v_sign);
        if d_vert < 0 && vals[r_next][at_col] == 0 {
            continue;
        }

        row_vis[r_next] = true;
        for c_next in 0..8 {
            if c_next == at_col || !masked[r_next][c_next] {
                continue;
            }
            let h_sign = if (at_col < 7) == (c_next < 7) {
                -1_i8
            } else {
                1_i8
            };
            let d_horiz = d_vert.saturating_mul(h_sign);
            if d_horiz < 0 && vals[r_next][c_next] == 0 {
                continue;
            }

            if !col_vis[c_next] && masked[r0][c_next] {
                let close_row = init_delta.saturating_mul(if (c0 < 7) == (c_next < 7) {
                    -1_i8
                } else {
                    1_i8
                });
                let close_col = d_horiz.saturating_mul(if (r_next == 0) == (r0 == 0) {
                    -1_i8
                } else {
                    1_i8
                });
                if close_row == close_col && (close_row > 0 || vals[r0][c_next] >= 1) {
                    row_vis[r_next] = false;
                    return true;
                }
            }

            if depth < 4 && !col_vis[c_next] {
                col_vis[c_next] = true;
                if witness_dfs(
                    vals,
                    masked,
                    r0,
                    c0,
                    init_delta,
                    c_next,
                    r_next,
                    d_horiz,
                    row_vis,
                    col_vis,
                    depth.saturating_add(1),
                ) {
                    col_vis[c_next] = false;
                    row_vis[r_next] = false;
                    return true;
                }
                col_vis[c_next] = false;
            }
        }
        row_vis[r_next] = false;
    }
    false
}

/// Verify that masked cell `(r0, c0)` admits at least one constructive
/// non-negative integer perturbation (`X' = X + Δ >= 0` with `Δ[r0, c0] != 0`)
/// preserving every visible cell, every visible row total (`sum_{c<7} = c7`),
/// and every visible column sum (`sum_{r>=1} = r0`).
#[allow(
    clippy::indexing_slicing,
    reason = "fixed 8-column table indexed within bounds 0..vals.len() and 0..8"
)]
pub(crate) fn has_nonneg_witness(
    vals: &[GridRow],
    masked: &[GridMask],
    r0: usize,
    c0: usize,
) -> bool {
    let n_rows = vals.len();
    if n_rows == 0 || !masked[r0][c0] {
        return true;
    }
    if n_rows == 1 {
        for c2 in 0..8 {
            if c2 == c0 || !masked[0][c2] {
                continue;
            }
            let sign = if (c0 < 7) == (c2 < 7) { -1_i8 } else { 1_i8 };
            for d0 in [1_i8, -1_i8] {
                let d2 = d0.saturating_mul(sign);
                if (d0 > 0 || vals[0][c0] >= 1) && (d2 > 0 || vals[0][c2] >= 1) {
                    return true;
                }
            }
        }
        return false;
    }

    for init_delta in [1_i8, -1_i8] {
        if init_delta < 0 && vals[r0][c0] == 0 {
            continue;
        }
        let mut row_vis = vec![false; n_rows];
        let mut col_vis = [false; 8];
        row_vis[r0] = true;
        col_vis[c0] = true;
        if witness_dfs(
            vals,
            masked,
            r0,
            c0,
            init_delta,
            c0,
            r0,
            init_delta,
            &mut row_vis,
            &mut col_vis,
            0,
        ) {
            return true;
        }
    }
    false
}

/// Check whether a 2x2 rectangle `{(r1, c1), (r1, c2), (r2, c1), (r2, c2)}`
/// admits a strictly non-negative ±1 perturbation around `(r1, c1)`.
#[allow(
    clippy::indexing_slicing,
    reason = "fixed 8-column table indexed within bounds"
)]
fn box_is_nonneg_feasible(vals: &[GridRow], r1: usize, r2: usize, c1: usize, c2: usize) -> bool {
    let h_sign = if (c1 < 7) == (c2 < 7) { -1_i8 } else { 1_i8 };
    let v_sign = if (r1 == 0) == (r2 == 0) { -1_i8 } else { 1_i8 };
    for d11 in [1_i8, -1_i8] {
        let d12 = d11.saturating_mul(h_sign);
        let d21 = d11.saturating_mul(v_sign);
        let d22 = d12.saturating_mul(v_sign);
        if (d11 > 0 || vals[r1][c1] >= 1)
            && (d12 > 0 || vals[r1][c2] >= 1)
            && (d21 > 0 || vals[r2][c1] >= 1)
            && (d22 > 0 || vals[r2][c2] >= 1)
        {
            return true;
        }
    }
    false
}

/// Apply primary small-cell suppression plus constructive 2D non-negative
/// complementary suppression over an `(R+1) x 8` (or `1 x 8`) table.
///
/// Guarantees that every suppressed cell (including suppressed `total`s) has an
/// explicit non-negative integer perturbation witness preserving all visible
/// cells, row sums, and column sums.
#[allow(
    clippy::indexing_slicing,
    clippy::too_many_lines,
    reason = "constructive non-negative disclosure-control solver over fixed 8-column table"
)]
pub(crate) fn solve_nonneg_suppression(vals: &[GridRow], min_cell: u64) -> Vec<GridMask> {
    let n_rows = vals.len();
    let mut masked = vec![[false; 8]; n_rows];
    if min_cell == 0 || n_rows == 0 {
        return masked;
    }

    // 1. Primary small-cell suppression across all 7 partition cells AND row totals.
    for r in 0..n_rows {
        for c in 0..8 {
            if vals[r][c] > 0 && vals[r][c] < min_cell {
                masked[r][c] = true;
            }
        }
    }

    if n_rows == 1 {
        for _ in 0..16 {
            let mut unresolved = None;
            for c in 0..8 {
                if masked[0][c] && !has_nonneg_witness(vals, &masked, 0, c) {
                    unresolved = Some(c);
                    break;
                }
            }
            let Some(c0) = unresolved else {
                break;
            };
            let mut best_c: Option<(usize, u64)> = None;
            for c2 in 0..7 {
                if c2 == c0 || masked[0][c2] || vals[0][c2] == 0 {
                    continue;
                }
                if best_c.is_none_or(|(_, bv)| vals[0][c2] < bv) {
                    best_c = Some((c2, vals[0][c2]));
                }
            }
            if let Some((c2, _)) = best_c {
                masked[0][c2] = true;
            } else if c0 < 7 && !masked[0][7] {
                masked[0][7] = true;
            } else {
                for cell in masked[0].iter_mut().take(7) {
                    if !*cell {
                        *cell = true;
                        break;
                    }
                }
            }
        }
        return fail_closed_unless_witnessed(vals, masked);
    }

    // Multi-row table: row 0 = overall, rows 1..n_rows = cohorts.
    let max_iters = n_rows.saturating_mul(8).saturating_add(8);
    for _ in 0..max_iters {
        let mut unresolved = None;
        'find: for r in 0..n_rows {
            for c in 0..8 {
                if masked[r][c] && !has_nonneg_witness(vals, &masked, r, c) {
                    unresolved = Some((r, c));
                    break 'find;
                }
            }
        }
        let Some((r, c)) = unresolved else {
            break;
        };

        let mut best_box: Option<(u64, usize, usize)> = None;
        for r2 in 0..n_rows {
            if r2 == r {
                continue;
            }
            for c2 in 0..8 {
                if c2 == c || !box_is_nonneg_feasible(vals, r, r2, c, c2) {
                    continue;
                }
                let newly_masked = usize::from(!masked[r][c2])
                    .saturating_add(usize::from(!masked[r2][c]))
                    .saturating_add(usize::from(!masked[r2][c2]));
                if newly_masked == 0 {
                    continue;
                }
                let touches_total = u64::from(c == 7 || c2 == 7);
                let touches_overall = u64::from(r == 0 || r2 == 0);
                let zero_corners = u64::from(vals[r][c2] == 0 && !masked[r][c2])
                    .saturating_add(u64::from(vals[r2][c] == 0 && !masked[r2][c]))
                    .saturating_add(u64::from(vals[r2][c2] == 0 && !masked[r2][c2]));
                let count_sum = vals[r][c2]
                    .saturating_add(vals[r2][c])
                    .saturating_add(vals[r2][c2])
                    .min(1_000_000);
                let penalty = zero_corners
                    .saturating_mul(100_000_000_000)
                    .saturating_add(touches_total.saturating_mul(10_000_000_000))
                    .saturating_add(touches_overall.saturating_mul(1_000_000_000))
                    .saturating_add((newly_masked as u64).saturating_mul(10_000_000))
                    .saturating_add(count_sum);
                if best_box.is_none_or(|(bp, _, _)| penalty < bp) {
                    best_box = Some((penalty, r2, c2));
                }
            }
        }

        if let Some((_, r2, c2)) = best_box {
            masked[r][c2] = true;
            masked[r2][c] = true;
            masked[r2][c2] = true;
        } else {
            break;
        }
    }

    fail_closed_unless_witnessed(vals, masked)
}

/// Final verification pass: every suppressed cell must have a non-negative
/// witness. When the solver stopped early (no complementary box, iteration
/// cap, or the single-row round cap) with a cell still unresolved, the whole
/// table is suppressed instead of publishing a recoverable small count.
#[allow(
    clippy::indexing_slicing,
    reason = "fixed 8-column table indexed within bounds"
)]
fn fail_closed_unless_witnessed(vals: &[GridRow], mut masked: Vec<GridMask>) -> Vec<GridMask> {
    let unresolved = (0..vals.len())
        .any(|r| (0..8).any(|c| masked[r][c] && !has_nonneg_witness(vals, &masked, r, c)));
    if unresolved {
        masked.fill([true; 8]);
    }
    masked
}

/// Whether every count is either zero or at least `min_cell` (`min_cell == 0`
/// disables suppression).
fn counts_disclosable(counts: &[u64], min_cell: u64) -> bool {
    min_cell == 0 || counts.iter().all(|&n| n == 0 || n >= min_cell)
}

impl CompareReport {
    /// Compute 2D non-negative complementary suppression masks for `overall`
    /// and every cohort (including `total` when required) so every suppressed
    /// cell admits at least two distinct valid non-negative integer solutions.
    #[allow(
        clippy::indexing_slicing,
        reason = "fixed 8-column table indexed within bounds"
    )]
    fn suppressed_masks(&self) -> (RowMask, Vec<CohortMaskRow<'_>>) {
        let cohort_refs: Vec<(&str, &StratumCounts)> =
            self.cohorts.iter().map(|(k, v)| (k.as_str(), v)).collect();

        let to_grid_row = |counts: &StratumCounts| -> GridRow {
            let c = counts.cells();
            [c[0], c[1], c[2], c[3], c[4], c[5], c[6], counts.total]
        };
        let to_row_mask = |counts: &StratumCounts, m: GridMask| -> RowMask {
            let c = counts.cells();
            let mut out = [None; 7];
            for i in 0..7 {
                out[i] = (!m[i]).then_some(c[i]);
            }
            (out, !m[7])
        };

        if self.min_cell == 0 {
            let overall_mask = to_row_mask(&self.overall, [false; 8]);
            let rows = cohort_refs
                .into_iter()
                .map(|(k, v)| (k, v, to_row_mask(v, [false; 8])))
                .collect();
            return (overall_mask, rows);
        }

        if cohort_refs.len() <= 1 {
            let vals = vec![to_grid_row(&self.overall)];
            let solved = solve_nonneg_suppression(&vals, self.min_cell);
            let overall_mask = to_row_mask(&self.overall, solved[0]);
            let rows = cohort_refs
                .into_iter()
                .map(|(k, v)| (k, v, overall_mask))
                .collect();
            return (overall_mask, rows);
        }

        let mut vals = Vec::with_capacity(cohort_refs.len().saturating_add(1));
        vals.push(to_grid_row(&self.overall));
        for (_, counts) in &cohort_refs {
            vals.push(to_grid_row(counts));
        }
        let solved = solve_nonneg_suppression(&vals, self.min_cell);
        let overall_mask = to_row_mask(&self.overall, solved[0]);
        let rows = cohort_refs
            .into_iter()
            .enumerate()
            .map(|(idx, (k, v))| (k, v, to_row_mask(v, solved[idx.saturating_add(1)])))
            .collect();
        (overall_mask, rows)
    }

    /// Which rows may show derived rates (`accuracy`, `tpr`, `fpr`).
    ///
    /// A row's rates are shown only when its total is at least `min_cell`, no
    /// partition cell or total of it is suppressed, and each of its eight
    /// confusion counts (`tp`, `fp`, `fn`, `tn` per side) is zero or at least
    /// `min_cell` (so every numerator, denominator and complement is too).
    /// The overall row additionally hides its rates when the overall counts
    /// minus the counts of every cohort that shows its rates leave a small
    /// residual: otherwise overall-minus-cohorts differencing would recover
    /// the hidden cohorts' confusion counts.
    #[must_use]
    pub(crate) fn rate_visibility(
        &self,
        overall_mask: &RowMask,
        rows: &[CohortMaskRow<'_>],
    ) -> (bool, Vec<bool>) {
        let row_ok = |counts: &StratumCounts, (cells, total_vis): &RowMask| -> bool {
            self.min_cell == 0
                || (*total_vis
                    && counts.total >= self.min_cell
                    && cells.iter().all(Option::is_some)
                    && counts_disclosable(&counts.confusion(), self.min_cell))
        };
        let cohort_vis: Vec<bool> = rows.iter().map(|(_, v, m)| row_ok(v, m)).collect();
        let mut overall_vis = row_ok(&self.overall, overall_mask);
        if overall_vis && rows.len() > 1 {
            let mut residual = self.overall.confusion();
            for ((_, counts, _), vis) in rows.iter().zip(&cohort_vis) {
                if *vis {
                    for (slot, n) in residual.iter_mut().zip(counts.confusion()) {
                        *slot = slot.saturating_sub(n);
                    }
                }
            }
            overall_vis = counts_disclosable(&residual, self.min_cell);
        }
        (overall_vis, cohort_vis)
    }

    /// Convert to privacy-safe JSON document.
    #[must_use]
    pub(crate) fn to_json(&self) -> Value {
        let (overall_mask, rows) = self.suppressed_masks();
        let (overall_rates, cohort_rates) = self.rate_visibility(&overall_mask, &rows);
        let (overall_cells, overall_total_vis) = overall_mask;
        let cohort_entries = rows
            .iter()
            .zip(&cohort_rates)
            .map(|((k, v, (cells, total_vis)), rates)| {
                (
                    (*k).to_owned(),
                    v.to_json_with_mask(*cells, *total_vis, *rates, self.min_cell),
                )
            })
            .collect();
        Value::Object(vec![
            (
                "format".to_owned(),
                Value::Str("redeye-compare-v1".to_owned()),
            ),
            (
                "corpus".to_owned(),
                Value::Str(self.baseline.corpus.clone()),
            ),
            (
                "corpus_sha256".to_owned(),
                Value::Str(self.baseline.corpus_sha256.clone()),
            ),
            (
                "baseline".to_owned(),
                Value::Object(vec![
                    ("model".to_owned(), Value::Str(self.baseline.model.clone())),
                    (
                        "model_id".to_owned(),
                        Value::Str(self.baseline.model_id.clone()),
                    ),
                    (
                        "threshold_ppm".to_owned(),
                        Value::Int(i64::from(self.baseline.threshold_ppm)),
                    ),
                ]),
            ),
            (
                "candidate".to_owned(),
                Value::Object(vec![
                    ("model".to_owned(), Value::Str(self.candidate.model.clone())),
                    (
                        "model_id".to_owned(),
                        Value::Str(self.candidate.model_id.clone()),
                    ),
                    (
                        "threshold_ppm".to_owned(),
                        Value::Int(i64::from(self.candidate.threshold_ppm)),
                    ),
                ]),
            ),
            (
                "min_cell_suppression".to_owned(),
                Value::Int(i64::try_from(self.min_cell).unwrap_or(i64::MAX)),
            ),
            (
                "overall".to_owned(),
                self.overall.to_json_with_mask(
                    overall_cells,
                    overall_total_vis,
                    overall_rates,
                    self.min_cell,
                ),
            ),
            ("cohorts".to_owned(), Value::Object(cohort_entries)),
        ])
    }

    /// Format a privacy-safe human-readable aggregate transition matrix.
    #[must_use]
    pub(crate) fn format_human(&self) -> String {
        let (overall_mask, rows) = self.suppressed_masks();
        let (overall_rates, cohort_rates) = self.rate_visibility(&overall_mask, &rows);
        let (overall_cells, overall_total_vis) = overall_mask;
        let mut out = String::new();
        let _ = writeln!(
            out,
            "redeye bench compare · corpus={} ({}) · min_cell={}",
            self.baseline.corpus,
            self.baseline
                .corpus_sha256
                .chars()
                .take(12)
                .collect::<String>(),
            self.min_cell,
        );
        let _ = writeln!(
            out,
            "  baseline : {} ({}, cut {} ppm)",
            self.baseline.model, self.baseline.model_id, self.baseline.threshold_ppm,
        );
        let _ = writeln!(
            out,
            "  candidate: {} ({}, cut {} ppm)\n",
            self.candidate.model, self.candidate.model_id, self.candidate.threshold_ppm,
        );
        let _ = writeln!(
            out,
            "  {:<20} {:>7} {:>9} {:>9} {:>7} {:>9} {:>9}",
            "stratum", "total", "both_pass", "both_fail", "fixed", "regressed", "mcnemar_p"
        );
        let fmt_row = |out: &mut String, label: &str, v: &Value| {
            let cell = |k: &str| -> String {
                match v.get(k) {
                    Some(Value::Int(n)) => n.to_string(),
                    _ => "<supp>".to_owned(),
                }
            };
            let p_str = match v.get("mcnemar_p_value") {
                Some(Value::Float(p)) => format!("{p:.4}"),
                _ => "<supp>".to_owned(),
            };
            let _ = writeln!(
                out,
                "  {:<20} {:>7} {:>9} {:>9} {:>7} {:>9} {:>9}",
                label,
                cell("total"),
                cell("both_pass"),
                cell("both_fail"),
                cell("fixed"),
                cell("regressed"),
                p_str,
            );
        };
        fmt_row(
            &mut out,
            "OVERALL",
            &self.overall.to_json_with_mask(
                overall_cells,
                overall_total_vis,
                overall_rates,
                self.min_cell,
            ),
        );
        for ((cohort, counts, (cells, total_vis)), rates) in rows.iter().zip(&cohort_rates) {
            fmt_row(
                &mut out,
                cohort,
                &counts.to_json_with_mask(*cells, *total_vis, *rates, self.min_cell),
            );
        }
        out
    }
}

fn valid_token(s: &str, max_len: usize) -> bool {
    !s.is_empty()
        && s.len() <= max_len
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'/' | b'-'))
}

fn valid_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn parse_header(line: &str, side: &'static str) -> Result<PredHeader, CompareError> {
    let rest = line
        .trim_end_matches(['\r', '\n'])
        .strip_prefix("# redeye-pred-v1 ")
        .ok_or(CompareError::InvalidHeader(side))?;
    let mut corpus = None;
    let mut corpus_sha256 = None;
    let mut model = None;
    let mut model_id = None;
    let mut threshold_ppm = None;
    for part in rest.split_whitespace() {
        let Some((k, v)) = part.split_once('=') else {
            return Err(CompareError::InvalidHeader(side));
        };
        match k {
            "corpus" if valid_token(v, COHORT_BYTES_MAX) => corpus = Some(v.to_owned()),
            "corpus_sha256" if valid_hex64(v) => corpus_sha256 = Some(v.to_owned()),
            "model" if valid_token(v, COHORT_BYTES_MAX) => model = Some(v.to_owned()),
            "model_id" if valid_token(v, CASE_ID_BYTES_MAX) => model_id = Some(v.to_owned()),
            "threshold_ppm" => {
                let parsed = v
                    .parse::<u32>()
                    .map_err(|_| CompareError::InvalidHeader(side))?;
                if parsed > redeye_core::bounds::PROBABILITY_SCALE {
                    return Err(CompareError::InvalidHeader(side));
                }
                threshold_ppm = Some(parsed);
            }
            _ => return Err(CompareError::InvalidHeader(side)),
        }
    }
    Ok(PredHeader {
        corpus: corpus.ok_or(CompareError::InvalidHeader(side))?,
        corpus_sha256: corpus_sha256.ok_or(CompareError::InvalidHeader(side))?,
        model: model.ok_or(CompareError::InvalidHeader(side))?,
        model_id: model_id.ok_or(CompareError::InvalidHeader(side))?,
        threshold_ppm: threshold_ppm.ok_or(CompareError::InvalidHeader(side))?,
    })
}

fn read_next_row<R: BufRead>(
    reader: &mut R,
    buf: &mut String,
    line_no: &mut usize,
    prev_id: &mut Option<String>,
    side: &'static str,
) -> Result<Option<PredRow>, CompareError> {
    loop {
        buf.clear();
        let n = reader.read_line(buf).map_err(|_| CompareError::Io(side))?;
        if n == 0 {
            return Ok(None);
        }
        *line_no = line_no.saturating_add(1);
        let trimmed = buf.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            continue;
        }
        let mut fields = trimmed.split('\t');
        let (Some(case_id), Some(cohort), Some(ref_s), Some(dec_s), None) = (
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
        ) else {
            return Err(CompareError::MalformedRow {
                side,
                line: *line_no,
            });
        };
        if !valid_token(case_id, CASE_ID_BYTES_MAX) || !valid_token(cohort, COHORT_BYTES_MAX) {
            return Err(CompareError::MalformedRow {
                side,
                line: *line_no,
            });
        }
        if let Some(prev) = prev_id.as_deref()
            && case_id <= prev
        {
            return Err(CompareError::UnsortedOrDuplicate {
                side,
                line: *line_no,
            });
        }
        let reference = match ref_s {
            "0" => false,
            "1" => true,
            _ => {
                return Err(CompareError::MalformedRow {
                    side,
                    line: *line_no,
                });
            }
        };
        let decision = match dec_s {
            "0" => Verdict::Allow,
            "1" => Verdict::Flag,
            "abstain" => Verdict::Abstain,
            _ => {
                return Err(CompareError::MalformedRow {
                    side,
                    line: *line_no,
                });
            }
        };
        let owned_id = case_id.to_owned();
        *prev_id = Some(owned_id.clone());
        return Ok(Some(PredRow {
            case_id: owned_id,
            cohort: cohort.to_owned(),
            reference,
            decision,
        }));
    }
}

/// Stream-compare two sorted `redeye-pred-v1` prediction readers in O(1) memory.
///
/// # Errors
///
/// Named fail-closed [`CompareError`] on header, sort, pair, reference, or cohort mismatch.
pub(crate) fn compare_streams<R1: BufRead, R2: BufRead>(
    mut base_reader: R1,
    mut cand_reader: R2,
    min_cell: u64,
) -> Result<CompareReport, CompareError> {
    let mut b_buf = String::new();
    let mut c_buf = String::new();

    if base_reader
        .read_line(&mut b_buf)
        .map_err(|_| CompareError::Io("baseline"))?
        == 0
    {
        return Err(CompareError::InvalidHeader("baseline"));
    }
    if cand_reader
        .read_line(&mut c_buf)
        .map_err(|_| CompareError::Io("candidate"))?
        == 0
    {
        return Err(CompareError::InvalidHeader("candidate"));
    }
    let baseline = parse_header(&b_buf, "baseline")?;
    let candidate = parse_header(&c_buf, "candidate")?;
    if baseline.corpus != candidate.corpus || baseline.corpus_sha256 != candidate.corpus_sha256 {
        return Err(CompareError::CorpusMismatch);
    }

    let mut b_line = 1_usize;
    let mut c_line = 1_usize;
    let mut b_prev = None;
    let mut c_prev = None;
    let mut overall = StratumCounts::default();
    let mut cohorts: BTreeMap<String, StratumCounts> = BTreeMap::new();
    let mut pair_index = 0_usize;

    loop {
        let b_row = read_next_row(
            &mut base_reader,
            &mut b_buf,
            &mut b_line,
            &mut b_prev,
            "baseline",
        )?;
        let c_row = read_next_row(
            &mut cand_reader,
            &mut c_buf,
            &mut c_line,
            &mut c_prev,
            "candidate",
        )?;
        match (b_row, c_row) {
            (None, None) => break,
            (Some(_), None) => {
                return Err(CompareError::MissingPair {
                    missing_from: "candidate",
                    other_line: b_line,
                });
            }
            (None, Some(_)) => {
                return Err(CompareError::MissingPair {
                    missing_from: "baseline",
                    other_line: c_line,
                });
            }
            (Some(b), Some(c)) => {
                if b.case_id < c.case_id {
                    return Err(CompareError::MissingPair {
                        missing_from: "candidate",
                        other_line: b_line,
                    });
                }
                if c.case_id < b.case_id {
                    return Err(CompareError::MissingPair {
                        missing_from: "baseline",
                        other_line: c_line,
                    });
                }
                pair_index = pair_index.saturating_add(1);
                if b.reference != c.reference {
                    return Err(CompareError::ReferenceMismatch { pair_index });
                }
                if b.cohort != c.cohort {
                    return Err(CompareError::CohortMismatch { pair_index });
                }
                overall.record(b.reference, b.decision, c.decision);
                if !cohorts.contains_key(&b.cohort) && cohorts.len() >= COHORTS_MAX {
                    return Err(CompareError::TooManyCohorts);
                }
                cohorts
                    .entry(b.cohort)
                    .or_default()
                    .record(b.reference, b.decision, c.decision);
            }
        }
    }

    if overall.total == 0 {
        return Err(CompareError::EmptyComparison);
    }

    Ok(CompareReport {
        baseline,
        candidate,
        min_cell,
        overall,
        cohorts,
    })
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "a test reports by panicking"
)]
mod tests {
    use super::{
        CompareReport, GridMask, PredHeader, StratumCounts, Verdict, fail_closed_unless_witnessed,
    };
    use crate::json::Value;
    use std::collections::BTreeMap;

    fn header() -> PredHeader {
        PredHeader {
            corpus: "c".to_owned(),
            corpus_sha256: "0".repeat(64),
            model: "m".to_owned(),
            model_id: "m".to_owned(),
            threshold_ppm: 500_000,
        }
    }

    fn report(overall: StratumCounts, cohorts: BTreeMap<String, StratumCounts>) -> CompareReport {
        CompareReport {
            baseline: header(),
            candidate: header(),
            min_cell: 5,
            overall,
            cohorts,
        }
    }

    const RATES: [&str; 6] = [
        "baseline_accuracy",
        "candidate_accuracy",
        "baseline_tpr",
        "candidate_tpr",
        "baseline_fpr",
        "candidate_fpr",
    ];

    fn rates_shown(row: &Value) -> bool {
        RATES
            .iter()
            .any(|k| matches!(row.get(k), Some(Value::Float(_))))
    }

    #[test]
    fn rates_never_disclose_a_small_confusion_count() {
        // Audit F-d3c3f42865: 10 cases, both_pass 5 and both_fail 5 (no
        // partition cell masked), one positive missed by both and 4 of 9
        // negatives flagged by both. baseline_tpr = 0 and fpr = 4/9 used to
        // reveal the single positive case's label and verdict.
        let mut counts = StratumCounts::default();
        counts.record(true, Verdict::Allow, Verdict::Allow);
        for _ in 0..4 {
            counts.record(false, Verdict::Flag, Verdict::Flag);
        }
        for _ in 0..5 {
            counts.record(false, Verdict::Allow, Verdict::Allow);
        }
        assert_eq!((counts.both_pass, counts.both_fail), (5, 5));
        let json = report(counts, BTreeMap::new()).to_json();
        let overall = json.get("overall").unwrap();
        assert!(matches!(overall.get("both_pass"), Some(Value::Int(5))));
        assert!(!rates_shown(overall), "{}", overall.to_json_string());

        // Every confusion count zero or at least 5: rates are shown.
        let mut big = StratumCounts::default();
        for _ in 0..5 {
            big.record(true, Verdict::Flag, Verdict::Flag);
            big.record(false, Verdict::Allow, Verdict::Allow);
        }
        let json = report(big, BTreeMap::new()).to_json();
        assert!(rates_shown(json.get("overall").unwrap()));
    }

    #[test]
    fn overall_rates_hide_when_cohort_differencing_would_recover_hidden_counts() {
        let mut overall = StratumCounts::default();
        let mut a = StratumCounts::default();
        let mut b = StratumCounts::default();
        // Cohort a: large and clean. Cohort b: 3 positives (small cell).
        for _ in 0..10 {
            a.record(true, Verdict::Flag, Verdict::Flag);
            a.record(false, Verdict::Allow, Verdict::Allow);
            overall.record(true, Verdict::Flag, Verdict::Flag);
            overall.record(false, Verdict::Allow, Verdict::Allow);
        }
        for _ in 0..3 {
            b.record(true, Verdict::Flag, Verdict::Flag);
            overall.record(true, Verdict::Flag, Verdict::Flag);
        }
        for _ in 0..10 {
            b.record(false, Verdict::Allow, Verdict::Allow);
            overall.record(false, Verdict::Allow, Verdict::Allow);
        }
        let cohorts = BTreeMap::from([("a".to_owned(), a), ("b".to_owned(), b)]);
        let json = report(overall, cohorts).to_json();
        let rows = json.get("cohorts").unwrap();
        assert!(rates_shown(rows.get("a").unwrap()));
        assert!(!rates_shown(rows.get("b").unwrap()));
        // overall - a = b's counts (3 positives): overall rates hidden too.
        assert!(!rates_shown(json.get("overall").unwrap()));
    }

    #[test]
    fn an_unwitnessed_suppressed_cell_suppresses_the_whole_table() {
        // Regression: a cell the solver left without a witness must fail closed.
        let vals = vec![[3, 0, 0, 0, 0, 0, 0, 3]];
        let mut masked: Vec<GridMask> = vec![[false; 8]];
        masked[0][0] = true;
        let out = fail_closed_unless_witnessed(&vals, masked);
        assert_eq!(out, vec![[true; 8]]);
        // A witnessed mask is kept as it is.
        let mut ok: Vec<GridMask> = vec![[false; 8]];
        ok[0][0] = true;
        ok[0][7] = true;
        assert_eq!(fail_closed_unless_witnessed(&vals, ok.clone()), ok);
    }
}
