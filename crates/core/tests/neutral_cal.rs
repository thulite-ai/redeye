//! Cross-language 0-LSB parity and 0-LSB reversal-invariance integration tests
//! for [`redeye_core::neutral_cal`].
//!
//! Reads deterministic golden vectors (`data/neutral_cal_golden_vectors.txt`)
//! using zero external dependencies and zero floating-point operations.

#![deny(clippy::float_arithmetic)]

use std::collections::BTreeMap;

use redeye_core::neutral_cal::{
    AbstainReason, CalibrationConfigQ16, CalibrationError, CalibrationReceiptMeta, DecideParamsQ16,
    DecisionQ16, PPM_SCALE, Q16_ONE, Q16_ONE_U32, SCHEMA_DECIDE_V2, SCHEMA_RECEIPT_V1,
    VerifyOrderResultQ16, align_reversed_pass_logits, div_round_sym, exp_nonpos_q16_to_q24,
    fit_neutral_debiasing_q16, score_single_q16, score_verify_order_q16,
};

const GOLDEN_DATA: &str = include_str!("data/neutral_cal_golden_vectors.txt");

struct DivVector {
    num: i64,
    den: i64,
    expected: i64,
}

struct ExpVector {
    x_q16: i64,
    expected_q24: u64,
}

struct PolicyVector {
    id: String,
    k: usize,
    abstain_idx: Option<usize>,
    n_anchors: usize,
    anchor_fwd_q16: Vec<Vec<i32>>,
    anchor_rev_q16: Vec<Vec<i32>>,
    expected_option_bias_q16: Vec<i32>,
    expected_slot_bias_odd_q16: Vec<i32>,
}

struct CaseVector {
    id: String,
    category: String,
    policy_id: String,
    beta_q16: u32,
    tau_abstain_q16: i32,
    delta_max_q16: i32,
    abstain_below_ppm: Option<u32>,
    min_margin_ppm: Option<u32>,
    z_fwd_q16: Vec<i32>,
    z_rev_q16: Vec<i32>,
    rubric_scores_q16: Option<Vec<i32>>,
    ver_pred: i32,
    ver_abstained: bool,
    ver_reason_code: u8,
    ver_order_consistent: bool,
    ver_top_delta_q16: i32,
    ver_order_max_prob_delta_ppm: u32,
    ver_margin_ppm: u32,
    ver_logit_margin_q16: i64,
    ver_probs_ppm: Vec<u32>,
    ver_rubric_expected_q16: Option<i32>,
    single_pred: i32,
    single_abstained: bool,
    single_reason_code: u8,
    single_margin_ppm: u32,
    single_logit_margin_q16: i64,
    single_probs_ppm: Vec<u32>,
    single_rubric_expected_q16: Option<i32>,
    config_digest_hex: String,
    receipt_digest_hex: String,
}

struct GoldenSuite {
    div_vectors: Vec<DivVector>,
    exp_vectors: Vec<ExpVector>,
    policies: Vec<PolicyVector>,
    cases: Vec<CaseVector>,
}

fn field<'a>(parts: &[&'a str], idx: usize, ctx: &str) -> Result<&'a str, String> {
    parts
        .get(idx)
        .copied()
        .ok_or_else(|| format!("missing field {idx} in {ctx}"))
}

fn parse_i32_list(s: &str) -> Result<Vec<i32>, String> {
    s.split(',')
        .map(|tok| {
            tok.parse::<i32>()
                .map_err(|e| format!("bad i32 `{tok}`: {e}"))
        })
        .collect()
}

fn parse_u32_list(s: &str) -> Result<Vec<u32>, String> {
    s.split(',')
        .map(|tok| {
            tok.parse::<u32>()
                .map_err(|e| format!("bad u32 `{tok}`: {e}"))
        })
        .collect()
}

fn parse_matrix(s: &str) -> Result<Vec<Vec<i32>>, String> {
    s.split(';').map(parse_i32_list).collect()
}

fn parse_opt_usize(s: &str) -> Result<Option<usize>, String> {
    if s == "NONE" {
        Ok(None)
    } else {
        s.parse::<usize>()
            .map(Some)
            .map_err(|e| format!("bad opt usize `{s}`: {e}"))
    }
}

fn parse_opt_u32(s: &str) -> Result<Option<u32>, String> {
    if s == "NONE" {
        Ok(None)
    } else {
        s.parse::<u32>()
            .map(Some)
            .map_err(|e| format!("bad opt u32 `{s}`: {e}"))
    }
}

fn parse_opt_i32(s: &str) -> Result<Option<i32>, String> {
    if s == "NONE" {
        Ok(None)
    } else {
        s.parse::<i32>()
            .map(Some)
            .map_err(|e| format!("bad opt i32 `{s}`: {e}"))
    }
}

fn parse_bool_bit(s: &str) -> Result<bool, String> {
    match s {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err(format!("bad bool bit `{s}`")),
    }
}

fn reason_code(reason: Option<AbstainReason>) -> u8 {
    match reason {
        None => 0,
        Some(r) => r as u8,
    }
}

fn parse_policy_line(parts: &[&str]) -> Result<PolicyVector, String> {
    if parts.len() != 8 {
        return Err(format!("expected 8 policy fields, got {}", parts.len()));
    }
    Ok(PolicyVector {
        id: field(parts, 0, "policy")?.to_owned(),
        k: field(parts, 1, "policy")?
            .parse()
            .map_err(|e| format!("bad k: {e}"))?,
        abstain_idx: parse_opt_usize(field(parts, 2, "policy")?)?,
        n_anchors: field(parts, 3, "policy")?
            .parse()
            .map_err(|e| format!("bad n_anchors: {e}"))?,
        anchor_fwd_q16: parse_matrix(field(parts, 4, "policy")?)?,
        anchor_rev_q16: parse_matrix(field(parts, 5, "policy")?)?,
        expected_option_bias_q16: parse_i32_list(field(parts, 6, "policy")?)?,
        expected_slot_bias_odd_q16: parse_i32_list(field(parts, 7, "policy")?)?,
    })
}

fn parse_case_line(parts: &[&str]) -> Result<CaseVector, String> {
    if parts.len() != 30 {
        return Err(format!("expected 30 case fields, got {}", parts.len()));
    }
    let rub_raw = field(parts, 10, "case")?;
    let rubric_scores_q16 = if rub_raw == "NONE" {
        None
    } else {
        Some(parse_i32_list(rub_raw)?)
    };
    Ok(CaseVector {
        id: field(parts, 0, "case")?.to_owned(),
        category: field(parts, 1, "case")?.to_owned(),
        policy_id: field(parts, 2, "case")?.to_owned(),
        beta_q16: field(parts, 3, "case")?
            .parse()
            .map_err(|e| format!("bad beta: {e}"))?,
        tau_abstain_q16: field(parts, 4, "case")?
            .parse()
            .map_err(|e| format!("bad tau: {e}"))?,
        delta_max_q16: field(parts, 5, "case")?
            .parse()
            .map_err(|e| format!("bad delta_max: {e}"))?,
        abstain_below_ppm: parse_opt_u32(field(parts, 6, "case")?)?,
        min_margin_ppm: parse_opt_u32(field(parts, 7, "case")?)?,
        z_fwd_q16: parse_i32_list(field(parts, 8, "case")?)?,
        z_rev_q16: parse_i32_list(field(parts, 9, "case")?)?,
        rubric_scores_q16,
        ver_pred: field(parts, 11, "case")?
            .parse()
            .map_err(|e| format!("bad ver_pred: {e}"))?,
        ver_abstained: parse_bool_bit(field(parts, 12, "case")?)?,
        ver_reason_code: field(parts, 13, "case")?
            .parse()
            .map_err(|e| format!("bad ver_reason: {e}"))?,
        ver_order_consistent: parse_bool_bit(field(parts, 14, "case")?)?,
        ver_top_delta_q16: field(parts, 15, "case")?
            .parse()
            .map_err(|e| format!("bad top_delta: {e}"))?,
        ver_order_max_prob_delta_ppm: field(parts, 16, "case")?
            .parse()
            .map_err(|e| format!("bad max_prob_delta: {e}"))?,
        ver_margin_ppm: field(parts, 17, "case")?
            .parse()
            .map_err(|e| format!("bad ver_margin_ppm: {e}"))?,
        ver_logit_margin_q16: field(parts, 18, "case")?
            .parse()
            .map_err(|e| format!("bad ver_logit_margin: {e}"))?,
        ver_probs_ppm: parse_u32_list(field(parts, 19, "case")?)?,
        ver_rubric_expected_q16: parse_opt_i32(field(parts, 20, "case")?)?,
        single_pred: field(parts, 21, "case")?
            .parse()
            .map_err(|e| format!("bad single_pred: {e}"))?,
        single_abstained: parse_bool_bit(field(parts, 22, "case")?)?,
        single_reason_code: field(parts, 23, "case")?
            .parse()
            .map_err(|e| format!("bad single_reason: {e}"))?,
        single_margin_ppm: field(parts, 24, "case")?
            .parse()
            .map_err(|e| format!("bad single_margin_ppm: {e}"))?,
        single_logit_margin_q16: field(parts, 25, "case")?
            .parse()
            .map_err(|e| format!("bad single_logit_margin: {e}"))?,
        single_probs_ppm: parse_u32_list(field(parts, 26, "case")?)?,
        single_rubric_expected_q16: parse_opt_i32(field(parts, 27, "case")?)?,
        config_digest_hex: field(parts, 28, "case")?.to_owned(),
        receipt_digest_hex: field(parts, 29, "case")?.to_owned(),
    })
}

fn load_golden_suite() -> Result<GoldenSuite, String> {
    let mut section = "";
    let mut div_vectors = Vec::new();
    let mut exp_vectors = Vec::new();
    let mut policies = Vec::new();
    let mut cases = Vec::new();

    for raw_line in GOLDEN_DATA.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line;
            continue;
        }
        let parts: Vec<&str> = line.split('|').collect();
        match section {
            "[DIV_VECTORS]" => {
                div_vectors.push(DivVector {
                    num: field(&parts, 0, "div")?
                        .parse()
                        .map_err(|e| format!("bad div num: {e}"))?,
                    den: field(&parts, 1, "div")?
                        .parse()
                        .map_err(|e| format!("bad div den: {e}"))?,
                    expected: field(&parts, 2, "div")?
                        .parse()
                        .map_err(|e| format!("bad div exp: {e}"))?,
                });
            }
            "[EXP_VECTORS]" => {
                exp_vectors.push(ExpVector {
                    x_q16: field(&parts, 0, "exp")?
                        .parse()
                        .map_err(|e| format!("bad exp x: {e}"))?,
                    expected_q24: field(&parts, 1, "exp")?
                        .parse()
                        .map_err(|e| format!("bad exp y: {e}"))?,
                });
            }
            "[POLICIES]" => policies.push(parse_policy_line(&parts)?),
            "[CASES]" => cases.push(parse_case_line(&parts)?),
            other => return Err(format!("unknown golden section `{other}`")),
        }
    }

    Ok(GoldenSuite {
        div_vectors,
        exp_vectors,
        policies,
        cases,
    })
}

fn build_case_config(
    policy: &PolicyVector,
    case: &CaseVector,
) -> Result<CalibrationConfigQ16, String> {
    let debias = fit_neutral_debiasing_q16(
        &policy.anchor_fwd_q16,
        &policy.anchor_rev_q16,
        policy.abstain_idx,
    )
    .map_err(|e| format!("fit failed on {}: {e}", policy.id))?;
    let mut params = DecideParamsQ16::new(case.beta_q16, case.tau_abstain_q16, case.delta_max_q16)
        .map_err(|e| format!("params failed on {}: {e}", case.id))?;
    if let Some(ab) = case.abstain_below_ppm {
        params = params
            .with_abstain_below_ppm(ab)
            .map_err(|e| format!("abstain_below failed on {}: {e}", case.id))?;
    }
    if let Some(mm) = case.min_margin_ppm {
        params = params
            .with_min_margin_ppm(mm)
            .map_err(|e| format!("min_margin_ppm failed on {}: {e}", case.id))?;
    }
    CalibrationConfigQ16::from_neutral_debiasing(&debias, params)
        .map_err(|e| format!("config failed on {}: {e}", case.id))
}

#[test]
fn golden_div_round_sym_exact_0lsb_parity() -> Result<(), String> {
    let suite = load_golden_suite()?;
    assert!(suite.div_vectors.len() >= 100);
    for vec in &suite.div_vectors {
        let got = div_round_sym(vec.num, vec.den)
            .map_err(|e| format!("div_round_sym({}, {}) failed: {e}", vec.num, vec.den))?;
        assert_eq!(
            got, vec.expected,
            "0-LSB mismatch in div_round_sym({}, {})",
            vec.num, vec.den
        );
    }
    Ok(())
}

#[test]
fn golden_exp_q24_horner_exact_0lsb_parity() -> Result<(), String> {
    let suite = load_golden_suite()?;
    assert!(suite.exp_vectors.len() >= 500);
    for vec in &suite.exp_vectors {
        let got = exp_nonpos_q16_to_q24(vec.x_q16);
        assert_eq!(
            got, vec.expected_q24,
            "0-LSB mismatch in exp_nonpos_q16_to_q24({})",
            vec.x_q16
        );
    }
    Ok(())
}

#[test]
fn golden_neutral_anchor_fit_exact_0lsb_parity_and_antisymmetry() -> Result<(), String> {
    let suite = load_golden_suite()?;
    assert!(suite.policies.len() >= 50);

    for pol in &suite.policies {
        let fitted =
            fit_neutral_debiasing_q16(&pol.anchor_fwd_q16, &pol.anchor_rev_q16, pol.abstain_idx)
                .map_err(|e| format!("fit failed on {}: {e}", pol.id))?;

        assert_eq!(fitted.option_count, pol.k, "k mismatch on {}", pol.id);
        assert_eq!(fitted.n_anchors, pol.n_anchors, "n_anchors on {}", pol.id);
        assert_eq!(
            fitted.option_bias_q16, pol.expected_option_bias_q16,
            "0-LSB option_bias_q16 mismatch on {}",
            pol.id
        );
        assert_eq!(
            fitted.slot_bias_odd_q16, pol.expected_slot_bias_odd_q16,
            "0-LSB slot_bias_odd_q16 mismatch on {}",
            pol.id
        );

        for (&p_s, &p_opp) in fitted
            .slot_bias_odd_q16
            .iter()
            .zip(fitted.slot_bias_odd_q16.iter().rev())
        {
            assert_eq!(p_s.checked_neg(), Some(p_opp), "antisymmetry on {}", pol.id);
        }
        if !pol.k.is_multiple_of(2) {
            let mid = pol.k >> 1;
            assert_eq!(
                fitted.slot_bias_odd_q16.get(mid).copied(),
                Some(0),
                "odd-K middle slot must be exactly 0 on {}",
                pol.id
            );
        }

        let inv_fwd_anchors: Vec<Vec<i32>> = pol
            .anchor_rev_q16
            .iter()
            .map(|row| row.iter().copied().rev().collect())
            .collect();
        let inv_rev_anchors: Vec<Vec<i32>> = pol
            .anchor_fwd_q16
            .iter()
            .map(|row| row.iter().copied().rev().collect())
            .collect();
        let rev_abstain = pol
            .abstain_idx
            .map(|a| pol.k.saturating_sub(1).saturating_sub(a));
        let fitted_rev = fit_neutral_debiasing_q16(&inv_fwd_anchors, &inv_rev_anchors, rev_abstain)
            .map_err(|e| format!("reversed fit failed on {}: {e}", pol.id))?;
        assert_eq!(
            fitted_rev,
            fitted.reversed_for_inverted_options(),
            "0-LSB reversed neutral fit mismatch on {}",
            pol.id
        );
    }

    Ok(())
}

fn assert_verify_order_parity(
    cfg: &CalibrationConfigQ16,
    case: &CaseVector,
) -> Result<VerifyOrderResultQ16, String> {
    let ver = score_verify_order_q16(
        &case.z_fwd_q16,
        &case.z_rev_q16,
        cfg,
        case.rubric_scores_q16.as_deref(),
    )
    .map_err(|e| format!("score_verify_order_q16 failed on {}: {e}", case.id))?;

    assert_eq!(
        ver.decision.pred_i32(),
        case.ver_pred,
        "ver pred on {}",
        case.id
    );
    assert_eq!(
        ver.decision.is_abstained(),
        case.ver_abstained,
        "ver abstained on {}",
        case.id
    );
    assert_eq!(
        reason_code(ver.decision.abstain_reason()),
        case.ver_reason_code,
        "ver abstain_reason on {}",
        case.id
    );
    assert_eq!(
        ver.order_consistent, case.ver_order_consistent,
        "order_consistent on {}",
        case.id
    );
    assert_eq!(
        ver.top_delta_q16, case.ver_top_delta_q16,
        "0-LSB top_delta_q16 on {}",
        case.id
    );
    assert_eq!(
        ver.order_max_prob_delta_ppm, case.ver_order_max_prob_delta_ppm,
        "0-LSB order_max_prob_delta_ppm on {}",
        case.id
    );
    assert_eq!(
        ver.margin_ppm, case.ver_margin_ppm,
        "0-LSB margin_ppm on {}",
        case.id
    );
    assert_eq!(
        ver.logit_margin_q16, case.ver_logit_margin_q16,
        "0-LSB logit_margin_q16 on {}",
        case.id
    );
    assert_eq!(
        ver.probs_ppm, case.ver_probs_ppm,
        "0-LSB probs_ppm on {}",
        case.id
    );
    assert_eq!(
        ver.rubric_expected_score_q16, case.ver_rubric_expected_q16,
        "0-LSB rubric_expected_score_q16 on {}",
        case.id
    );
    Ok(ver)
}

fn assert_case_parity(pol: &PolicyVector, case: &CaseVector) -> Result<(), String> {
    let cfg = build_case_config(pol, case)?;
    let ver = assert_verify_order_parity(&cfg, case)?;

    let single = score_single_q16(&case.z_fwd_q16, &cfg, case.rubric_scores_q16.as_deref())
        .map_err(|e| format!("score_single_q16 failed on {}: {e}", case.id))?;

    assert_eq!(
        single.decision.pred_i32(),
        case.single_pred,
        "single pred on {}",
        case.id
    );
    assert_eq!(
        single.decision.is_abstained(),
        case.single_abstained,
        "single abstained on {}",
        case.id
    );
    assert_eq!(
        reason_code(single.decision.abstain_reason()),
        case.single_reason_code,
        "single abstain_reason on {}",
        case.id
    );
    assert_eq!(
        single.margin_ppm, case.single_margin_ppm,
        "single margin_ppm on {}",
        case.id
    );
    assert_eq!(
        single.logit_margin_q16, case.single_logit_margin_q16,
        "single logit_margin_q16 on {}",
        case.id
    );
    assert_eq!(
        single.probs_ppm, case.single_probs_ppm,
        "0-LSB single probs_ppm on {}",
        case.id
    );
    assert_eq!(
        single.rubric_expected_score_q16, case.single_rubric_expected_q16,
        "0-LSB single rubric_expected_score_q16 on {}",
        case.id
    );

    let receipt_ver = CalibrationReceiptMeta::from_verify_order(&cfg, &ver)
        .map_err(|e| format!("receipt_ver failed on {}: {e}", case.id))?;
    assert!(receipt_ver.verify_digest());
    assert_eq!(receipt_ver.decide_schema, SCHEMA_DECIDE_V2);
    assert_eq!(receipt_ver.receipt_schema, SCHEMA_RECEIPT_V1);
    assert!(receipt_ver.never_sharpening);
    assert!(receipt_ver.verify_order);
    assert_eq!(
        receipt_ver.config_digest_hex(),
        case.config_digest_hex,
        "config_digest SHA-256 on {}",
        case.id
    );
    assert_eq!(
        receipt_ver.receipt_digest_hex(),
        case.receipt_digest_hex,
        "receipt_digest SHA-256 on {}",
        case.id
    );

    let receipt_single = CalibrationReceiptMeta::from_single(&cfg, &single)
        .map_err(|e| format!("receipt_single failed on {}: {e}", case.id))?;
    assert!(receipt_single.verify_digest());
    assert!(!receipt_single.verify_order);
    assert_eq!(receipt_single.order_consistent, None);
    assert_eq!(receipt_single.config_digest, receipt_ver.config_digest);
    assert_ne!(receipt_single.receipt_digest, receipt_ver.receipt_digest);

    Ok(())
}

#[test]
fn golden_verify_order_and_single_exact_0lsb_parity() -> Result<(), String> {
    let suite = load_golden_suite()?;
    assert!(
        suite.cases.len() >= 250,
        "expected >= 250 golden cases, found {}",
        suite.cases.len()
    );

    let pol_map: BTreeMap<&str, &PolicyVector> =
        suite.policies.iter().map(|p| (p.id.as_str(), p)).collect();
    let mut category_counts: BTreeMap<&str, usize> = BTreeMap::new();

    for case in &suite.cases {
        let entry = category_counts.entry(case.category.as_str()).or_insert(0);
        *entry = entry.saturating_add(1);

        let pol = pol_map
            .get(case.policy_id.as_str())
            .copied()
            .ok_or_else(|| format!("missing policy {} for case {}", case.policy_id, case.id))?;
        assert_case_parity(pol, case)?;
    }

    for required in [
        "R1_slot_bias",
        "R2_abstain_prior",
        "R3_sharp_logits",
        "R4_ambig_holds",
        "reversed_option_list",
        "edge_case",
        "ordinal_rubric",
    ] {
        let count = category_counts.get(required).copied().unwrap_or(0);
        assert!(count > 0, "missing required category `{required}`");
    }

    Ok(())
}

fn assert_verify_pair_invariant(
    case_id: &str,
    k: usize,
    orig: &VerifyOrderResultQ16,
    inv: &VerifyOrderResultQ16,
) -> Result<(), String> {
    let mapped_pred = if inv.decision.pred_i32() < 0 {
        -1
    } else {
        let k_i32 = i32::try_from(k).map_err(|e| format!("k i32: {e}"))?;
        k_i32
            .checked_sub(1)
            .and_then(|v| v.checked_sub(inv.decision.pred_i32()))
            .ok_or_else(|| "pred map overflow".to_owned())?
    };
    let mapped_probs: Vec<u32> = inv.probs_ppm.iter().copied().rev().collect();
    let mapped_debiased_sym: Vec<i32> = inv.u_sym_q16.iter().copied().rev().collect();
    let mapped_scaled_sym: Vec<i32> = inv.w_sym_q16.iter().copied().rev().collect();

    assert_eq!(
        mapped_pred,
        orig.decision.pred_i32(),
        "rev pred on {case_id}"
    );
    assert_eq!(
        inv.decision.is_abstained(),
        orig.decision.is_abstained(),
        "rev abstained on {case_id}"
    );
    assert_eq!(
        inv.decision.abstain_reason(),
        orig.decision.abstain_reason(),
        "rev reason on {case_id}"
    );
    assert_eq!(
        inv.order_consistent, orig.order_consistent,
        "rev order_consistent on {case_id}"
    );
    assert_eq!(
        inv.top_delta_q16, orig.top_delta_q16,
        "0-LSB rev top_delta_q16 on {case_id}"
    );
    assert_eq!(
        inv.order_max_prob_delta_ppm, orig.order_max_prob_delta_ppm,
        "0-LSB rev order_max_prob_delta_ppm on {case_id}"
    );
    assert_eq!(
        inv.margin_ppm, orig.margin_ppm,
        "0-LSB rev margin_ppm on {case_id}"
    );
    assert_eq!(
        inv.logit_margin_q16, orig.logit_margin_q16,
        "0-LSB rev logit_margin_q16 on {case_id}"
    );
    assert_eq!(
        mapped_probs, orig.probs_ppm,
        "0-LSB rev probs_ppm on {case_id}"
    );
    assert_eq!(
        mapped_debiased_sym, orig.u_sym_q16,
        "0-LSB rev u_sym on {case_id}"
    );
    assert_eq!(
        mapped_scaled_sym, orig.w_sym_q16,
        "0-LSB rev w_sym on {case_id}"
    );
    assert_eq!(
        inv.rubric_expected_score_q16, orig.rubric_expected_score_q16,
        "0-LSB rev rubric_expected_score_q16 on {case_id}"
    );
    Ok(())
}

fn assert_case_reversal_invariance(pol: &PolicyVector, case: &CaseVector) -> Result<(), String> {
    let k = pol.k;
    let cfg = build_case_config(pol, case)?;

    let inv_fwd_anchors: Vec<Vec<i32>> = pol
        .anchor_rev_q16
        .iter()
        .map(|row| row.iter().copied().rev().collect())
        .collect();
    let inv_rev_anchors: Vec<Vec<i32>> = pol
        .anchor_fwd_q16
        .iter()
        .map(|row| row.iter().copied().rev().collect())
        .collect();
    let rev_abstain = pol
        .abstain_idx
        .map(|a| k.saturating_sub(1).saturating_sub(a));
    let debias_rev = fit_neutral_debiasing_q16(&inv_fwd_anchors, &inv_rev_anchors, rev_abstain)
        .map_err(|e| format!("rev fit failed on {}: {e}", case.id))?;

    let mut params = DecideParamsQ16::new(case.beta_q16, case.tau_abstain_q16, case.delta_max_q16)
        .map_err(|e| format!("params failed on {}: {e}", case.id))?;
    if let Some(ab) = case.abstain_below_ppm {
        params = params
            .with_abstain_below_ppm(ab)
            .map_err(|e| format!("abstain_below failed: {e}"))?;
    }
    if let Some(mm) = case.min_margin_ppm {
        params = params
            .with_min_margin_ppm(mm)
            .map_err(|e| format!("min_margin_ppm failed: {e}"))?;
    }
    let cfg_rev = CalibrationConfigQ16::from_neutral_debiasing(&debias_rev, params)
        .map_err(|e| format!("rev cfg failed on {}: {e}", case.id))?;
    assert_eq!(cfg_rev, cfg.reversed_for_inverted_options());

    let inv_fwd_logits = align_reversed_pass_logits(&case.z_rev_q16);
    let inv_rev_logits = align_reversed_pass_logits(&case.z_fwd_q16);
    assert_eq!(align_reversed_pass_logits(&inv_fwd_logits), case.z_rev_q16);
    let rub_rev: Option<Vec<i32>> = case
        .rubric_scores_q16
        .as_ref()
        .map(|rs| rs.iter().copied().rev().collect());

    for extra_logit_margin in [None, Some(25_000_i32)] {
        let c_fwd = match extra_logit_margin {
            None => cfg.clone(),
            Some(m) => cfg
                .clone()
                .with_min_margin_q16(m)
                .map_err(|e| format!("min_margin_q16 failed: {e}"))?,
        };
        let c_rev = match extra_logit_margin {
            None => cfg_rev.clone(),
            Some(m) => cfg_rev
                .clone()
                .with_min_margin_q16(m)
                .map_err(|e| format!("min_margin_q16 failed: {e}"))?,
        };

        let orig = score_verify_order_q16(
            &case.z_fwd_q16,
            &case.z_rev_q16,
            &c_fwd,
            case.rubric_scores_q16.as_deref(),
        )
        .map_err(|e| format!("orig score failed on {}: {e}", case.id))?;
        let inv =
            score_verify_order_q16(&inv_fwd_logits, &inv_rev_logits, &c_rev, rub_rev.as_deref())
                .map_err(|e| format!("rev score failed on {}: {e}", case.id))?;

        assert_verify_pair_invariant(&case.id, k, &orig, &inv)?;
    }

    Ok(())
}

#[test]
fn rust_0lsb_reversal_invariance_across_all_274_cases() -> Result<(), String> {
    let suite = load_golden_suite()?;
    let pol_map: BTreeMap<&str, &PolicyVector> =
        suite.policies.iter().map(|p| (p.id.as_str(), p)).collect();

    for case in &suite.cases {
        let pol = pol_map
            .get(case.policy_id.as_str())
            .copied()
            .ok_or_else(|| format!("missing policy {} for case {}", case.policy_id, case.id))?;
        assert_case_reversal_invariance(pol, case)?;
    }

    Ok(())
}

#[test]
fn explicit_forward_reverse_golden_pairs_match_0lsb() -> Result<(), String> {
    let suite = load_golden_suite()?;
    let case_map: BTreeMap<&str, &CaseVector> =
        suite.cases.iter().map(|c| (c.id.as_str(), c)).collect();

    for regime in [
        "R1_slot_bias",
        "R2_abstain_prior",
        "R3_sharp_logits",
        "R4_ambig_holds",
    ] {
        for idx in 0_usize..6 {
            let fwd_id = format!("{regime}_c{idx:02}");
            let rev_id = format!("{regime}_rev_c{idx:02}");
            let fwd = case_map
                .get(fwd_id.as_str())
                .copied()
                .ok_or_else(|| format!("missing {fwd_id}"))?;
            let rev = case_map
                .get(rev_id.as_str())
                .copied()
                .ok_or_else(|| format!("missing {rev_id}"))?;
            let k_i32 = i32::try_from(fwd.z_fwd_q16.len()).map_err(|e| format!("k: {e}"))?;
            let mapped_pred = k_i32
                .checked_sub(1)
                .and_then(|v| v.checked_sub(rev.ver_pred))
                .ok_or_else(|| "pred map".to_owned())?;
            assert_eq!(fwd.ver_pred, mapped_pred, "pair {fwd_id}/{rev_id}");
            assert_eq!(
                fwd.ver_abstained, rev.ver_abstained,
                "pair {fwd_id}/{rev_id}"
            );
            assert_eq!(
                fwd.ver_order_consistent, rev.ver_order_consistent,
                "pair {fwd_id}/{rev_id}"
            );
            assert_eq!(
                fwd.ver_top_delta_q16, rev.ver_top_delta_q16,
                "pair {fwd_id}/{rev_id}"
            );
            assert_eq!(
                fwd.ver_order_max_prob_delta_ppm, rev.ver_order_max_prob_delta_ppm,
                "pair {fwd_id}/{rev_id}"
            );
            let rev_probs: Vec<u32> = rev.ver_probs_ppm.iter().copied().rev().collect();
            assert_eq!(fwd.ver_probs_ppm, rev_probs, "pair {fwd_id}/{rev_id}");
        }
    }

    for idx in 0_usize..8 {
        let fwd_id = format!("rubric_5lvl_fwd_{idx:02}");
        let rev_id = format!("rubric_5lvl_rev_{idx:02}");
        let fwd = case_map
            .get(fwd_id.as_str())
            .copied()
            .ok_or_else(|| format!("missing {fwd_id}"))?;
        let rev = case_map
            .get(rev_id.as_str())
            .copied()
            .ok_or_else(|| format!("missing {rev_id}"))?;
        assert_eq!(fwd.ver_rubric_expected_q16, rev.ver_rubric_expected_q16);
        assert_eq!(fwd.ver_top_delta_q16, rev.ver_top_delta_q16);
        assert_eq!(
            fwd.ver_order_max_prob_delta_ppm,
            rev.ver_order_max_prob_delta_ppm
        );
        let rev_probs: Vec<u32> = rev.ver_probs_ppm.iter().copied().rev().collect();
        assert_eq!(fwd.ver_probs_ppm, rev_probs);
    }

    Ok(())
}

#[test]
fn fail_closed_api_invariants_and_error_paths() {
    let b = [0_i32, 0, 0];
    let p = [100_i32, 0, -100];
    assert_eq!(
        CalibrationConfigQ16::new(&b, &p, Some(2), 0, 0, Q16_ONE),
        Err(CalibrationError::NeverSharpeningViolated)
    );
    assert_eq!(
        CalibrationConfigQ16::new(&b, &p, Some(2), Q16_ONE_U32.saturating_add(1), 0, Q16_ONE),
        Err(CalibrationError::NeverSharpeningViolated)
    );
    assert_eq!(
        CalibrationConfigQ16::new(&b, &p, Some(2), u32::MAX, 0, Q16_ONE),
        Err(CalibrationError::NeverSharpeningViolated)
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
        CalibrationConfigQ16::new(&b, &[0, 0], None, Q16_ONE_U32, 0, Q16_ONE),
        Err(CalibrationError::LengthMismatch)
    );
    assert_eq!(
        CalibrationConfigQ16::new(&b, &p, Some(3), Q16_ONE_U32, 0, Q16_ONE),
        Err(CalibrationError::InvalidAbstainIndex)
    );

    let empty_anchors: &[&[i32]] = &[];
    assert_eq!(
        fit_neutral_debiasing_q16(empty_anchors, empty_anchors, None),
        Err(CalibrationError::EmptyAnchors)
    );
    assert_eq!(
        fit_neutral_debiasing_q16(&[[1_i32, 2]], &[[1_i32, 2], [3, 4]], None),
        Err(CalibrationError::LengthMismatch)
    );
    assert_eq!(
        fit_neutral_debiasing_q16(&[[1_i32]], &[[1_i32]], None),
        Err(CalibrationError::InvalidOptionCount)
    );
    assert_eq!(
        fit_neutral_debiasing_q16(&[[1_i32, 2]], &[[1_i32, 2]], Some(2)),
        Err(CalibrationError::InvalidAbstainIndex)
    );

    let cfg_res = CalibrationConfigQ16::new(&b, &p, Some(2), Q16_ONE_U32, 0, Q16_ONE);
    assert!(cfg_res.is_ok());
    if let Ok(cfg) = cfg_res {
        assert_eq!(
            score_single_q16(&[0, 0], &cfg, None),
            Err(CalibrationError::LengthMismatch)
        );
        assert_eq!(
            score_single_q16(&[0, 0, 0], &cfg, Some(&[0, 1])),
            Err(CalibrationError::LengthMismatch)
        );
        assert_eq!(
            score_verify_order_q16(&[0, 0, 0], &[0, 0], &cfg, None),
            Err(CalibrationError::LengthMismatch)
        );
        assert_eq!(
            score_verify_order_q16(&[0, 0, 0], &[0, 0, 0], &cfg, Some(&[0, 1])),
            Err(CalibrationError::LengthMismatch)
        );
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
            cfg.clone().with_min_margin_q16(-1),
            Err(CalibrationError::InvalidMarginThreshold)
        );

        let tied = score_single_q16(&[100_000, 99_900, -199_900], &cfg, None);
        assert!(tied.is_ok());
        if let Ok(res) = tied {
            assert_eq!(
                res.decision,
                DecisionQ16::Abstain {
                    abstain_idx: Some(2),
                    reason: AbstainReason::Tie,
                }
            );
        }
    }
}
