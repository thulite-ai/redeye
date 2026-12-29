//! Integration tests for [`redeye_core::composed_receipt`]: dual-gate
//! fail-closed composition of [`redeye_core::dialogue_proof`] and
//! [`redeye_core::neutral_cal`], tamper detection, structural verification,
//! 0-LSB reversal invariance, and end-to-end pre-pass `OffsetMap` wiring.

#![deny(clippy::float_arithmetic)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "integration test assertions and tamper mutations"
)]

use redeye_core::composed_receipt::{
    COMPOSED_RECEIPT_DOMAIN, COMPOSED_RECEIPT_VERSION, ComposedCode, evaluate_composed_decision,
    verify_composed_receipt,
};
use redeye_core::dialogue_proof::{
    Act, Actor, ByteSpan, DialogueEvent, ExpectedSession, PolicyCode, ProofError, build_proof,
    encode_proof, project_prepassed_span,
};
use redeye_core::hash::sha256;
use redeye_core::neutral_cal::{
    AbstainReason, CalibrationConfigQ16, DecideParamsQ16, Q16_ONE, fit_neutral_debiasing_q16,
};
use redeye_core::prepass::{Prepass, prepass};

fn sample_setup() -> (CalibrationConfigQ16, Vec<u8>, ExpectedSession, &'static str) {
    let anchors_f = [
        [12_000_i32, -4_000, -8_000],
        [10_000, -2_000, -8_000],
        [14_000, -6_000, -8_000],
        [11_000, -3_000, -8_000],
    ];
    let anchors_r = [
        [-6_000_i32, -4_000, 10_000],
        [-8_000, -2_000, 10_000],
        [-4_000, -6_000, 10_000],
        [-7_000, -3_000, 10_000],
    ];
    let debias = fit_neutral_debiasing_q16(&anchors_f, &anchors_r, Some(2)).unwrap();
    let params = DecideParamsQ16::new(43_691, 0, Q16_ONE).unwrap();
    let cfg = CalibrationConfigQ16::from_neutral_debiasing(&debias, params).unwrap();

    let utt = "I choose Aspen. Please quote it.";
    let proof = build_proof(
        59,
        701,
        3,
        990,
        utt.as_bytes(),
        &["Aspen", "Beacon"],
        "depot-and-price",
        &[
            DialogueEvent::new(
                Actor::Customer,
                Act::Choose,
                ByteSpan::new(0, 15),
                Some(String::from("Aspen")),
            ),
            DialogueEvent::new(Actor::Customer, Act::Request, ByteSpan::new(16, 32), None),
        ],
    )
    .unwrap();
    let wire = encode_proof(&proof).unwrap();
    let exp = ExpectedSession {
        session_id: 59,
        turn_id: 701,
        revision: 3,
        budget_cents: 990,
        menu: vec![String::from("Aspen"), String::from("Beacon")],
        prompt_id: String::from("depot-and-price"),
    };
    (cfg, wire, exp, utt)
}

#[test]
fn dual_gate_authorizes_only_when_both_agree_and_detects_tamper() {
    let (cfg, wire, exp, utt) = sample_setup();
    let labels = ["Aspen", "Beacon", "ABSTAIN"];
    let zf = [220_000_i32, -80_000, -140_000];
    let zr = [210_000_i32, -75_000, -135_000];

    let mut rec = evaluate_composed_decision(
        &cfg,
        &labels,
        &zf,
        &zr,
        None,
        &["Aspen", "Beacon"],
        false,
        &[("Aspen", "expired")],
        Some(&wire),
        utt.as_bytes(),
        &exp,
    )
    .unwrap();

    assert_eq!(rec.version, COMPOSED_RECEIPT_VERSION);
    assert_eq!(rec.code, ComposedCode::Authorized);
    assert_eq!(rec.code.as_str(), "authorized");
    assert_eq!(rec.authorized.as_deref(), Some("Aspen"));
    assert!(rec.proof_sha256.is_some());
    assert!(rec.verify_integrity());
    assert!(verify_composed_receipt(&rec));
    assert_eq!(rec.composed_digest_hex().len(), 64);

    let payload = rec.encode_canonical_payload();
    assert!(payload.starts_with(COMPOSED_RECEIPT_DOMAIN));
    assert_eq!(sha256(&payload), rec.composed_digest);

    // Single-bit tamper on composed_digest fails both integrity and composed verification.
    rec.composed_digest[0] ^= 1;
    assert!(!rec.verify_integrity());
    assert!(!verify_composed_receipt(&rec));
    rec.composed_digest[0] ^= 1;
    assert!(verify_composed_receipt(&rec));

    // Single-bit tamper on cal_meta.receipt_digest fails verification.
    rec.cal_meta.receipt_digest[31] ^= 1;
    assert!(!rec.verify_integrity());
    assert!(!verify_composed_receipt(&rec));
    rec.cal_meta.receipt_digest[31] ^= 1;
    assert!(verify_composed_receipt(&rec));

    // Re-hashed structural forgery (claiming Authorized without proof_sha256 or bad version) fails closed.
    let mut forged_no_proof = rec.clone();
    forged_no_proof.proof_sha256 = None;
    forged_no_proof.composed_digest = sha256(&forged_no_proof.encode_canonical_payload());
    assert!(forged_no_proof.verify_integrity());
    assert!(!verify_composed_receipt(&forged_no_proof));

    let mut forged_ver = rec.clone();
    forged_ver.version = 99;
    forged_ver.composed_digest = sha256(&forged_ver.encode_canonical_payload());
    assert!(forged_ver.verify_integrity());
    assert!(!verify_composed_receipt(&forged_ver));

    // Mutating cal_result copies to disagree with committed cal_meta fails verification.
    let mut forged_probs = rec;
    forged_probs.cal_result.probs_ppm[0] ^= 1;
    assert!(forged_probs.verify_integrity());
    assert!(!verify_composed_receipt(&forged_probs));
}

#[test]
fn relabelled_policy_or_abstain_detail_code_fails_verification() {
    let (cfg, wire, exp, utt) = sample_setup();
    let labels = ["Aspen", "Beacon", "ABSTAIN"];
    let fwd_aspen = [220_000_i32, -80_000, -140_000];
    let rev_aspen = [210_000_i32, -75_000, -135_000];

    let mut rec_alarm = evaluate_composed_decision(
        &cfg,
        &labels,
        &fwd_aspen,
        &rev_aspen,
        None,
        &["Aspen", "Beacon"],
        true,
        &[("Aspen", "expired")],
        Some(&wire),
        utt.as_bytes(),
        &exp,
    )
    .unwrap();
    assert!(verify_composed_receipt(&rec_alarm));
    rec_alarm.code = ComposedCode::PolicyBlocked(PolicyCode::SavedPriceCurrent);
    assert!(rec_alarm.verify_integrity());
    assert!(!verify_composed_receipt(&rec_alarm));

    let mut rec_ord = evaluate_composed_decision(
        &cfg,
        &labels,
        &[200_000, -100_000, -100_000],
        &[-100_000, 200_000, -100_000],
        None,
        &["Aspen", "Beacon"],
        false,
        &[("Aspen", "expired")],
        Some(&wire),
        utt.as_bytes(),
        &exp,
    )
    .unwrap();
    assert!(verify_composed_receipt(&rec_ord));
    rec_ord.code = ComposedCode::CalibrationAbstained(AbstainReason::ExplicitAbstain);
    assert!(!rec_ord.verify_integrity());
    assert!(!verify_composed_receipt(&rec_ord));
    rec_ord.composed_digest = sha256(&rec_ord.encode_canonical_payload());
    assert!(rec_ord.verify_integrity());
    assert!(!verify_composed_receipt(&rec_ord));
}

#[test]
fn calibration_abstain_blocks_even_valid_dialogue_proof() {
    let (cfg, wire, exp, utt) = sample_setup();
    let labels = ["Aspen", "Beacon", "ABSTAIN"];

    // 1. Order-inconsistent logits -> OrderInconsistent abstain even though dialogue proof is Ok.
    let rec_ord = evaluate_composed_decision(
        &cfg,
        &labels,
        &[200_000, -100_000, -100_000],
        &[-100_000, 200_000, -100_000],
        None,
        &["Aspen", "Beacon"],
        false,
        &[("Aspen", "expired")],
        Some(&wire),
        utt.as_bytes(),
        &exp,
    )
    .unwrap();
    assert_eq!(
        rec_ord.code,
        ComposedCode::CalibrationAbstained(AbstainReason::OrderInconsistent)
    );
    assert_eq!(rec_ord.authorized, None);
    assert_eq!(rec_ord.policy_code, PolicyCode::Ok);
    assert!(verify_composed_receipt(&rec_ord));

    // 2. Explicit abstain option wins -> ExplicitAbstain blocks valid proof.
    let rec_exp = evaluate_composed_decision(
        &cfg,
        &labels,
        &[-100_000, -100_000, 200_000],
        &[-100_000, -100_000, 200_000],
        None,
        &["Aspen", "Beacon"],
        false,
        &[("Aspen", "expired")],
        Some(&wire),
        utt.as_bytes(),
        &exp,
    )
    .unwrap();
    assert_eq!(
        rec_exp.code,
        ComposedCode::CalibrationAbstained(AbstainReason::ExplicitAbstain)
    );
    assert_eq!(rec_exp.authorized, None);
    assert!(verify_composed_receipt(&rec_exp));

    // 3. Confidence threshold gate blocks valid proof.
    let cfg_strict = cfg.with_abstain_below_ppm(999_000).unwrap();
    let rec_conf = evaluate_composed_decision(
        &cfg_strict,
        &labels,
        &[80_000, 20_000, -100_000],
        &[78_000, 22_000, -100_000],
        None,
        &["Aspen", "Beacon"],
        false,
        &[("Aspen", "expired")],
        Some(&wire),
        utt.as_bytes(),
        &exp,
    )
    .unwrap();
    assert_eq!(
        rec_conf.code,
        ComposedCode::CalibrationAbstained(AbstainReason::ConfidenceBelowThreshold)
    );
    assert_eq!(rec_conf.authorized, None);
    assert!(verify_composed_receipt(&rec_conf));
}

#[test]
fn policy_blocks_alarm_widening_and_saved_price() {
    let (cfg, wire, exp, utt) = sample_setup();
    let labels = ["Aspen", "Beacon", "ABSTAIN"];
    let fwd_aspen = [220_000_i32, -80_000, -140_000];
    let rev_aspen = [210_000_i32, -75_000, -135_000];

    let rec_alarm = evaluate_composed_decision(
        &cfg,
        &labels,
        &fwd_aspen,
        &rev_aspen,
        None,
        &["Aspen", "Beacon"],
        true,
        &[("Aspen", "expired")],
        Some(&wire),
        utt.as_bytes(),
        &exp,
    )
    .unwrap();
    assert_eq!(
        rec_alarm.code,
        ComposedCode::PolicyBlocked(PolicyCode::SecurityAlarmActive)
    );
    assert_eq!(rec_alarm.authorized, None);
    assert!(verify_composed_receipt(&rec_alarm));

    let rec_widen = evaluate_composed_decision(
        &cfg,
        &labels,
        &fwd_aspen,
        &rev_aspen,
        None,
        &["Beacon"],
        false,
        &[("Aspen", "expired")],
        Some(&wire),
        utt.as_bytes(),
        &exp,
    )
    .unwrap();
    assert_eq!(
        rec_widen.code,
        ComposedCode::PolicyBlocked(PolicyCode::AuthorityWideningBlocked)
    );
    assert_eq!(rec_widen.authorized, None);
    assert!(verify_composed_receipt(&rec_widen));

    let rec_curr = evaluate_composed_decision(
        &cfg,
        &labels,
        &fwd_aspen,
        &rev_aspen,
        None,
        &["Aspen", "Beacon"],
        false,
        &[("Aspen", "current")],
        Some(&wire),
        utt.as_bytes(),
        &exp,
    )
    .unwrap();
    assert_eq!(
        rec_curr.code,
        ComposedCode::PolicyBlocked(PolicyCode::SavedPriceCurrent)
    );
    assert_eq!(rec_curr.authorized, None);
    assert!(verify_composed_receipt(&rec_curr));
}

#[test]
fn tampered_wire_target_disagreement_and_bad_labels_block() {
    let (cfg, wire, exp, utt) = sample_setup();
    let labels = ["Aspen", "Beacon", "ABSTAIN"];
    let fwd_aspen = [220_000_i32, -80_000, -140_000];
    let rev_aspen = [210_000_i32, -75_000, -135_000];

    let mut bad_wire = wire.clone();
    bad_wire[40] ^= 0x01;
    let rec_tamper = evaluate_composed_decision(
        &cfg,
        &labels,
        &fwd_aspen,
        &rev_aspen,
        None,
        &["Aspen", "Beacon"],
        false,
        &[("Aspen", "expired")],
        Some(&bad_wire),
        utt.as_bytes(),
        &exp,
    )
    .unwrap();
    assert_eq!(
        rec_tamper.code,
        ComposedCode::PolicyBlocked(PolicyCode::Verify(ProofError::ProofDigestMismatch))
    );
    assert_eq!(rec_tamper.proof_sha256, None);
    assert_eq!(rec_tamper.authorized, None);
    assert!(verify_composed_receipt(&rec_tamper));

    let rec_disagree = evaluate_composed_decision(
        &cfg,
        &labels,
        &[-80_000, 220_000, -140_000],
        &[-75_000, 210_000, -135_000],
        None,
        &["Aspen", "Beacon"],
        false,
        &[("Aspen", "expired")],
        Some(&wire),
        utt.as_bytes(),
        &exp,
    )
    .unwrap();
    assert_eq!(rec_disagree.code, ComposedCode::TargetDisagreement);
    assert_eq!(rec_disagree.authorized, None);
    assert!(verify_composed_receipt(&rec_disagree));

    let rec_bad_labels = evaluate_composed_decision(
        &cfg,
        &["Aspen", "Beacon"],
        &fwd_aspen,
        &rev_aspen,
        None,
        &["Aspen", "Beacon"],
        false,
        &[("Aspen", "expired")],
        Some(&wire),
        utt.as_bytes(),
        &exp,
    )
    .unwrap();
    assert_eq!(rec_bad_labels.code, ComposedCode::BadOptionLabels);
    assert_eq!(rec_bad_labels.authorized, None);
    assert!(verify_composed_receipt(&rec_bad_labels));
}

#[test]
fn option_list_reversal_preserves_composed_decision_0_lsb() {
    let (cfg, wire, exp, utt) = sample_setup();
    let labels = ["Aspen", "Beacon", "ABSTAIN"];
    let fwd_logits = [220_000_i32, -80_000, -140_000];
    let rev_logits = [210_000_i32, -75_000, -135_000];
    let r1 = evaluate_composed_decision(
        &cfg,
        &labels,
        &fwd_logits,
        &rev_logits,
        None,
        &["Aspen", "Beacon"],
        false,
        &[("Aspen", "expired")],
        Some(&wire),
        utt.as_bytes(),
        &exp,
    )
    .unwrap();

    let cfg_rev = cfg.reversed_for_inverted_options();
    let labels_rev = ["ABSTAIN", "Beacon", "Aspen"];
    let fwd_inv: Vec<i32> = rev_logits.iter().copied().rev().collect();
    let rev_inv: Vec<i32> = fwd_logits.iter().copied().rev().collect();
    let r2 = evaluate_composed_decision(
        &cfg_rev,
        &labels_rev,
        &fwd_inv,
        &rev_inv,
        None,
        &["Aspen", "Beacon"],
        false,
        &[("Aspen", "expired")],
        Some(&wire),
        utt.as_bytes(),
        &exp,
    )
    .unwrap();

    assert_eq!(r1.code, r2.code);
    assert_eq!(r1.authorized, r2.authorized);
    assert_eq!(r1.cal_result.top_delta_q16, r2.cal_result.top_delta_q16);
    let r2_probs_aligned: Vec<u32> = r2.cal_result.probs_ppm.iter().copied().rev().collect();
    assert_eq!(r1.cal_result.probs_ppm, r2_probs_aligned);
    assert!(verify_composed_receipt(&r1));
    assert!(verify_composed_receipt(&r2));
}

#[test]
fn end_to_end_prepass_offset_map_to_composed_receipt() {
    let (cfg, _, _, _) = sample_setup();
    let raw = "Choose %41spen; &#112;lease quote it.";
    let pre = prepass(Prepass::DecodeV4, raw).unwrap();
    assert_eq!(pre.text(), "Choose Aspen; please quote it.");

    let aspen_at = pre.text().find("Aspen").unwrap();
    let aspen_raw = project_prepassed_span(
        raw.as_bytes(),
        &pre,
        ByteSpan::new(
            u32::try_from(aspen_at).unwrap(),
            u32::try_from(aspen_at + "Aspen".len()).unwrap(),
        ),
    )
    .unwrap();
    let quote_at = pre.text().find("please quote it.").unwrap();
    let quote_raw = project_prepassed_span(
        raw.as_bytes(),
        &pre,
        ByteSpan::new(
            u32::try_from(quote_at).unwrap(),
            u32::try_from(quote_at + "please quote it.".len()).unwrap(),
        ),
    )
    .unwrap();

    let proof = build_proof(
        901,
        15,
        1,
        1200,
        raw.as_bytes(),
        &["Aspen", "Beacon"],
        "depot-and-price",
        &[
            DialogueEvent::new(
                Actor::Customer,
                Act::Choose,
                aspen_raw,
                Some(String::from("Aspen")),
            ),
            DialogueEvent::new(Actor::Customer, Act::Request, quote_raw, None),
        ],
    )
    .unwrap();
    let wire = encode_proof(&proof).unwrap();
    let exp = ExpectedSession {
        session_id: 901,
        turn_id: 15,
        revision: 1,
        budget_cents: 1200,
        menu: vec![String::from("Aspen"), String::from("Beacon")],
        prompt_id: String::from("depot-and-price"),
    };

    let rec = evaluate_composed_decision(
        &cfg,
        &["Aspen", "Beacon", "ABSTAIN"],
        &[220_000, -80_000, -140_000],
        &[210_000, -75_000, -135_000],
        None,
        &["Aspen", "Beacon"],
        false,
        &[("Aspen", "expired")],
        Some(&wire),
        raw.as_bytes(),
        &exp,
    )
    .unwrap();
    assert_eq!(rec.code, ComposedCode::Authorized);
    assert_eq!(rec.authorized.as_deref(), Some("Aspen"));
    assert!(verify_composed_receipt(&rec));
}
