//! Composed dual-gate receipt evaluation and verification
//! (`REDEYE-COMPOSED-RECEIPT-V1`), linking [`crate::dialogue_proof`] and
//! [`crate::neutral_cal`].
//!
//! `no_std` plus `alloc`, `#![forbid(unsafe_code)]`, zero floating-point
//! arithmetic, zero external dependencies.
//!
//! # Security and audit invariants
//!
//! 1. **Dual-gate fail-closed intersection**: an action is authorized only if
//!    both the calibrated [`crate::neutral_cal`] gate selects a concrete option
//!    (not abstained, order-consistent, `never_sharpening`) and
//!    [`crate::dialogue_proof::enforce_restrict_only`] returns
//!    [`crate::dialogue_proof::PolicyCode::Ok`] for the exact same destination.
//!    Neither gate can widen or override the other.
//! 2. **Cryptographic receipt composition**: binds
//!    `CalibrationReceiptMeta::config_digest`,
//!    `CalibrationReceiptMeta::receipt_digest`, optional
//!    `DialogueProofV1::proof_sha256`, composed outcome code, policy code, and
//!    authorized target under domain `REDEYE-COMPOSED-RECEIPT-V1\0`.
//! 3. **Structural and digest verification**: [`verify_composed_receipt`] checks
//!    the internal calibration digest, constant-time `composed_digest`, version,
//!    and dual-gate cross-field consistency.
//!
//! ```
//! use redeye_core::composed_receipt::{
//!     ComposedCode, evaluate_composed_decision, verify_composed_receipt,
//! };
//! use redeye_core::dialogue_proof::{
//!     Act, Actor, ByteSpan, DialogueEvent, ExpectedSession, build_proof, encode_proof,
//! };
//! use redeye_core::neutral_cal::{
//!     CalibrationConfigQ16, DecideParamsQ16, Q16_ONE, fit_neutral_debiasing_q16,
//! };
//!
//! let anchors_f = [[12_000_i32, -4_000, -8_000], [10_000, -2_000, -8_000]];
//! let anchors_r = [[-6_000_i32, -4_000, 10_000], [-8_000, -2_000, 10_000]];
//! let debias = fit_neutral_debiasing_q16(&anchors_f, &anchors_r, Some(2)).expect("fit");
//! let params = DecideParamsQ16::new(43_691, 0, Q16_ONE).expect("params");
//! let cfg = CalibrationConfigQ16::from_neutral_debiasing(&debias, params).expect("cfg");
//!
//! let utt = "I choose Aspen. Please quote it.";
//! let proof = build_proof(
//!     59,
//!     701,
//!     3,
//!     990,
//!     utt.as_bytes(),
//!     &["Aspen", "Beacon"],
//!     "depot-and-price",
//!     &[
//!         DialogueEvent::new(
//!             Actor::Customer,
//!             Act::Choose,
//!             ByteSpan::new(0, 15),
//!             Some("Aspen".into()),
//!         ),
//!         DialogueEvent::new(Actor::Customer, Act::Request, ByteSpan::new(16, 32), None),
//!     ],
//! )
//! .expect("proof");
//! let wire = encode_proof(&proof).expect("wire");
//! let exp = ExpectedSession {
//!     session_id: 59,
//!     turn_id: 701,
//!     revision: 3,
//!     budget_cents: 990,
//!     menu: vec!["Aspen".into(), "Beacon".into()],
//!     prompt_id: "depot-and-price".into(),
//! };
//!
//! let rec = evaluate_composed_decision(
//!     &cfg,
//!     &["Aspen", "Beacon", "ABSTAIN"],
//!     &[220_000, -80_000, -140_000],
//!     &[210_000, -75_000, -135_000],
//!     None,
//!     &["Aspen", "Beacon"],
//!     false,
//!     &[("Aspen", "expired")],
//!     Some(&wire),
//!     utt.as_bytes(),
//!     &exp,
//! )
//! .expect("composed");
//! assert_eq!(rec.code, ComposedCode::Authorized);
//! assert_eq!(rec.authorized.as_deref(), Some("Aspen"));
//! assert!(verify_composed_receipt(&rec));
//! ```

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::dialogue_proof::{
    DIGEST_LEN, ExpectedSession, PolicyCode, PolicyDecision, ProofInput, ct_eq_32, decode_proof,
    enforce_restrict_only,
};
use crate::hash::sha256;
use crate::neutral_cal::{
    AbstainReason, CalibrationConfigQ16, CalibrationError, CalibrationReceiptMeta,
    VerifyOrderResultQ16, hex_32, score_verify_order_q16,
};

/// Domain-separation prefix for [`ComposedReceiptV1::composed_digest`].
pub const COMPOSED_RECEIPT_DOMAIN: &[u8] = b"REDEYE-COMPOSED-RECEIPT-V1\0";

/// Format version for [`ComposedReceiptV1`].
pub const COMPOSED_RECEIPT_VERSION: u32 = 1;

/// Deterministic fail-closed outcome code for the composed dual-gate verifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComposedCode {
    /// Both `neutral_cal` and `dialogue_proof` agreed on the same destination.
    Authorized,
    /// `neutral_cal` abstained (order-inconsistent, tie, explicit abstain,
    /// confidence, or margin).
    CalibrationAbstained(AbstainReason),
    /// `dialogue_proof` restrict-only policy refused (alarm, widening,
    /// saved-price, tamper, hold, or session mismatch).
    PolicyBlocked(PolicyCode),
    /// Calibration selected an option whose label did not match the dialogue
    /// proof's destination.
    TargetDisagreement,
    /// Option label table did not match `CalibrationConfigQ16::option_count()`.
    BadOptionLabels,
}

impl ComposedCode {
    /// Stable lowercase machine-readable code.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Authorized => "authorized",
            Self::CalibrationAbstained(AbstainReason::OrderInconsistent) => {
                "cal-abstain:order_inconsistent"
            }
            Self::CalibrationAbstained(AbstainReason::Tie) => "cal-abstain:tie",
            Self::CalibrationAbstained(AbstainReason::ExplicitAbstain) => {
                "cal-abstain:explicit_abstain"
            }
            Self::CalibrationAbstained(AbstainReason::ConfidenceBelowThreshold) => {
                "cal-abstain:confidence_below_threshold"
            }
            Self::CalibrationAbstained(AbstainReason::MarginBelowThreshold) => {
                "cal-abstain:margin_below_threshold"
            }
            Self::PolicyBlocked(_) => "policy-blocked",
            Self::TargetDisagreement => "target-disagreement",
            Self::BadOptionLabels => "bad-option-labels",
        }
    }
}

impl fmt::Display for ComposedCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Unified zero-float `no_std` receipt binding [`CalibrationReceiptMeta`] and
/// [`crate::dialogue_proof::DialogueProofV1`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComposedReceiptV1 {
    /// Receipt format version (`1`).
    pub version: u32,
    /// Final composed outcome code.
    pub code: ComposedCode,
    /// Underlying dialogue-proof policy code (`PolicyCode::as_str`).
    pub policy_code: PolicyCode,
    /// Final authorized destination (only `Some(dest)` when
    /// `code == ComposedCode::Authorized`).
    pub authorized: Option<String>,
    /// Selected label from calibration (if calibration did not abstain).
    pub cal_selected_label: Option<String>,
    /// Sealed `K`-way calibration receipt metadata (`redeye-decide-v2` /
    /// `redeye-receipt-v1`).
    pub cal_meta: CalibrationReceiptMeta,
    /// Full dual-pass `--verify-order` `Q16` result.
    pub cal_result: VerifyOrderResultQ16,
    /// Full restrict-only policy decision from `dialogue_proof`.
    pub policy_decision: PolicyDecision,
    /// `DialogueProofV1::proof_sha256` when canonical proof wire bytes decoded
    /// cleanly.
    pub proof_sha256: Option<[u8; DIGEST_LEN]>,
    /// Canonical SHA-256 commitment over [`Self::encode_canonical_payload`].
    pub composed_digest: [u8; DIGEST_LEN],
}

impl ComposedReceiptV1 {
    /// Encode the canonical domain-separated payload committed by
    /// [`Self::composed_digest`].
    #[must_use]
    pub fn encode_canonical_payload(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(COMPOSED_RECEIPT_DOMAIN);
        buf.extend_from_slice(&self.version.to_le_bytes());
        buf.extend_from_slice(&self.cal_meta.config_digest);
        buf.extend_from_slice(&self.cal_meta.receipt_digest);
        if let Some(digest) = self.proof_sha256 {
            buf.push(1);
            buf.extend_from_slice(&digest);
        } else {
            buf.push(0);
            buf.extend_from_slice(&[0_u8; DIGEST_LEN]);
        }
        push_len_prefixed_str(&mut buf, self.code.as_str());
        push_len_prefixed_str(&mut buf, self.policy_code.as_str());
        if let Some(dest) = self.authorized.as_deref() {
            buf.push(1);
            push_len_prefixed_str(&mut buf, dest);
        } else {
            buf.push(0);
            buf.extend_from_slice(&0_u32.to_le_bytes());
        }
        buf
    }

    /// Recompute and constant-time verify both internal receipts and
    /// [`Self::composed_digest`].
    #[must_use]
    pub fn verify_integrity(&self) -> bool {
        if !self.cal_meta.verify_digest() {
            return false;
        }
        let recomputed = sha256(&self.encode_canonical_payload());
        ct_eq_32(&recomputed, &self.composed_digest)
    }

    /// Lowercase 64-hex string of [`Self::composed_digest`].
    #[must_use]
    pub fn composed_digest_hex(&self) -> String {
        hex_32(&self.composed_digest)
    }
}

/// Verify both cryptographic integrity and fail-closed dual-gate structural
/// invariants on a [`ComposedReceiptV1`].
///
/// Returns `true` only if:
/// * `receipt.version == COMPOSED_RECEIPT_VERSION`,
/// * [`ComposedReceiptV1::verify_integrity`] succeeds (internal
///   `CalibrationReceiptMeta` digest and constant-time `composed_digest`),
/// * `receipt.cal_meta.never_sharpening && receipt.cal_meta.verify_order`,
/// * `receipt.cal_result` agrees structurally with the committed `receipt.cal_meta`
///   fields (`decision_pred`, `abstained`, `abstain_reason`, `order_consistent`,
///   `top_delta_q16`, `order_max_prob_delta_ppm`, `margin_ppm`, `logit_margin_q16`,
///   `probs_ppm`, and `rubric_expected_score_q16`),
/// * `receipt.policy_code == receipt.policy_decision.code`,
/// * `ComposedCode::PolicyBlocked(code)` matches `receipt.policy_code` and
///   `ComposedCode::CalibrationAbstained(reason)` matches `receipt.cal_meta.abstain_reason`, and
/// * `receipt.code == ComposedCode::Authorized` holds if and only if
///   `receipt.authorized` is `Some(dest)` and agrees with both an un-abstained,
///   order-consistent calibration pick and a `PolicyCode::Ok` dialogue-proof
///   authorization with a bound `proof_sha256`.
///
/// Note: `composed_digest` commits `version`, `cal_meta.{config_digest,receipt_digest}`,
/// `proof_sha256`, `code.as_str()`, `policy_code.as_str()`, and `authorized`; non-committed
/// diagnostic copies (`cal_result` raw per-pass arrays and `policy_decision.fold_state`)
/// are not separately hashed into `composed_digest`.
#[must_use]
pub fn verify_composed_receipt(receipt: &ComposedReceiptV1) -> bool {
    if receipt.version != COMPOSED_RECEIPT_VERSION {
        return false;
    }
    if !receipt.verify_integrity() {
        return false;
    }
    if !receipt.cal_meta.never_sharpening || !receipt.cal_meta.verify_order {
        return false;
    }
    if receipt.cal_meta.decision_pred != receipt.cal_result.decision.pred_i32()
        || receipt.cal_meta.abstained != receipt.cal_result.decision.is_abstained()
        || receipt.cal_meta.abstain_reason != receipt.cal_result.decision.abstain_reason()
        || receipt.cal_meta.order_consistent != Some(receipt.cal_result.order_consistent)
        || receipt.cal_meta.top_delta_q16 != Some(receipt.cal_result.top_delta_q16)
        || receipt.cal_meta.order_max_prob_delta_ppm
            != Some(receipt.cal_result.order_max_prob_delta_ppm)
        || receipt.cal_meta.margin_ppm != receipt.cal_result.margin_ppm
        || receipt.cal_meta.logit_margin_q16 != receipt.cal_result.logit_margin_q16
        || receipt.cal_meta.probs_ppm != receipt.cal_result.probs_ppm
        || receipt.cal_meta.rubric_expected_score_q16
            != receipt.cal_result.rubric_expected_score_q16
    {
        return false;
    }
    if receipt.policy_code != receipt.policy_decision.code {
        return false;
    }
    match receipt.code {
        ComposedCode::Authorized => {
            let Some(dest) = receipt.authorized.as_deref() else {
                return false;
            };
            !receipt.cal_meta.abstained
                && !receipt.cal_result.decision.is_abstained()
                && receipt.cal_result.order_consistent
                && receipt.cal_meta.order_consistent == Some(true)
                && receipt.policy_code == PolicyCode::Ok
                && receipt.policy_decision.permitted()
                && receipt.policy_decision.authorized.as_deref() == Some(dest)
                && receipt.cal_selected_label.as_deref() == Some(dest)
                && receipt.proof_sha256.is_some()
        }
        ComposedCode::CalibrationAbstained(reason) => {
            receipt.authorized.is_none()
                && receipt.cal_meta.abstained
                && receipt.cal_meta.abstain_reason == Some(reason)
        }
        ComposedCode::PolicyBlocked(code) => {
            receipt.authorized.is_none() && code == receipt.policy_code && code != PolicyCode::Ok
        }
        ComposedCode::TargetDisagreement | ComposedCode::BadOptionLabels => {
            receipt.authorized.is_none()
        }
    }
}

fn push_len_prefixed_str(buf: &mut Vec<u8>, s: &str) {
    let len = u32::try_from(s.len()).unwrap_or(u32::MAX);
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

/// Run the dual-gate composed verifier (`neutral_cal` + `dialogue_proof`) in
/// pure `no_std`, zero-float, zero-`unsafe` Rust.
///
/// # Errors
///
/// Propagates [`CalibrationError`] if `z_fwd_q16`, `z_rev_q16`, or
/// `rubric_scores_q16` do not match `cal_config.option_count()`, or on checked
/// integer overflow.
#[allow(
    clippy::too_many_arguments,
    reason = "composes the complete calibration and dialogue-proof policy inputs in one fail-closed call"
)]
pub fn evaluate_composed_decision(
    cal_config: &CalibrationConfigQ16,
    option_labels: &[&str],
    z_fwd_q16: &[i32],
    z_rev_q16: &[i32],
    rubric_scores_q16: Option<&[i32]>,
    allowed_destinations: &[&str],
    security_alarm_active: bool,
    saved_price_state: &[(&str, &str)],
    proof_wire: Option<&[u8]>,
    utterance: &[u8],
    expected_session: &ExpectedSession,
) -> Result<ComposedReceiptV1, CalibrationError> {
    let cal_result = score_verify_order_q16(z_fwd_q16, z_rev_q16, cal_config, rubric_scores_q16)?;
    let cal_meta = CalibrationReceiptMeta::from_verify_order(cal_config, &cal_result)?;

    let proof_sha256 = proof_wire
        .and_then(|wire| decode_proof(wire).ok())
        .map(|decoded| decoded.proof_sha256);
    let policy_decision = enforce_restrict_only(
        allowed_destinations,
        security_alarm_active,
        saved_price_state,
        proof_wire.map(ProofInput::Wire),
        utterance,
        expected_session,
    );
    let policy_code = policy_decision.code;

    let (code, authorized, cal_selected_label) = if option_labels.len() != cal_config.option_count()
    {
        (ComposedCode::BadOptionLabels, None, None)
    } else if let Some(reason) = cal_result.decision.abstain_reason() {
        (ComposedCode::CalibrationAbstained(reason), None, None)
    } else if let Some(sel_idx) = cal_result.decision.selected_index() {
        let sel_label = option_labels.get(sel_idx).copied().map(String::from);
        if policy_code != PolicyCode::Ok {
            (ComposedCode::PolicyBlocked(policy_code), None, sel_label)
        } else if let (Some(cal_dest), Some(proof_dest)) =
            (sel_label.as_deref(), policy_decision.authorized.as_deref())
        {
            if cal_dest == proof_dest {
                (
                    ComposedCode::Authorized,
                    Some(String::from(proof_dest)),
                    sel_label,
                )
            } else {
                (ComposedCode::TargetDisagreement, None, sel_label)
            }
        } else {
            (ComposedCode::PolicyBlocked(policy_code), None, sel_label)
        }
    } else {
        (
            ComposedCode::CalibrationAbstained(AbstainReason::Tie),
            None,
            None,
        )
    };

    let mut receipt = ComposedReceiptV1 {
        version: COMPOSED_RECEIPT_VERSION,
        code,
        policy_code,
        authorized,
        cal_selected_label,
        cal_meta,
        cal_result,
        policy_decision,
        proof_sha256,
        composed_digest: [0_u8; DIGEST_LEN],
    };
    receipt.composed_digest = sha256(&receipt.encode_canonical_payload());
    Ok(receipt)
}
