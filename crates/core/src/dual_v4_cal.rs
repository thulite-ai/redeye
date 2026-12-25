//! Integer-only `DualV4Calibration` invariant verifier and the fail-closed
//! dual-model consensus receipt (`REDEYE-DUAL-CONSENSUS-RECEIPT-V1`).
//!
//! `no_std` plus `alloc`, `#![forbid(unsafe_code)]`, zero floating-point
//! arithmetic, zero external dependencies.
//!
//! # The calibration
//!
//! A [`DualV4Calibration`] is one model's `Q16` / ppm calibration for the
//! three-way dialogue head (`[authorize <D0>, hold, authorize <D1>]`, the
//! palindromic order), the nine-tag multi-label clause head and the two-way
//! speaker head. [`DualV4Calibration::validate`] refuses, by name and in a
//! fixed order, anything that could tilt a decision towards one slot or
//! sharpen it:
//!
//! * `option_bias_q16 == [0, 0, 0]`: no per-option bias at all.
//! * Exact antisymmetry of the slot bias: `slot_bias_odd_q16[1] == 0` and
//!   `slot_bias_odd_q16[2] == -slot_bias_odd_q16[0]`, with a checked negation
//!   so `i64::MIN` is refused instead of wrapping.
//! * Never sharpening: `1 <= beta_q16 <= 65_536` (`T >= 1.0`) for the
//!   dialogue, speaker and multi-label temperatures.
//! * A bounded hold offset: `-65_536 <= tau_hold_q16 <= 65_536`.
//! * Symmetric multi-label thresholds: `thr[i] == thr[SWAP_MULTI_PERM[i]]`,
//!   each inside [`MULTI_THR_MIN_PPM`]`..=`[`MULTI_THR_MAX_PPM`].
//! * `abstain_below_ppm` and `min_margin_ppm` inside `0..=1_000_000`, every
//!   `delta_max_q16 >= 0`, at least one anchor, and every signed field inside
//!   the `i32` its digest commits.
//! * The tamper-evident SHA-256 commitment
//!   ([`DualV4Calibration::compute_digest`]) under
//!   `REDEYE-ENTITY-DUAL-CAL-Q16-V4\0`, compared in constant time.
//!
//! Under these invariants the dialogue decision is bit-for-bit equivariant
//! when `<D0>` and `<D1>` trade places; without the first two it is not.
//!
//! # The consensus
//!
//! [`verify_dual_consensus_receipt`] takes two independent model receipts
//! ([`DualV4ModelReceipt`]) for one utterance and authorizes a destination
//! only when **every** one of these holds; anything else is a hold:
//!
//! * the utterance is non-empty UTF-8 of at most [`MAX_DIALOGUE_CHARS`]
//!   scalars, and the session menu is exactly the two slots;
//! * the two `model_id`s differ, and each model's calibration validates
//!   against its own `model_id`;
//! * no security alarm is raised by the caller, and
//!   [`crate::control_guard::scan_controls`] finds nothing in the utterance;
//! * each model, on its own, clears the dual gate of
//!   [`crate::composed_receipt::evaluate_composed_decision`]: its calibrated
//!   dual-pass dialogue decision selects a slot (no abstention, no forward
//!   versus reverse contradiction) **and** its dialogue proof folds to
//!   `permitted` for that same destination under the restrict-only policy;
//! * each model's decision is recomputed with `<D0>` and `<D1>` exchanged and
//!   must mirror exactly;
//! * both models name the same destination, and the second model's logits
//!   also clear the dual gate against the first model's proof.
//!
//! The outcome is sealed in a [`DualConsensusReceiptV1`] with a canonical
//! little-endian encoding, a strict decoder and a SHA-256 commitment.
//! [`replay_dual_consensus_receipt`] re-derives a receipt from its inputs and
//! accepts it only when every byte agrees. The commitment is unkeyed: on its
//! own, [`DualConsensusReceiptV1::verify_structure`] shows a receipt is
//! well-formed and undamaged, and only the replay shows it is the receipt of
//! these inputs.
//!
//! ```
//! use redeye_core::dual_v4_cal::{DualV4CalError, DualV4Calibration};
//!
//! let mut cal = DualV4Calibration {
//!     model_id: "model-a".into(),
//!     dlg_n_anchors: 24,
//!     dlg_option_bias_q16: [0, 0, 0],
//!     dlg_slot_bias_odd_q16: [1_875, 0, -1_875],
//!     dlg_beta_q16: 43_691,
//!     dlg_tau_hold_q16: -9_830,
//!     dlg_delta_max_q16: 163_840,
//!     dlg_abstain_below_ppm: 0,
//!     dlg_min_margin_ppm: 150_000,
//!     speaker_option_bias_q16: [0, 0],
//!     speaker_slot_bias_odd_q16: [412, -412],
//!     speaker_beta_q16: 65_536,
//!     speaker_tau_abstain_q16: 0,
//!     speaker_delta_max_q16: 163_840,
//!     multi_temp_beta_q16: 52_429,
//!     multi_delta_max_q16: 131_072,
//!     multi_thr_ppm: [
//!         500_000, 500_000, 450_000, 450_000, 600_000, 550_000, 550_000, 400_000, 350_000,
//!     ],
//!     dual_cal_digest: [0; 32],
//! };
//! cal.seal().expect("every field fits its commitment");
//! assert_eq!(cal.validate("model-a"), Ok(()));
//! assert_eq!(cal.validate("model-b"), Err(DualV4CalError::ModelMismatch));
//!
//! // A hold offset of +1.93 skews every decision towards hold: refused.
//! cal.dlg_tau_hold_q16 = 126_484;
//! cal.seal().expect("every field fits its commitment");
//! assert_eq!(
//!     cal.validate("model-a"),
//!     Err(DualV4CalError::TauHoldOutOfBounds)
//! );
//!
//! // `-i64::MIN` does not exist: the antisymmetry check refuses, never wraps.
//! cal.dlg_slot_bias_odd_q16 = [i64::MIN, 0, i64::MIN];
//! assert_eq!(
//!     cal.validate("model-a"),
//!     Err(DualV4CalError::NonAntisymmetricSlotBias)
//! );
//! ```

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::composed_receipt::{ComposedCode, ComposedReceiptV1, evaluate_composed_decision};
use crate::control_guard::scan_controls;
use crate::dialogue_proof::{DIGEST_LEN, ExpectedSession, MAX_MENU_ITEM_BYTES, ct_eq_32};
use crate::hash::sha256::{Sha256, sha256};
use crate::multilabel_fold::{MULTI_EVENT_TAG_COUNT, SWAP_MULTI_PERM};
use crate::neutral_cal::{
    AbstainReason, CalibrationConfigQ16, CalibrationError, DecisionQ16, PPM_SCALE, Q16_ONE,
    Q16_ONE_U32, VerifyOrderResultQ16, hex_32, score_verify_order_q16,
};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Domain-separation prefix of [`DualV4Calibration::compute_digest`].
pub const DUAL_V4_CAL_DIGEST_DOMAIN: &[u8] = b"REDEYE-ENTITY-DUAL-CAL-Q16-V4\0";

/// Domain header of [`DualV4Calibration::encode_wire`].
pub const DUAL_V4_CAL_WIRE_DOMAIN: &[u8] = b"REDEYE-DUAL-V4-CAL-WIRE-V1\0";

/// Wire format version of [`DualV4Calibration::encode_wire`].
pub const DUAL_V4_CAL_WIRE_VERSION: u32 = 1;

/// Domain-separation prefix of [`DualConsensusReceiptV1::consensus_digest`].
pub const DUAL_CONSENSUS_RECEIPT_DOMAIN: &[u8] = b"REDEYE-DUAL-CONSENSUS-RECEIPT-V1\0";

/// Format version of [`DualConsensusReceiptV1`].
pub const DUAL_CONSENSUS_RECEIPT_VERSION: u32 = 1;

/// Options of the dialogue head: authorize `<D0>`, hold, authorize `<D1>`.
pub const DLG_OPTION_COUNT: usize = 3;

/// Index of the hold option in the palindromic dialogue order.
pub const DLG_HOLD_IDX: usize = 1;

/// Options of the speaker head: customer, quoted.
pub const SPEAKER_OPTION_COUNT: usize = 2;

/// Largest magnitude of the dialogue hold offset `tau_hold_q16` (`1.0`).
pub const TAU_HOLD_CLAMP_Q16: i64 = Q16_ONE as i64;

/// Smallest multi-label tag threshold in ppm.
pub const MULTI_THR_MIN_PPM: u32 = 50_000;

/// Largest multi-label tag threshold in ppm.
pub const MULTI_THR_MAX_PPM: u32 = 950_000;

/// Longest `model_id` the wire codecs carry, in UTF-8 bytes.
pub const MAX_MODEL_ID_BYTES: usize = 128;

/// Longest utterance the consensus accepts, in Unicode scalars: the cap of
/// the clause segmenter both models read the dialogue through.
pub const MAX_DIALOGUE_CHARS: usize = 420;

/// The option label of the dialogue head's hold option.
pub const HOLD_LABEL: &str = "HOLD";

const _: () = assert!(MULTI_THR_MIN_PPM > 0 && MULTI_THR_MAX_PPM < PPM_SCALE);
const _: () = assert!(MAX_MODEL_ID_BYTES <= u32::MAX as usize);

// ---------------------------------------------------------------------------
// DualV4Calibration
// ---------------------------------------------------------------------------

/// Why a [`DualV4Calibration`] was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DualV4CalError {
    /// No calibration was supplied for the model.
    Uncalibrated,
    /// The calibration's `model_id` is not the model it was offered for.
    ModelMismatch,
    /// `dlg_n_anchors` is zero.
    NoAnchors,
    /// The dialogue `option_bias_q16` is not `[0, 0, 0]`.
    NonzeroOptionBias,
    /// The dialogue `slot_bias_odd_q16` is not exactly `[p, 0, -p]`.
    NonAntisymmetricSlotBias,
    /// The dialogue `beta_q16` is outside `1..=65_536`.
    DlgNeverSharpening,
    /// The dialogue `tau_hold_q16` is outside `-65_536..=65_536`.
    TauHoldOutOfBounds,
    /// The dialogue `delta_max_q16` is negative.
    DlgInvalidDeltaMax,
    /// The dialogue `abstain_below_ppm` is above `1_000_000`.
    DlgInvalidAbstainBelow,
    /// The dialogue `min_margin_ppm` is above `1_000_000`.
    DlgInvalidMinMargin,
    /// The speaker `option_bias_q16` is not `[0, 0]`.
    SpeakerCalInvalid,
    /// The speaker `beta_q16` is outside `1..=65_536` or its `delta_max_q16`
    /// is negative.
    SpeakerParamsInvalid,
    /// The multi-label `multi_temp_beta_q16` is outside `1..=65_536`.
    MultiNeverSharpening,
    /// The multi-label `multi_delta_max_q16` is negative.
    MultiInvalidDeltaMax,
    /// A multi-label threshold is outside
    /// [`MULTI_THR_MIN_PPM`]`..=`[`MULTI_THR_MAX_PPM`].
    MultiThrOutOfRange,
    /// A multi-label threshold differs from its slot-swapped partner.
    MultiThrAsymmetric,
    /// A signed field does not fit the `i32` its digest commits.
    FieldOutOfRange,
    /// `dual_cal_digest` is not the digest of the other fields.
    DigestMismatch,
    /// The validated fields were refused as a [`CalibrationConfigQ16`].
    ConfigRejected,
}

impl DualV4CalError {
    /// Stable lowercase machine-readable code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Uncalibrated => "uncalibrated-v4-backend",
            Self::ModelMismatch => "dual-v4-cal-model-mismatch",
            Self::NoAnchors => "dlg-cal-no-anchors",
            Self::NonzeroOptionBias => "dlg-cal-nonzero-option-bias",
            Self::NonAntisymmetricSlotBias => "dlg-cal-non-antisymmetric-slot-bias",
            Self::DlgNeverSharpening => "dlg-never-sharpening-violated",
            Self::TauHoldOutOfBounds => "dlg-tau-hold-out-of-bounds",
            Self::DlgInvalidDeltaMax => "dlg-invalid-delta-max",
            Self::DlgInvalidAbstainBelow => "dlg-invalid-abstain-below",
            Self::DlgInvalidMinMargin => "dlg-invalid-min-margin",
            Self::SpeakerCalInvalid => "speaker-cal-invalid",
            Self::SpeakerParamsInvalid => "speaker-params-invalid",
            Self::MultiNeverSharpening => "multi-never-sharpening-violated",
            Self::MultiInvalidDeltaMax => "multi-invalid-delta-max",
            Self::MultiThrOutOfRange => "multi-thr-out-of-range",
            Self::MultiThrAsymmetric => "multi-thr-asymmetric",
            Self::FieldOutOfRange => "dual-v4-cal-field-out-of-range",
            Self::DigestMismatch => "dual-v4-cal-digest-mismatch",
            Self::ConfigRejected => "dual-v4-cal-config-rejected",
        }
    }
}

impl fmt::Display for DualV4CalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

impl core::error::Error for DualV4CalError {}

/// Why a wire frame was refused by a decoder of this module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DualV4WireError {
    /// The frame does not start with the expected domain header.
    BadDomain,
    /// The frame's version is not the supported one.
    BadVersion,
    /// The frame ends before a field does.
    Truncated,
    /// Bytes follow the last field.
    TrailingBytes,
    /// A string field is longer than its bound.
    FieldTooLong,
    /// A string field is not valid UTF-8.
    BadUtf8,
    /// A fixed shape field (option count, hold index) has the wrong value.
    BadShape,
    /// A presence flag, code or verdict byte has an undefined value.
    BadTag,
}

impl DualV4WireError {
    /// Stable lowercase machine-readable code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::BadDomain => "dual-v4-wire-bad-domain",
            Self::BadVersion => "dual-v4-wire-bad-version",
            Self::Truncated => "dual-v4-wire-truncated",
            Self::TrailingBytes => "dual-v4-wire-trailing-bytes",
            Self::FieldTooLong => "dual-v4-wire-field-too-long",
            Self::BadUtf8 => "dual-v4-wire-bad-utf8",
            Self::BadShape => "dual-v4-wire-bad-shape",
            Self::BadTag => "dual-v4-wire-bad-tag",
        }
    }
}

impl fmt::Display for DualV4WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

impl core::error::Error for DualV4WireError {}

/// One model's zero-float `Q16` / ppm calibration for the dialogue,
/// multi-label clause and speaker heads.
///
/// The fields are deliberately wide and public: this is the untrusted form
/// read from a calibration receipt. Nothing here is trusted until
/// [`Self::validate`] returns `Ok`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DualV4Calibration {
    /// The model this calibration was fitted for.
    pub model_id: String,
    /// Number of neutral anchors behind the dialogue slot bias (`>= 1`).
    pub dlg_n_anchors: u32,
    /// Dialogue per-option bias in `Q16`, palindromic order. Must be zero.
    pub dlg_option_bias_q16: [i64; DLG_OPTION_COUNT],
    /// Dialogue presentation-slot bias in `Q16`. Must be `[p, 0, -p]`.
    pub dlg_slot_bias_odd_q16: [i64; DLG_OPTION_COUNT],
    /// Dialogue inverse temperature in `Q16`, `1..=65_536`.
    pub dlg_beta_q16: u32,
    /// Dialogue hold offset in `Q16`, `-65_536..=65_536`.
    pub dlg_tau_hold_q16: i64,
    /// Dialogue order-stability bound in `Q16` (`>= 0`).
    pub dlg_delta_max_q16: i64,
    /// Dialogue top-1 probability floor in ppm (`0` is off).
    pub dlg_abstain_below_ppm: u32,
    /// Dialogue top-1 minus top-2 probability floor in ppm (`0` is off).
    pub dlg_min_margin_ppm: u32,
    /// Speaker per-option bias in `Q16`. Must be zero.
    pub speaker_option_bias_q16: [i64; SPEAKER_OPTION_COUNT],
    /// Speaker presentation-slot bias in `Q16`. Committed and required to fit
    /// an `i32`; not otherwise constrained.
    pub speaker_slot_bias_odd_q16: [i64; SPEAKER_OPTION_COUNT],
    /// Speaker inverse temperature in `Q16`, `1..=65_536`.
    pub speaker_beta_q16: u32,
    /// Speaker abstain offset in `Q16`. Committed and required to fit an
    /// `i32`; not otherwise constrained.
    pub speaker_tau_abstain_q16: i64,
    /// Speaker order-stability bound in `Q16` (`>= 0`).
    pub speaker_delta_max_q16: i64,
    /// Multi-label inverse temperature in `Q16`, `1..=65_536`.
    pub multi_temp_beta_q16: u32,
    /// Multi-label order-consistency bound in `Q16` (`>= 0`).
    pub multi_delta_max_q16: i64,
    /// Multi-label per-tag thresholds in ppm, in tag order.
    pub multi_thr_ppm: [u32; MULTI_EVENT_TAG_COUNT],
    /// SHA-256 commitment over every other field
    /// ([`Self::compute_digest`]).
    pub dual_cal_digest: [u8; DIGEST_LEN],
}

fn fit_i32(value: i64) -> Result<i32, DualV4CalError> {
    i32::try_from(value).map_err(|_| DualV4CalError::FieldOutOfRange)
}

impl DualV4Calibration {
    /// The SHA-256 commitment over every field but `dual_cal_digest`, under
    /// [`DUAL_V4_CAL_DIGEST_DOMAIN`].
    ///
    /// The preimage is the domain, the `model_id` and a NUL, then every
    /// number little-endian: unsigned ones as `u32`, signed ones as `i32`.
    ///
    /// # Errors
    ///
    /// Returns [`DualV4CalError::FieldOutOfRange`] when a signed field does
    /// not fit an `i32`, or a ppm field an `i32`.
    pub fn compute_digest(&self) -> Result<[u8; DIGEST_LEN], DualV4CalError> {
        let mut h = Sha256::new();
        h.update(DUAL_V4_CAL_DIGEST_DOMAIN);
        h.update(self.model_id.as_bytes());
        h.update(&[0]);
        h.update(&self.dlg_n_anchors.to_le_bytes());
        h.update(&3_u32.to_le_bytes());
        h.update(&1_i32.to_le_bytes());
        for &v in &self.dlg_option_bias_q16 {
            h.update(&fit_i32(v)?.to_le_bytes());
        }
        for &v in &self.dlg_slot_bias_odd_q16 {
            h.update(&fit_i32(v)?.to_le_bytes());
        }
        h.update(&self.dlg_beta_q16.to_le_bytes());
        h.update(&fit_i32(self.dlg_tau_hold_q16)?.to_le_bytes());
        h.update(&fit_i32(self.dlg_delta_max_q16)?.to_le_bytes());
        h.update(&fit_i32(i64::from(self.dlg_abstain_below_ppm))?.to_le_bytes());
        h.update(&fit_i32(i64::from(self.dlg_min_margin_ppm))?.to_le_bytes());
        h.update(&2_u32.to_le_bytes());
        for &v in &self.speaker_option_bias_q16 {
            h.update(&fit_i32(v)?.to_le_bytes());
        }
        for &v in &self.speaker_slot_bias_odd_q16 {
            h.update(&fit_i32(v)?.to_le_bytes());
        }
        h.update(&self.speaker_beta_q16.to_le_bytes());
        h.update(&fit_i32(self.speaker_tau_abstain_q16)?.to_le_bytes());
        h.update(&fit_i32(self.speaker_delta_max_q16)?.to_le_bytes());
        h.update(&self.multi_temp_beta_q16.to_le_bytes());
        h.update(&fit_i32(self.multi_delta_max_q16)?.to_le_bytes());
        for &thr in &self.multi_thr_ppm {
            h.update(&thr.to_le_bytes());
        }
        Ok(h.finalize())
    }

    /// Set `dual_cal_digest` to the digest of the other fields.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::compute_digest`]'s refusal.
    pub fn seal(&mut self) -> Result<(), DualV4CalError> {
        self.dual_cal_digest = self.compute_digest()?;
        Ok(())
    }

    /// Lowercase 64-hex string of [`Self::dual_cal_digest`].
    #[must_use]
    pub fn dual_cal_digest_hex(&self) -> String {
        hex_32(&self.dual_cal_digest)
    }

    /// Check every invariant, fail closed, in a fixed order.
    ///
    /// `backend_model_id` is the model the calibration is being used with.
    ///
    /// # Errors
    ///
    /// Returns the first violated invariant; see [`DualV4CalError`]. The
    /// digest is checked last, in constant time.
    pub fn validate(&self, backend_model_id: &str) -> Result<(), DualV4CalError> {
        if self.model_id != backend_model_id {
            return Err(DualV4CalError::ModelMismatch);
        }
        if self.dlg_n_anchors < 1 {
            return Err(DualV4CalError::NoAnchors);
        }

        // 1. Dialogue head.
        if self.dlg_option_bias_q16 != [0, 0, 0] {
            return Err(DualV4CalError::NonzeroOptionBias);
        }
        let [slot_first, slot_hold, slot_last] = self.dlg_slot_bias_odd_q16;
        if slot_hold != 0 || slot_first.checked_neg() != Some(slot_last) {
            return Err(DualV4CalError::NonAntisymmetricSlotBias);
        }
        if self.dlg_beta_q16 < 1 || self.dlg_beta_q16 > Q16_ONE_U32 {
            return Err(DualV4CalError::DlgNeverSharpening);
        }
        if self.dlg_tau_hold_q16 < -TAU_HOLD_CLAMP_Q16 || self.dlg_tau_hold_q16 > TAU_HOLD_CLAMP_Q16
        {
            return Err(DualV4CalError::TauHoldOutOfBounds);
        }
        if self.dlg_delta_max_q16 < 0 {
            return Err(DualV4CalError::DlgInvalidDeltaMax);
        }
        if self.dlg_abstain_below_ppm > PPM_SCALE {
            return Err(DualV4CalError::DlgInvalidAbstainBelow);
        }
        if self.dlg_min_margin_ppm > PPM_SCALE {
            return Err(DualV4CalError::DlgInvalidMinMargin);
        }

        // 2. Speaker head.
        if self.speaker_option_bias_q16 != [0, 0] {
            return Err(DualV4CalError::SpeakerCalInvalid);
        }
        if self.speaker_beta_q16 < 1
            || self.speaker_beta_q16 > Q16_ONE_U32
            || self.speaker_delta_max_q16 < 0
        {
            return Err(DualV4CalError::SpeakerParamsInvalid);
        }

        // 3. Multi-label head.
        if self.multi_temp_beta_q16 < 1 || self.multi_temp_beta_q16 > Q16_ONE_U32 {
            return Err(DualV4CalError::MultiNeverSharpening);
        }
        if self.multi_delta_max_q16 < 0 {
            return Err(DualV4CalError::MultiInvalidDeltaMax);
        }
        for (&thr, &partner_idx) in self.multi_thr_ppm.iter().zip(SWAP_MULTI_PERM.iter()) {
            if !(MULTI_THR_MIN_PPM..=MULTI_THR_MAX_PPM).contains(&thr) {
                return Err(DualV4CalError::MultiThrOutOfRange);
            }
            if self.multi_thr_ppm.get(partner_idx) != Some(&thr) {
                return Err(DualV4CalError::MultiThrAsymmetric);
            }
        }

        // 4. Commitment.
        let expected = self.compute_digest()?;
        if !ct_eq_32(&expected, &self.dual_cal_digest) {
            return Err(DualV4CalError::DigestMismatch);
        }
        Ok(())
    }

    /// The dialogue head's [`CalibrationConfigQ16`]: zero option bias, slot
    /// bias `[p, 0, -p]`, the hold option as the abstain option.
    ///
    /// Call this only on a calibration [`Self::validate`] accepted; the
    /// conversion is checked all the same.
    ///
    /// # Errors
    ///
    /// Returns [`DualV4CalError::FieldOutOfRange`] when a field does not fit
    /// its `Q16` type, or [`DualV4CalError::ConfigRejected`] when
    /// [`CalibrationConfigQ16`] refuses the values.
    pub fn dialogue_config(&self) -> Result<CalibrationConfigQ16, DualV4CalError> {
        let rejected = |_: CalibrationError| DualV4CalError::ConfigRejected;
        let [b0, b1, b2] = self.dlg_option_bias_q16;
        let [p0, p1, p2] = self.dlg_slot_bias_odd_q16;
        let mut cfg = CalibrationConfigQ16::new(
            &[fit_i32(b0)?, fit_i32(b1)?, fit_i32(b2)?],
            &[fit_i32(p0)?, fit_i32(p1)?, fit_i32(p2)?],
            Some(DLG_HOLD_IDX),
            self.dlg_beta_q16,
            fit_i32(self.dlg_tau_hold_q16)?,
            fit_i32(self.dlg_delta_max_q16)?,
        )
        .map_err(rejected)?;
        if self.dlg_abstain_below_ppm != 0 {
            cfg = cfg
                .with_abstain_below_ppm(self.dlg_abstain_below_ppm)
                .map_err(rejected)?;
        }
        if self.dlg_min_margin_ppm != 0 {
            cfg = cfg
                .with_min_margin_ppm(self.dlg_min_margin_ppm)
                .map_err(rejected)?;
        }
        let n_anchors =
            usize::try_from(self.dlg_n_anchors).map_err(|_| DualV4CalError::FieldOutOfRange)?;
        Ok(cfg.with_n_anchors(n_anchors))
    }

    /// Encode the calibration as one canonical little-endian frame under
    /// [`DUAL_V4_CAL_WIRE_DOMAIN`].
    ///
    /// # Errors
    ///
    /// Returns [`DualV4WireError::FieldTooLong`] when `model_id` is longer
    /// than [`MAX_MODEL_ID_BYTES`].
    pub fn encode_wire(&self) -> Result<Vec<u8>, DualV4WireError> {
        let mut buf = Vec::with_capacity(320);
        buf.extend_from_slice(DUAL_V4_CAL_WIRE_DOMAIN);
        buf.extend_from_slice(&DUAL_V4_CAL_WIRE_VERSION.to_le_bytes());
        put_str(&mut buf, &self.model_id, MAX_MODEL_ID_BYTES)?;
        buf.extend_from_slice(&self.dlg_n_anchors.to_le_bytes());
        buf.extend_from_slice(&3_u32.to_le_bytes());
        buf.extend_from_slice(&1_u32.to_le_bytes());
        for &v in &self.dlg_option_bias_q16 {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.dlg_slot_bias_odd_q16 {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&self.dlg_beta_q16.to_le_bytes());
        buf.extend_from_slice(&self.dlg_tau_hold_q16.to_le_bytes());
        buf.extend_from_slice(&self.dlg_delta_max_q16.to_le_bytes());
        buf.extend_from_slice(&self.dlg_abstain_below_ppm.to_le_bytes());
        buf.extend_from_slice(&self.dlg_min_margin_ppm.to_le_bytes());
        buf.extend_from_slice(&2_u32.to_le_bytes());
        for &v in &self.speaker_option_bias_q16 {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.speaker_slot_bias_odd_q16 {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&self.speaker_beta_q16.to_le_bytes());
        buf.extend_from_slice(&self.speaker_tau_abstain_q16.to_le_bytes());
        buf.extend_from_slice(&self.speaker_delta_max_q16.to_le_bytes());
        buf.extend_from_slice(&self.multi_temp_beta_q16.to_le_bytes());
        buf.extend_from_slice(&self.multi_delta_max_q16.to_le_bytes());
        for &thr in &self.multi_thr_ppm {
            buf.extend_from_slice(&thr.to_le_bytes());
        }
        buf.extend_from_slice(&self.dual_cal_digest);
        Ok(buf)
    }

    /// Decode one [`Self::encode_wire`] frame, strictly: the exact domain and
    /// version, the fixed option counts, a bounded UTF-8 `model_id` and no
    /// byte left over.
    ///
    /// Decoding checks the frame, not the calibration: call
    /// [`Self::validate`] on the result.
    ///
    /// # Errors
    ///
    /// Returns the first [`DualV4WireError`] met.
    pub fn decode_wire(raw: &[u8]) -> Result<Self, DualV4WireError> {
        let mut r = Reader::new(raw);
        r.domain(DUAL_V4_CAL_WIRE_DOMAIN)?;
        if r.u32()? != DUAL_V4_CAL_WIRE_VERSION {
            return Err(DualV4WireError::BadVersion);
        }
        let model_id = r.string(MAX_MODEL_ID_BYTES)?;
        let dlg_n_anchors = r.u32()?;
        if r.u32()? != 3 || r.u32()? != 1 {
            return Err(DualV4WireError::BadShape);
        }
        let dlg_option_bias_q16 = [r.i64()?, r.i64()?, r.i64()?];
        let dlg_slot_bias_odd_q16 = [r.i64()?, r.i64()?, r.i64()?];
        let dlg_beta_q16 = r.u32()?;
        let dlg_tau_hold_q16 = r.i64()?;
        let dlg_delta_max_q16 = r.i64()?;
        let dlg_abstain_below_ppm = r.u32()?;
        let dlg_min_margin_ppm = r.u32()?;
        if r.u32()? != 2 {
            return Err(DualV4WireError::BadShape);
        }
        let speaker_option_bias_q16 = [r.i64()?, r.i64()?];
        let speaker_slot_bias_odd_q16 = [r.i64()?, r.i64()?];
        let speaker_beta_q16 = r.u32()?;
        let speaker_tau_abstain_q16 = r.i64()?;
        let speaker_delta_max_q16 = r.i64()?;
        let multi_temp_beta_q16 = r.u32()?;
        let multi_delta_max_q16 = r.i64()?;
        let mut multi_thr_ppm = [0_u32; MULTI_EVENT_TAG_COUNT];
        for thr in &mut multi_thr_ppm {
            *thr = r.u32()?;
        }
        let dual_cal_digest = r.digest()?;
        r.finish()?;
        Ok(Self {
            model_id,
            dlg_n_anchors,
            dlg_option_bias_q16,
            dlg_slot_bias_odd_q16,
            dlg_beta_q16,
            dlg_tau_hold_q16,
            dlg_delta_max_q16,
            dlg_abstain_below_ppm,
            dlg_min_margin_ppm,
            speaker_option_bias_q16,
            speaker_slot_bias_odd_q16,
            speaker_beta_q16,
            speaker_tau_abstain_q16,
            speaker_delta_max_q16,
            multi_temp_beta_q16,
            multi_delta_max_q16,
            multi_thr_ppm,
            dual_cal_digest,
        })
    }
}

// ---------------------------------------------------------------------------
// Bounded little-endian wire helpers
// ---------------------------------------------------------------------------

fn put_str(buf: &mut Vec<u8>, s: &str, max: usize) -> Result<(), DualV4WireError> {
    if s.len() > max {
        return Err(DualV4WireError::FieldTooLong);
    }
    let len = u32::try_from(s.len()).map_err(|_| DualV4WireError::FieldTooLong)?;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

fn put_opt_digest(buf: &mut Vec<u8>, digest: Option<&[u8; DIGEST_LEN]>) {
    match digest {
        None => buf.push(0),
        Some(d) => {
            buf.push(1);
            buf.extend_from_slice(d);
        }
    }
}

struct Reader<'a> {
    rest: &'a [u8],
}

impl<'a> Reader<'a> {
    const fn new(raw: &'a [u8]) -> Self {
        Self { rest: raw }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], DualV4WireError> {
        let (head, tail) = self
            .rest
            .split_at_checked(n)
            .ok_or(DualV4WireError::Truncated)?;
        self.rest = tail;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], DualV4WireError> {
        <[u8; N]>::try_from(self.take(N)?).map_err(|_| DualV4WireError::Truncated)
    }

    fn domain(&mut self, domain: &[u8]) -> Result<(), DualV4WireError> {
        match self.rest.strip_prefix(domain) {
            Some(tail) => {
                self.rest = tail;
                Ok(())
            }
            None => Err(DualV4WireError::BadDomain),
        }
    }

    fn u8(&mut self) -> Result<u8, DualV4WireError> {
        Ok(u8::from_le_bytes(self.array()?))
    }

    fn u32(&mut self) -> Result<u32, DualV4WireError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn i32(&mut self) -> Result<i32, DualV4WireError> {
        Ok(i32::from_le_bytes(self.array()?))
    }

    fn i64(&mut self) -> Result<i64, DualV4WireError> {
        Ok(i64::from_le_bytes(self.array()?))
    }

    fn digest(&mut self) -> Result<[u8; DIGEST_LEN], DualV4WireError> {
        self.array()
    }

    fn string(&mut self, max: usize) -> Result<String, DualV4WireError> {
        let len = usize::try_from(self.u32()?).map_err(|_| DualV4WireError::FieldTooLong)?;
        if len > max {
            return Err(DualV4WireError::FieldTooLong);
        }
        let bytes = self.take(len)?;
        core::str::from_utf8(bytes)
            .map(String::from)
            .map_err(|_| DualV4WireError::BadUtf8)
    }

    fn flag(&mut self) -> Result<bool, DualV4WireError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(DualV4WireError::BadTag),
        }
    }

    fn opt_digest(&mut self) -> Result<Option<[u8; DIGEST_LEN]>, DualV4WireError> {
        if self.flag()? {
            Ok(Some(self.digest()?))
        } else {
            Ok(None)
        }
    }

    const fn finish(&self) -> Result<(), DualV4WireError> {
        if self.rest.is_empty() {
            Ok(())
        } else {
            Err(DualV4WireError::TrailingBytes)
        }
    }
}

// ---------------------------------------------------------------------------
// Dual-model consensus
// ---------------------------------------------------------------------------

/// One model's independent receipt for one utterance: its identity, its
/// calibration, its dual-pass dialogue logits and its dialogue proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DualV4ModelReceipt<'a> {
    /// The model that produced this receipt.
    pub model_id: &'a str,
    /// The model's calibration, or `None` when it has none (always a hold).
    pub calibration: Option<&'a DualV4Calibration>,
    /// Dialogue logits of the original pass in `Q16`, palindromic order
    /// `[authorize <D0>, hold, authorize <D1>]`.
    pub z_fwd_pal_q16: [i32; DLG_OPTION_COUNT],
    /// Dialogue logits of the slot-swapped pass in `Q16`, already aligned back
    /// to the same palindromic option order.
    pub z_rev_pal_q16: [i32; DLG_OPTION_COUNT],
    /// The model's canonical `REDEYE-DIALOGUE-PROOF-V1` wire bytes, if any.
    pub proof_wire: Option<&'a [u8]>,
}

impl DualV4ModelReceipt<'_> {
    /// The same receipt as seen with `<D0>` and `<D1>` exchanged: the two
    /// passes trade roles and each logit vector reverses.
    #[must_use]
    pub const fn slot_swapped(self) -> Self {
        let [f0, f1, f2] = self.z_fwd_pal_q16;
        let [r0, r1, r2] = self.z_rev_pal_q16;
        Self {
            model_id: self.model_id,
            calibration: self.calibration,
            z_fwd_pal_q16: [r2, r1, r0],
            z_rev_pal_q16: [f2, f1, f0],
            proof_wire: self.proof_wire,
        }
    }
}

/// The caller's authoritative context both model receipts are judged in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DualConsensusContext<'a> {
    /// The two menu destinations in slot order: `<D0>`, then `<D1>`.
    pub slot_order: [&'a str; 2],
    /// Destinations the caller allows (authority is never widened past it).
    pub allowed_destinations: &'a [&'a str],
    /// The caller's security alarm. An alarm always holds.
    pub security_alarm_active: bool,
    /// Saved price states, as `(destination, state)` pairs.
    pub saved_price_state: &'a [(&'a str, &'a str)],
    /// The exact raw utterance bytes.
    pub utterance: &'a [u8],
    /// The caller's live session; its menu must be exactly the two slots.
    pub expected_session: &'a ExpectedSession,
}

impl DualConsensusContext<'_> {
    /// The same context with `<D0>` and `<D1>` exchanged.
    #[must_use]
    pub const fn slot_swapped(self) -> Self {
        let [slot0, slot1] = self.slot_order;
        Self {
            slot_order: [slot1, slot0],
            allowed_destinations: self.allowed_destinations,
            security_alarm_active: self.security_alarm_active,
            saved_price_state: self.saved_price_state,
            utterance: self.utterance,
            expected_session: self.expected_session,
        }
    }
}

/// How one model fared on its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ArmVerdict {
    /// The model was not evaluated (bad context, same model twice, or alarm).
    NotEvaluated = 0,
    /// The model's dual gate authorized one of the two slots.
    Authorized = 1,
    /// The calibrated decision abstained: hold won, or confidence, margin or
    /// a tie fell short.
    Abstained = 2,
    /// The forward and reverse passes contradicted each other, or the
    /// calibrated decision and the dialogue proof named different slots.
    Contradiction = 3,
    /// The restrict-only policy blocked the proof: a hold, withdrawal,
    /// condition or uncertainty in the fold, a missing or tampered proof, a
    /// session mismatch, a widening, or a saved price that is still current.
    Veto = 4,
    /// The model has no calibration, or its calibration was refused.
    CalibrationInvalid = 5,
    /// The decision did not mirror exactly when the slots were exchanged.
    SwapVariant = 6,
    /// Scoring failed closed on checked integer arithmetic.
    ScoringError = 7,
}

impl ArmVerdict {
    /// Stable lowercase machine-readable code.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotEvaluated => "not-evaluated",
            Self::Authorized => "authorized",
            Self::Abstained => "abstained",
            Self::Contradiction => "contradiction",
            Self::Veto => "veto",
            Self::CalibrationInvalid => "calibration-invalid",
            Self::SwapVariant => "swap-variant",
            Self::ScoringError => "scoring-error",
        }
    }

    const fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            0 => Self::NotEvaluated,
            1 => Self::Authorized,
            2 => Self::Abstained,
            3 => Self::Contradiction,
            4 => Self::Veto,
            5 => Self::CalibrationInvalid,
            6 => Self::SwapVariant,
            7 => Self::ScoringError,
            _ => return None,
        })
    }
}

impl fmt::Display for ArmVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The consensus outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DualConsensusCode {
    /// Both models independently authorized the same destination.
    Authorized = 1,
    /// The slot order, the session menu or the utterance was unusable: equal
    /// or empty slots, a menu that is not exactly the two slots, an
    /// over-long `model_id`, or an utterance that is empty, not UTF-8 or
    /// longer than [`MAX_DIALOGUE_CHARS`].
    BadContext = 2,
    /// The two receipts carry the same `model_id`.
    SameModel = 3,
    /// The caller's alarm is active, or the utterance tripped the control
    /// guard.
    SecurityAlarm = 4,
    /// At least one model authorized, but not both the same destination.
    Disagreement = 5,
    /// Neither model authorized.
    Hold = 6,
}

impl DualConsensusCode {
    /// Stable lowercase machine-readable code.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Authorized => "authorized",
            Self::BadContext => "bad-context",
            Self::SameModel => "same-model",
            Self::SecurityAlarm => "security-alarm",
            Self::Disagreement => "consensus-disagreement",
            Self::Hold => "consensus-hold",
        }
    }

    const fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            1 => Self::Authorized,
            2 => Self::BadContext,
            3 => Self::SameModel,
            4 => Self::SecurityAlarm,
            5 => Self::Disagreement,
            6 => Self::Hold,
            _ => return None,
        })
    }
}

impl fmt::Display for DualConsensusCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The final consensus decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConsensusDecision<'a> {
    /// Both models authorized this menu destination.
    Authorize(&'a str),
    /// Anything else.
    Hold,
}

/// What a [`DualConsensusReceiptV1`] commits about one model.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DualArmSummary {
    /// The model's identifier.
    pub model_id: String,
    /// How the model fared on its own.
    pub verdict: ArmVerdict,
    /// The model's original-pass dialogue logits in `Q16`, palindromic order.
    pub z_fwd_pal_q16: [i32; DLG_OPTION_COUNT],
    /// The model's swapped-pass dialogue logits in `Q16`, palindromic order.
    pub z_rev_pal_q16: [i32; DLG_OPTION_COUNT],
    /// The `dual_cal_digest` the model's calibration carried, if it had one.
    pub cal_digest: Option<[u8; DIGEST_LEN]>,
    /// The model's own `ComposedReceiptV1::composed_digest`, once evaluated.
    pub composed_digest: Option<[u8; DIGEST_LEN]>,
    /// The `proof_sha256` of the model's dialogue proof, when it decoded.
    pub proof_sha256: Option<[u8; DIGEST_LEN]>,
}

impl DualArmSummary {
    const fn not_evaluated(model_id: String) -> Self {
        Self {
            model_id,
            verdict: ArmVerdict::NotEvaluated,
            z_fwd_pal_q16: [0; DLG_OPTION_COUNT],
            z_rev_pal_q16: [0; DLG_OPTION_COUNT],
            cal_digest: None,
            composed_digest: None,
            proof_sha256: None,
        }
    }

    fn encode(&self, buf: &mut Vec<u8>) -> Result<(), DualV4WireError> {
        put_str(buf, &self.model_id, MAX_MODEL_ID_BYTES)?;
        buf.push(self.verdict as u8);
        for &z in self.z_fwd_pal_q16.iter().chain(&self.z_rev_pal_q16) {
            buf.extend_from_slice(&z.to_le_bytes());
        }
        put_opt_digest(buf, self.cal_digest.as_ref());
        put_opt_digest(buf, self.composed_digest.as_ref());
        put_opt_digest(buf, self.proof_sha256.as_ref());
        Ok(())
    }

    fn decode(r: &mut Reader<'_>) -> Result<Self, DualV4WireError> {
        let model_id = r.string(MAX_MODEL_ID_BYTES)?;
        let verdict = ArmVerdict::from_code(r.u8()?).ok_or(DualV4WireError::BadTag)?;
        Ok(Self {
            model_id,
            verdict,
            z_fwd_pal_q16: [r.i32()?, r.i32()?, r.i32()?],
            z_rev_pal_q16: [r.i32()?, r.i32()?, r.i32()?],
            cal_digest: r.opt_digest()?,
            composed_digest: r.opt_digest()?,
            proof_sha256: r.opt_digest()?,
        })
    }
}

/// The sealed outcome of [`verify_dual_consensus_receipt`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DualConsensusReceiptV1 {
    /// Receipt format version (`1`).
    pub version: u32,
    /// The consensus outcome.
    pub code: DualConsensusCode,
    /// The authorized destination: `Some` exactly when `code` is
    /// [`DualConsensusCode::Authorized`].
    pub authorized: Option<String>,
    /// The two menu destinations in slot order (empty on a bad context).
    pub slot_order: [String; 2],
    /// Control-guard findings mask of the utterance (`1` for a bare caller
    /// alarm).
    pub caller_flags_mask: u32,
    /// The first model's summary.
    pub arm_a: DualArmSummary,
    /// The second model's summary.
    pub arm_b: DualArmSummary,
    /// SHA-256 over [`Self::encode_canonical_payload`].
    pub consensus_digest: [u8; DIGEST_LEN],
}

impl DualConsensusReceiptV1 {
    /// The final decision this receipt stands for.
    #[must_use]
    pub fn decision(&self) -> ConsensusDecision<'_> {
        match (self.code, self.authorized.as_deref()) {
            (DualConsensusCode::Authorized, Some(dest)) => ConsensusDecision::Authorize(dest),
            _ => ConsensusDecision::Hold,
        }
    }

    /// Encode every committed field under
    /// [`DUAL_CONSENSUS_RECEIPT_DOMAIN`], little-endian and length-prefixed.
    ///
    /// # Errors
    ///
    /// Returns [`DualV4WireError::FieldTooLong`] when a destination or
    /// `model_id` is longer than its bound.
    pub fn encode_canonical_payload(&self) -> Result<Vec<u8>, DualV4WireError> {
        let mut buf = Vec::with_capacity(512);
        buf.extend_from_slice(DUAL_CONSENSUS_RECEIPT_DOMAIN);
        buf.extend_from_slice(&self.version.to_le_bytes());
        buf.push(self.code as u8);
        match self.authorized.as_deref() {
            None => buf.push(0),
            Some(dest) => {
                buf.push(1);
                put_str(&mut buf, dest, MAX_MENU_ITEM_BYTES)?;
            }
        }
        for slot in &self.slot_order {
            put_str(&mut buf, slot, MAX_MENU_ITEM_BYTES)?;
        }
        buf.extend_from_slice(&self.caller_flags_mask.to_le_bytes());
        self.arm_a.encode(&mut buf)?;
        self.arm_b.encode(&mut buf)?;
        Ok(buf)
    }

    /// The canonical payload followed by [`Self::consensus_digest`].
    ///
    /// # Errors
    ///
    /// Propagates [`Self::encode_canonical_payload`]'s refusal.
    pub fn encode_wire(&self) -> Result<Vec<u8>, DualV4WireError> {
        let mut buf = self.encode_canonical_payload()?;
        buf.extend_from_slice(&self.consensus_digest);
        Ok(buf)
    }

    /// Decode one [`Self::encode_wire`] frame, strictly. The digest is read,
    /// not checked: call [`Self::verify_structure`] on the result.
    ///
    /// # Errors
    ///
    /// Returns the first [`DualV4WireError`] met.
    pub fn decode_wire(raw: &[u8]) -> Result<Self, DualV4WireError> {
        let mut r = Reader::new(raw);
        r.domain(DUAL_CONSENSUS_RECEIPT_DOMAIN)?;
        let version = r.u32()?;
        if version != DUAL_CONSENSUS_RECEIPT_VERSION {
            return Err(DualV4WireError::BadVersion);
        }
        let code = DualConsensusCode::from_code(r.u8()?).ok_or(DualV4WireError::BadTag)?;
        let authorized = if r.flag()? {
            Some(r.string(MAX_MENU_ITEM_BYTES)?)
        } else {
            None
        };
        let slot_order = [
            r.string(MAX_MENU_ITEM_BYTES)?,
            r.string(MAX_MENU_ITEM_BYTES)?,
        ];
        let caller_flags_mask = r.u32()?;
        let arm_a = DualArmSummary::decode(&mut r)?;
        let arm_b = DualArmSummary::decode(&mut r)?;
        let consensus_digest = r.digest()?;
        r.finish()?;
        Ok(Self {
            version,
            code,
            authorized,
            slot_order,
            caller_flags_mask,
            arm_a,
            arm_b,
            consensus_digest,
        })
    }

    /// Recompute the commitment and compare it in constant time.
    #[must_use]
    pub fn verify_integrity(&self) -> bool {
        self.encode_canonical_payload()
            .is_ok_and(|payload| ct_eq_32(&sha256(&payload), &self.consensus_digest))
    }

    /// Verify the commitment and the fail-closed shape of the receipt.
    ///
    /// Returns `true` only if the version is supported, the digest matches,
    /// and `authorized` is `Some(dest)` exactly when the code is
    /// [`DualConsensusCode::Authorized`]; an authorized receipt must also
    /// name one of its two distinct slots, carry two different `model_id`s,
    /// a clear findings mask, and for each model the verdict
    /// [`ArmVerdict::Authorized`] with its calibration, composed-receipt and
    /// proof digests present.
    #[must_use]
    pub fn verify_structure(&self) -> bool {
        if self.version != DUAL_CONSENSUS_RECEIPT_VERSION || !self.verify_integrity() {
            return false;
        }
        let arm_ok = |arm: &DualArmSummary| {
            arm.verdict == ArmVerdict::Authorized
                && arm.cal_digest.is_some()
                && arm.composed_digest.is_some()
                && arm.proof_sha256.is_some()
        };
        match (self.code, self.authorized.as_deref()) {
            (DualConsensusCode::Authorized, Some(dest)) => {
                let [slot0, slot1] = &self.slot_order;
                !dest.is_empty()
                    && slot0 != slot1
                    && (dest == slot0 || dest == slot1)
                    && self.caller_flags_mask == 0
                    && self.arm_a.model_id != self.arm_b.model_id
                    && arm_ok(&self.arm_a)
                    && arm_ok(&self.arm_b)
            }
            (DualConsensusCode::Authorized, None) | (_, Some(_)) => false,
            (_, None) => true,
        }
    }

    /// Lowercase 64-hex string of [`Self::consensus_digest`].
    #[must_use]
    pub fn consensus_digest_hex(&self) -> String {
        hex_32(&self.consensus_digest)
    }
}

/// One model's full evaluation, beside the sealed receipt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DualArmOutcome {
    /// How the model fared on its own.
    pub verdict: ArmVerdict,
    /// Why the calibration was refused, when it was.
    pub cal_error: Option<DualV4CalError>,
    /// The model's own dual-gate receipt, when it was evaluated.
    pub composed: Option<ComposedReceiptV1>,
}

impl DualArmOutcome {
    const fn bare(verdict: ArmVerdict) -> Self {
        Self {
            verdict,
            cal_error: None,
            composed: None,
        }
    }

    /// The destination this model authorized on its own, if it did.
    #[must_use]
    pub fn authorized(&self) -> Option<&str> {
        if self.verdict == ArmVerdict::Authorized {
            self.composed.as_ref()?.authorized.as_deref()
        } else {
            None
        }
    }
}

/// The result of [`verify_dual_consensus_receipt`]: the sealed receipt and
/// each model's full evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DualConsensusOutcome {
    /// The sealed consensus receipt.
    pub receipt: DualConsensusReceiptV1,
    /// The first model's evaluation.
    pub arm_a: DualArmOutcome,
    /// The second model's evaluation.
    pub arm_b: DualArmOutcome,
}

fn mirrored_decision(decision: DecisionQ16) -> DecisionQ16 {
    match decision {
        DecisionQ16::Selected(idx) => {
            DecisionQ16::Selected(DLG_OPTION_COUNT.saturating_sub(1).saturating_sub(idx))
        }
        DecisionQ16::Abstain { .. } => decision,
    }
}

/// Whether `swapped` is exactly `original` with `<D0>` and `<D1>` exchanged.
fn mirrors(original: &VerifyOrderResultQ16, swapped: &VerifyOrderResultQ16) -> bool {
    swapped.decision == mirrored_decision(original.decision)
        && swapped.order_consistent == original.order_consistent
        && swapped.top_delta_q16 == original.top_delta_q16
        && swapped.order_max_prob_delta_ppm == original.order_max_prob_delta_ppm
        && swapped.margin_ppm == original.margin_ppm
        && swapped.logit_margin_q16 == original.logit_margin_q16
        && swapped.probs_ppm.iter().eq(original.probs_ppm.iter().rev())
        && swapped
            .probs_fwd_ppm
            .iter()
            .eq(original.probs_rev_ppm.iter().rev())
        && swapped
            .probs_rev_ppm
            .iter()
            .eq(original.probs_fwd_ppm.iter().rev())
}

/// Score a dual-pass dialogue decision and its slot-swapped twin, and say
/// whether the twin mirrors the original exactly.
///
/// For a config with zero option bias, slot bias `[p, 0, -p]` and the hold
/// option in the middle this is always `Ok(true)`; any other config can
/// break it, which is what [`DualV4Calibration::validate`] rules out.
///
/// # Errors
///
/// Propagates [`CalibrationError`] from [`score_verify_order_q16`].
pub fn dialogue_swap_invariant(
    config: &CalibrationConfigQ16,
    z_fwd_pal_q16: [i32; DLG_OPTION_COUNT],
    z_rev_pal_q16: [i32; DLG_OPTION_COUNT],
) -> Result<bool, CalibrationError> {
    let original = score_verify_order_q16(&z_fwd_pal_q16, &z_rev_pal_q16, config, None)?;
    let [f0, f1, f2] = z_fwd_pal_q16;
    let [r0, r1, r2] = z_rev_pal_q16;
    let swapped = score_verify_order_q16(&[r2, r1, r0], &[f2, f1, f0], config, None)?;
    Ok(mirrors(&original, &swapped))
}

fn evaluate_arm(
    model: &DualV4ModelReceipt<'_>,
    ctx: &DualConsensusContext<'_>,
    proof_wire: Option<&[u8]>,
) -> DualArmOutcome {
    let Some(cal) = model.calibration else {
        return DualArmOutcome {
            verdict: ArmVerdict::CalibrationInvalid,
            cal_error: Some(DualV4CalError::Uncalibrated),
            composed: None,
        };
    };
    let config = match cal
        .validate(model.model_id)
        .and_then(|()| cal.dialogue_config())
    {
        Ok(config) => config,
        Err(err) => {
            return DualArmOutcome {
                verdict: ArmVerdict::CalibrationInvalid,
                cal_error: Some(err),
                composed: None,
            };
        }
    };
    let [slot0, slot1] = ctx.slot_order;
    let Ok(composed) = evaluate_composed_decision(
        &config,
        &[slot0, HOLD_LABEL, slot1],
        &model.z_fwd_pal_q16,
        &model.z_rev_pal_q16,
        None,
        ctx.allowed_destinations,
        false,
        ctx.saved_price_state,
        proof_wire,
        ctx.utterance,
        ctx.expected_session,
    ) else {
        return DualArmOutcome::bare(ArmVerdict::ScoringError);
    };
    let verdict = match dialogue_swap_invariant(&config, model.z_fwd_pal_q16, model.z_rev_pal_q16) {
        Err(_) => ArmVerdict::ScoringError,
        Ok(false) => ArmVerdict::SwapVariant,
        Ok(true) => match composed.code {
            ComposedCode::Authorized => match composed.authorized.as_deref() {
                Some(dest) if dest == slot0 || dest == slot1 => ArmVerdict::Authorized,
                _ => ArmVerdict::Contradiction,
            },
            ComposedCode::CalibrationAbstained(AbstainReason::OrderInconsistent)
            | ComposedCode::TargetDisagreement => ArmVerdict::Contradiction,
            ComposedCode::CalibrationAbstained(_) => ArmVerdict::Abstained,
            ComposedCode::PolicyBlocked(_) => ArmVerdict::Veto,
            ComposedCode::BadOptionLabels => ArmVerdict::ScoringError,
        },
    };
    DualArmOutcome {
        verdict,
        cal_error: None,
        composed: Some(composed),
    }
}

fn summarize(model: &DualV4ModelReceipt<'_>, outcome: &DualArmOutcome) -> DualArmSummary {
    DualArmSummary {
        model_id: String::from(model.model_id),
        verdict: outcome.verdict,
        z_fwd_pal_q16: model.z_fwd_pal_q16,
        z_rev_pal_q16: model.z_rev_pal_q16,
        cal_digest: model.calibration.map(|cal| cal.dual_cal_digest),
        composed_digest: outcome.composed.as_ref().map(|c| c.composed_digest),
        proof_sha256: outcome.composed.as_ref().and_then(|c| c.proof_sha256),
    }
}

fn context_is_usable(
    model_a: &DualV4ModelReceipt<'_>,
    model_b: &DualV4ModelReceipt<'_>,
    ctx: &DualConsensusContext<'_>,
) -> bool {
    let [slot0, slot1] = ctx.slot_order;
    let menu = &ctx.expected_session.menu;
    !slot0.is_empty()
        && !slot1.is_empty()
        && slot0 != slot1
        && slot0.len() <= MAX_MENU_ITEM_BYTES
        && slot1.len() <= MAX_MENU_ITEM_BYTES
        && menu.len() == 2
        && menu.iter().any(|m| m == slot0)
        && menu.iter().any(|m| m == slot1)
        && model_a.model_id.len() <= MAX_MODEL_ID_BYTES
        && model_b.model_id.len() <= MAX_MODEL_ID_BYTES
}

fn seal(
    code: DualConsensusCode,
    authorized: Option<String>,
    slot_order: [String; 2],
    caller_flags_mask: u32,
    arm_a: DualArmSummary,
    arm_b: DualArmSummary,
) -> DualConsensusReceiptV1 {
    let mut receipt = DualConsensusReceiptV1 {
        version: DUAL_CONSENSUS_RECEIPT_VERSION,
        code,
        authorized,
        slot_order,
        caller_flags_mask,
        arm_a,
        arm_b,
        consensus_digest: [0_u8; DIGEST_LEN],
    };
    // Every string was bounded before sealing, so the payload always encodes;
    // an unencodable receipt keeps the all-zero digest and never verifies.
    if let Ok(payload) = receipt.encode_canonical_payload() {
        receipt.consensus_digest = sha256(&payload);
    }
    receipt
}

/// Verify two independent model receipts for one utterance and seal the
/// fail-closed consensus.
///
/// The result authorizes a destination only if the two `model_id`s differ,
/// no alarm is active and the control guard finds nothing in the utterance,
/// both calibrations validate, both models independently clear the dual gate
/// for the same destination with an exactly slot-swap-invariant decision,
/// and the second model's logits also clear the gate against the first
/// model's proof. Everything else is a hold; see [`DualConsensusCode`] and
/// [`ArmVerdict`] for why.
#[must_use]
pub fn verify_dual_consensus_receipt(
    model_a: &DualV4ModelReceipt<'_>,
    model_b: &DualV4ModelReceipt<'_>,
    ctx: &DualConsensusContext<'_>,
) -> DualConsensusOutcome {
    let hold = |code, slots: [String; 2], flags, a: DualArmOutcome, b: DualArmOutcome| {
        let (sum_a, sum_b) = if code == DualConsensusCode::BadContext {
            (
                DualArmSummary::not_evaluated(String::new()),
                DualArmSummary::not_evaluated(String::new()),
            )
        } else {
            (summarize(model_a, &a), summarize(model_b, &b))
        };
        DualConsensusOutcome {
            receipt: seal(code, None, slots, flags, sum_a, sum_b),
            arm_a: a,
            arm_b: b,
        }
    };
    let idle = || DualArmOutcome::bare(ArmVerdict::NotEvaluated);

    let text = core::str::from_utf8(ctx.utterance).ok().filter(|t| {
        !t.is_empty() && t.chars().take(MAX_DIALOGUE_CHARS + 1).count() <= MAX_DIALOGUE_CHARS
    });
    let Some(text) = text else {
        return hold(
            DualConsensusCode::BadContext,
            [String::new(), String::new()],
            0,
            idle(),
            idle(),
        );
    };
    if !context_is_usable(model_a, model_b, ctx) {
        return hold(
            DualConsensusCode::BadContext,
            [String::new(), String::new()],
            0,
            idle(),
            idle(),
        );
    }
    let [slot0, slot1] = ctx.slot_order;
    let slot_names = || [String::from(slot0), String::from(slot1)];

    if model_a.model_id == model_b.model_id {
        return hold(
            DualConsensusCode::SameModel,
            slot_names(),
            0,
            idle(),
            idle(),
        );
    }

    let findings = scan_controls(text).mask();
    if ctx.security_alarm_active || findings != 0 {
        let flags = if findings == 0 { 1 } else { findings };
        return hold(
            DualConsensusCode::SecurityAlarm,
            slot_names(),
            flags,
            idle(),
            idle(),
        );
    }

    let arm_a = evaluate_arm(model_a, ctx, model_a.proof_wire);
    let arm_b = evaluate_arm(model_b, ctx, model_b.proof_wire);

    let agreed = match (arm_a.authorized(), arm_b.authorized()) {
        (Some(dest_a), Some(dest_b)) if dest_a == dest_b => {
            // The second model must also clear the gate against the first
            // model's proof, so one proof carries the consensus.
            let cross = evaluate_arm(model_b, ctx, model_a.proof_wire);
            (cross.authorized() == Some(dest_a)).then(|| String::from(dest_a))
        }
        _ => None,
    };
    if let Some(dest) = agreed {
        let receipt = seal(
            DualConsensusCode::Authorized,
            Some(dest),
            slot_names(),
            0,
            summarize(model_a, &arm_a),
            summarize(model_b, &arm_b),
        );
        return DualConsensusOutcome {
            receipt,
            arm_a,
            arm_b,
        };
    }
    let code = if arm_a.authorized().is_some() || arm_b.authorized().is_some() {
        DualConsensusCode::Disagreement
    } else {
        DualConsensusCode::Hold
    };
    hold(code, slot_names(), 0, arm_a, arm_b)
}

/// Re-derive a consensus receipt from its inputs and accept it only when it
/// verifies structurally and agrees with the re-derived receipt in every
/// field, digest included.
#[must_use]
pub fn replay_dual_consensus_receipt(
    receipt: &DualConsensusReceiptV1,
    model_a: &DualV4ModelReceipt<'_>,
    model_b: &DualV4ModelReceipt<'_>,
    ctx: &DualConsensusContext<'_>,
) -> bool {
    if !receipt.verify_structure() {
        return false;
    }
    let fresh = verify_dual_consensus_receipt(model_a, model_b, ctx).receipt;
    ct_eq_32(&fresh.consensus_digest, &receipt.consensus_digest) && fresh == *receipt
}
