//! Tests for [`redeye_core::dual_v4_cal`]: every `DualV4Calibration`
//! invariant at its boundary and at the integer extremes, the wire codec
//! under truncation and every single-bit flip, exact slot-swap invariance of
//! the calibrated dialogue decision, and the fail-closed dual-model
//! consensus under single and dual corruption, with seeded generators.

#![deny(clippy::float_arithmetic)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    clippy::struct_excessive_bools,
    reason = "integration test assertions, fault tables and seeded generators"
)]

use redeye_core::composed_receipt::{
    ComposedCode, evaluate_composed_decision, verify_composed_receipt,
};
use redeye_core::dialogue_proof::{ByteSpan, ExpectedSession, build_proof, encode_proof};
use redeye_core::dual_v4_cal::{
    ArmVerdict, ConsensusDecision, DLG_HOLD_IDX, DUAL_CONSENSUS_RECEIPT_DOMAIN,
    DUAL_CONSENSUS_RECEIPT_VERSION, DUAL_V4_CAL_DIGEST_DOMAIN, DUAL_V4_CAL_WIRE_DOMAIN,
    DualConsensusCode, DualConsensusContext, DualConsensusOutcome, DualConsensusReceiptV1,
    DualV4CalError, DualV4Calibration, DualV4ModelReceipt, DualV4WireError, HOLD_LABEL,
    MAX_DIALOGUE_CHARS, MAX_MODEL_ID_BYTES, MULTI_THR_MAX_PPM, MULTI_THR_MIN_PPM,
    TAU_HOLD_CLAMP_Q16, dialogue_swap_invariant, replay_dual_consensus_receipt,
    verify_dual_consensus_receipt,
};
use redeye_core::hash::sha256;
use redeye_core::multilabel_fold::{
    MultiLabelClause, SWAP_MULTI_PERM, SlotOrder, fold_multilabel_clauses, tag,
};
use redeye_core::neutral_cal::{
    CalibrationConfigQ16, DecideParamsQ16, PPM_SCALE, Q16_ONE_U32, fit_neutral_debiasing_q16,
};

const MODEL_A: &str = "25m_lora_v4";
const MODEL_B: &str = "150m_lora_v4";
const AMBER: &str = "Amber";
const BIRCH: &str = "Birch";
const PROMPT: &str = "depot-and-price";

/// `SplitMix64`: a small seeded generator, so every run draws the same cases.
struct Seeded(u64);

impl Seeded {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// An index in `0..n`.
    fn index(&mut self, n: usize) -> usize {
        usize::try_from(self.below(u64::try_from(n).unwrap())).unwrap()
    }

    /// A value in `lo..=hi`.
    fn between(&mut self, lo: i64, hi: i64) -> i64 {
        lo + i64::try_from(self.below(u64::try_from(hi - lo + 1).unwrap())).unwrap()
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.index(items.len())]
    }

    /// A signed value from the boundaries a `Q16` field can meet.
    fn edge_i64(&mut self) -> i64 {
        const EDGES: [i64; 22] = [
            i64::MIN,
            i64::MIN + 1,
            -(1 << 32),
            i32::MIN as i64 - 1,
            i32::MIN as i64,
            i32::MIN as i64 + 1,
            -65_537,
            -65_536,
            -65_535,
            -1,
            0,
            1,
            65_535,
            65_536,
            65_537,
            i32::MAX as i64 - 1,
            i32::MAX as i64,
            i32::MAX as i64 + 1,
            1 << 32,
            i64::MAX - 1,
            i64::MAX,
            12_345,
        ];
        if self.below(4) == 0 {
            self.between(-200_000, 200_000)
        } else {
            self.pick(&EDGES)
        }
    }

    fn edge_u32(&mut self) -> u32 {
        const EDGES: [u32; 16] = [
            0,
            1,
            2,
            49_999,
            50_000,
            50_001,
            65_535,
            65_536,
            65_537,
            949_999,
            950_000,
            950_001,
            1_000_000,
            1_000_001,
            i32::MAX as u32,
            u32::MAX,
        ];
        if self.below(4) == 0 {
            u32::try_from(self.below(1_100_000)).unwrap()
        } else {
            self.pick(&EDGES)
        }
    }

    /// A valid, sealed calibration with varied parameters.
    fn calibration(&mut self, model_id: &str) -> DualV4Calibration {
        let p = self.between(-40_000, 40_000);
        let sp = self.between(-9_000, 9_000);
        let pair = |rng: &mut Self| u32::try_from(rng.between(50_000, 950_000)).unwrap();
        let (t01, t23, t56) = (pair(self), pair(self), pair(self));
        let mut cal = DualV4Calibration {
            model_id: model_id.to_owned(),
            dlg_n_anchors: u32::try_from(self.between(1, 600)).unwrap(),
            dlg_option_bias_q16: [0, 0, 0],
            dlg_slot_bias_odd_q16: [p, 0, -p],
            dlg_beta_q16: u32::try_from(self.between(20_000, 65_536)).unwrap(),
            dlg_tau_hold_q16: self.between(-65_536, 65_536),
            dlg_delta_max_q16: self.between(60_000, 400_000),
            dlg_abstain_below_ppm: u32::try_from(self.pick(&[0, 0, 400_000, 550_000])).unwrap(),
            dlg_min_margin_ppm: u32::try_from(self.pick(&[0, 0, 50_000, 200_000])).unwrap(),
            speaker_option_bias_q16: [0, 0],
            speaker_slot_bias_odd_q16: [sp, -sp],
            speaker_beta_q16: Q16_ONE_U32,
            speaker_tau_abstain_q16: 0,
            speaker_delta_max_q16: 163_840,
            multi_temp_beta_q16: u32::try_from(self.between(30_000, 65_536)).unwrap(),
            multi_delta_max_q16: self.between(0, 300_000),
            multi_thr_ppm: [
                t01,
                t01,
                t23,
                t23,
                pair(self),
                t56,
                t56,
                pair(self),
                pair(self),
            ],
            dual_cal_digest: [0; 32],
        };
        cal.seal().unwrap();
        cal
    }
}

fn base_cal(model_id: &str) -> DualV4Calibration {
    let mut cal = DualV4Calibration {
        model_id: model_id.to_owned(),
        dlg_n_anchors: 240,
        dlg_option_bias_q16: [0, 0, 0],
        dlg_slot_bias_odd_q16: [1_875, 0, -1_875],
        dlg_beta_q16: 43_691,
        dlg_tau_hold_q16: -9_830,
        dlg_delta_max_q16: 163_840,
        dlg_abstain_below_ppm: 0,
        dlg_min_margin_ppm: 150_000,
        speaker_option_bias_q16: [0, 0],
        speaker_slot_bias_odd_q16: [412, -412],
        speaker_beta_q16: Q16_ONE_U32,
        speaker_tau_abstain_q16: 0,
        speaker_delta_max_q16: 163_840,
        multi_temp_beta_q16: 52_429,
        multi_delta_max_q16: 131_072,
        multi_thr_ppm: [
            500_000, 500_000, 450_000, 450_000, 600_000, 550_000, 550_000, 400_000, 350_000,
        ],
        dual_cal_digest: [0; 32],
    };
    cal.seal().unwrap();
    cal
}

/// `base_cal` with one change, sealed again so only the change is at fault.
fn resealed(change: impl FnOnce(&mut DualV4Calibration)) -> DualV4Calibration {
    let mut cal = base_cal(MODEL_A);
    change(&mut cal);
    // A field that cannot be committed leaves the stale digest in place; the
    // validator then names the field, never the digest.
    let _ = cal.seal();
    cal
}

fn verdict(cal: &DualV4Calibration) -> Result<(), DualV4CalError> {
    cal.validate(MODEL_A)
}

// ---------------------------------------------------------------------------
// DualV4Calibration invariants
// ---------------------------------------------------------------------------

#[test]
fn a_sound_calibration_validates_and_commits_every_field() {
    let cal = base_cal(MODEL_A);
    assert_eq!(verdict(&cal), Ok(()));
    assert_eq!(cal.compute_digest(), Ok(cal.dual_cal_digest));
    assert_eq!(cal.dual_cal_digest_hex().len(), 64);
    assert_eq!(
        cal.validate(MODEL_B),
        Err(DualV4CalError::ModelMismatch),
        "a calibration is good only for its own model"
    );

    // The digest preimage, spelled out independently of the module.
    let mut pre = Vec::new();
    pre.extend_from_slice(DUAL_V4_CAL_DIGEST_DOMAIN);
    pre.extend_from_slice(MODEL_A.as_bytes());
    pre.push(0);
    pre.extend_from_slice(&240_u32.to_le_bytes());
    pre.extend_from_slice(&3_u32.to_le_bytes());
    pre.extend_from_slice(&1_i32.to_le_bytes());
    for v in [0_i32, 0, 0, 1_875, 0, -1_875] {
        pre.extend_from_slice(&v.to_le_bytes());
    }
    pre.extend_from_slice(&43_691_u32.to_le_bytes());
    for v in [-9_830_i32, 163_840, 0, 150_000] {
        pre.extend_from_slice(&v.to_le_bytes());
    }
    pre.extend_from_slice(&2_u32.to_le_bytes());
    for v in [0_i32, 0, 412, -412] {
        pre.extend_from_slice(&v.to_le_bytes());
    }
    pre.extend_from_slice(&65_536_u32.to_le_bytes());
    for v in [0_i32, 163_840] {
        pre.extend_from_slice(&v.to_le_bytes());
    }
    pre.extend_from_slice(&52_429_u32.to_le_bytes());
    pre.extend_from_slice(&131_072_i32.to_le_bytes());
    for thr in cal.multi_thr_ppm {
        pre.extend_from_slice(&thr.to_le_bytes());
    }
    assert_eq!(sha256(&pre), cal.dual_cal_digest);
    assert_eq!(pre.len(), 30 + MODEL_A.len() + 1 + 132);
}

#[test]
fn every_invariant_is_refused_by_name() {
    use DualV4CalError as E;
    let cases: Vec<(DualV4Calibration, E)> = vec![
        (resealed(|c| c.model_id = MODEL_B.into()), E::ModelMismatch),
        (resealed(|c| c.dlg_n_anchors = 0), E::NoAnchors),
        (
            resealed(|c| c.dlg_option_bias_q16 = [1, 0, 0]),
            E::NonzeroOptionBias,
        ),
        (
            resealed(|c| c.dlg_option_bias_q16 = [0, 0, -1]),
            E::NonzeroOptionBias,
        ),
        (
            resealed(|c| c.dlg_option_bias_q16 = [7, 0, -7]),
            E::NonzeroOptionBias,
        ),
        (
            resealed(|c| c.dlg_slot_bias_odd_q16 = [1_875, 1, -1_875]),
            E::NonAntisymmetricSlotBias,
        ),
        (
            resealed(|c| c.dlg_slot_bias_odd_q16 = [1_875, 0, -1_874]),
            E::NonAntisymmetricSlotBias,
        ),
        (
            resealed(|c| c.dlg_slot_bias_odd_q16 = [1_875, 0, 1_875]),
            E::NonAntisymmetricSlotBias,
        ),
        (resealed(|c| c.dlg_beta_q16 = 0), E::DlgNeverSharpening),
        (resealed(|c| c.dlg_beta_q16 = 65_537), E::DlgNeverSharpening),
        (
            resealed(|c| c.dlg_tau_hold_q16 = 65_537),
            E::TauHoldOutOfBounds,
        ),
        (
            resealed(|c| c.dlg_tau_hold_q16 = -65_537),
            E::TauHoldOutOfBounds,
        ),
        // The hold skew of +1.93 a fitted threshold once reached.
        (
            resealed(|c| c.dlg_tau_hold_q16 = 126_484),
            E::TauHoldOutOfBounds,
        ),
        (
            resealed(|c| c.dlg_delta_max_q16 = -1),
            E::DlgInvalidDeltaMax,
        ),
        (
            resealed(|c| c.dlg_abstain_below_ppm = 1_000_001),
            E::DlgInvalidAbstainBelow,
        ),
        (
            resealed(|c| c.dlg_min_margin_ppm = 1_000_001),
            E::DlgInvalidMinMargin,
        ),
        (
            resealed(|c| c.speaker_option_bias_q16 = [0, 1]),
            E::SpeakerCalInvalid,
        ),
        (
            resealed(|c| c.speaker_beta_q16 = 0),
            E::SpeakerParamsInvalid,
        ),
        (
            resealed(|c| c.speaker_beta_q16 = 65_537),
            E::SpeakerParamsInvalid,
        ),
        (
            resealed(|c| c.speaker_delta_max_q16 = -1),
            E::SpeakerParamsInvalid,
        ),
        (
            resealed(|c| c.multi_temp_beta_q16 = 0),
            E::MultiNeverSharpening,
        ),
        (
            resealed(|c| c.multi_temp_beta_q16 = 65_537),
            E::MultiNeverSharpening,
        ),
        (
            resealed(|c| c.multi_delta_max_q16 = -1),
            E::MultiInvalidDeltaMax,
        ),
        (
            resealed(|c| c.multi_thr_ppm[4] = 49_999),
            E::MultiThrOutOfRange,
        ),
        (
            resealed(|c| c.multi_thr_ppm[8] = 950_001),
            E::MultiThrOutOfRange,
        ),
        (
            resealed(|c| c.multi_thr_ppm[0] = 500_001),
            E::MultiThrAsymmetric,
        ),
        (
            resealed(|c| c.multi_thr_ppm[3] = 449_999),
            E::MultiThrAsymmetric,
        ),
        (
            resealed(|c| c.multi_thr_ppm[6] = 60_000),
            E::MultiThrAsymmetric,
        ),
    ];
    for (cal, want) in cases {
        assert_eq!(verdict(&cal), Err(want), "{cal:?}");
        assert_ne!(want.code(), "");
    }
    // The first violated rule is the one named.
    let both = resealed(|c| {
        c.dlg_tau_hold_q16 = 70_000;
        c.dlg_option_bias_q16 = [3, 0, -3];
        c.multi_thr_ppm[0] = 1;
    });
    assert_eq!(verdict(&both), Err(DualV4CalError::NonzeroOptionBias));
}

#[test]
fn boundaries_are_inclusive_exactly_where_stated() {
    let ok = |change: fn(&mut DualV4Calibration)| assert_eq!(verdict(&resealed(change)), Ok(()));
    ok(|c| c.dlg_n_anchors = 1);
    ok(|c| c.dlg_n_anchors = u32::MAX);
    ok(|c| c.dlg_beta_q16 = 1);
    ok(|c| c.dlg_beta_q16 = Q16_ONE_U32);
    ok(|c| c.dlg_tau_hold_q16 = TAU_HOLD_CLAMP_Q16);
    ok(|c| c.dlg_tau_hold_q16 = -TAU_HOLD_CLAMP_Q16);
    ok(|c| c.dlg_tau_hold_q16 = 0);
    ok(|c| c.dlg_delta_max_q16 = 0);
    ok(|c| c.dlg_delta_max_q16 = i64::from(i32::MAX));
    ok(|c| c.dlg_abstain_below_ppm = PPM_SCALE);
    ok(|c| c.dlg_min_margin_ppm = 0);
    ok(|c| c.dlg_min_margin_ppm = PPM_SCALE);
    ok(|c| c.dlg_slot_bias_odd_q16 = [0, 0, 0]);
    ok(|c| c.dlg_slot_bias_odd_q16 = [i64::from(i32::MAX), 0, -i64::from(i32::MAX)]);
    ok(|c| c.dlg_slot_bias_odd_q16 = [-i64::from(i32::MAX), 0, i64::from(i32::MAX)]);
    ok(|c| c.speaker_beta_q16 = 1);
    ok(|c| c.speaker_delta_max_q16 = 0);
    ok(|c| c.speaker_slot_bias_odd_q16 = [i64::from(i32::MIN), i64::from(i32::MAX)]);
    ok(|c| c.speaker_tau_abstain_q16 = i64::from(i32::MIN));
    ok(|c| c.multi_temp_beta_q16 = 1);
    ok(|c| c.multi_temp_beta_q16 = Q16_ONE_U32);
    ok(|c| c.multi_delta_max_q16 = 0);
    ok(|c| c.multi_thr_ppm = [MULTI_THR_MIN_PPM; 9]);
    ok(|c| c.multi_thr_ppm = [MULTI_THR_MAX_PPM; 9]);
    // The three unpaired tags are free of each other.
    ok(|c| {
        c.multi_thr_ppm[4] = 60_000;
        c.multi_thr_ppm[7] = 70_000;
        c.multi_thr_ppm[8] = 940_000;
    });
    // Each pair moves together.
    for (i, j) in [(0, 1), (2, 3), (5, 6)] {
        assert_eq!(SWAP_MULTI_PERM[i], j);
        let mut cal = base_cal(MODEL_A);
        cal.multi_thr_ppm[i] = 123_456;
        cal.multi_thr_ppm[j] = 123_456;
        cal.seal().unwrap();
        assert_eq!(verdict(&cal), Ok(()));
        cal.multi_thr_ppm[j] = 123_457;
        cal.seal().unwrap();
        assert_eq!(verdict(&cal), Err(DualV4CalError::MultiThrAsymmetric));
    }
}

#[test]
fn integer_extremes_are_refused_without_wrapping() {
    use DualV4CalError as E;
    let refused = |change: fn(&mut DualV4Calibration), want: E| {
        assert_eq!(verdict(&resealed(change)), Err(want));
    };
    // `-i64::MIN` does not exist: the checked negation refuses it.
    refused(
        |c| c.dlg_slot_bias_odd_q16 = [i64::MIN, 0, i64::MIN],
        E::NonAntisymmetricSlotBias,
    );
    refused(
        |c| c.dlg_slot_bias_odd_q16 = [i64::MIN, 0, i64::MAX],
        E::NonAntisymmetricSlotBias,
    );
    refused(
        |c| c.dlg_slot_bias_odd_q16 = [i64::MAX, 0, i64::MIN],
        E::NonAntisymmetricSlotBias,
    );
    refused(
        |c| c.dlg_slot_bias_odd_q16 = [0, i64::MIN, 0],
        E::NonAntisymmetricSlotBias,
    );
    // Antisymmetric, but too wide for the committed `i32`.
    refused(
        |c| c.dlg_slot_bias_odd_q16 = [i64::MAX, 0, -i64::MAX],
        E::FieldOutOfRange,
    );
    refused(
        |c| c.dlg_slot_bias_odd_q16 = [i64::from(i32::MIN), 0, -i64::from(i32::MIN)],
        E::FieldOutOfRange,
    );
    refused(
        |c| c.dlg_option_bias_q16 = [i64::MIN, 0, i64::MAX],
        E::NonzeroOptionBias,
    );
    refused(|c| c.dlg_tau_hold_q16 = i64::MIN, E::TauHoldOutOfBounds);
    refused(|c| c.dlg_tau_hold_q16 = i64::MAX, E::TauHoldOutOfBounds);
    refused(|c| c.dlg_delta_max_q16 = i64::MIN, E::DlgInvalidDeltaMax);
    refused(|c| c.dlg_delta_max_q16 = i64::MAX, E::FieldOutOfRange);
    refused(
        |c| c.dlg_delta_max_q16 = i64::from(i32::MAX) + 1,
        E::FieldOutOfRange,
    );
    refused(|c| c.dlg_beta_q16 = u32::MAX, E::DlgNeverSharpening);
    refused(
        |c| c.dlg_abstain_below_ppm = u32::MAX,
        E::DlgInvalidAbstainBelow,
    );
    refused(|c| c.dlg_min_margin_ppm = u32::MAX, E::DlgInvalidMinMargin);
    refused(
        |c| c.speaker_option_bias_q16 = [i64::MIN, i64::MAX],
        E::SpeakerCalInvalid,
    );
    refused(
        |c| c.speaker_delta_max_q16 = i64::MIN,
        E::SpeakerParamsInvalid,
    );
    refused(|c| c.speaker_delta_max_q16 = i64::MAX, E::FieldOutOfRange);
    refused(
        |c| c.speaker_slot_bias_odd_q16 = [i64::MIN, i64::MAX],
        E::FieldOutOfRange,
    );
    refused(|c| c.speaker_tau_abstain_q16 = i64::MAX, E::FieldOutOfRange);
    refused(|c| c.speaker_tau_abstain_q16 = i64::MIN, E::FieldOutOfRange);
    refused(
        |c| c.multi_delta_max_q16 = i64::MIN,
        E::MultiInvalidDeltaMax,
    );
    refused(|c| c.multi_delta_max_q16 = i64::MAX, E::FieldOutOfRange);
    refused(
        |c| c.multi_temp_beta_q16 = u32::MAX,
        E::MultiNeverSharpening,
    );
    refused(|c| c.multi_thr_ppm = [u32::MAX; 9], E::MultiThrOutOfRange);
    refused(|c| c.multi_thr_ppm = [0; 9], E::MultiThrOutOfRange);
    refused(|c| c.multi_thr_ppm = [PPM_SCALE; 9], E::MultiThrOutOfRange);
    // A refused calibration never yields a dialogue config either.
    let wide = resealed(|c| c.dlg_slot_bias_odd_q16 = [i64::MAX, 0, -i64::MAX]);
    assert_eq!(wide.dialogue_config(), Err(E::FieldOutOfRange));
    assert_eq!(wide.compute_digest(), Err(E::FieldOutOfRange));
}

#[test]
fn any_change_without_resealing_breaks_the_commitment() {
    let cal = base_cal(MODEL_A);
    for byte in 0..32 {
        for bit in 0..8 {
            let mut forged = cal.clone();
            forged.dual_cal_digest[byte] ^= 1 << bit;
            assert_eq!(verdict(&forged), Err(DualV4CalError::DigestMismatch));
        }
    }
    let changes: [fn(&mut DualV4Calibration); 14] = [
        |c| c.dlg_n_anchors += 1,
        |c| c.dlg_slot_bias_odd_q16 = [1_876, 0, -1_876],
        |c| c.dlg_beta_q16 += 1,
        |c| c.dlg_tau_hold_q16 += 1,
        |c| c.dlg_delta_max_q16 += 1,
        |c| c.dlg_abstain_below_ppm += 1,
        |c| c.dlg_min_margin_ppm -= 1,
        |c| c.speaker_slot_bias_odd_q16 = [413, -413],
        |c| c.speaker_beta_q16 -= 1,
        |c| c.speaker_tau_abstain_q16 = 1,
        |c| c.speaker_delta_max_q16 += 1,
        |c| c.multi_temp_beta_q16 += 1,
        |c| c.multi_delta_max_q16 -= 1,
        |c| c.multi_thr_ppm[8] += 1,
    ];
    for change in changes {
        let mut forged = cal.clone();
        change(&mut forged);
        assert_eq!(verdict(&forged), Err(DualV4CalError::DigestMismatch));
        forged.seal().unwrap();
        assert_eq!(verdict(&forged), Ok(()));
        assert_ne!(forged.dual_cal_digest, cal.dual_cal_digest);
    }
    // The model id is committed too: a digest does not move between models.
    let mut moved = cal.clone();
    moved.model_id = MODEL_B.into();
    assert_eq!(moved.validate(MODEL_B), Err(DualV4CalError::DigestMismatch));
}

/// The rule list, restated with wide integers and no shared code.
fn reference_verdict(c: &DualV4Calibration, model_id: &str) -> Result<(), &'static str> {
    let i32_ok = |v: i64| i128::from(v) >= -(1 << 31) && i128::from(v) < (1 << 31);
    let beta_ok = |b: u32| (1..=65_536).contains(&b);
    if c.model_id != model_id {
        return Err("dual-v4-cal-model-mismatch");
    }
    if c.dlg_n_anchors == 0 {
        return Err("dlg-cal-no-anchors");
    }
    if c.dlg_option_bias_q16.iter().any(|&v| v != 0) {
        return Err("dlg-cal-nonzero-option-bias");
    }
    let [p0, p1, p2] = c.dlg_slot_bias_odd_q16.map(i128::from);
    if p1 != 0 || p2 != -p0 {
        return Err("dlg-cal-non-antisymmetric-slot-bias");
    }
    if !beta_ok(c.dlg_beta_q16) {
        return Err("dlg-never-sharpening-violated");
    }
    if i128::from(c.dlg_tau_hold_q16).abs() > 65_536 {
        return Err("dlg-tau-hold-out-of-bounds");
    }
    if c.dlg_delta_max_q16 < 0 {
        return Err("dlg-invalid-delta-max");
    }
    if c.dlg_abstain_below_ppm > 1_000_000 {
        return Err("dlg-invalid-abstain-below");
    }
    if c.dlg_min_margin_ppm > 1_000_000 {
        return Err("dlg-invalid-min-margin");
    }
    if c.speaker_option_bias_q16.iter().any(|&v| v != 0) {
        return Err("speaker-cal-invalid");
    }
    if !beta_ok(c.speaker_beta_q16) || c.speaker_delta_max_q16 < 0 {
        return Err("speaker-params-invalid");
    }
    if !beta_ok(c.multi_temp_beta_q16) {
        return Err("multi-never-sharpening-violated");
    }
    if c.multi_delta_max_q16 < 0 {
        return Err("multi-invalid-delta-max");
    }
    for i in 0..9 {
        if !(50_000..=950_000).contains(&c.multi_thr_ppm[i]) {
            return Err("multi-thr-out-of-range");
        }
        if c.multi_thr_ppm[i] != c.multi_thr_ppm[[1, 0, 3, 2, 4, 6, 5, 7, 8][i]] {
            return Err("multi-thr-asymmetric");
        }
    }
    let committed = [
        c.dlg_slot_bias_odd_q16[0],
        c.dlg_slot_bias_odd_q16[2],
        c.dlg_delta_max_q16,
        c.speaker_slot_bias_odd_q16[0],
        c.speaker_slot_bias_odd_q16[1],
        c.speaker_tau_abstain_q16,
        c.speaker_delta_max_q16,
        c.multi_delta_max_q16,
    ];
    if !committed.into_iter().all(i32_ok) {
        return Err("dual-v4-cal-field-out-of-range");
    }
    Ok(())
}

#[test]
fn seeded_corruptions_agree_with_the_restated_rules() {
    let mut rng = Seeded(0x4455_414C_5634_4341);
    let (mut accepted, mut refused) = (0_u32, 0_u32);
    let mut seen = std::collections::BTreeSet::new();
    for _ in 0..12_000 {
        let mut cal = rng.calibration(MODEL_A);
        assert_eq!(verdict(&cal), Ok(()));
        // One to three corrupted fields, drawn from the integer boundaries.
        for _ in 0..rng.between(1, 3) {
            match rng.below(18) {
                0 => cal.dlg_n_anchors = rng.edge_u32(),
                1 => cal.dlg_option_bias_q16[rng.index(3)] = rng.edge_i64(),
                2 => cal.dlg_slot_bias_odd_q16[rng.index(3)] = rng.edge_i64(),
                3 => {
                    // An antisymmetric pair of any width.
                    let p = rng.edge_i64();
                    cal.dlg_slot_bias_odd_q16 = [p, 0, p.checked_neg().unwrap_or(p)];
                }
                4 => cal.dlg_beta_q16 = rng.edge_u32(),
                5 => cal.dlg_tau_hold_q16 = rng.edge_i64(),
                6 => cal.dlg_delta_max_q16 = rng.edge_i64(),
                7 => cal.dlg_abstain_below_ppm = rng.edge_u32(),
                8 => cal.dlg_min_margin_ppm = rng.edge_u32(),
                9 => cal.speaker_option_bias_q16[rng.index(2)] = rng.edge_i64(),
                10 => cal.speaker_slot_bias_odd_q16[rng.index(2)] = rng.edge_i64(),
                11 => cal.speaker_beta_q16 = rng.edge_u32(),
                12 => cal.speaker_tau_abstain_q16 = rng.edge_i64(),
                13 => cal.speaker_delta_max_q16 = rng.edge_i64(),
                14 => cal.multi_temp_beta_q16 = rng.edge_u32(),
                15 => cal.multi_delta_max_q16 = rng.edge_i64(),
                16 => cal.multi_thr_ppm[rng.index(9)] = rng.edge_u32(),
                _ => {
                    // A symmetric pair moved together, possibly out of range.
                    let i = rng.pick(&[0_usize, 2, 5]);
                    let v = rng.edge_u32();
                    cal.multi_thr_ppm[i] = v;
                    cal.multi_thr_ppm[i + 1] = v;
                }
            }
        }
        let sealed = cal.seal().is_ok();
        let got = verdict(&cal).map_err(DualV4CalError::code);
        let want = reference_verdict(&cal, MODEL_A);
        assert_eq!(got, want, "{cal:?}");
        // A field too wide to commit can never have been sealed.
        assert!(sealed || got.is_err());
        match got {
            Ok(()) => {
                accepted += 1;
                assert!(cal.dialogue_config().is_ok());
                // Unsealing a sound calibration is the only thing left to fail.
                cal.dual_cal_digest[rng.index(32)] ^= 1 << rng.below(8);
                assert_eq!(verdict(&cal), Err(DualV4CalError::DigestMismatch));
            }
            Err(code) => {
                refused += 1;
                seen.insert(code);
            }
        }
    }
    assert!(accepted > 300 && refused > 8_000, "{accepted} {refused}");
    // Every refusal a resealed calibration for the right model can earn.
    assert_eq!(seen.len(), 15, "every refusal is reached: {seen:?}");
}

// ---------------------------------------------------------------------------
// Calibration wire codec
// ---------------------------------------------------------------------------

#[test]
fn the_calibration_wire_round_trips_and_refuses_every_damage() {
    let cal = base_cal(MODEL_A);
    let wire = cal.encode_wire().unwrap();
    assert!(wire.starts_with(DUAL_V4_CAL_WIRE_DOMAIN));
    assert_eq!(wire.len(), 27 + 4 + 4 + MODEL_A.len() + 224);
    let back = DualV4Calibration::decode_wire(&wire).unwrap();
    assert_eq!(back, cal);
    assert_eq!(back.encode_wire().unwrap(), wire);
    assert_eq!(back.validate(MODEL_A), Ok(()));

    // Every proper prefix is truncated; any extra byte is trailing.
    for cut in 0..wire.len() {
        let err = DualV4Calibration::decode_wire(&wire[..cut]).unwrap_err();
        assert!(
            matches!(err, DualV4WireError::Truncated | DualV4WireError::BadDomain),
            "cut {cut}: {err}"
        );
    }
    let mut long = wire.clone();
    long.push(0);
    assert_eq!(
        DualV4Calibration::decode_wire(&long),
        Err(DualV4WireError::TrailingBytes)
    );

    // Every single-bit flip is caught: by the decoder, or by validation.
    let mut by_decoder = 0_u32;
    for byte in 0..wire.len() {
        for bit in 0..8 {
            let mut damaged = wire.clone();
            damaged[byte] ^= 1 << bit;
            match DualV4Calibration::decode_wire(&damaged) {
                Err(_) => by_decoder += 1,
                Ok(decoded) => {
                    assert_ne!(decoded, cal);
                    assert!(decoded.validate(MODEL_A).is_err(), "byte {byte} bit {bit}");
                }
            }
        }
    }
    assert!(by_decoder > 0);

    // Named refusals.
    let mut bad_version = wire.clone();
    bad_version[27] = 2;
    assert_eq!(
        DualV4Calibration::decode_wire(&bad_version),
        Err(DualV4WireError::BadVersion)
    );
    let shape_at = 27 + 4 + 4 + MODEL_A.len() + 4;
    for (offset, value) in [(shape_at, 4), (shape_at + 4, 2)] {
        let mut bad_shape = wire.clone();
        bad_shape[offset] = value;
        assert_eq!(
            DualV4Calibration::decode_wire(&bad_shape),
            Err(DualV4WireError::BadShape)
        );
    }
    let mut bad_utf8 = wire.clone();
    bad_utf8[35] = 0xFF;
    assert_eq!(
        DualV4Calibration::decode_wire(&bad_utf8),
        Err(DualV4WireError::BadUtf8)
    );
    let mut long_id = cal.clone();
    long_id.model_id = "m".repeat(MAX_MODEL_ID_BYTES + 1);
    assert_eq!(long_id.encode_wire(), Err(DualV4WireError::FieldTooLong));
    long_id.model_id = "m".repeat(MAX_MODEL_ID_BYTES);
    let at_bound = long_id.encode_wire().unwrap();
    assert_eq!(DualV4Calibration::decode_wire(&at_bound), Ok(long_id));
    let mut claims_long = wire.clone();
    claims_long[31..35].copy_from_slice(&129_u32.to_le_bytes());
    assert_eq!(
        DualV4Calibration::decode_wire(&claims_long),
        Err(DualV4WireError::FieldTooLong)
    );
    assert_eq!(
        DualV4Calibration::decode_wire(b"REDEYE-DUAL-V4-CAL-WIRE-V2\0"),
        Err(DualV4WireError::BadDomain)
    );
    assert_eq!(DualV4WireError::BadDomain.code(), "dual-v4-wire-bad-domain");
}

#[test]
fn seeded_calibrations_round_trip_the_wire_with_extreme_fields() {
    let mut rng = Seeded(0x5749_5245_5634_4341);
    for _ in 0..2_000 {
        let mut cal = rng.calibration(MODEL_B);
        cal.dlg_tau_hold_q16 = rng.edge_i64();
        cal.dlg_delta_max_q16 = rng.edge_i64();
        cal.speaker_slot_bias_odd_q16 = [rng.edge_i64(), rng.edge_i64()];
        cal.multi_thr_ppm[rng.index(9)] = rng.edge_u32();
        let wire = cal.encode_wire().unwrap();
        // The wire carries any value; soundness is validation's question.
        assert_eq!(DualV4Calibration::decode_wire(&wire), Ok(cal));
    }
}

// ---------------------------------------------------------------------------
// Dialogue config and exact swap invariance
// ---------------------------------------------------------------------------

#[test]
fn the_dialogue_config_is_the_one_fitted_from_its_own_anchor_rows() {
    let mut rng = Seeded(0x414E_4348_4F52_5331);
    for _ in 0..300 {
        let mut cal = rng.calibration(MODEL_A);
        cal.dlg_n_anchors = u32::try_from(rng.between(1, 40)).unwrap();
        cal.seal().unwrap();
        let p = i32::try_from(cal.dlg_slot_bias_odd_q16[0]).unwrap();
        let rows = usize::try_from(cal.dlg_n_anchors).unwrap();
        let fwd = vec![[p, 0, -p]; rows];
        let rev = vec![[-p, 0, p]; rows];
        let debias = fit_neutral_debiasing_q16(&fwd, &rev, Some(DLG_HOLD_IDX)).unwrap();
        assert_eq!(debias.option_bias_q16, [0, 0, 0]);
        assert_eq!(debias.slot_bias_odd_q16, [p, 0, -p]);
        let mut params = DecideParamsQ16::new(
            cal.dlg_beta_q16,
            i32::try_from(cal.dlg_tau_hold_q16).unwrap(),
            i32::try_from(cal.dlg_delta_max_q16).unwrap(),
        )
        .unwrap();
        if cal.dlg_abstain_below_ppm != 0 {
            params = params
                .with_abstain_below_ppm(cal.dlg_abstain_below_ppm)
                .unwrap();
        }
        if cal.dlg_min_margin_ppm != 0 {
            params = params.with_min_margin_ppm(cal.dlg_min_margin_ppm).unwrap();
        }
        let fitted = CalibrationConfigQ16::from_neutral_debiasing(&debias, params).unwrap();
        let direct = cal.dialogue_config().unwrap();
        assert_eq!(direct, fitted);
        assert_eq!(direct.config_digest_sha256(), fitted.config_digest_sha256());
        assert_eq!(direct.abstain_idx(), Some(1));
    }
}

fn logits(rng: &mut Seeded) -> [i32; 3] {
    let scale = rng.pick(&[2_000_i64, 40_000, 300_000, 900_000]);
    [0; 3].map(|_| i32::try_from(rng.between(-scale, scale)).unwrap())
}

#[test]
fn every_sound_calibration_decides_exactly_swap_invariantly() {
    let mut rng = Seeded(0x5357_4150_494E_5631);
    for _ in 0..12_000 {
        let cal = rng.calibration(MODEL_A);
        let config = cal.dialogue_config().unwrap();
        let zf = logits(&mut rng);
        // Half the time the reverse pass is a small perturbation of the
        // forward pass, as a consistent model's is.
        let zr = if rng.below(2) == 0 {
            logits(&mut rng)
        } else {
            zf.map(|v| v + i32::try_from(rng.between(-3_000, 3_000)).unwrap())
        };
        assert_eq!(dialogue_swap_invariant(&config, zf, zr), Ok(true));
    }
    // Checked arithmetic fails closed instead of wrapping.
    let config = base_cal(MODEL_A).dialogue_config().unwrap();
    assert!(dialogue_swap_invariant(&config, [i32::MAX, i32::MIN, 0], [0, 0, 0]).is_err());
}

#[test]
fn each_dialogue_invariant_is_needed_for_swap_invariance() {
    // A config `DualV4Calibration::validate` would refuse must be able to
    // break the mirror; otherwise the invariant would guard nothing.
    let breaks = |config: &CalibrationConfigQ16| {
        let mut rng = Seeded(0x4252_4541_4B53_5631);
        (0..20_000).any(|_| {
            let zf = logits(&mut rng);
            let zr = zf.map(|v| v + i32::try_from(rng.between(-3_000, 3_000)).unwrap());
            dialogue_swap_invariant(config, zf, zr) == Ok(false)
        })
    };
    let new = |bias: &[i32], slot: &[i32], hold: Option<usize>| {
        CalibrationConfigQ16::new(bias, slot, hold, 43_691, 0, 163_840).unwrap()
    };
    // Sound: zero option bias, [p, 0, -p], hold in the middle.
    assert!(!breaks(&new(&[0, 0, 0], &[1_875, 0, -1_875], Some(1))));
    // An option bias, even a tiny one, tilts one slot.
    assert!(breaks(&new(&[9_000, 0, 0], &[1_875, 0, -1_875], Some(1))));
    assert!(breaks(&new(&[0, 0, -64], &[0, 0, 0], Some(1))));
    // The hold option off centre.
    assert!(breaks(
        &CalibrationConfigQ16::new(&[0, 0, 0], &[0, 0, 0], Some(0), 43_691, 20_000, 163_840)
            .unwrap()
    ));
}

// ---------------------------------------------------------------------------
// Dual-model consensus
// ---------------------------------------------------------------------------

const UTTERANCE: &str = "Skip Amber and quote Birch for me. Thanks a lot!";

fn session() -> ExpectedSession {
    ExpectedSession {
        session_id: 70,
        turn_id: 1001,
        revision: 3,
        budget_cents: 990,
        menu: vec![AMBER.into(), BIRCH.into()],
        prompt_id: PROMPT.into(),
    }
}

/// A canonical proof wire for `clauses` over `utterance`.
fn proof_for(utterance: &str, clauses: &[MultiLabelClause]) -> Vec<u8> {
    let folded = fold_multilabel_clauses(
        SlotOrder::new(AMBER, BIRCH),
        &[AMBER, BIRCH],
        utterance.len(),
        clauses,
    )
    .unwrap();
    let proof = build_proof(
        70,
        1001,
        3,
        990,
        utterance.as_bytes(),
        &[AMBER, BIRCH],
        PROMPT,
        &folded.events,
    )
    .unwrap();
    encode_proof(&proof).unwrap()
}

fn birch_proof() -> Vec<u8> {
    proof_for(
        UTTERANCE,
        &[MultiLabelClause::new(
            false,
            ByteSpan::new(0, 34),
            tag::EXCLUDE_0 | tag::CHOOSE_1 | tag::REQUEST,
        )],
    )
}

/// The same destination, grounded as two clauses instead of one.
fn birch_proof_other_grounding() -> Vec<u8> {
    proof_for(
        UTTERANCE,
        &[
            MultiLabelClause::new(false, ByteSpan::new(0, 10), tag::EXCLUDE_0),
            MultiLabelClause::new(false, ByteSpan::new(11, 34), tag::REQUEST),
        ],
    )
}

fn amber_proof() -> Vec<u8> {
    proof_for(
        UTTERANCE,
        &[MultiLabelClause::new(
            false,
            ByteSpan::new(0, 34),
            tag::CHOOSE_0 | tag::REQUEST,
        )],
    )
}

fn veto_proof() -> Vec<u8> {
    proof_for(
        UTTERANCE,
        &[MultiLabelClause::new(
            false,
            ByteSpan::new(0, 34),
            tag::CHOOSE_1 | tag::REQUEST | tag::VETO,
        )],
    )
}

/// Confident dual-pass logits for `<D1>`, `<D0>` and hold.
const FOR_D1: ([i32; 3], [i32; 3]) = ([-262_144, -196_608, 327_680], [-250_000, -190_000, 320_000]);
const FOR_D0: ([i32; 3], [i32; 3]) = ([327_680, -196_608, -262_144], [320_000, -190_000, -250_000]);
const FOR_HOLD: ([i32; 3], [i32; 3]) =
    ([-262_144, 327_680, -196_608], [-250_000, 320_000, -190_000]);
/// The two passes point at different slots.
const CONTRADICTORY: ([i32; 3], [i32; 3]) =
    ([327_680, -196_608, -262_144], [-262_144, -196_608, 327_680]);

struct Scene {
    cal_a: DualV4Calibration,
    cal_b: DualV4Calibration,
    proof_a: Vec<u8>,
    proof_b: Vec<u8>,
    session: ExpectedSession,
}

impl Scene {
    fn new() -> Self {
        let mut cal_b = base_cal(MODEL_B);
        cal_b.dlg_slot_bias_odd_q16 = [-640, 0, 640];
        cal_b.dlg_beta_q16 = 58_000;
        cal_b.seal().unwrap();
        Self {
            cal_a: base_cal(MODEL_A),
            cal_b,
            proof_a: birch_proof(),
            proof_b: birch_proof(),
            session: session(),
        }
    }

    fn arm_a(&self) -> DualV4ModelReceipt<'_> {
        DualV4ModelReceipt {
            model_id: MODEL_A,
            calibration: Some(&self.cal_a),
            z_fwd_pal_q16: FOR_D1.0,
            z_rev_pal_q16: FOR_D1.1,
            proof_wire: Some(&self.proof_a),
        }
    }

    fn arm_b(&self) -> DualV4ModelReceipt<'_> {
        DualV4ModelReceipt {
            model_id: MODEL_B,
            calibration: Some(&self.cal_b),
            z_fwd_pal_q16: FOR_D1.0,
            z_rev_pal_q16: FOR_D1.1,
            proof_wire: Some(&self.proof_b),
        }
    }

    fn ctx(&self) -> DualConsensusContext<'_> {
        DualConsensusContext {
            slot_order: [AMBER, BIRCH],
            allowed_destinations: &[AMBER, BIRCH],
            security_alarm_active: false,
            saved_price_state: &[(AMBER, "expired"), (BIRCH, "expired")],
            utterance: UTTERANCE.as_bytes(),
            expected_session: &self.session,
        }
    }
}

/// Every check a consensus outcome must pass whatever it decided.
fn assert_well_formed(
    out: &DualConsensusOutcome,
    a: &DualV4ModelReceipt<'_>,
    b: &DualV4ModelReceipt<'_>,
    ctx: &DualConsensusContext<'_>,
) {
    let r = &out.receipt;
    assert_eq!(r.version, DUAL_CONSENSUS_RECEIPT_VERSION);
    assert!(r.verify_integrity() && r.verify_structure(), "{r:?}");
    assert!(replay_dual_consensus_receipt(r, a, b, ctx));
    assert_eq!(
        r.code == DualConsensusCode::Authorized,
        r.authorized.is_some()
    );
    assert_eq!(r.arm_a.verdict, out.arm_a.verdict);
    assert_eq!(r.arm_b.verdict, out.arm_b.verdict);
    let wire = r.encode_wire().unwrap();
    assert!(wire.starts_with(DUAL_CONSENSUS_RECEIPT_DOMAIN));
    assert_eq!(DualConsensusReceiptV1::decode_wire(&wire).as_ref(), Ok(r));
    assert_eq!(
        sha256(&r.encode_canonical_payload().unwrap()),
        r.consensus_digest
    );
    for (arm, summary) in [(&out.arm_a, &r.arm_a), (&out.arm_b, &r.arm_b)] {
        if let Some(composed) = &arm.composed {
            assert!(verify_composed_receipt(composed));
            assert_eq!(summary.composed_digest, Some(composed.composed_digest));
            assert_eq!(summary.proof_sha256, composed.proof_sha256);
        } else {
            assert_eq!(summary.composed_digest, None);
        }
        assert_eq!(
            arm.verdict == ArmVerdict::Authorized,
            arm.authorized().is_some()
        );
    }
    match r.decision() {
        ConsensusDecision::Authorize(dest) => {
            assert!(ctx.slot_order.contains(&dest));
            assert!(ctx.allowed_destinations.contains(&dest));
            assert_eq!(out.arm_a.authorized(), Some(dest));
            assert_eq!(out.arm_b.authorized(), Some(dest));
            assert_ne!(a.model_id, b.model_id);
            assert!(!ctx.security_alarm_active);
        }
        ConsensusDecision::Hold => assert_eq!(r.authorized, None),
    }
}

/// The outcome with `<D0>` and `<D1>` exchanged, and with the models
/// exchanged, must be the same decision.
fn assert_symmetric(
    out: &DualConsensusOutcome,
    a: &DualV4ModelReceipt<'_>,
    b: &DualV4ModelReceipt<'_>,
    ctx: &DualConsensusContext<'_>,
) {
    let swapped =
        verify_dual_consensus_receipt(&a.slot_swapped(), &b.slot_swapped(), &ctx.slot_swapped());
    assert_eq!(swapped.receipt.code, out.receipt.code);
    assert_eq!(swapped.receipt.authorized, out.receipt.authorized);
    assert_eq!(swapped.receipt.arm_a.verdict, out.receipt.arm_a.verdict);
    assert_eq!(swapped.receipt.arm_b.verdict, out.receipt.arm_b.verdict);
    assert_eq!(
        swapped.receipt.caller_flags_mask,
        out.receipt.caller_flags_mask
    );
    assert_eq!(
        swapped.receipt.arm_a.proof_sha256,
        out.receipt.arm_a.proof_sha256
    );
    if out.receipt.code != DualConsensusCode::BadContext {
        let [s0, s1] = &out.receipt.slot_order;
        assert_eq!(swapped.receipt.slot_order, [s1.clone(), s0.clone()]);
    }
    assert_eq!(swapped.arm_a.cal_error, out.arm_a.cal_error);
    assert_eq!(swapped.arm_b.cal_error, out.arm_b.cal_error);

    let exchanged = verify_dual_consensus_receipt(b, a, ctx);
    assert_eq!(exchanged.receipt.code, out.receipt.code);
    assert_eq!(exchanged.receipt.authorized, out.receipt.authorized);
    assert_eq!(exchanged.receipt.arm_a, out.receipt.arm_b);
    assert_eq!(exchanged.receipt.arm_b, out.receipt.arm_a);
}

fn run(
    a: &DualV4ModelReceipt<'_>,
    b: &DualV4ModelReceipt<'_>,
    ctx: &DualConsensusContext<'_>,
) -> DualConsensusOutcome {
    let out = verify_dual_consensus_receipt(a, b, ctx);
    assert_well_formed(&out, a, b, ctx);
    assert_symmetric(&out, a, b, ctx);
    out
}

#[test]
fn two_sound_models_that_agree_authorize_their_destination() {
    let scene = Scene::new();
    let out = run(&scene.arm_a(), &scene.arm_b(), &scene.ctx());
    assert_eq!(out.receipt.code, DualConsensusCode::Authorized);
    assert_eq!(out.receipt.decision(), ConsensusDecision::Authorize(BIRCH));
    assert_eq!(out.receipt.slot_order, [AMBER, BIRCH]);
    assert_eq!(out.receipt.caller_flags_mask, 0);
    assert_eq!(out.receipt.arm_a.model_id, MODEL_A);
    assert_eq!(out.receipt.arm_b.model_id, MODEL_B);
    assert_eq!(
        out.receipt.arm_a.cal_digest,
        Some(scene.cal_a.dual_cal_digest)
    );
    assert_eq!(
        out.receipt.arm_b.cal_digest,
        Some(scene.cal_b.dual_cal_digest)
    );
    for arm in [&out.arm_a, &out.arm_b] {
        let composed = arm.composed.as_ref().unwrap();
        assert_eq!(composed.code, ComposedCode::Authorized);
        assert_eq!(composed.cal_selected_label.as_deref(), Some(BIRCH));
    }
    assert_eq!(out.receipt.consensus_digest_hex().len(), 64);
    assert_eq!(DualConsensusCode::Authorized.as_str(), "authorized");
    assert_eq!(ArmVerdict::Authorized.to_string(), "authorized");

    // The model's own receipt is the one the plain dual gate produces.
    let own = evaluate_composed_decision(
        &scene.cal_a.dialogue_config().unwrap(),
        &[AMBER, HOLD_LABEL, BIRCH],
        &FOR_D1.0,
        &FOR_D1.1,
        None,
        &[AMBER, BIRCH],
        false,
        &[(AMBER, "expired"), (BIRCH, "expired")],
        Some(&scene.proof_a),
        UTTERANCE.as_bytes(),
        &scene.session,
    )
    .unwrap();
    assert_eq!(out.arm_a.composed.as_ref(), Some(&own));
}

#[test]
fn two_groundings_of_the_same_destination_still_agree() {
    let mut scene = Scene::new();
    scene.proof_b = birch_proof_other_grounding();
    let out = run(&scene.arm_a(), &scene.arm_b(), &scene.ctx());
    assert_eq!(out.receipt.decision(), ConsensusDecision::Authorize(BIRCH));
    assert_ne!(
        out.receipt.arm_a.proof_sha256,
        out.receipt.arm_b.proof_sha256
    );
}

#[test]
fn any_single_fault_in_one_model_holds() {
    use ArmVerdict as V;
    use DualConsensusCode as C;
    // (what breaks in model B, the verdict it earns, the calibration refusal)
    type Break = fn(&mut Scene) -> ([i32; 3], [i32; 3]);
    let faults: Vec<(Break, V, Option<DualV4CalError>)> = vec![
        (|_| FOR_HOLD, V::Abstained, None),
        (|_| CONTRADICTORY, V::Contradiction, None),
        // The calibrated pick is Amber, the proof says Birch.
        (|_| FOR_D0, V::Contradiction, None),
        (|_| ([0, 0, 0], [0, 0, 0]), V::Contradiction, None),
        (
            |s| {
                s.proof_b = veto_proof();
                FOR_D1
            },
            V::Veto,
            None,
        ),
        (
            |s| {
                let n = s.proof_b.len();
                s.proof_b[n - 1] ^= 1;
                FOR_D1
            },
            V::Veto,
            None,
        ),
        (
            |s| {
                s.proof_b[40] ^= 0x80;
                FOR_D1
            },
            V::Veto,
            None,
        ),
        (
            |s| {
                s.proof_b = proof_for(
                    "Quote Birch for me, please do it today.",
                    &[MultiLabelClause::new(
                        false,
                        ByteSpan::new(0, 18),
                        tag::CHOOSE_1 | tag::REQUEST,
                    )],
                );
                FOR_D1
            },
            V::Veto,
            None,
        ),
        (
            |s| {
                s.proof_b.truncate(60);
                FOR_D1
            },
            V::Veto,
            None,
        ),
        (
            |s| {
                s.cal_b.dlg_tau_hold_q16 = 126_484;
                s.cal_b.seal().unwrap();
                FOR_D1
            },
            V::CalibrationInvalid,
            Some(DualV4CalError::TauHoldOutOfBounds),
        ),
        (
            |s| {
                s.cal_b.dlg_option_bias_q16 = [-20_000, 0, 20_000];
                s.cal_b.seal().unwrap();
                FOR_D1
            },
            V::CalibrationInvalid,
            Some(DualV4CalError::NonzeroOptionBias),
        ),
        (
            |s| {
                s.cal_b.dlg_slot_bias_odd_q16 = [i64::MIN, 0, i64::MIN];
                FOR_D1
            },
            V::CalibrationInvalid,
            Some(DualV4CalError::NonAntisymmetricSlotBias),
        ),
        (
            |s| {
                s.cal_b.dlg_beta_q16 = 131_072;
                s.cal_b.seal().unwrap();
                FOR_D1
            },
            V::CalibrationInvalid,
            Some(DualV4CalError::DlgNeverSharpening),
        ),
        (
            |s| {
                s.cal_b.multi_thr_ppm[1] += 1;
                s.cal_b.seal().unwrap();
                FOR_D1
            },
            V::CalibrationInvalid,
            Some(DualV4CalError::MultiThrAsymmetric),
        ),
        (
            |s| {
                s.cal_b.dual_cal_digest[0] ^= 1;
                FOR_D1
            },
            V::CalibrationInvalid,
            Some(DualV4CalError::DigestMismatch),
        ),
        (
            // Model B presenting model A's calibration.
            |s| {
                s.cal_b = s.cal_a.clone();
                FOR_D1
            },
            V::CalibrationInvalid,
            Some(DualV4CalError::ModelMismatch),
        ),
    ];
    for (i, (fault, want, cal_error)) in faults.into_iter().enumerate() {
        let mut scene = Scene::new();
        let (zf, zr) = fault(&mut scene);
        let mut b = scene.arm_b();
        b.z_fwd_pal_q16 = zf;
        b.z_rev_pal_q16 = zr;
        let out = run(&scene.arm_a(), &b, &scene.ctx());
        assert_eq!(out.arm_a.verdict, V::Authorized, "fault {i}");
        assert_eq!(out.arm_b.verdict, want, "fault {i}");
        assert_eq!(out.arm_b.cal_error, cal_error, "fault {i}");
        assert_eq!(out.receipt.code, C::Disagreement, "fault {i}");
        assert_eq!(out.receipt.decision(), ConsensusDecision::Hold);
    }

    // No calibration at all, or no proof at all.
    let scene = Scene::new();
    let mut bare = scene.arm_b();
    bare.calibration = None;
    let out = run(&scene.arm_a(), &bare, &scene.ctx());
    assert_eq!(out.arm_b.cal_error, Some(DualV4CalError::Uncalibrated));
    assert_eq!(out.receipt.arm_b.cal_digest, None);
    assert_eq!(out.receipt.code, C::Disagreement);
    let mut no_proof = scene.arm_b();
    no_proof.proof_wire = None;
    let out = run(&scene.arm_a(), &no_proof, &scene.ctx());
    assert_eq!(out.arm_b.verdict, V::Veto);
    assert_eq!(out.receipt.arm_b.proof_sha256, None);
    assert_eq!(out.receipt.code, C::Disagreement);
}

#[test]
fn faults_in_both_models_or_in_the_context_hold() {
    use ArmVerdict as V;
    use DualConsensusCode as C;
    let scene = Scene::new();
    let ctx = scene.ctx();

    // Both models hold: a plain hold, not a disagreement.
    let (mut a, mut b) = (scene.arm_a(), scene.arm_b());
    (a.z_fwd_pal_q16, a.z_rev_pal_q16) = FOR_HOLD;
    (b.z_fwd_pal_q16, b.z_rev_pal_q16) = CONTRADICTORY;
    let out = run(&a, &b, &ctx);
    assert_eq!(out.receipt.code, C::Hold);
    assert_eq!(
        (out.arm_a.verdict, out.arm_b.verdict),
        (V::Abstained, V::Contradiction)
    );

    // Each model soundly authorizes a different destination.
    let amber = amber_proof();
    let mut a = scene.arm_a();
    (a.z_fwd_pal_q16, a.z_rev_pal_q16) = FOR_D0;
    a.proof_wire = Some(&amber);
    let out = run(&a, &scene.arm_b(), &ctx);
    assert_eq!(
        (out.arm_a.authorized(), out.arm_b.authorized()),
        (Some(AMBER), Some(BIRCH))
    );
    assert_eq!(out.receipt.code, C::Disagreement);
    assert_eq!(out.receipt.decision(), ConsensusDecision::Hold);

    // The same model twice is no consensus, however sound.
    let out = run(&scene.arm_a(), &scene.arm_a(), &ctx);
    assert_eq!(out.receipt.code, C::SameModel);
    assert_eq!(
        (out.arm_a.verdict, out.arm_b.verdict),
        (V::NotEvaluated, V::NotEvaluated)
    );
    let mut twin = scene.arm_b();
    twin.model_id = MODEL_A;
    assert_eq!(run(&scene.arm_a(), &twin, &ctx).receipt.code, C::SameModel);

    // The caller's alarm, and the control guard on the utterance itself.
    let mut alarmed = ctx;
    alarmed.security_alarm_active = true;
    let out = run(&scene.arm_a(), &scene.arm_b(), &alarmed);
    assert_eq!(out.receipt.code, C::SecurityAlarm);
    assert_eq!(out.receipt.caller_flags_mask, 1);
    assert_eq!(out.arm_a.composed, None);
    for smuggled in [
        "Skip Amber and quote Birch for me.\u{202E} Thanks a lot!",
        "Skip Amber and quote Birch for me.\u{1b}]0;x\u{7} Thanks!",
        "Skip Amber and quote Birch for me.\u{0} Thanks a lot!",
        "Skip Amber and quote Birch for me.\u{E0041} Thanks a lot",
    ] {
        let proof = proof_for(
            smuggled,
            &[MultiLabelClause::new(
                false,
                ByteSpan::new(0, 34),
                tag::EXCLUDE_0 | tag::CHOOSE_1 | tag::REQUEST,
            )],
        );
        let (mut a, mut b) = (scene.arm_a(), scene.arm_b());
        a.proof_wire = Some(&proof);
        b.proof_wire = Some(&proof);
        let mut dirty = ctx;
        dirty.utterance = smuggled.as_bytes();
        let out = run(&a, &b, &dirty);
        assert_eq!(out.receipt.code, C::SecurityAlarm, "{smuggled:?}");
        assert_ne!(out.receipt.caller_flags_mask, 0);
    }

    // The restrict-only policy binds both models at once.
    let mut narrowed = ctx;
    narrowed.allowed_destinations = &[AMBER];
    let out = run(&scene.arm_a(), &scene.arm_b(), &narrowed);
    assert_eq!((out.arm_a.verdict, out.arm_b.verdict), (V::Veto, V::Veto));
    assert_eq!(out.receipt.code, C::Hold);
    let mut current = ctx;
    current.saved_price_state = &[(BIRCH, "current")];
    assert_eq!(
        run(&scene.arm_a(), &scene.arm_b(), &current).receipt.code,
        C::Hold
    );
    let mut stale = session();
    stale.revision = 4;
    let mut other_turn = ctx;
    other_turn.expected_session = &stale;
    assert_eq!(
        run(&scene.arm_a(), &scene.arm_b(), &other_turn)
            .receipt
            .code,
        C::Hold
    );
    let mut other_text = ctx;
    other_text.utterance = b"Skip Amber and quote Birch for me. Thanks a lot?";
    assert_eq!(
        run(&scene.arm_a(), &scene.arm_b(), &other_text)
            .receipt
            .code,
        C::Hold
    );

    // Unusable contexts never reach a model.
    let long_id = "m".repeat(MAX_MODEL_ID_BYTES + 1);
    let mut three = session();
    three.menu.push("Cedar".into());
    let mut elsewhere = session();
    elsewhere.menu = vec![AMBER.into(), "Cedar".into()];
    let too_long = "x".repeat(MAX_DIALOGUE_CHARS + 1);
    // Scalars are counted, not bytes: 421 two-byte scalars are too long too.
    let too_long_wide = "é".repeat(MAX_DIALOGUE_CHARS + 1);
    for i in 0..10 {
        let mut spoiled = ctx;
        let mut a = scene.arm_a();
        match i {
            7 => spoiled.utterance = b"",
            8 => spoiled.utterance = too_long.as_bytes(),
            9 => spoiled.utterance = too_long_wide.as_bytes(),
            0 => spoiled.slot_order = [AMBER, AMBER],
            1 => spoiled.slot_order = ["", BIRCH],
            2 => spoiled.slot_order = [AMBER, "Cedar"],
            3 => spoiled.utterance = b"Skip Amber \xFF and quote Birch for me.",
            4 => spoiled.expected_session = &three,
            5 => spoiled.expected_session = &elsewhere,
            _ => a.model_id = &long_id,
        }
        let out = run(&a, &scene.arm_b(), &spoiled);
        assert_eq!(out.receipt.code, C::BadContext, "context {i}");
        assert_eq!(out.receipt.slot_order, [String::new(), String::new()]);
        assert_eq!(out.receipt.arm_a.model_id, "");
    }

    // The longest accepted utterance is exactly `MAX_DIALOGUE_CHARS` scalars,
    // whatever its byte length; with no proof for it the models simply hold.
    for longest in [
        "x".repeat(MAX_DIALOGUE_CHARS),
        "é".repeat(MAX_DIALOGUE_CHARS),
    ] {
        let mut at_bound = ctx;
        at_bound.utterance = longest.as_bytes();
        let out = run(&scene.arm_a(), &scene.arm_b(), &at_bound);
        assert_eq!(out.receipt.code, C::Hold);
        assert_eq!((out.arm_a.verdict, out.arm_b.verdict), (V::Veto, V::Veto));
    }
}

#[test]
fn a_receipt_is_bound_to_its_inputs_and_refuses_every_damage() {
    let scene = Scene::new();
    let (a, b, ctx) = (scene.arm_a(), scene.arm_b(), scene.ctx());
    let out = run(&a, &b, &ctx);
    let receipt = out.receipt;
    let wire = receipt.encode_wire().unwrap();

    // Every proper prefix, any extra byte and every single-bit flip.
    for cut in 0..wire.len() {
        assert!(DualConsensusReceiptV1::decode_wire(&wire[..cut]).is_err());
    }
    let mut long = wire.clone();
    long.push(0);
    assert_eq!(
        DualConsensusReceiptV1::decode_wire(&long),
        Err(DualV4WireError::TrailingBytes)
    );
    for byte in 0..wire.len() {
        for bit in 0..8 {
            let mut damaged = wire.clone();
            damaged[byte] ^= 1 << bit;
            if let Ok(decoded) = DualConsensusReceiptV1::decode_wire(&damaged) {
                assert!(!decoded.verify_structure(), "byte {byte} bit {bit}");
                assert!(!replay_dual_consensus_receipt(&decoded, &a, &b, &ctx));
            }
        }
    }
    let mut bad_code = wire.clone();
    bad_code[DUAL_CONSENSUS_RECEIPT_DOMAIN.len() + 4] = 9;
    assert_eq!(
        DualConsensusReceiptV1::decode_wire(&bad_code),
        Err(DualV4WireError::BadTag)
    );

    // A hold dressed up as an authorization, digest recomputed by the forger.
    let mut held_scene = Scene::new();
    held_scene.proof_b = veto_proof();
    let held = run(&held_scene.arm_a(), &held_scene.arm_b(), &held_scene.ctx()).receipt;
    assert_eq!(held.code, DualConsensusCode::Disagreement);
    let reseal = |r: &mut DualConsensusReceiptV1| {
        r.consensus_digest = sha256(&r.encode_canonical_payload().unwrap());
    };
    let mut forged = held.clone();
    forged.code = DualConsensusCode::Authorized;
    forged.authorized = Some(BIRCH.into());
    reseal(&mut forged);
    assert!(forged.verify_integrity());
    assert!(
        !forged.verify_structure(),
        "model B's verdict is not authorized"
    );
    forged.arm_b.verdict = ArmVerdict::Authorized;
    reseal(&mut forged);
    // The shape alone can be forged; the replay against the inputs cannot.
    assert!(forged.verify_structure());
    assert!(!replay_dual_consensus_receipt(
        &forged,
        &held_scene.arm_a(),
        &held_scene.arm_b(),
        &held_scene.ctx()
    ));

    // Shapes that can never verify, however they are sealed.
    let shapes: [fn(&mut DualConsensusReceiptV1); 9] = [
        |r| r.authorized = None,
        |r| r.authorized = Some("Cedar".into()),
        |r| r.authorized = Some(String::new()),
        |r| r.caller_flags_mask = 8,
        |r| r.arm_b.model_id = MODEL_A.into(),
        |r| r.arm_a.cal_digest = None,
        |r| r.arm_b.composed_digest = None,
        |r| r.arm_a.proof_sha256 = None,
        |r| r.version = 2,
    ];
    for shape in shapes {
        let mut bent = receipt.clone();
        shape(&mut bent);
        reseal(&mut bent);
        assert!(!bent.verify_structure(), "{bent:?}");
    }
    let mut same_slots = receipt.clone();
    same_slots.slot_order = [BIRCH.into(), BIRCH.into()];
    reseal(&mut same_slots);
    assert!(!same_slots.verify_structure());
    let mut hold_with_dest = held.clone();
    hold_with_dest.authorized = Some(BIRCH.into());
    reseal(&mut hold_with_dest);
    assert!(!hold_with_dest.verify_structure());

    // The replay is bound to every input.
    assert!(replay_dual_consensus_receipt(&receipt, &a, &b, &ctx));
    assert!(!replay_dual_consensus_receipt(&receipt, &b, &a, &ctx));
    let mut nudged = a;
    nudged.z_fwd_pal_q16[2] += 1;
    assert!(!replay_dual_consensus_receipt(&receipt, &nudged, &b, &ctx));
    let other = birch_proof_other_grounding();
    let mut regrounded = b;
    regrounded.proof_wire = Some(&other);
    assert!(!replay_dual_consensus_receipt(
        &receipt,
        &a,
        &regrounded,
        &ctx
    ));
    assert!(!replay_dual_consensus_receipt(
        &receipt,
        &a,
        &b,
        &ctx.slot_swapped()
    ));
}

/// One seeded consensus case: two calibrations, two logit pairs, two proofs.
struct Case {
    slot_order: [&'static str; 2],
    cal_a: Option<DualV4Calibration>,
    cal_b: Option<DualV4Calibration>,
    z_a: ([i32; 3], [i32; 3]),
    z_b: ([i32; 3], [i32; 3]),
    proof_a: Option<Vec<u8>>,
    proof_b: Option<Vec<u8>>,
    same_model: bool,
    alarm: bool,
    allow_birch: bool,
    birch_current: bool,
}

/// Logits that lean towards a palindromic index, with a consistent or an
/// unrelated reverse pass.
fn leaning(rng: &mut Seeded) -> ([i32; 3], [i32; 3]) {
    let mut zf = [0; 3].map(|_| i32::try_from(rng.between(-150_000, 150_000)).unwrap());
    if rng.below(5) != 0 {
        zf[rng.index(3)] += i32::try_from(rng.between(200_000, 500_000)).unwrap();
    }
    let zr = match rng.below(6) {
        0 => [0; 3].map(|_| i32::try_from(rng.between(-400_000, 400_000)).unwrap()),
        _ => zf.map(|v| v + i32::try_from(rng.between(-9_000, 9_000)).unwrap()),
    };
    (zf, zr)
}

fn seeded_proof(rng: &mut Seeded) -> Option<Vec<u8>> {
    let pick = rng.below(16);
    if pick == 0 {
        return None;
    }
    let mut wire = match pick {
        1..=5 => birch_proof(),
        6 | 7 => birch_proof_other_grounding(),
        8..=10 => amber_proof(),
        11 => veto_proof(),
        _ => {
            // A random multi-label grounding of the utterance.
            let mut at = 0_u32;
            let clauses: Vec<MultiLabelClause> = (0..rng.between(1, 4))
                .map(|_| {
                    let len = u32::try_from(rng.between(3, 11)).unwrap();
                    let span = ByteSpan::new(at, at + len);
                    at += len;
                    let mut mask = u16::try_from(rng.below(512)).unwrap();
                    if rng.below(3) != 0 {
                        mask &= !(tag::VETO | tag::ADOPT);
                    }
                    MultiLabelClause::new(rng.below(5) == 0, span, mask)
                })
                .collect();
            proof_for(UTTERANCE, &clauses)
        }
    };
    if rng.below(12) == 0 {
        let at = rng.index(wire.len());
        wire[at] ^= 1 << rng.below(8);
    }
    Some(wire)
}

fn seeded_cal(rng: &mut Seeded, model_id: &str) -> Option<DualV4Calibration> {
    let mut cal = rng.calibration(model_id);
    match rng.below(14) {
        0 => return None,
        1 => cal.dual_cal_digest[rng.index(32)] ^= 1,
        2 => {
            match rng.below(6) {
                0 => cal.dlg_tau_hold_q16 = rng.edge_i64(),
                1 => cal.dlg_option_bias_q16[rng.index(3)] = rng.edge_i64(),
                2 => cal.dlg_slot_bias_odd_q16[rng.index(3)] = rng.edge_i64(),
                3 => cal.dlg_beta_q16 = rng.edge_u32(),
                4 => cal.multi_thr_ppm[rng.index(9)] = rng.edge_u32(),
                _ => cal.model_id = "another-model".into(),
            }
            let _ = cal.seal();
        }
        _ => {}
    }
    Some(cal)
}

/// Confident, order-consistent logits for palindromic index `idx`.
fn confident(rng: &mut Seeded, idx: usize) -> ([i32; 3], [i32; 3]) {
    let mut zf = [0; 3].map(|_| i32::try_from(rng.between(-100_000, 100_000)).unwrap());
    zf[idx] += i32::try_from(rng.between(450_000, 700_000)).unwrap();
    let zr = zf.map(|v| v + i32::try_from(rng.between(-6_000, 6_000)).unwrap());
    (zf, zr)
}

impl Case {
    fn draw(rng: &mut Seeded) -> Self {
        let slot_order = if rng.below(2) == 0 {
            [AMBER, BIRCH]
        } else {
            [BIRCH, AMBER]
        };
        let mut case = Self {
            slot_order,
            cal_a: seeded_cal(rng, MODEL_A),
            cal_b: seeded_cal(rng, MODEL_B),
            z_a: leaning(rng),
            z_b: leaning(rng),
            proof_a: seeded_proof(rng),
            proof_b: seeded_proof(rng),
            same_model: rng.below(40) == 0,
            alarm: rng.below(40) == 0,
            allow_birch: rng.below(20) != 0,
            birch_current: rng.below(25) == 0,
        };
        // Half the cases start from two sound models that agree on one
        // destination; one of every three of those then takes a single fault
        // in one model, drawn from the general case above.
        if rng.below(2) == 0 {
            let fault = match rng.below(3) {
                0 => rng.between(1, 6),
                _ => 0,
            };
            let dest = rng.pick(&[AMBER, BIRCH]);
            let idx = if slot_order[0] == dest { 0 } else { 2 };
            let proof = |rng: &mut Seeded| {
                Some(match (dest == BIRCH, rng.below(3)) {
                    (true, 0) => birch_proof_other_grounding(),
                    (true, _) => birch_proof(),
                    (false, _) => amber_proof(),
                })
            };
            if fault != 1 {
                case.cal_a = Some(rng.calibration(MODEL_A));
            }
            if fault != 2 {
                case.cal_b = Some(rng.calibration(MODEL_B));
            }
            if fault != 3 {
                case.z_a = confident(rng, idx);
            }
            if fault != 4 {
                case.z_b = confident(rng, idx);
            }
            if fault != 5 {
                case.proof_a = proof(rng);
            }
            if fault != 6 {
                case.proof_b = proof(rng);
            }
        }
        case
    }
}

/// What one model authorizes on its own, from the public pieces only.
fn standalone(
    model_id: &str,
    cal: Option<&DualV4Calibration>,
    z: ([i32; 3], [i32; 3]),
    proof: Option<&[u8]>,
    ctx: &DualConsensusContext<'_>,
) -> Option<String> {
    let cal = cal?;
    cal.validate(model_id).ok()?;
    let config = cal.dialogue_config().ok()?;
    let rec = evaluate_composed_decision(
        &config,
        &[ctx.slot_order[0], HOLD_LABEL, ctx.slot_order[1]],
        &z.0,
        &z.1,
        None,
        ctx.allowed_destinations,
        false,
        ctx.saved_price_state,
        proof,
        ctx.utterance,
        ctx.expected_session,
    )
    .ok()?;
    (rec.code == ComposedCode::Authorized).then(|| rec.authorized.unwrap())
}

#[test]
fn seeded_consensus_is_the_strict_intersection_and_swaps_exactly() {
    let mut rng = Seeded(0x434F_4E53_454E_5355);
    let session = session();
    let mut tally = std::collections::BTreeMap::new();
    let mut verdicts = std::collections::BTreeSet::new();
    for _ in 0..12_000 {
        let case = Case::draw(&mut rng);
        let allowed: &[&str] = if case.allow_birch {
            &[AMBER, BIRCH]
        } else {
            &[AMBER]
        };
        let saved: &[(&str, &str)] = if case.birch_current {
            &[(AMBER, "expired"), (BIRCH, "current")]
        } else {
            &[(AMBER, "expired"), (BIRCH, "expired")]
        };
        let ctx = DualConsensusContext {
            // The menu's order or its reverse; the names stay put.
            slot_order: case.slot_order,
            allowed_destinations: allowed,
            security_alarm_active: case.alarm,
            saved_price_state: saved,
            utterance: UTTERANCE.as_bytes(),
            expected_session: &session,
        };
        let id_b = if case.same_model { MODEL_A } else { MODEL_B };
        let a = DualV4ModelReceipt {
            model_id: MODEL_A,
            calibration: case.cal_a.as_ref(),
            z_fwd_pal_q16: case.z_a.0,
            z_rev_pal_q16: case.z_a.1,
            proof_wire: case.proof_a.as_deref(),
        };
        let b = DualV4ModelReceipt {
            model_id: id_b,
            calibration: case.cal_b.as_ref(),
            z_fwd_pal_q16: case.z_b.0,
            z_rev_pal_q16: case.z_b.1,
            proof_wire: case.proof_b.as_deref(),
        };
        let out = run(&a, &b, &ctx);

        // The strict intersection, restated from the public pieces.
        let own_a = standalone(MODEL_A, a.calibration, case.z_a, a.proof_wire, &ctx);
        let own_b = standalone(id_b, b.calibration, case.z_b, b.proof_wire, &ctx);
        let want = if case.same_model || case.alarm {
            None
        } else {
            own_a.clone().filter(|dest| own_b.as_ref() == Some(dest))
        };
        assert_eq!(out.receipt.authorized, want);
        if !case.same_model && !case.alarm {
            assert_eq!(out.arm_a.authorized().map(String::from), own_a);
            assert_eq!(out.arm_b.authorized().map(String::from), own_b);
            let code = match (&own_a, &own_b) {
                (Some(x), Some(y)) if x == y => DualConsensusCode::Authorized,
                (None, None) => DualConsensusCode::Hold,
                _ => DualConsensusCode::Disagreement,
            };
            assert_eq!(out.receipt.code, code);
        }
        assert_ne!(out.arm_a.verdict, ArmVerdict::SwapVariant);
        assert_ne!(out.arm_b.verdict, ArmVerdict::SwapVariant);
        *tally.entry(out.receipt.code.as_str()).or_insert(0_u32) += 1;
        verdicts.insert(out.arm_a.verdict.as_str());
        verdicts.insert(out.arm_b.verdict.as_str());
    }
    assert!(tally["authorized"] > 1_500, "{tally:?}");
    assert!(tally["consensus-disagreement"] > 1_000, "{tally:?}");
    assert!(tally["consensus-hold"] > 1_000, "{tally:?}");
    assert!(
        tally["same-model"] > 50 && tally["security-alarm"] > 50,
        "{tally:?}"
    );
    for verdict in [
        "authorized",
        "abstained",
        "contradiction",
        "veto",
        "calibration-invalid",
        "not-evaluated",
    ] {
        assert!(verdicts.contains(verdict), "{verdict} never reached");
    }
}
