//! Cross-language parity for [`redeye_core::multilabel_fold`] and
//! [`redeye_core::dual_v4_cal`].
//!
//! `data/multilabel_dual_parity_vectors.tsv` holds cases whose expected values were
//! computed by the Python reference (the corpus validator's multi-label
//! fold, the model module's `DualV4Calibration` validator, digest and
//! dual-pass dialogue scorer, and the two-model consensus evaluator).
//! [`replay`] runs every case through this crate and counts the cases that
//! differ in any compared field. Lines are tab-separated; text is lowercase
//! hex of its UTF-8 bytes and `-` is "none".

#![deny(clippy::float_arithmetic)]
#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    clippy::panic,
    reason = "a vector replayer: malformed vectors panic, mismatches are counted"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use redeye_core::dialogue_proof::{ByteSpan, ExpectedSession, hex_decode};
use redeye_core::dual_v4_cal::{
    DualConsensusContext, DualV4CalError, DualV4Calibration, DualV4ModelReceipt, HOLD_LABEL,
    dialogue_swap_invariant, replay_dual_consensus_receipt, verify_dual_consensus_receipt,
};
use redeye_core::multilabel_fold::{MultiLabelClause, SlotOrder, fold_multilabel_clauses};
use redeye_core::neutral_cal::{hex_32, score_verify_order_q16};

const VECTORS: &str = include_str!("data/multilabel_dual_parity_vectors.tsv");

/// Cases replayed and cases that differed, per vector kind.
#[derive(Debug, Default)]
pub(crate) struct Tally {
    /// `kind -> (cases, mismatches)`.
    pub(crate) kinds: BTreeMap<String, (u32, u32)>,
    /// The first few mismatches, for the report.
    pub(crate) samples: Vec<String>,
}

impl Tally {
    /// Total cases replayed.
    pub(crate) fn cases(&self) -> u32 {
        self.kinds.values().map(|(n, _)| n).sum()
    }

    /// Total cases that differed.
    pub(crate) fn mismatches(&self) -> u32 {
        self.kinds.values().map(|(_, m)| m).sum()
    }
}

fn text(hex: &str) -> String {
    String::from_utf8(hex_decode(hex).expect("hex")).expect("utf-8")
}

fn opt(hex: &str) -> Option<String> {
    (hex != "-").then(|| text(hex))
}

fn ints<T: std::str::FromStr>(csv: &str) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    csv.split(',').map(|v| v.parse().expect("int")).collect()
}

fn three(csv: &str) -> [i32; 3] {
    ints::<i32>(csv).try_into().expect("three logits")
}

fn digest(hex: &str) -> [u8; 32] {
    hex_decode(hex).expect("hex").try_into().expect("32 bytes")
}

fn calibration(field: &str) -> DualV4Calibration {
    let f: Vec<&str> = field.split(';').collect();
    assert_eq!(f.len(), 18, "calibration fields");
    DualV4Calibration {
        model_id: text(f[0]),
        dlg_n_anchors: f[1].parse().unwrap(),
        dlg_option_bias_q16: ints::<i64>(f[2]).try_into().unwrap(),
        dlg_slot_bias_odd_q16: ints::<i64>(f[3]).try_into().unwrap(),
        dlg_beta_q16: f[4].parse().unwrap(),
        dlg_tau_hold_q16: f[5].parse().unwrap(),
        dlg_delta_max_q16: f[6].parse().unwrap(),
        dlg_abstain_below_ppm: f[7].parse().unwrap(),
        dlg_min_margin_ppm: f[8].parse().unwrap(),
        speaker_option_bias_q16: ints::<i64>(f[9]).try_into().unwrap(),
        speaker_slot_bias_odd_q16: ints::<i64>(f[10]).try_into().unwrap(),
        speaker_beta_q16: f[11].parse().unwrap(),
        speaker_tau_abstain_q16: f[12].parse().unwrap(),
        speaker_delta_max_q16: f[13].parse().unwrap(),
        multi_temp_beta_q16: f[14].parse().unwrap(),
        multi_delta_max_q16: f[15].parse().unwrap(),
        multi_thr_ppm: ints::<u32>(f[16]).try_into().unwrap(),
        dual_cal_digest: digest(f[17]),
    }
}

fn same<T: PartialEq + std::fmt::Debug>(what: &str, got: &T, want: &T) -> Result<(), String> {
    if got == want {
        Ok(())
    } else {
        Err(format!("{what}: got {got:?}, want {want:?}"))
    }
}

/// `MLF` / `MLFC`: the multi-label clause fold.
fn replay_fold(f: &[&str]) -> Result<(), String> {
    let (slot0, slot1) = (text(f[2]), text(f[3]));
    let menu: Vec<String> = f[4].split(',').map(text).collect();
    let menu: Vec<&str> = menu.iter().map(String::as_str).collect();
    let raw_len: usize = f[5].parse().unwrap();
    let clauses: Vec<MultiLabelClause> = if f[6] == "-" {
        Vec::new()
    } else {
        f[6].split(',')
            .map(|c| {
                let p: Vec<&str> = c.split(':').collect();
                MultiLabelClause::new(
                    p[0] == "1",
                    ByteSpan::new(p[1].parse().unwrap(), p[2].parse().unwrap()),
                    p[3].parse().unwrap(),
                )
            })
            .collect()
    };
    let order = SlotOrder::new(&slot0, &slot1);
    let got = fold_multilabel_clauses(order, &menu, raw_len, &clauses);

    // Whatever the reference says, the slot-swapped twin must agree exactly.
    let swapped: Vec<MultiLabelClause> = clauses.iter().map(|c| c.swapped()).collect();
    let twin = fold_multilabel_clauses(order.swapped(), &menu, raw_len, &swapped);
    match (&got, &twin) {
        (Ok(a), Ok(b)) => same("swapped twin", b, a)?,
        (Err(a), Err(b)) => same("swapped twin refusal", &b.code(), &a.code())?,
        _ => return Err(format!("swapped twin: {got:?} vs {twin:?}")),
    }

    if f[7] == "ERR" {
        let err = got.err().ok_or("reference refused, fold did not")?;
        same("refusal", &err.code(), &f[8])?;
        let index = match err {
            redeye_core::multilabel_fold::MultiLabelError::UnknownTagBits {
                clause_index, ..
            }
            | redeye_core::multilabel_fold::MultiLabelError::SpanOutOfBounds { clause_index } => {
                clause_index
            }
            redeye_core::multilabel_fold::MultiLabelError::BadSlotOrder => usize::MAX,
        };
        return same("refused clause", &index, &f[9].parse().unwrap());
    }
    let fold = got.map_err(|e| format!("fold refused: {e}"))?;
    same("reason", &fold.state.reason.as_str(), &f[8])?;
    same("dest", &fold.dest, &opt(f[9]))?;
    let mut events = String::new();
    for (i, ev) in fold.events.iter().enumerate() {
        if i > 0 {
            events.push(',');
        }
        let choice = ev
            .choice
            .as_deref()
            .map_or_else(|| "-".to_owned(), |c| hexed(c.as_bytes()));
        write!(
            events,
            "{}:{}:{}:{}:{choice}",
            ev.actor.as_str(),
            ev.act.as_str(),
            ev.span.byte_start,
            ev.span.byte_end
        )
        .unwrap();
    }
    if events.is_empty() {
        events.push('-');
    }
    same("events", &events.as_str(), &f[10])?;
    same("quoted", &fold.state.quoted, &opt(f[11]))?;
    same("personal", &fold.state.personal, &opt(f[12]))?;
    same("active", &fold.state.active, &opt(f[13]))?;
    same("changes", &fold.state.changes, &f[14].parse().unwrap())
}

fn hexed(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        write!(out, "{b:02x}").unwrap();
    }
    out
}

/// `CAL`: the calibration validator, its digest and its wire.
fn replay_calibration(f: &[&str]) -> Result<(), String> {
    let backend = text(f[2]);
    let cal = calibration(f[3]);
    match (f[4], cal.compute_digest()) {
        ("-", Err(DualV4CalError::FieldOutOfRange)) => {}
        ("-", other) => return Err(format!("digest: reference cannot commit, got {other:?}")),
        (want, got) => same("digest", &got.map(|d| hex_32(&d)), &Ok(want.to_owned()))?,
    }
    let got = cal.validate(&backend);
    match f[5] {
        "OK" => same("verdict", &got, &Ok(()))?,
        _ => same("refusal", &got.map_err(DualV4CalError::code), &Err(f[6]))?,
    }
    let wire = cal.encode_wire().map_err(|e| format!("wire: {e}"))?;
    same(
        "wire round trip",
        &DualV4Calibration::decode_wire(&wire),
        &Ok(cal),
    )
}

/// `DLG` / `DLGX`: the calibrated dual-pass dialogue decision.
fn replay_dialogue(f: &[&str], extreme: bool) -> Result<(), String> {
    let cal = calibration(f[2]);
    cal.validate(&cal.model_id)
        .map_err(|e| format!("calibration refused: {e}"))?;
    let config = cal.dialogue_config().map_err(|e| format!("config: {e}"))?;
    // DLG:  kind id cal slot0 slot1 zf zr pred abst oc delta probs margin proposed
    // DLGX: kind id cal zf zr OK pred abst oc delta probs margin | ERR
    let at = if extreme { 3 } else { 5 };
    let (zf, zr) = (three(f[at]), three(f[at + 1]));
    let scored = score_verify_order_q16(&zf, &zr, &config, None);
    let want = if extreme {
        if f[5] == "ERR" {
            return same("overflow refusal", &scored.is_err(), &true);
        }
        &f[6..]
    } else {
        &f[7..]
    };
    let res = scored.map_err(|e| format!("scoring refused: {e}"))?;
    same("pred", &res.decision.pred_i32(), &want[0].parse().unwrap())?;
    same("abstained", &res.decision.is_abstained(), &(want[1] == "1"))?;
    same("order_consistent", &res.order_consistent, &(want[2] == "1"))?;
    same("top_delta", &res.top_delta_q16, &want[3].parse().unwrap())?;
    same("probs", &res.probs_ppm, &ints::<u32>(want[4]))?;
    same("margin", &res.margin_ppm, &want[5].parse().unwrap())?;
    if !extreme {
        let labels = [text(f[3]), HOLD_LABEL.to_owned(), text(f[4])];
        let proposed = res.decision.selected_index().map(|i| labels[i].clone());
        same("proposed", &proposed, &opt(want[6]))?;
    }
    match dialogue_swap_invariant(&config, zf, zr) {
        Ok(true) => Ok(()),
        other => Err(format!("swap invariance: {other:?}")),
    }
}

struct Arm {
    model_id: String,
    cal: Option<DualV4Calibration>,
    zf: [i32; 3],
    zr: [i32; 3],
    proof: Option<Vec<u8>>,
}

impl Arm {
    fn parse(f: &[&str]) -> Self {
        Self {
            model_id: text(f[0]),
            cal: (f[1] != "-").then(|| calibration(f[1])),
            zf: three(f[2]),
            zr: three(f[3]),
            proof: (f[4] != "-").then(|| hex_decode(f[4]).expect("hex")),
        }
    }

    fn receipt(&self) -> DualV4ModelReceipt<'_> {
        DualV4ModelReceipt {
            model_id: &self.model_id,
            calibration: self.cal.as_ref(),
            z_fwd_pal_q16: self.zf,
            z_rev_pal_q16: self.zr,
            proof_wire: self.proof.as_deref(),
        }
    }
}

/// `CON`: the two-model consensus.
fn replay_consensus(f: &[&str]) -> Result<(), String> {
    let utterance = hex_decode(f[2]).expect("hex");
    let (slot0, slot1) = (text(f[5]), text(f[6]));
    let allowed: Vec<String> = if f[7] == "-" {
        Vec::new()
    } else {
        f[7].split(',').map(text).collect()
    };
    let allowed: Vec<&str> = allowed.iter().map(String::as_str).collect();
    let saved: Vec<(String, String)> = if f[9] == "-" {
        Vec::new()
    } else {
        f[9].split(',')
            .map(|kv| {
                let (k, v) = kv.split_once(':').expect("saved price pair");
                (text(k), text(v))
            })
            .collect()
    };
    let saved: Vec<(&str, &str)> = saved
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let session = ExpectedSession {
        session_id: f[10].parse().unwrap(),
        turn_id: f[11].parse().unwrap(),
        revision: f[12].parse().unwrap(),
        budget_cents: f[13].parse().unwrap(),
        menu: vec![text(f[3]), text(f[4])],
        prompt_id: text(f[14]),
    };
    let (arm_a, arm_b) = (Arm::parse(&f[15..20]), Arm::parse(&f[20..25]));
    let ctx = DualConsensusContext {
        slot_order: [&slot0, &slot1],
        allowed_destinations: &allowed,
        security_alarm_active: f[8] == "1",
        saved_price_state: &saved,
        utterance: &utterance,
        expected_session: &session,
    };
    let (a, b) = (arm_a.receipt(), arm_b.receipt());
    let out = verify_dual_consensus_receipt(&a, &b, &ctx);

    same("authorized", &out.receipt.authorized, &opt(f[25]))?;
    same("code", &out.receipt.code.as_str(), &f[26])?;
    let alarm = f[26] == "security-alarm";
    for (name, arm, want_auth, want_composed) in [
        ("model a", &out.arm_a, f[27], f[29]),
        ("model b", &out.arm_b, f[28], f[30]),
    ] {
        same(name, &arm.authorized().map(String::from), &opt(want_auth))?;
        if want_composed != "-" {
            let got = arm.composed.as_ref().map(|c| hex_32(&c.composed_digest));
            same(name, &got, &Some(want_composed.to_owned()))?;
        } else if alarm && arm.composed.is_some() {
            return Err(format!("{name}: evaluated under an alarm"));
        }
    }
    same(
        "flags",
        &out.receipt.caller_flags_mask,
        &f[31].parse().unwrap(),
    )?;

    // The receipt verifies, replays, and survives the slot swap.
    if !out.receipt.verify_structure() || !replay_dual_consensus_receipt(&out.receipt, &a, &b, &ctx)
    {
        return Err("receipt does not verify or replay".to_owned());
    }
    let swapped =
        verify_dual_consensus_receipt(&a.slot_swapped(), &b.slot_swapped(), &ctx.slot_swapped());
    same("swapped code", &swapped.receipt.code, &out.receipt.code)?;
    same(
        "swapped authorized",
        &swapped.receipt.authorized,
        &out.receipt.authorized,
    )
}

/// Replay every vector line of `data` and tally the mismatches.
pub(crate) fn replay(data: &str) -> Tally {
    let mut tally = Tally::default();
    for line in data.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        let result = match f[0] {
            "MLF" | "MLFC" => replay_fold(&f),
            "CAL" => replay_calibration(&f),
            "DLG" => replay_dialogue(&f, false),
            "DLGX" => replay_dialogue(&f, true),
            "CON" => replay_consensus(&f),
            other => panic!("unknown vector kind {other:?}"),
        };
        let entry = tally.kinds.entry(f[0].to_owned()).or_insert((0, 0));
        entry.0 += 1;
        if let Err(why) = result {
            entry.1 += 1;
            if tally.samples.len() < 12 {
                tally.samples.push(format!("{} {}: {why}", f[0], f[1]));
            }
        }
    }
    tally
}

#[test]
fn the_python_reference_vectors_replay_without_a_mismatch() {
    let tally = replay(VECTORS);
    assert_eq!(tally.mismatches(), 0, "{:#?}", tally.samples);
    for (kind, at_least) in [
        ("MLF", 300),
        ("CAL", 250),
        ("DLG", 150),
        ("DLGX", 60),
        ("CON", 80),
    ] {
        let (cases, mismatches) = tally.kinds[kind];
        assert!(cases >= at_least, "{kind}: {cases} cases");
        assert_eq!(mismatches, 0, "{kind}");
    }
    assert!(tally.cases() >= 840);
}

#[test]
fn a_changed_expectation_is_counted_as_a_mismatch() {
    // The replayer must be able to fail: flip one expected field per kind.
    let mut seen = BTreeSet::new();
    for line in VECTORS.lines().filter(|l| !l.starts_with('#')) {
        let mut f: Vec<String> = line.split('\t').map(String::from).collect();
        let kind = f[0].clone();
        if seen.contains(&kind) {
            continue;
        }
        let last = f.len() - 1;
        let changed = match (kind.as_str(), f.get(7).map(String::as_str)) {
            ("MLF", Some("OK")) => {
                f[last] = "77".into();
                true
            }
            ("CAL", _) if f[5] == "OK" => {
                f[5] = "ERR".into();
                f.push("dlg-cal-no-anchors".into());
                true
            }
            ("DLG", _) => {
                f[last - 1] = "1000001".into();
                true
            }
            ("DLGX", _) if f[5] == "OK" => {
                f[last] = "1000001".into();
                true
            }
            ("CON", _) => {
                f[26] = if f[26] == "consensus-hold" {
                    "authorized".into()
                } else {
                    "consensus-hold".into()
                };
                true
            }
            _ => false,
        };
        if changed {
            let tally = replay(&f.join("\t"));
            assert_eq!(tally.mismatches(), 1, "{kind}: {:?}", tally.samples);
            seen.insert(kind);
        }
    }
    assert_eq!(seen.len(), 5, "{seen:?}");
}
