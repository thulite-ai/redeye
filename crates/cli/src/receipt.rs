//! Zero-text 0-ULP decision reproducibility certificates (`redeye-receipt-v1`).
//!
//! An operator-local certificate binding a kit's identity and `SHA256SUMS`
//! digest, the raw input/task hashes, the exact calibration settings used, and
//! every output logit as raw IEEE-754 `u32` bits (zero JSON floats, zero raw
//! text, zero backend/thread/timing/host metadata). Any auditor with the same
//! kit and input on any supported CPU architecture (`x86_64` or `aarch64`) can
//! run `redeye receipt verify` to confirm exact 0-ULP bit-for-bit agreement.
//!
//! Note: BLAKE3 over public inputs is a reproducibility check, not a
//! cryptographic signature or third-party authenticity proof.

use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::Path;

#[cfg(unix)]
use std::os::unix::fs::{MetadataExt as _, OpenOptionsExt as _};

use redeye_core::prepass::{Prepass, Settling};
use redeye_core::wire::{DigestTag, tagged};
use redeye_model::encoder_text::{
    DecisionCalibration, DecisionVerdict, QuestionKind, ScoredQuestionSet,
};

use crate::json::{self, Value};
use crate::kit::ALL_LOGITS;

/// Receipt schema identifier.
pub(crate) const SCHEMA_RECEIPT: &str = "redeye-receipt-v1";

/// Receipt record format version.
const RECEIPT_VERSION: u32 = 1;

/// Closed exact top-level key set for `redeye-receipt-v1` JSON objects.
const RECEIPT_TOP_KEYS: [&str; 19] = [
    "schema",
    "version",
    "kind",
    "model_identity",
    "sha256sums_digest",
    "prepass",
    "settled",
    "task_present",
    "task_len",
    "task_hash",
    "content_len",
    "content_hash",
    "temperature_bits",
    "abstain_below_bits",
    "min_margin_bits",
    "all_logits_bits",
    "question_set_key",
    "questions",
    "receipt_digest",
];

/// Closed exact key set for each `questions[]` entry in `redeye-receipt-v1`.
const RECEIPT_QUESTION_KEYS: [&str; 9] = [
    "type",
    "winner_index",
    "abstained",
    "margin_bits",
    "entropy_bits",
    "expected_score_bits",
    "logits_bits",
    "calibrated_logits_bits",
    "probabilities_bits",
];

/// Which command generated the receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum ReceiptKind {
    Scan = 1,
    Decide = 2,
}

impl ReceiptKind {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Scan => "scan",
            Self::Decide => "decide",
        }
    }

    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s {
            "scan" => Some(Self::Scan),
            "decide" => Some(Self::Decide),
            _ => None,
        }
    }
}

/// Per-question deterministic bit-exact summary stored inside a `decide` receipt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ReceiptQuestion {
    pub kind: QuestionKind,
    pub winner_index: u32,
    pub abstained: bool,
    pub margin_bits: u32,
    pub entropy_bits: u32,
    pub expected_score_bits: Option<u32>,
    pub logits_bits: Vec<u32>,
    pub calibrated_logits_bits: Vec<u32>,
    pub probabilities_bits: Vec<u32>,
}

/// Complete zero-text 0-ULP decision reproducibility receipt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DecisionReceipt {
    pub kind: ReceiptKind,
    pub model_identity: [u8; 32],
    pub sha256sums_digest: [u8; 32],
    pub prepass: Prepass,
    pub settled: bool,
    /// `None` = absent task; `Some((len, hash))` = present task (including empty `""`).
    pub task: Option<(u64, [u8; 32])>,
    pub content_len: u64,
    pub content_hash: [u8; 32],
    pub temperature_bits: u32,
    pub abstain_below_bits: Option<u32>,
    pub min_margin_bits: Option<u32>,
    pub all_logits_bits: [u32; ALL_LOGITS],
    pub question_set_key: Option<[u8; 32]>,
    pub questions: Vec<ReceiptQuestion>,
    pub receipt_digest: [u8; 32],
}

fn prepass_code(p: Prepass) -> u8 {
    match p {
        Prepass::Boundary => 1,
        Prepass::DecodeV4 => 4,
        Prepass::DecodeV5 => 5,
        Prepass::DecodeV6 => 6,
    }
}

fn kind_code(k: QuestionKind) -> u8 {
    match k {
        QuestionKind::YesNo => 1,
        QuestionKind::Choice => 2,
        QuestionKind::Rubric => 3,
    }
}

fn kind_name(k: QuestionKind) -> &'static str {
    match k {
        QuestionKind::YesNo => "yes_no",
        QuestionKind::Choice => "choice",
        QuestionKind::Rubric => "rubric",
    }
}

fn parse_kind(s: &str) -> Option<QuestionKind> {
    match s {
        "yes_no" => Some(QuestionKind::YesNo),
        "choice" => Some(QuestionKind::Choice),
        "rubric" => Some(QuestionKind::Rubric),
        _ => None,
    }
}

pub(crate) fn hex_32(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

pub(crate) fn decode_hex_32(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let mut out = [0_u8; 32];
    let b = s.as_bytes();
    for (idx, slot) in out.iter_mut().enumerate() {
        let hi = *b.get(idx.checked_mul(2)?)?;
        let lo = *b.get(idx.checked_mul(2)?.checked_add(1)?)?;
        let n = |c: u8| match c {
            b'0'..=b'9' => c.saturating_sub(b'0'),
            b'a'..=b'f' => c.saturating_sub(b'a').saturating_add(10),
            _ => 0,
        };
        *slot = (n(hi) << 4) | n(lo);
    }
    Some(out)
}

fn hex_u32(v: u32) -> String {
    format!("{v:08x}")
}

fn decode_hex_u32(s: &str) -> Option<u32> {
    if s.len() != 8 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    u32::from_str_radix(s, 16).ok()
}

/// Framed digest of raw input or task bytes bound inside a receipt.
#[must_use]
pub(crate) fn hash_raw_input(bytes: &[u8]) -> [u8; 32] {
    tagged(DigestTag::ReceiptInput, bytes)
}

/// Framed digest of a kit's `SHA256SUMS` file bytes (single-link, no-follow, nonblock, bounded).
pub(crate) fn hash_sha256sums_file(kit_dir: &Path) -> Result<[u8; 32], String> {
    let path = kit_dir.join("SHA256SUMS");
    let bytes = crate::kit::read_single_link_regular_bounded(
        &path,
        "SHA256SUMS",
        crate::kit::SHA256SUMS_MAX_BYTES,
    )
    .map_err(|e| format!("cannot read `{}`: {e}", path.display()))?;
    Ok(tagged(DigestTag::ReceiptInput, &bytes))
}

impl DecisionReceipt {
    /// Compute canonical framed digest over all receipt fields (length-prefixed,
    /// zero floats, zero host/backend/timing metadata).
    #[must_use]
    pub(crate) fn compute_digest(&self) -> [u8; 32] {
        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(&RECEIPT_VERSION.to_le_bytes());
        buf.push(self.kind as u8);
        buf.extend_from_slice(&self.model_identity);
        buf.extend_from_slice(&self.sha256sums_digest);
        buf.push(prepass_code(self.prepass));
        buf.push(u8::from(self.settled));
        match self.task {
            None => buf.push(0),
            Some((len, hash)) => {
                buf.push(1);
                buf.extend_from_slice(&len.to_le_bytes());
                buf.extend_from_slice(&hash);
            }
        }
        buf.extend_from_slice(&self.content_len.to_le_bytes());
        buf.extend_from_slice(&self.content_hash);
        buf.extend_from_slice(&self.temperature_bits.to_le_bytes());
        match self.abstain_below_bits {
            None => {
                buf.push(0);
                buf.extend_from_slice(&0_u32.to_le_bytes());
            }
            Some(bits) => {
                buf.push(1);
                buf.extend_from_slice(&bits.to_le_bytes());
            }
        }
        match self.min_margin_bits {
            None => {
                buf.push(0);
                buf.extend_from_slice(&0_u32.to_le_bytes());
            }
            Some(bits) => {
                buf.push(1);
                buf.extend_from_slice(&bits.to_le_bytes());
            }
        }
        for &bits in &self.all_logits_bits {
            buf.extend_from_slice(&bits.to_le_bytes());
        }
        match self.question_set_key {
            None => buf.push(0),
            Some(k) => {
                buf.push(1);
                buf.extend_from_slice(&k);
            }
        }
        let q_len = u32::try_from(self.questions.len()).unwrap_or(u32::MAX);
        buf.extend_from_slice(&q_len.to_le_bytes());
        for q in &self.questions {
            buf.push(kind_code(q.kind));
            buf.extend_from_slice(&q.winner_index.to_le_bytes());
            buf.push(u8::from(q.abstained));
            buf.extend_from_slice(&q.margin_bits.to_le_bytes());
            buf.extend_from_slice(&q.entropy_bits.to_le_bytes());
            match q.expected_score_bits {
                None => {
                    buf.push(0);
                    buf.extend_from_slice(&0_u32.to_le_bytes());
                }
                Some(b) => {
                    buf.push(1);
                    buf.extend_from_slice(&b.to_le_bytes());
                }
            }
            let n = u32::try_from(q.logits_bits.len()).unwrap_or(u32::MAX);
            buf.extend_from_slice(&n.to_le_bytes());
            for &b in &q.logits_bits {
                buf.extend_from_slice(&b.to_le_bytes());
            }
            for &b in &q.calibrated_logits_bits {
                buf.extend_from_slice(&b.to_le_bytes());
            }
            for &b in &q.probabilities_bits {
                buf.extend_from_slice(&b.to_le_bytes());
            }
        }
        tagged(DigestTag::DecisionReceipt, &buf)
    }

    /// Build a sealed receipt for `redeye scan`.
    #[must_use]
    pub(crate) fn for_scan(
        model_identity: [u8; 32],
        sha256sums_digest: [u8; 32],
        prepass: Prepass,
        settled: bool,
        task: Option<&str>,
        raw_content: &[u8],
        all_logits: [f32; ALL_LOGITS],
    ) -> Self {
        let mut r = Self {
            kind: ReceiptKind::Scan,
            model_identity,
            sha256sums_digest,
            prepass,
            settled,
            task: task.map(|t| (t.len() as u64, hash_raw_input(t.as_bytes()))),
            content_len: raw_content.len() as u64,
            content_hash: hash_raw_input(raw_content),
            temperature_bits: 0,
            abstain_below_bits: None,
            min_margin_bits: None,
            all_logits_bits: all_logits.map(f32::to_bits),
            question_set_key: None,
            questions: Vec::new(),
            receipt_digest: [0_u8; 32],
        };
        r.receipt_digest = r.compute_digest();
        r
    }

    /// Build a sealed receipt for `redeye decide`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn for_decide(
        model_identity: [u8; 32],
        sha256sums_digest: [u8; 32],
        prepass: Prepass,
        task: Option<&str>,
        raw_content: &[u8],
        cal: DecisionCalibration,
        question_set_key: [u8; 32],
        scored: &ScoredQuestionSet,
    ) -> Self {
        let questions = scored
            .decisions
            .iter()
            .map(|d| ReceiptQuestion {
                kind: d.kind,
                winner_index: u32::try_from(d.winner).unwrap_or(u32::MAX),
                abstained: d.verdict == DecisionVerdict::Abstain,
                margin_bits: d.margin.to_bits(),
                entropy_bits: d.entropy.to_bits(),
                expected_score_bits: d.expected_score.map(f32::to_bits),
                logits_bits: d.logits.iter().copied().map(f32::to_bits).collect(),
                calibrated_logits_bits: d
                    .calibrated_logits
                    .iter()
                    .copied()
                    .map(f32::to_bits)
                    .collect(),
                probabilities_bits: d.probabilities.iter().copied().map(f32::to_bits).collect(),
            })
            .collect();
        let mut r = Self {
            kind: ReceiptKind::Decide,
            model_identity,
            sha256sums_digest,
            prepass,
            settled: scored.settling == Settling::Settled,
            task: task.map(|t| (t.len() as u64, hash_raw_input(t.as_bytes()))),
            content_len: raw_content.len() as u64,
            content_hash: hash_raw_input(raw_content),
            temperature_bits: cal.temperature.to_bits(),
            abstain_below_bits: cal.abstain_below.map(f32::to_bits),
            min_margin_bits: cal.min_margin.map(f32::to_bits),
            all_logits_bits: [0_u32; ALL_LOGITS],
            question_set_key: Some(question_set_key),
            questions,
            receipt_digest: [0_u8; 32],
        };
        r.receipt_digest = r.compute_digest();
        r
    }

    /// Serialize to closed zero-float, zero-text JSON.
    #[must_use]
    #[allow(
        clippy::too_many_lines,
        reason = "closed zero-float JSON serializer for all receipt fields"
    )]
    pub(crate) fn to_json_value(&self) -> Value {
        let qs = self
            .questions
            .iter()
            .map(|q| {
                Value::Object(vec![
                    ("type".to_owned(), Value::Str(kind_name(q.kind).to_owned())),
                    (
                        "winner_index".to_owned(),
                        Value::Int(i64::from(q.winner_index)),
                    ),
                    ("abstained".to_owned(), Value::Bool(q.abstained)),
                    ("margin_bits".to_owned(), Value::Str(hex_u32(q.margin_bits))),
                    (
                        "entropy_bits".to_owned(),
                        Value::Str(hex_u32(q.entropy_bits)),
                    ),
                    (
                        "expected_score_bits".to_owned(),
                        q.expected_score_bits
                            .map_or(Value::Null, |b| Value::Str(hex_u32(b))),
                    ),
                    (
                        "logits_bits".to_owned(),
                        Value::Array(
                            q.logits_bits
                                .iter()
                                .map(|&b| Value::Str(hex_u32(b)))
                                .collect(),
                        ),
                    ),
                    (
                        "calibrated_logits_bits".to_owned(),
                        Value::Array(
                            q.calibrated_logits_bits
                                .iter()
                                .map(|&b| Value::Str(hex_u32(b)))
                                .collect(),
                        ),
                    ),
                    (
                        "probabilities_bits".to_owned(),
                        Value::Array(
                            q.probabilities_bits
                                .iter()
                                .map(|&b| Value::Str(hex_u32(b)))
                                .collect(),
                        ),
                    ),
                ])
            })
            .collect();

        Value::Object(vec![
            ("schema".to_owned(), Value::Str(SCHEMA_RECEIPT.to_owned())),
            ("version".to_owned(), Value::Int(i64::from(RECEIPT_VERSION))),
            ("kind".to_owned(), Value::Str(self.kind.name().to_owned())),
            (
                "model_identity".to_owned(),
                Value::Str(hex_32(&self.model_identity)),
            ),
            (
                "sha256sums_digest".to_owned(),
                Value::Str(hex_32(&self.sha256sums_digest)),
            ),
            (
                "prepass".to_owned(),
                Value::Str(self.prepass.name().to_owned()),
            ),
            ("settled".to_owned(), Value::Bool(self.settled)),
            ("task_present".to_owned(), Value::Bool(self.task.is_some())),
            (
                "task_len".to_owned(),
                self.task.map_or(Value::Null, |(l, _)| {
                    Value::Int(i64::try_from(l).unwrap_or(i64::MAX))
                }),
            ),
            (
                "task_hash".to_owned(),
                self.task
                    .map_or(Value::Null, |(_, h)| Value::Str(hex_32(&h))),
            ),
            (
                "content_len".to_owned(),
                Value::Int(i64::try_from(self.content_len).unwrap_or(i64::MAX)),
            ),
            (
                "content_hash".to_owned(),
                Value::Str(hex_32(&self.content_hash)),
            ),
            (
                "temperature_bits".to_owned(),
                Value::Str(hex_u32(self.temperature_bits)),
            ),
            (
                "abstain_below_bits".to_owned(),
                self.abstain_below_bits
                    .map_or(Value::Null, |b| Value::Str(hex_u32(b))),
            ),
            (
                "min_margin_bits".to_owned(),
                self.min_margin_bits
                    .map_or(Value::Null, |b| Value::Str(hex_u32(b))),
            ),
            (
                "all_logits_bits".to_owned(),
                Value::Array(
                    self.all_logits_bits
                        .iter()
                        .map(|&b| Value::Str(hex_u32(b)))
                        .collect(),
                ),
            ),
            (
                "question_set_key".to_owned(),
                self.question_set_key
                    .as_ref()
                    .map_or(Value::Null, |k| Value::Str(hex_32(k))),
            ),
            ("questions".to_owned(), Value::Array(qs)),
            (
                "receipt_digest".to_owned(),
                Value::Str(hex_32(&self.receipt_digest)),
            ),
        ])
    }

    /// Parse and cryptographically check self-consistency (`receipt_digest`).
    ///
    /// # Errors
    ///
    /// Refuses malformed JSON, wrong schema/version, missing fields, or digest mismatch.
    #[allow(
        clippy::too_many_lines,
        reason = "strict schema parsing and digest validation for all receipt fields"
    )]
    pub(crate) fn from_json_str(raw: &str) -> Result<Self, String> {
        let root = json::parse(raw).map_err(|e| format!("invalid receipt JSON: {e:?}"))?;
        let Value::Object(top_entries) = &root else {
            return Err("receipt root must be a JSON object".to_owned());
        };
        if top_entries.len() != RECEIPT_TOP_KEYS.len() {
            return Err(format!(
                "receipt must contain exactly {} closed keys, found {}",
                RECEIPT_TOP_KEYS.len(),
                top_entries.len()
            ));
        }
        for (k, v) in top_entries {
            if matches!(v, Value::Float(_)) {
                return Err(format!("receipt key `{k}` must not be a JSON float"));
            }
            if !RECEIPT_TOP_KEYS.contains(&k.as_str()) {
                return Err(format!("unknown receipt key `{k}` refused"));
            }
        }
        if root.get("schema").and_then(Value::as_str) != Some(SCHEMA_RECEIPT) {
            return Err(format!("receipt schema must be `{SCHEMA_RECEIPT}`"));
        }
        if root.get("version").and_then(Value::as_u64) != Some(u64::from(RECEIPT_VERSION)) {
            return Err("unsupported receipt version".to_owned());
        }
        let kind = root
            .get("kind")
            .and_then(Value::as_str)
            .and_then(ReceiptKind::parse)
            .ok_or_else(|| "invalid receipt `kind`".to_owned())?;
        let model_identity = root
            .get("model_identity")
            .and_then(Value::as_str)
            .and_then(decode_hex_32)
            .ok_or_else(|| "invalid `model_identity`".to_owned())?;
        let sha256sums_digest = root
            .get("sha256sums_digest")
            .and_then(Value::as_str)
            .and_then(decode_hex_32)
            .ok_or_else(|| "invalid `sha256sums_digest`".to_owned())?;
        let prepass = root
            .get("prepass")
            .and_then(Value::as_str)
            .and_then(Prepass::from_name)
            .ok_or_else(|| "invalid `prepass`".to_owned())?;
        let settled = match root.get("settled") {
            Some(Value::Bool(b)) => *b,
            _ => return Err("missing `settled` bool".to_owned()),
        };
        let task_present = match root.get("task_present") {
            Some(Value::Bool(b)) => *b,
            _ => return Err("missing `task_present` bool".to_owned()),
        };
        let task = if task_present {
            let l = root
                .get("task_len")
                .and_then(Value::as_u64)
                .ok_or_else(|| "missing `task_len`".to_owned())?;
            let h = root
                .get("task_hash")
                .and_then(Value::as_str)
                .and_then(decode_hex_32)
                .ok_or_else(|| "missing `task_hash`".to_owned())?;
            Some((l, h))
        } else {
            if !matches!(root.get("task_len"), Some(Value::Null))
                || !matches!(root.get("task_hash"), Some(Value::Null))
            {
                return Err(
                    "`task_len` and `task_hash` must be null when `task_present` is false"
                        .to_owned(),
                );
            }
            None
        };
        let content_len = root
            .get("content_len")
            .and_then(Value::as_u64)
            .ok_or_else(|| "missing `content_len`".to_owned())?;
        let content_hash = root
            .get("content_hash")
            .and_then(Value::as_str)
            .and_then(decode_hex_32)
            .ok_or_else(|| "missing `content_hash`".to_owned())?;
        let temperature_bits = root
            .get("temperature_bits")
            .and_then(Value::as_str)
            .and_then(decode_hex_u32)
            .ok_or_else(|| "invalid `temperature_bits`".to_owned())?;
        let parse_opt_u32 = |field: &str| -> Result<Option<u32>, String> {
            match root.get(field) {
                Some(Value::Null) => Ok(None),
                Some(Value::Str(s)) => decode_hex_u32(s)
                    .map(Some)
                    .ok_or_else(|| format!("invalid `{field}`")),
                _ => Err(format!("missing `{field}`")),
            }
        };
        let abstain_below_bits = parse_opt_u32("abstain_below_bits")?;
        let min_margin_bits = parse_opt_u32("min_margin_bits")?;

        let logits_arr = match root.get("all_logits_bits") {
            Some(Value::Array(a)) if a.len() == ALL_LOGITS => a,
            _ => return Err("`all_logits_bits` must be an array of 11 hex u32 strings".to_owned()),
        };
        let mut all_logits_bits = [0_u32; ALL_LOGITS];
        for (dst, item) in all_logits_bits.iter_mut().zip(logits_arr.iter()) {
            *dst = item
                .as_str()
                .and_then(decode_hex_u32)
                .ok_or_else(|| "invalid hex entry in `all_logits_bits`".to_owned())?;
        }
        let question_set_key = match root.get("question_set_key") {
            Some(Value::Null) => None,
            Some(Value::Str(s)) => {
                Some(decode_hex_32(s).ok_or_else(|| "invalid `question_set_key`".to_owned())?)
            }
            _ => return Err("missing `question_set_key`".to_owned()),
        };
        let Some(Value::Array(q_arr)) = root.get("questions") else {
            return Err("missing `questions` array".to_owned());
        };
        let mut questions = Vec::with_capacity(q_arr.len());
        for qv in q_arr {
            let Value::Object(q_entries) = qv else {
                return Err("receipt question entry must be a JSON object".to_owned());
            };
            if q_entries.len() != RECEIPT_QUESTION_KEYS.len() {
                return Err(format!(
                    "receipt question entry must have exactly {} closed keys, found {}",
                    RECEIPT_QUESTION_KEYS.len(),
                    q_entries.len()
                ));
            }
            for (qk, qval) in q_entries {
                if matches!(qval, Value::Float(_)) {
                    return Err(format!(
                        "receipt question key `{qk}` must not be a JSON float"
                    ));
                }
                if !RECEIPT_QUESTION_KEYS.contains(&qk.as_str()) {
                    return Err(format!("unknown receipt question key `{qk}` refused"));
                }
            }
            let qkind = qv
                .get("type")
                .and_then(Value::as_str)
                .and_then(parse_kind)
                .ok_or_else(|| "invalid question `type`".to_owned())?;
            let winner_index = qv
                .get("winner_index")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| "invalid `winner_index`".to_owned())?;
            let abstained = match qv.get("abstained") {
                Some(Value::Bool(b)) => *b,
                _ => return Err("missing question `abstained`".to_owned()),
            };
            let margin_bits = qv
                .get("margin_bits")
                .and_then(Value::as_str)
                .and_then(decode_hex_u32)
                .ok_or_else(|| "invalid `margin_bits`".to_owned())?;
            let entropy_bits = qv
                .get("entropy_bits")
                .and_then(Value::as_str)
                .and_then(decode_hex_u32)
                .ok_or_else(|| "invalid `entropy_bits`".to_owned())?;
            let expected_score_bits = match qv.get("expected_score_bits") {
                Some(Value::Null) => None,
                Some(Value::Str(s)) => Some(
                    decode_hex_u32(s).ok_or_else(|| "invalid `expected_score_bits`".to_owned())?,
                ),
                _ => return Err("missing `expected_score_bits`".to_owned()),
            };
            let parse_u32_vec = |key: &str| -> Result<Vec<u32>, String> {
                let Some(Value::Array(arr)) = qv.get(key) else {
                    return Err(format!("missing `{key}`"));
                };
                arr.iter()
                    .map(|v| {
                        v.as_str()
                            .and_then(decode_hex_u32)
                            .ok_or_else(|| format!("invalid hex in `{key}`"))
                    })
                    .collect()
            };
            let logits_bits = parse_u32_vec("logits_bits")?;
            let calibrated_logits_bits = parse_u32_vec("calibrated_logits_bits")?;
            let probabilities_bits = parse_u32_vec("probabilities_bits")?;
            if logits_bits.len() != calibrated_logits_bits.len()
                || logits_bits.len() != probabilities_bits.len()
            {
                return Err("receipt question option bit vectors differ in length".to_owned());
            }
            questions.push(ReceiptQuestion {
                kind: qkind,
                winner_index,
                abstained,
                margin_bits,
                entropy_bits,
                expected_score_bits,
                logits_bits,
                calibrated_logits_bits,
                probabilities_bits,
            });
        }
        let receipt_digest = root
            .get("receipt_digest")
            .and_then(Value::as_str)
            .and_then(decode_hex_32)
            .ok_or_else(|| "invalid `receipt_digest`".to_owned())?;

        let receipt = Self {
            kind,
            model_identity,
            sha256sums_digest,
            prepass,
            settled,
            task,
            content_len,
            content_hash,
            temperature_bits,
            abstain_below_bits,
            min_margin_bits,
            all_logits_bits,
            question_set_key,
            questions,
            receipt_digest,
        };
        if receipt.compute_digest() != receipt.receipt_digest {
            return Err("receipt_digest mismatch (receipt tampered)".to_owned());
        }
        Ok(receipt)
    }
}

/// Write a receipt atomically as an owner-only (`0600`) `O_NOFOLLOW` regular file.
///
/// Validates any existing target (refusing symlinks, non-regular files, and
/// hardlinks with `nlink != 1`) BEFORE creating or modifying any bytes, then
/// writes to an exclusive (`O_CREAT | O_EXCL`, `0600`, `O_NOFOLLOW`) sibling
/// temporary file, syncs it, and atomically renames it into place.
///
/// # Errors
///
/// Refuses symlinks, non-regular files, hardlinked targets, or write failures.
pub(crate) fn write_receipt_file(
    target_path: &Path,
    receipt: &DecisionReceipt,
) -> Result<(), String> {
    if let Ok(md) = fs::symlink_metadata(target_path) {
        if md.file_type().is_symlink() {
            return Err(format!(
                "refusing receipt path `{}`: it is a symbolic link",
                target_path.display()
            ));
        }
        if !md.is_file() {
            return Err(format!(
                "refusing receipt path `{}`: not a regular file",
                target_path.display()
            ));
        }
        #[cfg(unix)]
        if md.nlink() != 1 {
            return Err(format!(
                "refusing receipt `{}`: must be a single-link file",
                target_path.display()
            ));
        }
    }
    let parent = target_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp_path = parent.join(format!(
        ".redeye-receipt.tmp.{}.{nanos}",
        std::process::id()
    ));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        opts.mode(0o600);
        crate::mcp_proxy::no_follow(&mut opts);
    }
    let mut file = opts.open(&tmp_path).map_err(|e| {
        format!(
            "cannot create temporary receipt `{}`: {e}",
            tmp_path.display()
        )
    })?;
    let mut body = receipt.to_json_value().to_json_string();
    body.push('\n');
    let write_res = (|| -> Result<(), String> {
        file.write_all(body.as_bytes())
            .map_err(|e| format!("failed to write receipt `{}`: {e}", tmp_path.display()))?;
        file.sync_data()
            .map_err(|e| format!("failed to sync receipt `{}`: {e}", tmp_path.display()))?;
        Ok(())
    })();
    drop(file);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    if let Ok(md) = fs::symlink_metadata(target_path) {
        #[cfg(unix)]
        let bad_link = md.nlink() != 1;
        #[cfg(not(unix))]
        let bad_link = false;
        if md.file_type().is_symlink() || !md.is_file() || bad_link {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!(
                "refusing receipt path `{}`: symlink, non-regular, or hardlinked target",
                target_path.display()
            ));
        }
    }
    if let Err(e) = fs::rename(&tmp_path, target_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "cannot move receipt into `{}`: {e}",
            target_path.display()
        ));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn scan_receipt_roundtrips_and_rejects_bit_flip_and_task_none_vs_empty() {
        let id = [0x11_u8; 32];
        let sums = [0x22_u8; 32];
        let logits = [1.25_f32, -0.5, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        let r_none =
            DecisionReceipt::for_scan(id, sums, Prepass::DecodeV6, true, None, b"hello", logits);
        let r_empty = DecisionReceipt::for_scan(
            id,
            sums,
            Prepass::DecodeV6,
            true,
            Some(""),
            b"hello",
            logits,
        );
        assert_ne!(
            r_none.receipt_digest, r_empty.receipt_digest,
            "None vs Some(\"\") must differ"
        );

        let json_str = r_none.to_json_value().to_json_string();
        assert!(
            !json_str.contains("hello"),
            "receipt must contain zero raw text"
        );
        let parsed = DecisionReceipt::from_json_str(&json_str).unwrap();
        assert_eq!(parsed, r_none);

        // Flip 1 bit in a logit hex string -> must refuse digest.
        let orig_hex = hex_u32(1.25_f32.to_bits());
        let bad_hex = hex_u32(1.25_f32.to_bits() ^ 1);
        let tampered = json_str.replacen(&orig_hex, &bad_hex, 1);
        assert!(DecisionReceipt::from_json_str(&tampered).is_err());

        // P1 #5: Unknown smuggled key MUST be refused even with an intact digest.
        let smuggled = format!(
            "{},\"smuggled\":\"secret payload\"}}",
            json_str.trim_end_matches('}')
        );
        assert!(
            DecisionReceipt::from_json_str(&smuggled).is_err(),
            "receipt with extra key must be refused"
        );

        // P1 #6: Hardlinked target MUST be refused WITHOUT truncating its original bytes.
        #[cfg(unix)]
        {
            let base = std::env::temp_dir().join(format!(
                "redeye-rcpt-hardlink-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos())
            ));
            fs::create_dir_all(&base).unwrap();
            let orig = base.join("orig.txt");
            let link = base.join("rcpt.json");
            fs::write(&orig, b"PRECIOUS_ORIGINAL_DATA").unwrap();
            fs::hard_link(&orig, &link).unwrap();
            assert!(write_receipt_file(&link, &r_none).is_err());
            assert_eq!(
                fs::read(&orig).unwrap(),
                b"PRECIOUS_ORIGINAL_DATA",
                "hardlinked target must not be truncated before nlink check"
            );
            let _ = fs::remove_dir_all(&base);
        }
    }
}
