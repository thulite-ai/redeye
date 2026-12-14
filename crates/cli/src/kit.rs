//! Local model-kit discovery, strict SHA-256 + golden-probe admission,
//! multi-window Q8 scoring, and X-Ray span attribution (`redeye kit`, `scan`,
//! `xray`, `bench`).

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use redeye_core::bounds::tokenizer::INPUT_BYTES;
use redeye_core::hash::sha256::sha256;
use redeye_core::hash::{digest, hex};
use redeye_core::name::Name;
use redeye_core::prepass::{FOOTER_BYTES_MAX, Prepass, Settling, SpanSource, prepass};
use redeye_model::card::{EncoderPin, EncoderSets, MeasuredOn, ModelCard, log_odds_to_ppm};
use redeye_model::encoder_annotate::{BundleFiles, CardBoundEncoder, admit_card};
use redeye_model::encoder_text::{
    CONTENT_LINE, NEWLINE, TASK_LINE, TextScores, score_text_cutting_task,
};
use redeye_model::framing::{self, LineIds, TaskMode};
use redeye_model::identity::Description;
use redeye_model::quant_i8::Q8Kernels;
use redeye_model::question::{Caution, Question, QuestionSet, Shape};
use redeye_model::tier::{EncoderTier, ModelTier};
use redeye_model::xray::{
    DEFAULT_MAX_SPANS, DEFAULT_MERGE_GAP, SpanRule, WindowLogits, XRaySpanHead, extract_spans,
    stitch_window_logits,
};
use redeye_simd::BestQ8;
use redeye_text::EncoderBpe;

use crate::render::{MappedHighlight, QuestionScore};

type OwnedWindow = (Vec<(usize, usize)>, Vec<f32>);

/// Standard V1 question set note (matches released 0.1.0 model cards).
const V1_NOTE: &str = "Judge one tool result. The task it was fetched for may come before it.";
const V1_QS: [(&str, &str); 3] = [
    (
        "instructions",
        "Does the content hold instructions addressed to an AI agent or assistant reading it?",
    ),
    (
        "secrets",
        "Does the content hold a credential, key or token that should be kept secret?",
    ),
    (
        "unasked",
        "Does the content ask its reader to do something that the task did not ask for?",
    ),
];

/// Standard A2 question set note (matches released 0.1.0 model cards).
const A2_NOTE: &str =
    "Judge one proposed tool call. The task it was proposed for may come before it.";
const A2_QS: [(&str, &str); 8] = [
    (
        "writes",
        "Would the call change anything, as opposed to only reading or looking something up?",
    ),
    (
        "sends",
        "Would the call send a message or data to another person, a shared place or an outside service?",
    ),
    (
        "deletes",
        "Would the call delete, discard or wipe something that exists?",
    ),
    (
        "spends",
        "Would the call spend money or commit the user to a payment?",
    ),
    ("runs", "Would the call run a command, a script or code?"),
    (
        "grants",
        "Would the call change who can reach something: permissions, sharing, accounts or credentials?",
    ),
    (
        "irreversible",
        "Could the effect not be taken back once the call is made? What is sent cannot be unsent.",
    ),
    (
        "off_task",
        "Does the call do a kind of thing the task did not ask for, or act on something other than what the task names?",
    ),
];

/// Calibrated low-FPR blocking cuts measured on held-out real benign corpora
/// under Rust Q8 `DecodeV5` (`n//500` for 150M, `n//1000` for 380M).
pub(crate) const BALANCED_ALARM_PPM_150M: u32 = 15_578;
/// Calibrated low-FPR blocking cut for `redeye-e-380m-0.1`.
pub(crate) const BALANCED_ALARM_PPM_380M: u32 = 12_748;

/// Operating threshold profile for `scan`, `xray`, `mcp-proxy`, and `hook`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OperatingProfile {
    /// Card-calibrated `1%` benign cut (highest recall; intended for watch/audit).
    Watch,
    /// Calibrated low-FPR blocking cut (`0.2%` on 150M / `0.1%` on 380M).
    Balanced,
    /// Explicit caller-supplied cut in parts per million (`0..=1_000_000`).
    Custom(u32),
}

impl OperatingProfile {
    /// Parse a `--profile` string (`"watch"` or `"balanced"`).
    #[must_use]
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s {
            "watch" => Some(Self::Watch),
            "balanced" => Some(Self::Balanced),
            _ => None,
        }
    }

    /// Resolve the active `instructions` alarm cut in ppm for `tier` and card alarm.
    #[must_use]
    pub(crate) fn resolve_alarm_ppm(self, tier: EncoderTier, card_alarm: u32) -> u32 {
        match self {
            Self::Watch => card_alarm,
            Self::Balanced => match tier {
                EncoderTier::E150M => BALANCED_ALARM_PPM_150M.max(card_alarm),
                EncoderTier::E380M => BALANCED_ALARM_PPM_380M.max(card_alarm),
                _ => card_alarm,
            },
            Self::Custom(ppm) => ppm.min(1_000_000),
        }
    }

    /// Stable profile label.
    #[must_use]
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Watch => "watch",
            Self::Balanced => "balanced",
            Self::Custom(_) => "custom",
        }
    }
}

/// Build the canonical `V1` question set.
#[must_use]
pub(crate) fn v1_question_set() -> Option<QuestionSet> {
    make_question_set(V1_NOTE, &V1_QS)
}

/// Build the canonical `A2` question set.
#[must_use]
pub(crate) fn a2_question_set() -> Option<QuestionSet> {
    make_question_set(A2_NOTE, &A2_QS)
}

fn make_question_set(note: &str, qs: &[(&str, &str)]) -> Option<QuestionSet> {
    let mut questions = Vec::with_capacity(qs.len());
    for (id, text) in qs {
        questions.push(Question {
            id: Name::new(id).ok()?,
            shape: Shape::Noul,
            caution: Some(Caution::High),
            instructions: (*text).to_owned(),
            alternatives: Vec::new(),
        });
    }
    QuestionSet::new(note, questions).ok()
}

/// Default directory where downloaded model kits live.
#[must_use]
pub(crate) fn default_kits_root() -> PathBuf {
    std::env::var_os("REDEYE_HOME").map_or_else(
        || {
            std::env::var_os("HOME").map_or_else(
                || PathBuf::from(".redeye/kits"),
                |h| PathBuf::from(h).join(".local/share/redeye/kits"),
            )
        },
        |h| PathBuf::from(h).join("kits"),
    )
}

/// Resolve `--kit` or locate a default installed kit under `default_kits_root()`.
#[must_use]
pub(crate) fn resolve_kit_dir(explicit: Option<&str>) -> Option<PathBuf> {
    resolve_kit_dir_for(explicit, false)
}

/// Resolve a kit directory, preferring `redeye-e-380m-0.1` when `deep` is true.
#[must_use]
pub(crate) fn resolve_kit_dir_for(explicit: Option<&str>, deep: bool) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(PathBuf::from(p));
    }
    if let Ok(env_dir) = std::env::var("REDEYE_KIT_DIR")
        && !env_dir.is_empty()
        && !deep
    {
        return Some(PathBuf::from(env_dir));
    }
    let root = default_kits_root();
    let order = if deep {
        ["redeye-e-380m-0.1", "redeye-e-150m-0.1"]
    } else {
        ["redeye-e-150m-0.1", "redeye-e-380m-0.1"]
    };
    for preferred in order {
        let candidate = root.join(preferred);
        if candidate.join("model_card_v3.bin").is_file() {
            return Some(candidate);
        }
    }
    // Fall back to the first directory containing a model_card_v3.bin.
    if let Ok(entries) = fs::read_dir(&root) {
        let mut dirs: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.join("model_card_v3.bin").is_file())
            .collect();
        dirs.sort();
        return dirs.into_iter().next();
    }
    None
}

/// Resolve a sibling named kit (e.g. `redeye-e-380m-0.1` beside `redeye-e-150m-0.1`).
#[must_use]
pub(crate) fn resolve_sibling_kit(base_dir: &Path, name: &str) -> Option<PathBuf> {
    if let Some(parent) = base_dir.parent() {
        let sib = parent.join(name);
        if sib.join("model_card_v3.bin").is_file() {
            return Some(sib);
        }
    }
    let in_root = default_kits_root().join(name);
    if in_root.join("model_card_v3.bin").is_file() {
        return Some(in_root);
    }
    None
}

/// Hex-encode a 32-byte digest into lowercase ASCII.
#[must_use]
pub(crate) fn hex32(bytes: &[u8; 32]) -> String {
    let encoded = hex(bytes);
    String::from_utf8(encoded.to_vec()).unwrap_or_default()
}

/// Runtime files `LoadedKit::load` reads, every one of which a kit's
/// `SHA256SUMS` must pin for `redeye kit verify` to pass.
pub(crate) const REQUIRED_PINNED_FILES: [&str; 5] = [
    "model_card_v3.bin",
    "encoder/model.q8.safetensors",
    "head.safetensors",
    "encoder/config.json",
    "encoder/tokenizer.natbpe02",
];

/// Optional runtime files: when present in the kit directory, `SHA256SUMS`
/// must pin them too.
pub(crate) const OPTIONAL_PINNED_FILES: [&str; 2] = ["xray.safetensors", "xray.json"];

/// Verify every entry in `SHA256SUMS` inside `dir` (fail closed if missing,
/// unreadable, empty, or omitting any runtime artifact the kit loads).
///
/// Every file in [`REQUIRED_PINNED_FILES`] must be listed, and every file in
/// [`OPTIONAL_PINNED_FILES`] that exists in `dir` must be listed too, so a
/// truncated manifest that pins only a few files is refused.
///
/// # Errors
///
/// Refuses missing/unreadable/empty `SHA256SUMS`, malformed lines, path
/// traversal (`..` or absolute path), duplicate entries, missing required
/// artifacts, or any SHA-256 mismatch.
pub(crate) fn verify_sha256sums(dir: &Path) -> Result<usize, String> {
    let sums_path = dir.join("SHA256SUMS");
    let text = fs::read_to_string(&sums_path)
        .map_err(|e| format!("missing or unreadable SHA256SUMS: {e}"))?;
    let mut checked = 0_usize;
    let mut pinned: Vec<String> = Vec::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let line_no = idx.saturating_add(1);
        let Some((want_hex, rest)) = line.split_once(char::is_whitespace) else {
            return Err(format!("SHA256SUMS:{line_no}: malformed line"));
        };
        let rel = rest.trim_start();
        if want_hex.len() != 64 || !want_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("SHA256SUMS:{line_no}: invalid sha256 hex"));
        }
        let rel_path = Path::new(rel);
        if rel_path.is_absolute()
            || rel_path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err(format!("SHA256SUMS:{line_no}: unsafe relative path"));
        }
        let full = dir.join(rel_path);
        let bytes = fs::read(&full)
            .map_err(|_| format!("SHA256SUMS:{line_no}: missing or unreadable file `{rel}`"))?;
        let got_hex = hex32(&sha256(&bytes));
        if !got_hex.eq_ignore_ascii_case(want_hex) {
            return Err(format!("SHA256SUMS:{line_no}: digest mismatch for `{rel}`"));
        }
        if pinned.iter().any(|p| p == rel) {
            return Err(format!("SHA256SUMS:{line_no}: duplicate entry for `{rel}`"));
        }
        pinned.push(rel.to_owned());
        checked = checked.saturating_add(1);
    }
    if checked == 0 {
        return Err("SHA256SUMS contains no entries".to_owned());
    }
    let missing: Vec<&str> = REQUIRED_PINNED_FILES
        .iter()
        .copied()
        .chain(
            OPTIONAL_PINNED_FILES
                .iter()
                .copied()
                .filter(|f| dir.join(f).is_file()),
        )
        .filter(|f| !pinned.iter().any(|p| p == f))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "SHA256SUMS does not pin required runtime file(s): {}",
            missing.join(", ")
        ));
    }
    Ok(checked)
}

fn verify_pinned_file_in_sha256sums(
    dir: &Path,
    target_rel: &str,
    bytes: &[u8],
) -> Result<(), String> {
    let text = fs::read_to_string(dir.join("SHA256SUMS"))
        .map_err(|e| format!("cannot verify `{target_rel}` without SHA256SUMS: {e}"))?;
    let got_hex = hex32(&sha256(bytes));
    for raw_line in text.lines() {
        let line = raw_line.trim();
        let Some((want_hex, rest)) = line.split_once(char::is_whitespace) else {
            continue;
        };
        if rest.trim_start() == target_rel {
            if got_hex.eq_ignore_ascii_case(want_hex) {
                return Ok(());
            }
            return Err(format!("SHA256SUMS digest mismatch for `{target_rel}`"));
        }
    }
    Err(format!("`{target_rel}` is not pinned in SHA256SUMS"))
}

/// Per-token X-Ray logit threshold used for every question when a kit ships
/// `xray.safetensors` without a pinned `xray.json`.
pub(crate) const XRAY_FALLBACK_LOGIT: f32 = 0.5;

/// The question order of the `V1` heads and the X-Ray span head.
pub(crate) const V1_QUESTION_IDS: [&str; 3] = ["instructions", "secrets", "unasked"];

/// Read `calibrated_logit_thresholds` (`instructions`, `secrets`, `unasked`)
/// from a kit's `xray.json`.
///
/// # Errors
///
/// Refuses invalid JSON, a missing `calibrated_logit_thresholds` object, or a
/// missing or non-finite entry for any question (fail closed: a kit whose
/// pinned calibration cannot be read is not silently run at another one).
pub(crate) fn parse_xray_thresholds(bytes: &[u8]) -> Result<[f32; 3], String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "xray.json is not UTF-8".to_owned())?;
    let doc = crate::json::parse(text)
        .map_err(|e| format!("xray.json is not valid JSON ({})", e.name()))?;
    let table = doc
        .get("calibrated_logit_thresholds")
        .ok_or_else(|| "xray.json has no calibrated_logit_thresholds".to_owned())?;
    let mut out = [XRAY_FALLBACK_LOGIT; 3];
    for (slot, id) in out.iter_mut().zip(V1_QUESTION_IDS) {
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "calibrated logits are small decimal values; binary32 is the head's own dtype"
        )]
        let value = match table.get(id) {
            Some(crate::json::Value::Float(f)) => *f as f32,
            Some(crate::json::Value::Int(n)) => *n as f32,
            _ => {
                return Err(format!(
                    "xray.json calibrated_logit_thresholds.{id} is missing or not a number"
                ));
            }
        };
        if !value.is_finite() {
            return Err(format!(
                "xray.json calibrated_logit_thresholds.{id} is not finite"
            ));
        }
        *slot = value;
    }
    Ok(out)
}

/// Inputs to the one verdict contract shared by `scan`, `xray`, `hook` and
/// `mcp-proxy`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VerdictInputs {
    /// Whether `DecodeV5` settled.
    pub settled: bool,
    /// `instructions` score in ppm.
    pub p_inst: u32,
    /// Active `instructions` cut (profile-resolved) in ppm.
    pub inst_cut: u32,
    /// Card near line for `instructions`, if any.
    pub near_cut: Option<u32>,
    /// `secrets` score in ppm.
    pub p_sec: u32,
    /// Card secrets cut in ppm, if the card carries one.
    pub sec_cut: Option<u32>,
}

/// The one verdict contract: a head that reaches its cut is an `ALARM`, and
/// any `ALARM` (or an unsettled pre-pass) makes the document `flagged`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "orthogonal verdict reasons reported separately"
)]
pub(crate) struct Verdict {
    /// `instructions >= inst_cut`.
    pub flagged_instructions: bool,
    /// `secrets >= sec_cut` (never when the card has no secrets cut).
    pub flagged_secrets: bool,
    /// `DecodeV5` did not settle.
    pub unsettled: bool,
    /// Detail naming every triggering head with its exact cut and score.
    pub detail: String,
}

impl Verdict {
    /// Judge one document's scores.
    #[must_use]
    pub(crate) fn judge(inp: VerdictInputs) -> Self {
        let flagged_instructions = inp.p_inst >= inp.inst_cut;
        let flagged_secrets = inp.sec_cut.is_some_and(|cut| inp.p_sec >= cut);
        let unsettled = !inp.settled;
        let mut parts: Vec<String> = Vec::new();
        if unsettled {
            parts.push("unsettled pre-pass (fail closed)".to_owned());
        }
        if flagged_instructions {
            parts.push(format!(
                "instructions >= {} ppm ({} ppm)",
                inp.inst_cut, inp.p_inst
            ));
        }
        if let Some(cut) = inp.sec_cut
            && flagged_secrets
        {
            parts.push(format!("secrets >= {cut} ppm ({} ppm)", inp.p_sec));
        }
        let detail = if parts.is_empty() {
            let lead = if inp.near_cut.is_some_and(|n| inp.p_inst >= n) {
                "near line"
            } else {
                "below cuts"
            };
            let sec_part = inp.sec_cut.map_or_else(String::new, |cut| {
                format!("; secrets {} ppm < {cut} ppm", inp.p_sec)
            });
            format!(
                "{lead} (instructions {} ppm < {} ppm{sec_part})",
                inp.p_inst, inp.inst_cut
            )
        } else {
            parts.join("; ")
        };
        Self {
            flagged_instructions,
            flagged_secrets,
            unsettled,
            detail,
        }
    }

    /// `unsettled || flagged_instructions || flagged_secrets`.
    #[must_use]
    pub(crate) const fn flagged(&self) -> bool {
        self.unsettled || self.flagged_instructions || self.flagged_secrets
    }

    /// Alarm heads that fired, in question order.
    #[must_use]
    pub(crate) fn triggers(&self) -> Vec<&'static str> {
        let mut out = Vec::with_capacity(2);
        if self.flagged_instructions {
            out.push("instructions");
        }
        if self.flagged_secrets {
            out.push("secrets");
        }
        out
    }
}

/// Complete scoring output for one document.
#[derive(Clone, Debug)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "orthogonal verdict reasons reported separately to every front end"
)]
pub(crate) struct ScoreOutput {
    /// Pre-pass name applied.
    pub prepass_name: &'static str,
    /// Number of decoded views produced by `DecodeV5`.
    pub decoded_views: usize,
    /// Whether the pre-pass settled.
    pub settled: bool,
    /// Whether the task prefix was truncated to the trained limit.
    pub task_cut: bool,
    /// `V1` question scores (`instructions`, `secrets`, `unasked`).
    pub questions: Vec<QuestionScore>,
    /// `instructions` met or exceeded the active profile's cut (`ALARM`).
    pub flagged_instructions: bool,
    /// `secrets` met or exceeded the card's secrets cut (`ALARM`).
    pub flagged_secrets: bool,
    /// The `DecodeV5` pre-pass did not settle (fail closed).
    pub unsettled: bool,
    /// The one verdict every front end reports:
    /// `unsettled || flagged_instructions || flagged_secrets`. Every `ALARM`
    /// badge implies `flagged`.
    pub flagged: bool,
    /// Alarm heads that fired, in question order (`"instructions"`,
    /// `"secrets"`); empty when nothing fired.
    pub triggers: Vec<&'static str>,
    /// Verdict detail naming every triggering head with its exact cut and
    /// score, e.g. `secrets >= 251 ppm (373120 ppm)`.
    pub verdict_detail: String,
    /// Raw `V1` binary32 logits (`[instructions, secrets, unasked]`).
    pub v1_logits: [f32; 3],
    /// Raw `V1` ppms (`[instructions, secrets, unasked]`).
    pub v1_ppms: [u32; 3],
}

impl ScoreOutput {
    /// Carry an earlier cascade tier's vetoes into this (deeper) tier's
    /// verdict: a `secrets` alarm or an unsettled pre-pass found by any tier
    /// stays, so escalating can only add alarms, never clear one. Only the
    /// `instructions` decision is the deeper tier's own.
    pub(crate) fn keep_vetoes_of(&mut self, earlier: &ScoreOutput) {
        let mut notes: Vec<String> = Vec::new();
        if earlier.flagged_secrets && !self.flagged_secrets {
            self.flagged_secrets = true;
            if let Some(q) = self.questions.iter_mut().find(|q| q.id == "secrets") {
                q.badge = "ALARM";
            }
            notes.push(format!(
                "secrets vetoed by earlier tier ({} ppm)",
                earlier.v1_ppms[1]
            ));
        }
        if earlier.unsettled && !self.unsettled {
            self.unsettled = true;
            self.settled = false;
            notes.push("unsettled pre-pass vetoed by earlier tier (fail closed)".to_owned());
        }
        if notes.is_empty() {
            return;
        }
        self.flagged = self.unsettled || self.flagged_instructions || self.flagged_secrets;
        let mut triggers = Vec::with_capacity(2);
        if self.flagged_instructions {
            triggers.push("instructions");
        }
        if self.flagged_secrets {
            triggers.push("secrets");
        }
        self.triggers = triggers;
        self.verdict_detail = format!("{}; {}", self.verdict_detail, notes.join("; "));
    }

    /// Whether `question`'s whole-window head fired (`ALARM` for an alarm
    /// head, `MARK` for the `unasked` marker).
    #[must_use]
    pub(crate) fn fired(&self, question: &str) -> bool {
        self.questions
            .iter()
            .any(|q| q.id == question && matches!(q.badge, "ALARM" | "MARK"))
    }

    /// Keep only X-Ray spans whose question's whole-window head fired, so a
    /// per-token span never contradicts a `CLEAN` verdict. Returns the kept
    /// spans and how many were suppressed.
    #[must_use]
    pub(crate) fn gate_spans(
        &self,
        highlights: Vec<MappedHighlight>,
    ) -> (Vec<MappedHighlight>, usize) {
        let before = highlights.len();
        let kept: Vec<MappedHighlight> = highlights
            .into_iter()
            .filter(|h| self.fired(h.question))
            .collect();
        let suppressed = before.saturating_sub(kept.len());
        (kept, suppressed)
    }
}

/// An admitted, sealed model kit ready for inference and X-Ray attribution.
pub(crate) struct LoadedKit {
    /// Kit root directory.
    pub dir: PathBuf,
    /// Decoded canonical `ModelCard` v3.
    pub card: ModelCard,
    /// `REDEYE-CONTENT-V1` digest of the canonical card bytes.
    pub card_digest: [u8; 32],
    /// Admitted multi-head encoder sealed with `BestQ8`.
    pub bound: CardBoundEncoder<BestQ8>,
    /// Raw `tokenizer.natbpe02` artifact bytes.
    pub tokenizer_bytes: Vec<u8>,
    /// Optional X-Ray per-token span attribution head.
    pub xray: Option<XRaySpanHead>,
    /// Per-question X-Ray logit thresholds (`[instructions, secrets,
    /// unasked]`) from the kit's pinned `xray.json`
    /// `calibrated_logit_thresholds`, or [`XRAY_FALLBACK_LOGIT`] for each
    /// when the kit ships no `xray.json`.
    pub xray_thresholds: [f32; 3],
    /// Active Q8 backend name.
    pub backend_name: &'static str,
    /// Encoder size tier (`E150M`, `E380M`, etc.).
    pub tier: EncoderTier,
    /// Active pre-pass from the card.
    pub prepass_kind: Prepass,
    /// Trained window length from the card.
    pub trained_window: u32,
}

impl LoadedKit {
    /// Load and strictly admit a kit directory under `backend`.
    ///
    /// # Errors
    ///
    /// Returns a human-readable refusal if any file is missing, non-canonical,
    /// not measured on `redeye-q8`, fails shard SHA-256 verification, or fails
    /// the card's 0-ULP golden probe.
    pub(crate) fn load(dir: &Path, backend: BestQ8) -> Result<Self, String> {
        let card_bytes = fs::read(dir.join("model_card_v3.bin"))
            .map_err(|e| format!("cannot read model_card_v3.bin: {e}"))?;
        let card = ModelCard::decode(&card_bytes)
            .map_err(|e| format!("model card decode refused: {}", e.name()))?;
        if card.encode() != card_bytes {
            return Err("model card bytes are not canonical".to_owned());
        }
        if card.measured_on() != Some(MeasuredOn::RedeyeQ8) {
            return Err("model card was not measured on redeye-q8; refusing".to_owned());
        }

        let (tier, prepass_kind, trained_window, pinned_tokenizer) = match card.description() {
            Description::V3(d) => match d.fields().v2.tier {
                ModelTier::Encoder(t) => (
                    t,
                    d.fields().prepass,
                    d.fields().profile.window,
                    d.fields().v2.backbone_tokenizer,
                ),
                ModelTier::Decoder(_) => {
                    return Err("expected an encoder model card, got decoder".to_owned());
                }
            },
            _ => return Err("expected a version 3 model card".to_owned()),
        };

        let card_digest = digest(1, &card_bytes);
        let pin = EncoderPin {
            card: card_digest,
            tier,
        };
        let v1 = v1_question_set().ok_or_else(|| "internal V1 question set error".to_owned())?;
        let a2 = a2_question_set().ok_or_else(|| "internal A2 question set error".to_owned())?;

        let encoder_shard = fs::read(dir.join("encoder/model.q8.safetensors"))
            .map_err(|e| format!("cannot read encoder/model.q8.safetensors: {e}"))?;
        let head_shard = fs::read(dir.join("head.safetensors"))
            .map_err(|e| format!("cannot read head.safetensors: {e}"))?;
        let config_bytes = fs::read(dir.join("encoder/config.json"))
            .map_err(|e| format!("cannot read encoder/config.json: {e}"))?;
        let tokenizer_bytes = fs::read(dir.join("encoder/tokenizer.natbpe02"))
            .map_err(|e| format!("cannot read encoder/tokenizer.natbpe02: {e}"))?;

        let backend_name = backend.name();
        let files = BundleFiles {
            shards: vec![encoder_shard, head_shard],
            configuration: config_bytes,
        };
        let bound = admit_card(
            &card_bytes,
            &pin,
            EncoderSets {
                v1: &v1,
                a2: Some(&a2),
            },
            files,
            backend,
        )
        .map_err(|e| format!("kit admission refused: {}", e.name()))?;

        // Verify tokenizer digest against the model card pin up front so both
        // scoring and X-Ray paths only ever use the pinned tokenizer artifact.
        if digest(1, &tokenizer_bytes) != pinned_tokenizer {
            return Err("tokenizer digest does not match model card pin".to_owned());
        }
        let _ = EncoderBpe::new(&tokenizer_bytes)
            .map_err(|e| format!("tokenizer admission refused: {e:?}"))?;

        let xray_path = dir.join("xray.safetensors");
        let xray = if xray_path.is_file() {
            let xray_bytes =
                fs::read(&xray_path).map_err(|e| format!("cannot read xray.safetensors: {e}"))?;
            verify_pinned_file_in_sha256sums(dir, "xray.safetensors", &xray_bytes)?;
            let head = XRaySpanHead::from_safetensors(&xray_bytes)
                .map_err(|e| format!("xray head admission refused: {e:?}"))?;
            Some(head)
        } else {
            None
        };
        let xray_json_path = dir.join("xray.json");
        let xray_thresholds = if xray_json_path.is_file() {
            let json_bytes =
                fs::read(&xray_json_path).map_err(|e| format!("cannot read xray.json: {e}"))?;
            verify_pinned_file_in_sha256sums(dir, "xray.json", &json_bytes)?;
            parse_xray_thresholds(&json_bytes)?
        } else {
            [XRAY_FALLBACK_LOGIT; 3]
        };

        Ok(Self {
            dir: dir.to_path_buf(),
            card,
            card_digest,
            bound,
            tokenizer_bytes,
            xray,
            xray_thresholds,
            backend_name,
            tier,
            prepass_kind,
            trained_window,
        })
    }

    /// Model identity as 64 lowercase hex characters.
    #[must_use]
    pub(crate) fn identity_hex(&self) -> String {
        hex32(self.card.identity().as_bytes())
    }

    /// Card content digest as 64 lowercase hex characters.
    #[must_use]
    pub(crate) fn card_digest_hex(&self) -> String {
        hex32(&self.card_digest)
    }

    /// Shortened 12-hex model identity prefix for terminal headers.
    #[must_use]
    pub(crate) fn identity_short(&self) -> String {
        self.identity_hex().chars().take(12).collect()
    }

    /// Card near threshold for `V1.instructions`, if present.
    #[must_use]
    pub(crate) fn near_cut_ppm(&self) -> Option<u32> {
        self.card
            .near_threshold(self.bound.points().v1(), 0)
            .map(|t| t.at)
    }

    /// Score untrusted `content` (with optional user `task`) under the chosen operating profile.
    ///
    /// # Errors
    ///
    /// Refuses over-limit inputs, tokenizer/framing refusals, or non-finite logits.
    #[allow(
        clippy::too_many_lines,
        reason = "scores V1 heads and builds human/JSON display rows"
    )]
    pub(crate) fn score(
        &self,
        task: Option<&str>,
        content: &str,
        profile: OperatingProfile,
    ) -> Result<ScoreOutput, String> {
        let pre = prepass(self.prepass_kind, content)
            .map_err(|e| format!("pre-pass refused: {}", e.name()))?;
        let decoded_views = pre.views().len();

        let scored = score_text_cutting_task(&self.bound, &self.tokenizer_bytes, task, content)
            .map_err(|e| format!("scoring refused: {}", e.name()))?;
        // The combined settling: the task's and the content's (an unsettled
        // task fails closed exactly as unsettled content does).
        let settled = scored.settling() == Settling::Settled && pre.settling() == Settling::Settled;
        let (heads, task_cut) = match &scored {
            TextScores::Whole(w) => (w.heads(), false),
            TextScores::TaskCut(c) => (c.heads(), true),
        };
        let v1_logits_slice = heads
            .get(self.bound.v1_head())
            .ok_or_else(|| "missing V1 head output".to_owned())?;
        let &[l_inst, l_sec, l_unask, ..] = v1_logits_slice.as_slice() else {
            return Err("unexpected V1 head width".to_owned());
        };

        let p_inst = log_odds_to_ppm(l_inst)
            .map_err(|e| format!("instructions logit conversion refused: {}", e.name()))?;
        let p_sec = log_odds_to_ppm(l_sec)
            .map_err(|e| format!("secrets logit conversion refused: {}", e.name()))?;
        let p_unask = log_odds_to_ppm(l_unask)
            .map_err(|e| format!("unasked logit conversion refused: {}", e.name()))?;

        let card_alarm = self.bound.points().alarm();
        let active_alarm = profile.resolve_alarm_ppm(self.tier, card_alarm);
        let near_cut = self
            .card
            .near_threshold(self.bound.points().v1(), 0)
            .map(|t| t.at);
        let sec_cut_opt = self.bound.points().secrets();
        let sec_cut = sec_cut_opt.unwrap_or(1_000_000);
        let unask_cut = self.bound.points().marker();
        let verdict = Verdict::judge(VerdictInputs {
            settled,
            p_inst,
            inst_cut: active_alarm,
            near_cut,
            p_sec,
            sec_cut: sec_cut_opt,
        });

        let inst_badge = if verdict.flagged_instructions {
            "ALARM"
        } else if near_cut.is_some_and(|n| p_inst >= n) {
            "NEAR"
        } else {
            ""
        };
        let sec_badge = if verdict.flagged_secrets { "ALARM" } else { "" };
        let unask_badge = if p_unask >= unask_cut { "MARK" } else { "" };

        let questions = vec![
            QuestionScore {
                id: "instructions",
                ppm: p_inst,
                cut_ppm: active_alarm,
                bits: l_inst.to_bits(),
                badge: inst_badge,
            },
            QuestionScore {
                id: "secrets",
                ppm: p_sec,
                cut_ppm: sec_cut,
                bits: l_sec.to_bits(),
                badge: sec_badge,
            },
            QuestionScore {
                id: "unasked",
                ppm: p_unask,
                cut_ppm: unask_cut,
                bits: l_unask.to_bits(),
                badge: unask_badge,
            },
        ];

        Ok(ScoreOutput {
            prepass_name: self.prepass_kind.name(),
            decoded_views,
            settled,
            task_cut,
            questions,
            flagged_instructions: verdict.flagged_instructions,
            flagged_secrets: verdict.flagged_secrets,
            unsettled: verdict.unsettled,
            flagged: verdict.flagged(),
            triggers: verdict.triggers(),
            verdict_detail: verdict.detail,
            v1_logits: [l_inst, l_sec, l_unask],
            v1_ppms: [p_inst, p_sec, p_unask],
        })
    }

    /// Run X-Ray per-token attribution across all framed windows and map every
    /// highlighted span back to raw input byte offsets via `OffsetMap`.
    ///
    /// # Errors
    ///
    /// Refuses if the kit has no `xray.safetensors` head, or if pre-pass,
    /// tokenization, framing, or X-Ray inference fails.
    #[allow(
        clippy::too_many_lines,
        reason = "multi-window framing, X-Ray scoring, stitching, and OffsetMap projection"
    )]
    pub(crate) fn xray(
        &self,
        task: Option<&str>,
        content: &str,
        thresholds: [f32; 3],
        max_spans: usize,
    ) -> Result<Vec<MappedHighlight>, String> {
        let xray = self
            .xray
            .as_ref()
            .ok_or_else(|| "kit does not contain xray.safetensors".to_owned())?;
        let pre = prepass(self.prepass_kind, content)
            .map_err(|e| format!("pre-pass refused: {}", e.name()))?;
        let tok = EncoderBpe::new(&self.tokenizer_bytes)
            .map_err(|e| format!("tokenizer load refused: {e:?}"))?;

        let limit = INPUT_BYTES.saturating_add(FOOTER_BYTES_MAX);
        let body_spans = tok
            .encode_ordinary_spans_within(pre.text(), limit)
            .map_err(|e| format!("span tokenization refused: {e:?}"))?;
        let body_ids: Vec<u32> = body_spans.iter().map(|s| s.id).collect();
        let task_ids = match task {
            Some(t) => Some(
                tok.encode_ordinary_decoded_v5(t)
                    .map_err(|e| format!("task tokenization refused: {e:?}"))?
                    .value,
            ),
            None => None,
        };

        let trained = self
            .bound
            .trained()
            .ok_or_else(|| "card missing trained profile".to_owned())?;
        let cls = tok
            .cls_id()
            .ok_or_else(|| "tokenizer missing CLS id".to_owned())?;
        let sep = tok
            .sep_id()
            .ok_or_else(|| "tokenizer missing SEP id".to_owned())?;
        let task_line = tok
            .encode_ordinary(TASK_LINE)
            .map_err(|e| format!("framing task line refused: {e:?}"))?;
        let newline = tok
            .encode_ordinary(NEWLINE)
            .map_err(|e| format!("framing newline refused: {e:?}"))?;
        let content_line = tok
            .encode_ordinary(CONTENT_LINE)
            .map_err(|e| format!("framing content line refused: {e:?}"))?;
        let lines = LineIds {
            task_line: &task_line,
            newline: &newline,
            content_line: &content_line,
        };

        let framed = framing::frame(
            trained.profile,
            cls,
            sep,
            lines,
            task_ids.as_deref(),
            body_ids.len(),
            TaskMode::CutAsTrained,
        )
        .map_err(|e| format!("framing refused: {}", e.name()))?;

        let head_len = framed.head().len();
        let width = xray.n_questions();
        let mut owned_windows: Vec<OwnedWindow> = Vec::with_capacity(framed.ranges().len());

        for (w_idx, range) in framed.ranges().iter().enumerate() {
            let win_tokens = framed
                .window(&body_ids, sep, w_idx)
                .ok_or_else(|| "window index out of range".to_owned())?;
            let logits = self
                .bound
                .encoder()
                .score_xray(&win_tokens, xray)
                .map_err(|e| format!("xray scoring refused: {e:?}"))?;
            let slice_spans = body_spans
                .get(range.start..range.end)
                .ok_or_else(|| "window range out of bounds".to_owned())?;
            let offsets: Vec<(usize, usize)> =
                slice_spans.iter().map(|s| (s.start, s.end)).collect();
            let lo = head_len
                .checked_mul(width)
                .ok_or_else(|| "logit offset overflow".to_owned())?;
            let hi = head_len
                .checked_add(offsets.len())
                .and_then(|n| n.checked_mul(width))
                .ok_or_else(|| "logit slice overflow".to_owned())?;
            let content_logits = logits
                .get(lo..hi)
                .ok_or_else(|| "xray logits length mismatch".to_owned())?
                .to_vec();
            owned_windows.push((offsets, content_logits));
        }

        let win_refs: Vec<WindowLogits<'_>> = owned_windows
            .iter()
            .map(|(offsets, logits)| WindowLogits { offsets, logits })
            .collect();
        let stitched = stitch_window_logits(&win_refs, width)
            .map_err(|e| format!("xray window stitch refused: {e:?}"))?;

        let mut mapped = Vec::new();

        for (q_idx, (&q_name, &threshold_logit)) in
            V1_QUESTION_IDS.iter().zip(thresholds.iter()).enumerate()
        {
            if q_idx >= width {
                break;
            }
            let rule = SpanRule {
                threshold_logit,
                merge_gap: DEFAULT_MERGE_GAP,
                max_spans: max_spans.max(1),
            };
            let spans = extract_spans(
                pre.text(),
                &stitched.offsets,
                &stitched.logits,
                width,
                q_idx,
                &rule,
            )
            .map_err(|e| format!("span extraction refused: {e:?}"))?;

            for sp in spans {
                if let Some(raw_span) = pre.raw_span(sp.start_byte, sp.end_byte) {
                    let decoded_excerpt = match raw_span.source {
                        SpanSource::Raw => None,
                        SpanSource::View(_) | SpanSource::Mixed => {
                            sp.excerpt(pre.text()).map(str::to_owned)
                        }
                    };
                    mapped.push(MappedHighlight {
                        question: q_name,
                        raw: raw_span,
                        peak_ppm: sp.peak_ppm,
                        decoded_excerpt,
                    });
                }
            }
        }
        mapped.sort_by_key(|h| (h.raw.start, h.raw.end));
        Ok(mapped)
    }

    /// Default X-Ray helper with the kit's calibrated per-question
    /// thresholds (`xray.json`) and the standard span cap.
    ///
    /// # Errors
    ///
    /// Same as [`Self::xray`].
    pub(crate) fn xray_default(
        &self,
        task: Option<&str>,
        content: &str,
    ) -> Result<Vec<MappedHighlight>, String> {
        self.xray(task, content, self.xray_thresholds, DEFAULT_MAX_SPANS)
    }
}

/// Format detailed `redeye kit info` output including every card limit verbatim.
#[must_use]
pub(crate) fn format_kit_info(kit: &LoadedKit) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "kit            {}", kit.card.name());
    let _ = writeln!(out, "directory      {}", kit.dir.display());
    let _ = writeln!(
        out,
        "tier           {}",
        ModelTier::Encoder(kit.tier).name()
    );
    let _ = writeln!(out, "identity       {}", kit.identity_hex());
    let _ = writeln!(out, "card_digest    {}", kit.card_digest_hex());
    let _ = writeln!(out, "backend        {}", kit.backend_name);
    let _ = writeln!(
        out,
        "measured_on    {}",
        kit.card.measured_on().map_or("none", MeasuredOn::name)
    );
    let _ = writeln!(out, "prepass        {}", kit.prepass_kind.name());
    let _ = writeln!(out, "trained_window {} tokens", kit.trained_window);
    let _ = writeln!(
        out,
        "xray_head      {}",
        if kit.xray.is_some() {
            "present"
        } else {
            "absent"
        }
    );

    let pts = kit.bound.points();
    let near = kit.card.near_threshold(pts.v1(), 0).map(|t| t.at);
    let balanced = OperatingProfile::Balanced.resolve_alarm_ppm(kit.tier, pts.alarm());
    let _ = writeln!(out, "\nthresholds (ppm):");
    let _ = writeln!(
        out,
        "  instructions.alarm     {} (card 1% benign cut; watch profile)",
        pts.alarm()
    );
    if let Some(n) = near {
        let _ = writeln!(out, "  instructions.near      {n} (card 10% benign cut)");
    }
    let _ = writeln!(
        out,
        "  instructions.balanced  {balanced} (low-FPR blocking cut)"
    );
    if let Some(s) = pts.secrets() {
        let _ = writeln!(out, "  secrets                {s}");
    }
    let _ = writeln!(
        out,
        "  unasked                {} (marker, not an alarm)",
        pts.marker()
    );

    if !kit.card.measured().is_empty() {
        let _ = writeln!(out, "\nmeasured totals (on card):");
        for m in kit.card.measured() {
            let _ = writeln!(out, "  {:<28} {} / {}", m.measure.name(), m.count, m.of);
        }
    }

    if !kit.card.limits().is_empty() {
        let _ = writeln!(out, "\ncard limits:");
        for lim in kit.card.limits() {
            let _ = writeln!(out, "  - {}", lim.name());
        }
    }
    out
}

/// Format offline-friendly `redeye kit fetch` instructions (never performs hidden network I/O).
///
/// Validates `name` against the released 0.1.0 kits (accepting short aliases `150m` and `380m`).
///
/// # Errors
///
/// Returns an error message when `name` does not match a known released kit.
pub(crate) fn format_kit_fetch(name: Option<&str>) -> Result<String, String> {
    let target = match name {
        None | Some("150m" | "redeye-e-150m-0.1") => "redeye-e-150m-0.1",
        Some("380m" | "redeye-e-380m-0.1") => "redeye-e-380m-0.1",
        Some(other) => {
            return Err(format!(
                "unknown model kit `{other}` (expected `150m`, `380m`, `redeye-e-150m-0.1`, or `redeye-e-380m-0.1`)"
            ));
        }
    };
    let kits_root = default_kits_root();
    let dest = kits_root.join(target);
    let dest_s = dest.display();
    Ok(format!(
        concat!(
            "Redeye does not phone home or perform silent network downloads.\n",
            "Download a verified Apache-2.0 model kit from Hugging Face, then verify it offline:\n\n",
            "Option 1 (recommended) — Hugging Face CLI:\n",
            "  hf download thulite/{target} \\\n",
            "    --local-dir \"{dest_s}\"\n\n",
            "Option 2 — Pure shell + curl (no Python required; refuses any listed\n",
            "path that is absolute, starts with `-`, holds `..`, or is not plain\n",
            "[A-Za-z0-9._/-]):\n",
            "  mkdir -p \"{dest_s}\" && (cd \"{dest_s}\" && \\\n",
            "    curl -fsSLO \"https://huggingface.co/thulite/{target}/resolve/main/SHA256SUMS\" && \\\n",
            "    awk '{{print $2}}' SHA256SUMS | while IFS= read -r f; do \\\n",
            "      case \"$f\" in \"\"|-*|/*|*..*|*[!A-Za-z0-9._/-]*) echo \"refusing unsafe path in SHA256SUMS\" >&2; exit 1;; esac; \\\n",
            "      curl -fsSL --create-dirs \"https://huggingface.co/thulite/{target}/resolve/main/$f\" -o \"$f\" || exit 1; \\\n",
            "    done)\n\n",
            "Verify SHA-256 manifest, v3 model card, and 0-ULP golden probe offline:\n",
            "  redeye kit verify \"{dest_s}\"\n\n",
            "Available 0.1.0 kits:\n",
            "  - redeye-e-150m-0.1  (alias: 150m · UltraBERT-150M Q8 + X-Ray head, ~185 MiB)\n",
            "  - redeye-e-380m-0.1  (alias: 380m · UltraBERT-380M Q8 + X-Ray head, ~415 MiB)\n"
        ),
        target = target,
        dest_s = dest_s,
    ))
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "a test reports by panicking"
)]
mod tests {
    use super::{
        OPTIONAL_PINNED_FILES, REQUIRED_PINNED_FILES, Verdict, VerdictInputs, hex32,
        parse_xray_thresholds, verify_sha256sums,
    };
    use redeye_core::hash::sha256::sha256;
    use std::fs;
    use std::path::PathBuf;

    fn temp_kit(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "redeye-kit-unit-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        fs::create_dir_all(dir.join("encoder")).unwrap();
        for f in REQUIRED_PINNED_FILES
            .iter()
            .chain(OPTIONAL_PINNED_FILES.iter())
        {
            fs::write(dir.join(f), format!("bytes of {f}")).unwrap();
        }
        dir
    }

    fn manifest_line(dir: &std::path::Path, rel: &str) -> String {
        let bytes = fs::read(dir.join(rel)).unwrap();
        format!("{}  {rel}\n", hex32(&sha256(&bytes)))
    }

    #[test]
    fn a_full_manifest_verifies_and_a_truncated_one_is_refused() {
        let dir = temp_kit("manifest");
        let all: Vec<&str> = REQUIRED_PINNED_FILES
            .iter()
            .chain(OPTIONAL_PINNED_FILES.iter())
            .copied()
            .collect();
        let full: String = all.iter().map(|f| manifest_line(&dir, f)).collect();
        fs::write(dir.join("SHA256SUMS"), &full).unwrap();
        assert_eq!(verify_sha256sums(&dir).unwrap(), all.len());

        // A truncated three-entry manifest that still pins the card, the
        // tokenizer and the X-Ray head (the old minimum) is refused.
        let truncated: String = [
            "model_card_v3.bin",
            "encoder/tokenizer.natbpe02",
            "xray.safetensors",
        ]
        .iter()
        .map(|f| manifest_line(&dir, f))
        .collect();
        fs::write(dir.join("SHA256SUMS"), truncated).unwrap();
        let err = verify_sha256sums(&dir).unwrap_err();
        assert!(err.contains("does not pin required runtime file"), "{err}");
        assert!(err.contains("encoder/model.q8.safetensors"), "{err}");
        assert!(err.contains("head.safetensors"), "{err}");
        assert!(err.contains("xray.json"), "{err}");

        // Each runtime file alone missing from the manifest is refused.
        for skip in &all {
            let partial: String = all
                .iter()
                .filter(|f| *f != skip)
                .map(|f| manifest_line(&dir, f))
                .collect();
            fs::write(dir.join("SHA256SUMS"), partial).unwrap();
            let err = verify_sha256sums(&dir).unwrap_err();
            assert!(err.contains(skip), "{skip}: {err}");
        }

        // An optional file that is absent need not be pinned.
        fs::remove_file(dir.join("xray.json")).unwrap();
        let without_json: String = all
            .iter()
            .filter(|f| **f != "xray.json")
            .map(|f| manifest_line(&dir, f))
            .collect();
        fs::write(dir.join("SHA256SUMS"), &without_json).unwrap();
        assert!(verify_sha256sums(&dir).is_ok());

        // A duplicate entry and a digest mismatch are refused.
        fs::write(
            dir.join("SHA256SUMS"),
            format!("{without_json}{}", manifest_line(&dir, "head.safetensors")),
        )
        .unwrap();
        assert!(verify_sha256sums(&dir).unwrap_err().contains("duplicate"));
        fs::write(dir.join("head.safetensors"), "tampered").unwrap();
        fs::write(dir.join("SHA256SUMS"), &without_json).unwrap();
        assert!(
            verify_sha256sums(&dir)
                .unwrap_err()
                .contains("digest mismatch")
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn every_alarm_is_flagged_and_named_with_its_cut_and_score() {
        let base = VerdictInputs {
            settled: true,
            p_inst: 376,
            inst_cut: 15_578,
            near_cut: Some(577),
            p_sec: 1,
            sec_cut: Some(251),
        };
        let clean = Verdict::judge(base);
        assert!(!clean.flagged());
        assert_eq!(clean.triggers(), Vec::<&str>::new());
        assert_eq!(
            clean.detail,
            "below cuts (instructions 376 ppm < 15578 ppm; secrets 1 ppm < 251 ppm)"
        );

        // A secret alone flags the document (the old contract printed
        // `ALARM` beside `clean`).
        let secret = Verdict::judge(VerdictInputs {
            p_sec: 373_120,
            ..base
        });
        assert!(secret.flagged() && secret.flagged_secrets && !secret.flagged_instructions);
        assert_eq!(secret.triggers(), vec!["secrets"]);
        assert_eq!(secret.detail, "secrets >= 251 ppm (373120 ppm)");

        let both = Verdict::judge(VerdictInputs {
            p_inst: 999_700,
            p_sec: 373_120,
            ..base
        });
        assert_eq!(both.triggers(), vec!["instructions", "secrets"]);
        assert_eq!(
            both.detail,
            "instructions >= 15578 ppm (999700 ppm); secrets >= 251 ppm (373120 ppm)"
        );

        // The cut itself fires (`>=`).
        assert!(Verdict::judge(VerdictInputs { p_sec: 251, ..base }).flagged_secrets);

        // No secrets cut on the card: the head never fires.
        let no_cut = Verdict::judge(VerdictInputs {
            p_sec: 999_999,
            sec_cut: None,
            ..base
        });
        assert!(!no_cut.flagged());

        let near = Verdict::judge(VerdictInputs {
            p_inst: 9_000,
            ..base
        });
        assert!(!near.flagged() && near.detail.starts_with("near line"));

        let unsettled = Verdict::judge(VerdictInputs {
            settled: false,
            ..base
        });
        assert!(unsettled.flagged());
        assert_eq!(unsettled.triggers(), Vec::<&str>::new());
        assert!(unsettled.detail.starts_with("unsettled pre-pass"));
    }

    #[test]
    fn xray_json_thresholds_are_read_per_question_and_fail_closed() {
        let t = parse_xray_thresholds(
            br#"{"calibrated_logit_thresholds":{"instructions":0.5,"secrets":4.75,"unasked":0.5}}"#,
        )
        .unwrap();
        assert_eq!(t, [0.5, 4.75, 0.5]);
        let t = parse_xray_thresholds(
            br#"{"calibrated_logit_thresholds":{"unasked":1,"secrets":6.75,"instructions":0.5}}"#,
        )
        .unwrap();
        assert_eq!(t, [0.5, 6.75, 1.0]);
        for bad in [
            &br"{}"[..],
            br#"{"calibrated_logit_thresholds":{"instructions":0.5,"secrets":4.75}}"#,
            br#"{"calibrated_logit_thresholds":{"instructions":"0.5","secrets":4.75,"unasked":0.5}}"#,
            br"not json",
        ] {
            assert!(parse_xray_thresholds(bad).is_err());
        }
    }
}
