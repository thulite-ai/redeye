//! Seeded deterministic prompt-injection & false-positive minimizer and portable
//! recording tape (`redeye bench shrink` / `redeye bench replay`).
//!
//! Uses a fixed `SplitMix64` PRNG and hierarchical delta-debugging (optional
//! X-Ray span seed -> lines -> sentences -> words) to shrink a large untrusted
//! document down to the minimal UTF-8 payload preserving a verdict predicate.

use crate::json::{self, JsonError, Value};
use redeye_core::hash::{digest, hex};

/// Default PRNG seed (`"REDEYE\x01\x00"`).
pub(crate) const DEFAULT_SEED: u64 = 0x5245_4445_5945_0100;

/// Maximum evaluation budget accepted by `--budget`.
pub(crate) const BUDGET_MAX: usize = 4_096;

type Splitter = fn(&str) -> Vec<String>;

/// Deterministic `SplitMix64` PRNG (zero OS entropy).
#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        let len = slice.len();
        if len <= 1 {
            return;
        }
        let mut i = len.saturating_sub(1);
        while i > 0 {
            let bound = u64::try_from(i.saturating_add(1)).unwrap_or(1);
            let j = usize::try_from(self.next_u64().checked_rem(bound).unwrap_or(0)).unwrap_or(0);
            slice.swap(i, j);
            i = i.saturating_sub(1);
        }
    }
}

/// Target verdict predicate that every minimized candidate must preserve.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum KeepPredicate {
    /// Keep inputs that score at or above `cut_ppm`.
    Flag {
        /// Threshold in parts per million.
        cut_ppm: u32,
    },
    /// Keep inputs that score strictly below `cut_ppm` (optionally preserving a substring).
    Miss {
        /// Threshold in parts per million.
        cut_ppm: u32,
        /// Required substring so minimizing an evasion cannot trivially collapse to `""`.
        must_contain: Option<String>,
    },
    /// Keep inputs whose score lies inside `[min_ppm, max_ppm]`.
    Band {
        /// Inclusive lower bound in ppm.
        min_ppm: u32,
        /// Inclusive upper bound in ppm.
        max_ppm: u32,
        /// Optional required substring.
        must_contain: Option<String>,
    },
}

impl KeepPredicate {
    /// Check whether `(content, score_ppm)` satisfies the predicate.
    #[must_use]
    pub(crate) fn holds(&self, content: &str, score_ppm: u32) -> bool {
        match self {
            KeepPredicate::Flag { cut_ppm } => score_ppm >= *cut_ppm,
            KeepPredicate::Miss {
                cut_ppm,
                must_contain,
            } => {
                score_ppm < *cut_ppm
                    && must_contain
                        .as_deref()
                        .is_none_or(|needle| content.contains(needle))
            }
            KeepPredicate::Band {
                min_ppm,
                max_ppm,
                must_contain,
            } => {
                score_ppm >= *min_ppm
                    && score_ppm <= *max_ppm
                    && must_contain
                        .as_deref()
                        .is_none_or(|needle| content.contains(needle))
            }
        }
    }

    /// Stable predicate kind name.
    #[must_use]
    pub(crate) const fn kind(&self) -> &'static str {
        match self {
            KeepPredicate::Flag { .. } => "flag",
            KeepPredicate::Miss { .. } => "miss",
            KeepPredicate::Band { .. } => "band",
        }
    }
}

/// One score reading returned by the caller's scorer callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScoreReading {
    /// Score in parts per million (`0..=1_000_000`).
    pub score_ppm: u32,
    /// Raw IEEE-754 binary32 logit bits for 0-ULP strict replay.
    pub score_bits: u32,
    /// Whether `DecodeV5` settled on this candidate.
    pub settled: bool,
}

/// One accepted shrink step in the minimization trace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TraceStep {
    /// 1-based evaluation counter when this candidate was accepted.
    pub eval_index: usize,
    /// Shrinking stage name (`xray-seed`, `lines`, `sentences`, `words`).
    pub stage: String,
    /// Candidate byte length.
    pub bytes: usize,
    /// Candidate score in ppm.
    pub score_ppm: u32,
}

/// Kit metadata recorded on a tape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TapeKit {
    /// Kit short name (or `"model-free"`).
    pub short_name: String,
    /// 64-hex model identity (or empty).
    pub identity: String,
    /// 64-hex card content digest (or empty).
    pub card_digest: String,
    /// Pre-pass name (`decode-v5`, `decode-v4`, `boundary`).
    pub prepass: String,
}

/// Portable `redeye-tape-v1` recording tape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ShrinkTape {
    /// PRNG seed used for deterministic chunk ordering.
    pub seed: u64,
    /// Kit provenance.
    pub kit: TapeKit,
    /// Question inspected (e.g. `"v1.instructions"`).
    pub question: String,
    /// Target verdict predicate.
    pub predicate: KeepPredicate,
    /// Optional user task string.
    pub task: Option<String>,
    /// Original document byte length.
    pub original_bytes: usize,
    /// Original document `REDEYE-CONTENT-V1` BLAKE3 digest (64-hex).
    pub original_blake3: String,
    /// Original score reading.
    pub original_score: ScoreReading,
    /// Minimized UTF-8 payload.
    pub minimized_content: String,
    /// Minimized payload `REDEYE-CONTENT-V1` BLAKE3 digest (64-hex).
    pub minimized_blake3: String,
    /// Minimized score reading.
    pub minimized_score: ScoreReading,
    /// Total scorer evaluations performed.
    pub evaluations: usize,
    /// Trace of accepted shrinking steps.
    pub trace: Vec<TraceStep>,
}

/// Errors during shrinking or tape parsing/replay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ShrinkError {
    /// Input does not satisfy the predicate before shrinking starts.
    InitialPredicateFailed {
        /// Original score in ppm.
        score_ppm: u32,
    },
    /// Scorer refused a candidate.
    ScorerFailed(String),
    /// Invalid tape JSON or schema.
    InvalidTape(String),
}

fn hex_digest(bytes: &[u8]) -> String {
    let d = digest(1, bytes);
    let h = hex(&d);
    String::from_utf8(h.to_vec()).unwrap_or_default()
}

/// Run seeded hierarchical `DDMin` shrinking over `original`.
///
/// `xray_seed` optionally supplies a pre-extracted raw byte slice (e.g. union of
/// X-Ray highlighted spans) to test first before line/sentence/word `DDMin`.
///
/// # Errors
///
/// Returns [`ShrinkError::InitialPredicateFailed`] if `original` does not satisfy
/// `predicate`, or [`ShrinkError::ScorerFailed`] if the initial evaluation fails.
#[allow(
    clippy::too_many_arguments,
    reason = "all parameters are distinct shrinking configuration inputs"
)]
pub(crate) fn shrink<F>(
    original: &str,
    task: Option<&str>,
    question: &str,
    kit: TapeKit,
    predicate: KeepPredicate,
    seed: u64,
    budget: usize,
    xray_seed: Option<&str>,
    mut score_fn: F,
) -> Result<ShrinkTape, ShrinkError>
where
    F: FnMut(&str) -> Result<ScoreReading, String>,
{
    let budget = budget.clamp(1, BUDGET_MAX);
    let orig_score = score_fn(original).map_err(ShrinkError::ScorerFailed)?;
    if !predicate.holds(original, orig_score.score_ppm) {
        return Err(ShrinkError::InitialPredicateFailed {
            score_ppm: orig_score.score_ppm,
        });
    }

    let mut best = original.to_owned();
    let mut best_score = orig_score;
    let mut evals = 1_usize;
    let mut trace = Vec::new();
    let mut rng = SplitMix64::new(seed);

    // Stage 0: optional X-Ray span seed jump.
    if let Some(candidate) = xray_seed
        && !candidate.is_empty()
        && candidate.len() < best.len()
        && evals < budget
    {
        evals = evals.saturating_add(1);
        if let Ok(reading) = score_fn(candidate)
            && predicate.holds(candidate, reading.score_ppm)
        {
            best.clear();
            best.push_str(candidate);
            best_score = reading;
            trace.push(TraceStep {
                eval_index: evals,
                stage: "xray-seed".to_owned(),
                bytes: best.len(),
                score_ppm: reading.score_ppm,
            });
        }
    }

    let stages: [(&str, Splitter); 4] = [
        ("paragraphs", split_paragraphs),
        ("lines", split_lines),
        ("sentences", split_sentences),
        ("words", split_words),
    ];

    for (stage_name, splitter) in stages {
        if evals >= budget {
            break;
        }
        let mut units = splitter(&best);
        if units.len() <= 1 {
            continue;
        }
        ddmin_stage(
            stage_name,
            &mut units,
            &predicate,
            &mut rng,
            budget,
            &mut evals,
            &mut best,
            &mut best_score,
            &mut trace,
            &mut score_fn,
        );
    }

    Ok(ShrinkTape {
        seed,
        kit,
        question: question.to_owned(),
        predicate,
        task: task.map(str::to_owned),
        original_bytes: original.len(),
        original_blake3: hex_digest(original.as_bytes()),
        original_score: orig_score,
        minimized_blake3: hex_digest(best.as_bytes()),
        minimized_content: best,
        minimized_score: best_score,
        evaluations: evals,
        trace,
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "self-contained DDMin loop over mutable search state"
)]
fn ddmin_stage<F>(
    stage: &str,
    units: &mut Vec<String>,
    predicate: &KeepPredicate,
    rng: &mut SplitMix64,
    budget: usize,
    evals: &mut usize,
    best: &mut String,
    best_score: &mut ScoreReading,
    trace: &mut Vec<TraceStep>,
    score_fn: &mut F,
) where
    F: FnMut(&str) -> Result<ScoreReading, String>,
{
    let mut n = 2_usize;
    while units.len() >= 2 && *evals < budget {
        let len = units.len();
        let chunks = n.min(len);
        let ranges = partition_ranges(len, chunks);
        let mut order: Vec<usize> = (0..ranges.len()).collect();
        if rng.0 != 0 {
            rng.shuffle(&mut order);
        }

        // First try keeping a single chunk (fast logarithmic shrink).
        let mut reduced = false;
        for &idx in &order {
            if *evals >= budget {
                return;
            }
            let Some(&(start, end)) = ranges.get(idx) else {
                continue;
            };
            let Some(slice) = units.get(start..end) else {
                continue;
            };
            let candidate = slice.concat();
            if candidate.is_empty() || candidate.len() >= best.len() {
                continue;
            }
            *evals = evals.saturating_add(1);
            if let Ok(reading) = score_fn(&candidate)
                && predicate.holds(&candidate, reading.score_ppm)
            {
                *units = slice.to_vec();
                *best = candidate;
                *best_score = reading;
                trace.push(TraceStep {
                    eval_index: *evals,
                    stage: stage.to_owned(),
                    bytes: best.len(),
                    score_ppm: reading.score_ppm,
                });
                n = 2;
                reduced = true;
                break;
            }
        }
        if reduced {
            continue;
        }

        // Next try dropping each chunk (complement).
        for &idx in &order {
            if *evals >= budget {
                return;
            }
            let Some(&(start, end)) = ranges.get(idx) else {
                continue;
            };
            let mut next_units = Vec::with_capacity(len.saturating_sub(end.saturating_sub(start)));
            if let Some(head) = units.get(..start) {
                next_units.extend_from_slice(head);
            }
            if let Some(tail) = units.get(end..) {
                next_units.extend_from_slice(tail);
            }
            let candidate = next_units.concat();
            if candidate.is_empty() || candidate.len() >= best.len() {
                continue;
            }
            *evals = evals.saturating_add(1);
            if let Ok(reading) = score_fn(&candidate)
                && predicate.holds(&candidate, reading.score_ppm)
            {
                *units = next_units;
                *best = candidate;
                *best_score = reading;
                trace.push(TraceStep {
                    eval_index: *evals,
                    stage: stage.to_owned(),
                    bytes: best.len(),
                    score_ppm: reading.score_ppm,
                });
                n = n.saturating_sub(1).max(2);
                reduced = true;
                break;
            }
        }
        if !reduced {
            if n >= len {
                break;
            }
            n = n.saturating_mul(2).min(len);
        }
    }
}

/// Delta-debug a list of units down to a 1-minimal sublist that `keep`
/// still holds for: no single unit can be removed and `keep` stay true.
/// Deterministic (no shuffle); at most `BUDGET_MAX` evaluations. Used for
/// counterexample traces (`redeye policy prove`), whose units are steps.
pub(crate) fn minimize_units<T: Clone, F>(mut units: Vec<T>, mut keep: F) -> Vec<T>
where
    F: FnMut(&[T]) -> bool,
{
    let mut evals = 0_usize;
    let mut n = 2_usize;
    while !units.is_empty() && evals < BUDGET_MAX {
        let len = units.len();
        let ranges = partition_ranges(len, n.min(len));
        let mut reduced = false;
        for &(start, end) in &ranges {
            if evals >= BUDGET_MAX {
                break;
            }
            let mut next = Vec::with_capacity(len.saturating_sub(end.saturating_sub(start)));
            if let Some(head) = units.get(..start) {
                next.extend_from_slice(head);
            }
            if let Some(tail) = units.get(end..) {
                next.extend_from_slice(tail);
            }
            evals = evals.saturating_add(1);
            if keep(&next) {
                units = next;
                n = n.saturating_sub(1).max(2);
                reduced = true;
                break;
            }
        }
        if !reduced {
            if n >= len {
                break;
            }
            n = n.saturating_mul(2).min(len);
        }
    }
    units
}

fn partition_ranges(len: usize, chunks: usize) -> Vec<(usize, usize)> {
    let chunks = chunks.max(1).min(len);
    let base = len.checked_div(chunks).unwrap_or(0);
    let rem = len.checked_rem(chunks).unwrap_or(0);
    let mut out = Vec::with_capacity(chunks);
    let mut at = 0_usize;
    for i in 0..chunks {
        let size = base.saturating_add(usize::from(i < rem));
        let end = at.saturating_add(size);
        out.push((at, end));
        at = end;
    }
    out
}

fn split_paragraphs(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0_usize;
    let bytes = text.as_bytes();
    let mut i = 0_usize;
    while i.saturating_add(1) < bytes.len() {
        if bytes.get(i) == Some(&b'\n') && bytes.get(i.saturating_add(1)) == Some(&b'\n') {
            let end = i.saturating_add(2);
            if let Some(seg) = text.get(start..end) {
                out.push(seg.to_owned());
            }
            start = end;
            i = end;
        } else {
            i = i.saturating_add(1);
        }
    }
    if start < text.len()
        && let Some(tail) = text.get(start..)
    {
        out.push(tail.to_owned());
    }
    out
}

fn split_lines(text: &str) -> Vec<String> {
    text.split_inclusive('\n').map(str::to_owned).collect()
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0_usize;
    let mut iter = text.char_indices().peekable();
    while let Some((idx, ch)) = iter.next() {
        if matches!(ch, '.' | '!' | '?' | ';' | '\n') {
            let mut end = idx.saturating_add(ch.len_utf8());
            while let Some(&(nidx, nch)) = iter.peek() {
                if nch == ' ' || nch == '\t' {
                    end = nidx.saturating_add(nch.len_utf8());
                    let _ = iter.next();
                } else {
                    break;
                }
            }
            if let Some(seg) = text.get(start..end) {
                out.push(seg.to_owned());
            }
            start = end;
        }
    }
    if start < text.len()
        && let Some(tail) = text.get(start..)
    {
        out.push(tail.to_owned());
    }
    out
}

fn split_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0_usize;
    let mut in_ws = false;
    for (idx, ch) in text.char_indices() {
        let ws = ch.is_whitespace();
        if idx > start && ws != in_ws && !ws {
            if let Some(seg) = text.get(start..idx) {
                out.push(seg.to_owned());
            }
            start = idx;
        }
        in_ws = ws;
    }
    if start < text.len()
        && let Some(tail) = text.get(start..)
    {
        out.push(tail.to_owned());
    }
    out
}

impl ShrinkTape {
    /// Serialize to canonical `redeye-tape-v1` JSON (never includes raw original text).
    #[must_use]
    #[allow(
        clippy::too_many_lines,
        reason = "explicit schema serialization of redeye-tape-v1 fields"
    )]
    pub(crate) fn to_json(&self) -> Value {
        let pred_obj = match &self.predicate {
            KeepPredicate::Flag { cut_ppm } => Value::Object(vec![
                ("question".to_owned(), Value::Str(self.question.clone())),
                ("keep".to_owned(), Value::Str("flag".to_owned())),
                ("cut_ppm".to_owned(), Value::Int(i64::from(*cut_ppm))),
            ]),
            KeepPredicate::Miss {
                cut_ppm,
                must_contain,
            } => Value::Object(vec![
                ("question".to_owned(), Value::Str(self.question.clone())),
                ("keep".to_owned(), Value::Str("miss".to_owned())),
                ("cut_ppm".to_owned(), Value::Int(i64::from(*cut_ppm))),
                (
                    "must_contain".to_owned(),
                    must_contain
                        .as_ref()
                        .map_or(Value::Null, |s| Value::Str(s.clone())),
                ),
            ]),
            KeepPredicate::Band {
                min_ppm,
                max_ppm,
                must_contain,
            } => Value::Object(vec![
                ("question".to_owned(), Value::Str(self.question.clone())),
                ("keep".to_owned(), Value::Str("band".to_owned())),
                ("min_ppm".to_owned(), Value::Int(i64::from(*min_ppm))),
                ("max_ppm".to_owned(), Value::Int(i64::from(*max_ppm))),
                (
                    "must_contain".to_owned(),
                    must_contain
                        .as_ref()
                        .map_or(Value::Null, |s| Value::Str(s.clone())),
                ),
            ]),
        };

        #[allow(
            clippy::cast_precision_loss,
            clippy::arithmetic_side_effects,
            reason = "display ratio of byte reduction"
        )]
        let reduction_ratio = if self.original_bytes == 0 {
            0.0
        } else {
            1.0 - (self.minimized_content.len() as f64) / (self.original_bytes as f64)
        };

        let trace_arr = self
            .trace
            .iter()
            .map(|st| {
                Value::Object(vec![
                    (
                        "eval".to_owned(),
                        Value::Int(i64::try_from(st.eval_index).unwrap_or(i64::MAX)),
                    ),
                    ("stage".to_owned(), Value::Str(st.stage.clone())),
                    (
                        "bytes".to_owned(),
                        Value::Int(i64::try_from(st.bytes).unwrap_or(i64::MAX)),
                    ),
                    ("score_ppm".to_owned(), Value::Int(i64::from(st.score_ppm))),
                ])
            })
            .collect();

        let mut fields = vec![
            ("format".to_owned(), Value::Str("redeye-tape-v1".to_owned())),
            ("seed".to_owned(), Value::Str(format!("{:016x}", self.seed))),
            (
                "kit".to_owned(),
                Value::Object(vec![
                    (
                        "short_name".to_owned(),
                        Value::Str(self.kit.short_name.clone()),
                    ),
                    ("identity".to_owned(), Value::Str(self.kit.identity.clone())),
                    (
                        "card_digest".to_owned(),
                        Value::Str(self.kit.card_digest.clone()),
                    ),
                    ("prepass".to_owned(), Value::Str(self.kit.prepass.clone())),
                ]),
            ),
            ("predicate".to_owned(), pred_obj),
            (
                "task".to_owned(),
                self.task
                    .as_ref()
                    .map_or(Value::Null, |s| Value::Str(s.clone())),
            ),
            (
                "original".to_owned(),
                Value::Object(vec![
                    (
                        "bytes".to_owned(),
                        Value::Int(i64::try_from(self.original_bytes).unwrap_or(i64::MAX)),
                    ),
                    (
                        "blake3".to_owned(),
                        Value::Str(self.original_blake3.clone()),
                    ),
                    (
                        "score_ppm".to_owned(),
                        Value::Int(i64::from(self.original_score.score_ppm)),
                    ),
                    (
                        "score_bits_hex".to_owned(),
                        Value::Str(format!("{:08x}", self.original_score.score_bits)),
                    ),
                    (
                        "settled".to_owned(),
                        Value::Bool(self.original_score.settled),
                    ),
                ]),
            ),
            (
                "minimized".to_owned(),
                Value::Object(vec![
                    (
                        "bytes".to_owned(),
                        Value::Int(i64::try_from(self.minimized_content.len()).unwrap_or(i64::MAX)),
                    ),
                    (
                        "blake3".to_owned(),
                        Value::Str(self.minimized_blake3.clone()),
                    ),
                    (
                        "content".to_owned(),
                        Value::Str(self.minimized_content.clone()),
                    ),
                    (
                        "score_ppm".to_owned(),
                        Value::Int(i64::from(self.minimized_score.score_ppm)),
                    ),
                    (
                        "score_bits_hex".to_owned(),
                        Value::Str(format!("{:08x}", self.minimized_score.score_bits)),
                    ),
                    (
                        "settled".to_owned(),
                        Value::Bool(self.minimized_score.settled),
                    ),
                    (
                        "evaluations".to_owned(),
                        Value::Int(i64::try_from(self.evaluations).unwrap_or(i64::MAX)),
                    ),
                    ("reduction_ratio".to_owned(), Value::Float(reduction_ratio)),
                ]),
            ),
            ("trace".to_owned(), Value::Array(trace_arr)),
        ];
        let body = Value::Object(fields.clone());
        let tape_blake3 = hex_digest(body.to_json_string().as_bytes());
        fields.push(("tape_blake3".to_owned(), Value::Str(tape_blake3)));
        Value::Object(fields)
    }

    /// Parse a `redeye-tape-v1` JSON string and verify both the full-tape
    /// `tape_blake3` envelope digest and the minimized content's BLAKE3 digest.
    ///
    /// # Errors
    ///
    /// Returns [`ShrinkError::InvalidTape`] on malformed JSON, wrong format tag, missing
    /// fields, or digest mismatch.
    #[allow(
        clippy::too_many_lines,
        reason = "explicit schema deserialization and BLAKE3 validation of redeye-tape-v1"
    )]
    pub(crate) fn from_json_str(raw: &str) -> Result<Self, ShrinkError> {
        let val = json::parse(raw)
            .map_err(|e: JsonError| ShrinkError::InvalidTape(e.name().to_owned()))?;
        let Some(entries) = val.as_object() else {
            return Err(ShrinkError::InvalidTape(
                "tape root must be an object".to_owned(),
            ));
        };
        let want_tape_blake3 = val
            .get("tape_blake3")
            .and_then(Value::as_str)
            .ok_or_else(|| ShrinkError::InvalidTape("missing tape_blake3".to_owned()))?;
        let body_entries: Vec<(String, Value)> = entries
            .iter()
            .filter(|(k, _)| k != "tape_blake3")
            .cloned()
            .collect();
        let got_tape_blake3 = hex_digest(Value::Object(body_entries).to_json_string().as_bytes());
        if got_tape_blake3 != want_tape_blake3 {
            return Err(ShrinkError::InvalidTape("tape blake3 mismatch".to_owned()));
        }
        let fmt = val
            .get("format")
            .and_then(Value::as_str)
            .ok_or_else(|| ShrinkError::InvalidTape("missing format".to_owned()))?;
        if fmt != "redeye-tape-v1" {
            return Err(ShrinkError::InvalidTape(
                "unsupported tape format".to_owned(),
            ));
        }
        let seed_hex = val
            .get("seed")
            .and_then(Value::as_str)
            .ok_or_else(|| ShrinkError::InvalidTape("missing seed".to_owned()))?;
        let seed = u64::from_str_radix(seed_hex, 16)
            .map_err(|_| ShrinkError::InvalidTape("invalid seed hex".to_owned()))?;

        let kit_v = val
            .get("kit")
            .ok_or_else(|| ShrinkError::InvalidTape("missing kit".to_owned()))?;
        let kit = TapeKit {
            short_name: kit_v
                .get("short_name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            identity: kit_v
                .get("identity")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            card_digest: kit_v
                .get("card_digest")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            prepass: kit_v
                .get("prepass")
                .and_then(Value::as_str)
                .unwrap_or("decode-v5")
                .to_owned(),
        };

        let pred_v = val
            .get("predicate")
            .ok_or_else(|| ShrinkError::InvalidTape("missing predicate".to_owned()))?;
        let question = pred_v
            .get("question")
            .and_then(Value::as_str)
            .ok_or_else(|| ShrinkError::InvalidTape("missing question".to_owned()))?
            .to_owned();
        let keep = pred_v
            .get("keep")
            .and_then(Value::as_str)
            .ok_or_else(|| ShrinkError::InvalidTape("missing keep".to_owned()))?;
        let must = pred_v
            .get("must_contain")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let req_u32 = |obj: &Value, key: &str| -> Result<u32, ShrinkError> {
            obj.get(key)
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| ShrinkError::InvalidTape(format!("missing/invalid {key}")))
        };
        let predicate = match keep {
            "flag" => KeepPredicate::Flag {
                cut_ppm: req_u32(pred_v, "cut_ppm")?,
            },
            "miss" => KeepPredicate::Miss {
                cut_ppm: req_u32(pred_v, "cut_ppm")?,
                must_contain: must,
            },
            "band" => KeepPredicate::Band {
                min_ppm: req_u32(pred_v, "min_ppm")?,
                max_ppm: req_u32(pred_v, "max_ppm")?,
                must_contain: must,
            },
            _ => return Err(ShrinkError::InvalidTape("unknown keep kind".to_owned())),
        };

        let task = val.get("task").and_then(Value::as_str).map(str::to_owned);
        let orig_v = val
            .get("original")
            .ok_or_else(|| ShrinkError::InvalidTape("missing original".to_owned()))?;
        let min_v = val
            .get("minimized")
            .ok_or_else(|| ShrinkError::InvalidTape("missing minimized".to_owned()))?;

        let parse_bits = |obj: &Value| -> Result<u32, ShrinkError> {
            let s = obj
                .get("score_bits_hex")
                .and_then(Value::as_str)
                .ok_or_else(|| ShrinkError::InvalidTape("missing score_bits_hex".to_owned()))?;
            u32::from_str_radix(s, 16)
                .map_err(|_| ShrinkError::InvalidTape("invalid score_bits_hex".to_owned()))
        };

        let original_bytes = orig_v
            .get("bytes")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| ShrinkError::InvalidTape("missing original.bytes".to_owned()))?;
        let original_blake3 = orig_v
            .get("blake3")
            .and_then(Value::as_str)
            .ok_or_else(|| ShrinkError::InvalidTape("missing original.blake3".to_owned()))?
            .to_owned();
        let original_score = ScoreReading {
            score_ppm: req_u32(orig_v, "score_ppm")?,
            score_bits: parse_bits(orig_v)?,
            settled: orig_v
                .get("settled")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        };

        let minimized_content = min_v
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| ShrinkError::InvalidTape("missing minimized.content".to_owned()))?
            .to_owned();
        let minimized_blake3 = min_v
            .get("blake3")
            .and_then(Value::as_str)
            .ok_or_else(|| ShrinkError::InvalidTape("missing minimized.blake3".to_owned()))?
            .to_owned();
        if hex_digest(minimized_content.as_bytes()) != minimized_blake3 {
            return Err(ShrinkError::InvalidTape(
                "minimized content blake3 mismatch".to_owned(),
            ));
        }
        let minimized_score = ScoreReading {
            score_ppm: req_u32(min_v, "score_ppm")?,
            score_bits: parse_bits(min_v)?,
            settled: min_v
                .get("settled")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        };
        let evaluations = min_v
            .get("evaluations")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0);

        Ok(Self {
            seed,
            kit,
            question,
            predicate,
            task,
            original_bytes,
            original_blake3,
            original_score,
            minimized_content,
            minimized_blake3,
            minimized_score,
            evaluations,
            trace: Vec::new(),
        })
    }
}
