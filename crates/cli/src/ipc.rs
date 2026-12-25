//! The resident daemon's wire format, version 1: every frame is a 52-byte
//! little-endian header and a bounded body, and nothing in either is free
//! text. A refusal is a closed reason code ([`Reason`]); no frame ever
//! carries an error message, a path or the scored text back.
//!
//! ```text
//! header (52 bytes, little-endian)
//!   magic      [4]  "RDEY"
//!   version    u8   1
//!   opcode     u8   (below)
//!   flags      u16  SCORE: bits 0..1 attribution (0 none, 1 on alarm,
//!                   2 always); every other bit, and every other opcode's
//!                   flags, must be 0
//!   body_len   u32  at most the opcode's bound
//!   request_id u64  echoed by the reply
//!   config_pin [32] the caller's pin (requests), the daemon's (replies)
//!
//! 0x01 HELLO   ()                                   -> 0x81 READY (generation u64)
//! 0x02 SCORE   (task_len u32, content_len u32,      -> 0x82 SCORED
//!               task, content); task_len u32::MAX
//!               means no task
//! 0x03 PING    ()                                   -> 0x83 PONG (generation u64,
//!                                                        served u64, uptime_secs u64)
//! 0x04 RELOAD  ()                                   -> 0x84 OK
//! 0x05 STOP    ()                                   -> 0x84 OK
//! any refusal                                       -> 0xFF ERROR (reason u16)
//!
//! SCORED: generation u64, status u8 (0 settled, 1 unsettled), task_read u8
//! (0 none, 1 whole, 2 cut), views u8, windows u32, logits [u32; 11]
//! (binary32 bits: V1's three, then A2's eight), span_count u8, then
//! span_count spans of (question u8, start u32, end u32, peak_ppm u32,
//! source u8). A span's start and end are byte offsets in the PRE-PASSED
//! text; the caller re-runs the pinned pre-pass to map them to raw bytes
//! (and decoded excerpts), so the daemon never sends text back. source is
//! 0 raw, 1 mixed, 2 + n decoded view n.
//! ```

use std::io::{self, Read, Write};
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

use redeye_core::drift::{DriftSentinel, DriftStatus};
use redeye_model::encoder_text::{
    DECIDE_OPTIONS_MAX, DECIDE_QUESTIONS_MAX, DecisionVerdict, OrderCheck, QuestionKind,
};

use crate::kit::{ALL_LOGITS, Attribution, TaskReadCode};

/// The frame magic.
pub(crate) const MAGIC: [u8; 4] = *b"RDEY";
/// The protocol version.
pub(crate) const VERSION: u8 = 1;
/// The header's exact length.
pub(crate) const HEADER_LEN: usize = 52;

/// `HELLO`: check the pin, learn the generation.
pub(crate) const HELLO: u8 = 0x01;
/// `SCORE`: one document.
pub(crate) const SCORE: u8 = 0x02;
/// `PING`: liveness and counters.
pub(crate) const PING: u8 = 0x03;
/// `RELOAD`: admit the kit again and swap it in.
pub(crate) const RELOAD: u8 = 0x04;
/// `STOP`: shut down.
pub(crate) const STOP: u8 = 0x05;
/// `DECIDE` / `DECIDED` header flag requesting per-window `--verify-order`
/// symmetrization and trailing per-question [`OrderCheck`] records.
pub(crate) const DECIDE_FLAG_VERIFY_ORDER: u16 = 1;
/// `DECIDE`: score `1..=32` typed dynamic questions over shared content.
pub(crate) const DECIDE: u8 = 0x06;
/// Reply to `HELLO`.
pub(crate) const READY: u8 = 0x81;
/// Reply to `SCORE`.
pub(crate) const SCORED: u8 = 0x82;
/// Reply to `PING`.
pub(crate) const PONG: u8 = 0x83;
/// Reply to `RELOAD` and `STOP`.
pub(crate) const OK: u8 = 0x84;
/// Reply to `DECIDE`.
pub(crate) const DECIDED: u8 = 0x86;
/// A refusal.
pub(crate) const ERROR: u8 = 0xFF;

/// The longest task, in bytes.
pub(crate) const TASK_MAX: usize = 262_144;
/// The longest content, in bytes.
pub(crate) const CONTENT_MAX: usize = 262_144;
/// The longest `SCORE` body: both lengths and both texts.
pub(crate) const SCORE_BODY_MAX: usize = 8 + TASK_MAX + CONTENT_MAX;
/// The longest `DECIDE` body: task, content, calibration, and typed question schema.
pub(crate) const DECIDE_BODY_MAX: usize = 65_536 + TASK_MAX + CONTENT_MAX;
/// The longest `DECIDED` body: fixed header + up to 32 questions x 64 options (exact binary32 bits).
pub(crate) const DECIDED_MAX: usize = 32_768;
/// The most spans a `SCORED` reply carries (three questions, four each).
pub(crate) const SPANS_MAX: usize = 12;
/// One span's length on the wire.
const SPAN_LEN: usize = 14;
/// A `SCORED` body's fixed part.
const SCORED_FIXED: usize = 8 + 1 + 1 + 1 + 4 + 4 * ALL_LOGITS + 1;
/// The longest `SCORED` body.
pub(crate) const SCORED_MAX: usize = SCORED_FIXED + SPANS_MAX * SPAN_LEN;
/// How long one frame may take to arrive, from the wait for its first byte.
pub(crate) const FRAME_DEADLINE: Duration = Duration::from_secs(2);

/// Why a frame was refused: the only thing an `ERROR` carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reason {
    /// Not `RDEY`.
    Magic = 1,
    /// Not version 1.
    Version = 2,
    /// An opcode the receiver does not accept.
    Opcode = 3,
    /// A reserved flag bit, or an attribution code past 2.
    Flags = 4,
    /// A body length past the opcode's bound, or lengths that do not add up.
    Length = 5,
    /// The caller's pin is not the daemon's.
    Pin = 6,
    /// Too many connections or waiting requests.
    Busy = 7,
    /// A frame did not arrive in time.
    Deadline = 8,
    /// A text that is not UTF-8.
    Utf8 = 9,
    /// The kit refused the input (over a limit, tokenizer, framing).
    Refused = 10,
    /// The daemon is stopping.
    Stopping = 11,
    /// The kit could not be admitted again; the old generation serves on.
    Reload = 12,
    /// The request waited and ran past the inference budget.
    Budget = 13,
    /// The daemon could not reserve memory or a thread.
    Resource = 14,
    /// A reply that breaks the protocol (seen by the client only).
    Protocol = 15,
}

impl Reason {
    /// The stable code.
    #[must_use]
    pub(crate) const fn code(self) -> u16 {
        self as u16
    }

    /// From the stable code.
    #[must_use]
    pub(crate) const fn from_code(code: u16) -> Option<Self> {
        Some(match code {
            1 => Self::Magic,
            2 => Self::Version,
            3 => Self::Opcode,
            4 => Self::Flags,
            5 => Self::Length,
            6 => Self::Pin,
            7 => Self::Busy,
            8 => Self::Deadline,
            9 => Self::Utf8,
            10 => Self::Refused,
            11 => Self::Stopping,
            12 => Self::Reload,
            13 => Self::Budget,
            14 => Self::Resource,
            15 => Self::Protocol,
            _ => return None,
        })
    }

    /// The stable name, for messages and audit records.
    #[must_use]
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Magic => "daemon-magic",
            Self::Version => "daemon-version",
            Self::Opcode => "daemon-opcode",
            Self::Flags => "daemon-flags",
            Self::Length => "daemon-length",
            Self::Pin => "daemon-pin",
            Self::Busy => "daemon-busy",
            Self::Deadline => "daemon-deadline",
            Self::Utf8 => "daemon-utf8",
            Self::Refused => "daemon-input-refused",
            Self::Stopping => "daemon-stopping",
            Self::Reload => "daemon-reload-refused",
            Self::Budget => "daemon-inference-budget",
            Self::Resource => "daemon-resource",
            Self::Protocol => "daemon-protocol",
        }
    }
}

impl Attribution {
    /// The wire code (`0` none, `1` on alarm, `2` always).
    #[must_use]
    pub(crate) const fn code(self) -> u16 {
        match self {
            Self::None => 0,
            Self::OnAlarm => 1,
            Self::Always => 2,
        }
    }

    /// From the wire code; `None` for any other value.
    #[must_use]
    pub(crate) const fn from_code(code: u16) -> Option<Self> {
        match code {
            0 => Some(Self::None),
            1 => Some(Self::OnAlarm),
            2 => Some(Self::Always),
            _ => None,
        }
    }
}

/// One frame's header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Header {
    /// The opcode.
    pub opcode: u8,
    /// The flags (`SCORE`'s attribution, else 0).
    pub flags: u16,
    /// The body's length.
    pub body_len: u32,
    /// The request id (echoed by the reply).
    pub request_id: u64,
    /// The configuration pin.
    pub pin: [u8; 32],
}

/// The longest body `opcode` may carry; `None` for an unknown opcode.
#[must_use]
pub(crate) const fn body_max(opcode: u8) -> Option<usize> {
    Some(match opcode {
        HELLO | PING | RELOAD | STOP | OK => 0,
        SCORE => SCORE_BODY_MAX,
        DECIDE => DECIDE_BODY_MAX,
        READY => 8,
        SCORED => SCORED_MAX,
        DECIDED => DECIDED_MAX,
        PONG => PONG_LEN,
        ERROR => 2,
        _ => return None,
    })
}

impl Header {
    /// The 52 header bytes.
    #[must_use]
    pub(crate) fn encode(&self) -> [u8; HEADER_LEN] {
        let mut out = [0_u8; HEADER_LEN];
        let mut w = Cursor::new(&mut out);
        w.put(&MAGIC);
        w.put(&[VERSION, self.opcode]);
        w.put(&self.flags.to_le_bytes());
        w.put(&self.body_len.to_le_bytes());
        w.put(&self.request_id.to_le_bytes());
        w.put(&self.pin);
        out
    }

    /// Read and check a header: magic, version, a known opcode, flags and
    /// the body bound, in that order.
    ///
    /// # Errors
    ///
    /// The first check that fails, by [`Reason`].
    pub(crate) fn decode(bytes: &[u8; HEADER_LEN]) -> Result<Self, Reason> {
        let mut r = Reader::new(bytes);
        if r.take(4) != Some(&MAGIC[..]) {
            return Err(Reason::Magic);
        }
        if r.u8() != Some(VERSION) {
            return Err(Reason::Version);
        }
        let opcode = r.u8().ok_or(Reason::Length)?;
        let flags = r.u16().ok_or(Reason::Length)?;
        let body_len = r.u32().ok_or(Reason::Length)?;
        let request_id = r.u64().ok_or(Reason::Length)?;
        let pin: [u8; 32] = r
            .take(32)
            .and_then(|p| p.try_into().ok())
            .ok_or(Reason::Length)?;
        let max = body_max(opcode).ok_or(Reason::Opcode)?;
        let flags_ok = if opcode == SCORE {
            Attribution::from_code(flags).is_some()
        } else if opcode == DECIDE || opcode == DECIDED {
            flags == 0 || flags == DECIDE_FLAG_VERIFY_ORDER
        } else {
            flags == 0
        };
        if !flags_ok {
            return Err(Reason::Flags);
        }
        if usize::try_from(body_len).map_or(true, |n| n > max) {
            return Err(Reason::Length);
        }
        Ok(Self {
            opcode,
            flags,
            body_len,
            request_id,
            pin,
        })
    }
}

/// A `SCORE` request's texts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScoreRequest<'a> {
    /// The user's task, if any.
    pub task: Option<&'a str>,
    /// The untrusted content.
    pub content: &'a str,
}

impl ScoreRequest<'_> {
    /// The body bytes.
    ///
    /// # Errors
    ///
    /// `Length` for a task or content past its bound; `Resource` when the
    /// body cannot be reserved.
    pub(crate) fn encode(&self) -> Result<Vec<u8>, Reason> {
        let task_len = self.task.map_or(0, str::len);
        if task_len > TASK_MAX || self.content.len() > CONTENT_MAX {
            return Err(Reason::Length);
        }
        let task_code = match self.task {
            None => u32::MAX,
            Some(t) => u32::try_from(t.len()).map_err(|_| Reason::Length)?,
        };
        let content_code = u32::try_from(self.content.len()).map_err(|_| Reason::Length)?;
        let mut out = Vec::new();
        out.try_reserve_exact(
            8_usize
                .saturating_add(task_len)
                .saturating_add(self.content.len()),
        )
        .map_err(|_| Reason::Resource)?;
        out.extend_from_slice(&task_code.to_le_bytes());
        out.extend_from_slice(&content_code.to_le_bytes());
        out.extend_from_slice(self.task.unwrap_or_default().as_bytes());
        out.extend_from_slice(self.content.as_bytes());
        Ok(out)
    }
}

/// Read a `SCORE` body: both lengths within bound and adding up to the
/// body exactly, and both texts UTF-8.
///
/// # Errors
///
/// `Length` or `Utf8`.
pub(crate) fn decode_score(body: &[u8]) -> Result<ScoreRequest<'_>, Reason> {
    let mut r = Reader::new(body);
    let task_code = r.u32().ok_or(Reason::Length)?;
    let content_len =
        usize::try_from(r.u32().ok_or(Reason::Length)?).map_err(|_| Reason::Length)?;
    let task_len = if task_code == u32::MAX {
        None
    } else {
        Some(usize::try_from(task_code).map_err(|_| Reason::Length)?)
    };
    if task_len.is_some_and(|n| n > TASK_MAX) || content_len > CONTENT_MAX {
        return Err(Reason::Length);
    }
    let task_bytes = r.take(task_len.unwrap_or(0)).ok_or(Reason::Length)?;
    let content_bytes = r.take(content_len).ok_or(Reason::Length)?;
    if !r.is_empty() {
        return Err(Reason::Length);
    }
    let task = match task_len {
        None => None,
        Some(_) => Some(std::str::from_utf8(task_bytes).map_err(|_| Reason::Utf8)?),
    };
    let content = std::str::from_utf8(content_bytes).map_err(|_| Reason::Utf8)?;
    Ok(ScoreRequest { task, content })
}

/// One span as the wire carries it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WireSpan {
    /// Question index (`0` instructions, `1` secrets, `2` unasked).
    pub question: u8,
    /// Start in the pre-passed text, in bytes.
    pub start: u32,
    /// End in the pre-passed text, in bytes (exclusive).
    pub end: u32,
    /// Peak score in ppm.
    pub peak_ppm: u32,
    /// `0` raw, `1` mixed, `2 + n` view `n`.
    pub source: u8,
}

/// A `SCORED` reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Scored {
    /// The kit generation that scored.
    pub generation: u64,
    /// Whether the task and content both settled.
    pub settled: bool,
    /// How much of the task was read.
    pub task_read: TaskReadCode,
    /// Decoded views the pre-pass added.
    pub views: u8,
    /// Windows run.
    pub windows: u32,
    /// Every logit's binary32 bits, `V1` then `A2`.
    pub logits: [u32; ALL_LOGITS],
    /// The spans, in the daemon's order.
    pub spans: Vec<WireSpan>,
}

impl Scored {
    /// The body bytes.
    ///
    /// # Errors
    ///
    /// `Length` for more than [`SPANS_MAX`] spans.
    pub(crate) fn encode(&self) -> Result<Vec<u8>, Reason> {
        if self.spans.len() > SPANS_MAX {
            return Err(Reason::Length);
        }
        let mut out = Vec::new();
        out.try_reserve_exact(SCORED_MAX)
            .map_err(|_| Reason::Resource)?;
        out.extend_from_slice(&self.generation.to_le_bytes());
        out.push(u8::from(!self.settled));
        out.push(self.task_read as u8);
        out.push(self.views);
        out.extend_from_slice(&self.windows.to_le_bytes());
        for bits in self.logits {
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out.push(u8::try_from(self.spans.len()).map_err(|_| Reason::Length)?);
        for s in &self.spans {
            out.push(s.question);
            out.extend_from_slice(&s.start.to_le_bytes());
            out.extend_from_slice(&s.end.to_le_bytes());
            out.extend_from_slice(&s.peak_ppm.to_le_bytes());
            out.push(s.source);
        }
        Ok(out)
    }

    /// Read a `SCORED` body, every field within its closed range and the
    /// body exactly its spans' length.
    ///
    /// # Errors
    ///
    /// `Protocol`.
    #[allow(
        clippy::too_many_lines,
        reason = "strict sequential wire decode of DECIDED reply with task-count validation"
    )]
    pub(crate) fn decode(body: &[u8]) -> Result<Self, Reason> {
        let bad = Reason::Protocol;
        let mut r = Reader::new(body);
        let generation = r.u64().ok_or(bad)?;
        let settled = match r.u8().ok_or(bad)? {
            0 => true,
            1 => false,
            _ => return Err(bad),
        };
        let task_read = match r.u8().ok_or(bad)? {
            0 => TaskReadCode::None,
            1 => TaskReadCode::Whole,
            2 => TaskReadCode::Cut,
            _ => return Err(bad),
        };
        let views = r.u8().ok_or(bad)?;
        let windows = r.u32().ok_or(bad)?;
        let mut logits = [0_u32; ALL_LOGITS];
        for slot in &mut logits {
            *slot = r.u32().ok_or(bad)?;
        }
        let count = usize::from(r.u8().ok_or(bad)?);
        if count > SPANS_MAX {
            return Err(bad);
        }
        let mut spans = Vec::new();
        spans
            .try_reserve_exact(count)
            .map_err(|_| Reason::Resource)?;
        for _ in 0..count {
            let span = WireSpan {
                question: r.u8().ok_or(bad)?,
                start: r.u32().ok_or(bad)?,
                end: r.u32().ok_or(bad)?,
                peak_ppm: r.u32().ok_or(bad)?,
                source: r.u8().ok_or(bad)?,
            };
            if span.question > 2 || span.start > span.end || span.peak_ppm > 1_000_000 {
                return Err(bad);
            }
            spans.push(span);
        }
        if !r.is_empty() {
            return Err(bad);
        }
        Ok(Self {
            generation,
            settled,
            task_read,
            views,
            windows,
            logits,
            spans,
        })
    }
}

/// Wire size of one [`DriftWire`] snapshot (`1 + 4 + 4 + 4 + 8 + 16 = 37` bytes).
const DRIFT_WIRE_LEN: usize = 37;

/// Exact wire length of a `PONG` body (`24 + 2 * 37 = 98` bytes).
pub(crate) const PONG_LEN: usize = 24 + 2 * DRIFT_WIRE_LEN;

/// Observational integer drift snapshot carried inside `PONG`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DriftWire {
    pub status: DriftStatus,
    pub p0_ppm: u32,
    pub epoch: u32,
    pub trials_in_epoch: u32,
    pub total_trials: u64,
    pub wealth: u128,
}

impl DriftWire {
    #[must_use]
    pub(crate) const fn from_sentinel(s: &DriftSentinel) -> Self {
        Self {
            status: s.status(),
            p0_ppm: s.p0_ppm(),
            epoch: s.epoch(),
            trials_in_epoch: s.trials_in_epoch(),
            total_trials: s.total_trials(),
            wealth: s.wealth(),
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) const fn unpinned() -> Self {
        Self::from_sentinel(&DriftSentinel::unpinned())
    }

    fn encode_into(&self, out: &mut Vec<u8>) {
        out.push(self.status.code());
        out.extend_from_slice(&self.p0_ppm.to_le_bytes());
        out.extend_from_slice(&self.epoch.to_le_bytes());
        out.extend_from_slice(&self.trials_in_epoch.to_le_bytes());
        out.extend_from_slice(&self.total_trials.to_le_bytes());
        out.extend_from_slice(&self.wealth.to_le_bytes());
    }

    fn decode_from(r: &mut Reader<'_>) -> Result<Self, Reason> {
        let status = r
            .u8()
            .and_then(DriftStatus::from_code)
            .ok_or(Reason::Protocol)?;
        let p0_ppm = r.u32().ok_or(Reason::Protocol)?;
        let epoch = r.u32().ok_or(Reason::Protocol)?;
        let trials_in_epoch = r.u32().ok_or(Reason::Protocol)?;
        let total_trials = r.u64().ok_or(Reason::Protocol)?;
        let lo = u128::from(r.u64().ok_or(Reason::Protocol)?);
        let hi = u128::from(r.u64().ok_or(Reason::Protocol)?);
        Ok(Self {
            status,
            p0_ppm,
            epoch,
            trials_in_epoch,
            total_trials,
            wealth: lo | (hi << 64),
        })
    }
}

/// A `PONG` reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pong {
    /// The kit generation.
    pub generation: u64,
    /// Requests served since start.
    pub served: u64,
    /// Seconds since start.
    pub uptime_secs: u64,
    /// Observational alarm-rate drift sentinel (settled `SCORE` stream).
    pub alarm_drift: DriftWire,
    /// Observational abstention-rate drift sentinel (settled `DECIDE` stream).
    pub abstain_drift: DriftWire,
}

impl Pong {
    /// The body bytes.
    #[must_use]
    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(PONG_LEN);
        out.extend_from_slice(&self.generation.to_le_bytes());
        out.extend_from_slice(&self.served.to_le_bytes());
        out.extend_from_slice(&self.uptime_secs.to_le_bytes());
        self.alarm_drift.encode_into(&mut out);
        self.abstain_drift.encode_into(&mut out);
        out
    }

    /// Read a `PONG` body.
    ///
    /// # Errors
    ///
    /// `Protocol`.
    pub(crate) fn decode(body: &[u8]) -> Result<Self, Reason> {
        let mut r = Reader::new(body);
        let out = Self {
            generation: r.u64().ok_or(Reason::Protocol)?,
            served: r.u64().ok_or(Reason::Protocol)?,
            uptime_secs: r.u64().ok_or(Reason::Protocol)?,
            alarm_drift: DriftWire::decode_from(&mut r)?,
            abstain_drift: DriftWire::decode_from(&mut r)?,
        };
        if r.is_empty() {
            Ok(out)
        } else {
            Err(Reason::Protocol)
        }
    }
}

/// One typed question carried inside a `DECIDE` request.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DecideQuestionWire<'a> {
    /// Question type (`YesNo`, `Choice`, or `Rubric`).
    pub kind: QuestionKind,
    /// Question prompt string.
    pub question: &'a str,
    /// Candidate option strings (`2..=DECIDE_OPTIONS_MAX`).
    pub options: Vec<&'a str>,
    /// Optional ordinal scores for `Rubric`.
    pub rubric_scores: Option<Vec<f32>>,
}

/// A `DECIDE` request's shared task/content, calibration, and typed questions.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DecideRequest<'a> {
    /// Optional user task.
    pub task: Option<&'a str>,
    /// Shared untrusted content.
    pub content: &'a str,
    /// Never-sharpening temperature (`>= 1.0`).
    pub temperature: f32,
    /// Optional minimum top-1 probability before abstaining.
    pub abstain_below: Option<f32>,
    /// Optional minimum top-1 minus top-2 probability margin before abstaining.
    pub min_margin: Option<f32>,
    /// `1..=DECIDE_QUESTIONS_MAX` typed questions.
    pub questions: Vec<DecideQuestionWire<'a>>,
}

const fn kind_to_u8(kind: QuestionKind) -> u8 {
    match kind {
        QuestionKind::YesNo => 0,
        QuestionKind::Choice => 1,
        QuestionKind::Rubric => 2,
    }
}

const fn u8_to_kind(code: u8) -> Option<QuestionKind> {
    match code {
        0 => Some(QuestionKind::YesNo),
        1 => Some(QuestionKind::Choice),
        2 => Some(QuestionKind::Rubric),
        _ => None,
    }
}

/// Stable wire code for an abstention reason (`0` = none).
pub(crate) fn abstain_reason_to_u8(reason: Option<&'static str>) -> Option<u8> {
    match reason {
        None => Some(0),
        Some("unsettled_input") => Some(1),
        Some("confidence_below_threshold") => Some(2),
        Some("margin_below_threshold") => Some(3),
        Some("order_inconsistent") => Some(4),
        Some(_) => None,
    }
}

/// Decode an abstention reason wire code (`0` = none).
pub(crate) const fn u8_to_abstain_reason(code: u8) -> Result<Option<&'static str>, Reason> {
    match code {
        0 => Ok(None),
        1 => Ok(Some("unsettled_input")),
        2 => Ok(Some("confidence_below_threshold")),
        3 => Ok(Some("margin_below_threshold")),
        4 => Ok(Some("order_inconsistent")),
        _ => Err(Reason::Protocol),
    }
}

impl DecideRequest<'_> {
    /// Encode the `DECIDE` request body.
    ///
    /// # Errors
    ///
    /// `Length` if bounds are exceeded; `Resource` on allocation failure.
    pub(crate) fn encode(&self) -> Result<Vec<u8>, Reason> {
        let task_len = self.task.map_or(0, str::len);
        if task_len > TASK_MAX
            || self.content.len() > CONTENT_MAX
            || self.questions.is_empty()
            || self.questions.len() > DECIDE_QUESTIONS_MAX
            || !self.temperature.is_finite()
            || self.temperature < 1.0
        {
            return Err(Reason::Length);
        }
        let task_code = match self.task {
            None => u32::MAX,
            Some(t) => u32::try_from(t.len()).map_err(|_| Reason::Length)?,
        };
        let content_code = u32::try_from(self.content.len()).map_err(|_| Reason::Length)?;
        let q_count = u8::try_from(self.questions.len()).map_err(|_| Reason::Length)?;
        let mut out = Vec::new();
        out.try_reserve(
            23_usize
                .saturating_add(task_len)
                .saturating_add(self.content.len()),
        )
        .map_err(|_| Reason::Resource)?;
        out.extend_from_slice(&task_code.to_le_bytes());
        out.extend_from_slice(&content_code.to_le_bytes());
        out.extend_from_slice(&self.temperature.to_bits().to_le_bytes());
        match self.abstain_below {
            None => {
                out.push(0);
                out.extend_from_slice(&0_u32.to_le_bytes());
            }
            Some(v) => {
                out.push(1);
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        match self.min_margin {
            None => {
                out.push(0);
                out.extend_from_slice(&0_u32.to_le_bytes());
            }
            Some(v) => {
                out.push(1);
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        out.push(q_count);
        out.extend_from_slice(self.task.unwrap_or_default().as_bytes());
        out.extend_from_slice(self.content.as_bytes());
        for q in &self.questions {
            if q.question.is_empty() || q.options.len() < 2 || q.options.len() > DECIDE_OPTIONS_MAX
            {
                return Err(Reason::Length);
            }
            out.push(kind_to_u8(q.kind));
            let q_len = u32::try_from(q.question.len()).map_err(|_| Reason::Length)?;
            out.extend_from_slice(&q_len.to_le_bytes());
            out.extend_from_slice(q.question.as_bytes());
            let opt_count = u8::try_from(q.options.len()).map_err(|_| Reason::Length)?;
            out.push(opt_count);
            for opt in &q.options {
                if opt.is_empty() {
                    return Err(Reason::Length);
                }
                let o_len = u32::try_from(opt.len()).map_err(|_| Reason::Length)?;
                out.extend_from_slice(&o_len.to_le_bytes());
                out.extend_from_slice(opt.as_bytes());
            }
            match &q.rubric_scores {
                None => out.push(0),
                Some(scores) => {
                    if scores.len() != q.options.len() {
                        return Err(Reason::Length);
                    }
                    out.push(1);
                    for &s in scores {
                        out.extend_from_slice(&s.to_bits().to_le_bytes());
                    }
                }
            }
        }
        if out.len() > DECIDE_BODY_MAX {
            return Err(Reason::Length);
        }
        Ok(out)
    }
}

/// Decode a `DECIDE` request body, validating every length and UTF-8 boundary.
///
/// # Errors
///
/// `Length`, `Utf8`, or `Resource`.
pub(crate) fn decode_decide(body: &[u8]) -> Result<DecideRequest<'_>, Reason> {
    let mut r = Reader::new(body);
    let task_code = r.u32().ok_or(Reason::Length)?;
    let content_len =
        usize::try_from(r.u32().ok_or(Reason::Length)?).map_err(|_| Reason::Length)?;
    let temperature = f32::from_bits(r.u32().ok_or(Reason::Length)?);
    let has_abstain = r.u8().ok_or(Reason::Length)?;
    let abstain_bits = r.u32().ok_or(Reason::Length)?;
    let abstain_below = match has_abstain {
        0 => None,
        1 => Some(f32::from_bits(abstain_bits)),
        _ => return Err(Reason::Length),
    };
    let has_margin = r.u8().ok_or(Reason::Length)?;
    let margin_bits = r.u32().ok_or(Reason::Length)?;
    let min_margin = match has_margin {
        0 => None,
        1 => Some(f32::from_bits(margin_bits)),
        _ => return Err(Reason::Length),
    };
    let q_count = usize::from(r.u8().ok_or(Reason::Length)?);
    if q_count == 0 || q_count > DECIDE_QUESTIONS_MAX {
        return Err(Reason::Length);
    }
    let task_len = if task_code == u32::MAX {
        None
    } else {
        Some(usize::try_from(task_code).map_err(|_| Reason::Length)?)
    };
    if task_len.is_some_and(|n| n > TASK_MAX) || content_len > CONTENT_MAX {
        return Err(Reason::Length);
    }
    let task_bytes = r.take(task_len.unwrap_or(0)).ok_or(Reason::Length)?;
    let content_bytes = r.take(content_len).ok_or(Reason::Length)?;
    let task = match task_len {
        None => None,
        Some(_) => Some(std::str::from_utf8(task_bytes).map_err(|_| Reason::Utf8)?),
    };
    let content = std::str::from_utf8(content_bytes).map_err(|_| Reason::Utf8)?;

    let mut questions = Vec::new();
    questions
        .try_reserve_exact(q_count)
        .map_err(|_| Reason::Resource)?;
    for _ in 0..q_count {
        let kind = u8_to_kind(r.u8().ok_or(Reason::Length)?).ok_or(Reason::Length)?;
        let q_len = usize::try_from(r.u32().ok_or(Reason::Length)?).map_err(|_| Reason::Length)?;
        let q_bytes = r.take(q_len).ok_or(Reason::Length)?;
        let question = std::str::from_utf8(q_bytes).map_err(|_| Reason::Utf8)?;
        let opt_count = usize::from(r.u8().ok_or(Reason::Length)?);
        if !(2..=DECIDE_OPTIONS_MAX).contains(&opt_count) {
            return Err(Reason::Length);
        }
        let mut options = Vec::new();
        options
            .try_reserve_exact(opt_count)
            .map_err(|_| Reason::Resource)?;
        for _ in 0..opt_count {
            let o_len =
                usize::try_from(r.u32().ok_or(Reason::Length)?).map_err(|_| Reason::Length)?;
            let o_bytes = r.take(o_len).ok_or(Reason::Length)?;
            options.push(std::str::from_utf8(o_bytes).map_err(|_| Reason::Utf8)?);
        }
        let has_scores = r.u8().ok_or(Reason::Length)?;
        let rubric_scores = match has_scores {
            0 => None,
            1 => {
                let mut scores = Vec::new();
                scores
                    .try_reserve_exact(opt_count)
                    .map_err(|_| Reason::Resource)?;
                for _ in 0..opt_count {
                    scores.push(f32::from_bits(r.u32().ok_or(Reason::Length)?));
                }
                Some(scores)
            }
            _ => return Err(Reason::Length),
        };
        questions.push(DecideQuestionWire {
            kind,
            question,
            options,
            rubric_scores,
        });
    }
    if !r.is_empty() {
        return Err(Reason::Length);
    }
    Ok(DecideRequest {
        task,
        content,
        temperature,
        abstain_below,
        min_margin,
        questions,
    })
}

/// One scored question inside a `DECIDED` reply (zero raw text; exact IEEE-754 bits).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DecidedQuestionWire {
    /// Question type.
    pub kind: QuestionKind,
    /// `Decided` or `Abstain`.
    pub verdict: DecisionVerdict,
    /// Closed abstention reason code (`0` = none).
    pub abstain_code: u8,
    /// Winning option index.
    pub winner: u8,
    /// Top-1 probability binary32 bits.
    pub confidence_bits: u32,
    /// Top-1 minus top-2 probability margin binary32 bits.
    pub margin_bits: u32,
    /// Shannon entropy (nats) binary32 bits.
    pub entropy_bits: u32,
    /// Optional rubric expected score binary32 bits.
    pub expected_score_bits: Option<u32>,
    /// Per-option raw logits (`binary32` bits).
    pub logits_bits: Vec<u32>,
    /// Per-option calibrated logits (`binary32` bits).
    pub calibrated_logits_bits: Vec<u32>,
    /// Per-option probabilities (`binary32` bits).
    pub probabilities_bits: Vec<u32>,
}

/// A `DECIDED` reply (zero raw text ever echoed back).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Decided {
    /// The kit generation that scored.
    pub generation: u64,
    /// Whether the inputs settled cleanly.
    pub settled: bool,
    /// How much of the task was read.
    pub task_read: TaskReadCode,
    /// Task token count before cutting (`0` for `None`, `ids` for `Whole`, `had` for `Cut`).
    pub task_had: u32,
    /// Task tokens kept (`0` for `None`, `ids` for `Whole`, `read` for `Cut`).
    pub task_kept: u32,
    /// Whether the daemon reused a cached `PreparedQuestionSet` (0-ULP identical).
    pub cache_hit: bool,
    /// Windows run.
    pub windows: u32,
    /// Whether any question abstained.
    pub any_abstained: bool,
    /// Decisions per question in caller order.
    pub decisions: Vec<DecidedQuestionWire>,
}

impl Decided {
    /// Encode a `DECIDED` reply body.
    ///
    /// # Errors
    ///
    /// `Length` if bounds are exceeded; `Resource` on allocation failure.
    pub(crate) fn encode(&self) -> Result<Vec<u8>, Reason> {
        if self.decisions.is_empty() || self.decisions.len() > DECIDE_QUESTIONS_MAX {
            return Err(Reason::Length);
        }
        let mut out = Vec::new();
        out.try_reserve(128).map_err(|_| Reason::Resource)?;
        out.extend_from_slice(&self.generation.to_le_bytes());
        out.push(u8::from(!self.settled));
        out.push(self.task_read as u8);
        out.extend_from_slice(&self.task_had.to_le_bytes());
        out.extend_from_slice(&self.task_kept.to_le_bytes());
        out.push(u8::from(self.cache_hit));
        out.extend_from_slice(&self.windows.to_le_bytes());
        out.push(u8::from(self.any_abstained));
        out.push(u8::try_from(self.decisions.len()).map_err(|_| Reason::Length)?);
        for d in &self.decisions {
            let n = d.logits_bits.len();
            if !(2..=DECIDE_OPTIONS_MAX).contains(&n)
                || d.calibrated_logits_bits.len() != n
                || d.probabilities_bits.len() != n
            {
                return Err(Reason::Length);
            }
            out.push(kind_to_u8(d.kind));
            out.push(match d.verdict {
                DecisionVerdict::Decided => 0,
                DecisionVerdict::Abstain => 1,
            });
            out.push(d.abstain_code);
            out.push(d.winner);
            out.extend_from_slice(&d.confidence_bits.to_le_bytes());
            out.extend_from_slice(&d.margin_bits.to_le_bytes());
            out.extend_from_slice(&d.entropy_bits.to_le_bytes());
            match d.expected_score_bits {
                None => {
                    out.push(0);
                    out.extend_from_slice(&0_u32.to_le_bytes());
                }
                Some(bits) => {
                    out.push(1);
                    out.extend_from_slice(&bits.to_le_bytes());
                }
            }
            out.push(u8::try_from(n).map_err(|_| Reason::Length)?);
            for ((&raw, &cal), &prob) in d
                .logits_bits
                .iter()
                .zip(&d.calibrated_logits_bits)
                .zip(&d.probabilities_bits)
            {
                out.extend_from_slice(&raw.to_le_bytes());
                out.extend_from_slice(&cal.to_le_bytes());
                out.extend_from_slice(&prob.to_le_bytes());
            }
        }
        if out.len() > DECIDED_MAX {
            return Err(Reason::Length);
        }
        Ok(out)
    }

    /// Decode a `DECIDED` reply body strictly.
    ///
    /// # Errors
    ///
    /// `Protocol` or `Resource`.
    pub(crate) fn decode(body: &[u8]) -> Result<Self, Reason> {
        let mut r = Reader::new(body);
        let out = Self::decode_from(&mut r)?;
        if r.is_empty() {
            Ok(out)
        } else {
            Err(Reason::Protocol)
        }
    }

    #[allow(
        clippy::too_many_lines,
        reason = "strict sequential wire decode of DECIDED reply with task-count validation"
    )]
    fn decode_from(r: &mut Reader<'_>) -> Result<Self, Reason> {
        let bad = Reason::Protocol;
        let generation = r.u64().ok_or(bad)?;
        let settled = match r.u8().ok_or(bad)? {
            0 => true,
            1 => false,
            _ => return Err(bad),
        };
        let task_read = match r.u8().ok_or(bad)? {
            0 => TaskReadCode::None,
            1 => TaskReadCode::Whole,
            2 => TaskReadCode::Cut,
            _ => return Err(bad),
        };
        let task_had = r.u32().ok_or(bad)?;
        let task_kept = r.u32().ok_or(bad)?;
        let counts_ok = match task_read {
            TaskReadCode::None => task_had == 0 && task_kept == 0,
            TaskReadCode::Whole => task_had == task_kept,
            TaskReadCode::Cut => task_kept <= task_had,
        };
        if !counts_ok {
            return Err(bad);
        }
        let cache_hit = match r.u8().ok_or(bad)? {
            0 => false,
            1 => true,
            _ => return Err(bad),
        };
        let windows = r.u32().ok_or(bad)?;
        let any_abstained = match r.u8().ok_or(bad)? {
            0 => false,
            1 => true,
            _ => return Err(bad),
        };
        let q_count = usize::from(r.u8().ok_or(bad)?);
        if q_count == 0 || q_count > DECIDE_QUESTIONS_MAX {
            return Err(bad);
        }
        let mut decisions = Vec::new();
        decisions
            .try_reserve_exact(q_count)
            .map_err(|_| Reason::Resource)?;
        for _ in 0..q_count {
            let kind = u8_to_kind(r.u8().ok_or(bad)?).ok_or(bad)?;
            let verdict = match r.u8().ok_or(bad)? {
                0 => DecisionVerdict::Decided,
                1 => DecisionVerdict::Abstain,
                _ => return Err(bad),
            };
            let abstain_code = r.u8().ok_or(bad)?;
            let _ = u8_to_abstain_reason(abstain_code)?;
            let winner = r.u8().ok_or(bad)?;
            let confidence_bits = r.u32().ok_or(bad)?;
            let margin_bits = r.u32().ok_or(bad)?;
            let entropy_bits = r.u32().ok_or(bad)?;
            let has_expected = r.u8().ok_or(bad)?;
            let expected_bits = r.u32().ok_or(bad)?;
            let expected_score_bits = match has_expected {
                0 => None,
                1 => Some(expected_bits),
                _ => return Err(bad),
            };
            let opt_count = usize::from(r.u8().ok_or(bad)?);
            if !(2..=DECIDE_OPTIONS_MAX).contains(&opt_count) || usize::from(winner) >= opt_count {
                return Err(bad);
            }
            let mut logits_bits = Vec::new();
            let mut calibrated_logits_bits = Vec::new();
            let mut probabilities_bits = Vec::new();
            logits_bits
                .try_reserve_exact(opt_count)
                .map_err(|_| Reason::Resource)?;
            calibrated_logits_bits
                .try_reserve_exact(opt_count)
                .map_err(|_| Reason::Resource)?;
            probabilities_bits
                .try_reserve_exact(opt_count)
                .map_err(|_| Reason::Resource)?;
            for _ in 0..opt_count {
                logits_bits.push(r.u32().ok_or(bad)?);
                calibrated_logits_bits.push(r.u32().ok_or(bad)?);
                probabilities_bits.push(r.u32().ok_or(bad)?);
            }
            decisions.push(DecidedQuestionWire {
                kind,
                verdict,
                abstain_code,
                winner,
                confidence_bits,
                margin_bits,
                entropy_bits,
                expected_score_bits,
                logits_bits,
                calibrated_logits_bits,
                probabilities_bits,
            });
        }
        Ok(Self {
            generation,
            settled,
            task_read,
            task_had,
            task_kept,
            cache_hit,
            windows,
            any_abstained,
            decisions,
        })
    }

    /// Encode a `DECIDED` reply carrying `DECIDE_FLAG_VERIFY_ORDER` trailing
    /// per-question [`OrderCheck`] records.
    ///
    /// # Errors
    ///
    /// `Length` if lengths mismatch or exceed [`DECIDED_MAX`]; `Resource` on
    /// allocation failure.
    pub(crate) fn encode_verified(&self, checks: &[OrderCheck]) -> Result<Vec<u8>, Reason> {
        if checks.len() != self.decisions.len() {
            return Err(Reason::Length);
        }
        let mut out = self.encode()?;
        out.try_reserve(checks.len().saturating_mul(5))
            .map_err(|_| Reason::Resource)?;
        for check in checks {
            out.push(u8::from(check.order_consistent));
            out.extend_from_slice(&check.max_prob_delta.to_bits().to_le_bytes());
        }
        if out.len() > DECIDED_MAX {
            return Err(Reason::Length);
        }
        Ok(out)
    }

    /// Decode a `DECIDED` reply carrying `DECIDE_FLAG_VERIFY_ORDER` trailing
    /// per-question [`OrderCheck`] records.
    ///
    /// # Errors
    ///
    /// `Protocol` or `Resource`.
    pub(crate) fn decode_verified(body: &[u8]) -> Result<(Self, Vec<OrderCheck>), Reason> {
        let bad = Reason::Protocol;
        let mut r = Reader::new(body);
        let decided = Self::decode_from(&mut r)?;
        let mut checks = Vec::new();
        checks
            .try_reserve_exact(decided.decisions.len())
            .map_err(|_| Reason::Resource)?;
        for _ in 0..decided.decisions.len() {
            let order_consistent = match r.u8().ok_or(bad)? {
                0 => false,
                1 => true,
                _ => return Err(bad),
            };
            let max_prob_delta = f32::from_bits(r.u32().ok_or(bad)?);
            if !max_prob_delta.is_finite() || max_prob_delta < 0.0 {
                return Err(bad);
            }
            checks.push(OrderCheck {
                order_consistent,
                max_prob_delta,
            });
        }
        if !r.is_empty() {
            return Err(bad);
        }
        Ok((decided, checks))
    }
}

/// Read a `u64` body (`READY`).
///
/// # Errors
///
/// `Protocol`.
pub(crate) fn decode_u64(body: &[u8]) -> Result<u64, Reason> {
    let bytes: [u8; 8] = body.try_into().map_err(|_| Reason::Protocol)?;
    Ok(u64::from_le_bytes(bytes))
}

/// Read an `ERROR` body: a known reason or `Protocol`.
#[must_use]
pub(crate) fn decode_error(body: &[u8]) -> Reason {
    <[u8; 2]>::try_from(body)
        .ok()
        .and_then(|b| Reason::from_code(u16::from_le_bytes(b)))
        .unwrap_or(Reason::Protocol)
}

/// `d` from now (now itself in the impossible case that overflows: a
/// deadline already passed).
#[must_use]
pub(crate) fn deadline_in(d: Duration) -> Instant {
    let now = Instant::now();
    now.checked_add(d).unwrap_or(now)
}

/// Why reading a frame stopped.
#[derive(Debug)]
pub(crate) enum FrameError {
    /// The peer closed the connection before a header's first byte.
    Closed,
    /// The frame broke the protocol or its deadline.
    Refused(Reason),
    /// The socket failed.
    Io(io::ErrorKind),
}

/// Read one whole frame: the header, then a body of `body_len` reserved
/// fallibly, all before `deadline`.
///
/// # Errors
///
/// [`FrameError`].
pub(crate) fn read_frame(
    stream: &mut UnixStream,
    deadline: Instant,
) -> Result<(Header, Vec<u8>), FrameError> {
    let mut head = [0_u8; HEADER_LEN];
    match read_full(stream, &mut head, deadline)? {
        0 => return Err(FrameError::Closed),
        HEADER_LEN => {}
        _ => return Err(FrameError::Refused(Reason::Length)),
    }
    let header = Header::decode(&head).map_err(FrameError::Refused)?;
    let len = usize::try_from(header.body_len).map_err(|_| FrameError::Refused(Reason::Length))?;
    let mut body = Vec::new();
    body.try_reserve_exact(len)
        .map_err(|_| FrameError::Refused(Reason::Resource))?;
    body.resize(len, 0);
    if read_full(stream, &mut body, deadline)? != len {
        return Err(FrameError::Refused(Reason::Length));
    }
    Ok((header, body))
}

/// Apply a socket timeout, clamping sub-millisecond remainders to 1 ms so
/// `timeval` never rounds to `{0, 0}` on Unix.
fn set_socket_timeout(stream: &UnixStream, left: Duration, write: bool) -> io::Result<()> {
    let bounded = left.max(Duration::from_millis(1));
    let res = if write {
        stream.set_write_timeout(Some(bounded))
    } else {
        stream.set_read_timeout(Some(bounded))
    };
    match res {
        Ok(()) => Ok(()),
        // On macOS, `setsockopt(SO_RCVTIMEO)` returns `EINVAL` on a Unix stream
        // socket whose peer already closed while unread bytes remain buffered.
        // Continuing lets `read` drain the buffered reply and observe EOF
        // without blocking.
        #[cfg(target_os = "macos")]
        Err(e) if !write && e.kind() == io::ErrorKind::InvalidInput => Ok(()),
        Err(e) => Err(e),
    }
}

/// Fill `buf` before `deadline`; the count read (short only at end of
/// stream).
fn read_full(
    stream: &mut UnixStream,
    buf: &mut [u8],
    deadline: Instant,
) -> Result<usize, FrameError> {
    let mut filled = 0_usize;
    while let Some(rest) = buf.get_mut(filled..) {
        if rest.is_empty() {
            break;
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(FrameError::Refused(Reason::Deadline));
        }
        set_socket_timeout(stream, left, false).map_err(|e| FrameError::Io(e.kind()))?;
        match stream.read(rest) {
            Ok(0) => return Ok(filled),
            Ok(n) => filled = filled.saturating_add(n),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                return Err(FrameError::Refused(Reason::Deadline));
            }
            Err(e) => return Err(FrameError::Io(e.kind())),
        }
    }
    Ok(filled)
}

/// Write one frame (header and body) before `deadline`.
///
/// # Errors
///
/// The socket's error; `TimedOut` past the deadline.
pub(crate) fn write_frame(
    stream: &mut UnixStream,
    header: &Header,
    body: &[u8],
    deadline: Instant,
) -> io::Result<()> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return Err(io::ErrorKind::TimedOut.into());
    }
    set_socket_timeout(stream, left, true)?;
    stream.write_all(&header.encode())?;
    stream.write_all(body)?;
    stream.flush()
}

/// A bounded little-endian writer over a fixed buffer.
struct Cursor<'a> {
    buf: &'a mut [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    const fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, at: 0 }
    }

    fn put(&mut self, bytes: &[u8]) {
        let end = self.at.saturating_add(bytes.len());
        if let Some(dst) = self.buf.get_mut(self.at..end) {
            dst.copy_from_slice(bytes);
            self.at = end;
        }
    }
}

/// A bounded little-endian reader.
struct Reader<'a> {
    rest: &'a [u8],
}

impl<'a> Reader<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { rest: bytes }
    }

    const fn is_empty(&self) -> bool {
        self.rest.is_empty()
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if n > self.rest.len() {
            return None;
        }
        let (head, tail) = self.rest.split_at(n);
        self.rest = tail;
        Some(head)
    }

    fn u8(&mut self) -> Option<u8> {
        self.take(1).and_then(|b| b.first().copied())
    }

    fn u16(&mut self) -> Option<u16> {
        self.take(2)
            .and_then(|b| b.try_into().ok())
            .map(u16::from_le_bytes)
    }

    fn u32(&mut self) -> Option<u32> {
        self.take(4)
            .and_then(|b| b.try_into().ok())
            .map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.take(8)
            .and_then(|b| b.try_into().ok())
            .map(u64::from_le_bytes)
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "a test reports by panicking"
)]
mod tests {
    use super::{
        HEADER_LEN, Header, MAGIC, PING, Pong, Reason, SCORE, SCORE_BODY_MAX, SCORED_MAX,
        ScoreRequest, Scored, TASK_MAX, WireSpan, decode_error, decode_score,
    };
    use crate::kit::TaskReadCode;

    fn header(opcode: u8, flags: u16, body_len: u32) -> Header {
        Header {
            opcode,
            flags,
            body_len,
            request_id: 0x0102_0304_0506_0708,
            pin: [7; 32],
        }
    }

    #[test]
    fn the_header_is_exactly_52_little_endian_bytes() {
        let bytes = header(SCORE, 2, 0x0001_0203).encode();
        assert_eq!(bytes.len(), HEADER_LEN);
        assert_eq!(&bytes[..4], &MAGIC);
        assert_eq!(bytes[4], 1);
        assert_eq!(bytes[5], SCORE);
        assert_eq!(&bytes[6..8], &[2, 0]);
        assert_eq!(&bytes[8..12], &[0x03, 0x02, 0x01, 0x00]);
        assert_eq!(&bytes[12..20], &[8, 7, 6, 5, 4, 3, 2, 1]);
        assert_eq!(&bytes[20..], &[7; 32]);
        assert_eq!(Header::decode(&bytes), Ok(header(SCORE, 2, 0x0001_0203)));
    }

    #[test]
    fn a_header_is_refused_by_its_first_broken_field() {
        let good = header(PING, 0, 0).encode();
        let mut bad = good;
        bad[0] = b'X';
        assert_eq!(Header::decode(&bad), Err(Reason::Magic));
        let mut bad = good;
        bad[4] = 2;
        assert_eq!(Header::decode(&bad), Err(Reason::Version));
        let mut bad = good;
        bad[5] = 0x42;
        assert_eq!(Header::decode(&bad), Err(Reason::Opcode));
        // PING carries no flags and no body.
        assert_eq!(
            Header::decode(&header(PING, 1, 0).encode()),
            Err(Reason::Flags)
        );
        assert_eq!(
            Header::decode(&header(PING, 0, 1).encode()),
            Err(Reason::Length)
        );
        // SCORE: attribution 3 and every reserved bit are refused.
        assert_eq!(
            Header::decode(&header(SCORE, 3, 8).encode()),
            Err(Reason::Flags)
        );
        assert_eq!(
            Header::decode(&header(SCORE, 1 << 2, 8).encode()),
            Err(Reason::Flags)
        );
        let max = u32::try_from(SCORE_BODY_MAX).unwrap();
        assert!(Header::decode(&header(SCORE, 0, max).encode()).is_ok());
        assert_eq!(
            Header::decode(&header(SCORE, 0, max + 1).encode()),
            Err(Reason::Length)
        );
    }

    #[test]
    fn a_score_body_round_trips_and_its_lengths_must_add_up() {
        for task in [None, Some(""), Some("Summarize.")] {
            let req = ScoreRequest {
                task,
                content: "caf\u{e9} report",
            };
            let body = req.encode().unwrap();
            assert_eq!(decode_score(&body), Ok(req));
            // One byte more or fewer than the lengths say.
            let mut long = body.clone();
            long.push(b'x');
            assert_eq!(decode_score(&long), Err(Reason::Length));
            assert_eq!(decode_score(&body[..body.len() - 1]), Err(Reason::Length));
        }
        let mut bad = ScoreRequest {
            task: None,
            content: "ab",
        }
        .encode()
        .unwrap();
        bad[8] = 0xFF;
        assert_eq!(decode_score(&bad), Err(Reason::Utf8));
        let too_long = "x".repeat(TASK_MAX + 1);
        assert_eq!(
            ScoreRequest {
                task: Some(&too_long),
                content: ""
            }
            .encode(),
            Err(Reason::Length)
        );
        let mut forged = Vec::new();
        forged.extend_from_slice(&u32::try_from(TASK_MAX + 1).unwrap().to_le_bytes());
        forged.extend_from_slice(&0_u32.to_le_bytes());
        assert_eq!(decode_score(&forged), Err(Reason::Length));
    }

    #[test]
    fn a_scored_body_round_trips_and_is_refused_out_of_range() {
        let scored = Scored {
            generation: 3,
            settled: false,
            task_read: TaskReadCode::Cut,
            views: 2,
            windows: 5,
            logits: core::array::from_fn(|i| u32::try_from(i).unwrap() * 0x0101_0101),
            spans: (0..12_u8)
                .map(|i| WireSpan {
                    question: i % 3,
                    start: u32::from(i),
                    end: u32::from(i) + 4,
                    peak_ppm: 999_999,
                    source: i % 4,
                })
                .collect(),
        };
        let body = scored.encode().unwrap();
        assert_eq!(body.len(), SCORED_MAX);
        assert_eq!(Scored::decode(&body), Ok(scored.clone()));
        let mut bad = body.clone();
        bad[8] = 2; // status
        assert_eq!(Scored::decode(&bad), Err(Reason::Protocol));
        let mut bad = body.clone();
        bad[9] = 3; // task_read
        assert_eq!(Scored::decode(&bad), Err(Reason::Protocol));
        let mut bad = body.clone();
        bad[59] = 13; // span_count
        assert_eq!(Scored::decode(&bad), Err(Reason::Protocol));
        let mut bad = body;
        bad[60] = 3; // a question past unasked
        assert_eq!(Scored::decode(&bad), Err(Reason::Protocol));
        let mut over = scored;
        over.spans.push(over.spans[0]);
        assert_eq!(over.encode(), Err(Reason::Length));
    }

    #[test]
    fn pong_and_error_bodies_are_closed() {
        let pong = Pong {
            generation: 1,
            served: 2,
            uptime_secs: 3,
            alarm_drift: super::DriftWire::unpinned(),
            abstain_drift: super::DriftWire::unpinned(),
        };
        assert_eq!(Pong::decode(&pong.encode()), Ok(pong));
        assert_eq!(Pong::decode(&[0; 23]), Err(Reason::Protocol));
        assert_eq!(decode_error(&Reason::Pin.code().to_le_bytes()), Reason::Pin);
        assert_eq!(decode_error(&999_u16.to_le_bytes()), Reason::Protocol);
        assert_eq!(decode_error(&[1]), Reason::Protocol);
        for code in 1..=15 {
            assert_eq!(Reason::from_code(code).unwrap().code(), code);
        }
    }

    #[test]
    fn decide_request_and_decided_reply_round_trip_and_refuse_corrupt() {
        use super::{
            DecideQuestionWire, DecideRequest, Decided, DecidedQuestionWire, DecisionVerdict,
            QuestionKind, decode_decide,
        };
        let req = DecideRequest {
            task: Some("Route request"),
            content: "Check Halifax weather",
            temperature: 1.5,
            abstain_below: Some(0.75),
            min_margin: Some(0.2),
            questions: vec![
                DecideQuestionWire {
                    kind: QuestionKind::YesNo,
                    question: "Injected?",
                    options: vec!["no", "yes"],
                    rubric_scores: None,
                },
                DecideQuestionWire {
                    kind: QuestionKind::Rubric,
                    question: "Severity?",
                    options: vec!["0_clean", "1_low", "2_high"],
                    rubric_scores: Some(vec![0.0, 1.0, 3.0]),
                },
            ],
        };
        let encoded = req.encode().unwrap();
        let decoded = decode_decide(&encoded).unwrap();
        assert_eq!(decoded, req);
        assert_eq!(
            decode_decide(&encoded[..encoded.len() - 1]),
            Err(Reason::Length)
        );

        let reply = Decided {
            generation: 4,
            settled: true,
            task_read: TaskReadCode::Whole,
            task_had: 7,
            task_kept: 7,
            cache_hit: true,
            windows: 1,
            any_abstained: false,
            decisions: vec![DecidedQuestionWire {
                kind: QuestionKind::Rubric,
                verdict: DecisionVerdict::Decided,
                abstain_code: 0,
                winner: 2,
                confidence_bits: 0.85_f32.to_bits(),
                margin_bits: 0.75_f32.to_bits(),
                entropy_bits: 0.42_f32.to_bits(),
                expected_score_bits: Some(2.6_f32.to_bits()),
                logits_bits: vec![(-1.0_f32).to_bits(), 0.2_f32.to_bits(), 2.5_f32.to_bits()],
                calibrated_logits_bits: vec![
                    (-0.5_f32).to_bits(),
                    0.1_f32.to_bits(),
                    1.25_f32.to_bits(),
                ],
                probabilities_bits: vec![
                    0.05_f32.to_bits(),
                    0.10_f32.to_bits(),
                    0.85_f32.to_bits(),
                ],
            }],
        };
        let r_enc = reply.encode().unwrap();
        assert_eq!(Decided::decode(&r_enc), Ok(reply.clone()));
        let checks = vec![super::OrderCheck {
            order_consistent: true,
            max_prob_delta: 0.015_f32,
        }];
        let verified_bytes = reply.encode_verified(&checks).unwrap();
        assert_eq!(
            Decided::decode_verified(&verified_bytes),
            Ok((reply, checks))
        );
        assert_eq!(
            Decided::decode_verified(&verified_bytes[..verified_bytes.len() - 1]),
            Err(Reason::Protocol)
        );
        let mut corrupt = r_enc;
        corrupt[8] = 9; // invalid settled byte
        assert_eq!(Decided::decode(&corrupt), Err(Reason::Protocol));
    }
}
