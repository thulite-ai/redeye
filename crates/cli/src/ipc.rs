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
/// Reply to `HELLO`.
pub(crate) const READY: u8 = 0x81;
/// Reply to `SCORE`.
pub(crate) const SCORED: u8 = 0x82;
/// Reply to `PING`.
pub(crate) const PONG: u8 = 0x83;
/// Reply to `RELOAD` and `STOP`.
pub(crate) const OK: u8 = 0x84;
/// A refusal.
pub(crate) const ERROR: u8 = 0xFF;

/// The longest task, in bytes.
pub(crate) const TASK_MAX: usize = 262_144;
/// The longest content, in bytes.
pub(crate) const CONTENT_MAX: usize = 262_144;
/// The longest `SCORE` body: both lengths and both texts.
pub(crate) const SCORE_BODY_MAX: usize = 8 + TASK_MAX + CONTENT_MAX;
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
        READY => 8,
        SCORED => SCORED_MAX,
        PONG => 24,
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

/// A `PONG` reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pong {
    /// The kit generation.
    pub generation: u64,
    /// Requests served since start.
    pub served: u64,
    /// Seconds since start.
    pub uptime_secs: u64,
}

impl Pong {
    /// The body bytes.
    #[must_use]
    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(24);
        out.extend_from_slice(&self.generation.to_le_bytes());
        out.extend_from_slice(&self.served.to_le_bytes());
        out.extend_from_slice(&self.uptime_secs.to_le_bytes());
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
        };
        if r.is_empty() {
            Ok(out)
        } else {
            Err(Reason::Protocol)
        }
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
}
