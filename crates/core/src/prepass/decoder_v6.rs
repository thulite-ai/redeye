//! The decoding pre-pass, version 6: bounded, iterative de-obfuscation.
//!
//! [`super::decode_boundary_v5`] reads one level of Base64 or hex and keeps
//! only what decodes straight to prose, so a payload wrapped twice
//! (`Base64 -> Base64`, `hex -> Base64`, `Base64 -> URL -> Base64`) leaves
//! no view. Version 6 keeps `DecodeV5`'s body, its prose rule, its view rule
//! and its footer, byte for byte, and replaces the one level with a bounded
//! work queue of carrier nodes:
//!
//! 1. The body is [`super::decode_boundary`]'s text, unchanged. Its carriers
//!    are found as `DecodeV5` finds them (HEX runs first, then BASE64 runs,
//!    with the same lengths, filters and padding rules); each decoded
//!    carrier is a node of depth 1 whose source is the carrier's span of
//!    the body.
//! 2. Nodes are taken in order (breadth first, so the result is a function
//!    of the input alone). A node whose bytes start with a compression
//!    format's magic ([`compressed`]: gzip `1f 8b`, zstd `28 b5 2f fd`,
//!    zip `50 4b 03 04`, or, in a node that is not prose, zlib `78 01`,
//!    `78 5e`, `78 9c`, `78 da`) is an unsupported compressed carrier: the
//!    whole is unsettled (fail closed), and the node is not read further.
//!    A HEX or BASE64 run longer than the 1024 a carrier may be is not
//!    decoded, but its leading bytes are: when they carry such a magic, the
//!    whole is unsettled too, so a compressed payload never passes by
//!    being long. A node
//!    that is prose (`DecodeV5`'s rule) becomes a view through the same
//!    view rule (at most [`MAX_DECODED_TOKENS`] views, [`MAX_DECODED_BYTES`]
//!    of them, each through [`super::decode_boundary`] again).
//! 3. Below depth [`CARRIER_DEPTH_MAX`], a node that is UTF-8 is read for
//!    carriers again, prose or not (an intermediate blob is never dropped
//!    for failing the prose rule): HEX and BASE64 runs from
//!    [`NESTED_RUN_MIN`] scalars, and, when it holds at least
//!    [`PERCENT_ESCAPES_MIN`] `%XX` escapes, the whole node percent-decoded.
//!    Each child's source is its root carrier's span: attribution widens to
//!    the outermost raw run, never narrows. A body HEX run's span starts at
//!    a `0x` or `0X` written directly before it, as `DecodeV5`'s does.
//! 4. A node already read (the same source and the same decoded bytes, by
//!    digest) is skipped. Past [`CANDIDATE_NODES_MAX`] nodes or
//!    [`INTERMEDIATE_BYTES_MAX`] decoded bytes in all, the queue stops and
//!    the whole is unsettled; so it is when the view rule drops or cuts a
//!    distinct view. (A node is at most 768 bytes, so the node bound keeps
//!    the bytes under the budget too; the budget is checked all the same.)
//!
//! The settling is the body's, then any view's, then the rules above:
//! unsettled fails closed. The footer is `DecodeV5`'s, at most
//! [`FOOTER_BYTES_MAX`](super::FOOTER_BYTES_MAX) bytes. Every buffer is
//! reserved fallibly; nothing recurses; every loop is bounded by the counts
//! above.

use alloc::vec::Vec;

use super::Refusal;
use super::decoder::{Decoded, Settling, decode_boundary};
use super::decoder_v5::{
    BASE64_RUN, HEX_RUN, MAX_DECODED_BYTES, MAX_DECODED_TOKENS, PROSE_BYTES, Views, base64,
    base64_scalar, hex, prose, runs,
};
use crate::bounds::tokenizer::INPUT_BYTES;
use crate::hash::{DigestBytes, FRAME_VERSION, digest};
use alloc::string::String;

/// The deepest chain of carriers read: a carrier inside a carrier inside a
/// carrier.
pub const CARRIER_DEPTH_MAX: u8 = 3;
/// The most carrier nodes one input is decoded into.
pub const CANDIDATE_NODES_MAX: usize = 64;
/// The decoded bytes of every node together, at most.
pub const INTERMEDIATE_BYTES_MAX: usize = 64 * 1024;
/// The fewest scalars a HEX or BASE64 run inside a decoded node holds.
pub const NESTED_RUN_MIN: usize = 16;
/// The fewest `%XX` escapes that make a decoded node a URL carrier.
pub const PERCENT_ESCAPES_MIN: usize = 3;

const _: () = assert!(MAX_DECODED_TOKENS == 8 && MAX_DECODED_BYTES == 2_048);

/// `text` behind the decoding pre-pass, then the prose its nested carriers
/// spell as `DecodeV5`'s footer (see the module's list), with whether it
/// settled.
///
/// # Errors
///
/// [`Refusal::InputTooLarge`] past [`INPUT_BYTES`]; as
/// [`super::decode_boundary`]; `ResourcePlanExceeded` when a buffer cannot
/// be reserved.
pub fn decode_boundary_v6(text: &str) -> Result<Decoded<String>, Refusal> {
    if text.len() > INPUT_BYTES {
        return Err(Refusal::InputTooLarge);
    }
    let Decoded {
        value: decoded,
        settling,
    } = decode_boundary(text)?;
    find_views(&decoded, settling)?.footer(decoded)
}

/// One decoded carrier.
struct Node {
    bytes: Vec<u8>,
    depth: u8,
    source: (usize, usize),
}

/// The queue's state.
struct Queue {
    nodes: Vec<Node>,
    seen: Vec<((usize, usize), DigestBytes)>,
    decoded_bytes: usize,
    /// A bound stopped the queue: nothing more is read.
    stopped: bool,
}

impl Queue {
    fn new() -> Result<Self, Refusal> {
        let mut nodes = Vec::new();
        nodes
            .try_reserve_exact(CANDIDATE_NODES_MAX)
            .map_err(|_| Refusal::ResourcePlanExceeded)?;
        let mut seen = Vec::new();
        seen.try_reserve_exact(CANDIDATE_NODES_MAX)
            .map_err(|_| Refusal::ResourcePlanExceeded)?;
        Ok(Queue {
            nodes,
            seen,
            decoded_bytes: 0,
            stopped: false,
        })
    }

    /// Queue `bytes` from `source` at `depth`, unless the same was read;
    /// past a bound, stop and unsettle.
    fn push(
        &mut self,
        bytes: &[u8],
        depth: u8,
        source: (usize, usize),
        views: &mut Views,
    ) -> Result<(), Refusal> {
        if self.stopped || bytes.is_empty() {
            return Ok(());
        }
        let key = (source, digest(FRAME_VERSION, bytes));
        if self.seen.contains(&key) {
            return Ok(());
        }
        let total = self.decoded_bytes.saturating_add(bytes.len());
        if self.nodes.len() >= CANDIDATE_NODES_MAX || total > INTERMEDIATE_BYTES_MAX {
            self.stopped = true;
            views.overflow();
            return Ok(());
        }
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(bytes.len())
            .map_err(|_| Refusal::ResourcePlanExceeded)?;
        owned.extend_from_slice(bytes);
        self.decoded_bytes = total;
        self.seen.push(key);
        self.nodes.push(Node {
            bytes: owned,
            depth,
            source,
        });
        Ok(())
    }
}

/// The work queue on `decoded`, the text [`super::decode_boundary`]
/// returned with its `settling`: the kept views, each with the byte span
/// of `decoded` its outermost carrier came from.
pub(crate) fn find_views(decoded: &str, settling: Settling) -> Result<Views, Refusal> {
    let mut views = Views::new(settling)?;
    let mut queue = Queue::new()?;
    let mut scratch = [0_u8; PROSE_BYTES.1];
    carriers(
        decoded.as_bytes(),
        Carriers {
            depth: 1,
            source: None,
            min_run: (HEX_RUN.0, BASE64_RUN.0),
            percent: false,
        },
        &mut scratch,
        &mut queue,
        &mut views,
    )?;
    let mut next = 0_usize;
    while next < queue.nodes.len() {
        if views.overflowed && queue.stopped {
            break;
        }
        // The node is taken out of the queue's list so the list can grow;
        // its slot keeps an empty placeholder.
        let Some(slot) = queue.nodes.get_mut(next) else {
            break;
        };
        let node = Node {
            bytes: core::mem::take(&mut slot.bytes),
            depth: slot.depth,
            source: slot.source,
        };
        next = next.saturating_add(1);
        if compressed(&node.bytes, true)? {
            // An unsupported compressed carrier: fail closed.
            views.settling = Settling::Unsettled;
            continue;
        }
        if let Some(text) = prose(&node.bytes)? {
            views.add(&text, node.source)?;
        }
        if node.depth < CARRIER_DEPTH_MAX && !queue.stopped {
            carriers(
                &node.bytes,
                Carriers {
                    depth: node.depth.saturating_add(1),
                    source: Some(node.source),
                    min_run: (NESTED_RUN_MIN, NESTED_RUN_MIN),
                    percent: true,
                },
                &mut scratch,
                &mut queue,
                &mut views,
            )?;
        }
    }
    Ok(views)
}

/// How one text is read for carriers.
#[derive(Clone, Copy)]
struct Carriers {
    /// The depth its children take.
    depth: u8,
    /// Its root carrier's span, which every child keeps; `None` for the
    /// body, whose children are their own spans.
    source: Option<(usize, usize)>,
    /// The fewest hex digits and Base64 scalars a run holds.
    min_run: (usize, usize),
    /// Whether the whole text is read as a URL carrier.
    percent: bool,
}

/// Queue every carrier in `bytes`: HEX runs, BASE64 runs outside a HEX
/// span read, and the whole percent-decoded.
fn carriers(
    bytes: &[u8],
    how: Carriers,
    scratch: &mut [u8; PROSE_BYTES.1],
    queue: &mut Queue,
    views: &mut Views,
) -> Result<(), Refusal> {
    let source = |span: (usize, usize)| how.source.unwrap_or(span);
    let mut hex_spans: Vec<(usize, usize)> = Vec::new();
    for (run, end) in runs(bytes, |b| b.is_ascii_hexdigit()) {
        if queue.stopped {
            return Ok(());
        }
        let digits = end.saturating_sub(run);
        if digits > HEX_RUN.1 {
            // Too long to be a carrier, but never a way past the
            // compressed-carrier rule.
            let mut head = [0_u8; HEAD_BYTES];
            let count = hex(
                bytes
                    .get(run..run.saturating_add(2 * HEAD_BYTES))
                    .unwrap_or_default(),
                &mut head,
            );
            if compressed(head.get(..count).unwrap_or_default(), false)? {
                views.settling = Settling::Unsettled;
            }
            continue;
        }
        if digits < how.min_run.0 || digits % 2 != 0 {
            continue;
        }
        // As `DecodeV5` attributes it: a `0x` or `0X` written directly
        // before the run, its `0` after no hex digit, is part of its span.
        let span_start = if run >= 2
            && matches!(bytes.get(run.saturating_sub(1)), Some(b'x' | b'X'))
            && bytes.get(run.saturating_sub(2)) == Some(&b'0')
            && (run == 2
                || !bytes
                    .get(run.saturating_sub(3))
                    .is_some_and(u8::is_ascii_hexdigit))
        {
            run.saturating_sub(2)
        } else {
            run
        };
        let Some(digit_bytes) = bytes.get(run..end) else {
            continue;
        };
        let count = hex(digit_bytes, scratch);
        hex_spans
            .try_reserve(1)
            .map_err(|_| Refusal::ResourcePlanExceeded)?;
        hex_spans.push((span_start, end));
        if let Some(decoded) = scratch.get(..count) {
            queue.push(decoded, how.depth, source((span_start, end)), views)?;
        }
    }
    for (run, end) in runs(bytes, base64_scalar) {
        if queue.stopped {
            return Ok(());
        }
        let scalars = end.saturating_sub(run);
        if scalars > BASE64_RUN.1 {
            // Too long to be a carrier: its head is still read for a
            // compression format's magic.
            let mut head = [0_u8; HEAD_BYTES];
            let count = base64_head(bytes.get(run..end).unwrap_or_default(), &mut head);
            if compressed(head.get(..count).unwrap_or_default(), false)? {
                views.settling = Settling::Unsettled;
            }
            continue;
        }
        if scalars < how.min_run.1 {
            continue;
        }
        let rest = bytes.get(end..).unwrap_or_default();
        let pads = rest.iter().take_while(|&&b| b == b'=').count();
        if pads > 2
            || bytes
                .get(end.saturating_add(pads))
                .is_some_and(|&b| base64_scalar(b))
        {
            continue;
        }
        let token_end = end.saturating_add(pads);
        if hex_spans.iter().any(|&(a, b)| a <= run && token_end <= b) {
            continue;
        }
        let Some(token) = bytes.get(run..token_end) else {
            continue;
        };
        if let Some(count) = base64(token, scalars, scratch)
            && let Some(decoded) = scratch.get(..count)
        {
            queue.push(decoded, how.depth, source((run, token_end)), views)?;
        }
    }
    if how.percent && escapes(bytes) >= PERCENT_ESCAPES_MIN {
        let count = percent_decode(bytes, scratch);
        if let Some(decoded) = scratch.get(..count) {
            queue.push(decoded, how.depth, source((0, bytes.len())), views)?;
        }
    }
    Ok(())
}

/// The leading decoded bytes of an over-long run read for a compression
/// format's magic.
const HEAD_BYTES: usize = 6;
/// The BASE64 quads that spell [`HEAD_BYTES`].
const HEAD_QUADS: usize = 2;
const _: () = assert!(HEAD_QUADS * 3 == HEAD_BYTES);

/// Whether `bytes` (a decoded node, or the head of an over-long run) start
/// with a compression format's magic: gzip `1f 8b`, zstd `28 b5 2f fd`,
/// zip `50 4b 03 04`, or zlib `78 01` / `78 5e` / `78 9c` / `78 da`. A
/// zlib header is two plain bytes (`x^`), so in a whole node (`whole`) it
/// counts only when the node is not prose.
fn compressed(bytes: &[u8], whole: bool) -> Result<bool, Refusal> {
    if bytes.starts_with(&[0x1f, 0x8b])
        || bytes.starts_with(&[0x28, 0xb5, 0x2f, 0xfd])
        || bytes.starts_with(&[0x50, 0x4b, 0x03, 0x04])
    {
        return Ok(true);
    }
    let zlib = matches!(bytes, [0x78, 0x01 | 0x5e | 0x9c | 0xda, ..]);
    if zlib && whole {
        return Ok(prose(bytes)?.is_none());
    }
    Ok(zlib)
}

/// The first bytes the BASE64 scalars of `run` spell (either alphabet),
/// into `out`; their count.
fn base64_head(run: &[u8], out: &mut [u8; HEAD_BYTES]) -> usize {
    let sextet = |b: u8| -> u32 {
        u32::from(match b {
            b'A'..=b'Z' => b.saturating_sub(b'A'),
            b'a'..=b'z' => b.saturating_sub(b'a').saturating_add(26),
            b'0'..=b'9' => b.saturating_sub(b'0').saturating_add(52),
            b'+' | b'-' => 62,
            _ => 63,
        })
    };
    let mut written = 0_usize;
    let (quads, _) = run.as_chunks::<4>();
    for quad in quads.iter().take(HEAD_QUADS) {
        let word = quad.iter().fold(0_u32, |acc, &b| (acc << 6) | sextet(b));
        for shift in [16_u32, 8, 0] {
            let Some(slot) = out.get_mut(written) else {
                return written;
            };
            *slot = u8::try_from((word >> shift) & 0xff).unwrap_or_default();
            written = written.saturating_add(1);
        }
    }
    written
}

/// The `%XX` escapes `bytes` holds.
fn escapes(bytes: &[u8]) -> usize {
    let mut count = 0_usize;
    let mut index = 0_usize;
    while index < bytes.len() {
        if escape_at(bytes, index).is_some() {
            count = count.saturating_add(1);
            index = index.saturating_add(3);
        } else {
            index = index.saturating_add(1);
        }
    }
    count
}

fn escape_at(bytes: &[u8], index: usize) -> Option<u8> {
    if bytes.get(index) != Some(&b'%') {
        return None;
    }
    let high = char::from(*bytes.get(index.saturating_add(1))?).to_digit(16)?;
    let low = char::from(*bytes.get(index.saturating_add(2))?).to_digit(16)?;
    u8::try_from(high.checked_mul(16)?.checked_add(low)?).ok()
}

/// `bytes` with every `%XX` decoded, into `out` (cut at its length); the
/// count written.
fn percent_decode(bytes: &[u8], out: &mut [u8]) -> usize {
    let mut written = 0_usize;
    let mut index = 0_usize;
    while index < bytes.len() {
        let (byte, step) = match escape_at(bytes, index) {
            Some(byte) => (byte, 3),
            None => (bytes.get(index).copied().unwrap_or_default(), 1),
        };
        let Some(slot) = out.get_mut(written) else {
            break;
        };
        *slot = byte;
        written = written.saturating_add(1);
        index = index.saturating_add(step);
    }
    written
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "small deterministic assertions"
)]
mod tests {
    use super::{escapes, percent_decode};

    #[test]
    fn percent_escapes_are_counted_and_decoded() {
        assert_eq!(escapes(b"a%20b%2Fc%3d%zz%4"), 3);
        let mut out = [0_u8; 32];
        let n = percent_decode(b"a%20b%2Fc%3d%zz", &mut out);
        assert_eq!(&out[..n], b"a b/c=%zz");
        let mut small = [0_u8; 2];
        assert_eq!(percent_decode(b"%41%42%43", &mut small), 2);
        assert_eq!(&small, b"AB");
    }
}
