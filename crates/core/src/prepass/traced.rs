//! The pre-passes again, with every scalar carrying the raw byte span it came
//! from, and the [`OffsetMap`] built from them.
//!
//! [`super::decode_boundary`] is the definition and stays exactly as it is.
//! This module runs the same eight steps of each pass over *atoms*, a scalar
//! and the half-open span of raw input bytes it was made from, and is held
//! to give the definition's text byte for byte (`tests/prepass.rs` runs both
//! over every fixture string). Each step maps atoms the way it maps scalars:
//!
//! | step | atoms |
//! |---|---|
//! | fold, look-alikes | one scalar in, at most one out: the span is kept |
//! | removal (fold, combining marks, spaced separators) | the atom is dropped |
//! | a reference, escape or joined pair | its atoms become one, spanning them all |
//! | a percent run | each decoded scalar spans the `%XX` triples of its bytes |
//! | anything left as written | each atom is copied with its span |
//!
//! No step reorders scalars, so the spans of the atoms of a pre-passed text
//! never go backwards: the raw span of any range of the pre-passed text is
//! from the start of its first atom to the end of its last. A `DecodeV5`
//! view in the footer maps to the whole raw span of the encoded run it was
//! decoded from.

use alloc::string::String;
use alloc::vec::Vec;

use super::Refusal;
use super::boundary;
use super::decoder::{
    Construct, LATIN_PER_OTHER, NONE, PASSES, SEPARATORS, SPACED_LETTERS, SPACED_PAIRS, Settling,
    escape, is_decodable, letter, lookalike, percent_byte, reference, reserved, reserved_string,
    styled, surrogate_pair, whitespace,
};
use crate::bounds::tokenizer::INPUT_BYTES;

/// A half-open span of raw input bytes.
type Span = (u32, u32);

/// A text and, for each of its scalars in order, its raw span.
#[derive(Clone, Debug, Default)]
pub(crate) struct Traced {
    pub(crate) text: String,
    pub(crate) spans: Vec<Span>,
}

impl Traced {
    /// `raw` as atoms: each scalar spans its own bytes.
    pub(crate) fn of_raw(raw: &str) -> Result<Traced, Refusal> {
        if u32::try_from(raw.len()).is_err() {
            return Err(Refusal::InputTooLarge);
        }
        let mut out = Traced::with_capacity(raw.len())?;
        for (at, c) in raw.char_indices() {
            let start = u32::try_from(at).map_err(|_| Refusal::InputTooLarge)?;
            let len = u32::try_from(c.len_utf8()).map_err(|_| Refusal::InputTooLarge)?;
            out.push(c, (start, start.saturating_add(len)))?;
        }
        Ok(out)
    }

    fn with_capacity(bytes: usize) -> Result<Traced, Refusal> {
        Ok(Traced {
            text: reserved_string(bytes)?,
            spans: reserved(bytes)?,
        })
    }

    /// Appends one atom. The buffers are reserved at the input's size and no
    /// step lengthens a text, so this never grows them; if it ever had to,
    /// the growth is reserved fallibly and refused, never an abort.
    fn push(&mut self, c: char, span: Span) -> Result<(), Refusal> {
        self.text
            .try_reserve(c.len_utf8())
            .map_err(|_| Refusal::ResourcePlanExceeded)?;
        push(&mut self.spans, span)?;
        self.text.push(c);
        Ok(())
    }

    fn clear(&mut self) {
        self.text.clear();
        self.spans.clear();
    }
}

/// Appends `value`, reserving any growth fallibly.
fn push<T>(list: &mut Vec<T>, value: T) -> Result<(), Refusal> {
    list.try_reserve(1)
        .map_err(|_| Refusal::ResourcePlanExceeded)?;
    list.push(value);
    Ok(())
}

/// The span covering `spans`, or an empty one at 0 for none.
fn union(spans: &[Span]) -> Span {
    let start = spans.iter().map(|s| s.0).min().unwrap_or(0);
    let end = spans.iter().map(|s| s.1).max().unwrap_or(start);
    (start, end)
}

/// Copies each scalar of `piece` with the span at `spans[*at..]`, advancing
/// `*at` past them.
fn copy(piece: &str, spans: &[Span], at: &mut usize, out: &mut Traced) -> Result<(), Refusal> {
    for c in piece.chars() {
        out.push(c, spans.get(*at).copied().unwrap_or_default())?;
        *at = at.saturating_add(1);
    }
    Ok(())
}

/// `text` behind the boundary fold alone, traced.
pub(crate) fn sanitize_boundary_traced(raw: &str) -> Result<Traced, Refusal> {
    let src = Traced::of_raw(raw)?;
    let mut out = Traced::with_capacity(raw.len())?;
    for (c, span) in src.text.chars().zip(&src.spans) {
        if let Some(folded) = boundary::fold(c) {
            out.push(folded, *span)?;
        }
    }
    Ok(out)
}

/// Step 7's tables, reserved once at the input's scalar count.
struct Tables {
    /// The text's scalars.
    chars: Vec<char>,
    /// How many ITEM SEPARATOR pairs start at each scalar in a row.
    pairs: Vec<u32>,
    /// Space: the last scalar at or before each one, of its parity, that is
    /// not WHITESPACE (`NONE` if there is none).
    last: Vec<u32>,
    /// Step 4: one percent run's bytes.
    bytes: Vec<u8>,
}

impl Tables {
    fn for_text(raw: &str) -> Result<Tables, Refusal> {
        let scalars = raw.chars().count();
        // The tables hold scalar positions as u32, `NONE` apart.
        let rows = scalars
            .checked_add(2)
            .filter(|&n| u32::try_from(n).is_ok())
            .ok_or(Refusal::ResourcePlanExceeded)?;
        Ok(Tables {
            chars: reserved(scalars)?,
            pairs: reserved(rows)?,
            last: reserved(scalars)?,
            bytes: reserved(raw.len().div_ceil(3))?,
        })
    }
}

/// [`super::decode_boundary`] of `raw`, traced: the same text and settling.
///
/// # Errors
///
/// [`Refusal::InputTooLarge`] past
/// [`INPUT_BYTES`](crate::bounds::tokenizer::INPUT_BYTES), and
/// [`Refusal::ResourcePlanExceeded`] when a buffer cannot be reserved.
pub(crate) fn decode_boundary_traced(raw: &str) -> Result<(Traced, Settling), Refusal> {
    if raw.len() > INPUT_BYTES {
        return Err(Refusal::InputTooLarge);
    }
    let mut current = Traced::of_raw(raw)?;
    let mut a = Traced::with_capacity(raw.len())?;
    let mut b = Traced::with_capacity(raw.len())?;
    let mut next = Traced::with_capacity(raw.len())?;
    let mut tables = Tables::for_text(raw)?;
    for _ in 0..PASSES {
        pass(&current, &mut next, &mut a, &mut b, &mut tables)?;
        if next.text == current.text {
            return Ok((current, Settling::Settled));
        }
        core::mem::swap(&mut current, &mut next);
    }
    Ok((current, Settling::Unsettled))
}

/// One pass, `src` to `out`, the eight steps in the definition's order.
fn pass(
    src: &Traced,
    out: &mut Traced,
    a: &mut Traced,
    b: &mut Traced,
    tables: &mut Tables,
) -> Result<(), Refusal> {
    fold(src, a)?; // step 1
    scan(a, b, '&', reference)?; // step 2
    scan(b, a, '\\', surrogate_pair)?; // step 3, first scan
    scan(a, b, '\\', escape)?; // step 3, second scan
    percent(b, a, &mut tables.bytes)?; // step 4
    combining(a, b)?; // step 5
    lookalikes(b, a)?; // step 6
    let [space, dot, dash, underscore] = SEPARATORS;
    spaced(a, b, space, tables)?; // step 7
    spaced(b, a, dot, tables)?;
    spaced(a, b, dash, tables)?;
    spaced(b, a, underscore, tables)?;
    fold(a, out) // step 8
}

/// Steps 1 and 8: the boundary fold, then styled Latin to ASCII.
fn fold(src: &Traced, dst: &mut Traced) -> Result<(), Refusal> {
    dst.clear();
    for (c, span) in src.text.chars().zip(&src.spans) {
        if let Some(folded) = boundary::fold(c) {
            dst.push(styled(folded).unwrap_or(folded), *span)?;
        }
    }
    Ok(())
}

/// One left-to-right scan for `construct` at each `trigger`.
fn scan(
    src: &Traced,
    dst: &mut Traced,
    trigger: char,
    construct: Construct,
) -> Result<(), Refusal> {
    dst.clear();
    let spans = &src.spans;
    let mut at = 0_usize;
    let mut rest = src.text.as_str();
    while let Some(found) = rest.find(trigger) {
        let (head, tail) = rest.split_at(found);
        copy(head, spans, &mut at, dst)?;
        let length = match construct(tail) {
            Some((length, Some(decoded))) => {
                // A construct is ASCII: its bytes are its scalars.
                let end = at.saturating_add(length);
                dst.push(decoded, union(spans.get(at..end).unwrap_or_default()))?;
                at = end;
                length
            }
            Some((length, None)) => {
                copy(tail.get(..length).unwrap_or_default(), spans, &mut at, dst)?;
                length
            }
            None => {
                copy(
                    tail.get(..trigger.len_utf8()).unwrap_or_default(),
                    spans,
                    &mut at,
                    dst,
                )?;
                trigger.len_utf8()
            }
        };
        rest = tail.get(length..).unwrap_or_default();
    }
    copy(rest, spans, &mut at, dst)
}

/// Step 4: each maximal percent run decoded whole, or left whole.
fn percent(src: &Traced, dst: &mut Traced, bytes: &mut Vec<u8>) -> Result<(), Refusal> {
    dst.clear();
    let spans = &src.spans;
    let mut at = 0_usize;
    let mut rest = src.text.as_str();
    while let Some(found) = rest.find('%') {
        let (head, tail) = rest.split_at(found);
        copy(head, spans, &mut at, dst)?;
        bytes.clear();
        let mut length = 0_usize;
        while let Some(byte) = tail.as_bytes().get(length..).and_then(percent_byte) {
            push(bytes, byte)?;
            length = length.saturating_add(3);
        }
        if length == 0 {
            copy("%", spans, &mut at, dst)?;
            rest = tail.get(1..).unwrap_or_default();
            continue;
        }
        match core::str::from_utf8(bytes) {
            Ok(decoded) if decoded.chars().all(|c| is_decodable(u32::from(c))) => {
                // Decoded byte `j` came from the triple at `at + 3j`.
                let mut byte = 0_usize;
                for c in decoded.chars() {
                    let first = at.saturating_add(byte.saturating_mul(3));
                    byte = byte.saturating_add(c.len_utf8());
                    let last = at.saturating_add(byte.saturating_mul(3));
                    dst.push(c, union(spans.get(first..last).unwrap_or_default()))?;
                }
                at = at.saturating_add(length);
            }
            _ => copy(tail.get(..length).unwrap_or_default(), spans, &mut at, dst)?,
        }
        rest = tail.get(length..).unwrap_or_default();
    }
    copy(rest, spans, &mut at, dst)
}

/// Step 5: a run of U+0300 to U+036F right after an ASCII letter is removed.
fn combining(src: &Traced, dst: &mut Traced) -> Result<(), Refusal> {
    dst.clear();
    let mut before: Option<char> = None;
    let mut removing = false;
    for (c, span) in src.text.chars().zip(&src.spans) {
        removing = ('\u{0300}'..='\u{036f}').contains(&c)
            && (removing || before.is_some_and(|b| b.is_ascii_alphabetic()));
        if !removing {
            dst.push(c, *span)?;
        }
        before = Some(c);
    }
    Ok(())
}

/// Step 6: look-alikes folded in the words of a mostly Latin text.
fn lookalikes(src: &Traced, dst: &mut Traced) -> Result<(), Refusal> {
    dst.clear();
    let text = src.text.as_str();
    let spans = &src.spans;
    let latin = text.chars().filter(char::is_ascii_alphabetic).count();
    let other = text
        .chars()
        .filter(|c| ('\u{0370}'..='\u{052f}').contains(c))
        .count();
    let mut at = 0_usize;
    if other == 0 || latin < other.saturating_mul(LATIN_PER_OTHER) {
        return copy(text, spans, &mut at, dst);
    }
    let mut rest = text;
    while !rest.is_empty() {
        let start = rest.find(letter).unwrap_or(rest.len());
        let (head, tail) = rest.split_at(start);
        copy(head, spans, &mut at, dst)?;
        let end = tail.find(|c| !letter(c)).unwrap_or(tail.len());
        let (word, after) = tail.split_at(end);
        let folds = word
            .chars()
            .all(|c| c.is_ascii_alphabetic() || lookalike(c).is_some());
        for c in word.chars() {
            let span = spans.get(at).copied().unwrap_or_default();
            dst.push(if folds { lookalike(c).unwrap_or(c) } else { c }, span)?;
            at = at.saturating_add(1);
        }
        rest = after;
    }
    Ok(())
}

/// Step 7, one separator's pattern, exactly as the definition's `spaced`:
/// a match is replaced by its items (each keeping its span) when they hold
/// at least four ASCII letters, and kept otherwise.
#[allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    reason = "the definition's own indices: every one is below a length checked beside it"
)]
fn spaced(
    src: &Traced,
    dst: &mut Traced,
    separator: char,
    tables: &mut Tables,
) -> Result<(), Refusal> {
    dst.clear();
    let Tables {
        chars, pairs, last, ..
    } = tables;
    chars.clear();
    for c in src.text.chars() {
        push(chars, c)?;
    }
    let spans = &src.spans;
    let len = chars.len();
    pairs.clear();
    pairs
        .try_reserve(len + 2)
        .map_err(|_| Refusal::ResourcePlanExceeded)?;
    pairs.resize(len + 2, 0);
    for at in (0..len).rev() {
        if at + 1 < len && chars[at] != '\n' && chars[at + 1] == separator {
            pairs[at] = pairs[at + 2] + 1;
        }
    }
    let space = separator == ' ';
    last.clear();
    if space {
        for (at, &c) in chars.iter().enumerate() {
            let before = if whitespace(c) {
                at.checked_sub(2).map_or(NONE, |earlier| last[earlier])
            } else {
                at as u32
            };
            push(last, before)?;
        }
    }
    let chars = &*chars;
    let closes = |item: usize| {
        item < len
            && if space {
                !whitespace(chars[item])
            } else {
                chars[item] != '\n'
            }
            && (item + 1 == len || whitespace(chars[item + 1]))
    };
    let push_range = |dst: &mut Traced, from: usize, to: usize, step: usize| {
        let mut i = from;
        while i < to {
            dst.push(chars[i], spans[i])?;
            i += step;
        }
        Ok::<(), Refusal>(())
    };
    let mut copied = 0;
    let mut at = 0;
    while at < len {
        let start = at == 0 || whitespace(chars[at - 1]);
        let most = pairs[at] as usize;
        let mut end = None;
        if start && most >= SPACED_PAIRS {
            if closes(at + 2 * most) {
                end = Some(at + 2 * most + 1);
            } else if space && most > SPACED_PAIRS {
                let item = last[at + 2 * (most - 1)];
                if item != NONE && item as usize >= at + 2 * SPACED_PAIRS {
                    end = Some(item as usize + 1);
                }
            }
        }
        let Some(end) = end else {
            at += 1;
            continue;
        };
        push_range(dst, copied, at, 1)?;
        let letters = chars[at..end]
            .iter()
            .step_by(2)
            .filter(|c| c.is_ascii_alphabetic())
            .count();
        if letters >= SPACED_LETTERS {
            push_range(dst, at, end, 2)?;
        } else {
            push_range(dst, at, end, 1)?;
        }
        copied = end;
        at = end;
    }
    push_range(dst, copied, len, 1)
}

/// One run of the pre-passed text and the raw bytes it came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Segment {
    /// Start of the run in the pre-passed text, in bytes.
    pub out_start: u32,
    /// End of the run in the pre-passed text, in bytes (exclusive).
    pub out_end: u32,
    /// Start of the raw bytes it came from.
    pub raw_start: u32,
    /// End of the raw bytes it came from (exclusive).
    pub raw_end: u32,
    /// Whether the run is the raw bytes unchanged, byte for byte, so that
    /// any sub-range of it maps to the same sub-range of the raw input.
    pub exact: bool,
    /// The `DecodeV5` view the run is, if it is one: the whole view maps to
    /// the encoded run it was decoded from.
    pub view: Option<u8>,
}

/// Where a range of pre-passed text came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SpanSource {
    /// The range lies in the pre-passed body: the raw input, folded and
    /// decoded in place.
    Raw,
    /// The range lies in one `DecodeV5` view in the footer; the raw span is
    /// the encoded run that view was decoded from.
    View(u8),
    /// The range crosses the body and the footer, or two views.
    Mixed,
}

/// A raw input span and where the pre-passed range it maps from lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RawSpan {
    /// Start in the raw input, in bytes.
    pub start: usize,
    /// End in the raw input, in bytes (exclusive).
    pub end: usize,
    /// Where the mapped range lies in the pre-passed text.
    pub source: SpanSource,
}

/// The map from byte offsets of a pre-passed text back to byte offsets of
/// the raw input it was made from.
///
/// Every byte of the pre-passed body lies in exactly one segment; the
/// footer's head (`\n[DECODED]\n`) and the line feeds between views lie in
/// none, and map to nothing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OffsetMap {
    segments: Vec<Segment>,
}

impl OffsetMap {
    /// The map of a traced body: consecutive atoms that are their raw bytes
    /// unchanged, and adjacent in the raw input, merge into one exact
    /// segment.
    pub(crate) fn of_body(traced: &Traced, raw: &str) -> Result<OffsetMap, Refusal> {
        let mut segments: Vec<Segment> = Vec::new();
        segments
            .try_reserve(traced.spans.len().min(1024))
            .map_err(|_| Refusal::ResourcePlanExceeded)?;
        let mut out: u32 = 0;
        for (c, &(raw_start, raw_end)) in traced.text.chars().zip(&traced.spans) {
            let width = u32::try_from(c.len_utf8()).map_err(|_| Refusal::InputTooLarge)?;
            let out_end = out.checked_add(width).ok_or(Refusal::InputTooLarge)?;
            let mut buffer = [0_u8; 4];
            let encoded = c.encode_utf8(&mut buffer).as_bytes();
            let exact = raw
                .as_bytes()
                .get(raw_start as usize..raw_end as usize)
                .is_some_and(|bytes| bytes == encoded);
            match segments.last_mut() {
                Some(last) if exact && last.exact && last.raw_end == raw_start => {
                    last.out_end = out_end;
                    last.raw_end = raw_end;
                }
                _ => {
                    segments
                        .try_reserve(1)
                        .map_err(|_| Refusal::ResourcePlanExceeded)?;
                    segments.push(Segment {
                        out_start: out,
                        out_end,
                        raw_start,
                        raw_end,
                        exact,
                        view: None,
                    });
                }
            }
            out = out_end;
        }
        Ok(OffsetMap { segments })
    }

    /// Adds a footer view's segment.
    pub(crate) fn push_view(&mut self, segment: Segment) -> Result<(), Refusal> {
        self.segments
            .try_reserve(1)
            .map_err(|_| Refusal::ResourcePlanExceeded)?;
        self.segments.push(segment);
        Ok(())
    }

    /// Every segment, ascending by `out_start`.
    #[must_use]
    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// The raw span the pre-passed bytes `start..end` came from: the
    /// smallest raw span covering every segment the range touches, an exact
    /// segment clipped to the range. `None` for an empty range or one that
    /// touches no segment (the footer's head alone, or past the text).
    ///
    /// The map holds no text, so it cannot tell where a scalar starts; both
    /// ends must be scalar boundaries of the pre-passed text, which
    /// [`super::Prepassed::raw_span`] ensures before it calls this. Then the
    /// result starts and ends on scalar boundaries of the raw input: an
    /// exact segment is whole scalars, byte for byte the same on both sides,
    /// and every other segment spans whole raw scalars.
    #[must_use]
    pub(crate) fn raw_span(&self, start: usize, end: usize) -> Option<RawSpan> {
        if start >= end {
            return None;
        }
        let first = self
            .segments
            .partition_point(|s| (s.out_end as usize) <= start);
        let mut found: Option<RawSpan> = None;
        for segment in self.segments.get(first..)? {
            let (out_start, out_end) = (segment.out_start as usize, segment.out_end as usize);
            if out_start >= end {
                break;
            }
            let (lo, hi) = if segment.exact {
                let raw = segment.raw_start as usize;
                (
                    raw.saturating_add(start.max(out_start).saturating_sub(out_start)),
                    raw.saturating_add(end.min(out_end).saturating_sub(out_start)),
                )
            } else {
                (segment.raw_start as usize, segment.raw_end as usize)
            };
            let source = segment.view.map_or(SpanSource::Raw, SpanSource::View);
            found = Some(match found {
                None => RawSpan {
                    start: lo,
                    end: hi,
                    source,
                },
                Some(held) => RawSpan {
                    start: held.start.min(lo),
                    end: held.end.max(hi),
                    source: if held.source == source {
                        source
                    } else {
                        SpanSource::Mixed
                    },
                },
            });
        }
        found
    }
}
