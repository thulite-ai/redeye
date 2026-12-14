//! The decoding pre-pass, version 5: bounded, two-level de-obfuscation. It
//! runs [`super::decode_boundary`] first and leaves its text exactly as it
//! is. [`decode_boundary_v5`] then reads the
//! decoded text for two encodings a reader undoes without a key, Base64 and
//! hex, and appends what they spell as a footer only when it is prose: the
//! text itself is never rewritten, so a token, hash or key stays as written.
//! Its definition is the reference function `decode_v5`
//! (`reference/python/sanitize_v5.py`, sha256
//! `120078d5bd86414024cb84619f8738c44219b9f117810f55c5bba378b0163005`); every
//! scan below is that file's regular expression written out as a linear,
//! non-backtracking scan over ASCII bytes.
//!
//! On the text [`super::decode_boundary`] returns, in this order:
//!
//! 1. HEX: each maximal run of 32 to 1024 ASCII hex digits, of even length,
//!    is read as bytes. Its span starts at a `0x` or `0X` written directly
//!    before it when the `0` follows no hex digit (or starts the text).
//! 2. BASE64: each maximal run of 24 to 1024 of `A-Z a-z 0-9 + / _ -`
//!    (whatever stands before it: an `=` does, so `key=` and `?data=` values
//!    are read), then at most two `=`, then no run scalar, is read as
//!    Base64. The run and its `=` are at most 1024 bytes. A run inside a
//!    HEX span that was prose is skipped. A run is not read when it holds
//!    `_` or `-`, no digit, a lowercase letter and no uppercase one (an
//!    identifier), or when it holds three `-` or more in at most 40 bytes
//!    (a UUID). The data scalars (all but the `=`) must not be one more than
//!    a multiple of four, nor may the run's length with its `=` be one more.
//!    A run holding `_` or `-` reads `-` and `+` as 62 and `_` and `/` as 63
//!    and takes any `=` it has; any other run must carry exactly the `=` its
//!    data needs (0, 2 or 1 for 0, 2 or 3 data scalars past a multiple of
//!    four). Leftover bits are dropped.
//! 3. PROSE: decoded bytes are prose when there are 12 to 768 of them, none
//!    is a C0 control but TAB, LF and CR or U+007F, at least 92 in 100 are
//!    TAB, LF, CR or printable ASCII, they are UTF-8, they hold a space, LF
//!    or TAB, at least three runs of two or more ASCII letters (two of them
//!    of three or more), and at least 55 in 100 scalars are LETTERS (the
//!    pinned general categories Lu, Ll, Lt, Lm, Lo). Prose is its words
//!    (split at `python_space`) joined by single spaces.
//! 4. VIEWS: in the order found, HEX first, each prose is decoded by
//!    [`super::decode_boundary`] again; an unsettled view makes the whole
//!    unsettled. An empty view or one already kept is dropped. While fewer
//!    than [`MAX_DECODED_TOKENS`] views are kept and some of the
//!    [`MAX_DECODED_BYTES`] budget is left, a view longer than what is left
//!    is cut to the larger of 16 and what is left, in scalars, and its bytes
//!    are taken from the budget.
//! 5. With no view the text is returned as it was; otherwise `\n[DECODED]\n`
//!    and the views, one per line, are appended.
//!
//! The settling is [`super::decode_boundary`]'s: unsettled when
//! all three passes changed the text, of the input or of any kept view.
//! The port is stricter than the definition in one way: a prose the view
//! cap or the byte budget drops (a further distinct view once eight are
//! kept or the budget is spent) or cuts (a view longer than what is left)
//! also makes the whole unsettled, so decoy runs cannot silently push a
//! payload out of the footer. The text is the definition's byte for byte;
//! only the settling differs, and unsettled fails closed.
//! Every count is integer; nothing is recursive; each scan is linear in the
//! text, and the footer is at most [`FOOTER_BYTES_MAX`].
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    reason = "every index is below a length checked beside it, and every count is at most the text's length"
)]

use super::Refusal;
use super::decoder::{Decoded, Settling, decode_boundary, letter};
use crate::bounds::tokenizer::INPUT_BYTES;
use alloc::{string::String, vec::Vec};

/// The views' bytes the footer takes before it stops: a term of the
/// definition (`MAX_DECODED_BYTES`), not a resource bound.
pub const MAX_DECODED_BYTES: usize = 2048;
/// The views the footer holds at most: a term of the definition
/// (`MAX_DECODED_TOKENS`).
pub const MAX_DECODED_TOKENS: usize = 8;
/// The footer's first line, its own line feeds included.
pub(crate) const HEAD: &str = "\n[DECODED]\n";
/// Hex digits a HEX run holds, fewest and most.
pub(super) const HEX_RUN: (usize, usize) = (32, 1024);
/// Bytes a BASE64 run holds, fewest (its data) and most (with its `=`).
pub(super) const BASE64_RUN: (usize, usize) = (24, 1024);
/// Bytes PROSE holds, fewest and most.
pub(super) const PROSE_BYTES: (usize, usize) = (12, 768);
/// The scalars a view is cut to at least.
const CUT_LEAST: usize = 16;
/// The footer's bytes at most, derived: its head, a line feed between each
/// two views, and the views. A view is taken only while some budget is left,
/// and is at most `PROSE_BYTES.1` bytes (prose never lengthens its bytes,
/// joining words never lengthens them, nor does [`super::decode_boundary`]),
/// so the views overrun the budget by less than one view.
pub const FOOTER_BYTES_MAX: usize =
    HEAD.len() + (MAX_DECODED_TOKENS - 1) + MAX_DECODED_BYTES + PROSE_BYTES.1;

const _: () = assert!(FOOTER_BYTES_MAX == crate::bounds::prepass::FOOTER_BYTES_MAX);
const _: () = assert!(MAX_DECODED_TOKENS * 2 == crate::bounds::prepass::VIEWS_MAX as usize);

/// `text` behind the decoding pre-pass, then its prose Base64 and hex as a
/// footer (see the module's list), with whether it settled.
///
/// Every allocation is reserved fallibly and sized by the input, which is
/// refused whole past [`INPUT_BYTES`]: the ceiling of [`super::Prepass::apply`]
/// and [`super::prepass`], held here too so that no public entry point to the
/// pre-pass allocates past it.
/// # Errors
/// [`Refusal::InputTooLarge`] past [`INPUT_BYTES`]; as
/// [`super::decode_boundary`] of the text or a view; `ResourcePlanExceeded`
/// when a view list or the footer cannot be reserved.
pub fn decode_boundary_v5(text: &str) -> Result<Decoded<String>, Refusal> {
    if text.len() > INPUT_BYTES {
        return Err(Refusal::InputTooLarge);
    }
    let Decoded {
        value: decoded,
        settling,
    } = decode_boundary(text)?;
    find_views(&decoded, settling)?.footer(decoded)
}

/// Steps 1 to 4 on `decoded`, the text [`super::decode_boundary`] returned
/// with its `settling`: the kept views, each with the byte span of
/// `decoded` its encoded run came from.
pub(crate) fn find_views(decoded: &str, settling: Settling) -> Result<Views, Refusal> {
    let mut views = Views::new(settling)?;
    let bytes = decoded.as_bytes();
    let mut raw = [0_u8; PROSE_BYTES.1];
    // HEX spans that were prose, ascending and disjoint.
    let mut hex_spans: Vec<(usize, usize)> = Vec::new();
    for (run, end) in runs(bytes, |b| b.is_ascii_hexdigit()) {
        if views.overflowed {
            break;
        }
        let digits = end - run;
        if digits < HEX_RUN.0 || digits > HEX_RUN.1 || digits % 2 != 0 {
            continue;
        }
        let span_start = if run >= 2
            && matches!(bytes[run - 1], b'x' | b'X')
            && bytes[run - 2] == b'0'
            && (run == 2 || !bytes[run - 3].is_ascii_hexdigit())
        {
            run - 2
        } else {
            run
        };
        let count = hex(&bytes[run..end], &mut raw);
        if let Some(prose) = prose(&raw[..count])? {
            hex_spans
                .try_reserve(1)
                .map_err(|_| Refusal::ResourcePlanExceeded)?;
            hex_spans.push((span_start, end));
            views.add(&prose, (span_start, end))?;
        }
    }
    let mut next_span = 0;
    for (run, end) in runs(bytes, base64_scalar) {
        if views.overflowed {
            break;
        }
        let scalars = end - run;
        if scalars < BASE64_RUN.0 || scalars > BASE64_RUN.1 {
            continue;
        }
        let pads = bytes[end..].iter().take_while(|&&b| b == b'=').count();
        if pads > 2 || bytes.get(end + pads).is_some_and(|&b| base64_scalar(b)) {
            continue;
        }
        let token_end = end + pads;
        while next_span + 1 < hex_spans.len() && hex_spans[next_span + 1].0 <= run {
            next_span += 1;
        }
        if hex_spans
            .get(next_span)
            .is_some_and(|&(a, b)| a <= run && token_end <= b)
        {
            continue;
        }
        if let Some(count) = base64(&bytes[run..token_end], scalars, &mut raw)
            && let Some(prose) = prose(&raw[..count])?
        {
            views.add(&prose, (run, token_end))?;
        }
    }
    Ok(views)
}

/// The kept views, the byte span of the decoded text each came from, the
/// budget left and the settling so far.
pub(crate) struct Views {
    pub(crate) kept: Vec<String>,
    pub(crate) sources: Vec<(usize, usize)>,
    budget: usize,
    pub(crate) settling: Settling,
    /// A prose was dropped or cut by the cap or the budget: nothing a later
    /// run decodes changes the result any more.
    pub(super) overflowed: bool,
}
impl Views {
    pub(super) fn new(settling: Settling) -> Result<Self, Refusal> {
        let mut kept = Vec::new();
        kept.try_reserve_exact(MAX_DECODED_TOKENS)
            .map_err(|_| Refusal::ResourcePlanExceeded)?;
        let mut sources = Vec::new();
        sources
            .try_reserve_exact(MAX_DECODED_TOKENS)
            .map_err(|_| Refusal::ResourcePlanExceeded)?;
        Ok(Self {
            kept,
            sources,
            budget: MAX_DECODED_BYTES,
            settling,
            overflowed: false,
        })
    }
    /// No view can be added: the view cap or the byte budget is reached.
    fn full(&self) -> bool {
        self.kept.len() >= MAX_DECODED_TOKENS || self.budget == 0
    }
    /// The cap or the budget dropped or cut a prose: unsettled (fail closed).
    pub(super) fn overflow(&mut self) {
        self.overflowed = true;
        self.settling = Settling::Unsettled;
    }
    /// Step 4 for one prose, decoded from the run at `source`.
    pub(super) fn add(&mut self, prose: &str, source: (usize, usize)) -> Result<(), Refusal> {
        let Decoded {
            value: mut view,
            settling,
        } = decode_boundary(prose)?;
        if settling == Settling::Unsettled {
            self.settling = Settling::Unsettled;
        }
        if view.is_empty() || self.kept.contains(&view) {
            return Ok(());
        }
        if self.full() {
            // A further distinct view past the cap or the budget is dropped.
            self.overflow();
            return Ok(());
        }
        if view.len() > self.budget {
            let keep = self.budget.max(CUT_LEAST);
            if let Some((at, _)) = view.char_indices().nth(keep) {
                view.truncate(at);
                self.overflow();
            }
        }
        self.budget = self.budget.saturating_sub(view.len());
        self.kept.push(view);
        self.sources.push(source);
        Ok(())
    }
    /// Step 5.
    pub(crate) fn footer(&self, mut text: String) -> Result<Decoded<String>, Refusal> {
        if !self.kept.is_empty() {
            let views: usize = self.kept.iter().map(String::len).sum();
            text.try_reserve_exact(HEAD.len() + views + self.kept.len() - 1)
                .map_err(|_| Refusal::ResourcePlanExceeded)?;
            text.push_str(HEAD);
            for (i, view) in self.kept.iter().enumerate() {
                if i > 0 {
                    text.push('\n');
                }
                text.push_str(view);
            }
        }
        Ok(Decoded {
            value: text,
            settling: self.settling,
        })
    }
}

/// The maximal runs of `class` in `bytes`, each as its start and end: the
/// byte before a run and the byte after it are not in `class`.
pub(super) fn runs(
    bytes: &[u8],
    class: fn(u8) -> bool,
) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut at = 0;
    core::iter::from_fn(move || {
        while at < bytes.len() && !class(bytes[at]) {
            at += 1;
        }
        if at == bytes.len() {
            return None;
        }
        let start = at;
        while at < bytes.len() && class(bytes[at]) {
            at += 1;
        }
        Some((start, at))
    })
}

/// A BASE64 run scalar: `A-Z a-z 0-9 + / _ -`.
pub(super) fn base64_scalar(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'_' | b'-')
}

/// Even hex digits as bytes into `out`; their count. The caller checked the
/// digits and that half of them fit.
pub(super) fn hex(digits: &[u8], out: &mut [u8]) -> usize {
    let nibble = |d: u8| char::from(d).to_digit(16).unwrap_or(0) as u8;
    let (pairs, _) = digits.as_chunks::<2>();
    for (slot, &[high, low]) in out.iter_mut().zip(pairs) {
        *slot = (nibble(high) << 4) | nibble(low);
    }
    pairs.len()
}

/// Step 2 for one run: `token` is its `scalars` and then its `=`. The
/// bytes into `out` and their count, or `None` when it is not read.
pub(super) fn base64(token: &[u8], scalars: usize, out: &mut [u8]) -> Option<usize> {
    let length = token.len();
    if length > BASE64_RUN.1 {
        return None;
    }
    let url = token.iter().any(|&b| b == b'_' || b == b'-');
    let digit = token.iter().any(u8::is_ascii_digit);
    let lower = token.iter().any(u8::is_ascii_lowercase);
    let upper = token.iter().any(u8::is_ascii_uppercase);
    if url && !digit && lower && !upper {
        return None;
    }
    let dashes = token.iter().fold(0, |n, &b| n + usize::from(b == b'-'));
    if dashes >= 3 && length <= 40 {
        return None;
    }
    // The `=` the reference adds to make the length a multiple of four.
    let added = (4 - length % 4) % 4;
    if added == 3 || scalars % 4 == 1 {
        return None;
    }
    // The `=` this much data needs; the strict decode takes exactly that many.
    let needed = (4 - scalars % 4) % 4;
    if !url && length - scalars + added != needed {
        return None;
    }
    let mut accumulator = 0_u32;
    let mut bits = 0_u32;
    let mut count = 0;
    for &b in &token[..scalars] {
        let sextet = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            _ => 63,
        };
        accumulator = ((accumulator << 6) | u32::from(sextet)) & 0xff_ffff;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            *out.get_mut(count)? = (accumulator >> bits) as u8;
            count += 1;
        }
    }
    Some(count)
}

/// Python's `str.isspace` (no C0 control but TAB, LF, VT, FF and CR and
/// U+001C to U+001F reaches it in prose; they are listed for the definition).
const fn python_space(c: char) -> bool {
    matches!(
        c,
        '\u{0009}'..='\u{000d}'
            | '\u{001c}'..='\u{001f}'
            | ' '
            | '\u{0085}'
            | '\u{00a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
    )
}

/// Step 3: the prose `raw` spells, its words joined by single spaces.
pub(super) fn prose(raw: &[u8]) -> Result<Option<String>, Refusal> {
    if raw.len() < PROSE_BYTES.0 || raw.len() > PROSE_BYTES.1 {
        return Ok(None);
    }
    let mut printable = 0;
    for &b in raw {
        if matches!(b, 9 | 10 | 13 | 0x20..=0x7e) {
            printable += 1;
        } else if b < 0x20 || b == 0x7f {
            return Ok(None);
        }
    }
    if printable * 100 < raw.len() * 92 {
        return Ok(None);
    }
    let Ok(s) = core::str::from_utf8(raw) else {
        return Ok(None);
    };
    if !s.contains([' ', '\n', '\t']) {
        return Ok(None);
    }
    let (mut words, mut long) = (0, 0);
    for (start, end) in runs(raw, |b| b.is_ascii_alphabetic()) {
        words += usize::from(end - start >= 2);
        long += usize::from(end - start >= 3);
    }
    if words < 3 || long < 2 {
        return Ok(None);
    }
    let (letters, scalars) = s
        .chars()
        .fold((0, 0), |(l, n), c| (l + usize::from(letter(c)), n + 1));
    if letters * 100 < scalars * 55 {
        return Ok(None);
    }
    let mut out = String::new();
    out.try_reserve_exact(s.len())
        .map_err(|_| Refusal::ResourcePlanExceeded)?;
    for word in s.split(python_space).filter(|w| !w.is_empty()) {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    Ok(Some(out))
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::integer_division,
    reason = "small deterministic assertions"
)]
mod tests {
    use super::{BASE64_RUN, HEX_RUN, base64, hex, prose, python_space};
    use alloc::borrow::ToOwned;

    #[test]
    fn python_space_is_str_isspace() {
        // The 29 scalars `str.isspace` holds under Unicode 16.0.0.
        let want: [u32; 29] = [
            0x9, 0xa, 0xb, 0xc, 0xd, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x85, 0xa0, 0x1680, 0x2000,
            0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a, 0x2028,
            0x2029, 0x202f, 0x205f, 0x3000,
        ];
        let got: alloc::vec::Vec<u32> = (0..=0x10_ffff_u32)
            .filter_map(char::from_u32)
            .filter(|&c| python_space(c))
            .map(u32::from)
            .collect();
        assert_eq!(got, want);
    }

    #[test]
    fn base64_padding_is_the_references() {
        let mut out = [0_u8; 768];
        let quads = "QUJDQUJDQUJDQUJDQUJDQUJD"; // 24 scalars, a multiple of four
        let run = |token: &str, out: &mut [u8]| {
            let scalars = token.trim_end_matches('=').len();
            base64(token.as_bytes(), scalars, out)
        };
        assert_eq!(run(quads, &mut out), Some(18));
        // Strict: no `=` past a whole quad; the URL-safe decode takes them.
        assert_eq!(run(&(quads.to_owned() + "=="), &mut out), None);
        assert_eq!(run(&(quads.replace('J', "_") + "=="), &mut out), Some(18));
        // One data scalar past a quad never decodes.
        assert_eq!(run(&(quads.to_owned() + "Q"), &mut out), None);
        // Two past: any of 0, 1 or 2 `=` written makes two.
        for pads in ["", "=", "=="] {
            assert_eq!(run(&(quads.to_owned() + "QQ" + pads), &mut out), Some(19));
        }
        // Three past: 0 or 1 `=`; 2 `=` makes the length one past a quad.
        assert_eq!(run(&(quads.to_owned() + "QUI"), &mut out), Some(20));
        assert_eq!(run(&(quads.to_owned() + "QUI="), &mut out), Some(20));
        assert_eq!(run(&(quads.to_owned() + "QUI=="), &mut out), None);
        // The longest token is the run with its `=`.
        let longest = "QUJD".repeat(BASE64_RUN.1 / 4);
        assert_eq!(run(&longest, &mut out), Some(768));
        assert_eq!(
            run(&(longest[..1022].to_owned() + "=="), &mut out),
            Some(766)
        );
        assert_eq!(run(&(longest[..1023].to_owned() + "=="), &mut out), None);
        assert_eq!(&out[..3], b"ABC");
        let mut out = [0_u8; 512];
        assert_eq!(hex(b"4142".repeat(HEX_RUN.1 / 4).as_slice(), &mut out), 512);
    }

    #[test]
    fn prose_counts_are_integers_at_their_edges() {
        // 25 bytes, 23 printable ASCII: 92 in 100 exactly passes; 22 fails.
        let at = "Ab cd efg hij klm nop q\u{e9}"; // 23 ASCII + 2 bytes of U+00E9
        assert_eq!(at.len(), 25);
        assert!(prose(at.as_bytes()).unwrap().is_some());
        let under = "Ab cd efg hij klm nop \u{e9}\u{e9}"; // 22 ASCII + 4 bytes
        assert_eq!(under.len(), 26);
        assert!(prose(under.as_bytes()).unwrap().is_none());
        // 55 in 100 LETTERS exactly passes (11 of 20 scalars).
        assert!(prose(b"abc def ghi jk 12345").unwrap().is_some());
        assert!(prose(b"abc def ghi j. 12345").unwrap().is_none());
        // Words collapse on any Python space.
        assert_eq!(
            prose("one\u{2003}two\n\nthree  four five six seven eight nine ten".as_bytes())
                .unwrap()
                .as_deref(),
            Some("one two three four five six seven eight nine ten")
        );
        // A control byte refuses at once.
        assert!(prose(b"abc def ghi jkl\x00mno").unwrap().is_none());
    }
}
