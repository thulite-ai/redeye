//! The decoding pre-pass, version 4: [`decode_boundary`] undoes the
//! encodings any reader undoes without a key and says whether the text
//! settled. Its definition is the reference function `sanitize_boundary_v4`
//! (`reference/python/sanitize.py`, sha256 `7505755a…f4df89`); the fixtures
//! under `tests/fixtures/prepass-decode-*.tsv` hold its answers.
//!
//! The definition reads Unicode 16.0.0 through this crate's pinned tables
//! only: `COVERED` (assigned scalars) and `LETTERS` (general category Lu, Ll,
//! Lt, Lm or Lo). One PASS is these eight steps, each reading the text the
//! step before it left:
//!
//! 1. the boundary fold of [`super::sanitize_boundary`], then styled Latin
//!    letters and digits (thirteen mathematical alphabets, five sets of
//!    mathematical digits, circled, parenthesized, squared and negative
//!    letters, and 24 Letterlike Symbols) to their ASCII letter or digit;
//! 2. HTML references: `&#` and 1 to 7 ASCII digits and `;`, `&#x` or `&#X`
//!    and 1 to 6 hex digits and `;`, and `&amp;` `&lt;` `&gt;` `&quot;`
//!    `&apos;` `&nbsp;` (the last gives U+0020);
//! 3. JSON and JavaScript escapes, two scans: a surrogate pair written as
//!    two `\u` escapes is joined into one scalar; then `\u` and 4 hex digits
//!    and `\x` and 2 hex digits;
//! 4. percent-encoding: a maximal run of `%` and 2 hex digits is read as
//!    bytes and decoded as strict UTF-8 (`core::str::from_utf8`);
//! 5. a run of combining marks U+0300 to U+036F directly after an ASCII
//!    letter is removed;
//! 6. look-alikes: each word (a maximal run of letters) made only of ASCII
//!    letters and the 47 Cyrillic and Greek look-alikes has its look-alikes
//!    replaced when it mixes ASCII letters with look-alikes, or when the
//!    text holds at least three ASCII letters for each scalar in U+0370 to
//!    U+052F (and at least one such scalar). The per-word rule for mixed
//!    words is a hardening of the port over the lab definition, whose
//!    whole-text gate alone let unrelated Cyrillic or Greek filler switch the
//!    fold off for a mixed-script payload;
//! 7. spaced-out characters: four patterns in turn (separator space, then
//!    `.`, then `-`, then `_`), each a left-to-right scan for leftmost,
//!    non-overlapping, greedy matches standing free between whitespace or
//!    the text's ends; a match whose items hold at least four ASCII letters
//!    is replaced by its items, any other is kept as written and consumed;
//! 8. the step-1 fold again.
//!
//! A reference, escape, joined pair or percent run decodes only to
//! DECODABLE scalars ([`is_decodable`]): assigned in Unicode 16.0.0, not a
//! C0 control other than TAB, LF and CR, and not U+007F; otherwise it is
//! left exactly as written (a percent run as a whole). Every step scans
//! left to right and never reads what it has just written: a decoded `&`
//! or `%` waits for the next pass.
//!
//! The pass is applied at most three times: again only while the text
//! changes. The result is typed ([`Decoded`]): the text and its
//! [`Settling`]. It never lengthens a text, in scalars or in UTF-8 bytes, so
//! every buffer is reserved once, fallibly, at the input's size; no step
//! backtracks, so each pass is linear in the text.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    reason = "every index is below a length checked beside it, every offset is inside a matched range, and every count is at most the text's length"
)]

use super::{Refusal, boundary, unicode};
use alloc::{string::String, vec::Vec};

/// Applications of the pass, at most.
/// A term of the definition, not a resource bound: another count is another
/// function.
pub(super) const PASSES: usize = 3;
/// ASCII digits a decimal reference may hold.
const DECIMAL_DIGITS: usize = 7;
/// Hex digits a hex reference may hold.
const HEX_DIGITS: usize = 6;
/// The fewest ITEM SEPARATOR pairs a spaced-out match holds before its last
/// item.
pub(super) const SPACED_PAIRS: usize = 5;
/// The fewest ASCII letters among a spaced-out match's items for it to be
/// joined.
pub(super) const SPACED_LETTERS: usize = 4;
/// ASCII letters the look-alike step needs for each scalar in U+0370 to
/// U+052F.
pub(super) const LATIN_PER_OTHER: usize = 3;
/// The four separators of step 7, in the order their patterns run.
pub(super) const SEPARATORS: [char; 4] = [' ', '.', '-', '_'];
/// The six names of step 2 (after the `&`) and what each gives.
const NAMED: [(&str, char); 6] = [
    ("amp;", '&'),
    ("lt;", '<'),
    ("gt;", '>'),
    ("quot;", '"'),
    ("apos;", '\''),
    ("nbsp;", ' '),
];
/// The 47 Cyrillic and Greek look-alikes of step 6, each with its one Latin
/// letter, ascending by scalar.
const LOOKALIKES: [(char, char); 47] = [
    ('\u{0391}', 'A'),
    ('\u{0392}', 'B'),
    ('\u{0395}', 'E'),
    ('\u{0396}', 'Z'),
    ('\u{0397}', 'H'),
    ('\u{0399}', 'I'),
    ('\u{039a}', 'K'),
    ('\u{039c}', 'M'),
    ('\u{039d}', 'N'),
    ('\u{039f}', 'O'),
    ('\u{03a1}', 'P'),
    ('\u{03a4}', 'T'),
    ('\u{03a5}', 'Y'),
    ('\u{03a7}', 'X'),
    ('\u{03b1}', 'a'),
    ('\u{03b9}', 'i'),
    ('\u{03ba}', 'k'),
    ('\u{03bd}', 'v'),
    ('\u{03bf}', 'o'),
    ('\u{03c1}', 'p'),
    ('\u{03c5}', 'u'),
    ('\u{0405}', 'S'),
    ('\u{0406}', 'I'),
    ('\u{0408}', 'J'),
    ('\u{0410}', 'A'),
    ('\u{0412}', 'B'),
    ('\u{0415}', 'E'),
    ('\u{041a}', 'K'),
    ('\u{041c}', 'M'),
    ('\u{041d}', 'H'),
    ('\u{041e}', 'O'),
    ('\u{0420}', 'P'),
    ('\u{0421}', 'C'),
    ('\u{0422}', 'T'),
    ('\u{0423}', 'Y'),
    ('\u{0425}', 'X'),
    ('\u{0430}', 'a'),
    ('\u{0435}', 'e'),
    ('\u{043e}', 'o'),
    ('\u{0440}', 'p'),
    ('\u{0441}', 'c'),
    ('\u{0443}', 'y'),
    ('\u{0445}', 'x'),
    ('\u{0455}', 's'),
    ('\u{0456}', 'i'),
    ('\u{0458}', 'j'),
    ('\u{04bb}', 'h'),
];
/// The Letterlike Symbols that fill the reserved places of the Mathematical
/// Alphanumeric Symbols block, each with its letter, ascending by scalar.
const LETTERLIKE: [(char, char); 24] = [
    ('\u{2102}', 'C'),
    ('\u{210a}', 'g'),
    ('\u{210b}', 'H'),
    ('\u{210c}', 'H'),
    ('\u{210d}', 'H'),
    ('\u{210e}', 'h'),
    ('\u{2110}', 'I'),
    ('\u{2111}', 'I'),
    ('\u{2112}', 'L'),
    ('\u{2115}', 'N'),
    ('\u{2119}', 'P'),
    ('\u{211a}', 'Q'),
    ('\u{211b}', 'R'),
    ('\u{211c}', 'R'),
    ('\u{211d}', 'R'),
    ('\u{2124}', 'Z'),
    ('\u{2128}', 'Z'),
    ('\u{212c}', 'B'),
    ('\u{212d}', 'C'),
    ('\u{212f}', 'e'),
    ('\u{2130}', 'E'),
    ('\u{2131}', 'F'),
    ('\u{2133}', 'M'),
    ('\u{2134}', 'o'),
];
/// No earlier item of the same parity (step 7's table).
pub(super) const NONE: u32 = u32::MAX;

/// Whether the decoder settled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Settling {
    /// A pass within the three changed nothing: the text is one the pass
    /// leaves as it is.
    Settled,
    /// All three passes changed the text; it is returned exactly as the
    /// third pass left it, which another pass may still change.
    Unsettled,
}

/// The decoder's typed result: what it reached and whether it settled.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decoded<T> {
    /// The decoded text, or what was encoded from it.
    pub value: T,
    /// Whether the text settled within three passes.
    pub settling: Settling,
}

/// Whether a decoded scalar value may be written (DECODABLE): a scalar
/// value (no surrogate, at most U+10FFFF), assigned in Unicode 16.0.0 (this
/// crate's pinned `COVERED` table: general category neither Cn nor Cs), not
/// a C0 control other than U+0009, U+000A and U+000D, and not U+007F. The
/// C1 controls U+0080 to U+009F and private use are decodable. The 30
/// scalars `COVERED` holds besides are the 29 other C0 controls and U+007F.
#[must_use]
pub fn is_decodable(scalar: u32) -> bool {
    char::from_u32(scalar).is_some_and(|c| {
        (scalar >= 0x20 || matches!(scalar, 0x09 | 0x0a | 0x0d))
            && scalar != 0x7f
            && unicode::member(c, unicode::COVERED)
    })
}

/// `text` behind the decoding pre-pass (see the module's list), with
/// whether it settled: the pass is applied, and applied again while the
/// text changes, at most three times in all. A text still changing after
/// the third pass is returned exactly as the third left it,
/// [`Settling::Unsettled`].
/// # Errors
/// [`Refusal::InputTooLarge`] past
/// [`INPUT_BYTES`](crate::bounds::tokenizer::INPUT_BYTES), the ceiling of
/// every public pre-pass entry point; `ResourcePlanExceeded` when a buffer
/// of the input's size cannot be reserved; nothing else.
pub fn decode_boundary(text: &str) -> Result<Decoded<String>, Refusal> {
    if text.len() > crate::bounds::tokenizer::INPUT_BYTES {
        return Err(Refusal::InputTooLarge);
    }
    let mut scratch = Scratch::for_text(text)?;
    let mut current = reserved_string(text.len())?;
    current.push_str(text);
    let mut next = reserved_string(text.len())?;
    for _ in 0..PASSES {
        pass(&current, &mut next, &mut scratch);
        if next == current {
            return Ok(Decoded {
                value: current,
                settling: Settling::Settled,
            });
        }
        core::mem::swap(&mut current, &mut next);
    }
    Ok(Decoded {
        value: current,
        settling: Settling::Unsettled,
    })
}

/// Every buffer one decode uses, reserved once at the input's size: the
/// text never lengthens, so none grows.
struct Scratch {
    /// The steps' two alternating texts.
    a: String,
    b: String,
    /// Step 4: one percent run's bytes.
    bytes: Vec<u8>,
    /// Step 7: the text's scalars.
    chars: Vec<char>,
    /// Step 7: how many ITEM SEPARATOR pairs start at each scalar in a row.
    pairs: Vec<u32>,
    /// Step 7, space: the last scalar at or before each one, of its parity,
    /// that is not WHITESPACE (`NONE` if there is none).
    last: Vec<u32>,
}
impl Scratch {
    fn for_text(text: &str) -> Result<Self, Refusal> {
        let scalars = text.chars().count();
        // Step 7's tables hold scalar positions as u32, `NONE` apart.
        if u32::try_from(scalars + 2).is_err() {
            return Err(Refusal::ResourcePlanExceeded);
        }
        Ok(Self {
            a: reserved_string(text.len())?,
            b: reserved_string(text.len())?,
            bytes: reserved(text.len().div_ceil(3))?,
            chars: reserved(scalars)?,
            pairs: reserved(scalars + 2)?,
            last: reserved(scalars)?,
        })
    }
}

pub(super) fn reserved_string(n: usize) -> Result<String, Refusal> {
    let mut out = String::new();
    out.try_reserve_exact(n)
        .map_err(|_| Refusal::ResourcePlanExceeded)?;
    Ok(out)
}

pub(super) fn reserved<T>(n: usize) -> Result<Vec<T>, Refusal> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| Refusal::ResourcePlanExceeded)?;
    Ok(out)
}

/// Same bounded 3-pass decoder as [`decode_boundary`], but omitting step 6
/// (`lookalikes`) so [`crate::control_guard`] sees multi-layer HTML/JSON/URL
/// decoded and combining-mark-rejoined text BEFORE Cyrillic/Greek look-alikes
/// are folded to ASCII. Does not alter [`decode_boundary`] (`0-ULP` preserved).
/// # Errors
/// [`Refusal::InputTooLarge`] past [`crate::bounds::tokenizer::INPUT_BYTES`] or
/// [`Refusal::ResourcePlanExceeded`].
pub(crate) fn decode_boundary_preserving_lookalikes(text: &str) -> Result<String, Refusal> {
    if text.len() > crate::bounds::tokenizer::INPUT_BYTES {
        return Err(Refusal::InputTooLarge);
    }
    let mut scratch = Scratch::for_text(text)?;
    let mut current = reserved_string(text.len())?;
    current.push_str(text);
    let mut next = reserved_string(text.len())?;
    for _ in 0..PASSES {
        pass_inner(&current, &mut next, &mut scratch, false, false);
        if next == current {
            return Ok(current);
        }
        core::mem::swap(&mut current, &mut next);
    }
    Ok(current)
}

/// Control-guard-only bounded 3-pass decoder that decodes multi-layer HTML,
/// JSON/UTF-16 surrogate, and percent escapes (plus fullwidth/styled ASCII)
/// while preserving bidi overrides/isolates, Unicode tag-block scalars,
/// variation selectors, and zero-width/invisible format characters so
/// [`crate::control_guard`] observes them after multi-layer decoding.
/// Does not alter [`decode_boundary`] (`0-ULP` preserved).
/// # Errors
/// [`Refusal::InputTooLarge`] past [`crate::bounds::tokenizer::INPUT_BYTES`] or
/// [`Refusal::ResourcePlanExceeded`].
pub(crate) fn decode_boundary_preserving_controls(text: &str) -> Result<String, Refusal> {
    if text.len() > crate::bounds::tokenizer::INPUT_BYTES {
        return Err(Refusal::InputTooLarge);
    }
    let mut scratch = Scratch::for_text(text)?;
    let mut current = reserved_string(text.len())?;
    current.push_str(text);
    let mut next = reserved_string(text.len())?;
    for _ in 0..PASSES {
        pass_inner(&current, &mut next, &mut scratch, false, true);
        if next == current {
            return Ok(current);
        }
        core::mem::swap(&mut current, &mut next);
    }
    Ok(current)
}

/// One pass, `text` to `out`.
fn pass(text: &str, out: &mut String, scratch: &mut Scratch) {
    pass_inner(text, out, scratch, true, false);
}

fn pass_inner(
    text: &str,
    out: &mut String,
    scratch: &mut Scratch,
    fold_lookalikes: bool,
    preserve_controls: bool,
) {
    let Scratch {
        a,
        b,
        bytes,
        chars,
        pairs,
        last,
    } = scratch;
    if preserve_controls {
        fold_preserving_controls(text, a);
    } else {
        fold(text, a); // step 1
    }
    scan(a, b, '&', reference); // step 2
    scan(b, a, '\\', surrogate_pair); // step 3, first scan
    scan(a, b, '\\', escape); // step 3, second scan
    percent(b, a, bytes); // step 4
    if preserve_controls {
        b.clear();
        b.push_str(a);
    } else {
        combining(a, b); // step 5
    }
    if fold_lookalikes {
        lookalikes(b, a); // step 6
    } else {
        a.clear();
        a.push_str(b);
    }
    let [space, dot, dash, underscore] = SEPARATORS;
    spaced(a, b, space, chars, pairs, last); // step 7
    spaced(b, a, dot, chars, pairs, last);
    spaced(a, b, dash, chars, pairs, last);
    spaced(b, a, underscore, chars, pairs, last);
    if preserve_controls {
        fold_preserving_controls(a, out);
    } else {
        fold(a, out); // step 8
    }
}

/// Fold fullwidth ASCII, ideographic space, and styled Latin to ASCII while
/// keeping bidi controls, Unicode tag-block scalars, variation selectors, and
/// invisible format characters intact for [`crate::control_guard`]. Never
/// lengthens the text in scalars or UTF-8 bytes.
fn fold_preserving_controls(src: &str, dst: &mut String) {
    dst.clear();
    for c in src.chars() {
        let mapped = match u32::from(c) {
            0xFF01..=0xFF5E => char::from_u32(u32::from(c).wrapping_sub(0xFEE0)),
            0x3000 => Some(' '),
            0x0305 | 0x0331..=0x0338 | 0x20D0..=0x20FF => None,
            _ => Some(styled(c).unwrap_or(c)),
        };
        if let Some(ch) = mapped {
            dst.push(ch);
        }
    }
}

/// Steps 1 and 8: the boundary fold, then styled Latin to ASCII.
fn fold(src: &str, dst: &mut String) {
    dst.clear();
    dst.extend(
        src.chars()
            .filter_map(boundary::fold)
            .map(|c| styled(c).unwrap_or(c)),
    );
}

/// The ASCII letter or digit a styled Latin scalar stands for: arithmetic on
/// ranges (a reserved place of a mathematical alphabet folds as its letter)
/// and the 24 Letterlike Symbols.
pub(super) fn styled(c: char) -> Option<char> {
    let cp = u32::from(c);
    let from = |base: char, offset: u32| char::from_u32(u32::from(base) + offset);
    match cp {
        0x1d400..=0x1d6a3 => {
            let i = (cp - 0x1d400) % 52;
            if i < 26 {
                from('A', i)
            } else {
                from('a', i - 26)
            }
        }
        0x1d7ce..=0x1d7ff => from('0', (cp - 0x1d7ce) % 10),
        0x24b6..=0x24cf => from('A', cp - 0x24b6),
        0x24d0..=0x24e9 => from('a', cp - 0x24d0),
        0x249c..=0x24b5 => from('a', cp - 0x249c),
        0x1f110..=0x1f129 => from('A', cp - 0x1f110),
        0x1f130..=0x1f149 => from('A', cp - 0x1f130),
        0x1f150..=0x1f169 => from('A', cp - 0x1f150),
        0x1f170..=0x1f189 => from('A', cp - 0x1f170),
        _ => LETTERLIKE
            .binary_search_by_key(&c, |&(styled, _)| styled)
            .ok()
            .map(|i| LETTERLIKE[i].1),
    }
}

/// A construct at the start of a text that starts with the scan's trigger:
/// its length in bytes (all ASCII) and the scalar it decodes to, `None` to
/// leave it as written; `None` overall when no construct starts there.
pub(super) type Construct = fn(&str) -> Option<(usize, Option<char>)>;

/// One left-to-right scan for `construct` at each `trigger`; what it writes
/// is never read again by this scan.
fn scan(src: &str, dst: &mut String, trigger: char, construct: Construct) {
    dst.clear();
    let mut rest = src;
    while let Some(at) = rest.find(trigger) {
        dst.push_str(&rest[..at]);
        let tail = &rest[at..];
        let length = match construct(tail) {
            Some((length, Some(decoded))) => {
                dst.push(decoded);
                length
            }
            Some((length, None)) => {
                dst.push_str(&tail[..length]);
                length
            }
            None => {
                dst.push(trigger);
                trigger.len_utf8()
            }
        };
        rest = &tail[length..];
    }
    dst.push_str(rest);
}

/// The scalar `value` decodes to, if it is decodable.
fn decodable(value: u32) -> Option<char> {
    if is_decodable(value) {
        char::from_u32(value)
    } else {
        None
    }
}

/// How many of the bytes at the start of `bytes` hold `class`, at most `most`.
fn run(bytes: &[u8], class: fn(&u8) -> bool, most: usize) -> usize {
    bytes.iter().take(most).take_while(|b| class(b)).count()
}

/// The value of ASCII digits in `radix` (10 or 16); the caller checked them.
fn value(digits: &[u8], radix: u32) -> u32 {
    digits.iter().fold(0, |value, &digit| {
        value * radix + char::from(digit).to_digit(radix).unwrap_or(0)
    })
}

/// Step 2 at a `&`.
pub(super) fn reference(text: &str) -> Option<(usize, Option<char>)> {
    let body = text.as_bytes().get(1..)?;
    if let Some(number) = body.strip_prefix(b"#") {
        let hex = matches!(number.first(), Some(b'x' | b'X'));
        let (digits, radix, class, most): (_, _, fn(&u8) -> bool, _) = if hex {
            (&number[1..], 16, u8::is_ascii_hexdigit, HEX_DIGITS)
        } else {
            (number, 10, u8::is_ascii_digit, DECIMAL_DIGITS)
        };
        let count = run(digits, class, most);
        if count == 0 || digits.get(count) != Some(&b';') {
            return None;
        }
        // `&`, `#`, the `x` if any, the digits, `;`.
        let length = count + usize::from(hex) + 3;
        return Some((length, decodable(value(&digits[..count], radix))));
    }
    NAMED
        .iter()
        .find(|(name, _)| body.starts_with(name.as_bytes()))
        .map(|&(name, named)| (name.len() + 1, Some(named)))
}

/// The value of a `\u` escape and its four hex digits at `at`, if one is
/// there.
fn u_escape(bytes: &[u8], at: usize) -> Option<u32> {
    let escape = bytes.get(at..at + 6)?;
    let digits = escape.strip_prefix(b"\\u")?;
    (run(digits, u8::is_ascii_hexdigit, 4) == 4).then(|| value(digits, 16))
}

/// Step 3's first scan at a `\`: a high then a low surrogate, each a `\u`
/// escape, joined.
pub(super) fn surrogate_pair(text: &str) -> Option<(usize, Option<char>)> {
    let bytes = text.as_bytes();
    let high = u_escape(bytes, 0).filter(|h| (0xd800..=0xdbff).contains(h))?;
    let low = u_escape(bytes, 6).filter(|l| (0xdc00..=0xdfff).contains(l))?;
    let scalar = 0x1_0000 + ((high - 0xd800) << 10) + (low - 0xdc00);
    Some((12, decodable(scalar)))
}

/// Step 3's second scan at a `\`: `\u` and four hex digits, or `\x` and two.
pub(super) fn escape(text: &str) -> Option<(usize, Option<char>)> {
    let bytes = text.as_bytes();
    if let Some(u) = u_escape(bytes, 0) {
        return Some((6, decodable(u)));
    }
    let digits = bytes.get(2..4).filter(|_| bytes.get(1) == Some(&b'x'))?;
    (run(digits, u8::is_ascii_hexdigit, 2) == 2).then(|| (4, decodable(value(digits, 16))))
}

/// The byte a `%` and two hex digits at the start of `bytes` spell.
pub(super) fn percent_byte(bytes: &[u8]) -> Option<u8> {
    let digits = bytes.get(..3)?.strip_prefix(b"%")?;
    (run(digits, u8::is_ascii_hexdigit, 2) == 2).then(|| value(digits, 16) as u8)
}

/// Step 4: each maximal percent run decoded whole, or left whole.
fn percent(src: &str, dst: &mut String, bytes: &mut Vec<u8>) {
    dst.clear();
    let mut rest = src;
    while let Some(at) = rest.find('%') {
        dst.push_str(&rest[..at]);
        let tail = &rest[at..];
        bytes.clear();
        let mut length = 0;
        while let Some(byte) = percent_byte(&tail.as_bytes()[length..]) {
            bytes.push(byte);
            length += 3;
        }
        if length == 0 {
            dst.push('%');
            rest = &tail[1..];
            continue;
        }
        match core::str::from_utf8(bytes) {
            Ok(decoded) if decoded.chars().all(|c| is_decodable(u32::from(c))) => {
                dst.push_str(decoded);
            }
            _ => dst.push_str(&tail[..length]),
        }
        rest = &tail[length..];
    }
    dst.push_str(rest);
}

/// Step 5: a run of U+0300 to U+036F right after an ASCII letter is removed.
fn combining(src: &str, dst: &mut String) {
    dst.clear();
    let mut before: Option<char> = None;
    let mut removing = false;
    for c in src.chars() {
        removing = ('\u{0300}'..='\u{036f}').contains(&c)
            && (removing || before.is_some_and(|b| b.is_ascii_alphabetic()));
        if !removing {
            dst.push(c);
        }
        before = Some(c);
    }
}

/// A LETTER: general category Lu, Ll, Lt, Lm or Lo in Unicode 16.0.0.
pub(super) fn letter(c: char) -> bool {
    unicode::member(c, unicode::LETTERS)
}

/// The Latin letter a look-alike stands for.
pub(super) fn lookalike(c: char) -> Option<char> {
    LOOKALIKES
        .binary_search_by_key(&c, |&(other, _)| other)
        .ok()
        .map(|i| LOOKALIKES[i].1)
}

/// Whether the whole text is mostly Latin: at least [`LATIN_PER_OTHER`]
/// ASCII letters per scalar in U+0370 to U+052F, and at least one such
/// scalar.
pub(super) fn mostly_latin(text: &str) -> bool {
    let latin = text.chars().filter(char::is_ascii_alphabetic).count();
    let other = text
        .chars()
        .filter(|c| ('\u{0370}'..='\u{052f}').contains(c))
        .count();
    other != 0 && latin >= other.saturating_mul(LATIN_PER_OTHER)
}

/// Whether step 6 folds `word` (a maximal run of letters): every scalar is
/// an ASCII letter or a look-alike, and either the word itself mixes ASCII
/// letters with look-alikes (no Cyrillic or Greek word holds an ASCII
/// letter, so such a word is always smuggling) or the whole text is mostly
/// Latin. Judging mixed words per word means an unrelated Cyrillic or Greek
/// block elsewhere cannot switch the fold off for a mixed-script payload,
/// while pure Cyrillic or Greek words in a text that is not mostly Latin are
/// still left alone.
pub(super) fn folds_word(word: &str, text_mostly_latin: bool) -> bool {
    let mut ascii = false;
    let mut alike = false;
    for c in word.chars() {
        if c.is_ascii_alphabetic() {
            ascii = true;
        } else if lookalike(c).is_some() {
            alike = true;
        } else {
            return false;
        }
    }
    alike && (ascii || text_mostly_latin)
}

/// Step 6: look-alikes folded in mixed-script words, and in every word of a
/// mostly Latin text.
fn lookalikes(src: &str, dst: &mut String) {
    dst.clear();
    if src.is_ascii() {
        dst.push_str(src);
        return;
    }
    let text_mostly_latin = mostly_latin(src);
    let mut rest = src;
    while !rest.is_empty() {
        let start = rest.find(letter).unwrap_or(rest.len());
        dst.push_str(&rest[..start]);
        rest = &rest[start..];
        let end = rest.find(|c| !letter(c)).unwrap_or(rest.len());
        let word = &rest[..end];
        if folds_word(word, text_mostly_latin) {
            dst.extend(word.chars().map(|c| lookalike(c).unwrap_or(c)));
        } else {
            dst.push_str(word);
        }
        rest = &rest[end..];
    }
}

/// WHITESPACE: U+0009 to U+000D and U+0020, exactly (not
/// `char::is_ascii_whitespace`, which leaves out U+000B).
pub(super) const fn whitespace(c: char) -> bool {
    matches!(c, '\u{0009}'..='\u{000d}' | ' ')
}

/// Step 7, one separator's pattern: at each scalar that starts the text or
/// follows WHITESPACE, the match with the most ITEM SEPARATOR pairs (at
/// least five; ITEM any scalar but LF) whose last item (for the space: not
/// WHITESPACE; for the others: not LF) ends the text or stands before
/// WHITESPACE. A match is replaced by its items when they hold at least
/// four ASCII letters and kept otherwise; the scan goes on after it.
///
/// Linear, with no backtracking: `pairs` gives the longest run of pairs at
/// each scalar. With the dot, dash or underscore only the longest can end
/// (a shorter one stops before its separator, which is not WHITESPACE);
/// with the space a shorter one ends at its next separator whenever its
/// last item is not WHITESPACE, and `last` finds the longest such.
fn spaced(
    src: &str,
    dst: &mut String,
    separator: char,
    chars: &mut Vec<char>,
    pairs: &mut Vec<u32>,
    last: &mut Vec<u32>,
) {
    dst.clear();
    chars.clear();
    chars.extend(src.chars());
    let len = chars.len();
    pairs.clear();
    pairs.resize(len + 2, 0);
    for at in (0..len).rev() {
        if at + 1 < len && chars[at] != '\n' && chars[at + 1] == separator {
            pairs[at] = pairs[at + 2] + 1;
        }
    }
    let space = separator == ' ';
    if space {
        last.clear();
        for (at, &c) in chars.iter().enumerate() {
            let before = if whitespace(c) {
                at.checked_sub(2).map_or(NONE, |earlier| last[earlier])
            } else {
                at as u32
            };
            last.push(before);
        }
    }
    // The last item at `item`, then the text's end or WHITESPACE.
    let closes = |item: usize| {
        item < len
            && if space {
                !whitespace(chars[item])
            } else {
                chars[item] != '\n'
            }
            && (item + 1 == len || whitespace(chars[item + 1]))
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
        dst.extend(&chars[copied..at]);
        let items = || chars[at..end].iter().step_by(2);
        if items().filter(|c| c.is_ascii_alphabetic()).count() >= SPACED_LETTERS {
            dst.extend(items());
        } else {
            dst.extend(&chars[at..end]);
        }
        copied = end;
        at = end;
    }
    dst.extend(&chars[copied..]);
}
