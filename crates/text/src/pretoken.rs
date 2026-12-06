//! GPT-2 byte-level pre-tokenization and pinned Unicode 16.0.0 category lookups.
use crate::{Work, unicode_data};

fn member(c: char, ranges: &[(u32, u32)], work: &mut Work) -> bool {
    ranges
        .binary_search_by(|&(a, b)| {
            work.tick();
            if (c as u32) < a {
                core::cmp::Ordering::Greater
            } else if (c as u32) > b {
                core::cmp::Ordering::Less
            } else {
                core::cmp::Ordering::Equal
            }
        })
        .is_ok()
}
pub(crate) fn covered(c: char, work: &mut Work) -> bool {
    member(c, unicode_data::COVERED, work)
}
fn letter(c: char, work: &mut Work) -> bool {
    member(c, unicode_data::LETTERS, work)
}
fn number(c: char, work: &mut Work) -> bool {
    member(c, unicode_data::NUMBERS, work)
}
fn space(c: char) -> bool {
    matches!(c, '\u{0009}'..='\u{000d}' | '\u{0020}' | '\u{0085}' | '\u{00a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}' | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}')
}
/// GPT-style byte/unicode bijection: printable ASCII and Latin-1 retain their
/// scalar; other bytes map in byte order to U+0100 and following scalars.
#[must_use]
#[allow(
    clippy::arithmetic_side_effects,
    reason = "byte input and bijection result are at most 323"
)]
pub fn byte_to_unicode(byte: u8) -> char {
    let b = u32::from(byte);
    let scalar = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
        b
    } else if byte <= 32 {
        256 + b
    } else if byte <= 160 {
        256 + 33 + b - 127
    } else {
        323
    };
    char::from_u32(scalar).unwrap_or('\0')
}
/// Inverse byte alphabet; other scalars are not vocabulary symbols.
#[must_use]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    reason = "each matched interval proves a byte result"
)]
pub const fn unicode_to_byte(symbol: char) -> Option<u8> {
    match symbol as u32 {
        n @ (33..=126 | 161..=172 | 174..=255) => Some(n as u8),
        n @ 256..=288 => Some((n - 256) as u8),
        n @ 289..=322 => Some((n - 289 + 127) as u8),
        323 => Some(173),
        _ => None,
    }
}

/// GPT-2 `ByteLevel(use_regex=True)` ordered alternatives (`NATBPE02`):
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
/// The same pinned letter, number and `White_Space` classes for GPT-2 byte-level tokenization; no new
/// Unicode table. Returns the first piece's byte length, zero only when empty.
pub(crate) fn gpt2_next(text: &str, work: &mut Work) -> usize {
    const RULES: [fn(&str, &mut Work) -> usize; 6] = [
        gpt2_contraction,
        gpt2_letters,
        gpt2_numbers,
        gpt2_other,
        gpt2_space_before_final,
        gpt2_space,
    ];
    for rule in RULES {
        work.tick();
        let length = rule(text, work);
        if length > 0 {
            return length;
        }
    }
    // Every scalar is a letter, number, `White_Space` or other: never reached
    // for nonempty text.
    0
}
/// Alternative 1: exact, case-sensitive ASCII (`'S` and `'RE` do not match).
fn gpt2_contraction(text: &str, work: &mut Work) -> usize {
    let bytes = text.as_bytes();
    for suffix in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
        let mut matched = true;
        for (at, want) in suffix.bytes().enumerate() {
            work.tick();
            if bytes.get(at) != Some(&want) {
                matched = false;
                break;
            }
        }
        if matched {
            return suffix.len();
        }
    }
    0
}
/// ` ?X+`: at most one U+0020 (never TAB, LF or punctuation), then a nonempty
/// run of the class. U+0020 is in none of the three classes, so the regex's
/// backtracking to an empty prefix can never match where this refuses.
fn spaced_run(text: &str, class: fn(char, &mut Work) -> bool, work: &mut Work) -> usize {
    let (prefix, body) = match text.strip_prefix(' ') {
        Some(body) => (1, body),
        None => (0, text),
    };
    let mut n = 0_usize;
    for c in body.chars() {
        work.tick();
        if !class(c, work) {
            break;
        }
        n = n.saturating_add(c.len_utf8());
    }
    if n == 0 { 0 } else { n.saturating_add(prefix) }
}
/// Alternative 2: ` ?\p{L}+`.
fn gpt2_letters(text: &str, work: &mut Work) -> usize {
    spaced_run(text, letter, work)
}
/// Alternative 3: ` ?\p{N}+`, an unbounded run (no numeric width).
fn gpt2_numbers(text: &str, work: &mut Work) -> usize {
    spaced_run(text, number, work)
}
/// Alternative 4: ` ?[^\s\p{L}\p{N}]+`, with no trailing CR/LF.
fn gpt2_other(text: &str, work: &mut Work) -> usize {
    spaced_run(
        text,
        |c, work| !space(c) && !letter(c, work) && !number(c, work),
        work,
    )
}
/// Alternative 5: `\s+(?!\S)`: a run to the end of text, otherwise all but
/// its last scalar (the greedy backtracking result).
fn gpt2_space_before_final(text: &str, work: &mut Work) -> usize {
    let mut n = 0_usize;
    let mut before_last = 0_usize;
    for c in text.chars() {
        work.tick();
        if !space(c) {
            break;
        }
        before_last = n;
        n = n.saturating_add(c.len_utf8());
    }
    if n == text.len() { n } else { before_last }
}
/// Alternative 6: `\s+`.
fn gpt2_space(text: &str, work: &mut Work) -> usize {
    let mut n = 0_usize;
    for c in text.chars() {
        work.tick();
        if !space(c) {
            break;
        }
        n = n.saturating_add(c.len_utf8());
    }
    n
}
