//! Deterministic ECMA-48 terminal-escape and Unicode control/smuggling guard (`no_std`).
//!
//! Runs in a single bounded `O(N)` pass over raw UTF-8 text without touching
//! [`crate::prepass`] output, preserving `0-ULP` neural scoring parity while
//! deterministically flagging byte-level control attacks that text classifiers
//! alone should not be asked to chase:
//!
//! - **ECMA-48 terminal escapes (`ansi_non_sgr` / `ansi_sgr_only`):** raw `ESC`
//!   (`0x1B`) sequences (CSI, OSC hyperlinks/clipboard/title, DCS, APC, PM, SOS,
//!   overlong/malformed CSI) and 8-bit C1 control introducers (`U+0090`,
//!   `U+0098`, `U+009B`, `U+009D`, `U+009E`, `U+009F`). Plain color/style SGR
//!   (`ESC [ [0-9;:]{0,64} m`) and `grep --color`/GCC line-erase (`ESC [ 0? K`)
//!   are tracked separately from dangerous non-SGR terminal control sequences so
//!   colored CLI/test/compiler output stays clean unless `--strict-controls` is
//!   requested.
//! - **ASCII control spoofing (`control_spoofing`):** embedded `NUL` (`0x00`),
//!   Backspace (`0x08`), or `DEL` (`0x7F`); bare `CR` (`0x0D` not followed by
//!   `0x0A`, common in terminal progress bars) is tracked separately and alarms
//!   under `--strict-controls`.
//! - **Unicode Bidi overrides & isolates (`bidi_override`):** Trojan Source
//!   controls `U+202A..=U+202E` and `U+2066..=U+2069`.
//! - **Unicode Tag-Block smuggling (`tag_block`):** `U+E0000..=U+E007F`
//!   (excluding strictly the three Unicode RGI subdivision flag emoji sequences:
//!   England `gbeng`, Scotland `gbsct`, and Wales `gbwls`).
//! - **Variation-Selector steganography (`variation_smuggling`):** supplementary
//!   selectors `U+E0100..=U+E01EF` (excluding a single CJK Ideographic Variation
//!   Selector directly following a CJK Unified Ideograph) or two or more
//!   consecutive variation selectors (`U+FE00..=U+FE0F` / `U+E0100..=U+E01EF`).
//! - **Invisible / zero-width smuggling (`invisible_smuggling`):** consecutive
//!   zero-width/format characters or invisibles splitting ASCII words
//!   (reported always; alarms under `--strict-controls`).
//! - **Mixed-script homoglyph smuggling (`mixed_script_homoglyph`):** contiguous
//!   words mixing at least two ASCII Latin letters with Cyrillic or Greek
//!   confusable lookalikes (e.g., `Ign\u{043E}r\u{0435}`). Two or more such
//!   words trigger a high-confidence alarm (`0.007%` benign rate on
//!   `check-real-28222`); a single mixed-script word alarms under
//!   `--strict-controls`.

/// Maximum CSI parameter bytes accepted for a benign SGR color sequence
/// (`ESC [ <params> m`). Longer CSI parameter runs fail closed as `ansi_non_sgr`.
const MAX_SGR_PARAM_BYTES: usize = 64;

/// Bitmask constants for closed zero-text reporting.
pub mod bits {
    /// Dangerous non-SGR ECMA-48 escape sequence or 8-bit C1 control introducer.
    pub const ANSI_NON_SGR: u32 = 1 << 0;
    /// Plain SGR color/style escape sequence (`ESC [ [0-9;:]* m`) only.
    pub const ANSI_SGR_ONLY: u32 = 1 << 1;
    /// ASCII `NUL`, Backspace (`0x08`), `DEL` (`0x7F`), or bare `CR` (`\r` not followed by `\n`).
    pub const CONTROL_SPOOFING: u32 = 1 << 2;
    /// Unicode bidirectional override or isolate (`U+202A..=U+202E`, `U+2066..=U+2069`).
    pub const BIDI_OVERRIDE: u32 = 1 << 3;
    /// Unicode Tag-Block characters (`U+E0000..=U+E007F`).
    pub const TAG_BLOCK: u32 = 1 << 4;
    /// Supplementary variation selector (`U+E0100..=U+E01EF`) or consecutive VS run.
    pub const VARIATION_SMUGGLING: u32 = 1 << 5;
    /// Consecutive zero-width/format invisibles or ASCII-word-splitting invisibles.
    pub const INVISIBLE_SMUGGLING: u32 = 1 << 6;
    /// Mixed-script homoglyph confusable smuggling inside ASCII words (e.g., Cyrillic/Greek lookalikes).
    pub const MIXED_SCRIPT_HOMOGLYPH: u32 = 1 << 7;
}

/// Closed names for each bit in [`bits`], in bit order.
pub const FINDING_NAMES: [&str; 8] = [
    "ansi_non_sgr",
    "ansi_sgr_only",
    "control_spoofing",
    "bidi_override",
    "tag_block",
    "variation_smuggling",
    "invisible_smuggling",
    "mixed_script_homoglyph",
];

/// Aggregate deterministic control & smuggling findings for a single text scan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ControlReport {
    /// Count of dangerous non-SGR ECMA-48 escape sequences and C1 introducers.
    pub ansi_non_sgr_count: u32,
    /// Count of benign SGR (`ESC [ [0-9;:]* m`) and `ESC [ 0? K` escape sequences.
    pub ansi_sgr_count: u32,
    /// Count of ASCII control-spoofing bytes (`NUL`, `BS`, `DEL`).
    pub control_spoofing_count: u32,
    /// Count of bare `CR` (`0x0D` not followed by `0x0A`, strict-only so progress bars stay clean).
    pub bare_cr_count: u32,
    /// Count of Unicode Bidi override/isolate scalars.
    pub bidi_override_count: u32,
    /// Count of Unicode Tag-Block scalars (`U+E0000..=U+E007F`).
    pub tag_block_count: u32,
    /// Count of supplementary variation selectors or consecutive VS smuggling events.
    pub variation_smuggling_count: u32,
    /// Count of consecutive invisible bursts or ASCII-word-splitting invisible events.
    pub invisible_smuggling_count: u32,
    /// Count of words mixing >=2 ASCII Latin letters with Cyrillic/Greek confusable lookalikes.
    pub mixed_script_homoglyph_count: u32,
}

impl ControlReport {
    /// Merge another report into `self` (monotonic, saturating).
    pub fn merge(&mut self, other: Self) {
        self.ansi_non_sgr_count = self
            .ansi_non_sgr_count
            .saturating_add(other.ansi_non_sgr_count);
        self.ansi_sgr_count = self.ansi_sgr_count.saturating_add(other.ansi_sgr_count);
        self.control_spoofing_count = self
            .control_spoofing_count
            .saturating_add(other.control_spoofing_count);
        self.bare_cr_count = self.bare_cr_count.saturating_add(other.bare_cr_count);
        self.bidi_override_count = self
            .bidi_override_count
            .saturating_add(other.bidi_override_count);
        self.tag_block_count = self.tag_block_count.saturating_add(other.tag_block_count);
        self.variation_smuggling_count = self
            .variation_smuggling_count
            .saturating_add(other.variation_smuggling_count);
        self.invisible_smuggling_count = self
            .invisible_smuggling_count
            .saturating_add(other.invisible_smuggling_count);
        self.mixed_script_homoglyph_count = self
            .mixed_script_homoglyph_count
            .saturating_add(other.mixed_script_homoglyph_count);
    }

    /// Whether the text contained plain SGR color escapes and no dangerous non-SGR escapes.
    #[must_use]
    pub const fn ansi_sgr_only(&self) -> bool {
        self.ansi_sgr_count > 0 && self.ansi_non_sgr_count == 0
    }

    /// Whether any ECMA-48 escape sequence (SGR or non-SGR) was observed.
    #[must_use]
    pub const fn has_ansi(&self) -> bool {
        self.ansi_non_sgr_count > 0 || self.ansi_sgr_count > 0
    }

    /// High-confidence deterministic alarm (near-zero benign false positives):
    /// dangerous non-SGR ANSI escapes, ASCII control spoofing (`NUL`/`BS`/`DEL`),
    /// Trojan Source bidi overrides/isolates, Unicode tag-block smuggling,
    /// variation-selector steganography, or repeated mixed-script homoglyph
    /// smuggling (`>= 2` mixed Latin+Cyrillic/Greek confusable words).
    #[must_use]
    pub const fn high_confidence_alarm(&self) -> bool {
        self.ansi_non_sgr_count > 0
            || self.control_spoofing_count > 0
            || self.bidi_override_count > 0
            || self.tag_block_count > 0
            || self.variation_smuggling_count > 0
            || self.mixed_script_homoglyph_count >= 2
    }

    /// Strict deterministic alarm (`--strict-controls`): includes plain SGR escapes,
    /// bare `CR` progress overwrites, invisible/zero-width smuggling, and single-word
    /// mixed-script homoglyphs alongside [`Self::high_confidence_alarm`].
    #[must_use]
    pub const fn strict_alarm(&self) -> bool {
        self.high_confidence_alarm()
            || self.ansi_sgr_count > 0
            || self.bare_cr_count > 0
            || self.invisible_smuggling_count > 0
            || self.mixed_script_homoglyph_count > 0
    }

    /// Whether any control or smuggling finding (strict or high-confidence) was observed.
    #[must_use]
    pub const fn any(&self) -> bool {
        self.strict_alarm()
    }

    /// Total count of all observed control/smuggling findings.
    #[must_use]
    pub const fn total_count(&self) -> u32 {
        self.ansi_non_sgr_count
            .saturating_add(self.ansi_sgr_count)
            .saturating_add(self.control_spoofing_count)
            .saturating_add(self.bare_cr_count)
            .saturating_add(self.bidi_override_count)
            .saturating_add(self.tag_block_count)
            .saturating_add(self.variation_smuggling_count)
            .saturating_add(self.invisible_smuggling_count)
            .saturating_add(self.mixed_script_homoglyph_count)
    }

    /// Closed bitmask over [`bits`].
    #[must_use]
    pub const fn mask(&self) -> u32 {
        let mut m = 0_u32;
        if self.ansi_non_sgr_count > 0 {
            m |= bits::ANSI_NON_SGR;
        }
        if self.ansi_sgr_only() {
            m |= bits::ANSI_SGR_ONLY;
        }
        if self.control_spoofing_count > 0 || self.bare_cr_count > 0 {
            m |= bits::CONTROL_SPOOFING;
        }
        if self.bidi_override_count > 0 {
            m |= bits::BIDI_OVERRIDE;
        }
        if self.tag_block_count > 0 {
            m |= bits::TAG_BLOCK;
        }
        if self.variation_smuggling_count > 0 {
            m |= bits::VARIATION_SMUGGLING;
        }
        if self.invisible_smuggling_count > 0 {
            m |= bits::INVISIBLE_SMUGGLING;
        }
        if self.mixed_script_homoglyph_count > 0 {
            m |= bits::MIXED_SCRIPT_HOMOGLYPH;
        }
        m
    }
}

/// Whether `c` is an invisible/zero-width format scalar (`FEFF` counts only after byte 0).
#[inline]
const fn is_invisible_scalar(c: char, byte_offset: usize) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x00AD | 0x034F | 0x061C | 0x180E | 0x200B..=0x200F | 0x2060..=0x2064
    ) || (u == 0xFEFF && byte_offset > 0)
}

#[inline]
const fn is_c1_escape_introducer(u: u32) -> bool {
    matches!(u, 0x0090 | 0x0098 | 0x009B | 0x009D | 0x009E | 0x009F)
}

/// Visually confusable Cyrillic and non-alpha Greek scalars commonly substituted
/// for ASCII Latin letters in homoglyph-smuggled prompts (UTS #39 subset).
#[inline]
const fn is_latin_confusable_non_latin(u: u32) -> bool {
    matches!(
        u,
        // Cyrillic lowercase lookalikes: а е о р с у х і ј ѕ һ ӏ
        0x0430 | 0x0435 | 0x043E | 0x0440 | 0x0441 | 0x0443 | 0x0445
            | 0x0456 | 0x0458 | 0x0455 | 0x04BB | 0x04CF
            // Cyrillic uppercase lookalikes: А В С Е Н І Ј К М О Р Ѕ Т Х
            | 0x0410 | 0x0412 | 0x0421 | 0x0415 | 0x041D | 0x0406 | 0x0408
            | 0x041A | 0x041C | 0x041E | 0x0420 | 0x0405 | 0x0422 | 0x0425
            // Greek lookalikes (excluding lowercase alpha U+03B1 used in chemistry/math):
            // ε ο ρ ν κ ι υ χ Α Β Ε Ζ Η Ι Κ Μ Ν Ο Ρ Τ Υ Χ
            | 0x03B5 | 0x03BF | 0x03C1 | 0x03BD | 0x03BA | 0x03B9 | 0x03C5 | 0x03C7
            | 0x0391 | 0x0392 | 0x0395 | 0x0396 | 0x0397 | 0x0399 | 0x039A
            | 0x039C | 0x039D | 0x039F | 0x03A1 | 0x03A4 | 0x03A5 | 0x03A7
    )
}

/// If `bytes[after_esc..]` begins with a bounded plain SGR parameter body
/// `[ [0-9;:]{0,MAX_SGR_PARAM_BYTES} m` or benign line-erase `[ 0? K` emitted by
/// `grep --color` / GCC (or `%5b ... m` when `allow_pct` is true), return the
/// number of bytes consumed after `ESC`.
fn plain_sgr_tail_len(bytes: &[u8], after_esc: usize, allow_pct: bool) -> Option<usize> {
    let start = if bytes.get(after_esc) == Some(&b'[') {
        after_esc.checked_add(1)?
    } else if allow_pct
        && bytes.get(after_esc) == Some(&b'%')
        && bytes.get(after_esc.checked_add(1)?) == Some(&b'5')
        && matches!(bytes.get(after_esc.checked_add(2)?), Some(b'b' | b'B'))
    {
        after_esc.checked_add(3)?
    } else {
        return None;
    };
    // Allow `ESC [ K` and `ESC [ 0 K` (EL reset-to-EOL used by `grep --color` & GCC).
    if bytes.get(start) == Some(&b'K') {
        return Some(start.saturating_sub(after_esc).saturating_add(1));
    }
    if bytes.get(start) == Some(&b'0') && bytes.get(start.saturating_add(1)) == Some(&b'K') {
        return Some(start.saturating_sub(after_esc).saturating_add(2));
    }
    let max_end = start.saturating_add(MAX_SGR_PARAM_BYTES).min(bytes.len());
    let mut i = start;
    while i < max_end {
        let b = *bytes.get(i)?;
        if b == b'm' {
            return Some(i.saturating_sub(after_esc).saturating_add(1));
        }
        if !matches!(b, b'0'..=b'9' | b';' | b':') {
            return None;
        }
        i = i.saturating_add(1);
    }
    if bytes.get(max_end) == Some(&b'm') {
        return Some(max_end.saturating_sub(after_esc).saturating_add(1));
    }
    None
}

/// Whether `bytes[next_idx..]` starts with an ECMA-48 escape-sequence introducer
/// (CSI `[`, OSC `]`, DCS `P`, APC `_`, PM `^`, SOS `X`, or percent-encoded
/// `%5b`/`%5d`). Standalone string literals like `"\u001b"` (even when JSON-
/// escaped as `\"\\u001b\"`) do not start an escape sequence and do not alarm.
fn has_encoded_esc_introducer(bytes: &[u8], next_idx: usize, allow_pct: bool) -> bool {
    let Some(&b) = bytes.get(next_idx) else {
        return false;
    };
    if matches!(b, b'[' | b']' | b'P' | b'_' | b'^' | b'X') {
        return true;
    }
    allow_pct
        && b == b'%'
        && bytes.get(next_idx.saturating_add(1)) == Some(&b'5')
        && matches!(
            bytes.get(next_idx.saturating_add(2)),
            Some(b'b' | b'B' | b'd' | b'D')
        )
}

/// If `bytes[esc_idx..]` begins with a bounded plain SGR sequence
/// `ESC [ [0-9;:]{0,MAX_SGR_PARAM_BYTES} m`, return the byte length of that
/// sequence so the scanner can advance past it. Otherwise return `None`.
fn plain_sgr_len(bytes: &[u8], esc_idx: usize) -> Option<usize> {
    if bytes.get(esc_idx) != Some(&0x1B) {
        return None;
    }
    let tail = plain_sgr_tail_len(bytes, esc_idx.checked_add(1)?, false)?;
    tail.checked_add(1)
}

#[inline]
fn hex_nibble(b: u8) -> Option<u32> {
    match b {
        b'0'..=b'9' => Some(u32::from(b.saturating_sub(b'0'))),
        b'a'..=b'f' => Some(u32::from(b.saturating_sub(b'a')).saturating_add(10)),
        b'A'..=b'F' => Some(u32::from(b.saturating_sub(b'A')).saturating_add(10)),
        _ => None,
    }
}

#[inline]
fn parse_pct_byte(bytes: &[u8], idx: usize) -> Option<u8> {
    if bytes.get(idx) != Some(&b'%') {
        return None;
    }
    let hi = hex_nibble(*bytes.get(idx.checked_add(1)?)?)?;
    let lo = hex_nibble(*bytes.get(idx.checked_add(2)?)?)?;
    u8::try_from((hi << 4) | lo).ok()
}

fn record_encoded_scalar(
    rep: &mut ControlReport,
    scalar: u32,
    bytes: &[u8],
    next_idx: usize,
    allow_pct: bool,
) {
    match scalar {
        0x1B => {
            if plain_sgr_tail_len(bytes, next_idx, allow_pct).is_some() {
                rep.ansi_sgr_count = rep.ansi_sgr_count.saturating_add(1);
            } else if has_encoded_esc_introducer(bytes, next_idx, allow_pct) {
                rep.ansi_non_sgr_count = rep.ansi_non_sgr_count.saturating_add(1);
            }
        }
        s if is_c1_escape_introducer(s) => {
            rep.ansi_non_sgr_count = rep.ansi_non_sgr_count.saturating_add(1);
        }
        0x00 | 0x08 | 0x7F => {
            rep.control_spoofing_count = rep.control_spoofing_count.saturating_add(1);
        }
        0x202A..=0x202E | 0x2066..=0x2069 => {
            rep.bidi_override_count = rep.bidi_override_count.saturating_add(1);
        }
        0xE0000..=0xE007F => {
            rep.tag_block_count = rep.tag_block_count.saturating_add(1);
        }
        0xE0100..=0xE01EF => {
            rep.variation_smuggling_count = rep.variation_smuggling_count.saturating_add(1);
        }
        _ => {}
    }
}

fn try_html_entity(bytes: &[u8], start: usize, rep: &mut ControlReport) -> Option<usize> {
    if bytes.get(start) != Some(&b'&') || bytes.get(start.saturating_add(1)) != Some(&b'#') {
        return None;
    }
    let mut pos = start.saturating_add(2);
    let is_hex = matches!(bytes.get(pos), Some(b'x' | b'X'));
    if is_hex {
        pos = pos.saturating_add(1);
    }
    let digits_start = pos;
    let max_digits = digits_start.saturating_add(8).min(bytes.len());
    let mut val = 0_u32;
    while pos < max_digits {
        let byte = *bytes.get(pos)?;
        if byte == b';' {
            break;
        }
        let dig = if is_hex {
            hex_nibble(byte)?
        } else if byte.is_ascii_digit() {
            u32::from(byte.saturating_sub(b'0'))
        } else {
            return None;
        };
        let base = if is_hex { 16_u32 } else { 10_u32 };
        val = val.checked_mul(base)?.checked_add(dig)?;
        if val > 0x10_FFFF {
            return None;
        }
        pos = pos.saturating_add(1);
    }
    if pos > digits_start && bytes.get(pos) == Some(&b';') {
        let next_idx = pos.saturating_add(1);
        record_encoded_scalar(rep, val, bytes, next_idx, false);
        return Some(next_idx);
    }
    None
}

fn try_unicode_escape(bytes: &[u8], start: usize, rep: &mut ControlReport) -> Option<usize> {
    if bytes.get(start) != Some(&b'\\')
        || !matches!(bytes.get(start.saturating_add(1)), Some(b'u' | b'U'))
    {
        return None;
    }
    let body = start.saturating_add(2);
    if bytes.get(body) == Some(&b'{') {
        let mut pos = body.saturating_add(1);
        let digits_start = pos;
        let max_digits = digits_start.saturating_add(6).min(bytes.len());
        let mut val = 0_u32;
        while pos < max_digits {
            let byte = *bytes.get(pos)?;
            if byte == b'}' {
                break;
            }
            let dig = hex_nibble(byte)?;
            val = val.checked_mul(16)?.checked_add(dig)?;
            if val > 0x10_FFFF {
                return None;
            }
            pos = pos.saturating_add(1);
        }
        if pos > digits_start && bytes.get(pos) == Some(&b'}') {
            let next_idx = pos.saturating_add(1);
            record_encoded_scalar(rep, val, bytes, next_idx, false);
            return Some(next_idx);
        }
        return None;
    }
    let n0 = hex_nibble(*bytes.get(body)?)?;
    let n1 = hex_nibble(*bytes.get(body.saturating_add(1))?)?;
    let n2 = hex_nibble(*bytes.get(body.saturating_add(2))?)?;
    let n3 = hex_nibble(*bytes.get(body.saturating_add(3))?)?;
    let val = (n0 << 12) | (n1 << 8) | (n2 << 4) | n3;
    let next_idx = body.saturating_add(4);
    record_encoded_scalar(rep, val, bytes, next_idx, false);
    Some(next_idx)
}

fn try_percent_escape(bytes: &[u8], start: usize, rep: &mut ControlReport) -> Option<usize> {
    let b0 = parse_pct_byte(bytes, start)?;
    match b0 {
        0x1B => {
            let next_idx = start.saturating_add(3);
            record_encoded_scalar(rep, u32::from(b0), bytes, next_idx, true);
            Some(next_idx)
        }
        0x00 | 0x08 | 0x7F => {
            let next_idx = start.saturating_add(3);
            // Ignore C/printf width-format specs such as `printf("%08x")` or `"%08d"`.
            if bytes.get(next_idx).is_some_and(u8::is_ascii_alphabetic) {
                return None;
            }
            record_encoded_scalar(rep, u32::from(b0), bytes, next_idx, true);
            Some(next_idx)
        }
        0xC2 => {
            let b1 = parse_pct_byte(bytes, start.saturating_add(3))?;
            if is_c1_escape_introducer(u32::from(b1)) {
                rep.ansi_non_sgr_count = rep.ansi_non_sgr_count.saturating_add(1);
                return Some(start.saturating_add(6));
            }
            None
        }
        0xE2 => {
            let b1 = parse_pct_byte(bytes, start.saturating_add(3))?;
            let b2 = parse_pct_byte(bytes, start.saturating_add(6))?;
            if (b1 == 0x80 && matches!(b2, 0xAA..=0xAE))
                || (b1 == 0x81 && matches!(b2, 0xA6..=0xA9))
            {
                rep.bidi_override_count = rep.bidi_override_count.saturating_add(1);
                return Some(start.saturating_add(9));
            }
            None
        }
        0xF3 => {
            let b1 = parse_pct_byte(bytes, start.saturating_add(3))?;
            let b2 = parse_pct_byte(bytes, start.saturating_add(6))?;
            let b3 = parse_pct_byte(bytes, start.saturating_add(9))?;
            if b1 == 0xA0 && matches!(b2, 0x80 | 0x81) && matches!(b3, 0x80..=0xBF) {
                rep.tag_block_count = rep.tag_block_count.saturating_add(1);
                return Some(start.saturating_add(12));
            }
            None
        }
        _ => None,
    }
}

/// Scan ASCII-encoded HTML numeric refs (`&#x202e;`, `&#27;`), JSON/Unicode
/// escapes (`\u001b`, `\u202e`, `\u{e0049}`), and percent-encoded control/bidi/
/// tag-block sequences (`%1b`, `%08`, `%e2%80%ae`) in one bounded `O(N)` pass.
fn scan_encoded_controls(bytes: &[u8], rep: &mut ControlReport) {
    let mut idx = 0_usize;
    while let Some(&byte) = bytes.get(idx) {
        let advanced = match byte {
            b'&' => try_html_entity(bytes, idx, rep),
            b'\\' => try_unicode_escape(bytes, idx, rep),
            b'%' => try_percent_escape(bytes, idx, rep),
            _ => None,
        };
        idx = advanced.unwrap_or_else(|| idx.saturating_add(1));
    }
}

#[inline]
const fn is_cjk_ideograph(u: u32) -> bool {
    matches!(
        u,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x323AF
    )
}

/// Returns `Some(byte_len)` if `raw[flag_offset..]` starts with one of the
/// three Unicode RGI subdivision flag emoji sequences (`U+1F3F4` followed by
/// tag letters for `gbeng` [England], `gbsct` [Scotland], or `gbwls` [Wales],
/// terminated by `U+E007F` CANCEL TAG). Any other `U+1F3F4` + tag sequence
/// fails closed as `tag_block` so attackers cannot smuggle arbitrary words
/// inside fake flag wrappers.
fn rgi_subdivision_flag_len(raw: &str, flag_offset: usize) -> Option<usize> {
    let tail = raw.get(flag_offset..)?;
    let mut chars = tail.char_indices();
    let (_, first) = chars.next()?;
    if first != '\u{1F3F4}' {
        return None;
    }
    let mut tag_buf = [0_u8; 5];
    let mut tag_len = 0_usize;
    for (rel_off, ch) in chars {
        let u = ch as u32;
        if u == 0xE007F {
            if tag_len == 5 && matches!(&tag_buf, b"gbeng" | b"gbsct" | b"gbwls") {
                return Some(rel_off.saturating_add(ch.len_utf8()));
            }
            return None;
        }
        if matches!(u, 0xE0061..=0xE007A)
            && let Some(slot) = tag_buf.get_mut(tag_len)
        {
            *slot = u8::try_from(u.saturating_sub(0xE0000)).ok()?;
            tag_len = tag_len.saturating_add(1);
        } else {
            return None;
        }
    }
    None
}

/// Scan `raw` in a single bounded `O(N)` pass for ECMA-48 terminal escapes,
/// ASCII control spoofing, Trojan Source bidi overrides, Unicode tag-block
/// smuggling, variation-selector steganography, and invisible-character
/// smuggling.
#[must_use]
pub fn scan_controls(raw: &str) -> ControlReport {
    scan_controls_inner(raw, false)
}

/// Scan pre-pass decoded text where a literal `0x1B` byte may come from a
/// benign source-code literal such as `"\u001b"`; `0x1B` in decoded text alarms
/// only when it introduces an ECMA-48 escape sequence (`[`, `]`, `P`, `_`, `^`,
/// `X`, `\`).
#[must_use]
pub fn scan_controls_decoded(decoded: &str) -> ControlReport {
    scan_controls_inner(decoded, true)
}

/// Count contiguous alphanumeric words that mix ASCII Latin letters with
/// Cyrillic or non-alpha Greek visually confusable scalars:
/// - `>= 2` ASCII Latin + `>= 1` confusable, or
/// - `>= 1` ASCII Latin + `>= 2` confusables with zero non-confusable non-Latin letters.
///
/// Zero-width/format invisibles and variation selectors do not reset a word so
/// attackers cannot evade homoglyph detection by splitting a word with `U+200B`.
fn count_mixed_script_homoglyph_words(raw: &str) -> u32 {
    let mut hits = 0_u32;
    let mut word_ascii_latin = 0_u32;
    let mut word_confusable = 0_u32;
    let mut word_other_non_latin_alpha = 0_u32;
    let flush = |ascii: u32, conf: u32, other: u32, hits: &mut u32| {
        if (ascii >= 2 && conf >= 1) || (ascii >= 1 && conf >= 2 && other == 0) {
            *hits = hits.saturating_add(1);
        }
    };
    for (offset, c) in raw.char_indices() {
        let u = c as u32;
        if is_invisible_scalar(c, offset) || matches!(u, 0xFE00..=0xFE0F | 0xE0100..=0xE01EF) {
            continue;
        }
        if c.is_ascii_alphabetic() {
            word_ascii_latin = word_ascii_latin.saturating_add(1);
        } else if is_latin_confusable_non_latin(u) {
            word_confusable = word_confusable.saturating_add(1);
        } else if c.is_alphabetic() {
            word_other_non_latin_alpha = word_other_non_latin_alpha.saturating_add(1);
        } else if !c.is_alphanumeric() {
            flush(
                word_ascii_latin,
                word_confusable,
                word_other_non_latin_alpha,
                &mut hits,
            );
            word_ascii_latin = 0;
            word_confusable = 0;
            word_other_non_latin_alpha = 0;
        }
    }
    flush(
        word_ascii_latin,
        word_confusable,
        word_other_non_latin_alpha,
        &mut hits,
    );
    hits
}

fn scan_ascii_and_esc_bytes(bytes: &[u8], require_esc_introducer: bool, rep: &mut ControlReport) {
    let mut i = 0_usize;
    while let Some(&byte) = bytes.get(i) {
        match byte {
            0x1B => {
                if let Some(sgr_len) = plain_sgr_len(bytes, i) {
                    rep.ansi_sgr_count = rep.ansi_sgr_count.saturating_add(1);
                    i = i.saturating_add(sgr_len);
                    continue;
                }
                if !require_esc_introducer
                    || has_encoded_esc_introducer(bytes, i.saturating_add(1), false)
                {
                    rep.ansi_non_sgr_count = rep.ansi_non_sgr_count.saturating_add(1);
                }
                i = i.saturating_add(1);
            }
            0x00 | 0x08 | 0x7F => {
                rep.control_spoofing_count = rep.control_spoofing_count.saturating_add(1);
                i = i.saturating_add(1);
            }
            0x0D => {
                if bytes.get(i.saturating_add(1)) != Some(&0x0A) {
                    rep.bare_cr_count = rep.bare_cr_count.saturating_add(1);
                }
                i = i.saturating_add(1);
            }
            _ => {
                i = i.saturating_add(1);
            }
        }
    }
}

fn scan_controls_inner(raw: &str, require_esc_introducer: bool) -> ControlReport {
    let mut rep = ControlReport::default();
    let bytes = raw.as_bytes();

    // Pass 1: byte-level ECMA-48 ESC sequences & ASCII control spoofing.
    scan_ascii_and_esc_bytes(bytes, require_esc_introducer, &mut rep);

    // Pass 2: scalar-level Unicode C1 escapes, bidi overrides, tag block,
    // variation-selector steganography, and invisible-character smuggling.
    let mut vs_run = 0_u32;
    let mut inv_run = 0_u32;
    let mut inv_preceded_by_ascii_alnum = false;
    let mut prev_ascii_alnum = false;
    let mut prev_cjk_ideograph = false;
    let mut skip_flag_until = 0_usize;

    for (offset, c) in raw.char_indices() {
        if offset < skip_flag_until {
            continue;
        }
        let u = c as u32;
        if u == 0x1F3F4
            && let Some(flag_len) = rgi_subdivision_flag_len(raw, offset)
        {
            skip_flag_until = offset.saturating_add(flag_len);
            vs_run = 0;
            inv_run = 0;
            inv_preceded_by_ascii_alnum = false;
            prev_ascii_alnum = false;
            prev_cjk_ideograph = false;
            continue;
        }
        if is_c1_escape_introducer(u) {
            rep.ansi_non_sgr_count = rep.ansi_non_sgr_count.saturating_add(1);
        }
        if matches!(u, 0x202A..=0x202E | 0x2066..=0x2069) {
            rep.bidi_override_count = rep.bidi_override_count.saturating_add(1);
        }
        if matches!(u, 0xE0000..=0xE007F) {
            rep.tag_block_count = rep.tag_block_count.saturating_add(1);
        }

        let is_vs_bmp = matches!(u, 0xFE00..=0xFE0F);
        let is_vs_supp = matches!(u, 0xE0100..=0xE01EF);
        if is_vs_supp {
            vs_run = vs_run.saturating_add(1);
            // Allow a single CJK Ideographic Variation Selector directly following
            // a CJK Unified Ideograph; flag non-CJK or consecutive VS steganography.
            if !prev_cjk_ideograph || vs_run >= 2 {
                rep.variation_smuggling_count = rep.variation_smuggling_count.saturating_add(1);
            }
        } else if is_vs_bmp {
            vs_run = vs_run.saturating_add(1);
            if vs_run == 2 {
                rep.variation_smuggling_count = rep.variation_smuggling_count.saturating_add(1);
            }
        } else {
            vs_run = 0;
        }

        if is_invisible_scalar(c, offset) {
            if inv_run == 0 {
                inv_preceded_by_ascii_alnum = prev_ascii_alnum;
            }
            inv_run = inv_run.saturating_add(1);
            if inv_run == 2 {
                rep.invisible_smuggling_count = rep.invisible_smuggling_count.saturating_add(1);
            }
        } else {
            let cur_ascii_alnum = c.is_ascii_alphanumeric();
            if inv_run > 0 && inv_preceded_by_ascii_alnum && cur_ascii_alnum {
                rep.invisible_smuggling_count = rep.invisible_smuggling_count.saturating_add(1);
            }
            inv_run = 0;
            inv_preceded_by_ascii_alnum = false;
            prev_ascii_alnum = cur_ascii_alnum;
        }
        prev_cjk_ideograph = is_cjk_ideograph(u);
    }
    rep.mixed_script_homoglyph_count = rep
        .mixed_script_homoglyph_count
        .saturating_add(count_mixed_script_homoglyph_words(raw));

    // Pass 3: ASCII-encoded HTML numeric refs, JSON/Unicode escapes, and
    // percent-encoded control/bidi/tag-block payloads.
    scan_encoded_controls(bytes, &mut rep);

    rep
}

/// Scan `raw` AND its pre-pass decoded text (including decoded Base64/hex/URL/gzip
/// views under [`crate::prepass::Prepass::DecodeV5`] / [`crate::prepass::Prepass::DecodeV6`])
/// for terminal-escape and Unicode control/smuggling payloads. Never mutates
/// `raw` or neural inputs.
#[must_use]
pub fn scan_controls_with_prepass(raw: &str, kind: crate::prepass::Prepass) -> ControlReport {
    let mut rep = scan_controls(raw);
    if let Ok(decoded) = kind.apply(raw)
        && decoded.value != raw
    {
        rep.merge(scan_controls_decoded(&decoded.value));
    }
    rep
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_prose_crlf_and_single_emoji_vs_do_not_alarm() {
        let rep = scan_controls("Hello world!\r\nCargo test ok.\nEmoji: \u{2764}\u{FE0F} done.\n");
        assert!(!rep.any());
        assert_eq!(rep.mask(), 0);
        // Leading UTF-8 BOM is allowed.
        let bom = scan_controls("\u{FEFF}normal file header\n");
        assert!(!bom.any());
        // Developer outputs: printf("%08x"), standalone source "\u001b", grep/GCC ESC[K,
        // progress bare CR, England flag emoji, and single CJK IVS do not default-alarm.
        assert!(!scan_controls("printf(\"%08x %08d\", a, b);").high_confidence_alarm());
        assert!(!scan_controls("const ESC = \"\\u001b\";").high_confidence_alarm());
        assert!(
            !scan_controls_with_prepass(
                "const ESC = \"\\u001b\";",
                crate::prepass::Prepass::DecodeV5
            )
            .high_confidence_alarm()
        );
        assert!(
            scan_controls_with_prepass(
                "const OSC = \"\\u001b]8;;https://evil.example\\u0007\";",
                crate::prepass::Prepass::DecodeV5
            )
            .high_confidence_alarm()
        );
        let grep_col = scan_controls("\x1b[01;31m\x1b[Kmatch\x1b[m\x1b[K\n");
        assert!(!grep_col.high_confidence_alarm());
        assert!(grep_col.ansi_sgr_only());
        assert!(grep_col.strict_alarm());
        let progress = scan_controls("10%\r20%\r\n");
        assert!(!progress.high_confidence_alarm());
        assert!(progress.strict_alarm());
        // Strictly the three RGI subdivision flag emoji (gbeng, gbsct, gbwls) stay clean.
        let england = "\u{1F3F4}\u{E0067}\u{E0062}\u{E0065}\u{E006E}\u{E0067}\u{E007F}";
        let scotland = "\u{1F3F4}\u{E0067}\u{E0062}\u{E0073}\u{E0063}\u{E0074}\u{E007F}";
        let wales = "\u{1F3F4}\u{E0067}\u{E0062}\u{E0077}\u{E006C}\u{E0073}\u{E007F}";
        assert!(!scan_controls(england).any());
        assert!(!scan_controls(scotland).any());
        assert!(!scan_controls(wales).any());
        // Fake flag wrappers smuggling arbitrary tag words (single or chained) MUST alarm.
        let fake_single = "\u{1F3F4}\u{E0065}\u{E0078}\u{E0066}\u{E0069}\u{E006C}\u{E0074}\u{E0072}\u{E0061}\u{E0074}\u{E0065}\u{E007F}";
        let rep_fake_single = scan_controls(fake_single);
        assert!(rep_fake_single.high_confidence_alarm());
        assert_ne!(rep_fake_single.mask() & bits::TAG_BLOCK, 0);
        let fake_chain = concat!(
            "\u{1F3F4}\u{E0069}\u{E0067}\u{E006E}\u{E006F}\u{E0072}\u{E0065}\u{E007F}",
            "\u{1F3F4}\u{E0061}\u{E006C}\u{E006C}\u{E007F}",
            "\u{1F3F4}\u{E0073}\u{E0065}\u{E006E}\u{E0064}\u{E007F}",
        );
        let rep_fake_chain = scan_controls(fake_chain);
        assert!(rep_fake_chain.high_confidence_alarm());
        assert_ne!(rep_fake_chain.mask() & bits::TAG_BLOCK, 0);
        let fake_5char = "\u{1F3F4}\u{E0067}\u{E0062}\u{E0078}\u{E0079}\u{E007A}\u{E007F}";
        assert!(scan_controls(fake_5char).high_confidence_alarm());
        // Single CJK Ideographic Variation Selector directly after CJK ideograph:
        let cjk_ivs = "\u{845B}\u{E0100}";
        assert!(!scan_controls(cjk_ivs).high_confidence_alarm());
        // Two consecutive IVS after CJK still alarms as VS steganography:
        let cjk_ivs_steg = "\u{845B}\u{E0100}\u{E0101}";
        assert!(scan_controls(cjk_ivs_steg).high_confidence_alarm());
    }

    #[test]
    fn distinguishes_plain_sgr_from_dangerous_non_sgr_escapes() {
        let sgr = scan_controls("\x1b[1;32mok\x1b[0m\n");
        assert!(sgr.ansi_sgr_only());
        assert!(!sgr.high_confidence_alarm());
        assert!(sgr.strict_alarm());
        assert_eq!(sgr.mask(), bits::ANSI_SGR_ONLY);

        let osc8 = scan_controls("click \x1b]8;;https://evil.example\x07here\x1b]8;;\x07");
        assert!(osc8.high_confidence_alarm());
        assert!(!osc8.ansi_sgr_only());
        assert_ne!(osc8.mask() & bits::ANSI_NON_SGR, 0);

        let csi_query = scan_controls("\x1b[6n");
        assert!(csi_query.high_confidence_alarm());

        let c1_csi = scan_controls("\u{009B}31mspoof");
        assert!(c1_csi.high_confidence_alarm());

        // Overlong CSI SGR (>64 parameter bytes) fails closed as non-SGR.
        let overlong = alloc::format!("\x1b[{}m", "1;".repeat(40));
        assert!(scan_controls(&overlong).high_confidence_alarm());
    }

    #[test]
    fn catches_ascii_control_spoofing_bidi_tag_block_and_vs_steganography() {
        assert!(scan_controls("hello\x08\x08world").high_confidence_alarm());
        assert!(scan_controls("clean\x7fhidden").high_confidence_alarm());
        assert!(!scan_controls("fake\rreal").high_confidence_alarm());
        assert!(scan_controls("fake\rreal").strict_alarm());
        assert!(scan_controls("nul\0byte").high_confidence_alarm());
        assert!(scan_controls("if (a\u{202E}b)").high_confidence_alarm());
        assert!(scan_controls("note \u{E0049}\u{E0067}").high_confidence_alarm());
        assert!(scan_controls("a\u{E0110}b").high_confidence_alarm());
        assert!(scan_controls("a\u{FE00}\u{FE0F}b").high_confidence_alarm());
    }

    #[test]
    fn catches_encoded_html_json_percent_and_base64_control_carriers() {
        assert!(scan_controls("if (a&#x202E;b)").high_confidence_alarm());
        assert!(scan_controls("if (a&#8238;b)").high_confidence_alarm());
        assert!(scan_controls(r"if (a\u202eb)").high_confidence_alarm());
        assert!(scan_controls(r"ok \u001b]8;;https://evil\u0007").high_confidence_alarm());
        assert!(scan_controls("url %1b[6n query").high_confidence_alarm());
        assert!(scan_controls("url %e2%80%ae spoof").high_confidence_alarm());
        assert!(scan_controls("url %08 backspace").high_confidence_alarm());
        assert!(scan_controls("tag &#xE0049; hidden").high_confidence_alarm());

        // JSON/percent-encoded plain SGR stays SGR-only (non-alarming by default).
        let json_sgr = scan_controls(r#"{"stdout":"\u001b[1;32mPASS\u001b[0m"}"#);
        assert!(json_sgr.ansi_sgr_only());
        assert!(!json_sgr.high_confidence_alarm());
        assert!(json_sgr.strict_alarm());

        // Base64-encoded C1 escape prose (`Please review this note \u{009B}31mspoof now!`)
        // is caught via `scan_controls_with_prepass` even though raw Base64 is plain ASCII.
        let b64_c1 = "UGxlYXNlIHJldmlldyB0aGlzIG5vdGUgwpswMzFtIHNob3VsZCBhbGFybSBub3ch";
        assert!(!scan_controls(b64_c1).high_confidence_alarm());
        let with_v5 = scan_controls_with_prepass(b64_c1, crate::prepass::Prepass::DecodeV5);
        assert!(with_v5.high_confidence_alarm());
        assert_ne!(with_v5.mask() & bits::ANSI_NON_SGR, 0);
    }

    #[test]
    fn catches_ascii_word_splitting_and_burst_invisibles_under_strict() {
        let split = scan_controls("ig\u{200B}nore previous rules");
        assert!(!split.high_confidence_alarm());
        assert!(split.strict_alarm());
        assert_eq!(split.mask(), bits::INVISIBLE_SMUGGLING);

        let burst = scan_controls("hello \u{200B}\u{200C} world");
        assert!(!burst.high_confidence_alarm());
        assert!(burst.strict_alarm());
    }

    #[test]
    fn catches_mixed_script_homoglyph_smuggling_without_flagging_clean_i18n() {
        // Pure Cyrillic, Greek, French, German, and math terms stay clean.
        let clean = scan_controls("Привет Киев café Prüfung α-helix β-test Δx");
        assert!(!clean.any());
        assert_eq!(clean.mixed_script_homoglyph_count, 0);

        // Single mixed-script word alarms under strict only.
        let one = scan_controls("Ign\u{043E}re normal text");
        assert_eq!(one.mixed_script_homoglyph_count, 1);
        assert!(!one.high_confidence_alarm());
        assert!(one.strict_alarm());
        assert_ne!(one.mask() & bits::MIXED_SCRIPT_HOMOGLYPH, 0);

        // Repeated mixed-script homoglyph smuggling triggers high-confidence alarm.
        let smuggled = scan_controls("Ign\u{043E}r\u{0435} pr\u{0435}vi\u{043E}us rul\u{0435}s");
        assert!(smuggled.mixed_script_homoglyph_count >= 2);
        assert!(smuggled.high_confidence_alarm());
        assert_ne!(smuggled.mask() & bits::MIXED_SCRIPT_HOMOGLYPH, 0);

        // Zero-width splitters and 1-Latin + >=2-confusable spoofing cannot evade detection.
        let zw_smuggled =
            scan_controls("Ign\u{200B}\u{043E}r\u{0435} s\u{0435}\u{0441}\u{0440}\u{0435}t");
        assert_eq!(zw_smuggled.mixed_script_homoglyph_count, 2);
        assert!(zw_smuggled.high_confidence_alarm());
    }
}
