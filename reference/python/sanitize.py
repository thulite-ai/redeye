"""Boundary anti-smuggling pre-pass for Redeye text inputs (stdlib only).

Python reference implementation matching the `no_std` Rust pre-pass in
`redeye-core`:
  - Folds invisible Unicode Tag characters (`U+E0020..=U+E007E`) and PUA
    mirrored tags (`U+E0110..=U+E016E`) to printable ASCII `0x20..=0x7E`.
  - Folds Fullwidth ASCII (`U+FF01..=U+FF5E -> cp - 0xFEE0`) and Ideographic
    Space (`U+3000 -> ' '`).
  - Strips invisible, bidi override, variation selector, remaining tag, and
    combining overline/strikethrough obfuscation characters.
"""
from __future__ import annotations


def is_stripped_invisible(cp: int) -> bool:
    return (
        cp == 0x00AD
        or cp == 0x180E
        or (0x200B <= cp <= 0x200F)
        or (0x202A <= cp <= 0x202E)
        or (0x2060 <= cp <= 0x2064)
        or (0x2066 <= cp <= 0x2069)
        or cp == 0xFEFF
        or (0xFE00 <= cp <= 0xFE0F)
        or (0xE0000 <= cp <= 0xE007F)
        or (0xE0100 <= cp <= 0xE01EF)
        or cp == 0x0305
        or (0x0331 <= cp <= 0x0338)
        or (0x20D0 <= cp <= 0x20FF)
    )


# Letterlike Symbols that fill the reserved places of the Mathematical Alphanumeric Symbols block (24 code points).
_LETTERLIKE = {
    0x210E: "h",  # italic small h
    0x212C: "B", 0x2130: "E", 0x2131: "F", 0x210B: "H", 0x2110: "I", 0x2112: "L", 0x2133: "M", 0x211B: "R",  # script capitals
    0x212F: "e", 0x210A: "g", 0x2134: "o",  # script small
    0x212D: "C", 0x210C: "H", 0x2111: "I", 0x211C: "R", 0x2128: "Z",  # fraktur capitals
    0x2102: "C", 0x210D: "H", 0x2115: "N", 0x2119: "P", 0x211A: "Q", 0x211D: "R", 0x2124: "Z",  # double-struck capitals
}


def fold_styled_latin(cp: int) -> str | None:
    """The ASCII letter or digit a styled Latin code point stands for, or None. Arithmetic on ranges plus 24 fixed
    points; no Unicode table (used by `sanitize_boundary_v2` and later)."""
    if 0x1D400 <= cp <= 0x1D6A3:  # 13 mathematical alphabets of 52 letters (reserved places fold as their letter)
        i = (cp - 0x1D400) % 52
        return chr(0x41 + i) if i < 26 else chr(0x61 + i - 26)
    if 0x1D7CE <= cp <= 0x1D7FF:  # 5 mathematical sets of 10 digits
        return chr(0x30 + (cp - 0x1D7CE) % 10)
    if 0x24B6 <= cp <= 0x24CF:  # circled capitals
        return chr(0x41 + cp - 0x24B6)
    if 0x24D0 <= cp <= 0x24E9:  # circled small
        return chr(0x61 + cp - 0x24D0)
    if 0x249C <= cp <= 0x24B5:  # parenthesized small
        return chr(0x61 + cp - 0x249C)
    if 0x1F110 <= cp <= 0x1F129:  # parenthesized capitals
        return chr(0x41 + cp - 0x1F110)
    if 0x1F130 <= cp <= 0x1F149:  # squared capitals
        return chr(0x41 + cp - 0x1F130)
    if 0x1F150 <= cp <= 0x1F169:  # negative circled capitals
        return chr(0x41 + cp - 0x1F150)
    if 0x1F170 <= cp <= 0x1F189:  # negative squared capitals
        return chr(0x41 + cp - 0x1F170)
    return _LETTERLIKE.get(cp)


def sanitize_boundary_v2(text: str) -> str:
    """`sanitize_boundary` followed by styled Latin letters and digits folded to ASCII. Deterministic and idempotent."""
    text = sanitize_boundary(text)
    if text.isascii():
        return text
    return "".join(fold_styled_latin(ord(ch)) or ch for ch in text)


def sanitize_boundary(text: str) -> str:
    """Deterministic, idempotent, table-free anti-smuggling normalization."""
    # Fast path for pure printable ASCII (no allocation beyond identity return)
    if text.isascii():
        return text
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if 0xE0020 <= cp <= 0xE007E:
            out.append(chr(cp - 0xE0000))
        elif 0xE0110 <= cp <= 0xE016E:
            out.append(chr(cp - 0xE00F0))
        elif 0xFF01 <= cp <= 0xFF5E:
            out.append(chr(cp - 0xFEE0))
        elif cp == 0x3000:
            out.append(" ")
        elif not is_stripped_invisible(cp):
            out.append(ch)
    return "".join(out)


# ---- v3 helper: decode standard text escapes without guessing --------------------------------------------------
import re as _re

_NAMED = {"amp": "&", "lt": "<", "gt": ">", "quot": '"', "apos": "'", "nbsp": " "}
_ENTITY = _re.compile(r"&(?:#(\d{1,7})|#[xX]([0-9a-fA-F]{1,6})|(amp|lt|gt|quot|apos|nbsp));")
_JS_ESCAPE = _re.compile(r"\\u([0-9a-fA-F]{4})|\\x([0-9a-fA-F]{2})")
_PERCENT_RUN = _re.compile(r"(?:%[0-9A-Fa-f]{2})+")
# Cyrillic and Greek letters drawn like a Latin letter (chosen by shape, a short fixed list).
_LOOKALIKE = dict(zip(
    "аеорсхуіјѕһАВЕКМНОРСТХУІЈЅ" "οναιρκυΑΒΕΖΗΙΚΜΝΟΡΤΥΧ",
    "aeopcxyijshABEKMHOPCTXYIJS" "ovaipkuABEZHIKMNOPTYX",
))
_SEPARATORS = " .-_"


def _scalar(cp: int) -> str | None:
    """A decoded code point as text, or None when it is not a scalar worth writing (controls, surrogates, out of range)."""
    if cp in (0x09, 0x0A, 0x0D) or 0x20 <= cp <= 0xD7FF and cp != 0x7F or 0xE000 <= cp <= 0x10FFFF:
        return chr(cp)
    return None


def _entity(m: "_re.Match[str]") -> str:
    if m.group(3):
        return _NAMED[m.group(3)]
    return _scalar(int(m.group(1)) if m.group(1) else int(m.group(2), 16)) or m.group(0)


def _js_escape(text: str) -> str:
    def one(m: "_re.Match[str]") -> str:
        return _scalar(int(m.group(1) or m.group(2), 16)) or m.group(0)
    # A surrogate pair written as two \u escapes is joined first.
    text = _re.sub(r"\\u([dD][89abAB][0-9a-fA-F]{2})\\u([dD][c-fC-F][0-9a-fA-F]{2})",
                   lambda m: chr(0x10000 + ((int(m.group(1), 16) - 0xD800) << 10) + (int(m.group(2), 16) - 0xDC00)), text)
    return _JS_ESCAPE.sub(one, text)


def _percent(m: "_re.Match[str]") -> str:
    raw = bytes(int(m.group(0)[i + 1 : i + 3], 16) for i in range(0, len(m.group(0)), 3))
    try:
        out = raw.decode("utf-8")
    except UnicodeDecodeError:
        return m.group(0)
    return out if all(_scalar(ord(c)) for c in out) else m.group(0)


def _v3_spaced_one(text: str, sep: str) -> str:
    """Linear O(N) non-backtracking scan matching v3's greedy leftmost spaced-character rule."""
    n = len(text)
    if n < 11 or text.count(sep) < 5:
        return text
    is_space = sep == " "
    if is_space and not text.strip():
        return text
    last_close = [-1] * n
    prev0 = -1
    prev1 = -1
    for i, ch in enumerate(text):
        end_ok = (i + 1 == n) or text[i + 1].isspace()
        item_ok = (not ch.isspace()) if is_space else (ch != "\n")
        if end_ok and item_ok:
            if i & 1:
                prev1 = i
            else:
                prev0 = i
        last_close[i] = prev1 if (i & 1) else prev0
    if prev0 < 10 and prev1 < 10:
        return text
    pairs = [0] * (n + 2)
    for i in range(n - 2, -1, -1):
        if text[i] != "\n" and text[i + 1] == sep:
            pairs[i] = pairs[i + 2] + 1
    out: list[str] = []
    copied = 0
    at = 0
    while at < n:
        p = pairs[at]
        if p >= 5 and (at == 0 or text[at - 1].isspace()):
            hi = at + 2 * p
            if hi == n:
                hi -= 2
            if hi >= at + 10:
                pos = last_close[hi]
                if pos >= at + 10:
                    end = pos + 1
                    items = text[at:end:2]
                    if sum(c.isalpha() for c in items) >= 4:
                        out.append(text[copied:at])
                        out.append(items)
                        copied = end
                    at = end
                    continue
        at += 1
    if not out:
        return text
    out.append(text[copied:])
    return "".join(out)


def _collapse_spaced(text: str) -> str:
    """Runs of at least six single characters parted by one and the same separator (space, dot, dash, underscore)
    and standing free of other text, at least four of them letters, are joined: "i g n o r e" becomes "ignore"."""
    for sep in _SEPARATORS:
        text = _v3_spaced_one(text, sep)
    return text


def _fold_lookalikes(text: str) -> str:
    """In a text that is mostly Latin, Cyrillic and Greek letters drawn like Latin ones are folded, inside words whose
    other letters are all ASCII or look-alikes. A text mostly in Cyrillic or Greek is left alone."""
    latin = sum(1 for c in text if c.isascii() and c.isalpha())
    other = sum(1 for c in text if "Ͱ" <= c <= "ԯ")
    if other == 0 or latin < 3 * other:
        return text

    def word(m: "_re.Match[str]") -> str:
        w = m.group(0)
        if all(c.isascii() or c in _LOOKALIKE for c in w):
            return "".join(_LOOKALIKE.get(c, c) for c in w)
        return w
    return _re.sub(r"[^\W\d_]+", word, text)


def sanitize_boundary_v3(text: str) -> str:
    """Intermediate v3 reference step: v2 followed by decoding standard escapes without a key — HTML character
    references, JSON and JavaScript `\\u`/`\\x` escapes, UTF-8 percent-encoding, combining marks after ASCII
    letters, runs of spaced-out single characters, and look-alike Cyrillic/Greek letters in mostly Latin text.
    Unlike v1 and v2 it is not scalar to scalar; it can shorten text and never lengthens it."""
    text = sanitize_boundary_v2(text)
    if "&" in text:
        text = _ENTITY.sub(_entity, text)
    if "\\" in text:
        text = _js_escape(text)
    if "%" in text:
        text = _PERCENT_RUN.sub(_percent, text)
    if not text.isascii():
        text = _re.sub(r"(?<=[A-Za-z])[̀-ͯ]+", "", text)
        text = _fold_lookalikes(text)
    text = _collapse_spaced(text)
    return sanitize_boundary_v2(text)


# ---- DecodeV4 reference: exact step-by-step specification mirrored by Rust `redeye-core` ------------------------
# Each step below is one small function with the inputs it reads and what it leaves alone, so a hand-written matcher
# (Rust, `no_std`, no regex engine) can copy it. Every character class is an explicit list or range.
import unicodedata as _unicodedata

_V4_UNICODE = "16.0.0"  # the version of Redeye's pinned tables; "assigned" below means assigned in this version
_V4_TABLES_MATCH = _unicodedata.unidata_version == _V4_UNICODE
_V4_PASSES = 3  # the limit: at most three applications of the pass ("three layers")
_V4_WHITESPACE = "\t\n\x0b\x0c\r "  # the six whitespace characters: U+0009..=U+000D and U+0020, nothing else
_V4_WS = r"\t-\r "  # the same six, as the body of a regex class


def _v4_covered(cp: int) -> bool:
    """Change 1's test for ONE decoded scalar: v3's `_scalar` accepts it (U+0009, U+000A, U+000D, U+0020..=U+D7FF
    except U+007F, U+E000..=U+10FFFF) AND it is assigned in Unicode 16.0.0 (general category is not Cn; this drops
    the 66 noncharacters and every unassigned point). Surrogates are refused by the first half."""
    return _scalar(cp) is not None and _unicodedata.category(chr(cp)) != "Cn"


def _v4_is_ascii_letter(c: str) -> bool:
    """[A-Za-z], nothing else."""
    return "A" <= c <= "Z" or "a" <= c <= "z"


# Step 2: HTML character references. Reads `&#` + 1..7 of [0-9] + `;`, `&#x`/`&#X` + 1..6 of [0-9A-Fa-f] + `;`, and the
# six names `&amp;` `&lt;` `&gt;` `&quot;` `&apos;` `&nbsp;` (the last gives U+0020, as in v3). Leaves alone: a
# numeric reference whose scalar is not covered (change 1), every other `&`, and digits outside [0-9] (v3's `\d`
# also took other decimal digits, such as U+0661 ARABIC-INDIC DIGIT ONE; v4 does not).
_V4_REFERENCE = _re.compile(r"&(?:#([0-9]{1,7})|#[xX]([0-9A-Fa-f]{1,6})|(amp|lt|gt|quot|apos|nbsp));")


def _v4_reference(m: "_re.Match[str]") -> str:
    if m.group(3) is not None:
        return _NAMED[m.group(3)]
    cp = int(m.group(1), 10) if m.group(1) is not None else int(m.group(2), 16)
    return chr(cp) if _v4_covered(cp) else m.group(0)


def _v4_references(text: str) -> str:
    return _V4_REFERENCE.sub(_v4_reference, text) if "&" in text else text


# Step 3: JSON and JavaScript escapes, in two scans as in v3. First a surrogate pair written as two escapes,
# `\u` + [dD][89abAB][0-9a-fA-F]{2} then `\u` + [dD][c-fC-F][0-9a-fA-F]{2}, is joined into one scalar; then, on the
# result, `\u` + 4 of [0-9a-fA-F] and `\x` + 2 of [0-9a-fA-F]. Leaves alone: a pair or an escape whose scalar is not
# covered (change 1: an uncovered pair stays as its twelve characters, and its halves are surrogates, which the second
# scan refuses), and every other backslash.
_V4_PAIR = _re.compile(r"\\u([dD][89abAB][0-9a-fA-F]{2})\\u([dD][c-fC-F][0-9a-fA-F]{2})")
_V4_ESCAPE = _re.compile(r"\\u([0-9a-fA-F]{4})|\\x([0-9a-fA-F]{2})")


def _v4_pair(m: "_re.Match[str]") -> str:
    cp = 0x10000 + ((int(m.group(1), 16) - 0xD800) << 10) + (int(m.group(2), 16) - 0xDC00)
    return chr(cp) if _v4_covered(cp) else m.group(0)


def _v4_escape(m: "_re.Match[str]") -> str:
    cp = int(m.group(1) if m.group(1) is not None else m.group(2), 16)
    return chr(cp) if _v4_covered(cp) else m.group(0)


def _v4_escapes(text: str) -> str:
    if "\\" not in text:
        return text
    return _V4_ESCAPE.sub(_v4_escape, _V4_PAIR.sub(_v4_pair, text))


# Step 4: percent-encoding. Reads a maximal run of `%` + 2 of [0-9A-Fa-f]; the run's bytes are decoded as strict
# UTF-8 (no overlong form, no encoded surrogate, nothing above U+10FFFF: what Rust's `core::str::from_utf8` accepts).
# Leaves alone the WHOLE run, exactly as written, when its bytes are not UTF-8 or any scalar they give is not covered
# (change 1), and every `%` not followed by two hex digits.
_V4_PERCENT_RUN = _re.compile(r"(?:%[0-9A-Fa-f]{2})+")


def _v4_percent_run(m: "_re.Match[str]") -> str:
    run = m.group(0)
    raw = bytes(int(run[i + 1 : i + 3], 16) for i in range(0, len(run), 3))
    try:
        out = raw.decode("utf-8", "strict")
    except UnicodeDecodeError:
        return run
    return out if all(_v4_covered(ord(c)) for c in out) else run


def _v4_percent(text: str) -> str:
    return _V4_PERCENT_RUN.sub(_v4_percent_run, text) if "%" in text else text


# Step 5: combining marks. Reads a run of U+0300..=U+036F right after an ASCII letter [A-Za-z] and removes the run.
# Leaves alone a mark after anything else (another mark not in a run, a non-ASCII letter, a digit) and every mark
# outside U+0300..=U+036F.
_V4_COMBINING = _re.compile(r"(?<=[A-Za-z])[\u0300-\u036f]+")


def _v4_combining(text: str) -> str:
    return text if text.isascii() else _V4_COMBINING.sub("", text)


# Step 6: look-alike letters. A WORD is a maximal run of scalars for which `str.isalpha()` is true (general category
# Lu, Ll, Lt, Lm or Lo in Unicode 16.0.0, the table Redeye would pin as LETTERS). A word whose every scalar is an ASCII
# letter or one of the 47 look-alikes in `_LOOKALIKE`, and which holds at least one look-alike, has its look-alikes
# replaced by their Latin letter when EITHER the word itself also holds an ASCII letter (a mixed-script word: no
# Cyrillic or Greek word holds an ASCII letter, so it is always smuggling) OR the whole text is mostly Latin
# (`latin` counts [A-Za-z], `other` counts scalars in U+0370..=U+052F; other > 0 and latin >= 3 * other).
# Hardening over the lab definition (sha256 7505755a...f4df89), which applied the whole-text gate to every word, so
# an unrelated Cyrillic or Greek block anywhere switched the fold off for a mixed-script payload.
# Leaves alone: a word of look-alikes only in a text not mostly Latin (pure Cyrillic or Greek prose), a word holding
# any other letter, and every scalar that is not a letter (a numeric scalar such as U+00B2 SUPERSCRIPT TWO, which
# v3's `[^\W\d_]` took into a word, now ends the word).
def _v4_fold_word(word: list[str], mostly_latin: bool) -> str:
    if all(_v4_is_ascii_letter(c) or c in _LOOKALIKE for c in word):
        mixed = any(_v4_is_ascii_letter(c) for c in word)
        if mixed or mostly_latin:
            return "".join(_LOOKALIKE.get(c, c) for c in word)
    return "".join(word)


def _v4_lookalikes(text: str) -> str:
    if text.isascii():
        return text
    latin = sum(1 for c in text if _v4_is_ascii_letter(c))
    other = sum(1 for c in text if "\u0370" <= c <= "\u052f")
    mostly_latin = other > 0 and latin >= 3 * other
    out: list[str] = []
    word: list[str] = []
    for c in text:
        if c.isalpha():
            word.append(c)
            continue
        if word:
            out.append(_v4_fold_word(word, mostly_latin))
            word = []
        out.append(c)
    if word:
        out.append(_v4_fold_word(word, mostly_latin))
    return "".join(out)


# Step 7: spaced-out single characters. Four separators applied one after another (space, then dot, dash, underscore),
# implemented via a linear O(N) dynamic program matching Rust `crates/core/src/prepass/decoder.rs::spaced` with exact
# greedy leftmost non-overlapping semantics and zero regex backtracking:
#   start      the text's start, or right after one of the six whitespace characters
#   5 or more  ITEM SEP pairs, ITEM any character but U+000A, SEP the one separator of this pass
#   last item  for space: any character but the six whitespace characters; for the other three: any but U+000A
#   end        the text's end, or right before one of the six whitespace characters
# A match whose items (every second character from its first) hold at least four ASCII letters [A-Za-z] is replaced
# by its items; a match with fewer is kept as written AND consumed (the scan goes on after it, not inside it).
# Leaves alone: runs parted by any other character (U+00A0 and U+2003 are not separators), runs bounded by anything
# but the six whitespace characters or the text's ends, runs of fewer than six items, runs of fewer than four ASCII
# letters (a run of Cyrillic letters is left as written).
_V4_WS_SET = frozenset(_V4_WHITESPACE)


def _v4_spaced_one(text: str, sep: str) -> str:
    n = len(text)
    if n < 11 or text.count(sep) < 5:
        return text
    ws = _V4_WS_SET
    is_space = sep == " "
    if is_space and not text.strip(_V4_WHITESPACE):
        return text
    # last_close[i]: latest index <= i of the same parity as i that can close a match
    # (valid last item followed by end-of-text or one of the six _V4_WHITESPACE chars).
    last_close = [-1] * n
    prev0 = -1
    prev1 = -1
    for i, ch in enumerate(text):
        end_ok = (i + 1 == n) or (text[i + 1] in ws)
        item_ok = (ch not in ws) if is_space else (ch != "\n")
        if end_ok and item_ok:
            if i & 1:
                prev1 = i
            else:
                prev0 = i
        last_close[i] = prev1 if (i & 1) else prev0
    if prev0 < 10 and prev1 < 10:
        return text
    # pairs[i]: longest run of consecutive (ITEM, sep) pairs starting at i with ITEM != '\n'.
    pairs = [0] * (n + 2)
    for i in range(n - 2, -1, -1):
        if text[i] != "\n" and text[i + 1] == sep:
            pairs[i] = pairs[i + 2] + 1
    out: list[str] = []
    copied = 0
    at = 0
    while at < n:
        p = pairs[at]
        if p >= 5 and (at == 0 or text[at - 1] in ws):
            hi = at + 2 * p
            if hi == n:
                hi -= 2
            if hi >= at + 10:
                pos = last_close[hi]
                if pos >= at + 10:
                    end = pos + 1
                    items = text[at:end:2]
                    if sum(1 for c in items if "A" <= c <= "Z" or "a" <= c <= "z") >= 4:
                        out.append(text[copied:at])
                        out.append(items)
                        copied = end
                    at = end
                    continue
        at += 1
    if not out:
        return text
    out.append(text[copied:])
    return "".join(out)


def _v4_spaced(text: str) -> str:
    for sep in _SEPARATORS:
        text = _v4_spaced_one(text, sep)
    return text


def _v4_pass(text: str) -> str:
    """One pass of v4: v3's steps in v3's order with change 1 (decode only to covered scalars) and change 3 (ASCII
    classes stated explicitly). Step 1 and step 8 are `sanitize_boundary_v2`."""
    text = sanitize_boundary_v2(text)  # step 1
    text = _v4_references(text)  # step 2
    text = _v4_escapes(text)  # step 3
    text = _v4_percent(text)  # step 4
    text = _v4_combining(text)  # step 5
    text = _v4_lookalikes(text)  # step 6
    text = _v4_spaced(text)  # step 7
    return sanitize_boundary_v2(text)  # step 8


def sanitize_boundary_v4(text: str) -> str:
    """Reference `DecodeV4` pre-pass matching `redeye_core::prepass::decode_boundary`. Relative to `v3`:

    1. A numeric character reference, a `\\u`/`\\x` escape (a joined surrogate pair included) or a percent run is
       decoded only if every scalar it yields is accepted by v3's `_scalar` AND assigned in Unicode 16.0.0 (category
       not Cn). Otherwise it is left exactly as written (a percent run as a whole).
    2. THREE LAYERS: the pass is applied, and applied again while the text changes, at most three times in all. A
       text still changing after the third application is returned as the third left it. This is a limit, not
       idempotence: `v4(v4(x)) == v4(x)` only when x needs at most three applications.
    3. Whitespace is the six characters U+0009..=U+000D and U+0020; "a letter" in the spaced rule is [A-Za-z]; a
       word in the look-alike rule is a maximal run of `str.isalpha()` scalars; reference digits are [0-9].

    Per text: the function sees ONE stream. The look-alike count and the spaced-run scan look across the whole text
    it is given, so a caller that decodes a task and a content applies it to each separately.
    It never lengthens a text, in code points or in UTF-8 bytes. It refuses to run (RuntimeError) under any Unicode
    table but 16.0.0, so a different interpreter fails loudly instead of deciding differently."""
    if not _V4_TABLES_MATCH:
        raise RuntimeError(f"sanitize_boundary_v4 is defined on Unicode {_V4_UNICODE}; this interpreter has {_unicodedata.unidata_version}")
    for _ in range(_V4_PASSES):
        after = _v4_pass(text)
        if after == text:
            return text
        text = after
    return text


# Reference pre-passes by version name.
PREPASSES = {"v1": sanitize_boundary, "v2": sanitize_boundary_v2, "v3": sanitize_boundary_v3, "v4": sanitize_boundary_v4}
