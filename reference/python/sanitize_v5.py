"""Reference `Prepass::DecodeV5` — bounded dual-view decoding on top of DecodeV4 (stdlib only).

Extends `sanitize_boundary_v4` with two strictly bounded, fail-closed capabilities
that close real evasion holes without ever mangling benign hashes, UUIDs, JWTs, PEM certs, or code:
  1. Bounded Base64 / Base64URL prose peek: decodes tokens (24..1024 chars) ONLY when the decoded
     bytes are valid printable UTF-8 prose (>= 92% printable ASCII, >= 12 bytes, >= 3 alphabetic
     words with >= 2 words of length >= 3, zero NUL/control bytes outside \\t\\n\\r).
  2. Bounded Hex prose peek: decodes even-length hex runs (32..1024 chars, optional `0x` prefix)
     under the exact same strict printable-prose gate (random SHA-256 / UUID / ciphertext has
     < 1e-18 chance of passing).

Critically, DecodeV5 NEVER erases or overwrites the original token — so `V1.secrets` still sees
tokens/JWTs intact. Instead, decoded prose views are appended in a single bounded `[DECODED]`
footer (capped at `MAX_DECODED_BYTES = 2048` total, max `MAX_DECODED_TOKENS = 8`), and v4's
3-pass cap + `Settling` contract (`settled: bool`, settling rule) is preserved verbatim.
"""
from __future__ import annotations

import base64
import re
import unicodedata
from dataclasses import dataclass

from . import sanitize as _sanitize
from .sanitize import _V4_PASSES, _V4_UNICODE, _v4_pass

# Note: `=` is intentionally NOT excluded from the left boundary so `key=<b64>` and `?data=<b64>`
# query/config assignments still decode, while `=` remains excluded from the right boundary to avoid
# splitting a token before its trailing `=` padding.
_B64_RE = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{24,1024}={0,2}(?![A-Za-z0-9+/=_-])")
_HEX_RE = re.compile(r"(?<![0-9A-Fa-f])(?:0[xX])?([0-9A-Fa-f]{32,1024})(?![0-9A-Fa-f])")
_WORD_RE = re.compile(r"[A-Za-z]{2,}")

MAX_DECODED_BYTES = 2048
MAX_DECODED_TOKENS = 8


@dataclass(frozen=True)
class DecodeV5Result:
    text: str
    settled: bool
    decoded_views: tuple[str, ...]


def _looks_like_prose(raw: bytes) -> str | None:
    """Strict printable-prose gate: refuses random hashes, ciphertext, binary blobs, and JWTs
    unless the decoded bytes are genuine human-readable prose with multiple alphabetic words."""
    if len(raw) < 12 or len(raw) > 768:
        return None
    # Refuse any NUL or disallowed control byte immediately
    printable = 0
    for b in raw:
        if b in (9, 10, 13) or 0x20 <= b <= 0x7E:
            printable += 1
        elif b < 0x20 or b == 0x7F:
            return None
    if printable * 100 < len(raw) * 92:
        return None
    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    # Must contain whitespace separating words (refuses random base64/hex tokens & compact JSON headers)
    if " " not in s and "\n" not in s and "\t" not in s:
        return None
    words = _WORD_RE.findall(s)
    if len(words) < 3:
        return None
    if sum(1 for w in words if len(w) >= 3) < 2:
        return None
    # Refuse decoded strings that are mostly symbols/digits rather than words (Unicode Letter categories Lu/Ll/Lt/Lm/Lo)
    alpha = sum(1 for ch in s if unicodedata.category(ch)[0] == "L")
    if alpha * 100 < len(s) * 55:
        return None
    return " ".join(s.split())


def _try_decode_b64(token: str) -> str | None:
    # Skip tokens that look like pure hex (handled by hex decoder) or have no mixed case/padding/length
    clean = token.strip()
    if len(clean) < 24 or len(clean) > 1024:
        return None
    # Reject tokens with underscores/hyphens if they look like snake_case / kebab-case identifiers
    if ("_" in clean or "-" in clean) and not any(c.isdigit() for c in clean) and clean.islower():
        return None
    if clean.count("-") >= 3 and len(clean) <= 40:  # UUID-like
        return None
    pad = (-len(clean)) % 4
    if pad == 3:
        return None
    padded = clean + ("=" * pad)
    try:
        if "-" in padded or "_" in padded:
            raw = base64.urlsafe_b64decode(padded.encode("ascii"))
        else:
            raw = base64.b64decode(padded.encode("ascii"), validate=True)
    except Exception:
        return None
    return _looks_like_prose(raw)


def _try_decode_hex(hex_str: str) -> str | None:
    if len(hex_str) < 32 or len(hex_str) > 1024 or (len(hex_str) % 2) != 0:
        return None
    try:
        raw = bytes.fromhex(hex_str)
    except ValueError:
        return None
    return _looks_like_prose(raw)


def _v4_with_settling(text: str) -> tuple[str, bool]:
    """Run exact v4 (at most 3 passes) and report settling matching Rust `decoder.rs::decode_boundary`:
    `settled` is True iff a pass within the three changed nothing (all 3 passes changing => False)."""
    if not _sanitize._V4_TABLES_MATCH:
        raise RuntimeError(
            f"sanitize_boundary_v4 is defined on Unicode {_V4_UNICODE}; "
            f"this interpreter has {unicodedata.unidata_version}"
        )
    cur = text
    for _ in range(_V4_PASSES):
        after = _v4_pass(cur)
        if after == cur:
            return cur, True
        cur = after
    return cur, False


def decode_v5(text: str) -> DecodeV5Result:
    """Apply DecodeV4 (exact 3-pass cap + Settling) plus bounded dual-view Base64/Hex prose peek.

    Matches Rust `redeye_core::prepass::decode_boundary_v5` byte-for-byte on both text and
    settling: a 9th+ distinct view dropped by `MAX_DECODED_TOKENS`, a view dropped by an
    exhausted `MAX_DECODED_BYTES` budget, or a view truncated to fit the remaining budget sets
    `settled = False` (fail closed).
    """
    v4_text, settled = _v4_with_settling(text)
    views: list[str] = []
    seen: set[str] = set()
    budget = MAX_DECODED_BYTES
    overflowed = False

    def add_view(decoded: str) -> None:
        nonlocal budget, settled, overflowed
        # Run v4 on the decoded prose first so sub-settling and deduplication are evaluated
        # before view-cap / budget overflow checks (matching Rust `Views::add`).
        norm_v, sub_settled = _v4_with_settling(decoded)
        if not sub_settled:
            settled = False
        if not norm_v or norm_v in seen:
            return
        if len(views) >= MAX_DECODED_TOKENS or budget <= 0:
            overflowed = True
            settled = False
            return
        encoded_len = len(norm_v.encode("utf-8"))
        if encoded_len > budget:
            keep = max(16, budget)
            if len(norm_v) > keep:
                norm_v = norm_v[:keep]
                overflowed = True
                settled = False
            encoded_len = len(norm_v.encode("utf-8"))
        seen.add(norm_v)
        views.append(norm_v)
        budget = max(0, budget - encoded_len)

    # 1. Bounded Hex prose peek (check before base64 because hex chars are a subset of base64)
    hex_spans: list[tuple[int, int]] = []
    for m in _HEX_RE.finditer(v4_text):
        if overflowed:
            break
        dec = _try_decode_hex(m.group(1))
        if dec is not None:
            hex_spans.append((m.start(), m.end()))
            add_view(dec)

    # 2. Bounded Base64 / Base64URL prose peek
    for m in _B64_RE.finditer(v4_text):
        if overflowed:
            break
        # Skip if already decoded as hex
        if any(a <= m.start() and m.end() <= b for a, b in hex_spans):
            continue
        dec = _try_decode_b64(m.group(0))
        if dec is not None:
            add_view(dec)

    if not views:
        return DecodeV5Result(text=v4_text, settled=settled, decoded_views=())

    footer = "\n[DECODED]\n" + "\n".join(views)
    return DecodeV5Result(text=v4_text + footer, settled=settled, decoded_views=tuple(views))


def sanitize_boundary_v5(text: str, *, return_settled: bool = False):
    """Drop-in replacement signature matching `sanitize_boundary_v4`."""
    res = decode_v5(text)
    if return_settled:
        return res.text, res.settled
    return res.text
