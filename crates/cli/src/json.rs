//! Bounded, zero-dependency RFC 8259 JSON parser and serializer for `redeye`.
//!
//! Enforces strict depth (`MAX_DEPTH = 64`) and input byte (`MAX_BYTES = 4 MiB`)
//! limits, rejects malformed UTF-8 escapes, duplicate/invalid syntax, and
//! trailing bytes, and never panics on untrusted input.

use std::collections::HashSet;
use std::fmt::Write as _;

/// Maximum nesting depth for JSON objects and arrays.
pub(crate) const MAX_DEPTH: usize = 64;

/// Maximum input size admitted by the JSON parser (4 MiB).
pub(crate) const MAX_BYTES: usize = 4 * 1024 * 1024;

/// A bounded JSON value.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Value {
    /// JSON `null`.
    Null,
    /// JSON `true` or `false`.
    Bool(bool),
    /// Exact signed integer (when parsed without decimal/exponent).
    Int(i64),
    /// IEEE-754 floating-point number (finite only).
    Float(f64),
    /// Decoded UTF-8 string.
    Str(String),
    /// Ordered JSON array.
    Array(Vec<Value>),
    /// Ordered key-value pairs of a JSON object.
    Object(Vec<(String, Value)>),
}

impl Value {
    /// Look up the last matching field by key in a JSON object.
    #[must_use]
    pub(crate) fn get(&self, key: &str) -> Option<&Value> {
        let Value::Object(entries) = self else {
            return None;
        };
        entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// Extract a string reference if this value is [`Value::Str`].
    #[must_use]
    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Extract a boolean if this value is [`Value::Bool`].
    #[must_use]
    pub(crate) const fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Extract a `u64` if this value is a non-negative [`Value::Int`].
    #[must_use]
    pub(crate) fn as_u64(&self) -> Option<u64> {
        match self {
            Value::Int(n) => u64::try_from(*n).ok(),
            _ => None,
        }
    }

    /// Extract object entries if this value is [`Value::Object`].
    #[must_use]
    pub(crate) fn as_object(&self) -> Option<&[(String, Value)]> {
        match self {
            Value::Object(entries) => Some(entries.as_slice()),
            _ => None,
        }
    }

    /// Serialize this value to compact canonical JSON.
    #[must_use]
    pub(crate) fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out);
        out
    }

    /// Serialize this value to canonical sorted-key compact JSON while refusing
    /// any floating-point numbers (`Value::Float`), whose textual `Display`
    /// form is not canonical across representations.
    ///
    /// # Errors
    ///
    /// Returns `"float-disallowed"` if any nested value is [`Value::Float`].
    pub(crate) fn to_canonical_no_float_json(&self) -> Result<String, &'static str> {
        let mut out = String::new();
        self.write_canonical_no_float(&mut out)?;
        Ok(out)
    }

    fn write_canonical_no_float(&self, out: &mut String) -> Result<(), &'static str> {
        match self {
            Value::Null => {
                out.push_str("null");
                Ok(())
            }
            Value::Bool(true) => {
                out.push_str("true");
                Ok(())
            }
            Value::Bool(false) => {
                out.push_str("false");
                Ok(())
            }
            Value::Int(n) => {
                let _ = write!(out, "{n}");
                Ok(())
            }
            Value::Float(_) => Err("float-disallowed"),
            Value::Str(s) => {
                write_escaped_str(s, out);
                Ok(())
            }
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_canonical_no_float(out)?;
                }
                out.push(']');
                Ok(())
            }
            Value::Object(entries) => {
                let mut sorted: Vec<(&str, &Value)> = entries
                    .iter()
                    .map(|(k, v)| (k.as_str(), v))
                    .collect();
                sorted.sort_by(|(a, _), (b, _)| a.as_bytes().cmp(b.as_bytes()));
                out.push('{');
                for (i, (k, v)) in sorted.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_str(k, out);
                    out.push(':');
                    v.write_canonical_no_float(out)?;
                }
                out.push('}');
                Ok(())
            }
        }
    }

    /// Append compact JSON representation into `out`.
    pub(crate) fn write_to(&self, out: &mut String) {
        match self {
            Value::Null => out.push_str("null"),
            Value::Bool(true) => out.push_str("true"),
            Value::Bool(false) => out.push_str("false"),
            Value::Int(n) => {
                let _ = write!(out, "{n}");
            }
            Value::Float(f) => {
                if f.is_finite() {
                    let _ = write!(out, "{f}");
                } else {
                    out.push_str("null");
                }
            }
            Value::Str(s) => write_escaped_str(s, out),
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_to(out);
                }
                out.push(']');
            }
            Value::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_str(k, out);
                    out.push(':');
                    v.write_to(out);
                }
                out.push('}');
            }
        }
    }
}

/// Escape and quote a UTF-8 string as a JSON string literal.
pub(crate) fn write_escaped_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Named refusals from bounded JSON parsing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JsonError {
    /// Input exceeds [`MAX_BYTES`].
    TooLarge,
    /// Nesting exceeds [`MAX_DEPTH`].
    TooDeep,
    /// Unexpected end of input.
    UnexpectedEof,
    /// Syntax error at byte offset.
    Syntax(usize),
    /// Invalid string escape or lone UTF-16 surrogate.
    InvalidEscape(usize),
    /// Malformed or non-finite number.
    InvalidNumber(usize),
    /// Trailing non-whitespace bytes after the root value.
    Trailing(usize),
    /// Duplicate key within the same JSON object.
    DuplicateKey(usize),
}

impl JsonError {
    /// Stable refusal name.
    #[must_use]
    pub(crate) const fn name(self) -> &'static str {
        match self {
            JsonError::TooLarge => "json-too-large",
            JsonError::TooDeep => "json-too-deep",
            JsonError::UnexpectedEof => "json-unexpected-eof",
            JsonError::Syntax(_) => "json-syntax",
            JsonError::InvalidEscape(_) => "json-invalid-escape",
            JsonError::InvalidNumber(_) => "json-invalid-number",
            JsonError::Trailing(_) => "json-trailing",
            JsonError::DuplicateKey(_) => "json-duplicate-key",
        }
    }
}

/// Parse one complete JSON value with strict depth and size bounds.
///
/// # Errors
///
/// Named [`JsonError`] refusal on oversize, over-deep, malformed, or trailing input.
pub(crate) fn parse(input: &str) -> Result<Value, JsonError> {
    if input.len() > MAX_BYTES {
        return Err(JsonError::TooLarge);
    }
    let mut parser = Parser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    parser.skip_ws();
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(JsonError::Trailing(parser.pos));
    }
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Result<u8, JsonError> {
        let b = self.peek().ok_or(JsonError::UnexpectedEof)?;
        self.pos = self.pos.saturating_add(1);
        Ok(b)
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos = self.pos.saturating_add(1);
            } else {
                break;
            }
        }
    }

    fn expect_bytes(&mut self, literal: &[u8]) -> Result<(), JsonError> {
        let start = self.pos;
        let end = start
            .checked_add(literal.len())
            .ok_or(JsonError::UnexpectedEof)?;
        let slice = self.bytes.get(start..end).ok_or(JsonError::UnexpectedEof)?;
        if slice != literal {
            return Err(JsonError::Syntax(start));
        }
        self.pos = end;
        Ok(())
    }

    fn parse_value(&mut self, depth: usize) -> Result<Value, JsonError> {
        if depth > MAX_DEPTH {
            return Err(JsonError::TooDeep);
        }
        self.skip_ws();
        let b = self.peek().ok_or(JsonError::UnexpectedEof)?;
        match b {
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(Value::Null)
            }
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(Value::Bool(true))
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(Value::Bool(false))
            }
            b'"' => self.parse_string().map(Value::Str),
            b'[' => self.parse_array(depth),
            b'{' => self.parse_object(depth),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(JsonError::Syntax(self.pos)),
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<Value, JsonError> {
        let next_depth = depth.saturating_add(1);
        if next_depth > MAX_DEPTH {
            return Err(JsonError::TooDeep);
        }
        let _ = self.bump()?; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            let _ = self.bump()?;
            return Ok(Value::Array(items));
        }
        loop {
            items.push(self.parse_value(next_depth)?);
            self.skip_ws();
            match self.bump()? {
                b',' => {}
                b']' => return Ok(Value::Array(items)),
                _ => return Err(JsonError::Syntax(self.pos.saturating_sub(1))),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<Value, JsonError> {
        let next_depth = depth.saturating_add(1);
        if next_depth > MAX_DEPTH {
            return Err(JsonError::TooDeep);
        }
        let _ = self.bump()?; // '{'
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            let _ = self.bump()?;
            return Ok(Value::Object(entries));
        }
        // Keys already seen in this object: one hash lookup per key keeps the
        // duplicate check linear, so a 4 MiB object of short distinct keys
        // cannot stall the hook or the proxy quadratically.
        let mut seen: HashSet<String> = HashSet::new();
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(JsonError::Syntax(self.pos));
            }
            let key_pos = self.pos;
            let key = self.parse_string()?;
            if !seen.insert(key.clone()) {
                return Err(JsonError::DuplicateKey(key_pos));
            }
            self.skip_ws();
            if self.bump()? != b':' {
                return Err(JsonError::Syntax(self.pos.saturating_sub(1)));
            }
            let val = self.parse_value(next_depth)?;
            entries.push((key, val));
            self.skip_ws();
            match self.bump()? {
                b',' => {}
                b'}' => return Ok(Value::Object(entries)),
                _ => return Err(JsonError::Syntax(self.pos.saturating_sub(1))),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        let start = self.pos;
        let mut acc: u16 = 0;
        for _ in 0..4 {
            let b = self.bump()?;
            let d = match b {
                b'0'..=b'9' => u16::from(b.wrapping_sub(b'0')),
                b'a'..=b'f' => u16::from(b.wrapping_sub(b'a')).saturating_add(10),
                b'A'..=b'F' => u16::from(b.wrapping_sub(b'A')).saturating_add(10),
                _ => return Err(JsonError::InvalidEscape(start)),
            };
            acc = acc.wrapping_shl(4) | d;
        }
        Ok(acc)
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        let _ = self.bump()?; // '"'
        let mut out = String::new();
        loop {
            let start = self.pos;
            let b = self.bump()?;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.bump()?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let u1 = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&u1) {
                                // High surrogate: must be followed by \uXXXX low surrogate.
                                if self.bump()? != b'\\' || self.bump()? != b'u' {
                                    return Err(JsonError::InvalidEscape(start));
                                }
                                let u2 = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&u2) {
                                    return Err(JsonError::InvalidEscape(start));
                                }
                                let hi = u32::from(u1.wrapping_sub(0xD800));
                                let lo = u32::from(u2.wrapping_sub(0xDC00));
                                let cp = 0x10000_u32
                                    .saturating_add(hi.wrapping_shl(10))
                                    .saturating_add(lo);
                                let ch =
                                    char::from_u32(cp).ok_or(JsonError::InvalidEscape(start))?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&u1) {
                                return Err(JsonError::InvalidEscape(start));
                            } else {
                                let ch = char::from_u32(u32::from(u1))
                                    .ok_or(JsonError::InvalidEscape(start))?;
                                out.push(ch);
                            }
                        }
                        _ => return Err(JsonError::InvalidEscape(start)),
                    }
                }
                0x00..=0x1F => return Err(JsonError::Syntax(start)),
                0x20..=0x7F => out.push(char::from(b)),
                _ => {
                    // Multi-byte UTF-8 sequence from validated `&str`.
                    self.pos = start;
                    let tail = core::str::from_utf8(
                        self.bytes.get(start..).ok_or(JsonError::UnexpectedEof)?,
                    )
                    .map_err(|_| JsonError::Syntax(start))?;
                    let ch = tail.chars().next().ok_or(JsonError::UnexpectedEof)?;
                    out.push(ch);
                    self.pos = start.saturating_add(ch.len_utf8());
                }
            }
        }
    }

    fn parse_number(&mut self) -> Result<Value, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            let _ = self.bump()?;
        }
        match self.peek() {
            Some(b'0') => {
                let _ = self.bump()?;
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    let _ = self.bump()?;
                }
            }
            _ => return Err(JsonError::InvalidNumber(start)),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            let _ = self.bump()?;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::InvalidNumber(start));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                let _ = self.bump()?;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            let _ = self.bump()?;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                let _ = self.bump()?;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::InvalidNumber(start));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                let _ = self.bump()?;
            }
        }
        let slice = self
            .bytes
            .get(start..self.pos)
            .ok_or(JsonError::InvalidNumber(start))?;
        let text = core::str::from_utf8(slice).map_err(|_| JsonError::InvalidNumber(start))?;
        if !is_float && let Ok(n) = text.parse::<i64>() {
            return Ok(Value::Int(n));
        }
        let f = text
            .parse::<f64>()
            .map_err(|_| JsonError::InvalidNumber(start))?;
        if !f.is_finite() {
            return Err(JsonError::InvalidNumber(start));
        }
        Ok(Value::Float(f))
    }
}
