//! A bounded reader for the subset of TOML 1.0 a policy file is written in.
//!
//! Read: comments, `[table]` and `[[array-of-tables]]` headers (dotted),
//! `key = value` with bare, basic-quoted and literal-quoted keys (dotted),
//! basic and literal one-line strings, decimal integers, booleans, arrays
//! (across lines, a trailing comma allowed) and one-line inline tables.
//! Refused by name: multi-line strings, floats, dates and times, any other
//! integer notation, a repeated key or table, and every bound. Every bound
//! is judged before anything is allocated from it; the source length before
//! a byte is read.

use alloc::string::String;
use alloc::vec::Vec;

use crate::bounds::{
    NAME_BYTES_MAX, POLICY_DEPTH_MAX, POLICY_NODES_MAX, POLICY_SOURCE_BYTES_MAX,
    POLICY_STRING_BYTES_MAX,
};

/// A value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    /// A string.
    Str(String),
    /// An integer.
    Int(i64),
    /// A boolean.
    Bool(bool),
    /// An array.
    Array(Vec<Value>),
    /// A table.
    Table(Table),
    /// An array of tables, from `[[header]]`s.
    Tables(Vec<Table>),
}

impl Value {
    /// The value's TOML type, for a refusal.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Value::Str(_) => "string",
            Value::Int(_) => "integer",
            Value::Bool(_) => "boolean",
            Value::Array(_) => "array",
            Value::Table(_) => "table",
            Value::Tables(_) => "array of tables",
        }
    }
}

/// A table: its entries in the order they were written.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Table {
    /// Key and value, in order.
    pub entries: Vec<(String, Value)>,
    explicit: bool,
}

impl Table {
    /// The value at `key`.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.entries
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }
}

/// Why a policy file did not read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TomlErrorKind {
    /// Past [`POLICY_SOURCE_BYTES_MAX`], before a byte was read.
    TooLarge,
    /// Not UTF-8.
    NotUtf8,
    /// Not TOML.
    Syntax,
    /// TOML this subset does not read.
    Unsupported,
    /// Nested past [`POLICY_DEPTH_MAX`].
    TooDeep,
    /// Past [`POLICY_NODES_MAX`] keys, tables and values.
    TooManyNodes,
    /// A string past [`POLICY_STRING_BYTES_MAX`].
    StringTooLong,
    /// A key past [`NAME_BYTES_MAX`].
    KeyTooLong,
    /// A key or table defined twice.
    DuplicateKey,
}

impl TomlErrorKind {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            TomlErrorKind::TooLarge => "policy-source-bound",
            TomlErrorKind::NotUtf8 => "policy-not-utf8",
            TomlErrorKind::Syntax => "policy-syntax",
            TomlErrorKind::Unsupported => "policy-toml-unsupported",
            TomlErrorKind::TooDeep => "policy-depth-bound",
            TomlErrorKind::TooManyNodes => "policy-nodes-bound",
            TomlErrorKind::StringTooLong => "policy-string-bound",
            TomlErrorKind::KeyTooLong => "policy-key-bound",
            TomlErrorKind::DuplicateKey => "policy-duplicate-key",
        }
    }
}

/// A refusal and the line it was found on (1-based).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TomlError {
    /// What.
    pub kind: TomlErrorKind,
    /// Where.
    pub line: u32,
}

struct Reader<'a> {
    src: &'a [u8],
    pos: usize,
    line: u32,
    nodes: usize,
}

type Read<T> = Result<T, TomlError>;

fn child<'t>(table: &'t mut Table, key: &str, line: u32) -> Read<&'t mut Table> {
    let duplicate = TomlError {
        kind: TomlErrorKind::DuplicateKey,
        line,
    };
    let index = if let Some(index) = table.entries.iter().position(|(name, _)| name == key) {
        index
    } else {
        table
            .entries
            .push((String::from(key), Value::Table(Table::default())));
        table.entries.len().saturating_sub(1)
    };
    match table.entries.get_mut(index).map(|(_, value)| value) {
        Some(Value::Table(found)) => Ok(found),
        Some(Value::Tables(found)) => found.last_mut().ok_or(duplicate),
        _ => Err(duplicate),
    }
}

fn walk<'t>(mut table: &'t mut Table, path: &[String], line: u32) -> Read<&'t mut Table> {
    for key in path {
        table = child(table, key, line)?;
    }
    Ok(table)
}

impl Reader<'_> {
    fn error(&self, kind: TomlErrorKind) -> TomlError {
        TomlError {
            kind,
            line: self.line,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn peek_at(&self, ahead: usize) -> Option<u8> {
        self.src.get(self.pos.saturating_add(ahead)).copied()
    }

    fn bump(&mut self) {
        self.pos = self.pos.saturating_add(1);
    }

    fn node(&mut self) -> Read<()> {
        self.nodes = self.nodes.saturating_add(1);
        if self.nodes > POLICY_NODES_MAX {
            return Err(self.error(TomlErrorKind::TooManyNodes));
        }
        Ok(())
    }

    fn skip_spaces(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t')) {
            self.bump();
        }
    }

    fn skip_comment(&mut self) -> Read<()> {
        if self.peek() == Some(b'#') {
            while let Some(byte) = self.peek() {
                if byte == b'\n' || byte == b'\r' {
                    break;
                }
                if byte < 0x20 && byte != b'\t' {
                    return Err(self.error(TomlErrorKind::Syntax));
                }
                self.bump();
            }
        }
        Ok(())
    }

    /// A newline, or the end of input.
    fn end_of_line(&mut self) -> Read<()> {
        self.skip_spaces();
        self.skip_comment()?;
        match self.peek() {
            None => Ok(()),
            Some(b'\n') => {
                self.bump();
                self.line = self.line.saturating_add(1);
                Ok(())
            }
            Some(b'\r') if self.peek_at(1) == Some(b'\n') => {
                self.pos = self.pos.saturating_add(2);
                self.line = self.line.saturating_add(1);
                Ok(())
            }
            Some(_) => Err(self.error(TomlErrorKind::Syntax)),
        }
    }

    /// Spaces, comments and newlines, inside an array.
    fn skip_blank(&mut self) -> Read<()> {
        loop {
            self.skip_spaces();
            self.skip_comment()?;
            match self.peek() {
                Some(b'\n' | b'\r') => self.end_of_line()?,
                _ => return Ok(()),
            }
        }
    }

    fn simple_key(&mut self) -> Read<String> {
        let key = match self.peek() {
            Some(b'"') => self.basic_string()?,
            Some(b'\'') => self.literal_string()?,
            _ => {
                let start = self.pos;
                while matches!(
                    self.peek(),
                    Some(b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-')
                ) {
                    self.bump();
                }
                let bytes = self.src.get(start..self.pos).unwrap_or_default();
                if bytes.is_empty() {
                    return Err(self.error(TomlErrorKind::Syntax));
                }
                String::from(
                    core::str::from_utf8(bytes).map_err(|_| self.error(TomlErrorKind::NotUtf8))?,
                )
            }
        };
        if key.len() > NAME_BYTES_MAX {
            return Err(self.error(TomlErrorKind::KeyTooLong));
        }
        Ok(key)
    }

    fn key(&mut self) -> Read<Vec<String>> {
        let mut path = Vec::new();
        loop {
            self.skip_spaces();
            path.push(self.simple_key()?);
            if path.len() > POLICY_DEPTH_MAX {
                return Err(self.error(TomlErrorKind::TooDeep));
            }
            self.skip_spaces();
            if self.peek() == Some(b'.') {
                self.bump();
            } else {
                return Ok(path);
            }
        }
    }

    fn push_char(&self, out: &mut String, ch: char) -> Read<()> {
        if out.len().saturating_add(ch.len_utf8()) > POLICY_STRING_BYTES_MAX {
            return Err(self.error(TomlErrorKind::StringTooLong));
        }
        out.push(ch);
        Ok(())
    }

    fn next_char(&mut self) -> Read<char> {
        let rest = self.src.get(self.pos..).unwrap_or_default();
        let width = match rest.first() {
            None => return Err(self.error(TomlErrorKind::Syntax)),
            Some(byte) if *byte < 0x80 => 1,
            Some(byte) if *byte >= 0xf0 => 4,
            Some(byte) if *byte >= 0xe0 => 3,
            Some(_) => 2,
        };
        let bytes = rest
            .get(..width)
            .ok_or(self.error(TomlErrorKind::NotUtf8))?;
        let text = core::str::from_utf8(bytes).map_err(|_| self.error(TomlErrorKind::NotUtf8))?;
        let ch = text
            .chars()
            .next()
            .ok_or(self.error(TomlErrorKind::NotUtf8))?;
        self.pos = self.pos.saturating_add(width);
        Ok(ch)
    }

    fn basic_string(&mut self) -> Read<String> {
        if self.peek_at(1) == Some(b'"') && self.peek_at(2) == Some(b'"') {
            return Err(self.error(TomlErrorKind::Unsupported));
        }
        self.bump();
        let mut out = String::new();
        loop {
            let ch = self.next_char()?;
            match ch {
                '"' => return Ok(out),
                '\\' => {
                    let escaped = match self.next_char()? {
                        'b' => '\u{8}',
                        't' => '\t',
                        'n' => '\n',
                        'f' => '\u{c}',
                        'r' => '\r',
                        '"' => '"',
                        '\\' => '\\',
                        'u' => self.unicode(4)?,
                        'U' => self.unicode(8)?,
                        _ => return Err(self.error(TomlErrorKind::Syntax)),
                    };
                    self.push_char(&mut out, escaped)?;
                }
                ch if (ch < ' ' && ch != '\t') || ch == '\u{7f}' => {
                    return Err(self.error(TomlErrorKind::Syntax));
                }
                ch => self.push_char(&mut out, ch)?,
            }
        }
    }

    fn unicode(&mut self, digits: usize) -> Read<char> {
        let mut value: u32 = 0;
        for _ in 0..digits {
            let digit = self
                .peek()
                .and_then(|byte| char::from(byte).to_digit(16))
                .ok_or(self.error(TomlErrorKind::Syntax))?;
            self.bump();
            value = value
                .checked_mul(16)
                .and_then(|shifted| shifted.checked_add(digit))
                .ok_or(self.error(TomlErrorKind::Syntax))?;
        }
        char::from_u32(value).ok_or(self.error(TomlErrorKind::Syntax))
    }

    fn literal_string(&mut self) -> Read<String> {
        if self.peek_at(1) == Some(b'\'') && self.peek_at(2) == Some(b'\'') {
            return Err(self.error(TomlErrorKind::Unsupported));
        }
        self.bump();
        let mut out = String::new();
        loop {
            match self.next_char()? {
                '\'' => return Ok(out),
                ch if (ch < ' ' && ch != '\t') || ch == '\u{7f}' => {
                    return Err(self.error(TomlErrorKind::Syntax));
                }
                ch => self.push_char(&mut out, ch)?,
            }
        }
    }

    fn integer(&mut self) -> Read<i64> {
        let negative = match self.peek() {
            Some(b'-') => {
                self.bump();
                true
            }
            Some(b'+') => {
                self.bump();
                false
            }
            _ => false,
        };
        let mut value: i64 = 0;
        let mut digits = 0usize;
        let mut last_underscore = false;
        while let Some(byte) = self.peek() {
            match byte {
                b'0'..=b'9' => {
                    if digits == 1 && value == 0 {
                        return Err(self.error(TomlErrorKind::Unsupported));
                    }
                    value = value
                        .checked_mul(10)
                        .and_then(|shifted| {
                            shifted.checked_add(i64::from(byte.saturating_sub(b'0')))
                        })
                        .ok_or(self.error(TomlErrorKind::Unsupported))?;
                    digits = digits.saturating_add(1);
                    last_underscore = false;
                }
                b'_' if digits > 0 && !last_underscore => last_underscore = true,
                b'.' | b'e' | b'E' | b':' | b'-' | b'x' | b'o' | b'b' | b'T' | b'Z' => {
                    return Err(self.error(TomlErrorKind::Unsupported));
                }
                _ => break,
            }
            self.bump();
        }
        if digits == 0 || last_underscore {
            return Err(self.error(TomlErrorKind::Syntax));
        }
        Ok(if negative {
            value.saturating_neg()
        } else {
            value
        })
    }

    fn word(&mut self, word: &[u8]) -> bool {
        let end = self.pos.saturating_add(word.len());
        if self.src.get(self.pos..end) == Some(word)
            && !matches!(
                self.src.get(end),
                Some(b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-')
            )
        {
            self.pos = end;
            true
        } else {
            false
        }
    }

    fn value(&mut self, depth: usize) -> Read<Value> {
        if depth > POLICY_DEPTH_MAX {
            return Err(self.error(TomlErrorKind::TooDeep));
        }
        self.node()?;
        match self.peek() {
            Some(b'"') => Ok(Value::Str(self.basic_string()?)),
            Some(b'\'') => Ok(Value::Str(self.literal_string()?)),
            Some(b'[') => self.array(depth),
            Some(b'{') => self.inline_table(depth),
            Some(b'0'..=b'9' | b'+' | b'-') => {
                if matches!(self.peek_at(1), Some(b'i' | b'n')) {
                    return Err(self.error(TomlErrorKind::Unsupported));
                }
                Ok(Value::Int(self.integer()?))
            }
            Some(b't') if self.word(b"true") => Ok(Value::Bool(true)),
            Some(b'f') if self.word(b"false") => Ok(Value::Bool(false)),
            Some(b'i' | b'n') if self.word(b"inf") || self.word(b"nan") => {
                Err(self.error(TomlErrorKind::Unsupported))
            }
            _ => Err(self.error(TomlErrorKind::Syntax)),
        }
    }

    fn array(&mut self, depth: usize) -> Read<Value> {
        self.bump();
        let mut items = Vec::new();
        loop {
            self.skip_blank()?;
            if self.peek() == Some(b']') {
                self.bump();
                return Ok(Value::Array(items));
            }
            items.push(self.value(depth.saturating_add(1))?);
            self.skip_blank()?;
            match self.peek() {
                Some(b',') => self.bump(),
                Some(b']') => {
                    self.bump();
                    return Ok(Value::Array(items));
                }
                _ => return Err(self.error(TomlErrorKind::Syntax)),
            }
        }
    }

    fn inline_table(&mut self, depth: usize) -> Read<Value> {
        self.bump();
        let mut table = Table {
            entries: Vec::new(),
            explicit: true,
        };
        self.skip_spaces();
        if self.peek() == Some(b'}') {
            self.bump();
            return Ok(Value::Table(table));
        }
        loop {
            self.key_value(&mut table, depth.saturating_add(1))?;
            self.skip_spaces();
            match self.peek() {
                Some(b',') => {
                    self.bump();
                    self.skip_spaces();
                }
                Some(b'}') => {
                    self.bump();
                    return Ok(Value::Table(table));
                }
                _ => return Err(self.error(TomlErrorKind::Syntax)),
            }
        }
    }

    fn key_value(&mut self, table: &mut Table, depth: usize) -> Read<()> {
        let path = self.key()?;
        self.node()?;
        self.skip_spaces();
        if self.peek() != Some(b'=') {
            return Err(self.error(TomlErrorKind::Syntax));
        }
        self.bump();
        self.skip_spaces();
        let value = self.value(depth.saturating_add(path.len()))?;
        let line = self.line;
        let Some((last, parents)) = path.split_last() else {
            return Err(self.error(TomlErrorKind::Syntax));
        };
        let target = walk(table, parents, line)?;
        if target.get(last).is_some() {
            return Err(self.error(TomlErrorKind::DuplicateKey));
        }
        target.entries.push((last.clone(), value));
        Ok(())
    }
}

/// Read a policy file.
///
/// # Errors
///
/// A [`TomlError`] naming the first refusal and its line.
pub fn parse(src: &[u8]) -> Result<Table, TomlError> {
    if src.len() > POLICY_SOURCE_BYTES_MAX {
        return Err(TomlError {
            kind: TomlErrorKind::TooLarge,
            line: 0,
        });
    }
    if core::str::from_utf8(src).is_err() {
        return Err(TomlError {
            kind: TomlErrorKind::NotUtf8,
            line: 0,
        });
    }
    let mut reader = Reader {
        src,
        pos: 0,
        line: 1,
        nodes: 0,
    };
    let mut root = Table::default();
    let mut current: Vec<String> = Vec::new();
    loop {
        reader.skip_spaces();
        match reader.peek() {
            None => return Ok(root),
            Some(b'#' | b'\n' | b'\r') => reader.end_of_line()?,
            Some(b'[') => {
                let many = reader.peek_at(1) == Some(b'[');
                reader.bump();
                if many {
                    reader.bump();
                }
                let path = reader.key()?;
                reader.node()?;
                for _ in 0..if many { 2 } else { 1 } {
                    if reader.peek() != Some(b']') {
                        return Err(reader.error(TomlErrorKind::Syntax));
                    }
                    reader.bump();
                }
                header(&mut root, &path, many, reader.line)?;
                current = path;
                reader.end_of_line()?;
            }
            Some(_) => {
                let line = reader.line;
                let table = walk(&mut root, &current, line)?;
                reader.key_value(table, current.len())?;
                reader.end_of_line()?;
            }
        }
    }
}

fn header(root: &mut Table, path: &[String], many: bool, line: u32) -> Read<()> {
    let duplicate = TomlError {
        kind: TomlErrorKind::DuplicateKey,
        line,
    };
    let Some((last, parents)) = path.split_last() else {
        return Err(duplicate);
    };
    let parent = walk(root, parents, line)?;
    let fresh = Table {
        entries: Vec::new(),
        explicit: true,
    };
    match parent
        .entries
        .iter_mut()
        .find(|(name, _)| name == last)
        .map(|(_, value)| value)
    {
        None => {
            let value = if many {
                Value::Tables(alloc::vec![fresh])
            } else {
                Value::Table(fresh)
            };
            parent.entries.push((last.clone(), value));
            Ok(())
        }
        Some(Value::Tables(tables)) if many => {
            tables.push(fresh);
            Ok(())
        }
        Some(Value::Table(table)) if !many && !table.explicit => {
            table.explicit = true;
            Ok(())
        }
        Some(_) => Err(duplicate),
    }
}
