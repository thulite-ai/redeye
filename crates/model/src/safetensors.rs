//! A strict reader of `.safetensors` checkpoints, in one file or split
//! across several.
//!
//! A file is eight bytes of `u64` little-endian header length `H`, then `H`
//! bytes of UTF-8 JSON naming each tensor's `dtype`, `shape` and
//! `data_offsets` (`[start, end]`, relative to the data after the header),
//! then the tensors' bytes. Everything here is refused by name, before any of
//! it is used, and nothing panics or reads past a slice:
//!
//! * the header's length is held to
//!   `redeye_core::bounds::encoder::SAFETENSORS_HEADER_BYTES_MAX` before a
//!   byte of it is read, and a zero length or one past the file is refused;
//! * the header is read by the small JSON parser below, not a general one:
//!   UTF-8 only, no raw control character inside a string, no duplicate key
//!   in any object, nesting at most `SAFETENSORS_JSON_DEPTH_MAX`, and only
//!   whitespace after the top object (writers pad with spaces). An optional
//!   `"__metadata__"` object of string values (the reference's
//!   `Map<String, String>`; any other value is refused as `Layout`) is read
//!   for its syntax and otherwise ignored, and is never a tensor's name;
//! * a tensor's entry holds exactly `dtype`, `shape` and `data_offsets`;
//!   `dtype` is `F32` (4 bytes), `BF16` (2) or `I8` (1), the checked product
//!   of the shape times the element's bytes is exactly `end - start`,
//!   `start <= end <= data`, and `start` is a whole number of elements;
//! * the tensors' spans, sorted, cover the data exactly: no overlap, no gap
//!   and no trailing byte, as the reference implementation's own reader
//!   requires;
//! * across the files of one checkpoint, a tensor name appears once: two
//!   files that name one tensor are refused as `DuplicateTensor`, even when
//!   the two files are the same bytes (a model description names its shard
//!   files and no index, so the loader is where a collision must stop).
//!
//! Floating-point tensors are checked finite as they are read. A view's
//! bytes are borrowed from the file, never copied; `I8` values are copied
//! out, since `unsafe` is forbidden and nothing safe reinterprets `u8` as
//! `i8` in place. Every allocation is fallible.

use alloc::string::String;
use alloc::vec::Vec;

use redeye_core::bounds::encoder::{
    SAFETENSORS_HEADER_BYTES_MAX, SAFETENSORS_JSON_DEPTH_MAX, SAFETENSORS_NAME_BYTES_MAX,
    SAFETENSORS_RANK_MAX, SAFETENSORS_SHARDS_MAX, SAFETENSORS_TENSORS_MAX,
};

use crate::bf16::Bf16;

/// The bytes of a file's header length field.
const LENGTH_BYTES: usize = 8;

/// The key of the optional metadata object, which is not a tensor.
const METADATA_KEY: &str = "__metadata__";

/// A tensor's element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dtype {
    /// IEEE binary32, little-endian.
    F32,
    /// BF16, little-endian: the high half of a binary32.
    Bf16,
    /// Two's-complement 8-bit integer.
    I8,
}

impl Dtype {
    /// The bytes of one element.
    #[must_use]
    pub const fn bytes(self) -> usize {
        match self {
            Dtype::F32 => 4,
            Dtype::Bf16 => 2,
            Dtype::I8 => 1,
        }
    }

    /// The name the header spells it with.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Dtype::F32 => "F32",
            Dtype::Bf16 => "BF16",
            Dtype::I8 => "I8",
        }
    }

    fn from_name(name: &str) -> Option<Dtype> {
        match name {
            "F32" => Some(Dtype::F32),
            "BF16" => Some(Dtype::Bf16),
            "I8" => Some(Dtype::I8),
            _ => None,
        }
    }
}

/// Every way a checkpoint is refused, by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SafetensorsError {
    /// No file, or more than `SAFETENSORS_SHARDS_MAX` files.
    ShardCount,
    /// The file is shorter than its length field, or than the header that
    /// field declares.
    Truncated,
    /// The declared header is empty or longer than
    /// `SAFETENSORS_HEADER_BYTES_MAX`.
    HeaderLength,
    /// The header is not UTF-8.
    HeaderUtf8,
    /// The header is not the JSON this reader admits, at that byte.
    Json {
        /// The byte offset within the header.
        at: usize,
    },
    /// A raw control character inside a JSON string, at that byte.
    ControlCharacter {
        /// The byte offset within the header.
        at: usize,
    },
    /// Arrays and objects nested deeper than `SAFETENSORS_JSON_DEPTH_MAX`.
    /// The grammar admitted (entries and string-valued metadata in the top
    /// object, a shape or offsets array in an entry) nests three deep at
    /// most, so this is a guard on the parser, not a limit a header meets.
    Depth,
    /// One object names a key twice (a tensor twice in one file, or one of
    /// an entry's fields twice).
    DuplicateKey,
    /// The header is not an object of tensor entries, or an entry is not an
    /// object of exactly `dtype`, `shape` and `data_offsets`, or the
    /// metadata is not an object of string values, or a tensor to write is
    /// named `__metadata__`.
    Layout,
    /// A `dtype` other than `F32`, `BF16` and `I8`.
    Dtype,
    /// A shape with more than `SAFETENSORS_RANK_MAX` dimensions.
    Rank,
    /// A shape or offset is not a nonnegative integer that fits.
    Number,
    /// The shape's elements times the element's bytes overflow, or differ
    /// from `end - start`.
    ShapeBytes,
    /// A span whose start is past its end.
    Offsets,
    /// A span past the end of the data.
    OutOfBounds,
    /// A span whose start is not a whole number of elements.
    Misaligned,
    /// Two spans in one file share a byte.
    Overlap,
    /// Bytes between two spans that no tensor names.
    Gap,
    /// Bytes after the last span that no tensor names.
    TrailingBytes,
    /// An empty tensor name, or one longer than
    /// `SAFETENSORS_NAME_BYTES_MAX` bytes.
    NameLength,
    /// More than `SAFETENSORS_TENSORS_MAX` tensors in one checkpoint.
    TooManyTensors,
    /// Two files of one checkpoint name the same tensor (F1).
    DuplicateTensor {
        /// The lower file index of the two.
        first_shard: usize,
        /// The higher.
        second_shard: usize,
    },
    /// No tensor of that name.
    Missing,
    /// The tensor is not of the type the accessor reads.
    WrongDtype,
    /// A floating-point value that is NaN or infinite.
    Nonfinite {
        /// The element.
        index: usize,
    },
    /// An allocation failed.
    Resource,
}

type Result<T> = core::result::Result<T, SafetensorsError>;

fn push<T>(v: &mut Vec<T>, item: T) -> Result<()> {
    v.try_reserve(1).map_err(|_| SafetensorsError::Resource)?;
    v.push(item);
    Ok(())
}

fn extend(v: &mut Vec<u8>, bytes: &[u8]) -> Result<()> {
    v.try_reserve(bytes.len())
        .map_err(|_| SafetensorsError::Resource)?;
    v.extend_from_slice(bytes);
    Ok(())
}

/// One tensor's entry, checked against its file.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Entry {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    start: usize,
    end: usize,
    shard: usize,
}

/// One tensor, borrowed: its type, shape and bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorView<'s> {
    dtype: Dtype,
    shape: &'s [usize],
    bytes: &'s [u8],
    shard: usize,
}

impl<'s> TensorView<'s> {
    /// Its element type.
    #[must_use]
    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// Its shape.
    #[must_use]
    pub fn shape(&self) -> &'s [usize] {
        self.shape
    }

    /// Its bytes, borrowed from the file.
    #[must_use]
    pub fn bytes(&self) -> &'s [u8] {
        self.bytes
    }

    /// The index of the file that holds it.
    #[must_use]
    pub fn shard(&self) -> usize {
        self.shard
    }

    /// Its elements (the bytes over the element's size, exact by the
    /// checks it was admitted with).
    #[must_use]
    pub fn elements(&self) -> usize {
        self.bytes
            .len()
            .checked_div(self.dtype.bytes())
            .unwrap_or(0)
    }

    /// Its values as binary32: `F32` as stored, `BF16` widened exactly,
    /// each checked finite.
    ///
    /// # Errors
    ///
    /// `WrongDtype` for `I8`, `Nonfinite` naming the first NaN or infinite
    /// element, `Resource` if the values cannot be allocated.
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        if self.dtype == Dtype::I8 {
            return Err(SafetensorsError::WrongDtype);
        }
        let mut out = Vec::new();
        out.try_reserve_exact(self.elements())
            .map_err(|_| SafetensorsError::Resource)?;
        match self.dtype {
            Dtype::F32 => {
                for c in self.bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(*c));
                }
            }
            Dtype::Bf16 => {
                for c in self.bytes.as_chunks::<2>().0 {
                    out.push(Bf16::from_bits(u16::from_le_bytes(*c)).to_f32());
                }
            }
            Dtype::I8 => return Err(SafetensorsError::WrongDtype),
        }
        if let Some(index) = out.iter().position(|v| !v.is_finite()) {
            return Err(SafetensorsError::Nonfinite { index });
        }
        Ok(out)
    }

    /// Its values as `i8`, copied.
    ///
    /// # Errors
    ///
    /// `WrongDtype` unless it is `I8`; `Resource` if the values cannot be
    /// allocated.
    pub fn to_i8(&self) -> Result<Vec<i8>> {
        if self.dtype != Dtype::I8 {
            return Err(SafetensorsError::WrongDtype);
        }
        let mut out = Vec::new();
        out.try_reserve_exact(self.bytes.len())
            .map_err(|_| SafetensorsError::Resource)?;
        out.extend(self.bytes.iter().map(|b| i8::from_le_bytes([*b])));
        Ok(out)
    }
}

/// The JSON parser: a cursor over the header's bytes, already known to be
/// UTF-8.
struct Parser<'h> {
    text: &'h [u8],
    at: usize,
}

fn is_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

fn hex(b: u8) -> Option<u16> {
    char::from(b)
        .to_digit(16)
        .and_then(|d| u16::try_from(d).ok())
}

impl Parser<'_> {
    fn error(&self) -> SafetensorsError {
        SafetensorsError::Json { at: self.at }
    }

    fn peek(&self) -> Option<u8> {
        self.text.get(self.at).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.at = self.at.checked_add(1)?;
        Some(b)
    }

    fn space(&mut self) {
        while self.peek().is_some_and(is_space) {
            self.at = self.at.saturating_add(1);
        }
    }

    fn expect(&mut self, want: u8) -> Result<()> {
        self.space();
        if self.peek() == Some(want) {
            self.at = self.at.saturating_add(1);
            Ok(())
        } else {
            Err(self.error())
        }
    }

    /// After a member or an element: `true` at `close`, `false` at a comma.
    fn next_or_close(&mut self, close: u8) -> Result<bool> {
        self.space();
        match self.bump() {
            Some(b',') => Ok(false),
            Some(b) if b == close => Ok(true),
            _ => Err(self.error()),
        }
    }

    /// Four hexadecimal digits of a `\u` escape.
    fn unit(&mut self) -> Result<u16> {
        let mut v = 0_u16;
        for _ in 0..4 {
            let d = self.bump().and_then(hex).ok_or_else(|| self.error())?;
            v = (v << 4) | d;
        }
        Ok(v)
    }

    /// A string, its escapes read. Its decoded bytes are never more than its
    /// raw ones, so one fallible reservation of the raw length holds it.
    fn string(&mut self) -> Result<String> {
        self.expect(b'"')?;
        let raw = self.raw_string_len()?;
        let mut out: Vec<u8> = Vec::new();
        out.try_reserve_exact(raw)
            .map_err(|_| SafetensorsError::Resource)?;
        loop {
            let at = self.at;
            let b = self.bump().ok_or_else(|| self.error())?;
            match b {
                b'"' => break,
                b'\\' => {
                    let e = self.bump().ok_or_else(|| self.error())?;
                    let c = match e {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => self.escaped_char()?,
                        _ => return Err(SafetensorsError::Json { at }),
                    };
                    let mut buf = [0_u8; 4];
                    let s = c.encode_utf8(&mut buf);
                    extend(&mut out, s.as_bytes())?;
                }
                0..=0x1f => return Err(SafetensorsError::ControlCharacter { at }),
                _ => push(&mut out, b)?,
            }
        }
        String::from_utf8(out).map_err(|_| SafetensorsError::HeaderUtf8)
    }

    /// The raw bytes from here to the string's closing quote, its escapes
    /// skipped unread.
    fn raw_string_len(&self) -> Result<usize> {
        let mut i = self.at;
        loop {
            match self.text.get(i) {
                None => return Err(SafetensorsError::Json { at: i }),
                Some(b'"') => return i.checked_sub(self.at).ok_or_else(|| self.error()),
                Some(b'\\') => i = i.checked_add(2).ok_or_else(|| self.error())?,
                Some(_) => i = i.checked_add(1).ok_or_else(|| self.error())?,
            }
        }
    }

    /// The character of a `\u` escape, a surrogate pair read whole; a lone
    /// surrogate is refused.
    fn escaped_char(&mut self) -> Result<char> {
        let at = self.at;
        let high = self.unit()?;
        let c = if (0xd800..0xdc00).contains(&high) {
            if self.bump() != Some(b'\\') || self.bump() != Some(b'u') {
                return Err(SafetensorsError::Json { at });
            }
            let mut pair = char::decode_utf16([high, self.unit()?]);
            match (pair.next(), pair.next()) {
                (Some(Ok(c)), None) => Some(c),
                _ => None,
            }
        } else {
            char::decode_utf16([high])
                .next()
                .and_then(core::result::Result::ok)
        };
        c.ok_or(SafetensorsError::Json { at })
    }

    /// A nonnegative integer: digits only, no sign, fraction, exponent or
    /// leading zero.
    fn integer(&mut self) -> Result<usize> {
        self.space();
        let first = self.peek().ok_or_else(|| self.error())?;
        if !first.is_ascii_digit() {
            return Err(SafetensorsError::Number);
        }
        let mut v: u64 = 0;
        let mut digits = 0_usize;
        while let Some(d) = self.peek().filter(u8::is_ascii_digit) {
            v = v
                .checked_mul(10)
                .and_then(|v| v.checked_add(u64::from(char::from(d).to_digit(10)?)))
                .ok_or(SafetensorsError::Number)?;
            digits = digits.saturating_add(1);
            self.at = self.at.saturating_add(1);
        }
        if first == b'0' && digits > 1 {
            return Err(SafetensorsError::Number);
        }
        if matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
            return Err(SafetensorsError::Number);
        }
        usize::try_from(v).map_err(|_| SafetensorsError::Number)
    }

    /// An array of nonnegative integers, at most `limit` of them.
    fn integers(&mut self, depth: usize, limit: usize) -> Result<Vec<usize>> {
        if depth > SAFETENSORS_JSON_DEPTH_MAX {
            return Err(SafetensorsError::Depth);
        }
        self.expect(b'[')?;
        let mut out = Vec::new();
        self.space();
        if self.peek() == Some(b']') {
            self.at = self.at.saturating_add(1);
            return Ok(out);
        }
        loop {
            let v = self.integer()?;
            if out.len() >= limit {
                return Err(SafetensorsError::Rank);
            }
            push(&mut out, v)?;
            if self.next_or_close(b']')? {
                return Ok(out);
            }
        }
    }

    /// The metadata: an object of string values, its keys unique, read for
    /// its syntax and otherwise ignored. A value that is not a string
    /// (a number, `true`, `false`, `null`, an array or an object) is
    /// refused as `Layout`, as the reference's `Map<String, String>` would.
    fn metadata(&mut self, depth: usize) -> Result<()> {
        if depth > SAFETENSORS_JSON_DEPTH_MAX {
            return Err(SafetensorsError::Depth);
        }
        self.space();
        if self.peek() != Some(b'{') {
            return Err(SafetensorsError::Layout);
        }
        self.expect(b'{')?;
        let mut keys: Vec<String> = Vec::new();
        self.space();
        if self.peek() == Some(b'}') {
            self.at = self.at.saturating_add(1);
            return Ok(());
        }
        loop {
            self.space();
            push(&mut keys, self.string()?)?;
            self.expect(b':')?;
            self.space();
            if self.peek() != Some(b'"') {
                return Err(SafetensorsError::Layout);
            }
            self.string()?;
            if self.next_or_close(b'}')? {
                break;
            }
        }
        unique(&mut keys)
    }

    /// One tensor's entry: exactly `dtype`, `shape` and `data_offsets`.
    fn entry(&mut self, depth: usize) -> Result<(Dtype, Vec<usize>, usize, usize)> {
        if depth > SAFETENSORS_JSON_DEPTH_MAX {
            return Err(SafetensorsError::Depth);
        }
        self.space();
        if self.peek() != Some(b'{') {
            return Err(SafetensorsError::Layout);
        }
        self.expect(b'{')?;
        let mut dtype = None;
        let mut shape = None;
        let mut offsets = None;
        self.space();
        if self.peek() == Some(b'}') {
            return Err(SafetensorsError::Layout);
        }
        loop {
            self.space();
            let key = self.string()?;
            self.expect(b':')?;
            match key.as_str() {
                "dtype" => {
                    if dtype.is_some() {
                        return Err(SafetensorsError::DuplicateKey);
                    }
                    self.space();
                    if self.peek() != Some(b'"') {
                        return Err(SafetensorsError::Layout);
                    }
                    let name = self.string()?;
                    dtype = Some(Dtype::from_name(&name).ok_or(SafetensorsError::Dtype)?);
                }
                "shape" => {
                    if shape.is_some() {
                        return Err(SafetensorsError::DuplicateKey);
                    }
                    shape = Some(self.integers(depth.saturating_add(1), SAFETENSORS_RANK_MAX)?);
                }
                "data_offsets" => {
                    if offsets.is_some() {
                        return Err(SafetensorsError::DuplicateKey);
                    }
                    let pair = self
                        .integers(depth.saturating_add(1), 2)
                        .map_err(|e| match e {
                            SafetensorsError::Rank => SafetensorsError::Layout,
                            other => other,
                        })?;
                    match pair.as_slice() {
                        [start, end] => offsets = Some((*start, *end)),
                        _ => return Err(SafetensorsError::Layout),
                    }
                }
                _ => return Err(SafetensorsError::Layout),
            }
            if self.next_or_close(b'}')? {
                break;
            }
        }
        match (dtype, shape, offsets) {
            (Some(d), Some(s), Some((start, end))) => Ok((d, s, start, end)),
            _ => Err(SafetensorsError::Layout),
        }
    }
}

/// Refuse a repeated key: sort (in place, allocating nothing) and compare
/// neighbours.
fn unique(keys: &mut [String]) -> Result<()> {
    keys.sort_unstable();
    if keys.windows(2).any(|w| matches!(w, [a, b] if a == b)) {
        return Err(SafetensorsError::DuplicateKey);
    }
    Ok(())
}

/// The header's entries, unchecked against the data.
fn parse_header(text: &[u8], shard: usize) -> Result<Vec<Entry>> {
    core::str::from_utf8(text).map_err(|_| SafetensorsError::HeaderUtf8)?;
    let mut p = Parser { text, at: 0 };
    p.space();
    if p.peek() != Some(b'{') {
        return Err(SafetensorsError::Layout);
    }
    p.expect(b'{')?;
    let mut entries: Vec<Entry> = Vec::new();
    let mut metadata = false;
    p.space();
    if p.peek() == Some(b'}') {
        p.at = p.at.saturating_add(1);
    } else {
        loop {
            p.space();
            let name = p.string()?;
            p.expect(b':')?;
            if name == METADATA_KEY {
                if metadata {
                    return Err(SafetensorsError::DuplicateKey);
                }
                metadata = true;
                p.metadata(2)?;
            } else {
                if name.is_empty() || name.len() > SAFETENSORS_NAME_BYTES_MAX {
                    return Err(SafetensorsError::NameLength);
                }
                if entries.len() >= SAFETENSORS_TENSORS_MAX {
                    return Err(SafetensorsError::TooManyTensors);
                }
                let (dtype, shape, start, end) = p.entry(2)?;
                push(
                    &mut entries,
                    Entry {
                        name,
                        dtype,
                        shape,
                        start,
                        end,
                        shard,
                    },
                )?;
            }
            if p.next_or_close(b'}')? {
                break;
            }
        }
    }
    p.space();
    if p.at != text.len() {
        return Err(p.error());
    }
    entries.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    if entries
        .windows(2)
        .any(|w| matches!(w, [a, b] if a.name == b.name))
    {
        return Err(SafetensorsError::DuplicateKey);
    }
    Ok(entries)
}

/// One entry against its file's data: type, shape, bounds and alignment.
fn check_entry(e: &Entry, body: usize) -> Result<()> {
    if e.start > e.end {
        return Err(SafetensorsError::Offsets);
    }
    if e.end > body {
        return Err(SafetensorsError::OutOfBounds);
    }
    let elements = e
        .shape
        .iter()
        .try_fold(1_usize, |n, d| n.checked_mul(*d))
        .ok_or(SafetensorsError::ShapeBytes)?;
    let bytes = elements
        .checked_mul(e.dtype.bytes())
        .ok_or(SafetensorsError::ShapeBytes)?;
    if e.end.checked_sub(e.start) != Some(bytes) {
        return Err(SafetensorsError::ShapeBytes);
    }
    if !e.start.is_multiple_of(e.dtype.bytes()) {
        return Err(SafetensorsError::Misaligned);
    }
    Ok(())
}

/// The spans, sorted by `(start, end)`, cover `0..data` exactly once.
fn check_spans(entries: &[Entry], body: usize) -> Result<()> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    spans
        .try_reserve_exact(entries.len())
        .map_err(|_| SafetensorsError::Resource)?;
    spans.extend(entries.iter().map(|e| (e.start, e.end)));
    spans.sort_unstable();
    let mut covered = 0_usize;
    for (start, end) in spans {
        if start < covered {
            return Err(SafetensorsError::Overlap);
        }
        if start > covered {
            return Err(SafetensorsError::Gap);
        }
        covered = end;
    }
    if covered != body {
        return Err(SafetensorsError::TrailingBytes);
    }
    Ok(())
}

/// One file's data and its checked entries.
fn parse_file(file: &[u8], shard: usize) -> Result<(&[u8], Vec<Entry>)> {
    let (length, rest) = file
        .split_first_chunk::<LENGTH_BYTES>()
        .ok_or(SafetensorsError::Truncated)?;
    let declared = u64::from_le_bytes(*length);
    let header = usize::try_from(declared).map_err(|_| SafetensorsError::HeaderLength)?;
    if header == 0 || header > SAFETENSORS_HEADER_BYTES_MAX {
        return Err(SafetensorsError::HeaderLength);
    }
    let (text, body) = rest
        .split_at_checked(header)
        .ok_or(SafetensorsError::Truncated)?;
    let entries = parse_header(text, shard)?;
    for e in &entries {
        check_entry(e, body.len())?;
    }
    check_spans(&entries, body.len())?;
    Ok((body, entries))
}

/// A checkpoint: one to `SAFETENSORS_SHARDS_MAX` files, every tensor named
/// once across them all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardSet<'a> {
    bodies: Vec<&'a [u8]>,
    entries: Vec<Entry>,
}

impl<'a> ShardSet<'a> {
    /// A checkpoint of one file.
    ///
    /// # Errors
    ///
    /// As [`ShardSet::parse`].
    pub fn single(file: &'a [u8]) -> Result<ShardSet<'a>> {
        ShardSet::parse(&[file])
    }

    /// A checkpoint of the files given, in their order (a tensor's file
    /// index is its position here).
    ///
    /// # Errors
    ///
    /// `ShardCount` for no file or too many; any refusal of a file, by
    /// name; `TooManyTensors` past the bound across all files;
    /// `DuplicateTensor` when two files name one tensor.
    pub fn parse(files: &[&'a [u8]]) -> Result<ShardSet<'a>> {
        if files.is_empty() || files.len() > SAFETENSORS_SHARDS_MAX {
            return Err(SafetensorsError::ShardCount);
        }
        let mut bodies = Vec::new();
        bodies
            .try_reserve_exact(files.len())
            .map_err(|_| SafetensorsError::Resource)?;
        let mut entries: Vec<Entry> = Vec::new();
        for (shard, file) in files.iter().enumerate() {
            let (d, mut e) = parse_file(file, shard)?;
            if entries.len().saturating_add(e.len()) > SAFETENSORS_TENSORS_MAX {
                return Err(SafetensorsError::TooManyTensors);
            }
            entries
                .try_reserve(e.len())
                .map_err(|_| SafetensorsError::Resource)?;
            entries.append(&mut e);
            bodies.push(d);
        }
        entries.sort_unstable_by(|a, b| a.name.cmp(&b.name).then(a.shard.cmp(&b.shard)));
        for w in entries.windows(2) {
            if let [a, b] = w
                && a.name == b.name
            {
                return Err(SafetensorsError::DuplicateTensor {
                    first_shard: a.shard.min(b.shard),
                    second_shard: a.shard.max(b.shard),
                });
            }
        }
        Ok(ShardSet { bodies, entries })
    }

    /// The files.
    #[must_use]
    pub fn shards(&self) -> usize {
        self.bodies.len()
    }

    /// The tensors across all files.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no file names a tensor.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The tensor names, ascending.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|e| e.name.as_str())
    }

    /// The tensor of that name, borrowed.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let i = self
            .entries
            .binary_search_by(|e| e.name.as_str().cmp(name))
            .ok()?;
        let e = self.entries.get(i)?;
        let bytes = self.bodies.get(e.shard)?.get(e.start..e.end)?;
        Some(TensorView {
            dtype: e.dtype,
            shape: &e.shape,
            bytes,
            shard: e.shard,
        })
    }

    /// The tensor of that name as binary32 values (see
    /// [`TensorView::to_f32`]).
    ///
    /// # Errors
    ///
    /// `Missing`, or as [`TensorView::to_f32`].
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        self.tensor(name).ok_or(SafetensorsError::Missing)?.to_f32()
    }

    /// The `I8` tensor of that name, copied.
    ///
    /// # Errors
    ///
    /// `Missing`, or as [`TensorView::to_i8`].
    pub fn read_i8(&self, name: &str) -> Result<Vec<i8>> {
        self.tensor(name).ok_or(SafetensorsError::Missing)?.to_i8()
    }
}

// ---------------------------------------------------------------------------
// Single-pass streaming safetensors reader (zero duplicate shard buffer).
// ---------------------------------------------------------------------------

/// Streaming chunk size for sequential safetensors reads (64 KiB, divisible by
/// every element width: 4, 2, and 1 bytes).
const STREAM_CHUNK_BYTES: usize = 64 * 1024;

/// Error returned by a [`ShardSource`] when an underlying read fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardReadError;

/// A sequential byte source with a declared length, for single-pass streaming
/// safetensors admission without buffering whole weight shards in RAM.
pub trait ShardSource {
    /// Declared total length of the shard in bytes.
    fn len(&self) -> u64;

    /// Whether the declared length is zero.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Read up to `buf.len()` bytes into `buf`, returning `Ok(0)` at EOF or
    /// `Err(ShardReadError)` on I/O failure.
    ///
    /// # Errors
    ///
    /// Returns [`ShardReadError`] on underlying read failure.
    fn read_chunk(&mut self, buf: &mut [u8]) -> core::result::Result<usize, ShardReadError>;
}

impl ShardSource for &[u8] {
    fn len(&self) -> u64 {
        u64::try_from(<[u8]>::len(self)).unwrap_or(u64::MAX)
    }

    fn read_chunk(&mut self, buf: &mut [u8]) -> core::result::Result<usize, ShardReadError> {
        let take = <[u8]>::len(self).min(buf.len());
        let (head, rest) = self.split_at(take);
        if let Some(slot) = buf.get_mut(..take) {
            slot.copy_from_slice(head);
        }
        *self = rest;
        Ok(take)
    }
}

/// Decoded payload of a single streamed tensor, held directly in its final
/// element representation so the model loader moves it with zero duplicate copy.
#[derive(Clone, Debug, PartialEq)]
pub enum OwnedTensorData {
    /// Binary32 elements (`F32` or widened `BF16`), already verified finite.
    F32(Vec<f32>),
    /// Two's-complement 8-bit integer elements (`I8`).
    I8(Vec<i8>),
}

#[derive(Clone, Debug, PartialEq)]
struct OwnedEntry {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    shard: usize,
    data: Option<OwnedTensorData>,
}

/// Read exactly `buf.len()` bytes from `source`, handling short reads.
fn read_exact_source<S: ShardSource>(source: &mut S, mut buf: &mut [u8]) -> Result<()> {
    while !buf.is_empty() {
        let n = source
            .read_chunk(buf)
            .map_err(|ShardReadError| SafetensorsError::Truncated)?;
        if n == 0 || n > buf.len() {
            return Err(SafetensorsError::Truncated);
        }
        let (_, rest) = buf.split_at_mut(n);
        buf = rest;
    }
    Ok(())
}

/// Stream one `F32`, `BF16`, or `I8` tensor payload of `byte_len` bytes using
/// the reusable `scratch` buffer (whose length must be a non-zero multiple of 4).
fn stream_tensor_data<S: ShardSource>(
    source: &mut S,
    dtype: Dtype,
    byte_len: usize,
    scratch: &mut [u8],
) -> Result<OwnedTensorData> {
    let elem_bytes = dtype.bytes();
    let elements = byte_len.checked_div(elem_bytes).unwrap_or(0);
    match dtype {
        Dtype::F32 => {
            let mut out = Vec::new();
            out.try_reserve_exact(elements)
                .map_err(|_| SafetensorsError::Resource)?;
            let mut rem = byte_len;
            while rem > 0 {
                let take = rem.min(scratch.len());
                let buf = scratch.get_mut(..take).ok_or(SafetensorsError::Resource)?;
                read_exact_source(source, buf)?;
                for chunk in buf.as_chunks::<4>().0 {
                    let v = f32::from_le_bytes(*chunk);
                    if !v.is_finite() {
                        return Err(SafetensorsError::Nonfinite { index: out.len() });
                    }
                    out.push(v);
                }
                rem = rem.saturating_sub(take);
            }
            Ok(OwnedTensorData::F32(out))
        }
        Dtype::Bf16 => {
            let mut out = Vec::new();
            out.try_reserve_exact(elements)
                .map_err(|_| SafetensorsError::Resource)?;
            let mut rem = byte_len;
            while rem > 0 {
                let take = rem.min(scratch.len());
                let buf = scratch.get_mut(..take).ok_or(SafetensorsError::Resource)?;
                read_exact_source(source, buf)?;
                for chunk in buf.as_chunks::<2>().0 {
                    let v = Bf16::from_bits(u16::from_le_bytes(*chunk)).to_f32();
                    if !v.is_finite() {
                        return Err(SafetensorsError::Nonfinite { index: out.len() });
                    }
                    out.push(v);
                }
                rem = rem.saturating_sub(take);
            }
            Ok(OwnedTensorData::F32(out))
        }
        Dtype::I8 => {
            let mut out = Vec::new();
            out.try_reserve_exact(elements)
                .map_err(|_| SafetensorsError::Resource)?;
            let mut rem = byte_len;
            while rem > 0 {
                let take = rem.min(scratch.len());
                let buf = scratch.get_mut(..take).ok_or(SafetensorsError::Resource)?;
                read_exact_source(source, buf)?;
                out.extend(buf.iter().map(|b| i8::from_le_bytes([*b])));
                rem = rem.saturating_sub(take);
            }
            Ok(OwnedTensorData::I8(out))
        }
    }
}

/// A streamed, owned checkpoint whose tensors are decoded once in sequential
/// file order and moved out by the model loader (`take_f32` / `take_i8`)
/// without holding a duplicate raw shard buffer in RAM.
#[derive(Clone, Debug, PartialEq)]
pub struct OwnedShardSet {
    shards: usize,
    entries: Vec<OwnedEntry>,
}

impl OwnedShardSet {
    /// Parse and stream one to `SAFETENSORS_SHARDS_MAX` sequential sources in
    /// a single pass, enforcing every invariant of [`ShardSet::parse`] plus
    /// exact EOF (`TrailingBytes` if a source yields bytes past `len()`).
    ///
    /// # Errors
    ///
    /// As [`ShardSet::parse`], plus `Nonfinite { index }` for any NaN or
    /// infinite `F32`/`BF16` element read while streaming.
    pub fn parse_streaming<S: ShardSource>(sources: &mut [S]) -> Result<OwnedShardSet> {
        if sources.is_empty() || sources.len() > SAFETENSORS_SHARDS_MAX {
            return Err(SafetensorsError::ShardCount);
        }
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(STREAM_CHUNK_BYTES)
            .map_err(|_| SafetensorsError::Resource)?;
        scratch.resize(STREAM_CHUNK_BYTES, 0);

        let mut all_entries: Vec<OwnedEntry> = Vec::new();
        for (shard, source) in sources.iter_mut().enumerate() {
            let total_len =
                usize::try_from(source.len()).map_err(|_| SafetensorsError::OutOfBounds)?;
            let mut len_buf = [0_u8; LENGTH_BYTES];
            read_exact_source(source, &mut len_buf)?;
            let declared = u64::from_le_bytes(len_buf);
            let header_len =
                usize::try_from(declared).map_err(|_| SafetensorsError::HeaderLength)?;
            if header_len == 0 || header_len > SAFETENSORS_HEADER_BYTES_MAX {
                return Err(SafetensorsError::HeaderLength);
            }
            let body_len = total_len
                .checked_sub(LENGTH_BYTES)
                .and_then(|rest| rest.checked_sub(header_len))
                .ok_or(SafetensorsError::Truncated)?;

            let mut header_bytes = Vec::new();
            header_bytes
                .try_reserve_exact(header_len)
                .map_err(|_| SafetensorsError::Resource)?;
            header_bytes.resize(header_len, 0);
            read_exact_source(source, &mut header_bytes)?;

            let mut entries = parse_header(&header_bytes, shard)?;
            drop(header_bytes);
            if all_entries.len().saturating_add(entries.len()) > SAFETENSORS_TENSORS_MAX {
                return Err(SafetensorsError::TooManyTensors);
            }
            for e in &entries {
                check_entry(e, body_len)?;
            }
            check_spans(&entries, body_len)?;

            // Stream tensor payloads in ascending file-offset order (`0..body_len`).
            entries.sort_unstable_by_key(|e| (e.start, e.end));
            all_entries
                .try_reserve(entries.len())
                .map_err(|_| SafetensorsError::Resource)?;
            for e in entries {
                let byte_len = e
                    .end
                    .checked_sub(e.start)
                    .ok_or(SafetensorsError::Offsets)?;
                let data = stream_tensor_data(source, e.dtype, byte_len, &mut scratch)?;
                all_entries.push(OwnedEntry {
                    name: e.name,
                    dtype: e.dtype,
                    shape: e.shape,
                    shard: e.shard,
                    data: Some(data),
                });
            }
            // Refuse any unexpected bytes beyond the declared length.
            let mut probe = [0_u8; 1];
            match source.read_chunk(&mut probe) {
                Ok(0) => {}
                Ok(_) => return Err(SafetensorsError::TrailingBytes),
                Err(ShardReadError) => return Err(SafetensorsError::Truncated),
            }
        }
        all_entries.sort_unstable_by(|a, b| a.name.cmp(&b.name).then(a.shard.cmp(&b.shard)));
        for w in all_entries.windows(2) {
            if let [a, b] = w
                && a.name == b.name
            {
                return Err(SafetensorsError::DuplicateTensor {
                    first_shard: a.shard.min(b.shard),
                    second_shard: a.shard.max(b.shard),
                });
            }
        }
        Ok(OwnedShardSet {
            shards: sources.len(),
            entries: all_entries,
        })
    }

    /// Number of shard files streamed.
    #[must_use]
    pub fn shards(&self) -> usize {
        self.shards
    }

    /// Total tensors declared across all shards.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no shard declares any tensor.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Tensor names in ascending order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|e| e.name.as_str())
    }

    fn index(&self, name: &str) -> Option<usize> {
        self.entries
            .binary_search_by(|e| e.name.as_str().cmp(name))
            .ok()
    }

    /// Tensor dtype, shape, and remaining payload (if not yet taken).
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<(Dtype, &[usize], Option<&OwnedTensorData>)> {
        let idx = self.index(name)?;
        let e = self.entries.get(idx)?;
        Some((e.dtype, e.shape.as_slice(), e.data.as_ref()))
    }

    /// Move out a binary32 tensor (`F32` or `BF16`) without copying.
    ///
    /// # Errors
    ///
    /// `Missing` if absent or already consumed; `WrongDtype` for `I8`.
    pub fn take_f32(&mut self, name: &str) -> Result<Vec<f32>> {
        let idx = self.index(name).ok_or(SafetensorsError::Missing)?;
        let e = self.entries.get_mut(idx).ok_or(SafetensorsError::Missing)?;
        if e.dtype == Dtype::I8 {
            return Err(SafetensorsError::WrongDtype);
        }
        match e.data.take() {
            Some(OwnedTensorData::F32(v)) => Ok(v),
            Some(OwnedTensorData::I8(_)) => Err(SafetensorsError::WrongDtype),
            None => Err(SafetensorsError::Missing),
        }
    }

    /// Move out an `I8` tensor without copying.
    ///
    /// # Errors
    ///
    /// `Missing` if absent or already consumed; `WrongDtype` unless `I8`.
    pub fn take_i8(&mut self, name: &str) -> Result<Vec<i8>> {
        let idx = self.index(name).ok_or(SafetensorsError::Missing)?;
        let e = self.entries.get_mut(idx).ok_or(SafetensorsError::Missing)?;
        if e.dtype != Dtype::I8 {
            return Err(SafetensorsError::WrongDtype);
        }
        match e.data.take() {
            Some(OwnedTensorData::I8(v)) => Ok(v),
            Some(OwnedTensorData::F32(_)) => Err(SafetensorsError::WrongDtype),
            None => Err(SafetensorsError::Missing),
        }
    }

    /// Number of tensors whose payload has not yet been taken.
    #[must_use]
    pub fn remaining_unread(&self) -> usize {
        self.entries.iter().filter(|e| e.data.is_some()).count()
    }
}

/// One tensor to write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorSpec<'t> {
    /// Its name.
    pub name: &'t str,
    /// Its element type.
    pub dtype: Dtype,
    /// Its shape.
    pub shape: &'t [usize],
    /// Its bytes, little-endian.
    pub bytes: &'t [u8],
}

fn write_decimal(out: &mut Vec<u8>, mut v: usize) -> Result<()> {
    let mut digits = [0_u8; 20];
    let mut n = 0_usize;
    loop {
        let d = u8::try_from(v.checked_rem(10).unwrap_or(0)).unwrap_or(0);
        let slot = digits.get_mut(n).ok_or(SafetensorsError::Number)?;
        *slot = b'0'.saturating_add(d);
        n = n.saturating_add(1);
        v = v.checked_div(10).unwrap_or(0);
        if v == 0 {
            break;
        }
    }
    let used = digits.get(..n).ok_or(SafetensorsError::Number)?;
    for d in used.iter().rev() {
        push(out, *d)?;
    }
    Ok(())
}

fn write_string(out: &mut Vec<u8>, s: &str) -> Result<()> {
    push(out, b'"')?;
    for b in s.bytes() {
        match b {
            b'"' | b'\\' => extend(out, &[b'\\', b])?,
            0..=0x1f => {
                let digits = b"0123456789abcdef";
                let hi = digits.get(usize::from(b >> 4)).copied().unwrap_or(b'0');
                let lo = digits.get(usize::from(b & 0xf)).copied().unwrap_or(b'0');
                extend(out, &[b'\\', b'u', b'0', b'0', hi, lo])?;
            }
            _ => push(out, b)?,
        }
    }
    push(out, b'"')
}

/// A checkpoint file of these tensors, deterministically: the header names
/// them in the order given, their spans follow one another from zero in
/// that order, and the header is padded with spaces so the data starts at a
/// multiple of eight. The file is read back before it is returned, so it
/// never holds what [`ShardSet::single`] refuses.
///
/// # Errors
///
/// `Layout` for a tensor named `__metadata__` (the metadata's key, never a
/// tensor's), `NameLength` for an empty name or one past
/// `SAFETENSORS_NAME_BYTES_MAX` bytes, both before anything is written;
/// `ShapeBytes` if a tensor's bytes are not its shape's; any refusal the
/// reader makes of the result; `Resource` on allocation failure.
pub fn encode_safetensors(tensors: &[TensorSpec<'_>]) -> Result<Vec<u8>> {
    let mut header: Vec<u8> = Vec::new();
    push(&mut header, b'{')?;
    let mut offset = 0_usize;
    for (i, t) in tensors.iter().enumerate() {
        if t.name == METADATA_KEY {
            return Err(SafetensorsError::Layout);
        }
        if t.name.is_empty() || t.name.len() > SAFETENSORS_NAME_BYTES_MAX {
            return Err(SafetensorsError::NameLength);
        }
        let elements = t
            .shape
            .iter()
            .try_fold(1_usize, |n, d| n.checked_mul(*d))
            .ok_or(SafetensorsError::ShapeBytes)?;
        if elements.checked_mul(t.dtype.bytes()) != Some(t.bytes.len()) {
            return Err(SafetensorsError::ShapeBytes);
        }
        let end = offset
            .checked_add(t.bytes.len())
            .ok_or(SafetensorsError::ShapeBytes)?;
        if i > 0 {
            push(&mut header, b',')?;
        }
        write_string(&mut header, t.name)?;
        extend(&mut header, b":{\"dtype\":\"")?;
        extend(&mut header, t.dtype.name().as_bytes())?;
        extend(&mut header, b"\",\"shape\":[")?;
        for (j, d) in t.shape.iter().enumerate() {
            if j > 0 {
                push(&mut header, b',')?;
            }
            write_decimal(&mut header, *d)?;
        }
        extend(&mut header, b"],\"data_offsets\":[")?;
        write_decimal(&mut header, offset)?;
        push(&mut header, b',')?;
        write_decimal(&mut header, end)?;
        extend(&mut header, b"]}")?;
        offset = end;
    }
    push(&mut header, b'}')?;
    while !header.len().is_multiple_of(LENGTH_BYTES) {
        push(&mut header, b' ')?;
    }
    let length = u64::try_from(header.len()).map_err(|_| SafetensorsError::HeaderLength)?;
    let total = LENGTH_BYTES
        .checked_add(header.len())
        .and_then(|n| n.checked_add(offset))
        .ok_or(SafetensorsError::ShapeBytes)?;
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| SafetensorsError::Resource)?;
    out.extend_from_slice(&length.to_le_bytes());
    out.extend_from_slice(&header);
    for t in tensors {
        out.extend_from_slice(t.bytes);
    }
    ShardSet::single(&out)?;
    Ok(out)
}
