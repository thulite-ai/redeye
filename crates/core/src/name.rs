//! Bounded names: trust ranks, effects, attention marks, readers, argument
//! and annotator names. Printable ASCII without space, never empty, so a
//! name compares and sorts byte for byte and carries no control character
//! into a console card.

use alloc::string::String;
use alloc::vec::Vec;

use crate::bounds::NAME_BYTES_MAX;

use crate::wire::{In, Out, WireError};

/// A bounded name.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Name(String);

impl Name {
    /// `text` as a name no longer than [`NAME_BYTES_MAX`].
    ///
    /// # Errors
    ///
    /// [`WireError::Name`] for an empty name or a byte outside `!`..=`~`;
    /// [`WireError::Bound`] past the bound.
    pub fn new(text: &str) -> Result<Name, WireError> {
        Name::bounded(text, NAME_BYTES_MAX)
    }

    /// `text` as a name no longer than `max`.
    ///
    /// # Errors
    ///
    /// As [`Name::new`].
    pub fn bounded(text: &str, max: usize) -> Result<Name, WireError> {
        if text.len() > max {
            return Err(WireError::Bound);
        }
        if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_graphic()) {
            return Err(WireError::Name);
        }
        Ok(Name(String::from(text)))
    }

    /// The name.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Write this name.
    pub fn encode(&self, out: &mut Out) {
        out.bytes(self.0.as_bytes());
    }

    /// Read a name no longer than `max`.
    ///
    /// # Errors
    ///
    /// As [`Name::bounded`], and [`WireError::Torn`].
    pub fn decode(input: &mut In<'_>, max: usize) -> Result<Name, WireError> {
        let bytes = input.bytes(max)?;
        let text = core::str::from_utf8(bytes).map_err(|_| WireError::Name)?;
        Name::bounded(text, max)
    }
}

impl core::fmt::Display for Name {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.0)
    }
}

/// A sorted, deduplicated set of names no larger than `max`.
///
/// # Errors
///
/// [`WireError::Bound`] past `max`.
pub fn name_set(mut names: Vec<Name>, max: usize) -> Result<Vec<Name>, WireError> {
    names.sort_unstable();
    names.dedup();
    if names.len() > max {
        return Err(WireError::Bound);
    }
    Ok(names)
}

/// Write a list of names behind its count.
pub fn encode_names(names: &[Name], out: &mut Out) {
    out.count(names.len());
    for name in names {
        name.encode(out);
    }
}

/// Read a list of at most `max` names, which must be strictly ascending: a
/// set has one spelling, so its digest has one.
///
/// # Errors
///
/// [`WireError::Bound`] past `max`, [`WireError::Reserved`] out of order or
/// repeated, and whatever [`Name::decode`] refuses.
pub fn decode_names(input: &mut In<'_>, max: usize) -> Result<Vec<Name>, WireError> {
    let count = input.count(max)?;
    let mut names: Vec<Name> = Vec::with_capacity(count);
    for _ in 0..count {
        let name = Name::decode(input, NAME_BYTES_MAX)?;
        if names.last().is_some_and(|last| *last >= name) {
            return Err(WireError::Reserved);
        }
        names.push(name);
    }
    Ok(names)
}
