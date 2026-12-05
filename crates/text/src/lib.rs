//! Redeye's tokenizers: `NATBPE02` ([`EncoderBpe`], the `UltraBERT` GPT-2
//! byte-level encoder table) and `NATSPM01` (the `ModernBERT`
//! `SentencePiece`-style option scorer table), and the pinned Unicode 16.0.0
//! NFKC they read.
//!
//! # Interface (frozen)
//!
//! This crate is the interface the tokenizer port fills. The names and
//! signatures below are fixed: [`Refusal`], [`Work`], [`TokenSpan`],
//! [`PreTokenizerKind`], [`Framing`] and [`EncoderBpe`]. Until the tables are
//! ported, [`EncoderBpe::new`] refuses every table, so nothing downstream can
//! tokenize by accident.
//!
//! The bounded de-obfuscation pre-pass (`decode-v4`, `decode-v5` and the
//! raw-input offset map) lives in `redeye_core::prepass` and is re-exported
//! here as [`prepass`]; the tokenizer port reads it rather than carrying a
//! second copy.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::vec::Vec;

use redeye_core::bounds::tokenizer::STEPS_PER_BYTE;

pub use redeye_core::prepass;

/// Named refusals; no wire numbers have been allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// Header/version or pinned Unicode identity differs.
    TokenizerMismatch,
    /// The byte layout ends early or has trailing bytes.
    TokenizerMalformed,
    /// A table exceeds a named byte/count/piece bound.
    TokenizerTableTooLarge,
    /// Missing/duplicate byte alphabet, invalid vocabulary or merge structure.
    TokenizerVocabularyInvalid,
    /// Duplicate special, invalid UTF-8, ordinary/special id collision.
    TokenizerSpecialInvalid,
    /// Unknown/missing/duplicate rule or unsupported parameter.
    TokenizerRuleUnsupported,
    /// Whole input exceeds 256 KiB; nothing was encoded.
    AnnotationInputTooLarge,
    /// Unassigned/non-scalar code point in the pinned Unicode version.
    UnicodeCodepointUncovered(u32),
    /// Decode was asked for an unknown id.
    TokenUnknown(u32),
    /// Decoded raw bytes exceed their independent output limit.
    DecodeOutputTooLarge,
    /// Allocator refused a bounded reservation.
    ResourcePlanExceeded,
}

/// Counted primitives: class membership probes, rule scans, literal byte
/// comparisons, rank comparisons, heap comparisons and node visits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    /// Total primitive steps, independent of wall time.
    pub steps: u64,
}

impl Work {
    /// Conservative bound for admitted input bytes, including all table sizes.
    ///
    /// ```
    /// assert_eq!(redeye_text::Work::bound(0), 1);
    /// assert_eq!(redeye_text::Work::bound(1), 8193);
    /// ```
    #[must_use]
    pub const fn bound(bytes: usize) -> u64 {
        (bytes as u64)
            .saturating_mul(STEPS_PER_BYTE)
            .saturating_add(1)
    }
}

/// Raw UTF-8 byte partition for one encoded token, including special literals.
/// A span may split a scalar; these are not character or HF offset mappings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenSpan {
    /// Table token id.
    pub id: u32,
    /// Inclusive raw byte offset.
    pub start: usize,
    /// Exclusive raw byte offset.
    pub end: usize,
}

/// The pre-tokenizer a table binds; its byte is in the header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokenizerKind {
    /// GPT-2 `ByteLevel(use_regex=True)`: six ordered alternatives, no
    /// normalizer and no added prefix space. Header byte 1.
    Gpt2ByteLevel,
}

/// Optional framing ids a caller places around ordinary ids (none is ever
/// emitted by encoding). Each present id must be one of the table's specials.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Framing {
    /// Sequence-start (classification) id.
    pub cls: Option<u32>,
    /// Separator id.
    pub sep: Option<u32>,
    /// Padding id; may equal `cls`.
    pub pad: Option<u32>,
}

/// An admitted `NATBPE02` table, borrowing the exact digest input.
#[derive(Debug)]
pub struct EncoderBpe<'a> {
    bytes: &'a [u8],
}

impl<'a> EncoderBpe<'a> {
    /// Admit a canonical `NATBPE02` table.
    ///
    /// # Errors
    ///
    /// Until the table reader is ported, [`Refusal::TokenizerMismatch`] for
    /// every input: no table is admitted unread.
    ///
    /// ```
    /// assert_eq!(
    ///     redeye_text::EncoderBpe::new(b"NATBPE02").unwrap_err(),
    ///     redeye_text::Refusal::TokenizerMismatch
    /// );
    /// ```
    pub fn new(bytes: &'a [u8]) -> Result<Self, Refusal> {
        let _ = bytes;
        Err(Refusal::TokenizerMismatch)
    }

    /// The table's bytes, exactly as admitted.
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Encode ordinary text: special literals in it are never matched.
    ///
    /// # Errors
    ///
    /// [`Refusal::AnnotationInputTooLarge`] past 256 KiB, and the table's
    /// own refusals.
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>, Refusal> {
        let _ = text;
        Err(Refusal::TokenizerMismatch)
    }

    /// [`Self::encode_ordinary`] after the table-free boundary pre-pass.
    ///
    /// # Errors
    ///
    /// As [`Self::encode_ordinary`].
    pub fn encode_ordinary_sanitized(&self, text: &str) -> Result<Vec<u32>, Refusal> {
        let _ = text;
        Err(Refusal::TokenizerMismatch)
    }

    /// [`Self::encode_ordinary`] with the primitive steps it took.
    ///
    /// # Errors
    ///
    /// As [`Self::encode_ordinary`].
    pub fn encode_ordinary_counted(&self, text: &str) -> Result<(Vec<u32>, Work), Refusal> {
        let _ = text;
        Err(Refusal::TokenizerMismatch)
    }
}
