//! Redeye's tokenizers: `NATBPE02` ([`EncoderBpe`], the `UltraBERT` GPT-2
//! byte-level encoder table) and `NATSPM01` ([`SpmBpe`], the `ModernBERT`
//! `SentencePiece`-style option scorer table), plus the pinned Unicode 16.0.0
//! NFKC normalization they read.
//!
//! The bounded de-obfuscation pre-pass (`decode-v4`, `decode-v5` and the
//! raw-input offset map) lives in `redeye_core::prepass` and is re-exported
//! here as [`prepass`].
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod bpe;
mod encoder_bpe;
mod nfkc;
mod nfkc_data;
mod pretoken;
mod spm_bpe;
mod unicode_data;

pub use encoder_bpe::{
    EncoderBpe, Framing, PreTokenizerKind, canonical_encoder_bpe_bytes,
    encoder_bpe_table_allocation_bound,
};
pub use nfkc::{nfkc, nfkc_tables_digest, normalize_spm};
pub use pretoken::{byte_to_unicode, unicode_to_byte};
pub use redeye_core::prepass;
pub use redeye_core::prepass::{
    Decoded, FOOTER_BYTES_MAX, MAX_DECODED_BYTES, MAX_DECODED_TOKENS, Settling, decode_boundary,
    decode_boundary_v5, decode_boundary_v6, is_decodable, sanitize_boundary,
};
pub use spm_bpe::{
    SpmBpe, SpmPiece, SpmTable, canonical_spm_bpe_bytes, spm_bpe_table_allocation_bound,
};

use redeye_core::bounds::tokenizer::STEPS_PER_BYTE;

/// One ranked merge rule in an admitted BPE table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Merge {
    /// Existing left token.
    pub left: u32,
    /// Existing right token.
    pub right: u32,
    /// Result token, byte-for-byte their concatenation.
    pub result: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ranked {
    pub(crate) pair: (u32, u32),
    pub(crate) result: u32,
    pub(crate) rank: u32,
}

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

pub(crate) const fn map_prepass_refusal(r: prepass::Refusal) -> Refusal {
    match r {
        prepass::Refusal::InputTooLarge => Refusal::AnnotationInputTooLarge,
        prepass::Refusal::ResourcePlanExceeded => Refusal::ResourcePlanExceeded,
    }
}

/// Counted primitives: class membership probes, rule scans, literal byte
/// comparisons, rank comparisons, heap comparisons and node visits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    /// Total primitive steps, independent of wall time.
    pub steps: u64,
}

impl Work {
    pub(crate) const fn tick(&mut self) {
        self.steps = self.steps.saturating_add(1);
    }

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

/// Raw UTF-8 byte span for one ordinary encoded token produced by a byte-level
/// BPE table (special tokens are never emitted from ordinary text; bytes not
/// covered by a sparse table's base map are omitted). A span may split a
/// multi-byte UTF-8 scalar; compose with `Prepassed::raw_span` to widen spans
/// to valid scalar boundaries in the original raw text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenSpan {
    /// Table token id.
    pub id: u32,
    /// Inclusive raw byte offset.
    pub start: usize,
    /// Exclusive raw byte offset.
    pub end: usize,
}
