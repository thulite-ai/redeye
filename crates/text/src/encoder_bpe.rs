//! `NATBPE02`: a GPT-2 byte-level BPE table for encoder models.
//! See README.md for the byte layout. Untrusted text is encoded only through
//! [`EncoderBpe::encode_ordinary`]: no special literal is ever recognized, and
//! admission proves no ordinary id (base byte or merge result) is a special id.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    reason = "bounded counts and checked reader slices establish every index/offset; u32 counts fit the 3 MiB table"
)]
use crate::{
    FOOTER_BYTES_MAX, Merge, Ranked, Refusal, TokenSpan, Work, bpe, map_prepass_refusal, pretoken,
    unicode_data,
};
use alloc::borrow::Cow;
use alloc::vec::Vec;
use redeye_core::bounds::tokenizer::{
    ARTIFACT_BYTES, INPUT_BYTES, SPECIALS, TABLE_RESERVATION_BYTES, TOKENIZER_TABLE_MERGES,
    VOCABULARY,
};
use redeye_core::hash::sha256;

/// The eight bytes that open a table: a format magic, named so the
/// format-constant scan reads it
/// `format specification` beside `NATBPE01`'s:
///
const MAGIC: &[u8; 8] = b"NATBPE02";
/// An absent base byte or framing id.
const ABSENT: u32 = u32::MAX;
/// Tag, Unicode digest, kind, three reserved bytes, six u32 counts and ids.
const HEADER_BYTES: usize = 8 + 32 + 1 + 3 + 6 * 4;
/// One base-byte id slot per raw byte value.
const BASE_SLOTS: usize = 256;
/// The largest admitted table: 64 specials and 262,144 merges (with at most
/// 192 present bases, so the vocabulary fits), 3,147,076 bytes.
const MAX_TABLE_BYTES: usize =
    HEADER_BYTES + 4 * BASE_SLOTS + 4 * SPECIALS + 12 * TOKENIZER_TABLE_MERGES as usize;
const _: () = assert!(MAX_TABLE_BYTES <= ARTIFACT_BYTES);
const _: () = assert!(encoder_bpe_table_allocation_bound() <= TABLE_RESERVATION_BYTES);

/// The exact canonical length for these counts; `None` only on overflow.
const fn layout_bytes(specials: usize, merges: usize) -> Option<usize> {
    let (Some(specials), Some(merges)) = (specials.checked_mul(4), merges.checked_mul(12)) else {
        return None;
    };
    match (HEADER_BYTES + 4 * BASE_SLOTS).checked_add(specials) {
        Some(fixed) => fixed.checked_add(merges),
        None => None,
    }
}

/// Maximum requested table heap payload of an admitted `NATBPE02` table: the
/// caller-owned borrowed table at its largest admitted length (a slice of any
/// other length than its counts give is refused before anything is reserved),
/// the special ids, the ranked pairs and the temporary known-id flags. The 256
/// base ids live in the table object itself. Allocator metadata and alignment
/// are not counted.
#[must_use]
pub const fn encoder_bpe_table_allocation_bound() -> usize {
    MAX_TABLE_BYTES
        + SPECIALS * size_of::<u32>()
        + TOKENIZER_TABLE_MERGES as usize * size_of::<Ranked>()
        + VOCABULARY * size_of::<bool>()
}

/// The pre-tokenizer a table binds; its byte is in the header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokenizerKind {
    /// GPT-2 `ByteLevel(use_regex=True)`: six ordered alternatives, no
    /// normalizer and no added prefix space. Header byte 1.
    Gpt2ByteLevel,
}
impl PreTokenizerKind {
    const fn byte(self) -> u8 {
        match self {
            Self::Gpt2ByteLevel => 1,
        }
    }
    const fn from_byte(byte: u8) -> Result<Self, Refusal> {
        match byte {
            1 => Ok(Self::Gpt2ByteLevel),
            _ => Err(Refusal::TokenizerRuleUnsupported),
        }
    }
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

/// An admitted `NATBPE02` table, borrowing the exact digest input
/// ([`EncoderBpe::new`]) or owning it ([`EncoderBpe::new_owned`]).
#[derive(Debug)]
pub struct EncoderBpe<'a> {
    bytes: Cow<'a, [u8]>,
    kind: PreTokenizerKind,
    vocab_size: u32,
    base: [u32; BASE_SLOTS],
    specials: Vec<u32>,
    lookup: Vec<Ranked>,
    digest: [u8; 32],
    cls: u32,
    sep: u32,
    pad: u32,
}
impl<'a> EncoderBpe<'a> {
    /// Validate the whole layout before using any id. The slice must be exactly
    /// the length its bounded counts give, checked before anything is reserved.
    /// # Errors
    /// Named table refusals; no count is truncated or silently ignored.
    pub fn new(bytes: &'a [u8]) -> Result<Self, Refusal> {
        Self::admit_table(Cow::Borrowed(bytes))
    }

    /// [`EncoderBpe::new`] over owned bytes: the same admission, and a table
    /// that lives as long as its owner, so a caller admits it once and
    /// encodes with it any number of times without parsing it again.
    /// # Errors
    /// As [`EncoderBpe::new`].
    pub fn new_owned(bytes: Vec<u8>) -> Result<EncoderBpe<'static>, Refusal> {
        EncoderBpe::admit_table(Cow::Owned(bytes))
    }

    #[allow(
        clippy::too_many_lines,
        reason = "single linear format admission keeps layout order visible"
    )]
    fn admit_table(owned: Cow<'a, [u8]>) -> Result<Self, Refusal> {
        let bytes: &[u8] = &owned;
        if bytes.len() > ARTIFACT_BYTES {
            return Err(Refusal::TokenizerTableTooLarge);
        }
        let mut r = Reader { bytes, at: 0 };
        if r.take(8)? != MAGIC {
            return Err(Refusal::TokenizerMismatch);
        }
        if r.take(32)? != unicode_data::DIGEST {
            return Err(Refusal::TokenizerMismatch);
        }
        let kind = PreTokenizerKind::from_byte(r.take(1)?[0])?;
        if r.take(3)? != [0; 3] {
            return Err(Refusal::TokenizerMalformed);
        }
        let vocab_size = r.u32()?;
        let merge_count = r.u32()?;
        let special_count = r.u32()?;
        let cls = r.u32()?;
        let sep = r.u32()?;
        let pad = r.u32()?;
        if vocab_size as usize > VOCABULARY
            || merge_count > TOKENIZER_TABLE_MERGES
            || special_count as usize > SPECIALS
        {
            return Err(Refusal::TokenizerTableTooLarge);
        }
        // A short forged header never makes admission reserve for its counts.
        let expected = layout_bytes(special_count as usize, merge_count as usize)
            .ok_or(Refusal::TokenizerMalformed)?;
        if bytes.len() != expected {
            return Err(Refusal::TokenizerMalformed);
        }
        if vocab_size == 0 {
            return Err(Refusal::TokenizerVocabularyInvalid);
        }
        let mut known = reserved(vocab_size as usize)?;
        known.resize(vocab_size as usize, false);
        let mut base = [ABSENT; BASE_SLOTS];
        let mut present = 0_usize;
        for slot in &mut base {
            let id = r.u32()?;
            if id == ABSENT {
                continue;
            }
            if id >= vocab_size || known[id as usize] {
                return Err(Refusal::TokenizerVocabularyInvalid);
            }
            known[id as usize] = true;
            *slot = id;
            present += 1;
        }
        if present == 0 {
            return Err(Refusal::TokenizerVocabularyInvalid);
        }
        let mut specials: Vec<u32> = reserved(special_count as usize)?;
        for _ in 0..special_count {
            let id = r.u32()?;
            if id >= vocab_size
                || known[id as usize]
                || specials.last().is_some_and(|&last| id <= last)
            {
                return Err(Refusal::TokenizerSpecialInvalid);
            }
            specials.push(id);
        }
        // A framing id that were ordinary could be produced by plain text.
        if [cls, sep, pad]
            .into_iter()
            .any(|id| id != ABSENT && specials.binary_search(&id).is_err())
        {
            return Err(Refusal::TokenizerSpecialInvalid);
        }
        let mut lookup = reserved(merge_count as usize)?;
        for rank in 0..merge_count {
            let left = r.u32()?;
            let right = r.u32()?;
            let result = r.u32()?;
            if [left, right, result].iter().any(|&id| id >= vocab_size)
                || !known[left as usize]
                || !known[right as usize]
                || known[result as usize]
            {
                return Err(Refusal::TokenizerVocabularyInvalid);
            }
            if specials.binary_search(&result).is_ok() {
                return Err(Refusal::TokenizerSpecialInvalid);
            }
            known[result as usize] = true;
            lookup.push(Ranked {
                pair: (left, right),
                result,
                rank,
            });
        }
        lookup.sort_unstable_by_key(|x| x.pair);
        if lookup.windows(2).any(|p| p[0].pair == p[1].pair) {
            return Err(Refusal::TokenizerVocabularyInvalid);
        }
        if r.at != bytes.len() {
            return Err(Refusal::TokenizerMalformed);
        }
        let digest = sha256(bytes);
        Ok(Self {
            bytes: owned,
            kind,
            vocab_size,
            base,
            specials,
            lookup,
            digest,
            cls,
            sep,
            pad,
        })
    }
    /// Exact canonical bytes admitted.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    /// SHA-256 over `bytes()` itself, without a wrapper or domain prefix.
    #[must_use]
    pub const fn digest(&self) -> [u8; 32] {
        self.digest
    }
    /// The bound pre-tokenizer.
    #[must_use]
    pub const fn pre_tokenizer(&self) -> PreTokenizerKind {
        self.kind
    }
    /// Every id is below this; some ids may be unused by this table.
    #[must_use]
    pub const fn vocab_size(&self) -> u32 {
        self.vocab_size
    }
    /// Number of ranked merges.
    #[must_use]
    pub fn merge_count(&self) -> usize {
        self.lookup.len()
    }
    /// Special ids, strictly ascending.
    #[must_use]
    pub fn special_ids(&self) -> &[u32] {
        &self.specials
    }
    /// Whether `id` is a special id (never produced by encoding).
    #[must_use]
    pub fn is_special(&self, id: u32) -> bool {
        self.specials.binary_search(&id).is_ok()
    }
    /// The base id of one raw byte, or `None` when the table omits it.
    #[must_use]
    pub fn base_byte_id(&self, byte: u8) -> Option<u32> {
        let id = self.base[usize::from(byte)];
        if id == ABSENT { None } else { Some(id) }
    }
    /// Optional sequence-start metadata (never emitted by encoding).
    #[must_use]
    pub const fn cls_id(&self) -> Option<u32> {
        optional(self.cls)
    }
    /// Optional separator metadata (never emitted by encoding).
    #[must_use]
    pub const fn sep_id(&self) -> Option<u32> {
        optional(self.sep)
    }
    /// Optional padding metadata (never emitted by encoding).
    #[must_use]
    pub const fn pad_id(&self) -> Option<u32> {
        optional(self.pad)
    }
    /// Encode untrusted text with special recognition off: a special
    /// spelling such as `<|endoftext|>` is pre-tokenized and merged as
    /// ordinary bytes. Absent base bytes are dropped before merging. No
    /// prefix space, CLS, SEP or padding is added.
    /// # Errors
    /// Oversize whole input, uncovered Unicode, or allocation failure.
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>, Refusal> {
        self.encode_ordinary_counted(text).map(|(ids, _)| ids)
    }
    /// [`Self::encode_ordinary`] of [`redeye_core::prepass::sanitize_boundary`]'s fold of
    /// `text`: invisible tag, mirrored tag and fullwidth ASCII
    /// spellings folded to printable ASCII and invisible, bidirectional and
    /// zero-width characters removed before anything is split or merged, so
    /// a smuggled instruction reaches the encoder as the plain text it
    /// spells. The whole input bound is the raw text's, checked first, and
    /// the fold never lengthens it. Still no special is recognized and none
    /// can be produced. [`Self::encode_ordinary`] is unchanged beside it.
    /// # Errors
    /// `AnnotationInputTooLarge` for raw text past `INPUT_BYTES`, before
    /// anything is reserved; then as [`Self::encode_ordinary`] over the
    /// folded text.
    pub fn encode_ordinary_sanitized(&self, text: &str) -> Result<Vec<u32>, Refusal> {
        if text.len() > INPUT_BYTES {
            return Err(Refusal::AnnotationInputTooLarge);
        }
        let folded = redeye_core::prepass::sanitize_boundary(text);
        self.encode_ordinary(&folded)
    }
    /// [`Self::encode_ordinary`] of [`crate::decode_boundary`]'s text
    ///, carrying whether the
    /// decoder settled: an unsettled text,
    /// still changing after three passes, is encoded as the third pass left
    /// it and says so in the result. The whole input bound is the raw
    /// text's, checked first, before anything is reserved or decoded; the
    /// decoder never lengthens a text. No special is recognized and none can
    /// be produced. [`Self::encode_ordinary_sanitized`] is unchanged beside
    /// it.
    /// # Errors
    /// `AnnotationInputTooLarge` for raw text past `INPUT_BYTES`, before
    /// anything is reserved; `ResourcePlanExceeded` when the decoder's
    /// buffers cannot be reserved; then as [`Self::encode_ordinary`] over
    /// the decoded text.
    pub fn encode_ordinary_decoded(
        &self,
        text: &str,
    ) -> Result<redeye_core::prepass::Decoded<Vec<u32>>, Refusal> {
        if text.len() > INPUT_BYTES {
            return Err(Refusal::AnnotationInputTooLarge);
        }
        let decoded = redeye_core::prepass::decode_boundary(text).map_err(map_prepass_refusal)?;
        Ok(redeye_core::prepass::Decoded {
            value: self.encode_ordinary(&decoded.value)?,
            settling: decoded.settling,
        })
    }
    /// [`Self::encode_ordinary`] of [`crate::decode_boundary_v5`]'s text
    /// (selected by `redeye-model`): [`crate::decode_boundary`]'s text, then the
    /// footer of prose Base64 and hex views, carrying whether the decoder
    /// settled. The whole input bound is the raw text's, checked first,
    /// before anything is reserved or decoded. The decoded text is the raw
    /// text's length at most (the decoder never lengthens it) and the
    /// footer's, [`redeye_core::prepass::FOOTER_BYTES_MAX`], at most, and is encoded whole
    /// under that bound: a raw text of `INPUT_BYTES` with a footer is not
    /// refused for its footer. No special is recognized and none can be
    /// produced. [`Self::encode_ordinary_decoded`] is unchanged beside it.
    /// # Errors
    /// `AnnotationInputTooLarge` for raw text past `INPUT_BYTES`, before
    /// anything is reserved; `ResourcePlanExceeded` when the decoder's
    /// buffers cannot be reserved (or, never, a decoded text past its
    /// bound); then as [`Self::encode_ordinary`] over the decoded text.
    pub fn encode_ordinary_decoded_v5(
        &self,
        text: &str,
    ) -> Result<redeye_core::prepass::Decoded<Vec<u32>>, Refusal> {
        if text.len() > INPUT_BYTES {
            return Err(Refusal::AnnotationInputTooLarge);
        }
        let decoded =
            redeye_core::prepass::decode_boundary_v5(text).map_err(map_prepass_refusal)?;
        let limit = INPUT_BYTES.saturating_add(FOOTER_BYTES_MAX);
        if decoded.value.len() > limit {
            return Err(Refusal::ResourcePlanExceeded);
        }
        Ok(redeye_core::prepass::Decoded {
            value: self.encode_ordinary_within(&decoded.value, limit)?.0,
            settling: decoded.settling,
        })
    }
    /// [`Self::encode_ordinary`] of [`crate::decode_boundary_v6`]'s text
    /// (selected by `redeye-model` for a `decode-v6` description): exactly
    /// [`Self::encode_ordinary_decoded_v5`]'s bounds and refusals over the
    /// version 6 text. [`Self::encode_ordinary_decoded_v5`] is unchanged
    /// beside it.
    /// # Errors
    /// As [`Self::encode_ordinary_decoded_v5`].
    pub fn encode_ordinary_decoded_v6(
        &self,
        text: &str,
    ) -> Result<redeye_core::prepass::Decoded<Vec<u32>>, Refusal> {
        if text.len() > INPUT_BYTES {
            return Err(Refusal::AnnotationInputTooLarge);
        }
        let decoded =
            redeye_core::prepass::decode_boundary_v6(text).map_err(map_prepass_refusal)?;
        let limit = INPUT_BYTES.saturating_add(FOOTER_BYTES_MAX);
        if decoded.value.len() > limit {
            return Err(Refusal::ResourcePlanExceeded);
        }
        Ok(redeye_core::prepass::Decoded {
            value: self.encode_ordinary_within(&decoded.value, limit)?.0,
            settling: decoded.settling,
        })
    }
    /// [`Self::encode_ordinary`], retaining deterministic work for
    /// bounded-work falsifiers.
    /// # Errors
    /// Same as [`Self::encode_ordinary`].
    pub fn encode_ordinary_counted(&self, text: &str) -> Result<(Vec<u32>, Work), Refusal> {
        self.encode_ordinary_within(text, INPUT_BYTES)
    }
    /// [`Self::encode_ordinary_counted`] with `limit` as the whole input
    /// bound in place of `INPUT_BYTES`.
    fn encode_ordinary_within(
        &self,
        text: &str,
        limit: usize,
    ) -> Result<(Vec<u32>, Work), Refusal> {
        let mut work = Work::default();
        admit_within(text, limit, &mut work)?;
        // Each output id consumes at least one input byte.
        let mut out = reserved(text.len())?;
        let mut rest = text;
        while !rest.is_empty() {
            let (piece, tail) = self.split(rest, &mut work)?;
            bpe::encode(piece.as_bytes(), self, &mut out, &mut work)?;
            rest = tail;
        }
        Ok((out, work))
    }
    /// Encode ordinary text, returning each token's id and exact UTF-8 byte
    /// span `(start, end)` inside `text`.
    /// # Errors
    /// Same as [`Self::encode_ordinary`].
    pub fn encode_ordinary_spans(&self, text: &str) -> Result<Vec<TokenSpan>, Refusal> {
        self.encode_ordinary_spans_within(text, INPUT_BYTES)
    }
    /// [`Self::encode_ordinary_spans`] with `limit` as the whole input bound
    /// (for pre-passed text carrying a bounded `DecodeV5` footer; clamped to
    /// `INPUT_BYTES + FOOTER_BYTES_MAX`).
    /// # Errors
    /// Oversize whole input, uncovered Unicode, or allocation failure.
    pub fn encode_ordinary_spans_within(
        &self,
        text: &str,
        limit: usize,
    ) -> Result<Vec<TokenSpan>, Refusal> {
        let mut work = Work::default();
        let clamped = limit.min(INPUT_BYTES.saturating_add(FOOTER_BYTES_MAX));
        admit_within(text, clamped, &mut work)?;
        let mut out = reserved(text.len())?;
        let mut rest = text;
        let mut offset = 0_usize;
        while !rest.is_empty() {
            let (piece, tail) = self.split(rest, &mut work)?;
            bpe::encode_spans(piece.as_bytes(), offset, self, &mut out, &mut work)?;
            offset = offset.saturating_add(piece.len());
            rest = tail;
        }
        Ok(out)
    }
    /// Return the pre-token boundaries `encode_ordinary` merges within.
    /// # Errors
    /// Whole input or pinned Unicode admission fails.
    pub fn pretokenize_gpt2<'t>(&self, text: &'t str) -> Result<Vec<&'t str>, Refusal> {
        let mut work = Work::default();
        admit(text, &mut work)?;
        let mut out = reserved(text.len())?;
        let mut rest = text;
        while !rest.is_empty() {
            let (piece, tail) = self.split(rest, &mut work)?;
            out.push(piece);
            rest = tail;
        }
        Ok(out)
    }
    fn split<'t>(&self, text: &'t str, work: &mut Work) -> Result<(&'t str, &'t str), Refusal> {
        let length = match self.kind {
            PreTokenizerKind::Gpt2ByteLevel => pretoken::gpt2_next(text, work),
        };
        if length == 0 {
            return Err(Refusal::TokenizerRuleUnsupported);
        }
        text.split_at_checked(length)
            .ok_or(Refusal::TokenizerMalformed)
    }
}
impl bpe::Table for EncoderBpe<'_> {
    fn base_id(&self, byte: u8) -> Option<u32> {
        self.base_byte_id(byte)
    }
    fn ranked(&self, pair: (u32, u32), work: &mut Work) -> Option<Ranked> {
        self.lookup
            .binary_search_by(|r| {
                work.tick();
                r.pair.cmp(&pair)
            })
            .ok()
            .map(|i| self.lookup[i])
    }
}

const fn optional(id: u32) -> Option<u32> {
    if id == ABSENT { None } else { Some(id) }
}
fn admit(text: &str, work: &mut Work) -> Result<(), Refusal> {
    admit_within(text, INPUT_BYTES, work)
}
fn admit_within(text: &str, limit: usize, work: &mut Work) -> Result<(), Refusal> {
    if text.len() > limit {
        return Err(Refusal::AnnotationInputTooLarge);
    }
    for c in text.chars() {
        if !pretoken::covered(c, work) {
            return Err(Refusal::UnicodeCodepointUncovered(c as u32));
        }
    }
    Ok(())
}
fn reserved<T>(n: usize) -> Result<Vec<T>, Refusal> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| Refusal::ResourcePlanExceeded)?;
    Ok(out)
}
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Refusal> {
        let end = self.at.checked_add(n).ok_or(Refusal::TokenizerMalformed)?;
        let out = self
            .bytes
            .get(self.at..end)
            .ok_or(Refusal::TokenizerMalformed)?;
        self.at = end;
        Ok(out)
    }
    fn u32(&mut self) -> Result<u32, Refusal> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
}

/// Encode canonical `NATBPE02` bytes, then admit them through exactly the
/// reader's path. `base_byte_ids[b]` is raw byte `b`'s id (`None`: absent);
/// merges are in rank order; special ids must be strictly ascending.
/// # Errors
/// Any bound, structural, Unicode or allocation refusal.
pub fn canonical_encoder_bpe_bytes(
    kind: PreTokenizerKind,
    vocab_size: u32,
    base_byte_ids: &[Option<u32>; BASE_SLOTS],
    special_ids: &[u32],
    merges: &[Merge],
    framing: Framing,
) -> Result<Vec<u8>, Refusal> {
    if vocab_size as usize > VOCABULARY
        || merges.len() > TOKENIZER_TABLE_MERGES as usize
        || special_ids.len() > SPECIALS
    {
        return Err(Refusal::TokenizerTableTooLarge);
    }
    // The absent marker is not an id; writing it would silently drop a byte.
    if base_byte_ids.contains(&Some(ABSENT)) {
        return Err(Refusal::TokenizerVocabularyInvalid);
    }
    if [framing.cls, framing.sep, framing.pad].contains(&Some(ABSENT)) {
        return Err(Refusal::TokenizerSpecialInvalid);
    }
    let length =
        layout_bytes(special_ids.len(), merges.len()).ok_or(Refusal::TokenizerTableTooLarge)?;
    let mut out = reserved(length)?;
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&unicode_data::DIGEST);
    out.push(kind.byte());
    out.extend_from_slice(&[0; 3]);
    for n in [
        vocab_size,
        merges.len() as u32,
        special_ids.len() as u32,
        framing.cls.unwrap_or(ABSENT),
        framing.sep.unwrap_or(ABSENT),
        framing.pad.unwrap_or(ABSENT),
    ] {
        out.extend_from_slice(&n.to_le_bytes());
    }
    for id in base_byte_ids {
        out.extend_from_slice(&id.unwrap_or(ABSENT).to_le_bytes());
    }
    for id in special_ids {
        out.extend_from_slice(&id.to_le_bytes());
    }
    for m in merges {
        for n in [m.left, m.right, m.result] {
            out.extend_from_slice(&n.to_le_bytes());
        }
    }
    EncoderBpe::new(&out)?;
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test assertions on named refusals")]
mod tests {
    use super::{
        ABSENT, BASE_SLOTS, EncoderBpe, HEADER_BYTES, MAGIC, MAX_TABLE_BYTES,
        encoder_bpe_table_allocation_bound, layout_bytes,
    };
    use crate::{Refusal, unicode_data};
    use alloc::vec::Vec;
    use redeye_core::bounds::tokenizer::{
        SPECIALS, TABLE_RESERVATION_BYTES, TOKENIZER_TABLE_MERGES,
    };

    /// A header claiming `specials` and `merges`, then `bases` base-byte slots
    /// (each id `b`, or a repeated id when `duplicate`), and nothing else.
    fn forged(specials: u32, merges: u32, bases: usize, duplicate: bool) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&unicode_data::DIGEST);
        out.extend_from_slice(&[1, 0, 0, 0]);
        for n in [262_400, merges, specials, ABSENT, ABSENT, ABSENT] {
            out.extend_from_slice(&u32::to_le_bytes(n));
        }
        for b in 0..bases {
            let id = if duplicate { 7 } else { b as u32 };
            out.extend_from_slice(&id.to_le_bytes());
        }
        out
    }

    #[test]
    fn the_layout_length_follows_the_counts_and_bounds_the_largest_table() {
        assert_eq!(HEADER_BYTES, 68);
        assert_eq!(layout_bytes(0, 0), Some(68 + 4 * BASE_SLOTS));
        assert_eq!(layout_bytes(16, 37), Some(68 + 4 * BASE_SLOTS + 64 + 444));
        assert_eq!(
            layout_bytes(SPECIALS, TOKENIZER_TABLE_MERGES as usize),
            Some(MAX_TABLE_BYTES)
        );
        assert_eq!(MAX_TABLE_BYTES, 3_147_076);
        assert_eq!(layout_bytes(usize::MAX, 0), None);
        assert_eq!(layout_bytes(0, usize::MAX), None);
        // Each product fits; their sum with the fixed part does not.
        assert_eq!(layout_bytes(usize::MAX >> 2, 0), None);
        assert_eq!(layout_bytes(usize::MAX >> 3, usize::MAX >> 4), None);
        // 3,147,076 + 64 * 4 + 262,144 * 16 + 262,400 * 1.
        assert_eq!(encoder_bpe_table_allocation_bound(), 7_604_036);
        assert!(encoder_bpe_table_allocation_bound() <= TABLE_RESERVATION_BYTES);
    }

    #[test]
    fn a_short_forged_header_is_refused_by_length_before_any_reservation() {
        // The largest counts on a bare 68-byte header, and on the header plus
        // every base slot: both are refused by length alone.
        let max = TOKENIZER_TABLE_MERGES;
        for (specials, merges, bases) in [(64, max, 0), (64, max, BASE_SLOTS), (0, 1, 3)] {
            let bytes = forged(specials, merges, bases, false);
            assert_eq!(
                EncoderBpe::new(&bytes).unwrap_err(),
                Refusal::TokenizerMalformed,
                "{specials} {merges} {bases}"
            );
        }
        // The length check comes before the base slots are read (and so before
        // `known`, `specials` and `lookup` are reserved): a duplicate base id in
        // a slice too short for its counts is refused as malformed, not as an
        // invalid vocabulary.
        let bytes = forged(64, max, BASE_SLOTS, true);
        assert_eq!(bytes.len(), HEADER_BYTES + 4 * BASE_SLOTS);
        assert_eq!(
            EncoderBpe::new(&bytes).unwrap_err(),
            Refusal::TokenizerMalformed
        );
        // The same slots at the exact length for no specials or merges reach
        // the base check.
        let bytes = forged(0, 0, BASE_SLOTS, true);
        assert_eq!(
            EncoderBpe::new(&bytes).unwrap_err(),
            Refusal::TokenizerVocabularyInvalid
        );
    }
}
