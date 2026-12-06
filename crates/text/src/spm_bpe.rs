//! `NATSPM01`: a `SentencePiece`-style BPE table for encoder models,
//! of the shape of `horizon-small` (mmBERT's Gemma tokenizer). See
//! README.md for the byte layout. Untrusted text is encoded only through
//! [`SpmBpe::encode_ordinary`], in four stages:
//!
//! 1. The non-special added literals split the raw text, leftmost-longest,
//!    before anything is normalized; each match is its own id.
//! 2. Every other segment is normalized alone ([`crate::normalize_spm`]: the
//!    tag folds, NFKC, the strip, `' '` to `'▁'`).
//! 3. Metaspace (`prepend_scheme` always, split): a segment that normalizes
//!    to nothing gives nothing; otherwise `'▁'` is prepended unless it starts
//!    with one, and it is split before every `'▁'`.
//! 4. Each piece starts as one id per scalar, its single-scalar vocabulary id
//!    or else one fallback id per UTF-8 byte, and the ranked merges run.
//!
//! No special literal is ever matched. Admission proves that no special id
//! is a fallback byte's, a single scalar's, an added literal's, or any part
//! or result of a merge, so no text can produce one. Merge ranks need not be
//! topological (`horizon-small` has 106,029 merges whose part only a later
//! rank makes): the heap merges whatever pair is present, by rank.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::integer_division,
    reason = "bounded counts and checked reader slices establish every index and offset; u32 counts fit the 16 MiB table"
)]
use crate::{
    Framing, Merge, Ranked, Refusal, Work, bpe,
    nfkc::{METASPACE, Normalizer},
    unicode_data,
};
use alloc::{string::String, vec::Vec};
use core::cmp::Ordering;
use redeye_core::bounds::tokenizer::{
    ARTIFACT_BYTES, ENCODER_SPM_ADDED_TOKEN_BYTES, ENCODER_SPM_ADDED_TOKENS,
    ENCODER_SPM_SINGLE_CHARS, ENCODER_SPM_TABLE_MERGES, ENCODER_SPM_TABLE_VOCAB, INPUT_BYTES,
    SPECIALS, TABLE_RESERVATION_BYTES,
};
use redeye_core::hash::sha256;

/// The eight bytes that open a table: a format magic, named so the
/// format-constant scan reads it
/// `format specification` beside `NATBPE02`'s:
///
const MAGIC: &[u8; 8] = b"NATSPM01";
/// An absent framing id.
const ABSENT: u32 = u32::MAX;
/// Normalizer profile 1 (the 193 steps), pre-tokenizer profile 1
/// (Metaspace, always, split), two reserved zero bytes.
const PROFILE: [u8; 4] = [1, 1, 0, 0];
/// Magic, Unicode digest, profile, then eight u32 counts and ids.
const HEADER_BYTES: usize = 8 + 32 + 4 + 8 * 4;
/// One fallback id per raw byte value; every one present.
const BYTE_SLOTS: usize = 256;
/// An added literal's u32 id and u16 UTF-8 length, before its bytes.
const ADDED_ENTRY_BYTES: usize = 4 + 2;
/// The largest admitted table, 8,261,964 bytes: 64 specials, every single
/// scalar, added literal (at its longest) and merge the bounds allow.
const MAX_TABLE_BYTES: usize = HEADER_BYTES
    + 4 * BYTE_SLOTS
    + 4 * SPECIALS
    + 8 * ENCODER_SPM_SINGLE_CHARS
    + (ADDED_ENTRY_BYTES + ENCODER_SPM_ADDED_TOKEN_BYTES) * ENCODER_SPM_ADDED_TOKENS
    + 12 * ENCODER_SPM_TABLE_MERGES;
const _: () = assert!(MAX_TABLE_BYTES <= ARTIFACT_BYTES);
const _: () = assert!(spm_bpe_table_allocation_bound() <= TABLE_RESERVATION_BYTES);
const _: () = assert!(ENCODER_SPM_ADDED_TOKEN_BYTES <= u16::MAX as usize);
const _: () = assert!(ENCODER_SPM_TABLE_VOCAB < ABSENT as usize);

/// What one id of the vocabulary is, while a table is admitted.
const FREE: u8 = 0;
const SPECIAL: u8 = 1;
const BYTE: u8 = 2;
const SINGLE: u8 = 3;

/// The bytes of everything but the added literals' own bytes, for these
/// counts; `None` only on overflow.
fn fixed_bytes(specials: usize, singles: usize, added: usize, merges: usize) -> Option<usize> {
    (HEADER_BYTES + 4 * BYTE_SLOTS)
        .checked_add(specials.checked_mul(4)?)?
        .checked_add(singles.checked_mul(8)?)?
        .checked_add(added.checked_mul(ADDED_ENTRY_BYTES)?)?
        .checked_add(merges.checked_mul(12)?)
}

/// Maximum requested table heap payload of an admitted `NATSPM01` table,
/// like [`crate::encoder_bpe_table_allocation_bound`] for `NATBPE02`: the
/// caller-owned borrowed table at its largest admitted length (a slice of
/// any other length than its counts and literal lengths give is refused
/// before anything is reserved), the special ids, the added literals'
/// index, the ranked pairs and the temporary per-id kinds. The fallback ids
/// live in the table object; the single scalars are searched in the
/// borrowed bytes. Allocator metadata and alignment are not counted.
#[must_use]
pub const fn spm_bpe_table_allocation_bound() -> usize {
    MAX_TABLE_BYTES
        + SPECIALS * size_of::<u32>()
        + ENCODER_SPM_ADDED_TOKENS * size_of::<Added>()
        + ENCODER_SPM_TABLE_MERGES * size_of::<Ranked>()
        + ENCODER_SPM_TABLE_VOCAB * size_of::<u8>()
}

/// One added literal: where its bytes are in the table, and its id.
#[derive(Clone, Copy, Debug)]
struct Added {
    start: u32,
    length: u32,
    id: u32,
}

/// One unit of [`SpmBpe::encode_ordinary`]'s pre-tokenization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpmPiece {
    /// A non-special added literal matched in the raw text, as its id.
    Added(u32),
    /// A Metaspace piece of a normalized segment, with the `'▁'` the
    /// encoder prepends where it prepends one.
    Text(String),
}

/// What a `NATSPM01` table holds, for [`canonical_spm_bpe_bytes`]. Single
/// scalars, added literals and specials are sets (written sorted); merges
/// are in rank order.
#[derive(Clone, Copy, Debug)]
pub struct SpmTable<'s> {
    /// Every id is below this.
    pub vocab_size: u32,
    /// Each raw byte's fallback id, all 256 present.
    pub byte_ids: &'s [u32; BYTE_SLOTS],
    /// Special ids (never produced by encoding).
    pub special_ids: &'s [u32],
    /// Single-scalar vocabulary entries.
    pub singles: &'s [(char, u32)],
    /// Non-special added literals, matched in raw text.
    pub added: &'s [(&'s str, u32)],
    /// Ranked merges.
    pub merges: &'s [Merge],
    /// Optional framing ids, each one of the specials.
    pub framing: Framing,
}

/// An admitted `NATSPM01` table, borrowing the exact digest input.
#[derive(Debug)]
pub struct SpmBpe<'a> {
    bytes: &'a [u8],
    vocab_size: u32,
    byte_ids: [u32; BYTE_SLOTS],
    singles: &'a [u8],
    specials: Vec<u32>,
    added: Vec<Added>,
    lookup: Vec<Ranked>,
    digest: [u8; 32],
    cls: u32,
    sep: u32,
    pad: u32,
}

/// Per-call scratch: the normalizer's, the normalized segment, one piece's
/// starting ids.
#[derive(Default)]
struct Scratch {
    normalizer: Normalizer,
    normal: String,
    symbols: Vec<u32>,
}

impl<'a> SpmBpe<'a> {
    /// Validate the whole layout before using any id. The slice must be
    /// exactly the length its bounded counts and literal lengths give,
    /// checked before anything is reserved.
    /// # Errors
    /// Named table refusals; no count is truncated or silently ignored.
    #[allow(
        clippy::too_many_lines,
        reason = "single linear format admission keeps layout order visible"
    )]
    pub fn new(bytes: &'a [u8]) -> Result<Self, Refusal> {
        if bytes.len() > ARTIFACT_BYTES {
            return Err(Refusal::TokenizerTableTooLarge);
        }
        let mut r = Reader { bytes, at: 0 };
        if r.take(8)? != MAGIC || r.take(32)? != unicode_data::DIGEST {
            return Err(Refusal::TokenizerMismatch);
        }
        let profile = r.take(4)?;
        if profile[..2] != PROFILE[..2] {
            return Err(Refusal::TokenizerRuleUnsupported);
        }
        if profile[2..] != PROFILE[2..] {
            return Err(Refusal::TokenizerMalformed);
        }
        let vocab_size = r.u32()?;
        let single_count = r.u32()? as usize;
        let added_count = r.u32()? as usize;
        let merge_count = r.u32()? as usize;
        let special_count = r.u32()? as usize;
        let (cls, sep, pad) = (r.u32()?, r.u32()?, r.u32()?);
        if vocab_size as usize > ENCODER_SPM_TABLE_VOCAB
            || single_count > ENCODER_SPM_SINGLE_CHARS
            || added_count > ENCODER_SPM_ADDED_TOKENS
            || merge_count > ENCODER_SPM_TABLE_MERGES
            || special_count > SPECIALS
        {
            return Err(Refusal::TokenizerTableTooLarge);
        }
        // A short forged header never makes admission reserve for its
        // counts: the fixed part, then the literals' own lengths, are read
        // through the borrowed slice and the total must be its length.
        let fixed = fixed_bytes(special_count, single_count, added_count, merge_count)
            .ok_or(Refusal::TokenizerMalformed)?;
        if bytes.len() < fixed {
            return Err(Refusal::TokenizerMalformed);
        }
        let added_at = HEADER_BYTES + 4 * BYTE_SLOTS + 4 * special_count + 8 * single_count;
        let mut walk = Reader {
            bytes,
            at: added_at,
        };
        let mut literal_bytes = 0_usize;
        for _ in 0..added_count {
            walk.take(4)?;
            let length = usize::from(walk.u16()?);
            if length > ENCODER_SPM_ADDED_TOKEN_BYTES {
                return Err(Refusal::TokenizerTableTooLarge);
            }
            walk.take(length)?;
            literal_bytes += length;
        }
        if fixed.checked_add(literal_bytes) != Some(bytes.len()) {
            return Err(Refusal::TokenizerMalformed);
        }
        if vocab_size == 0 {
            return Err(Refusal::TokenizerVocabularyInvalid);
        }
        let mut kinds = reserved(vocab_size as usize)?;
        kinds.resize(vocab_size as usize, FREE);
        let mut byte_ids = [0; BYTE_SLOTS];
        for slot in &mut byte_ids {
            *slot = r.u32()?;
        }
        let mut specials: Vec<u32> = reserved(special_count)?;
        for _ in 0..special_count {
            let id = r.u32()?;
            if id >= vocab_size || specials.last().is_some_and(|&last| id <= last) {
                return Err(Refusal::TokenizerSpecialInvalid);
            }
            kinds[id as usize] = SPECIAL;
            specials.push(id);
        }
        // A framing id that were ordinary could be produced by plain text.
        if [cls, sep, pad]
            .into_iter()
            .any(|id| id != ABSENT && specials.binary_search(&id).is_err())
        {
            return Err(Refusal::TokenizerSpecialInvalid);
        }
        for &id in &byte_ids {
            match kinds.get(id as usize) {
                None | Some(&BYTE) => return Err(Refusal::TokenizerVocabularyInvalid),
                Some(&SPECIAL) => return Err(Refusal::TokenizerSpecialInvalid),
                Some(_) => kinds[id as usize] = BYTE,
            }
        }
        let singles = r.take(8 * single_count)?;
        let mut previous = None;
        for entry in singles.as_chunks::<8>().0 {
            let (point, id) = (le(&entry[..4]), le(&entry[4..]));
            if char::from_u32(point).is_none() || previous.is_some_and(|p| point <= p) {
                return Err(Refusal::TokenizerVocabularyInvalid);
            }
            previous = Some(point);
            match kinds.get(id as usize) {
                None | Some(&SINGLE) => return Err(Refusal::TokenizerVocabularyInvalid),
                Some(&SPECIAL) => return Err(Refusal::TokenizerSpecialInvalid),
                // A byte's fallback may be its own ASCII scalar's id
                // (`horizon-small`'s 0x09 is `'\t'`), and nothing else's.
                Some(&BYTE) if point >= 0x80 || byte_ids[point as usize] != id => {
                    return Err(Refusal::TokenizerVocabularyInvalid);
                }
                Some(_) => kinds[id as usize] = SINGLE,
            }
        }
        let mut added: Vec<Added> = reserved(added_count)?;
        for _ in 0..added_count {
            let id = r.u32()?;
            let length = usize::from(r.u16()?);
            let start = r.at;
            let literal = r.take(length)?;
            match kinds.get(id as usize) {
                None => return Err(Refusal::TokenizerVocabularyInvalid),
                Some(&SPECIAL) => return Err(Refusal::TokenizerSpecialInvalid),
                Some(_) => {}
            }
            let ordered = added.last().is_none_or(|last| {
                bytes[last.start as usize..(last.start + last.length) as usize] < *literal
            });
            if literal.is_empty() || core::str::from_utf8(literal).is_err() || !ordered {
                return Err(Refusal::TokenizerSpecialInvalid);
            }
            added.push(Added {
                start: start as u32,
                length: length as u32,
                id,
            });
        }
        let mut lookup: Vec<Ranked> = reserved(merge_count)?;
        for rank in 0..merge_count as u32 {
            let (left, right, result) = (r.u32()?, r.u32()?, r.u32()?);
            for id in [left, right, result] {
                match kinds.get(id as usize) {
                    None => return Err(Refusal::TokenizerVocabularyInvalid),
                    Some(&SPECIAL) => return Err(Refusal::TokenizerSpecialInvalid),
                    Some(_) => {}
                }
            }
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
        Ok(Self {
            bytes,
            vocab_size,
            byte_ids,
            singles,
            specials,
            added,
            lookup,
            digest: sha256(bytes),
            cls,
            sep,
            pad,
        })
    }
    /// Exact canonical bytes borrowed at admission.
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }
    /// SHA-256 over `bytes()` itself, without a wrapper or domain prefix.
    #[must_use]
    pub const fn digest(&self) -> [u8; 32] {
        self.digest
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
    /// Number of non-special added literals.
    #[must_use]
    pub fn added_count(&self) -> usize {
        self.added.len()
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
    /// The fallback id of one raw byte.
    #[must_use]
    pub const fn byte_id(&self, byte: u8) -> u32 {
        self.byte_ids[byte as usize]
    }
    /// The single-scalar vocabulary id of `c`, if the table has one.
    #[must_use]
    pub fn single_id(&self, c: char) -> Option<u32> {
        self.single(u32::from(c), &mut Work::default())
    }
    /// Optional sequence-start (`<bos>`) metadata, never emitted by encoding.
    #[must_use]
    pub const fn cls_id(&self) -> Option<u32> {
        optional(self.cls)
    }
    /// [`Self::cls_id`], by the name Gemma gives it.
    #[must_use]
    pub const fn bos_id(&self) -> Option<u32> {
        self.cls_id()
    }
    /// Optional separator (`<eos>`) metadata, never emitted by encoding.
    #[must_use]
    pub const fn sep_id(&self) -> Option<u32> {
        optional(self.sep)
    }
    /// [`Self::sep_id`], by the name Gemma gives it.
    #[must_use]
    pub const fn eos_id(&self) -> Option<u32> {
        self.sep_id()
    }
    /// Optional padding metadata, never emitted by encoding.
    #[must_use]
    pub const fn pad_id(&self) -> Option<u32> {
        optional(self.pad)
    }
    /// Encode untrusted text with special recognition off: a special
    /// spelling such as `<bos>` is split, normalized and merged as ordinary
    /// text, and no id it returns is ever a special id. No BOS, EOS or
    /// padding is added; framing is the caller's.
    /// # Errors
    /// `AnnotationInputTooLarge` past `INPUT_BYTES`, before anything is
    /// reserved; `ResourcePlanExceeded` if the allocator refuses.
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>, Refusal> {
        self.encode_ordinary_counted(text).map(|(ids, _)| ids)
    }
    /// [`Self::encode_ordinary`], retaining deterministic work for
    /// bounded-work falsifiers.
    /// # Errors
    /// Same as [`Self::encode_ordinary`].
    pub fn encode_ordinary_counted(&self, text: &str) -> Result<(Vec<u32>, Work), Refusal> {
        if text.len() > INPUT_BYTES {
            return Err(Refusal::AnnotationInputTooLarge);
        }
        let mut work = Work::default();
        let mut out = Vec::new();
        let mut scratch = Scratch::default();
        self.split(text, &mut work, |part, work| match part {
            Part::Added(id) => {
                out.try_reserve(1)
                    .map_err(|_| Refusal::ResourcePlanExceeded)?;
                out.push(id);
                Ok(())
            }
            Part::Text(segment) => Self::pieces(segment, &mut scratch, work, |piece, s, work| {
                self.merge(piece, s, &mut out, work)
            }),
        })?;
        Ok((out, work))
    }
    /// The added ids and Metaspace pieces `encode_ordinary` merges within.
    /// # Errors
    /// Same as [`Self::encode_ordinary`].
    pub fn pretokenize_spm(&self, text: &str) -> Result<Vec<SpmPiece>, Refusal> {
        if text.len() > INPUT_BYTES {
            return Err(Refusal::AnnotationInputTooLarge);
        }
        let mut work = Work::default();
        let mut out = Vec::new();
        let mut scratch = Scratch::default();
        self.split(text, &mut work, |part, work| {
            out.try_reserve(1)
                .map_err(|_| Refusal::ResourcePlanExceeded)?;
            match part {
                Part::Added(id) => {
                    out.push(SpmPiece::Added(id));
                    Ok(())
                }
                Part::Text(segment) => Self::pieces(segment, &mut scratch, work, |piece, _, _| {
                    let mut text = String::new();
                    text.try_reserve(piece.lead.map_or(0, char::len_utf8) + piece.body.len())
                        .map_err(|_| Refusal::ResourcePlanExceeded)?;
                    text.extend(piece.lead);
                    text.push_str(piece.body);
                    out.try_reserve(1)
                        .map_err(|_| Refusal::ResourcePlanExceeded)?;
                    out.push(SpmPiece::Text(text));
                    Ok(())
                }),
            }
        })?;
        Ok(out)
    }

    /// Stage 1: the raw text as added ids and the segments between them.
    fn split<'t>(
        &self,
        text: &'t str,
        work: &mut Work,
        mut visit: impl FnMut(Part<'t>, &mut Work) -> Result<(), Refusal>,
    ) -> Result<(), Refusal> {
        let (mut start, mut at) = (0, 0);
        while let Some(rest) = text.get(at..).filter(|rest| !rest.is_empty()) {
            work.tick();
            if let Some((id, length)) = self.added_at(rest.as_bytes(), work) {
                if start < at {
                    visit(
                        Part::Text(text.get(start..at).ok_or(Refusal::TokenizerMalformed)?),
                        work,
                    )?;
                }
                visit(Part::Added(id), work)?;
                at += length;
                start = at;
            } else {
                at += rest.chars().next().map_or(1, char::len_utf8);
            }
        }
        match text.get(start..) {
            Some(tail) if !tail.is_empty() => visit(Part::Text(tail), work),
            Some(_) => Ok(()),
            None => Err(Refusal::TokenizerMalformed),
        }
    }

    /// The longest added literal `rest` starts with, as its id and length.
    /// The literals are sorted, so those sharing `rest`'s first `depth`
    /// bytes are one range, the one of exactly `depth` bytes first in it.
    fn added_at(&self, rest: &[u8], work: &mut Work) -> Option<(u32, usize)> {
        let (mut low, mut high) = (0, self.added.len());
        let mut best = None;
        for (depth, &byte) in rest.iter().enumerate() {
            // `None` for the literal that ends here, which sorts first.
            let key = |a: &Added| {
                (a.length as usize > depth).then(|| self.bytes[a.start as usize + depth])
            };
            low += self.added[low..high].partition_point(|a| {
                work.tick();
                key(a) < Some(byte)
            });
            high = low
                + self.added[low..high].partition_point(|a| {
                    work.tick();
                    key(a) <= Some(byte)
                });
            if low == high {
                break;
            }
            if self.added[low].length as usize == depth + 1 {
                best = Some((self.added[low].id, depth + 1));
            }
        }
        best
    }

    /// Stages 2 and 3: one segment normalized and split into pieces.
    fn pieces(
        segment: &str,
        scratch: &mut Scratch,
        work: &mut Work,
        mut visit: impl FnMut(Piece<'_>, &mut Vec<u32>, &mut Work) -> Result<(), Refusal>,
    ) -> Result<(), Refusal> {
        scratch.normal.clear();
        scratch
            .normalizer
            .run(segment, true, &mut scratch.normal, work)?;
        let normal = scratch.normal.as_str();
        if normal.is_empty() {
            return Ok(());
        }
        // Each scalar starts as at most its UTF-8 bytes' ids; the prepended
        // '▁' as at most three.
        scratch.symbols.clear();
        scratch
            .symbols
            .try_reserve(normal.len() + METASPACE.len_utf8())
            .map_err(|_| Refusal::ResourcePlanExceeded)?;
        let mut lead = (!normal.starts_with(METASPACE)).then_some(METASPACE);
        let mut start = 0;
        for (at, c) in normal.char_indices() {
            work.tick();
            if c == METASPACE && at > 0 {
                visit(
                    Piece {
                        lead: lead.take(),
                        body: &normal[start..at],
                    },
                    &mut scratch.symbols,
                    work,
                )?;
                start = at;
            }
        }
        visit(
            Piece {
                lead: lead.take(),
                body: &normal[start..],
            },
            &mut scratch.symbols,
            work,
        )
    }

    /// Stage 4: one piece's starting ids, then the ranked merges.
    fn merge(
        &self,
        piece: Piece<'_>,
        symbols: &mut Vec<u32>,
        out: &mut Vec<u32>,
        work: &mut Work,
    ) -> Result<(), Refusal> {
        symbols.clear();
        for c in piece.lead.into_iter().chain(piece.body.chars()) {
            if let Some(id) = self.single(u32::from(c), work) {
                symbols.push(id);
            } else {
                let mut utf8 = [0; 4];
                for &b in c.encode_utf8(&mut utf8).as_bytes() {
                    work.tick();
                    symbols.push(self.byte_ids[usize::from(b)]);
                }
            }
        }
        out.try_reserve(symbols.len())
            .map_err(|_| Refusal::ResourcePlanExceeded)?;
        bpe::encode_ids(symbols, self, out, work)
    }

    /// Binary search of the borrowed single-scalar entries.
    fn single(&self, point: u32, work: &mut Work) -> Option<u32> {
        let (mut low, mut high) = (0, self.singles.len() / 8);
        while low < high {
            work.tick();
            let middle = low + (high - low) / 2;
            let entry = &self.singles[8 * middle..8 * middle + 8];
            match le(&entry[..4]).cmp(&point) {
                Ordering::Less => low = middle + 1,
                Ordering::Greater => high = middle,
                Ordering::Equal => return Some(le(&entry[4..])),
            }
        }
        None
    }
}

impl bpe::Table for SpmBpe<'_> {
    fn base_id(&self, byte: u8) -> Option<u32> {
        Some(self.byte_id(byte))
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

/// A stage-1 unit.
enum Part<'t> {
    Added(u32),
    Text(&'t str),
}

/// A stage-3 piece: a slice of the normalized segment, and the `'▁'`
/// prepended before it when it is the segment's first and lacks one.
#[derive(Clone, Copy)]
struct Piece<'n> {
    lead: Option<char>,
    body: &'n str,
}

const fn optional(id: u32) -> Option<u32> {
    if id == ABSENT { None } else { Some(id) }
}
fn le(s: &[u8]) -> u32 {
    u32::from_le_bytes([s[0], s[1], s[2], s[3]])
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
        self.take(4).map(le)
    }
    fn u16(&mut self) -> Result<u16, Refusal> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }
}

/// Encode canonical `NATSPM01` bytes, then admit them through exactly the
/// reader's path. Single scalars, added literals and specials are written
/// sorted (a duplicate is refused); merges keep their rank order.
/// # Errors
/// Any bound, structural or allocation refusal.
pub fn canonical_spm_bpe_bytes(table: &SpmTable<'_>) -> Result<Vec<u8>, Refusal> {
    if table.vocab_size as usize > ENCODER_SPM_TABLE_VOCAB
        || table.singles.len() > ENCODER_SPM_SINGLE_CHARS
        || table.added.len() > ENCODER_SPM_ADDED_TOKENS
        || table.merges.len() > ENCODER_SPM_TABLE_MERGES
        || table.special_ids.len() > SPECIALS
    {
        return Err(Refusal::TokenizerTableTooLarge);
    }
    // A u16 length is written for each literal; a longer one would wrap.
    if table
        .added
        .iter()
        .any(|(text, _)| text.len() > ENCODER_SPM_ADDED_TOKEN_BYTES)
    {
        return Err(Refusal::TokenizerTableTooLarge);
    }
    let framing = [table.framing.cls, table.framing.sep, table.framing.pad];
    if framing.contains(&Some(ABSENT)) {
        return Err(Refusal::TokenizerSpecialInvalid);
    }
    let mut specials: Vec<u32> = reserved(table.special_ids.len())?;
    specials.extend_from_slice(table.special_ids);
    specials.sort_unstable();
    let mut singles: Vec<(char, u32)> = reserved(table.singles.len())?;
    singles.extend_from_slice(table.singles);
    singles.sort_unstable();
    let mut added: Vec<(&str, u32)> = reserved(table.added.len())?;
    added.extend_from_slice(table.added);
    added.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    let literal_bytes: usize = added.iter().map(|(text, _)| text.len()).sum();
    let length = fixed_bytes(
        specials.len(),
        singles.len(),
        added.len(),
        table.merges.len(),
    )
    .and_then(|n| n.checked_add(literal_bytes))
    .ok_or(Refusal::TokenizerTableTooLarge)?;
    let mut out = reserved(length)?;
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&unicode_data::DIGEST);
    out.extend_from_slice(&PROFILE);
    for n in [
        table.vocab_size,
        singles.len() as u32,
        added.len() as u32,
        table.merges.len() as u32,
        specials.len() as u32,
        table.framing.cls.unwrap_or(ABSENT),
        table.framing.sep.unwrap_or(ABSENT),
        table.framing.pad.unwrap_or(ABSENT),
    ] {
        out.extend_from_slice(&n.to_le_bytes());
    }
    for id in table.byte_ids.iter().chain(&specials) {
        out.extend_from_slice(&id.to_le_bytes());
    }
    for (c, id) in &singles {
        out.extend_from_slice(&u32::from(*c).to_le_bytes());
        out.extend_from_slice(&id.to_le_bytes());
    }
    for (text, id) in &added {
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&(text.len() as u16).to_le_bytes());
        out.extend_from_slice(text.as_bytes());
    }
    for m in table.merges {
        for n in [m.left, m.right, m.result] {
            out.extend_from_slice(&n.to_le_bytes());
        }
    }
    SpmBpe::new(&out)?;
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test assertions on named refusals")]
mod tests {
    use super::{
        ABSENT, ADDED_ENTRY_BYTES, BYTE_SLOTS, HEADER_BYTES, MAGIC, MAX_TABLE_BYTES, PROFILE,
        SpmBpe, fixed_bytes, spm_bpe_table_allocation_bound,
    };
    use crate::{Refusal, unicode_data};
    use alloc::vec::Vec;
    use redeye_core::bounds::tokenizer::{
        ENCODER_SPM_ADDED_TOKENS, ENCODER_SPM_SINGLE_CHARS, ENCODER_SPM_TABLE_MERGES,
        TABLE_RESERVATION_BYTES,
    };

    /// A header claiming these counts, then `body` bytes and nothing else.
    fn forged(counts: [u32; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&unicode_data::DIGEST);
        out.extend_from_slice(&PROFILE);
        let [singles, added, merges, specials] = counts;
        for n in [
            262_144, singles, added, merges, specials, ABSENT, ABSENT, ABSENT,
        ] {
            out.extend_from_slice(&u32::to_le_bytes(n));
        }
        out.extend_from_slice(body);
        out
    }

    #[test]
    fn the_layout_length_follows_the_counts_and_bounds_the_largest_table() {
        assert_eq!(HEADER_BYTES, 76);
        assert_eq!(fixed_bytes(0, 0, 0, 0), Some(76 + 4 * BYTE_SLOTS));
        assert_eq!(
            fixed_bytes(7, 20, 3, 11),
            Some(76 + 4 * BYTE_SLOTS + 28 + 160 + 3 * ADDED_ENTRY_BYTES + 132)
        );
        assert_eq!(fixed_bytes(usize::MAX, 0, 0, 0), None);
        assert_eq!(fixed_bytes(0, usize::MAX >> 2, 0, 0), None);
        assert_eq!(fixed_bytes(0, 0, usize::MAX >> 2, 0), None);
        assert_eq!(fixed_bytes(0, 0, 0, usize::MAX >> 3), None);
        assert_eq!(MAX_TABLE_BYTES, 8_261_964);
        // horizon-small's counts (7 specials, 20,722 single scalars, 242
        // literals, 580,604 merges) leave 3,766 bytes of Redeye's reported
        // 7,139,370-byte export for the literals' own bytes, under 242 * 93.
        let horizon = fixed_bytes(7, 20_722, 242, 580_604).unwrap();
        assert_eq!(7_139_370 - horizon, 3_766);
        // 8,261,964 + 64 * 4 + 512 * 12 + 655,360 * 16 + 262,144.
        assert_eq!(spm_bpe_table_allocation_bound(), 19_016_268);
        assert!(spm_bpe_table_allocation_bound() <= TABLE_RESERVATION_BYTES);
        const {
            assert!(ENCODER_SPM_SINGLE_CHARS > 20_722 && ENCODER_SPM_ADDED_TOKENS > 242);
            assert!(ENCODER_SPM_TABLE_MERGES > 580_604);
        }
    }

    #[test]
    fn a_short_forged_header_is_refused_by_length_before_any_reservation() {
        let max = ENCODER_SPM_TABLE_MERGES as u32;
        // The largest counts on a bare header, and on a header with every
        // fallback slot: refused by length alone.
        for (counts, body) in [
            ([32_768, 512, max, 64], &[][..]),
            ([0, 0, max, 0], &[0; 4 * BYTE_SLOTS][..]),
            ([0, 0, 1, 0], &[0; 4 * BYTE_SLOTS][..]),
        ] {
            assert_eq!(
                SpmBpe::new(&forged(counts, body)).unwrap_err(),
                Refusal::TokenizerMalformed,
                "{counts:?}"
            );
        }
        // The length check comes before any id is read (and so before the
        // per-id kinds are reserved): every fallback slot naming id 0 at a
        // length too short for one merge is malformed, not invalid.
        let bytes = forged([0, 0, 1, 0], &[0; 4 * BYTE_SLOTS + 11]);
        assert_eq!(
            SpmBpe::new(&bytes).unwrap_err(),
            Refusal::TokenizerMalformed
        );
        // The same slots at the exact length reach the fallback check.
        let bytes = forged([0, 0, 0, 0], &[0; 4 * BYTE_SLOTS]);
        assert_eq!(
            SpmBpe::new(&bytes).unwrap_err(),
            Refusal::TokenizerVocabularyInvalid
        );
        // One byte past that exact length is malformed before those slots are
        // read (and so before the per-id kinds are reserved).
        let bytes = forged([0, 0, 0, 0], &[0; 4 * BYTE_SLOTS + 1]);
        assert_eq!(
            SpmBpe::new(&bytes).unwrap_err(),
            Refusal::TokenizerMalformed
        );
        // A literal's own length is read through the slice before anything is
        // reserved: one claiming more bytes than follow is malformed.
        let mut body = Vec::from([0; 4 * BYTE_SLOTS]);
        body.extend_from_slice(&[9, 0, 0, 0, 200, 0, b'x']);
        let bytes = forged([0, 1, 0, 0], &body);
        assert_eq!(
            SpmBpe::new(&bytes).unwrap_err(),
            Refusal::TokenizerMalformed
        );
        // And one past the per-literal bound is too large by name.
        let mut body = Vec::from([0; 4 * BYTE_SLOTS]);
        body.extend_from_slice(&[9, 0, 0, 0, 1, 1]);
        body.extend_from_slice(&[b'x'; 257]);
        let bytes = forged([0, 1, 0, 0], &body);
        assert_eq!(
            SpmBpe::new(&bytes).unwrap_err(),
            Refusal::TokenizerTableTooLarge
        );
    }
}
