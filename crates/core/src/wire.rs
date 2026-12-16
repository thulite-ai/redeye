//! The byte discipline every Redeye codec shares: little-endian integers,
//! length-prefixed bounded byte strings, and a reader that refuses a short
//! read as torn and a leftover byte as trailing.

use alloc::vec::Vec;

use crate::hash::{DigestBytes, FRAME_VERSION, FramedDigest};

/// Why bytes did not decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WireError {
    /// The bytes ended inside a field: a torn encoding.
    Torn,
    /// Bytes were left after the last field.
    Trailing,
    /// A length or count past its bound.
    Bound,
    /// A value outside its defined set.
    Reserved,
    /// A name that is empty or not printable ASCII.
    Name,
}

impl WireError {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            WireError::Torn => "redeye-torn",
            WireError::Trailing => "redeye-trailing",
            WireError::Bound => "redeye-bound",
            WireError::Reserved => "redeye-reserved",
            WireError::Name => "redeye-name",
        }
    }
}

/// Domain tags under which Redeye takes its digests, one per structure, so
/// no two structures' bytes can share a digest. The tag byte opens the
/// payload of the [`crate::hash`] frame.
///
/// The bytes are fixed: `0x57..=0x5A`, `0x5C..=0x60` and `0x65..=0x6B` are
/// reserved and never reassigned, and the label structure tags (`1..=3`) are
/// disjoint from all of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum DigestTag {
    /// A policy file's source bytes.
    PolicySource = 0x51,
    /// An encoded policy IR.
    PolicyIr = 0x52,
    /// A flow facet.
    Facet = 0x53,
    /// An action: the call a decision is about.
    Action = 0x54,
    /// An encoded `AnnotateV1` request.
    AnnotateRequest = 0x55,
    /// An encoded `AnnotateV1` response.
    AnnotateResponse = 0x56,
    /// A `FlowApprovalSubjectV1`: one occurrence an approval binds.
    ApprovalSubject = 0x5B,
    /// A question set of an annotator model: what a compiled layout, a
    /// cached prefix and an answer are bound to.
    QuestionSet = 0x61,
    /// A compiled prompt layout of an annotator model: its version and its
    /// question set, what a cached prefix is keyed by.
    PromptLayout = 0x62,
    /// The description of an annotator model: its version and every field
    /// that makes it that model. The digest is the model's identity, a
    /// [`ModelIdentity`].
    ModelIdentity = 0x63,
    /// The weight-bearing fields of the same description, and no other.
    ModelWeights = 0x64,
    /// A tamper-evident `redeye-audit-v3` BLAKE3 hash-chain record.
    AuditV3Chain = 0x6C,
    /// A zero-text 0-ULP decision reproducibility receipt.
    DecisionReceipt = 0x6D,
    /// Raw input bytes (content or task) bound inside a decision receipt.
    ReceiptInput = 0x6E,
}

impl DigestTag {
    /// Every tag, ascending by byte.
    pub const ALL: [DigestTag; 14] = [
        DigestTag::PolicySource,
        DigestTag::PolicyIr,
        DigestTag::Facet,
        DigestTag::Action,
        DigestTag::AnnotateRequest,
        DigestTag::AnnotateResponse,
        DigestTag::ApprovalSubject,
        DigestTag::QuestionSet,
        DigestTag::PromptLayout,
        DigestTag::ModelIdentity,
        DigestTag::ModelWeights,
        DigestTag::AuditV3Chain,
        DigestTag::DecisionReceipt,
        DigestTag::ReceiptInput,
    ];
}

// The label structure tags and the digest tags share the frame, so they must
// never share a byte.
#[allow(
    clippy::indexing_slicing,
    reason = "a const block; the loop bounds are the lengths"
)]
const _: () = {
    let mut i = 0;
    while i < DigestTag::ALL.len() {
        let mut j = 0;
        while j < crate::label::codec::StructTag::ALL.len() {
            assert!(DigestTag::ALL[i] as u8 != crate::label::codec::StructTag::ALL[j].byte());
            j += 1;
        }
        i += 1;
    }
};

/// An annotator model's identity: the one value by which a verdict, an
/// `AnnotateV1` profile and a model's card name the same model.
///
/// It is the digest, under [`DigestTag::ModelIdentity`], of the model's
/// canonical description. The description, its fields and their order are
/// defined once, in `redeye-model`'s `identity`, which depends on this crate;
/// the value lives here so that `AnnotateV1` can name it without depending
/// on the model's contract.
///
/// # Which constructor is the definition
///
/// The model description's `identity` method, in `redeye-model`, is the
/// definition: it writes a validated description in its one canonical form
/// and hands those bytes to [`ModelIdentity::of_canonical_description`]. No
/// other route makes one.
///
/// [`ModelIdentity::of_canonical_description`] is that definition's hash
/// step and nothing more: it cannot tell a description's canonical bytes
/// from other bytes, so anything else handed to it gives thirty-two bytes
/// that are no model's identity.
///
/// [`ModelIdentity::from_unverified_bytes`] defines nothing. A value read
/// from a message or a file is a claim, and it is the model's only where it
/// equals the identity recomputed from a description.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelIdentity(DigestBytes);

impl ModelIdentity {
    /// The hash step of the definition:
    /// `tagged(DigestTag::ModelIdentity, description)`, where `description`
    /// is a model description's canonical bytes and nothing else.
    #[must_use]
    pub fn of_canonical_description(description: &[u8]) -> ModelIdentity {
        ModelIdentity(tagged(DigestTag::ModelIdentity, description))
    }

    /// An identity as a message or a file carries it: a claim, compared and
    /// never trusted for what it says.
    #[must_use]
    pub const fn from_unverified_bytes(bytes: DigestBytes) -> ModelIdentity {
        ModelIdentity(bytes)
    }

    /// The identity's bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &DigestBytes {
        &self.0
    }
}

/// The digest of `body` under `tag`: the [`crate::hash`] frame's digest of
/// the tag byte followed by `body`, streamed, so `body` is never copied.
#[must_use]
pub fn tagged(tag: DigestTag, body: &[u8]) -> DigestBytes {
    let declared = u64::try_from(body.len())
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut framed = FramedDigest::new(FRAME_VERSION, declared);
    // The declaration came from the slice itself, so neither update nor the
    // finish can disagree with it.
    let _ = framed.update(&[tag as u8]);
    let _ = framed.update(body);
    framed.finalize().unwrap_or([0; 32])
}

/// An encoder.
#[derive(Debug, Default)]
pub struct Out(Vec<u8>);

impl Out {
    /// An empty encoder.
    #[must_use]
    pub fn new() -> Out {
        Out(Vec::new())
    }
    /// The bytes so far.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }
    /// The bytes.
    #[must_use]
    pub fn into_vec(self) -> Vec<u8> {
        self.0
    }
    /// How many bytes so far.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }
    /// Whether nothing is written yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// One byte.
    pub fn u8(&mut self, value: u8) -> &mut Out {
        self.0.push(value);
        self
    }
    /// Two bytes, little-endian.
    pub fn u16(&mut self, value: u16) -> &mut Out {
        self.0.extend_from_slice(&value.to_le_bytes());
        self
    }
    /// Four bytes, little-endian.
    pub fn u32(&mut self, value: u32) -> &mut Out {
        self.0.extend_from_slice(&value.to_le_bytes());
        self
    }
    /// Eight bytes, little-endian.
    pub fn u64(&mut self, value: u64) -> &mut Out {
        self.0.extend_from_slice(&value.to_le_bytes());
        self
    }
    /// Sixteen bytes, little-endian.
    pub fn u128(&mut self, value: u128) -> &mut Out {
        self.0.extend_from_slice(&value.to_le_bytes());
        self
    }
    /// A digest, as is.
    pub fn digest(&mut self, value: &DigestBytes) -> &mut Out {
        self.0.extend_from_slice(value);
        self
    }
    /// A byte string behind a two-byte length. A caller bounds it first;
    /// past `u16::MAX` the length is written saturated and the reader
    /// refuses it as torn.
    pub fn bytes(&mut self, value: &[u8]) -> &mut Out {
        self.u16(u16::try_from(value.len()).unwrap_or(u16::MAX));
        self.0.extend_from_slice(value);
        self
    }
    /// A count behind two bytes.
    pub fn count(&mut self, value: usize) -> &mut Out {
        self.u16(u16::try_from(value).unwrap_or(u16::MAX))
    }
}

/// A decoder over borrowed bytes.
#[derive(Debug)]
pub struct In<'a>(&'a [u8]);

impl<'a> In<'a> {
    /// Read `bytes`.
    #[must_use]
    pub fn new(bytes: &'a [u8]) -> In<'a> {
        In(bytes)
    }
    /// The next `len` bytes.
    ///
    /// # Errors
    ///
    /// [`WireError::Torn`] if fewer remain.
    pub fn take(&mut self, len: usize) -> Result<&'a [u8], WireError> {
        let Some((head, rest)) = self.0.split_at_checked(len) else {
            return Err(WireError::Torn);
        };
        self.0 = rest;
        Ok(head)
    }
    /// One byte.
    ///
    /// # Errors
    ///
    /// [`WireError::Torn`].
    pub fn u8(&mut self) -> Result<u8, WireError> {
        let head = self.take(1)?;
        head.first().copied().ok_or(WireError::Torn)
    }
    /// Two bytes, little-endian.
    ///
    /// # Errors
    ///
    /// [`WireError::Torn`].
    pub fn u16(&mut self) -> Result<u16, WireError> {
        let head = self.take(2)?;
        let array: [u8; 2] = head.try_into().map_err(|_| WireError::Torn)?;
        Ok(u16::from_le_bytes(array))
    }
    /// Four bytes, little-endian.
    ///
    /// # Errors
    ///
    /// [`WireError::Torn`].
    pub fn u32(&mut self) -> Result<u32, WireError> {
        let head = self.take(4)?;
        let array: [u8; 4] = head.try_into().map_err(|_| WireError::Torn)?;
        Ok(u32::from_le_bytes(array))
    }
    /// Eight bytes, little-endian.
    ///
    /// # Errors
    ///
    /// [`WireError::Torn`].
    pub fn u64(&mut self) -> Result<u64, WireError> {
        let head = self.take(8)?;
        let array: [u8; 8] = head.try_into().map_err(|_| WireError::Torn)?;
        Ok(u64::from_le_bytes(array))
    }
    /// Sixteen bytes, little-endian.
    ///
    /// # Errors
    ///
    /// [`WireError::Torn`].
    pub fn u128(&mut self) -> Result<u128, WireError> {
        let head = self.take(16)?;
        let array: [u8; 16] = head.try_into().map_err(|_| WireError::Torn)?;
        Ok(u128::from_le_bytes(array))
    }
    /// A digest.
    ///
    /// # Errors
    ///
    /// [`WireError::Torn`].
    pub fn digest(&mut self) -> Result<DigestBytes, WireError> {
        let head = self.take(32)?;
        head.try_into().map_err(|_| WireError::Torn)
    }
    /// A byte string no longer than `max`, judged before it is taken.
    ///
    /// # Errors
    ///
    /// [`WireError::Bound`] past `max`; [`WireError::Torn`] if short.
    pub fn bytes(&mut self, max: usize) -> Result<&'a [u8], WireError> {
        let len = usize::from(self.u16()?);
        if len > max {
            return Err(WireError::Bound);
        }
        self.take(len)
    }
    /// A count no larger than `max`, judged before anything is allocated
    /// from it.
    ///
    /// # Errors
    ///
    /// [`WireError::Bound`] past `max`; [`WireError::Torn`] if short.
    pub fn count(&mut self, max: usize) -> Result<usize, WireError> {
        let count = usize::from(self.u16()?);
        if count > max {
            return Err(WireError::Bound);
        }
        Ok(count)
    }
    /// A boolean, one byte, zero or one.
    ///
    /// # Errors
    ///
    /// [`WireError::Reserved`] for any other byte.
    pub fn bool(&mut self) -> Result<bool, WireError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(WireError::Reserved),
        }
    }
    /// Whether every byte has been read.
    ///
    /// # Errors
    ///
    /// [`WireError::Trailing`] if any remain.
    pub fn finish(self) -> Result<(), WireError> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(WireError::Trailing)
        }
    }
    /// How many bytes remain.
    #[must_use]
    pub fn remaining(&self) -> usize {
        self.0.len()
    }
}
