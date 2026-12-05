//! The canonical digest encodings for labels.
//!
//! Every label digest is taken in the crate's one frame
//! ([`crate::hash::FRAME_CONTEXT`], version 1) with a one-byte [`StructTag`]
//! opening the payload. The structure tags are numbered from 1 and are
//! disjoint from [`crate::wire::DigestTag`]'s bytes, so a label digest can
//! never equal any other structure's digest: the frame fixes the length and
//! the first byte differs.

use crate::hash::{DigestBytes, FRAME_VERSION, FramedDigest, digest};

/// Which label structure a preimage is for.
///
/// Numbered from 1: zero is what a zeroed buffer gives, and it must not name
/// a structure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum StructTag {
    /// A provenance DAG node.
    ProvenanceNode = 1,
    /// A disclosure set.
    DisclosureSet = 2,
    /// The confidentiality half of a label.
    ConfidentialityPolicy = 3,
}

impl StructTag {
    /// Every tag the label module defines.
    pub const ALL: [StructTag; 3] = [
        StructTag::ProvenanceNode,
        StructTag::DisclosureSet,
        StructTag::ConfidentialityPolicy,
    ];

    /// The byte that opens the framed payload.
    #[must_use]
    pub const fn byte(self) -> u8 {
        self as u8
    }
}

/// A tagged digest whose body arrives in pieces: the tag, then each piece,
/// and nothing allocated.
///
/// The length is declared first, as the frame puts it first. A caller that
/// wrote another number of bytes gets the all-zero digest, and the label
/// vectors pin every caller's bytes.
pub(crate) struct Tagged(FramedDigest);

impl Tagged {
    /// Begin the digest of a `body_len`-byte body as `tag`.
    pub(crate) fn new(tag: StructTag, body_len: usize) -> Tagged {
        let framed_len = u64::try_from(body_len)
            .unwrap_or(u64::MAX)
            .saturating_add(1);
        let mut framed = FramedDigest::new(FRAME_VERSION, framed_len);
        // One byte of a declared length of at least one: it fits.
        let _ = framed.update(&[tag.byte()]);
        Tagged(framed)
    }

    /// Write the next piece of the body.
    pub(crate) fn put(&mut self, bytes: &[u8]) -> &mut Tagged {
        // A piece past the declared length is refused here, and `finish` then
        // finds the body short.
        let _ = self.0.update(bytes);
        self
    }

    /// The digest.
    pub(crate) fn finish(self) -> DigestBytes {
        self.0.finalize().unwrap_or([0; 32])
    }
}

/// A fixed-size preimage on the stack: the tag, then exactly `N - 1` body
/// bytes, digested in one piece.
///
/// All `N` bytes are digested whatever was written: writes past `N` are
/// dropped and bytes never written stay zero, so a width that disagreed with
/// its writes would change the digest either way, and the vectors pin every
/// caller's.
pub(crate) struct Preimage<const N: usize> {
    bytes: [u8; N],
    at: usize,
}

impl<const N: usize> Preimage<N> {
    /// Begin a preimage for `tag`.
    pub(crate) fn new(tag: StructTag) -> Preimage<N> {
        let mut preimage = Preimage {
            bytes: [0; N],
            at: 0,
        };
        preimage.u8(tag.byte());
        preimage
    }

    /// Write fixed-width bytes.
    pub(crate) fn fixed(&mut self, bytes: &[u8]) -> &mut Preimage<N> {
        let end = self.at.saturating_add(bytes.len());
        if let Some(slot) = self.bytes.get_mut(self.at..end) {
            slot.copy_from_slice(bytes);
            self.at = end;
        }
        self
    }

    /// Write a byte.
    pub(crate) fn u8(&mut self, value: u8) -> &mut Preimage<N> {
        self.fixed(&[value])
    }

    /// Write a little-endian `u32`.
    pub(crate) fn u32(&mut self, value: u32) -> &mut Preimage<N> {
        self.fixed(&value.to_le_bytes())
    }

    /// Write a little-endian `u64`.
    pub(crate) fn u64(&mut self, value: u64) -> &mut Preimage<N> {
        self.fixed(&value.to_le_bytes())
    }

    /// The digest of all `N` bytes, the tag first.
    pub(crate) fn digest(&self) -> DigestBytes {
        digest(FRAME_VERSION, &self.bytes)
    }
}
