//! Redeye's digests: BLAKE3-256 in one domain-separated frame, and SHA-256.
//!
//! # The frame
//!
//! Every Redeye content digest (a policy's bytes, a facet, an action, a
//! model's identity, a label's provenance root) is BLAKE3-256 over exactly
//!
//! ```text
//! ascii(FRAME_CONTEXT) || 0x00 || version:u16le || len:u64le || bytes
//! ```
//!
//! where `len` is the length of `bytes` alone and [`FRAME_CONTEXT`] is
//! `"REDEYE-CONTENT-V1"`. Concatenating variable fields without this wrapper
//! is never done: the context separates Redeye's digests from every other
//! system's, the version separates formats, and the length prefix makes the
//! boundary between the header and the payload unambiguous. Inside the frame
//! every structure opens its payload with a one-byte tag of its own
//! ([`crate::wire::DigestTag`], [`crate::label`]'s structure tags), so no two
//! structures' bytes can share a digest.
//!
//! # Streaming
//!
//! The length goes in *before* the payload, so a caller hashing a large
//! payload must declare its length first. [`FramedDigest`] takes that
//! declaration and refuses to finalize if the caller wrote a different number
//! of bytes: a digest whose frame says one length and whose payload is another
//! is a digest over a claim that was never true.
//!
//! # SHA-256
//!
//! [`sha256()`] is plain FIPS 180-4 SHA-256 with no frame. It checks downloaded
//! files (model weight shards against their `SHA256SUMS`), where the digest is
//! the one every other tool computes.
//!
//! ```
//! use redeye_core::hash::{FRAME_CONTEXT, FramedDigest, digest};
//!
//! assert_eq!(FRAME_CONTEXT, "REDEYE-CONTENT-V1");
//! let whole = digest(1, b"redeye");
//! let mut framed = FramedDigest::new(1, 6);
//! framed.update(b"red").unwrap();
//! framed.update(b"eye").unwrap();
//! assert_eq!(framed.finalize().unwrap(), whole);
//! ```

pub mod blake3;
pub mod sha256;

pub use sha256::{Sha256, sha256};

use blake3::{Hasher, OUT_LEN};

/// The domain-separation context of every Redeye content digest.
pub const FRAME_CONTEXT: &str = "REDEYE-CONTENT-V1";

/// The frame version every structure in this crate digests at.
pub const FRAME_VERSION: u16 = 1;

/// A 32-byte digest.
pub type DigestBytes = [u8; OUT_LEN];

// The context is ASCII with no NUL: the NUL that follows it separates it from
// the version only if the context holds none.
#[allow(
    clippy::indexing_slicing,
    reason = "a const block; the loop bound is the length"
)]
const _: () = {
    let bytes = FRAME_CONTEXT.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        assert!(byte != 0 && byte.is_ascii(), "a frame context byte");
        index += 1;
    }
};

/// Why a framed digest could not be finalized or extended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HashError {
    /// More payload was written than the frame declared.
    Overrun,
    /// Less payload was written than the frame declared.
    Short,
}

impl HashError {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            HashError::Overrun => "digest-overrun",
            HashError::Short => "digest-short",
        }
    }
}

impl core::fmt::Display for HashError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

/// Digest `bytes` at frame `version` under [`FRAME_CONTEXT`].
///
/// ```
/// use redeye_core::hash::digest;
///
/// let d = digest(1, b"redeye");
/// let hex: String = d.iter().map(|b| format!("{b:02x}")).collect();
/// assert_eq!(hex, "ae4f3c2642c08859c412fe649d0ccd7af5326a2ea0951b91c71cc75aaf307581");
/// ```
#[must_use]
pub fn digest(version: u16, bytes: &[u8]) -> DigestBytes {
    let mut framed = FramedDigest::new(version, u64::try_from(bytes.len()).unwrap_or(u64::MAX));
    // The declaration came from the slice itself, so it cannot disagree.
    let _ = framed.update(bytes);
    framed.finalize().unwrap_or([0; OUT_LEN])
}

/// A digest being taken over a payload that arrives in pieces.
///
/// The frame header is written at construction, because the frame puts the
/// length before the payload.
#[derive(Clone, Debug)]
pub struct FramedDigest {
    hasher: Hasher,
    declared: u64,
    written: u64,
}

impl FramedDigest {
    /// Begin a digest at frame `version` over `declared_len` bytes of payload.
    #[must_use]
    pub fn new(version: u16, declared_len: u64) -> FramedDigest {
        let mut hasher = Hasher::new();
        hasher.update(FRAME_CONTEXT.as_bytes());
        hasher.update(&[0x00]);
        hasher.update(&version.to_le_bytes());
        hasher.update(&declared_len.to_le_bytes());
        FramedDigest {
            hasher,
            declared: declared_len,
            written: 0,
        }
    }

    /// Add payload bytes.
    ///
    /// # Errors
    ///
    /// [`HashError::Overrun`] if this would write more than the declared
    /// length; nothing is written then.
    pub fn update(&mut self, bytes: &[u8]) -> Result<(), HashError> {
        let next = u64::try_from(bytes.len())
            .ok()
            .and_then(|len| self.written.checked_add(len))
            .ok_or(HashError::Overrun)?;
        if next > self.declared {
            return Err(HashError::Overrun);
        }
        self.hasher.update(bytes);
        self.written = next;
        Ok(())
    }

    /// Finish, if the payload was the length that was declared.
    ///
    /// # Errors
    ///
    /// [`HashError::Short`] if fewer bytes arrived than were declared.
    pub fn finalize(self) -> Result<DigestBytes, HashError> {
        if self.written != self.declared {
            return Err(HashError::Short);
        }
        Ok(self.hasher.finalize())
    }

    /// Bytes still owed before this digest can be finalized.
    #[must_use]
    pub const fn remaining(&self) -> u64 {
        self.declared.saturating_sub(self.written)
    }
}

/// Lowercase hexadecimal for a digest, as test vectors and audit lines print
/// it.
#[must_use]
pub fn hex(digest: &DigestBytes) -> [u8; 64] {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0_u8; 64];
    for (pair, byte) in out.as_chunks_mut::<2>().0.iter_mut().zip(digest) {
        let digit = |nibble: u8| DIGITS.get(usize::from(nibble)).copied().unwrap_or(b'0');
        *pair = [digit(byte >> 4), digit(byte & 0x0f)];
    }
    out
}
