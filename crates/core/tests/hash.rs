//! The digests: BLAKE3 against the BLAKE3 team's published vectors, the
//! `"REDEYE-CONTENT-V1"` frame against its byte layout and its regenerated
//! vectors, and SHA-256 against FIPS 180-4 examples and Python `hashlib`.
//!
//! `data/blake3-test-vectors-1.8.2.json` is the BLAKE3 repository's
//! `test_vectors/test_vectors.json` at tag 1.8.2, byte for byte (SHA-256
//! `dcb91ea8accc77e6d6e632af7cdc1a99a9f3ae78cf648da595c7d064db32f624`; the
//! BLAKE3 project's terms are CC0-1.0, Apache-2.0, or Apache-2.0 with the
//! LLVM exception). Each case is an input of `input_len` bytes `0, 1, ...,
//! 250, 0, 1, ...`; the first 32 bytes of its `hash` field are the digest.
//! Keyed, key-derivation and extended outputs are not read.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test reports by panicking"
)]

use redeye_core::hash::blake3::Hasher;
use redeye_core::hash::{
    FRAME_CONTEXT, FRAME_VERSION, FramedDigest, HashError, Sha256, digest, hex, sha256,
};
use redeye_core::wire::{DigestTag, tagged};

const VECTORS: &str = include_str!("data/blake3-test-vectors-1.8.2.json");

/// Every case's input length and digest, in file order.
fn cases() -> Vec<(usize, [u8; 32])> {
    let mut cases = Vec::new();
    let mut rest = VECTORS;
    while let Some(at) = rest.find("\"input_len\": ") {
        rest = &rest[at + "\"input_len\": ".len()..];
        let end = rest.find(',').expect("a comma after input_len");
        let len: usize = rest[..end].trim().parse().expect("input_len");
        let at = rest.find("\"hash\": \"").expect("a hash field");
        let hex = &rest[at + "\"hash\": \"".len()..][..64];
        cases.push((len, unhex(hex)));
    }
    assert_eq!(cases.len(), 35, "the 1.8.2 file has 35 cases");
    cases
}

fn unhex(hex: &str) -> [u8; 32] {
    let mut out = [0; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex");
    }
    out
}

fn input(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i % 251) as u8).collect()
}

fn text(digest: &[u8; 32]) -> String {
    String::from_utf8(hex(digest).to_vec()).unwrap()
}

/// Piece lengths that cross every block, chunk and subtree edge at changing
/// offsets: BLAKE3's 64-byte block and 1 KiB chunk.
const PIECES: [usize; 7] = [1, 63, 64, 65, 1023, 1025, 4096 + 7];

#[test]
fn every_published_blake3_hash_whole_and_in_pieces() {
    for (len, want) in cases() {
        let data = input(len);
        assert_eq!(Hasher::hash(&data), want, "len {len} whole");
        for piece in PIECES {
            let mut hasher = Hasher::new();
            for chunk in data.chunks(piece) {
                hasher.update(chunk);
            }
            assert_eq!(hasher.finalize(), want, "len {len} in pieces of {piece}");
        }
    }
}

#[test]
fn finalize_leaves_the_hasher_usable() {
    let data = input(3000);
    let mut hasher = Hasher::new();
    hasher.update(&data[..1500]);
    assert_eq!(hasher.finalize(), Hasher::hash(&data[..1500]));
    hasher.update(&data[1500..]);
    assert_eq!(hasher.finalize(), Hasher::hash(&data));
}

/// The frame, written out byte by byte and hashed with plain BLAKE3, is what
/// `digest` and `FramedDigest` give.
#[test]
fn the_frame_is_its_byte_layout() {
    assert_eq!(FRAME_CONTEXT, "REDEYE-CONTENT-V1");
    assert_eq!(FRAME_VERSION, 1);
    for len in [0_usize, 1, 6, 63, 64, 65, 1024, 1025, 5000] {
        let payload = input(len);
        let mut frame = Vec::new();
        frame.extend_from_slice(b"REDEYE-CONTENT-V1");
        frame.push(0);
        frame.extend_from_slice(&7_u16.to_le_bytes());
        frame.extend_from_slice(&(len as u64).to_le_bytes());
        frame.extend_from_slice(&payload);
        let want = Hasher::hash(&frame);
        assert_eq!(digest(7, &payload), want, "len {len}");
        for piece in PIECES {
            let mut framed = FramedDigest::new(7, len as u64);
            for chunk in payload.chunks(piece) {
                framed.update(chunk).unwrap();
            }
            assert_eq!(framed.remaining(), 0);
            assert_eq!(framed.finalize().unwrap(), want, "len {len} pieces {piece}");
        }
    }
}

/// The frame's regenerated vectors: any change to the context, the version
/// layout or BLAKE3 moves them.
#[test]
fn the_frame_vectors_are_frozen() {
    assert_eq!(
        text(&digest(1, b"")),
        "c9d22c627be96d390c3948602e7d27af06ec38e3d14efbb9771ac60c3887a9dc"
    );
    assert_eq!(
        text(&digest(1, b"redeye")),
        "ae4f3c2642c08859c412fe649d0ccd7af5326a2ea0951b91c71cc75aaf307581"
    );
    assert_eq!(
        text(&tagged(DigestTag::PolicySource, b"[policy]\n")),
        "c6f6459fbaa7c2682e3243b76cbdd9df19fd077e28e69eee3948ffba30ffcf0a"
    );
}

#[test]
fn a_frame_refuses_an_overrun_and_a_short_payload() {
    let mut framed = FramedDigest::new(1, 4);
    assert_eq!(framed.update(b"abc"), Ok(()));
    assert_eq!(framed.remaining(), 1);
    assert_eq!(framed.update(b"de"), Err(HashError::Overrun));
    assert_eq!(framed.remaining(), 1, "a refused piece writes nothing");
    assert_eq!(framed.clone().finalize(), Err(HashError::Short));
    framed.update(b"d").unwrap();
    assert_eq!(framed.finalize().unwrap(), digest(1, b"abcd"));
    assert_eq!(HashError::Overrun.name(), "digest-overrun");
    assert_eq!(HashError::Short.to_string(), "digest-short");
}

/// Distinct tags over the same body never share a digest.
#[test]
fn tags_separate_structures() {
    let body = b"the same body";
    let a = tagged(DigestTag::PolicySource, body);
    let b = tagged(DigestTag::PolicyIr, body);
    assert_ne!(a, b);
    let mut framed = Vec::new();
    framed.push(DigestTag::PolicySource as u8);
    framed.extend_from_slice(body);
    assert_eq!(a, digest(1, &framed));
}

/// FIPS 180-4's examples, and boundary lengths around the 56- and 64-byte
/// padding edges whose digests Python's `hashlib.sha256` gave over the same
/// `0, 1, ..., 250, 0, ...` input.
#[test]
fn sha256_matches_fips_180_4_and_hashlib() {
    let examples: [(&[u8], &str); 3] = [
        (
            b"",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            b"abc",
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
    ];
    for (data, want) in examples {
        assert_eq!(text(&sha256(data)), want);
    }
    let boundaries = [
        (
            0,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            1,
            "6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d",
        ),
        (
            55,
            "463eb28e72f82e0a96c0a4cc53690c571281131f672aa229e0d45ae59b598b59",
        ),
        (
            56,
            "da2ae4d6b36748f2a318f23e7ab1dfdf45acdc9d049bd80e59de82a60895f562",
        ),
        (
            63,
            "29af2686fd53374a36b0846694cc342177e428d1647515f078784d69cdb9e488",
        ),
        (
            64,
            "fdeab9acf3710362bd2658cdc9a29e8f9c757fcf9811603a8c447cd1d9151108",
        ),
        (
            65,
            "4bfd2c8b6f1eec7a2afeb48b934ee4b2694182027e6d0fc075074f2fabb31781",
        ),
        (
            119,
            "da18797ed7c3a777f0847f429724a2d8cd5138e6ed2895c3fa1a6d39d18f7ec6",
        ),
        (
            120,
            "f52b23db1fbb6ded89ef42a23ce0c8922c45f25c50b568a93bf1c075420bbb7c",
        ),
        (
            127,
            "92ca0fa6651ee2f97b884b7246a562fa71250fedefe5ebf270d31c546bfea976",
        ),
        (
            128,
            "471fb943aa23c511f6f72f8d1652d9c880cfa392ad80503120547703e56a2be5",
        ),
        (
            1000,
            "4e4c294b331f7a2099a379bec34b9f9fc03dc46ab465d998f4d683da53487e6d",
        ),
    ];
    for (len, want) in boundaries {
        let data = input(len);
        assert_eq!(text(&sha256(&data)), want, "len {len}");
        for piece in [1, 3, 55, 64, 65] {
            let mut hasher = Sha256::new();
            for chunk in data.chunks(piece) {
                hasher.update(chunk);
            }
            assert_eq!(text(&hasher.finalize()), want, "len {len} pieces {piece}");
        }
    }
    let million = vec![b'a'; 1_000_000];
    assert_eq!(
        text(&sha256(&million)),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
}
