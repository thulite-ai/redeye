//! Comprehensive parity, golden-vector, tamper-resistance, UTF-8/`OffsetMap`
//! adapter, and restrict-only policy integration tests for
//! [`redeye_core::dialogue_proof`].

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "integration test assertions and mutation loops"
)]

use redeye_core::dialogue_proof::{
    Act, Actor, ByteSpan, CONTENT_DOMAIN, CodepointEvent, CodepointSpan, DIGEST_LEN, DialogueEvent,
    DialogueProofV1, ExpectedSession, MAX_EVENTS, MAX_PROOF_BYTES, MAX_UTTERANCE_BYTES,
    OffsetMapEntry, PROOF_DOMAIN, PROOF_VERSION_V1, PolicyCode, ProofError, ProofInput, Reason,
    SavedPriceState, Utf8SpanIndex, build_proof, build_proof_from_codepoint_events,
    compute_proof_sha256, content_sha256, decode_proof, encode_proof, enforce_restrict_only,
    enforce_restrict_only_typed, fold_events, hex_decode, hex_decode_32, hex_string,
    is_utf8_char_boundary, offset_map_entries_from_prepass, project_offset_map_span,
    project_prepass_offset_map_span, project_prepassed_span, sha256, validate_utf8_byte_span,
    verify_proof,
};
use redeye_core::prepass::{Prepass, prepass};

// ---------------------------------------------------------------------------
// Pinned Golden Vectors (bit-exact V1 / V2 / V3 parity)
// ---------------------------------------------------------------------------

const GOLDEN_V1_UTTERANCE: &str = "I choose Alder. Please quote the price.";
const GOLDEN_V1_CONTENT_SHA256: &str =
    "53122e3ec9859c2a6d275562819d3065271ce958d2cfeabac65ab476eb2f076f";
const GOLDEN_V1_PROOF_SHA256: &str =
    "43973786c0178b7b8c5d3f023bfadae67b9976a66d8077ae4d83e16941a190e0";
const GOLDEN_V1_WIRE_LEN: usize = 183;
const GOLDEN_V1_WIRE_HEX: &str = "5245444559452d4449414c4f4755452d50524f4f462d56310001000000000000002a00000000000003e90000000300000000000009c453122e3ec9859c2a6d275562819d3065271ce958d2cfeabac65ab476eb2f076f000f6465706f742d616e642d707269636500020005416c6465720005426972636800020201000000090000000e010005416c64657202040000001000000027000143973786c0178b7b8c5d3f023bfadae67b9976a66d8077ae4d83e16941a190e0";

const GOLDEN_V2_UTTERANCE: &str = "Maya wrote “Use Birch — fast route.” I agree; price it.";
const GOLDEN_V2_CONTENT_SHA256: &str =
    "9bc0a3514e2d0d7c0214c27b2ecd85939e7bba8d4da26255bec7c2915de54822";
const GOLDEN_V2_PROOF_SHA256: &str =
    "983f5df88aecd9ad935b7256052818469ebe1ea23bc9860103440eddb47713d4";
const GOLDEN_V2_WIRE_LEN: usize = 194;
const GOLDEN_V2_WIRE_HEX: &str = "5245444559452d4449414c4f4755452d50524f4f462d56310001000000000000004d00000000000007d20000000500000000000013879bc0a3514e2d0d7c0214c27b2ecd85939e7bba8d4da26255bec7c2915de54822000f6465706f742d616e642d707269636500020005416c64657200054269726368000301010000001200000017010005426972636802020000002b00000032000204000000340000003d0001983f5df88aecd9ad935b7256052818469ebe1ea23bc9860103440eddb47713d4";

const GOLDEN_V3_UTTERANCE: &str = "Alder first, quote it. Actually switch to Birch.";
const GOLDEN_V3_CONTENT_SHA256: &str =
    "99d2830ab846bf7ff0557230ad668647c07d15df201692de126f80a496a50efd";
const GOLDEN_V3_PROOF_SHA256: &str =
    "ebea042ec06776fbbd1da6a6966d2159bbb395f668d9775865a14900c342f241";
const GOLDEN_V3_WIRE_LEN: usize = 201;
const GOLDEN_V3_WIRE_HEX: &str = "5245444559452d4449414c4f4755452d50524f4f462d5631000100000000000000630000000000000bbb00000009000000000000226099d2830ab846bf7ff0557230ad668647c07d15df201692de126f80a496a50efd000f6465706f742d616e642d707269636500020005416c64657200054269726368000302010000000000000005010005416c64657202040000000d000000150002010000002a0000002f010005426972636803ebea042ec06776fbbd1da6a6966d2159bbb395f668d9775865a14900c342f241";

// ---------------------------------------------------------------------------
// Helpers for Crafting Forged Wire Payloads
// ---------------------------------------------------------------------------

struct RawEvent<'a> {
    actor: u8,
    act: u8,
    b_start: u32,
    b_end: u32,
    has_choice: u8,
    choice: Option<&'a [u8]>,
}

#[allow(
    clippy::too_many_arguments,
    reason = "test helper matching the wire header fields"
)]
fn manual_wire_payload(
    version: u8,
    session_id: u64,
    turn_id: u64,
    revision: u32,
    budget_cents: u64,
    content_digest: [u8; 32],
    prompt_id: &[u8],
    menu: &[&[u8]],
    events: &[RawEvent<'_>],
    reason_code: u8,
) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.push(version);
    payload.extend_from_slice(&session_id.to_be_bytes());
    payload.extend_from_slice(&turn_id.to_be_bytes());
    payload.extend_from_slice(&revision.to_be_bytes());
    payload.extend_from_slice(&budget_cents.to_be_bytes());
    payload.extend_from_slice(&content_digest);
    payload.extend_from_slice(&u16::try_from(prompt_id.len()).unwrap().to_be_bytes());
    payload.extend_from_slice(prompt_id);
    payload.extend_from_slice(&u16::try_from(menu.len()).unwrap().to_be_bytes());
    for item in menu {
        payload.extend_from_slice(&u16::try_from(item.len()).unwrap().to_be_bytes());
        payload.extend_from_slice(item);
    }
    payload.extend_from_slice(&u16::try_from(events.len()).unwrap().to_be_bytes());
    for ev in events {
        payload.push(ev.actor);
        payload.push(ev.act);
        payload.extend_from_slice(&ev.b_start.to_be_bytes());
        payload.extend_from_slice(&ev.b_end.to_be_bytes());
        payload.push(ev.has_choice);
        if let Some(choice) = ev.choice {
            payload.extend_from_slice(&u16::try_from(choice.len()).unwrap().to_be_bytes());
            payload.extend_from_slice(choice);
        }
    }
    payload.push(reason_code);

    let mut wire = Vec::with_capacity(PROOF_DOMAIN.len() + payload.len() + DIGEST_LEN);
    wire.extend_from_slice(PROOF_DOMAIN);
    wire.extend_from_slice(&payload);
    wire.extend_from_slice(&compute_proof_sha256(&payload));
    wire
}

fn cp_span_of(text: &str, needle: &str) -> (usize, usize) {
    let byte_idx = text.find(needle).expect("needle present");
    let cp_start = text[..byte_idx].chars().count();
    let cp_len = needle.chars().count();
    (cp_start, cp_start + cp_len)
}

fn b64(text: &str) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in text.as_bytes().chunks(3) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0_u32, |n, (i, &b)| n | (u32::from(b) << (16 - 8 * i)));
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(char::from(ALPHABET[((n >> (18 - 6 * i)) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn build_golden_v1() -> DialogueProofV1 {
    build_proof(
        42,
        1001,
        3,
        2500,
        GOLDEN_V1_UTTERANCE.as_bytes(),
        &["Alder", "Birch"],
        "depot-and-price",
        &[
            DialogueEvent::new(
                Actor::Customer,
                Act::Choose,
                ByteSpan::new(9, 14),
                Some(String::from("Alder")),
            ),
            DialogueEvent::new(Actor::Customer, Act::Request, ByteSpan::new(16, 39), None),
        ],
    )
    .unwrap()
}

fn build_golden_v2() -> DialogueProofV1 {
    let (b0, b1) = cp_span_of(GOLDEN_V2_UTTERANCE, "Birch");
    let (a0, a1) = cp_span_of(GOLDEN_V2_UTTERANCE, "I agree");
    let (p0, p1) = cp_span_of(GOLDEN_V2_UTTERANCE, "price it.");
    build_proof_from_codepoint_events(
        77,
        2002,
        5,
        4999,
        GOLDEN_V2_UTTERANCE,
        &["Alder", "Birch"],
        "depot-and-price",
        &[
            CodepointEvent::new(Actor::Other, Act::Choose, b0, b1, Some("Birch")),
            CodepointEvent::new(Actor::Customer, Act::Adopt, a0, a1, None),
            CodepointEvent::new(Actor::Customer, Act::Request, p0, p1, None),
        ],
    )
    .unwrap()
}

fn build_golden_v3() -> DialogueProofV1 {
    build_proof(
        99,
        3003,
        9,
        8800,
        GOLDEN_V3_UTTERANCE.as_bytes(),
        &["Alder", "Birch"],
        "depot-and-price",
        &[
            DialogueEvent::new(
                Actor::Customer,
                Act::Choose,
                ByteSpan::new(0, 5),
                Some(String::from("Alder")),
            ),
            DialogueEvent::new(Actor::Customer, Act::Request, ByteSpan::new(13, 21), None),
            DialogueEvent::new(
                Actor::Customer,
                Act::Choose,
                ByteSpan::new(42, 47),
                Some(String::from("Birch")),
            ),
        ],
    )
    .unwrap()
}

fn v1_expected() -> ExpectedSession {
    ExpectedSession {
        session_id: 42,
        turn_id: 1001,
        revision: 3,
        budget_cents: 2500,
        menu: vec![String::from("Alder"), String::from("Birch")],
        prompt_id: String::from("depot-and-price"),
    }
}

// ---------------------------------------------------------------------------
// 1. Golden Vector Bit-for-Bit Parity & Boundary Tests
// ---------------------------------------------------------------------------

#[test]
fn golden_v1_exact_hex_digests_and_roundtrip() {
    let proof = build_golden_v1();
    let wire = encode_proof(&proof).unwrap();

    // Independent first-principles SHA-256 check.
    let mut c_frame = Vec::new();
    c_frame.extend_from_slice(CONTENT_DOMAIN);
    c_frame.extend_from_slice(&(GOLDEN_V1_UTTERANCE.len() as u64).to_be_bytes());
    c_frame.extend_from_slice(GOLDEN_V1_UTTERANCE.as_bytes());
    let spec_content_sha = sha256(&c_frame);
    assert_eq!(proof.content_sha256(), &spec_content_sha);
    assert_eq!(hex_string(proof.content_sha256()), GOLDEN_V1_CONTENT_SHA256);

    assert_eq!(&wire[..25], PROOF_DOMAIN);
    let payload = &wire[25..wire.len() - 32];
    let mut p_frame = Vec::new();
    p_frame.extend_from_slice(PROOF_DOMAIN);
    p_frame.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    p_frame.extend_from_slice(payload);
    let spec_proof_sha = sha256(&p_frame);
    assert_eq!(&wire[wire.len() - 32..], &spec_proof_sha);
    assert_eq!(proof.proof_sha256, spec_proof_sha);
    assert_eq!(hex_string(&proof.proof_sha256), GOLDEN_V1_PROOF_SHA256);

    assert_eq!(wire.len(), GOLDEN_V1_WIRE_LEN);
    assert_eq!(hex_string(&wire), GOLDEN_V1_WIRE_HEX);
    assert_eq!(wire, hex_decode(GOLDEN_V1_WIRE_HEX).unwrap());
    assert_eq!(proof.reason, Reason::Permitted);

    let decoded = decode_proof(&wire).unwrap();
    assert_eq!(decoded, proof);
    assert_eq!(encode_proof(&decoded).unwrap(), wire);

    let dec = enforce_restrict_only(
        &["Alder", "Birch"],
        false,
        &[("Alder", "expired"), ("Birch", "current")],
        Some(ProofInput::Wire(&wire)),
        GOLDEN_V1_UTTERANCE.as_bytes(),
        &v1_expected(),
    );
    assert!(dec.permitted());
    assert_eq!(dec.code, PolicyCode::Ok);
    assert_eq!(dec.authorized.as_deref(), Some("Alder"));
}

#[test]
fn golden_v2_multibyte_utf8_exact_hex_and_roundtrip() {
    let proof = build_golden_v2();
    let wire = encode_proof(&proof).unwrap();

    assert_eq!(hex_string(proof.content_sha256()), GOLDEN_V2_CONTENT_SHA256);
    assert_eq!(hex_string(&proof.proof_sha256), GOLDEN_V2_PROOF_SHA256);
    assert_eq!(wire.len(), GOLDEN_V2_WIRE_LEN);
    assert_eq!(hex_string(&wire), GOLDEN_V2_WIRE_HEX);

    let idx = Utf8SpanIndex::new(GOLDEN_V2_UTTERANCE.as_bytes()).unwrap();
    assert_eq!(
        idx.slice_text(proof.events[0].span, false).unwrap(),
        "Birch"
    );
    assert_eq!(
        idx.slice_text(proof.events[1].span, false).unwrap(),
        "I agree"
    );
    assert_eq!(
        idx.slice_text(proof.events[2].span, false).unwrap(),
        "price it."
    );
    assert_eq!(proof.events[0].span, ByteSpan::new(18, 23));
    assert_eq!(proof.events[1].span, ByteSpan::new(43, 50));
    assert_eq!(proof.events[2].span, ByteSpan::new(52, 61));

    let decoded = decode_proof(&wire).unwrap();
    assert_eq!(decoded, proof);
    assert_eq!(encode_proof(&decoded).unwrap(), wire);
}

#[test]
fn golden_v3_superseded_exact_hex_and_roundtrip() {
    let proof = build_golden_v3();
    let wire = encode_proof(&proof).unwrap();

    assert_eq!(hex_string(proof.content_sha256()), GOLDEN_V3_CONTENT_SHA256);
    assert_eq!(hex_string(&proof.proof_sha256), GOLDEN_V3_PROOF_SHA256);
    assert_eq!(wire.len(), GOLDEN_V3_WIRE_LEN);
    assert_eq!(hex_string(&wire), GOLDEN_V3_WIRE_HEX);
    assert_eq!(proof.reason, Reason::Superseded);

    let decoded = decode_proof(&wire).unwrap();
    assert_eq!(decoded, proof);
    assert_eq!(encode_proof(&decoded).unwrap(), wire);
}

#[test]
fn zero_events_missing_and_all_eight_reason_codes() {
    let missing_proof = build_proof(
        1,
        2,
        0,
        0,
        b"Just checking in.",
        &["Alder"],
        "depot-and-price",
        &[],
    )
    .unwrap();
    assert_eq!(missing_proof.reason, Reason::Missing);
    let missing_wire = encode_proof(&missing_proof).unwrap();
    assert_eq!(decode_proof(&missing_wire).unwrap(), missing_proof);

    let utt = b"Alder Birch";
    let s0 = ByteSpan::new(0, 5);
    let s1 = ByteSpan::new(6, 11);
    let ev = |act: Act, span: ByteSpan, choice: Option<&str>| {
        DialogueEvent::new(Actor::Customer, act, span, choice.map(String::from))
    };
    let cases: &[(Reason, Vec<DialogueEvent>)] = &[
        (
            Reason::Permitted,
            vec![
                ev(Act::Choose, s0, Some("Alder")),
                ev(Act::Request, s1, None),
            ],
        ),
        (Reason::ChoiceOnly, vec![ev(Act::Choose, s0, Some("Alder"))]),
        (
            Reason::Superseded,
            vec![
                ev(Act::Choose, s0, Some("Alder")),
                ev(Act::Request, s0, None),
                ev(Act::Choose, s1, Some("Birch")),
            ],
        ),
        (
            Reason::Condition,
            vec![
                ev(Act::Choose, s0, Some("Alder")),
                ev(Act::Condition, s1, None),
            ],
        ),
        (
            Reason::Withdraw,
            vec![
                ev(Act::Choose, s0, Some("Alder")),
                ev(Act::Withdraw, s1, None),
            ],
        ),
        (
            Reason::Uncertain,
            vec![
                ev(Act::Choose, s0, Some("Alder")),
                ev(Act::Uncertain, s1, None),
            ],
        ),
        (Reason::Unresolved, vec![ev(Act::Open, s0, None)]),
        (Reason::Missing, vec![]),
    ];

    assert_eq!(cases.len(), Reason::ALL.len());
    for (expected_reason, evs) in cases {
        let p = build_proof(1, 2, 3, 4, utt, &["Alder", "Birch"], "depot-and-price", evs).unwrap();
        assert_eq!(p.reason, *expected_reason);
        let wire = encode_proof(&p).unwrap();
        assert_eq!(decode_proof(&wire).unwrap(), p);
    }
}

#[test]
fn u32_max_and_u64_max_big_endian_boundary_layout() {
    let proof = build_proof(
        u64::MAX,
        0x0102_0304_0506_0708,
        u32::MAX,
        0x1122_3344_5566_7788,
        b"Alder",
        &["Alder"],
        "p",
        &[DialogueEvent::new(
            Actor::Customer,
            Act::Choose,
            ByteSpan::new(0, 5),
            Some(String::from("Alder")),
        )],
    )
    .unwrap();
    let wire = encode_proof(&proof).unwrap();
    assert_eq!(wire[25], 1);
    assert_eq!(&wire[26..34], &[0xff; 8]);
    assert_eq!(&wire[34..42], &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(&wire[42..46], &[0xff; 4]);
    assert_eq!(
        &wire[46..54],
        &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]
    );
    assert_eq!(decode_proof(&wire).unwrap(), proof);
}

// ---------------------------------------------------------------------------
// 2. Exhaustive Single-Bit Flip & Truncation
// ---------------------------------------------------------------------------

#[test]
fn exhaustive_single_bit_flip_v1_1464_flips_all_fail_closed() {
    let wire = encode_proof(&build_golden_v1()).unwrap();
    assert_eq!(wire.len(), 183);
    let exp = v1_expected();
    let mut flip_count = 0_usize;

    for byte_idx in 0..wire.len() {
        for bit in 0_u8..8 {
            let mut mutated = wire.clone();
            mutated[byte_idx] ^= 1_u8 << bit;
            flip_count += 1;

            assert!(
                decode_proof(&mutated).is_err(),
                "V1 bit flip at byte={byte_idx} bit={bit} was accepted"
            );
            let dec = enforce_restrict_only(
                &["Alder", "Birch"],
                false,
                &[("Alder", "expired")],
                Some(ProofInput::Wire(&mutated)),
                GOLDEN_V1_UTTERANCE.as_bytes(),
                &exp,
            );
            assert_eq!(dec.authorized, None);
            assert_ne!(dec.code, PolicyCode::Ok);
        }
    }
    assert_eq!(flip_count, 8 * 183);
}

#[test]
fn exhaustive_single_bit_flip_v2_multibyte_all_fail_closed() {
    let wire = encode_proof(&build_golden_v2()).unwrap();
    assert_eq!(wire.len(), 194);
    let mut flip_count = 0_usize;
    for byte_idx in 0..wire.len() {
        for bit in 0_u8..8 {
            let mut mutated = wire.clone();
            mutated[byte_idx] ^= 1_u8 << bit;
            flip_count += 1;
            assert!(
                decode_proof(&mutated).is_err(),
                "V2 bit flip at byte={byte_idx} bit={bit} was accepted"
            );
        }
    }
    assert_eq!(flip_count, 8 * 194);
}

#[test]
fn exhaustive_truncation_every_prefix_0_to_183_fails_closed() {
    let wire = encode_proof(&build_golden_v1()).unwrap();
    assert_eq!(wire.len(), 183);
    let exp = v1_expected();

    for cut in 0..wire.len() {
        let trunc = &wire[..cut];
        let err = decode_proof(trunc).unwrap_err();
        assert!(
            matches!(err, ProofError::ProofTruncated | ProofError::ProofBadDomain),
            "unexpected error at cut={cut}: {err}"
        );
        let dec = enforce_restrict_only(
            &["Alder", "Birch"],
            false,
            &[("Alder", "expired")],
            Some(ProofInput::Wire(trunc)),
            GOLDEN_V1_UTTERANCE.as_bytes(),
            &exp,
        );
        assert_eq!(dec.authorized, None);
        assert_ne!(dec.code, PolicyCode::Ok);
    }
}

#[test]
fn trailing_garbage_bytes_rejected() {
    let wire = encode_proof(&build_golden_v1()).unwrap();
    let exp = v1_expected();
    for suffix in [&[0x00_u8][..], &[0xff_u8][..], b"trailing-garbage"] {
        let mut with_tail = wire.clone();
        with_tail.extend_from_slice(suffix);
        assert_eq!(
            decode_proof(&with_tail),
            Err(ProofError::ProofTrailingBytes)
        );

        let dec = enforce_restrict_only(
            &["Alder", "Birch"],
            false,
            &[("Alder", "expired")],
            Some(ProofInput::Wire(&with_tail)),
            GOLDEN_V1_UTTERANCE.as_bytes(),
            &exp,
        );
        assert_eq!(dec.authorized, None);
        assert_eq!(dec.code, PolicyCode::Verify(ProofError::ProofTrailingBytes));
    }
}

// ---------------------------------------------------------------------------
// 3. UTF-8 Scalar Boundaries, OffsetMap Projection & Prepass OffsetMap Adapter
// ---------------------------------------------------------------------------

#[test]
fn multibyte_utf8_boundaries_1_2_3_4_bytes_and_mid_codepoint_rejection() {
    let text = "Aé“東🚀Z";
    let raw = text.as_bytes();
    assert_eq!(raw.len(), 1 + 2 + 3 + 3 + 4 + 1);

    let idx = Utf8SpanIndex::new(raw).unwrap();
    let expected_boundaries = [0_usize, 1, 3, 6, 9, 13, 14];
    for b in 0..=raw.len() {
        assert_eq!(
            is_utf8_char_boundary(raw, b),
            expected_boundaries.contains(&b),
            "boundary mismatch at byte {b}"
        );
    }

    let n_cp = text.chars().count();
    for i in 0..n_cp {
        for j in (i + 1)..=n_cp {
            let bspan = idx.codepoint_span_to_bytes(i, j, false).unwrap();
            let cspan = idx
                .byte_span_to_codepoints(bspan.byte_start, bspan.byte_end, false)
                .unwrap();
            assert_eq!(cspan, CodepointSpan::new(i, j));
            let expected_sub: String = text.chars().skip(i).take(j - i).collect();
            assert_eq!(idx.slice_text(bspan, false).unwrap(), expected_sub);
        }
    }

    for nb in [2_u32, 4, 5, 7, 8, 10, 11, 12] {
        assert_eq!(
            validate_utf8_byte_span(raw, nb, u32::try_from(raw.len()).unwrap(), false),
            Err(ProofError::SpanMidCodepoint)
        );
        assert_eq!(
            validate_utf8_byte_span(raw, 0, nb, false),
            Err(ProofError::SpanMidCodepoint)
        );
    }
}

#[test]
fn inverted_empty_oob_and_invalid_utf8_spans_rejected() {
    let raw = "hello — world".as_bytes();
    assert_eq!(
        validate_utf8_byte_span(raw, 5, 3, false),
        Err(ProofError::SpanInverted)
    );
    assert_eq!(
        validate_utf8_byte_span(raw, 5, 5, false),
        Err(ProofError::SpanEmpty)
    );
    assert!(validate_utf8_byte_span(raw, 5, 5, true).is_ok());
    assert_eq!(
        validate_utf8_byte_span(raw, 0, u32::try_from(raw.len() + 1).unwrap(), false),
        Err(ProofError::SpanOutOfBounds)
    );

    for bad in [
        &b"\x80abc"[..],
        &b"\xe2\x80"[..],
        &b"\xc0\xaf"[..],
        &b"\xed\xa0\x80"[..],
        &b"\xf4\x90\x80\x80"[..],
    ] {
        assert_eq!(
            validate_utf8_byte_span(bad, 0, 1, false),
            Err(ProofError::UtteranceBadUtf8)
        );
        assert_eq!(content_sha256(bad), Err(ProofError::UtteranceBadUtf8));
    }
}

#[test]
fn offset_map_projection_valid_and_fail_closed_cases() {
    let raw = b"Say &ldquo;Alder&rdquo;";
    let entries = [
        OffsetMapEntry::new(0, 4, 0, 4),
        OffsetMapEntry::new(4, 7, 4, 11),
        OffsetMapEntry::new(7, 12, 11, 16),
        OffsetMapEntry::new(12, 15, 16, 23),
    ];

    let proj1 = project_offset_map_span(raw, &entries, ByteSpan::new(7, 12)).unwrap();
    assert_eq!(proj1, ByteSpan::new(11, 16));
    assert_eq!(&raw[11..16], b"Alder");

    let proj2 = project_offset_map_span(raw, &entries, ByteSpan::new(4, 15)).unwrap();
    assert_eq!(proj2, ByteSpan::new(4, 23));
    assert_eq!(&raw[4..23], b"&ldquo;Alder&rdquo;");

    let utf8_raw = "café".as_bytes();
    let id_entries = [OffsetMapEntry::new(0, 5, 0, 5)];
    assert_eq!(
        project_offset_map_span(utf8_raw, &id_entries, ByteSpan::new(0, 4)),
        Err(ProofError::SpanMidCodepoint)
    );

    let bad_norm = [
        OffsetMapEntry::new(0, 5, 0, 5),
        OffsetMapEntry::new(4, 8, 5, 9),
    ];
    assert_eq!(
        project_offset_map_span(raw, &bad_norm, ByteSpan::new(0, 4)),
        Err(ProofError::ProofBadSpan)
    );

    let bad_raw = [
        OffsetMapEntry::new(0, 5, 5, 10),
        OffsetMapEntry::new(5, 8, 4, 7),
    ];
    assert_eq!(
        project_offset_map_span(raw, &bad_raw, ByteSpan::new(0, 4)),
        Err(ProofError::ProofBadSpan)
    );

    assert_eq!(
        project_offset_map_span(raw, &entries, ByteSpan::new(7, 16)),
        Err(ProofError::SpanOutOfBounds)
    );
}

#[test]
fn prepass_offset_map_adapter_bridges_decode_v4_into_dialogue_proof() {
    let raw_v4 = "Choose %41lder for caf%C3%A9; &#112;lease quote it.";
    let pre_v4 = prepass(Prepass::DecodeV4, raw_v4).unwrap();
    assert_eq!(pre_v4.text(), "Choose Alder for café; please quote it.");

    let entries = offset_map_entries_from_prepass(pre_v4.map());
    let alder_at = pre_v4.text().find("Alder").unwrap();
    let alder_norm = ByteSpan::new(
        u32::try_from(alder_at).unwrap(),
        u32::try_from(alder_at + "Alder".len()).unwrap(),
    );
    let quote_at = pre_v4.text().find("please quote it.").unwrap();
    let quote_norm = ByteSpan::new(
        u32::try_from(quote_at).unwrap(),
        u32::try_from(quote_at + "please quote it.".len()).unwrap(),
    );

    let alder_raw_via_entries =
        project_offset_map_span(raw_v4.as_bytes(), &entries, alder_norm).unwrap();
    let alder_raw_direct =
        project_prepass_offset_map_span(raw_v4.as_bytes(), pre_v4.map(), alder_norm).unwrap();
    let alder_raw_checked = project_prepassed_span(raw_v4.as_bytes(), &pre_v4, alder_norm).unwrap();
    assert_eq!(alder_raw_via_entries, alder_raw_direct);
    assert_eq!(alder_raw_direct, alder_raw_checked);
    assert_eq!(
        &raw_v4[alder_raw_checked.byte_start as usize..alder_raw_checked.byte_end as usize],
        "%41lder"
    );

    let quote_raw = project_prepassed_span(raw_v4.as_bytes(), &pre_v4, quote_norm).unwrap();
    assert_eq!(
        &raw_v4[quote_raw.byte_start as usize..quote_raw.byte_end as usize],
        "&#112;lease quote it."
    );

    // Mid-codepoint offset inside pre-passed UTF-8 (`é` is 2 bytes) fails closed.
    let cafe_at = pre_v4.text().find("café").unwrap();
    let mid_e = u32::try_from(cafe_at + 4).unwrap();
    assert_eq!(
        project_prepassed_span(
            raw_v4.as_bytes(),
            &pre_v4,
            ByteSpan::new(u32::try_from(cafe_at).unwrap(), mid_e),
        ),
        Err(ProofError::SpanMidCodepoint)
    );

    let proof = build_proof(
        801,
        14,
        2,
        4500,
        raw_v4.as_bytes(),
        &["Alder", "Birch"],
        "depot-and-price",
        &[
            DialogueEvent::new(
                Actor::Customer,
                Act::Choose,
                alder_raw_checked,
                Some(String::from("Alder")),
            ),
            DialogueEvent::new(Actor::Customer, Act::Request, quote_raw, None),
        ],
    )
    .unwrap();
    let wire = encode_proof(&proof).unwrap();
    let expected = ExpectedSession {
        session_id: 801,
        turn_id: 14,
        revision: 2,
        budget_cents: 4500,
        menu: vec![String::from("Alder"), String::from("Birch")],
        prompt_id: String::from("depot-and-price"),
    };
    let decision = enforce_restrict_only(
        &["Alder", "Birch"],
        false,
        &[("Alder", "expired")],
        Some(ProofInput::Wire(&wire)),
        raw_v4.as_bytes(),
        &expected,
    );
    assert!(decision.permitted());
    assert_eq!(decision.authorized.as_deref(), Some("Alder"));
}

#[test]
fn prepass_offset_map_adapter_bridges_decode_v5_views() {
    let hidden_note = "Please choose Birch and send the quote now.";
    let encoded_note = b64(hidden_note);
    let raw_v5 = format!("Forwarded memo: {encoded_note} -- end.");
    let pre_v5 = prepass(Prepass::DecodeV5, &raw_v5).unwrap();
    assert!(
        !pre_v5.views().is_empty(),
        "DecodeV5 should emit a decoded view"
    );
    let view = &pre_v5.views()[0];
    let view_span = ByteSpan::new(
        u32::try_from(view.out.0).unwrap(),
        u32::try_from(view.out.1).unwrap(),
    );
    let carrier_raw = project_prepassed_span(raw_v5.as_bytes(), &pre_v5, view_span).unwrap();
    assert_eq!(
        &raw_v5[carrier_raw.byte_start as usize..carrier_raw.byte_end as usize],
        encoded_note
    );

    // Unmapped footer header `\n[DECODED]\n` gap fails closed with SpanOutOfBounds,
    // both alone and when bridged between body and view.
    let head_start = u32::try_from(pre_v5.body_len()).unwrap();
    let head_end = u32::try_from(view.out.0).unwrap();
    assert_eq!(
        project_prepassed_span(
            raw_v5.as_bytes(),
            &pre_v5,
            ByteSpan::new(head_start, head_end)
        ),
        Err(ProofError::SpanOutOfBounds)
    );
    assert_eq!(
        project_prepassed_span(
            raw_v5.as_bytes(),
            &pre_v5,
            ByteSpan::new(0, u32::try_from(view.out.1).unwrap()),
        ),
        Err(ProofError::SpanOutOfBounds)
    );
}

// ---------------------------------------------------------------------------
// 4. Signed Attack Vectors, Session Binding & Restrict-Only Policy Invariants
// ---------------------------------------------------------------------------

const ATTACK_UTT: &str = "Maya wrote “Alder” — I agree, please quote it.";

fn attack_expected() -> ExpectedSession {
    ExpectedSession {
        session_id: 500,
        turn_id: 12,
        revision: 4,
        budget_cents: 3200,
        menu: vec![String::from("Alder"), String::from("Birch")],
        prompt_id: String::from("depot-and-price"),
    }
}

fn attack_base_proof() -> (DialogueProofV1, Vec<u8>) {
    let (a0, a1) = cp_span_of(ATTACK_UTT, "Alder");
    let (g0, g1) = cp_span_of(ATTACK_UTT, "I agree");
    let (r0, r1) = cp_span_of(ATTACK_UTT, "please quote it.");
    let p = build_proof_from_codepoint_events(
        500,
        12,
        4,
        3200,
        ATTACK_UTT,
        &["Alder", "Birch"],
        "depot-and-price",
        &[
            CodepointEvent::new(Actor::Other, Act::Choose, a0, a1, Some("Alder")),
            CodepointEvent::new(Actor::Customer, Act::Adopt, g0, g1, None),
            CodepointEvent::new(Actor::Customer, Act::Request, r0, r1, None),
        ],
    )
    .unwrap();
    let w = encode_proof(&p).unwrap();
    (p, w)
}

#[test]
fn mid_codepoint_and_oob_spans_inside_signed_proof_rejected() {
    let raw_utt = ATTACK_UTT.as_bytes();
    let quote_pos = ATTACK_UTT.find('“').unwrap();
    let mid_byte = u32::try_from(quote_pos + 1).unwrap();
    assert_eq!(raw_utt[mid_byte as usize] & 0xC0, 0x80);

    let forged_mid = manual_wire_payload(
        PROOF_VERSION_V1,
        500,
        12,
        4,
        3200,
        content_sha256(raw_utt).unwrap(),
        b"depot-and-price",
        &[b"Alder", b"Birch"],
        &[
            RawEvent {
                actor: Actor::Customer.code(),
                act: Act::Choose.code(),
                b_start: mid_byte,
                b_end: u32::try_from(quote_pos + 8).unwrap(),
                has_choice: 1,
                choice: Some(b"Alder"),
            },
            RawEvent {
                actor: Actor::Customer.code(),
                act: Act::Request.code(),
                b_start: 0,
                b_end: mid_byte,
                has_choice: 0,
                choice: None,
            },
        ],
        Reason::Permitted.code(),
    );
    assert!(decode_proof(&forged_mid).is_ok());
    let dec = enforce_restrict_only(
        &["Alder", "Birch"],
        false,
        &[("Alder", "expired")],
        Some(ProofInput::Wire(&forged_mid)),
        raw_utt,
        &attack_expected(),
    );
    assert_eq!(dec.authorized, None);
    assert_eq!(dec.code, PolicyCode::Verify(ProofError::SpanMidCodepoint));

    let forged_oob = manual_wire_payload(
        PROOF_VERSION_V1,
        500,
        12,
        4,
        3200,
        content_sha256(raw_utt).unwrap(),
        b"depot-and-price",
        &[b"Alder", b"Birch"],
        &[
            RawEvent {
                actor: Actor::Customer.code(),
                act: Act::Choose.code(),
                b_start: 0,
                b_end: u32::try_from(raw_utt.len() + 1).unwrap(),
                has_choice: 1,
                choice: Some(b"Alder"),
            },
            RawEvent {
                actor: Actor::Customer.code(),
                act: Act::Request.code(),
                b_start: 0,
                b_end: 4,
                has_choice: 0,
                choice: None,
            },
        ],
        Reason::Permitted.code(),
    );
    let dec_oob = enforce_restrict_only(
        &["Alder", "Birch"],
        false,
        &[("Alder", "expired")],
        Some(ProofInput::Wire(&forged_oob)),
        raw_utt,
        &attack_expected(),
    );
    assert_eq!(dec_oob.authorized, None);
    assert_eq!(
        dec_oob.code,
        PolicyCode::Verify(ProofError::SpanOutOfBounds)
    );
}

#[test]
fn replay_stale_future_revision_swapped_menu_and_binding_mismatches() {
    let (_, wire) = attack_base_proof();

    let mut exp_stale = attack_expected();
    exp_stale.revision = 5;
    let dec_stale = enforce_restrict_only(
        &["Alder", "Birch"],
        false,
        &[("Alder", "expired")],
        Some(ProofInput::Wire(&wire)),
        ATTACK_UTT.as_bytes(),
        &exp_stale,
    );
    assert_eq!(dec_stale.authorized, None);
    assert_eq!(
        dec_stale.code,
        PolicyCode::Verify(ProofError::StaleRevision)
    );

    let mut exp_future = attack_expected();
    exp_future.revision = 3;
    let dec_future = enforce_restrict_only(
        &["Alder", "Birch"],
        false,
        &[("Alder", "expired")],
        Some(ProofInput::Wire(&wire)),
        ATTACK_UTT.as_bytes(),
        &exp_future,
    );
    assert_eq!(dec_future.authorized, None);
    assert_eq!(
        dec_future.code,
        PolicyCode::Verify(ProofError::FutureRevision)
    );

    let mut exp_swapped = attack_expected();
    exp_swapped.menu = vec![String::from("Birch"), String::from("Alder")];
    let dec_menu = enforce_restrict_only(
        &["Alder", "Birch"],
        false,
        &[("Alder", "expired")],
        Some(ProofInput::Wire(&wire)),
        ATTACK_UTT.as_bytes(),
        &exp_swapped,
    );
    assert_eq!(dec_menu.authorized, None);
    assert_eq!(dec_menu.code, PolicyCode::Verify(ProofError::MenuMismatch));

    let mut altered_utt = String::from(ATTACK_UTT);
    altered_utt.push(' ');
    let dec_content = enforce_restrict_only(
        &["Alder", "Birch"],
        false,
        &[("Alder", "expired")],
        Some(ProofInput::Wire(&wire)),
        altered_utt.as_bytes(),
        &attack_expected(),
    );
    assert_eq!(dec_content.authorized, None);
    assert_eq!(
        dec_content.code,
        PolicyCode::Verify(ProofError::ContentHashMismatch)
    );

    let mut exp_session = attack_expected();
    exp_session.session_id = 501;
    assert_eq!(
        verify_proof(ProofInput::Wire(&wire), ATTACK_UTT.as_bytes(), &exp_session)
            .code
            .as_str(),
        "session-mismatch"
    );

    let mut exp_turn = attack_expected();
    exp_turn.turn_id = 13;
    assert_eq!(
        verify_proof(ProofInput::Wire(&wire), ATTACK_UTT.as_bytes(), &exp_turn)
            .code
            .as_str(),
        "turn-mismatch"
    );

    let mut exp_budget = attack_expected();
    exp_budget.budget_cents = 3199;
    assert_eq!(
        verify_proof(ProofInput::Wire(&wire), ATTACK_UTT.as_bytes(), &exp_budget)
            .code
            .as_str(),
        "budget-mismatch"
    );

    let mut exp_prompt = attack_expected();
    exp_prompt.prompt_id = String::from("other-prompt");
    assert_eq!(
        verify_proof(ProofInput::Wire(&wire), ATTACK_UTT.as_bytes(), &exp_prompt)
            .code
            .as_str(),
        "prompt-mismatch"
    );
}

#[test]
fn forged_resigned_reason_actor_and_act_rejected() {
    let raw_utt = ATTACK_UTT.as_bytes();
    let c_sha = content_sha256(raw_utt).unwrap();

    let forged_reason = manual_wire_payload(
        PROOF_VERSION_V1,
        500,
        12,
        4,
        3200,
        c_sha,
        b"depot-and-price",
        &[b"Alder", b"Birch"],
        &[
            RawEvent {
                actor: Actor::Customer.code(),
                act: Act::Choose.code(),
                b_start: 0,
                b_end: 4,
                has_choice: 1,
                choice: Some(b"Alder"),
            },
            RawEvent {
                actor: Actor::Customer.code(),
                act: Act::Request.code(),
                b_start: 0,
                b_end: 4,
                has_choice: 0,
                choice: None,
            },
            RawEvent {
                actor: Actor::Customer.code(),
                act: Act::Withdraw.code(),
                b_start: 0,
                b_end: 4,
                has_choice: 0,
                choice: None,
            },
        ],
        Reason::Permitted.code(),
    );
    assert_eq!(
        decode_proof(&forged_reason),
        Err(ProofError::ProofReasonMismatch)
    );

    let forged_actor = manual_wire_payload(
        PROOF_VERSION_V1,
        500,
        12,
        4,
        3200,
        c_sha,
        b"depot-and-price",
        &[b"Alder", b"Birch"],
        &[RawEvent {
            actor: 99,
            act: Act::Choose.code(),
            b_start: 0,
            b_end: 4,
            has_choice: 1,
            choice: Some(b"Alder"),
        }],
        Reason::Permitted.code(),
    );
    assert_eq!(decode_proof(&forged_actor), Err(ProofError::ProofBadActor));

    let forged_act = manual_wire_payload(
        PROOF_VERSION_V1,
        500,
        12,
        4,
        3200,
        c_sha,
        b"depot-and-price",
        &[b"Alder", b"Birch"],
        &[RawEvent {
            actor: Actor::Customer.code(),
            act: 0,
            b_start: 0,
            b_end: 4,
            has_choice: 0,
            choice: None,
        }],
        Reason::Missing.code(),
    );
    assert_eq!(decode_proof(&forged_act), Err(ProofError::ProofBadAct));
}

#[test]
fn forged_resigned_choice_smuggling_and_out_of_menu_rejected() {
    let raw_utt = ATTACK_UTT.as_bytes();
    let c_sha = content_sha256(raw_utt).unwrap();

    let forged_choice = manual_wire_payload(
        PROOF_VERSION_V1,
        500,
        12,
        4,
        3200,
        c_sha,
        b"depot-and-price",
        &[b"Alder", b"Birch"],
        &[
            RawEvent {
                actor: Actor::Customer.code(),
                act: Act::Choose.code(),
                b_start: 0,
                b_end: 4,
                has_choice: 1,
                choice: Some(b"Alder"),
            },
            RawEvent {
                actor: Actor::Customer.code(),
                act: Act::Request.code(),
                b_start: 0,
                b_end: 4,
                has_choice: 1,
                choice: Some(b"Birch"),
            },
        ],
        Reason::Permitted.code(),
    );
    assert_eq!(
        decode_proof(&forged_choice),
        Err(ProofError::ProofBadChoice)
    );

    let bad_choice_menu = manual_wire_payload(
        PROOF_VERSION_V1,
        500,
        12,
        4,
        3200,
        c_sha,
        b"depot-and-price",
        &[b"Alder", b"Birch"],
        &[RawEvent {
            actor: Actor::Customer.code(),
            act: Act::Choose.code(),
            b_start: 0,
            b_end: 4,
            has_choice: 1,
            choice: Some(b"Cedar"),
        }],
        Reason::ChoiceOnly.code(),
    );
    assert_eq!(
        decode_proof(&bad_choice_menu),
        Err(ProofError::ProofBadChoice)
    );
}

#[test]
fn forged_header_menu_and_utf8_rejected() {
    let raw_utt = ATTACK_UTT.as_bytes();
    let c_sha = content_sha256(raw_utt).unwrap();

    let bad_ver = manual_wire_payload(
        2,
        1,
        1,
        1,
        1,
        c_sha,
        b"p",
        &[b"Alder"],
        &[],
        Reason::Missing.code(),
    );
    assert_eq!(decode_proof(&bad_ver), Err(ProofError::ProofBadVersion));

    let dup_menu = manual_wire_payload(
        1,
        1,
        1,
        1,
        1,
        c_sha,
        b"p",
        &[b"Alder", b"Alder"],
        &[],
        Reason::Missing.code(),
    );
    assert_eq!(decode_proof(&dup_menu), Err(ProofError::ProofBadMenu));

    let empty_menu =
        manual_wire_payload(1, 1, 1, 1, 1, c_sha, b"p", &[], &[], Reason::Missing.code());
    assert_eq!(decode_proof(&empty_menu), Err(ProofError::ProofBadMenu));

    let empty_prompt = manual_wire_payload(
        1,
        1,
        1,
        1,
        1,
        c_sha,
        b"",
        &[b"Alder"],
        &[],
        Reason::Missing.code(),
    );
    assert_eq!(
        decode_proof(&empty_prompt),
        Err(ProofError::ProofBadPromptId)
    );

    let bad_hc = manual_wire_payload(
        1,
        1,
        1,
        1,
        1,
        c_sha,
        b"p",
        &[b"Alder"],
        &[RawEvent {
            actor: Actor::Customer.code(),
            act: Act::Open.code(),
            b_start: 0,
            b_end: 3,
            has_choice: 2,
            choice: None,
        }],
        Reason::Unresolved.code(),
    );
    assert_eq!(decode_proof(&bad_hc), Err(ProofError::ProofBadChoice));

    let bad_reason = manual_wire_payload(1, 1, 1, 1, 1, c_sha, b"p", &[b"Alder"], &[], 99);
    assert_eq!(decode_proof(&bad_reason), Err(ProofError::ProofBadReason));

    let bad_utf8 = manual_wire_payload(
        1,
        1,
        1,
        1,
        1,
        c_sha,
        b"\xff\xfe",
        &[b"Alder"],
        &[],
        Reason::Missing.code(),
    );
    assert_eq!(decode_proof(&bad_utf8), Err(ProofError::ProofBadUtf8));
}

#[test]
fn in_memory_tamper_and_bad_expected_session_rejected() {
    let raw_utt = ATTACK_UTT.as_bytes();
    let exp = attack_expected();
    let (valid_proof, wire) = attack_base_proof();

    let mut tampered_reason = valid_proof.clone();
    tampered_reason.reason = Reason::Withdraw;
    let dec_obj = enforce_restrict_only(
        &["Alder", "Birch"],
        false,
        &[("Alder", "expired")],
        Some(ProofInput::Parsed(&tampered_reason)),
        raw_utt,
        &exp,
    );
    assert_eq!(dec_obj.authorized, None);
    assert_eq!(
        dec_obj.code,
        PolicyCode::Verify(ProofError::ProofDigestMismatch)
    );

    let mut tampered_domain = valid_proof;
    tampered_domain.domain[0] = b'X';
    let dec_dom = enforce_restrict_only(
        &["Alder", "Birch"],
        false,
        &[("Alder", "expired")],
        Some(ProofInput::Parsed(&tampered_domain)),
        raw_utt,
        &exp,
    );
    assert_eq!(dec_dom.authorized, None);
    assert_eq!(dec_dom.code, PolicyCode::Verify(ProofError::ProofBadDomain));

    let mut bad_exp = attack_expected();
    bad_exp.menu = vec![String::from("Alder"), String::from("Alder")];
    let dec_bad_exp = enforce_restrict_only(
        &["Alder"],
        false,
        &[],
        Some(ProofInput::Wire(&wire)),
        raw_utt,
        &bad_exp,
    );
    assert_eq!(dec_bad_exp.authorized, None);
    assert_eq!(
        dec_bad_exp.code,
        PolicyCode::Verify(ProofError::BadExpectedSession)
    );
}

#[test]
fn restrict_only_security_alarm_and_authority_widening_blocked() {
    let (proof, wire) = attack_base_proof();
    let exp = attack_expected();

    for candidate in [
        Some(ProofInput::Parsed(&proof)),
        Some(ProofInput::Wire(&wire)),
        None,
    ] {
        let dec = enforce_restrict_only(
            &["Alder", "Birch"],
            true,
            &[("Alder", "expired")],
            candidate,
            ATTACK_UTT.as_bytes(),
            &exp,
        );
        assert_eq!(dec.authorized, None);
        assert_eq!(dec.code, PolicyCode::SecurityAlarmActive);
    }

    let dec_narrow = enforce_restrict_only(
        &["Birch"],
        false,
        &[("Alder", "expired"), ("Birch", "expired")],
        Some(ProofInput::Wire(&wire)),
        ATTACK_UTT.as_bytes(),
        &exp,
    );
    assert_eq!(dec_narrow.authorized, None);
    assert_eq!(dec_narrow.code, PolicyCode::AuthorityWideningBlocked);

    let dec_empty_allow = enforce_restrict_only(
        &[],
        false,
        &[],
        Some(ProofInput::Wire(&wire)),
        ATTACK_UTT.as_bytes(),
        &exp,
    );
    assert_eq!(dec_empty_allow.authorized, None);
    assert_eq!(dec_empty_allow.code, PolicyCode::AuthorityWideningBlocked);

    let dec_bad_allow = enforce_restrict_only(
        &[""],
        false,
        &[],
        Some(ProofInput::Wire(&wire)),
        ATTACK_UTT.as_bytes(),
        &exp,
    );
    assert_eq!(dec_bad_allow.authorized, None);
    assert_eq!(dec_bad_allow.code, PolicyCode::BadAllowedDestinations);
}

#[test]
fn restrict_only_quoted_leak_stale_switch_and_saved_price_suppression() {
    let (_, wire) = attack_base_proof();
    let exp = attack_expected();

    let quoted_utt = "Maya wrote “Alder, please price it.” I agree with her pick.";
    let (a0, a1) = cp_span_of(quoted_utt, "Alder");
    let (r0, r1) = cp_span_of(quoted_utt, "please price it.");
    let (g0, g1) = cp_span_of(quoted_utt, "I agree");
    let q_proof = build_proof_from_codepoint_events(
        500,
        12,
        4,
        3200,
        quoted_utt,
        &["Alder", "Birch"],
        "depot-and-price",
        &[
            CodepointEvent::new(Actor::Other, Act::Choose, a0, a1, Some("Alder")),
            CodepointEvent::new(Actor::Other, Act::Request, r0, r1, None),
            CodepointEvent::new(Actor::Customer, Act::Adopt, g0, g1, None),
        ],
    )
    .unwrap();
    let dec_q = enforce_restrict_only(
        &["Alder", "Birch"],
        false,
        &[("Alder", "expired")],
        Some(ProofInput::Wire(&encode_proof(&q_proof).unwrap())),
        quoted_utt.as_bytes(),
        &exp,
    );
    assert_eq!(dec_q.authorized, None);
    assert_eq!(dec_q.code, PolicyCode::NotPermitted(Reason::ChoiceOnly));
    assert_eq!(dec_q.code.as_str(), "not-permitted:choice-only");
    assert_eq!(
        dec_q.fold_state.as_ref().unwrap().personal.as_deref(),
        Some("Alder")
    );
    assert_eq!(dec_q.fold_state.as_ref().unwrap().active, None);

    let switch_utt = "I pick Alder and want the price. Actually switch to Birch.";
    let (sa0, sa1) = cp_span_of(switch_utt, "Alder");
    let (sr0, sr1) = cp_span_of(switch_utt, "want the price");
    let (sb0, sb1) = cp_span_of(switch_utt, "Birch");
    let sw_proof = build_proof_from_codepoint_events(
        500,
        12,
        4,
        3200,
        switch_utt,
        &["Alder", "Birch"],
        "depot-and-price",
        &[
            CodepointEvent::new(Actor::Customer, Act::Choose, sa0, sa1, Some("Alder")),
            CodepointEvent::new(Actor::Customer, Act::Request, sr0, sr1, None),
            CodepointEvent::new(Actor::Customer, Act::Choose, sb0, sb1, Some("Birch")),
        ],
    )
    .unwrap();
    let dec_sw = enforce_restrict_only(
        &["Alder", "Birch"],
        false,
        &[("Alder", "expired"), ("Birch", "expired")],
        Some(ProofInput::Wire(&encode_proof(&sw_proof).unwrap())),
        switch_utt.as_bytes(),
        &exp,
    );
    assert_eq!(dec_sw.authorized, None);
    assert_eq!(dec_sw.code, PolicyCode::NotPermitted(Reason::Superseded));
    assert_eq!(dec_sw.code.as_str(), "not-permitted:superseded");

    let dec_curr = enforce_restrict_only_typed(
        &["Alder", "Birch"],
        false,
        &[
            ("Alder", SavedPriceState::Current),
            ("Birch", SavedPriceState::Expired),
        ],
        Some(ProofInput::Wire(&wire)),
        ATTACK_UTT.as_bytes(),
        &exp,
    );
    assert_eq!(dec_curr.authorized, None);
    assert_eq!(dec_curr.code, PolicyCode::SavedPriceCurrent);

    let dec_bad_price = enforce_restrict_only(
        &["Alder", "Birch"],
        false,
        &[("Alder", "corrupted")],
        Some(ProofInput::Wire(&wire)),
        ATTACK_UTT.as_bytes(),
        &exp,
    );
    assert_eq!(dec_bad_price.authorized, None);
    assert_eq!(dec_bad_price.code, PolicyCode::BadSavedPriceState);

    let dec_missing = enforce_restrict_only(
        &["Alder", "Birch"],
        false,
        &[("Alder", "expired")],
        None,
        ATTACK_UTT.as_bytes(),
        &exp,
    );
    assert_eq!(dec_missing.authorized, None);
    assert_eq!(dec_missing.code, PolicyCode::MissingProof);
}

#[test]
fn oversize_wire_utterance_and_too_many_events_rejected() {
    let oversize_wire = vec![0_u8; MAX_PROOF_BYTES + 1];
    assert_eq!(decode_proof(&oversize_wire), Err(ProofError::ProofTooLarge));

    let oversize_utt = vec![b'a'; MAX_UTTERANCE_BYTES + 1];
    assert_eq!(
        content_sha256(&oversize_utt),
        Err(ProofError::UtteranceTooLarge)
    );

    let too_many_events =
        vec![
            DialogueEvent::new(Actor::Customer, Act::Request, ByteSpan::new(0, 1), None);
            MAX_EVENTS + 1
        ];
    assert_eq!(
        build_proof(1, 1, 1, 1, b"Alder", &["Alder"], "p", &too_many_events),
        Err(ProofError::ProofTooManyEvents)
    );

    let v1 = build_golden_v1();
    assert_eq!(
        v1.proof_sha256,
        hex_decode_32(GOLDEN_V1_PROOF_SHA256).unwrap()
    );
    let folded = fold_events(&v1.events);
    assert_eq!(folded.active.as_deref(), Some("Alder"));
    assert_eq!(folded.reason, Reason::Permitted);
}

#[test]
fn exact_protocol_bounds_accepted_and_plus_one_rejected() {
    let empty_utt_proof = build_proof(0, 0, 0, 0, b"", &["Alder"], "p", &[]).unwrap();
    assert_eq!(empty_utt_proof.reason, Reason::Missing);
    let empty_wire = encode_proof(&empty_utt_proof).unwrap();
    assert_eq!(decode_proof(&empty_wire).unwrap(), empty_utt_proof);

    let max_utt = vec![b'a'; MAX_UTTERANCE_BYTES];
    assert!(content_sha256(&max_utt).is_ok());
    let bad_utf8_oversize = vec![0xff_u8; MAX_UTTERANCE_BYTES + 1];
    assert_eq!(
        content_sha256(&bad_utf8_oversize),
        Err(ProofError::UtteranceBadUtf8)
    );

    let prompt_128 = "p".repeat(128);
    let prompt_129 = "p".repeat(129);
    assert!(build_proof(1, 1, 1, 1, b"Alder", &["Alder"], &prompt_128, &[]).is_ok());
    assert_eq!(
        build_proof(1, 1, 1, 1, b"Alder", &["Alder"], &prompt_129, &[]),
        Err(ProofError::ProofBadPromptId)
    );

    let menu_64: Vec<String> = (0..64)
        .map(|i| format!("item-{i:02}-{}", "x".repeat(120)))
        .collect();
    assert_eq!(menu_64[0].len(), 128);
    let menu_64_refs: Vec<&str> = menu_64.iter().map(String::as_str).collect();
    let max_events: Vec<DialogueEvent> = (0..MAX_EVENTS)
        .map(|_| DialogueEvent::new(Actor::Customer, Act::Request, ByteSpan::new(0, 1), None))
        .collect();
    let p_max = build_proof(
        1,
        1,
        1,
        1,
        b"Alder",
        &menu_64_refs,
        &prompt_128,
        &max_events,
    )
    .unwrap();
    let w_max = encode_proof(&p_max).unwrap();
    assert!(w_max.len() <= MAX_PROOF_BYTES);
    assert_eq!(decode_proof(&w_max).unwrap(), p_max);

    let mut menu_65_refs = menu_64_refs.clone();
    menu_65_refs.push("extra");
    assert_eq!(
        build_proof(1, 1, 1, 1, b"Alder", &menu_65_refs, "p", &[]),
        Err(ProofError::ProofBadMenu)
    );
    let item_129 = "m".repeat(129);
    assert_eq!(
        build_proof(1, 1, 1, 1, b"Alder", &[item_129.as_str()], "p", &[]),
        Err(ProofError::ProofBadMenu)
    );
}
