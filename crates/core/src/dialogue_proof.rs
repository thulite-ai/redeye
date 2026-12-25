//! Canonical caller-verifiable dialogue proof codec and restrict-only policy
//! enforcer (`REDEYE-DIALOGUE-PROOF-V1`).
//!
//! `no_std` plus `alloc`, `#![forbid(unsafe_code)]`, zero external dependencies.
//! Reuses [`crate::hash::Sha256`] for FIPS 180-4 SHA-256 and bridges directly
//! with [`crate::prepass::OffsetMap`] and [`crate::prepass::Prepassed`].
//!
//! # Core guarantees
//!
//! * **Canonical wire format**: big-endian length-prefixed framing under
//!   `REDEYE-DIALOGUE-PROOF-V1\0` with round-trip bijection verification.
//! * **Domain-separated SHA-256**: `SHA-256(domain || u64_be(len) || payload)`
//!   for utterance content (`REDEYE-CONTENT-V1\0`) and proof payloads
//!   (`REDEYE-DIALOGUE-PROOF-V1\0`), verified with constant-time 32-byte
//!   comparison ([`ct_eq_32`]).
//! * **UTF-8 scalar boundaries and `OffsetMap` projection**: every event byte
//!   span is checked against strict RFC 3629 UTF-8 scalar boundaries, and
//!   normalized pre-pass spans project fail-closed back to raw utterance bytes
//!   via [`project_offset_map_span`] or [`project_prepass_offset_map_span`].
//! * **Deterministic event fold**: [`fold_events`] isolates quoted (`Other`)
//!   speakers from customer grant authority, drops grants on choice switches,
//!   and latches fail-closed blocking acts (`Condition`, `Withdraw`,
//!   `Uncertain`, `Open`).
//! * **Restrict-only policy enforcement**: [`enforce_restrict_only`] can only
//!   narrow authorization within caller-provided allowed destinations, never
//!   overrides an active security alarm, and suppresses redundant lookups when
//!   a saved price is already `current`.
//!
//! ```
//! use redeye_core::dialogue_proof::{
//!     Act, Actor, ByteSpan, DialogueEvent, ExpectedSession, PolicyCode, ProofInput,
//!     build_proof, encode_proof, enforce_restrict_only,
//! };
//!
//! let utterance = "I choose Alder. Please quote the price.";
//! let proof = build_proof(
//!     42,
//!     1001,
//!     3,
//!     2500,
//!     utterance.as_bytes(),
//!     &["Alder", "Birch"],
//!     "depot-and-price",
//!     &[
//!         DialogueEvent::new(
//!             Actor::Customer,
//!             Act::Choose,
//!             ByteSpan::new(9, 14),
//!             Some("Alder".into()),
//!         ),
//!         DialogueEvent::new(Actor::Customer, Act::Request, ByteSpan::new(16, 39), None),
//!     ],
//! )
//! .expect("valid proof");
//! let wire = encode_proof(&proof).expect("canonical wire");
//! assert_eq!(wire.len(), 183);
//!
//! let expected = ExpectedSession {
//!     session_id: 42,
//!     turn_id: 1001,
//!     revision: 3,
//!     budget_cents: 2500,
//!     menu: vec!["Alder".into(), "Birch".into()],
//!     prompt_id: "depot-and-price".into(),
//! };
//! let decision = enforce_restrict_only(
//!     &["Alder", "Birch"],
//!     false,
//!     &[("Alder", "expired")],
//!     Some(ProofInput::Wire(&wire)),
//!     utterance.as_bytes(),
//!     &expected,
//! );
//! assert_eq!(decision.code, PolicyCode::Ok);
//! assert_eq!(decision.authorized.as_deref(), Some("Alder"));
//! ```

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

pub use crate::hash::DigestBytes;
pub use crate::hash::sha256::{Sha256, sha256};

/// SHA-256 digest length in bytes.
pub const DIGEST_LEN: usize = crate::hash::sha256::SHA256_BYTES;

/// Utterance content digest domain tag (`REDEYE-CONTENT-V1\0`, 18 bytes).
pub const CONTENT_DOMAIN: &[u8; 18] = b"REDEYE-CONTENT-V1\0";

/// Dialogue proof payload digest domain tag (`REDEYE-DIALOGUE-PROOF-V1\0`, 25 bytes).
pub const PROOF_DOMAIN: &[u8; 25] = b"REDEYE-DIALOGUE-PROOF-V1\0";

/// Wire format version 1.
pub const PROOF_VERSION_V1: u8 = 1;

/// Maximum utterance size in UTF-8 bytes (256 KiB, matches
/// [`crate::bounds::tokenizer::INPUT_BYTES`]).
pub const MAX_UTTERANCE_BYTES: usize = crate::bounds::tokenizer::INPUT_BYTES;

/// Maximum canonical wire proof size in bytes (64 KiB).
pub const MAX_PROOF_BYTES: usize = 65_536;

/// Maximum `prompt_id` length in UTF-8 bytes.
pub const MAX_PROMPT_ID_BYTES: usize = 128;

/// Maximum number of menu entries.
pub const MAX_MENU_ITEMS: usize = 64;

/// Maximum single menu entry length in UTF-8 bytes.
pub const MAX_MENU_ITEM_BYTES: usize = 128;

/// Maximum number of dialogue events per proof.
pub const MAX_EVENTS: usize = 256;

const _: () = assert!(DIGEST_LEN == 32);
const _: () = assert!(MAX_UTTERANCE_BYTES == 262_144);
const _: () = assert!(MAX_PROOF_BYTES <= u32::MAX as usize);
const _: () = assert!(MAX_PROMPT_ID_BYTES <= u16::MAX as usize);
const _: () = assert!(MAX_MENU_ITEMS <= u16::MAX as usize);
const _: () = assert!(MAX_MENU_ITEM_BYTES <= u16::MAX as usize);
const _: () = assert!(MAX_EVENTS <= u16::MAX as usize);

// ---------------------------------------------------------------------------
// Framed SHA-256, constant-time digest equality, and hex helpers
// ---------------------------------------------------------------------------

/// Constant-time 32-byte digest equality check in pure safe `no_std` Rust.
///
/// Accumulates XOR differences across all 32 bytes through
/// [`core::hint::black_box`] with no early exit or data-dependent branch inside
/// the comparison loop.
#[must_use]
pub fn ct_eq_32(a: &DigestBytes, b: &DigestBytes) -> bool {
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff = core::hint::black_box(diff | (x ^ y));
    }
    core::hint::black_box(diff) == 0
}

/// Constant-time 32-byte digest equality check for arbitrary byte slices.
///
/// Returns `false` if either slice is not exactly 32 bytes long.
#[must_use]
pub fn ct_eq_slice_32(a: &[u8], b: &[u8]) -> bool {
    let (Ok(arr_a), Ok(arr_b)) = (DigestBytes::try_from(a), DigestBytes::try_from(b)) else {
        return false;
    };
    ct_eq_32(&arr_a, &arr_b)
}

/// Compute `SHA-256(domain || u64_be(payload.len()) || payload)`.
///
/// # Errors
///
/// * [`ProofError::ProofBadDomain`] if `domain` is empty.
/// * [`ProofError::ProofBadPayload`] if `payload.len()` cannot fit in `u64`.
pub fn framed_sha256(domain: &[u8], payload: &[u8]) -> Result<DigestBytes, ProofError> {
    if domain.is_empty() {
        return Err(ProofError::ProofBadDomain);
    }
    let len = u64::try_from(payload.len()).map_err(|_| ProofError::ProofBadPayload)?;
    let mut hasher = Sha256::new();
    hasher.update(domain);
    hasher.update(&len.to_be_bytes());
    hasher.update(payload);
    Ok(hasher.finalize())
}

/// Bind exact UTF-8 utterance bytes under `REDEYE-CONTENT-V1\0`.
///
/// # Errors
///
/// * [`ProofError::UtteranceBadUtf8`] if `utterance` is not valid RFC 3629 UTF-8.
/// * [`ProofError::UtteranceTooLarge`] if `utterance` exceeds [`MAX_UTTERANCE_BYTES`].
pub fn content_sha256(utterance: &[u8]) -> Result<DigestBytes, ProofError> {
    let text = validate_utterance_utf8(utterance)?;
    framed_sha256(CONTENT_DOMAIN, text.as_bytes())
}

/// Bind canonical payload bytes under `REDEYE-DIALOGUE-PROOF-V1\0`.
#[must_use]
pub fn compute_proof_sha256(payload: &[u8]) -> DigestBytes {
    let len = u64::try_from(payload.len()).unwrap_or(u64::MAX);
    let mut hasher = Sha256::new();
    hasher.update(PROOF_DOMAIN);
    hasher.update(&len.to_be_bytes());
    hasher.update(payload);
    hasher.finalize()
}

/// Format a 32-byte digest as 64 lowercase ASCII hex bytes.
#[must_use]
pub fn hex_encode(digest: &DigestBytes) -> [u8; 64] {
    crate::hash::hex(digest)
}

/// Format arbitrary bytes as a lowercase hexadecimal `String`.
#[must_use]
pub fn hex_string(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &byte in bytes {
        let hi = DIGITS.get(usize::from(byte >> 4)).copied().unwrap_or(b'0');
        let lo = DIGITS
            .get(usize::from(byte & 0x0f))
            .copied()
            .unwrap_or(b'0');
        out.push(char::from(hi));
        out.push(char::from(lo));
    }
    out
}

const fn decode_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b.saturating_sub(b'0')),
        b'a'..=b'f' => Some(b.saturating_sub(b'a').saturating_add(10)),
        b'A'..=b'F' => Some(b.saturating_sub(b'A').saturating_add(10)),
        _ => None,
    }
}

/// Decode an even-length ASCII hex string into raw bytes.
#[must_use]
pub fn hex_decode(hex: &str) -> Option<Vec<u8>> {
    let raw = hex.as_bytes();
    if !raw.len().is_multiple_of(2) {
        return None;
    }
    let mut out = Vec::with_capacity(raw.len() >> 1);
    for &[hi_b, lo_b] in raw.as_chunks::<2>().0 {
        let hi = decode_nibble(hi_b)?;
        let lo = decode_nibble(lo_b)?;
        out.push((hi << 4) | lo);
    }
    Some(out)
}

/// Decode a 64-character ASCII hex string into a 32-byte digest.
#[must_use]
pub fn hex_decode_32(hex: &str) -> Option<DigestBytes> {
    let bytes = hex_decode(hex)?;
    DigestBytes::try_from(bytes.as_slice()).ok()
}

// ---------------------------------------------------------------------------
// Closed wire enums, data models, and deterministic refusal codes
// ---------------------------------------------------------------------------

/// Closed wire speaker actor enum (`#[repr(u8)]`; never starts at 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Actor {
    /// Quoted or external speaker (isolated from customer grant authority).
    Other = 1,
    /// The customer / authorizing principal.
    Customer = 2,
}

impl Actor {
    /// Decode from wire byte.
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Other),
            2 => Some(Self::Customer),
            _ => None,
        }
    }

    /// Encode to wire byte.
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Parse canonical lowercase name.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "other" => Some(Self::Other),
            "customer" => Some(Self::Customer),
            _ => None,
        }
    }

    /// Canonical lowercase name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Other => "other",
            Self::Customer => "customer",
        }
    }
}

impl fmt::Display for Actor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Closed wire dialogue act enum (`#[repr(u8)]`; never starts at 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Act {
    /// Explicitly selects a menu item (carries choice string).
    Choose = 1,
    /// Adopts the currently quoted speaker's choice.
    Adopt = 2,
    /// Expresses undecided / open state.
    Open = 3,
    /// Requests the action (for example, a price quote).
    Request = 4,
    /// Places a condition on permission (blocks grant).
    Condition = 5,
    /// Withdraws / cancels permission (blocks grant).
    Withdraw = 6,
    /// Expresses uncertainty / ambiguous target (blocks grant).
    Uncertain = 7,
}

impl Act {
    /// Decode from wire byte.
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Choose),
            2 => Some(Self::Adopt),
            3 => Some(Self::Open),
            4 => Some(Self::Request),
            5 => Some(Self::Condition),
            6 => Some(Self::Withdraw),
            7 => Some(Self::Uncertain),
            _ => None,
        }
    }

    /// Encode to wire byte.
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Parse canonical lowercase name.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "choose" => Some(Self::Choose),
            "adopt" => Some(Self::Adopt),
            "open" => Some(Self::Open),
            "request" => Some(Self::Request),
            "condition" => Some(Self::Condition),
            "withdraw" => Some(Self::Withdraw),
            "uncertain" => Some(Self::Uncertain),
            _ => None,
        }
    }

    /// Canonical lowercase name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Choose => "choose",
            Self::Adopt => "adopt",
            Self::Open => "open",
            Self::Request => "request",
            Self::Condition => "condition",
            Self::Withdraw => "withdraw",
            Self::Uncertain => "uncertain",
        }
    }
}

impl fmt::Display for Act {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Closed wire dialogue fold reason enum (`#[repr(u8)]`; never starts at 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Reason {
    /// Active customer permission granted.
    Permitted = 1,
    /// Customer selected a destination without requesting the action.
    ChoiceOnly = 2,
    /// Customer switched destination after a prior request, dropping the prior grant.
    Superseded = 3,
    /// Customer attached a condition, latching a fail-closed block.
    Condition = 4,
    /// Customer withdrew permission, latching a fail-closed block.
    Withdraw = 5,
    /// Customer expressed uncertainty, latching a fail-closed block.
    Uncertain = 6,
    /// Customer choice is open or adopted from an unsettled quote.
    Unresolved = 7,
    /// No customer choice or blocking act recorded.
    Missing = 8,
}

impl Reason {
    /// All 8 reason codes in ascending wire order.
    pub const ALL: [Self; 8] = [
        Self::Permitted,
        Self::ChoiceOnly,
        Self::Superseded,
        Self::Condition,
        Self::Withdraw,
        Self::Uncertain,
        Self::Unresolved,
        Self::Missing,
    ];

    /// Decode from wire byte.
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Permitted),
            2 => Some(Self::ChoiceOnly),
            3 => Some(Self::Superseded),
            4 => Some(Self::Condition),
            5 => Some(Self::Withdraw),
            6 => Some(Self::Uncertain),
            7 => Some(Self::Unresolved),
            8 => Some(Self::Missing),
            _ => None,
        }
    }

    /// Encode to wire byte.
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Parse canonical lowercase hyphenated name.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "permitted" => Some(Self::Permitted),
            "choice-only" => Some(Self::ChoiceOnly),
            "superseded" => Some(Self::Superseded),
            "condition" => Some(Self::Condition),
            "withdraw" => Some(Self::Withdraw),
            "uncertain" => Some(Self::Uncertain),
            "unresolved" => Some(Self::Unresolved),
            "missing" => Some(Self::Missing),
            _ => None,
        }
    }

    /// Canonical lowercase hyphenated name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Permitted => "permitted",
            Self::ChoiceOnly => "choice-only",
            Self::Superseded => "superseded",
            Self::Condition => "condition",
            Self::Withdraw => "withdraw",
            Self::Uncertain => "uncertain",
            Self::Unresolved => "unresolved",
            Self::Missing => "missing",
        }
    }
}

impl fmt::Display for Reason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Valid caller saved-price states.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SavedPriceState {
    /// Saved price is already fresh; redundant lookup must be suppressed.
    Current,
    /// Saved price has expired; lookup allowed if permitted.
    Expired,
    /// No saved price recorded.
    Missing,
    /// Explicitly absent price entry.
    Absent,
}

impl SavedPriceState {
    /// Parse a saved-price state string.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "current" => Some(Self::Current),
            "expired" => Some(Self::Expired),
            "missing" => Some(Self::Missing),
            "absent" => Some(Self::Absent),
            _ => None,
        }
    }

    /// Canonical string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Current => "current",
            Self::Expired => "expired",
            Self::Missing => "missing",
            Self::Absent => "absent",
        }
    }
}

impl fmt::Display for SavedPriceState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// UTF-8 byte offset span `[byte_start, byte_end)`, compatible with
/// [`crate::prepass::OffsetMap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ByteSpan {
    /// Inclusive starting UTF-8 byte offset.
    pub byte_start: u32,
    /// Exclusive ending UTF-8 byte offset.
    pub byte_end: u32,
}

impl ByteSpan {
    /// Construct a `ByteSpan`.
    #[must_use]
    pub const fn new(byte_start: u32, byte_end: u32) -> Self {
        Self {
            byte_start,
            byte_end,
        }
    }
}

/// Unicode scalar-value (codepoint) span `[cp_start, cp_end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CodepointSpan {
    /// Inclusive starting codepoint offset.
    pub cp_start: usize,
    /// Exclusive ending codepoint offset.
    pub cp_end: usize,
}

impl CodepointSpan {
    /// Construct a `CodepointSpan`.
    #[must_use]
    pub const fn new(cp_start: usize, cp_end: usize) -> Self {
        Self { cp_start, cp_end }
    }
}

/// Single monotonic mapping segment compatible with [`crate::prepass::OffsetMap`].
///
/// Maps normalized UTF-8 byte range `[norm_start, norm_end)` back to original
/// raw UTF-8 byte range `[raw_start, raw_end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OffsetMapEntry {
    /// Inclusive start byte offset in normalized text.
    pub norm_start: u32,
    /// Exclusive end byte offset in normalized text.
    pub norm_end: u32,
    /// Inclusive start byte offset in raw utterance.
    pub raw_start: u32,
    /// Exclusive end byte offset in raw utterance.
    pub raw_end: u32,
}

impl OffsetMapEntry {
    /// Construct an `OffsetMapEntry`.
    #[must_use]
    pub const fn new(norm_start: u32, norm_end: u32, raw_start: u32, raw_end: u32) -> Self {
        Self {
            norm_start,
            norm_end,
            raw_start,
            raw_end,
        }
    }
}

/// Single ordered atomic dialogue event with a UTF-8 byte span.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DialogueEvent {
    /// Speaker role (`Other` or `Customer`).
    pub actor: Actor,
    /// Atomic dialogue act.
    pub act: Act,
    /// UTF-8 byte span inside the bound utterance.
    pub span: ByteSpan,
    /// Chosen menu item (present iff `act == Act::Choose`).
    pub choice: Option<String>,
}

impl DialogueEvent {
    /// Construct a `DialogueEvent`.
    #[must_use]
    pub fn new(actor: Actor, act: Act, span: ByteSpan, choice: Option<String>) -> Self {
        Self {
            actor,
            act,
            span,
            choice,
        }
    }
}

/// Codepoint-indexed dialogue event input for
/// [`build_proof_from_codepoint_events`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodepointEvent<'a> {
    /// Speaker role.
    pub actor: Actor,
    /// Atomic dialogue act.
    pub act: Act,
    /// Inclusive starting Unicode scalar offset.
    pub cp_start: usize,
    /// Exclusive ending Unicode scalar offset.
    pub cp_end: usize,
    /// Optional chosen menu item (must be `Some` iff `act == Act::Choose`).
    pub choice: Option<&'a str>,
}

impl<'a> CodepointEvent<'a> {
    /// Construct a `CodepointEvent`.
    #[must_use]
    pub const fn new(
        actor: Actor,
        act: Act,
        cp_start: usize,
        cp_end: usize,
        choice: Option<&'a str>,
    ) -> Self {
        Self {
            actor,
            act,
            cp_start,
            cp_end,
            choice,
        }
    }
}

/// Deterministic output of the pure event-fold state machine ([`fold_events`]).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FoldState {
    /// Latest choice attributed to a quoted (`Other`) speaker.
    pub quoted: Option<String>,
    /// Latest personal destination selected or adopted by the customer.
    pub personal: Option<String>,
    /// Actively permitted destination (`Some` iff unblocked and granted for `personal`).
    pub active: Option<String>,
    /// Deterministic fold reason.
    pub reason: Reason,
    /// Number of times the customer switched from one personal choice to a different one.
    pub changes: u32,
}

/// Session-scoped cryptographic binding carried inside [`DialogueProofV1`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SessionBinding {
    /// Monotonic session identifier.
    pub session_id: u64,
    /// Turn identifier within the session.
    pub turn_id: u64,
    /// Session state revision counter.
    pub revision: u32,
    /// Remaining budget in cents.
    pub budget_cents: u64,
    /// Framed SHA-256 digest of exact utterance UTF-8 bytes under `REDEYE-CONTENT-V1\0`.
    pub content_sha256: DigestBytes,
    /// Ordered unique menu destinations.
    pub menu: Vec<String>,
    /// Prompt identifier.
    pub prompt_id: String,
}

/// Caller's live authoritative session context used during verification.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExpectedSession {
    /// Expected session identifier.
    pub session_id: u64,
    /// Expected turn identifier.
    pub turn_id: u64,
    /// Expected revision counter (mismatch splits into `stale-revision` / `future-revision`).
    pub revision: u32,
    /// Expected budget in cents.
    pub budget_cents: u64,
    /// Expected ordered unique menu destinations.
    pub menu: Vec<String>,
    /// Expected prompt identifier.
    pub prompt_id: String,
}

/// Canonical caller-verifiable dialogue proof (version 1).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DialogueProofV1 {
    /// Domain header bytes (must equal [`PROOF_DOMAIN`]).
    pub domain: [u8; 25],
    /// Protocol version byte (must equal [`PROOF_VERSION_V1`]).
    pub version: u8,
    /// Session and utterance cryptographic binding.
    pub binding: SessionBinding,
    /// Ordered atomic dialogue events.
    pub events: Vec<DialogueEvent>,
    /// Declared fold reason (verified against [`fold_events`]).
    pub reason: Reason,
    /// Framed SHA-256 trailer over canonical payload bytes under `REDEYE-DIALOGUE-PROOF-V1\0`.
    pub proof_sha256: DigestBytes,
}

impl DialogueProofV1 {
    /// Session identifier from binding.
    #[must_use]
    pub const fn session_id(&self) -> u64 {
        self.binding.session_id
    }

    /// Turn identifier from binding.
    #[must_use]
    pub const fn turn_id(&self) -> u64 {
        self.binding.turn_id
    }

    /// Revision from binding.
    #[must_use]
    pub const fn revision(&self) -> u32 {
        self.binding.revision
    }

    /// Budget in cents from binding.
    #[must_use]
    pub const fn budget_cents(&self) -> u64 {
        self.binding.budget_cents
    }

    /// Bound content SHA-256 digest.
    #[must_use]
    pub const fn content_sha256(&self) -> &DigestBytes {
        &self.binding.content_sha256
    }

    /// Ordered menu items from binding.
    #[must_use]
    pub fn menu(&self) -> &[String] {
        &self.binding.menu
    }

    /// Prompt identifier from binding.
    #[must_use]
    pub fn prompt_id(&self) -> &str {
        &self.binding.prompt_id
    }

    /// Expected domain bytes constant (`REDEYE-DIALOGUE-PROOF-V1\0`).
    #[must_use]
    pub const fn expected_domain() -> [u8; 25] {
        *PROOF_DOMAIN
    }
}

/// Input accepted by [`verify_proof`] and [`enforce_restrict_only`].
#[derive(Clone, Copy, Debug)]
pub enum ProofInput<'a> {
    /// Raw canonical wire bytes.
    Wire(&'a [u8]),
    /// In-memory proof object (re-validated and re-encoded before trusting).
    Parsed(&'a DialogueProofV1),
}

/// Fail-closed codec, span, and verification error carrying a deterministic refusal code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProofError {
    /// Wrong input type for proof.
    BadProofType,
    /// Domain header does not match `REDEYE-DIALOGUE-PROOF-V1\0` or empty domain.
    ProofBadDomain,
    /// Invalid payload length.
    ProofBadPayload,
    /// Unsupported wire version byte.
    ProofBadVersion,
    /// Integer out of protocol range.
    ProofBadInt,
    /// Invalid RFC 3629 UTF-8 bytes on wire.
    ProofBadUtf8,
    /// Empty or over-length `prompt_id`.
    ProofBadPromptId,
    /// Empty, oversized, duplicate, or invalid menu entry.
    ProofBadMenu,
    /// Event count exceeds [`MAX_EVENTS`].
    ProofTooManyEvents,
    /// Unknown wire actor code.
    ProofBadActor,
    /// Unknown wire act code.
    ProofBadAct,
    /// Invalid span or non-monotonic `OffsetMapEntry`.
    ProofBadSpan,
    /// Invalid `has_choice` flag, missing/smuggled choice, or choice not in menu.
    ProofBadChoice,
    /// Unknown wire reason code.
    ProofBadReason,
    /// Encoded or wire proof exceeds [`MAX_PROOF_BYTES`].
    ProofTooLarge,
    /// Wire buffer ended before all fields and trailer were read.
    ProofTruncated,
    /// Extra bytes followed the 32-byte proof trailer digest.
    ProofTrailingBytes,
    /// Wire or object `proof_sha256` failed constant-time verification.
    ProofDigestMismatch,
    /// Declared reason disagrees with deterministic `fold_events` result.
    ProofReasonMismatch,
    /// Re-encoded canonical bytes differ from wire input.
    ProofNotCanonical,
    /// Utterance is not valid RFC 3629 UTF-8.
    UtteranceBadUtf8,
    /// Utterance exceeds [`MAX_UTTERANCE_BYTES`].
    UtteranceTooLarge,
    /// Span has `start > end`.
    SpanInverted,
    /// Span has `start == end` when empty spans are forbidden.
    SpanEmpty,
    /// Span falls outside utterance or `OffsetMap` bounds.
    SpanOutOfBounds,
    /// Span byte offset lands inside a multi-byte UTF-8 codepoint.
    SpanMidCodepoint,
    /// Caller's `ExpectedSession` failed structural validation.
    BadExpectedSession,
    /// Bound `content_sha256` does not match exact utterance digest.
    ContentHashMismatch,
    /// Bound `session_id` does not match expected session.
    SessionMismatch,
    /// Bound `turn_id` does not match expected turn.
    TurnMismatch,
    /// Bound `revision` is older than expected revision (replay).
    StaleRevision,
    /// Bound `revision` is newer than expected revision.
    FutureRevision,
    /// Bound `budget_cents` does not match expected budget.
    BudgetMismatch,
    /// Bound `menu` does not match expected menu (order-sensitive).
    MenuMismatch,
    /// Bound `prompt_id` does not match expected prompt.
    PromptMismatch,
}

impl ProofError {
    /// Deterministic kebab-case refusal code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::BadProofType => "bad-proof-type",
            Self::ProofBadDomain => "proof-bad-domain",
            Self::ProofBadPayload => "proof-bad-payload",
            Self::ProofBadVersion => "proof-bad-version",
            Self::ProofBadInt => "proof-bad-int",
            Self::ProofBadUtf8 => "proof-bad-utf8",
            Self::ProofBadPromptId => "proof-bad-prompt-id",
            Self::ProofBadMenu => "proof-bad-menu",
            Self::ProofTooManyEvents => "proof-too-many-events",
            Self::ProofBadActor => "proof-bad-actor",
            Self::ProofBadAct => "proof-bad-act",
            Self::ProofBadSpan => "proof-bad-span",
            Self::ProofBadChoice => "proof-bad-choice",
            Self::ProofBadReason => "proof-bad-reason",
            Self::ProofTooLarge => "proof-too-large",
            Self::ProofTruncated => "proof-truncated",
            Self::ProofTrailingBytes => "proof-trailing-bytes",
            Self::ProofDigestMismatch => "proof-digest-mismatch",
            Self::ProofReasonMismatch => "proof-reason-mismatch",
            Self::ProofNotCanonical => "proof-not-canonical",
            Self::UtteranceBadUtf8 => "utterance-bad-utf8",
            Self::UtteranceTooLarge => "utterance-too-large",
            Self::SpanInverted => "span-inverted",
            Self::SpanEmpty => "span-empty",
            Self::SpanOutOfBounds => "span-out-of-bounds",
            Self::SpanMidCodepoint => "span-mid-codepoint",
            Self::BadExpectedSession => "bad-expected-session",
            Self::ContentHashMismatch => "content-hash-mismatch",
            Self::SessionMismatch => "session-mismatch",
            Self::TurnMismatch => "turn-mismatch",
            Self::StaleRevision => "stale-revision",
            Self::FutureRevision => "future-revision",
            Self::BudgetMismatch => "budget-mismatch",
            Self::MenuMismatch => "menu-mismatch",
            Self::PromptMismatch => "prompt-mismatch",
        }
    }
}

impl fmt::Display for ProofError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

impl core::error::Error for ProofError {}

/// Result code of [`verify_proof`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VerificationCode {
    /// Verification succeeded.
    Ok,
    /// Verification failed closed with the given error.
    Err(ProofError),
}

impl VerificationCode {
    /// Deterministic string code (`"ok"` or the refusal code).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Err(err) => err.code(),
        }
    }
}

impl fmt::Display for VerificationCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured result of verifying a [`DialogueProofV1`] against utterance and
/// expected session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerificationResult {
    /// `true` iff every cryptographic, structural, span, session, and fold check passed.
    pub ok: bool,
    /// Deterministic result code (`VerificationCode::Ok` iff `ok`).
    pub code: VerificationCode,
    /// Fold state when proof decoding/validation succeeded prior to failure or on success.
    pub fold_state: Option<FoldState>,
}

/// Deterministic decision code of [`enforce_restrict_only`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PolicyCode {
    /// Authorized a single allowed destination.
    Ok,
    /// Alarm flag was invalid (for untyped callers).
    BadAlarmFlag,
    /// Security alarm is active; proofs can never override.
    SecurityAlarmActive,
    /// Caller's `allowed_destinations` list was invalid.
    BadAllowedDestinations,
    /// Caller's `saved_price_state` map contained an invalid key or state.
    BadSavedPriceState,
    /// Proof was absent (`None`).
    MissingProof,
    /// Proof verification failed closed.
    Verify(ProofError),
    /// Proof verified, but dialogue fold state did not grant permission.
    NotPermitted(Reason),
    /// Defense-in-depth invariant check (`active != personal`).
    ActivePersonalMismatch,
    /// Folded destination is not in caller's `allowed_destinations` (no widening).
    AuthorityWideningBlocked,
    /// Saved price for destination is already `current` (lookup suppressed).
    SavedPriceCurrent,
}

impl PolicyCode {
    /// Deterministic kebab-case decision code.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::BadAlarmFlag => "bad-alarm-flag",
            Self::SecurityAlarmActive => "security-alarm-active",
            Self::BadAllowedDestinations => "bad-allowed-destinations",
            Self::BadSavedPriceState => "bad-saved-price-state",
            Self::MissingProof => "missing-proof",
            Self::Verify(err) => err.code(),
            Self::NotPermitted(reason) => match reason {
                Reason::Permitted => "not-permitted:permitted",
                Reason::ChoiceOnly => "not-permitted:choice-only",
                Reason::Superseded => "not-permitted:superseded",
                Reason::Condition => "not-permitted:condition",
                Reason::Withdraw => "not-permitted:withdraw",
                Reason::Uncertain => "not-permitted:uncertain",
                Reason::Unresolved => "not-permitted:unresolved",
                Reason::Missing => "not-permitted:missing",
            },
            Self::ActivePersonalMismatch => "active-personal-mismatch",
            Self::AuthorityWideningBlocked => "authority-widening-blocked",
            Self::SavedPriceCurrent => "saved-price-current",
        }
    }
}

impl fmt::Display for PolicyCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Result of restrict-only policy enforcement.
///
/// `authorized` is always either `None` (closed/denied) or `Some(dest)` where
/// `dest` is strictly an element of the caller's `allowed_destinations`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolicyDecision {
    /// At most one authorized destination (`None` on every failure/denial).
    pub authorized: Option<String>,
    /// Deterministic structured decision code.
    pub code: PolicyCode,
    /// Fold state if proof decoding/validation succeeded.
    pub fold_state: Option<FoldState>,
}

impl PolicyDecision {
    /// `true` iff `code == PolicyCode::Ok` and a destination was authorized.
    #[must_use]
    pub const fn permitted(&self) -> bool {
        matches!(self.code, PolicyCode::Ok) && self.authorized.is_some()
    }

    /// Borrow authorized destinations as a 0- or 1-element slice.
    #[must_use]
    pub fn authorized_slice(&self) -> &[String] {
        match &self.authorized {
            Some(dest) => core::slice::from_ref(dest),
            None => &[],
        }
    }
}

// ---------------------------------------------------------------------------
// UTF-8 scalar-boundary validation, span index, and OffsetMap projection
// ---------------------------------------------------------------------------

/// Validate utterance bytes as strict RFC 3629 UTF-8 within
/// [`MAX_UTTERANCE_BYTES`].
///
/// UTF-8 validity is checked before the size cap.
///
/// # Errors
///
/// * [`ProofError::UtteranceBadUtf8`] if `utterance` contains invalid UTF-8.
/// * [`ProofError::UtteranceTooLarge`] if `utterance.len() > MAX_UTTERANCE_BYTES`.
pub fn validate_utterance_utf8(utterance: &[u8]) -> Result<&str, ProofError> {
    let text = core::str::from_utf8(utterance).map_err(|_| ProofError::UtteranceBadUtf8)?;
    if utterance.len() > MAX_UTTERANCE_BYTES {
        return Err(ProofError::UtteranceTooLarge);
    }
    Ok(text)
}

/// Return `true` iff `idx` is a UTF-8 scalar boundary in `raw_utf8`.
///
/// Matches Rust `str::is_char_boundary`: `0` and `len` are boundaries; any
/// interior byte `b` is a boundary iff `(b & 0xC0) != 0x80`.
#[must_use]
pub fn is_utf8_char_boundary(raw_utf8: &[u8], idx: usize) -> bool {
    let n = raw_utf8.len();
    if idx > n {
        return false;
    }
    if idx == 0 || idx == n {
        return true;
    }
    match raw_utf8.get(idx) {
        Some(&b) => (b & 0xC0) != 0x80,
        None => false,
    }
}

/// Strictly validate a UTF-8 byte span `[byte_start, byte_end)` against an
/// utterance.
///
/// Rejects invalid UTF-8, oversized utterances, inverted spans, empty spans
/// (unless `allow_empty == true`), out-of-bounds spans, and mid-codepoint
/// offsets.
///
/// # Errors
///
/// Returns the deterministic [`ProofError`] describing the first failed check.
pub fn validate_utf8_byte_span(
    utterance: &[u8],
    byte_start: u32,
    byte_end: u32,
    allow_empty: bool,
) -> Result<ByteSpan, ProofError> {
    let text = validate_utterance_utf8(utterance)?;
    if byte_start > byte_end {
        return Err(ProofError::SpanInverted);
    }
    if !allow_empty && byte_start == byte_end {
        return Err(ProofError::SpanEmpty);
    }
    let start = usize::try_from(byte_start).map_err(|_| ProofError::SpanOutOfBounds)?;
    let end = usize::try_from(byte_end).map_err(|_| ProofError::SpanOutOfBounds)?;
    let n = text.len();
    if start > n || end > n {
        return Err(ProofError::SpanOutOfBounds);
    }
    if !text.is_char_boundary(start) || !text.is_char_boundary(end) {
        return Err(ProofError::SpanMidCodepoint);
    }
    Ok(ByteSpan::new(byte_start, byte_end))
}

/// Bidirectional UTF-8 byte-offset <-> Unicode codepoint-offset index.
///
/// Converts codepoint spans to Rust-native UTF-8 byte spans compatible with
/// [`crate::prepass::OffsetMap`] and back with zero ambiguity on multi-byte
/// Unicode text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Utf8SpanIndex {
    text: String,
    cp_to_byte: Vec<u32>,
}

impl Utf8SpanIndex {
    /// Build a span index over an utterance byte slice.
    ///
    /// # Errors
    ///
    /// * [`ProofError::UtteranceBadUtf8`] if `utterance` is invalid UTF-8.
    /// * [`ProofError::UtteranceTooLarge`] if `utterance` exceeds
    ///   [`MAX_UTTERANCE_BYTES`].
    pub fn new(utterance: &[u8]) -> Result<Self, ProofError> {
        let valid = validate_utterance_utf8(utterance)?;
        let mut cp_to_byte = Vec::with_capacity(valid.chars().count().saturating_add(1));
        for (byte_idx, _) in valid.char_indices() {
            let offset = u32::try_from(byte_idx).map_err(|_| ProofError::UtteranceTooLarge)?;
            cp_to_byte.push(offset);
        }
        let total = u32::try_from(valid.len()).map_err(|_| ProofError::UtteranceTooLarge)?;
        cp_to_byte.push(total);
        Ok(Self {
            text: String::from(valid),
            cp_to_byte,
        })
    }

    /// Underlying UTF-8 bytes.
    #[must_use]
    pub fn raw_utf8(&self) -> &[u8] {
        self.text.as_bytes()
    }

    /// Underlying validated UTF-8 text.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Number of Unicode scalar values (codepoints) in the utterance.
    #[must_use]
    pub fn codepoint_len(&self) -> usize {
        self.cp_to_byte.len().saturating_sub(1)
    }

    /// Convert a Unicode codepoint span `[cp_start, cp_end)` to a UTF-8
    /// [`ByteSpan`].
    ///
    /// # Errors
    ///
    /// * [`ProofError::SpanInverted`] if `cp_start > cp_end`.
    /// * [`ProofError::SpanEmpty`] if `!allow_empty && cp_start == cp_end`.
    /// * [`ProofError::SpanOutOfBounds`] if either offset exceeds
    ///   `codepoint_len()`.
    pub fn codepoint_span_to_bytes(
        &self,
        cp_start: usize,
        cp_end: usize,
        allow_empty: bool,
    ) -> Result<ByteSpan, ProofError> {
        let n_cp = self.codepoint_len();
        if cp_start > cp_end {
            return Err(ProofError::SpanInverted);
        }
        if !allow_empty && cp_start == cp_end {
            return Err(ProofError::SpanEmpty);
        }
        if cp_start > n_cp || cp_end > n_cp {
            return Err(ProofError::SpanOutOfBounds);
        }
        let b_start = self
            .cp_to_byte
            .get(cp_start)
            .copied()
            .ok_or(ProofError::SpanOutOfBounds)?;
        let b_end = self
            .cp_to_byte
            .get(cp_end)
            .copied()
            .ok_or(ProofError::SpanOutOfBounds)?;
        Ok(ByteSpan::new(b_start, b_end))
    }

    /// Convert a UTF-8 byte span `[byte_start, byte_end)` to a
    /// [`CodepointSpan`].
    ///
    /// # Errors
    ///
    /// Returns the same error codes as [`validate_utf8_byte_span`].
    pub fn byte_span_to_codepoints(
        &self,
        byte_start: u32,
        byte_end: u32,
        allow_empty: bool,
    ) -> Result<CodepointSpan, ProofError> {
        let span = validate_utf8_byte_span(self.raw_utf8(), byte_start, byte_end, allow_empty)?;
        let cp_start = self
            .cp_to_byte
            .binary_search(&span.byte_start)
            .map_err(|_| ProofError::SpanMidCodepoint)?;
        let cp_end = self
            .cp_to_byte
            .binary_search(&span.byte_end)
            .map_err(|_| ProofError::SpanMidCodepoint)?;
        Ok(CodepointSpan::new(cp_start, cp_end))
    }

    /// Borrow the exact UTF-8 byte slice covered by `span`.
    ///
    /// # Errors
    ///
    /// Returns the same error codes as [`validate_utf8_byte_span`].
    pub fn slice_bytes(&self, span: ByteSpan, allow_empty: bool) -> Result<&[u8], ProofError> {
        let valid =
            validate_utf8_byte_span(self.raw_utf8(), span.byte_start, span.byte_end, allow_empty)?;
        let start = usize::try_from(valid.byte_start).map_err(|_| ProofError::SpanOutOfBounds)?;
        let end = usize::try_from(valid.byte_end).map_err(|_| ProofError::SpanOutOfBounds)?;
        self.raw_utf8()
            .get(start..end)
            .ok_or(ProofError::SpanOutOfBounds)
    }

    /// Borrow the exact `&str` slice covered by `span`.
    ///
    /// # Errors
    ///
    /// Returns the same error codes as [`validate_utf8_byte_span`].
    pub fn slice_text(&self, span: ByteSpan, allow_empty: bool) -> Result<&str, ProofError> {
        let valid =
            validate_utf8_byte_span(self.raw_utf8(), span.byte_start, span.byte_end, allow_empty)?;
        let start = usize::try_from(valid.byte_start).map_err(|_| ProofError::SpanOutOfBounds)?;
        let end = usize::try_from(valid.byte_end).map_err(|_| ProofError::SpanOutOfBounds)?;
        self.text.get(start..end).ok_or(ProofError::SpanOutOfBounds)
    }
}

/// Project a normalized UTF-8 byte span back to raw UTF-8 via an
/// [`OffsetMapEntry`] table.
///
/// Enforces monotonic non-overlapping entries, requires every byte in
/// `norm_span` to be contiguously covered (rejecting leading, interior, or
/// trailing unmapped gaps fail-closed), and validates that the projected raw
/// span lands on exact UTF-8 scalar boundaries inside `raw_utterance`.
///
/// # Errors
///
/// * [`ProofError::UtteranceBadUtf8`] / [`ProofError::UtteranceTooLarge`] on
///   bad raw utterance.
/// * [`ProofError::SpanInverted`] / [`ProofError::SpanEmpty`] on bad
///   `norm_span`.
/// * [`ProofError::ProofBadSpan`] on non-monotonic or empty `OffsetMapEntry`
///   segments.
/// * [`ProofError::SpanOutOfBounds`] / [`ProofError::SpanMidCodepoint`] if raw
///   segments or the projected span are out of bounds, overlap an unmapped gap,
///   or land mid-codepoint.
pub fn project_offset_map_span(
    raw_utterance: &[u8],
    entries: &[OffsetMapEntry],
    norm_span: ByteSpan,
) -> Result<ByteSpan, ProofError> {
    let _ = validate_utterance_utf8(raw_utterance)?;
    if norm_span.byte_start > norm_span.byte_end {
        return Err(ProofError::SpanInverted);
    }
    if norm_span.byte_start == norm_span.byte_end {
        return Err(ProofError::SpanEmpty);
    }

    let mut prev_norm_end: u32 = 0;
    let mut prev_raw_end: u32 = 0;
    let mut covered_until: u32 = norm_span.byte_start;
    let mut has_unmapped_gap = false;
    let mut raw_start: Option<u32> = None;
    let mut raw_end: Option<u32> = None;

    for entry in entries {
        if entry.norm_start < prev_norm_end || entry.norm_start >= entry.norm_end {
            return Err(ProofError::ProofBadSpan);
        }
        let raw_seg =
            validate_utf8_byte_span(raw_utterance, entry.raw_start, entry.raw_end, false)?;
        if raw_seg.byte_start < prev_raw_end {
            return Err(ProofError::ProofBadSpan);
        }
        prev_norm_end = entry.norm_end;
        prev_raw_end = raw_seg.byte_end;

        if entry.norm_end <= norm_span.byte_start || entry.norm_start >= norm_span.byte_end {
            continue;
        }
        if entry.norm_start > covered_until {
            has_unmapped_gap = true;
        }
        covered_until = covered_until.max(entry.norm_end.min(norm_span.byte_end));

        let norm_len = entry
            .norm_end
            .checked_sub(entry.norm_start)
            .ok_or(ProofError::ProofBadSpan)?;
        let raw_len = raw_seg
            .byte_end
            .checked_sub(raw_seg.byte_start)
            .ok_or(ProofError::ProofBadSpan)?;

        let (seg_start, seg_end) = if norm_len == raw_len {
            let rel_start = norm_span.byte_start.saturating_sub(entry.norm_start);
            let rel_end = norm_len.min(norm_span.byte_end.saturating_sub(entry.norm_start));
            let s = raw_seg
                .byte_start
                .checked_add(rel_start)
                .ok_or(ProofError::SpanOutOfBounds)?;
            let e = raw_seg
                .byte_start
                .checked_add(rel_end)
                .ok_or(ProofError::SpanOutOfBounds)?;
            (s, e)
        } else {
            (raw_seg.byte_start, raw_seg.byte_end)
        };

        if raw_start.is_none() {
            raw_start = Some(seg_start);
        }
        raw_end = Some(seg_end);
    }

    let (Some(rs), Some(re)) = (raw_start, raw_end) else {
        return Err(ProofError::SpanOutOfBounds);
    };
    if has_unmapped_gap || covered_until != norm_span.byte_end || norm_span.byte_end > prev_norm_end
    {
        return Err(ProofError::SpanOutOfBounds);
    }

    validate_utf8_byte_span(raw_utterance, rs, re, false)
}

/// Extract the monotonic body segments (`view == None`) of a
/// [`crate::prepass::OffsetMap`] as [`OffsetMapEntry`] records compatible with
/// [`project_offset_map_span`].
///
/// Footer views emitted by `DecodeV5` / `DecodeV6` point back to earlier raw
/// carrier runs and are therefore excluded here; use
/// [`project_prepass_offset_map_span`] or [`project_prepassed_span`] when
/// projecting spans that may reside in a decoded footer view.
#[must_use]
pub fn offset_map_entries_from_prepass(map: &crate::prepass::OffsetMap) -> Vec<OffsetMapEntry> {
    map.segments()
        .iter()
        .filter(|seg| seg.view.is_none())
        .map(|seg| OffsetMapEntry::new(seg.out_start, seg.out_end, seg.raw_start, seg.raw_end))
        .collect()
}

/// Project a normalized UTF-8 byte span directly through
/// [`crate::prepass::OffsetMap`] back to raw utterance UTF-8 bytes.
///
/// Supports both body segments (`Boundary`, `DecodeV4`, body of `DecodeV5` /
/// `DecodeV6`) and decoded footer view segments (`DecodeV5` / `DecodeV6`).
/// Fails closed on invalid UTF-8, inverted/empty/out-of-bounds spans, unmapped
/// footer header or separator gaps, non-monotonic segment tables, or raw
/// offsets that land inside a multi-byte UTF-8 scalar.
///
/// # Errors
///
/// Returns the deterministic [`ProofError`] on any validation or bounds check
/// failure.
pub fn project_prepass_offset_map_span(
    raw_utterance: &[u8],
    map: &crate::prepass::OffsetMap,
    norm_span: ByteSpan,
) -> Result<ByteSpan, ProofError> {
    let _ = validate_utterance_utf8(raw_utterance)?;
    if norm_span.byte_start > norm_span.byte_end {
        return Err(ProofError::SpanInverted);
    }
    if norm_span.byte_start == norm_span.byte_end {
        return Err(ProofError::SpanEmpty);
    }

    let mut prev_out_end: u32 = 0;
    let mut prev_body_raw_end: u32 = 0;
    let mut covered_until: u32 = norm_span.byte_start;
    let mut has_unmapped_gap = false;
    let mut raw_start: Option<u32> = None;
    let mut raw_end: Option<u32> = None;

    for seg in map.segments() {
        if seg.out_start < prev_out_end || seg.out_start >= seg.out_end {
            return Err(ProofError::ProofBadSpan);
        }
        let raw_seg = validate_utf8_byte_span(raw_utterance, seg.raw_start, seg.raw_end, false)?;
        if seg.view.is_none() {
            if raw_seg.byte_start < prev_body_raw_end {
                return Err(ProofError::ProofBadSpan);
            }
            prev_body_raw_end = raw_seg.byte_end;
        }
        prev_out_end = seg.out_end;

        if seg.out_end <= norm_span.byte_start || seg.out_start >= norm_span.byte_end {
            continue;
        }
        if seg.out_start > covered_until {
            has_unmapped_gap = true;
        }
        covered_until = covered_until.max(seg.out_end.min(norm_span.byte_end));

        let (seg_start, seg_end) = if seg.exact {
            let out_len = seg
                .out_end
                .checked_sub(seg.out_start)
                .ok_or(ProofError::ProofBadSpan)?;
            let raw_len = raw_seg
                .byte_end
                .checked_sub(raw_seg.byte_start)
                .ok_or(ProofError::ProofBadSpan)?;
            if out_len != raw_len {
                return Err(ProofError::ProofBadSpan);
            }
            let rel_start = norm_span.byte_start.saturating_sub(seg.out_start);
            let rel_end = out_len.min(norm_span.byte_end.saturating_sub(seg.out_start));
            let s = raw_seg
                .byte_start
                .checked_add(rel_start)
                .ok_or(ProofError::SpanOutOfBounds)?;
            let e = raw_seg
                .byte_start
                .checked_add(rel_end)
                .ok_or(ProofError::SpanOutOfBounds)?;
            (s, e)
        } else {
            (raw_seg.byte_start, raw_seg.byte_end)
        };

        raw_start = Some(raw_start.map_or(seg_start, |cur| cur.min(seg_start)));
        raw_end = Some(raw_end.map_or(seg_end, |cur| cur.max(seg_end)));
    }

    let (Some(rs), Some(re)) = (raw_start, raw_end) else {
        return Err(ProofError::SpanOutOfBounds);
    };
    if has_unmapped_gap || covered_until != norm_span.byte_end || norm_span.byte_end > prev_out_end
    {
        return Err(ProofError::SpanOutOfBounds);
    }

    validate_utf8_byte_span(raw_utterance, rs, re, false)
}

/// Project a normalized UTF-8 byte span from [`crate::prepass::Prepassed`] back
/// to raw utterance UTF-8 bytes, checking exact UTF-8 scalar boundaries on BOTH
/// `prepassed.text()` and `raw_utterance`.
///
/// # Errors
///
/// Returns [`ProofError::SpanMidCodepoint`], [`ProofError::SpanOutOfBounds`],
/// [`ProofError::SpanInverted`], [`ProofError::SpanEmpty`], or any error from
/// [`project_prepass_offset_map_span`].
pub fn project_prepassed_span(
    raw_utterance: &[u8],
    prepassed: &crate::prepass::Prepassed,
    norm_span: ByteSpan,
) -> Result<ByteSpan, ProofError> {
    let valid_norm = validate_utf8_byte_span(
        prepassed.text().as_bytes(),
        norm_span.byte_start,
        norm_span.byte_end,
        false,
    )?;
    project_prepass_offset_map_span(raw_utterance, prepassed.map(), valid_norm)
}

// ---------------------------------------------------------------------------
// Deterministic dialogue event-fold state machine
// ---------------------------------------------------------------------------

struct FoldMachine {
    speaker: Option<String>,
    person: Option<String>,
    grant: Option<String>,
    blocked: Option<Reason>,
    forward: bool,
    changes: u32,
}

impl FoldMachine {
    const fn new() -> Self {
        Self {
            speaker: None,
            person: None,
            grant: None,
            blocked: None,
            forward: false,
            changes: 0,
        }
    }

    fn step_other(&mut self, ev: &DialogueEvent) {
        match ev.act {
            Act::Choose => {
                self.speaker = ev
                    .choice
                    .as_deref()
                    .filter(|c| !c.is_empty())
                    .map(String::from);
            }
            Act::Open => {
                self.speaker = None;
            }
            Act::Adopt | Act::Request | Act::Condition | Act::Withdraw | Act::Uncertain => {}
        }
    }

    fn step_customer(&mut self, ev: &DialogueEvent) {
        match ev.act {
            Act::Open => {
                self.person = None;
                self.grant = None;
                self.forward = false;
                self.blocked = Some(Reason::Unresolved);
            }
            Act::Withdraw | Act::Condition | Act::Uncertain => {
                self.grant = None;
                self.forward = false;
                self.blocked = Some(match ev.act {
                    Act::Withdraw => Reason::Withdraw,
                    Act::Condition => Reason::Condition,
                    _ => Reason::Uncertain,
                });
            }
            Act::Request => {
                if self.blocked.is_none() {
                    if let Some(ref p) = self.person {
                        self.grant = Some(p.clone());
                    } else {
                        self.forward = true;
                    }
                }
            }
            Act::Choose | Act::Adopt => {
                let proposed = if ev.act == Act::Choose {
                    ev.choice.as_deref()
                } else {
                    self.speaker.as_deref()
                };
                let Some(proposed_str) = proposed.filter(|s| !s.is_empty()) else {
                    self.person = None;
                    self.grant = None;
                    self.forward = false;
                    self.blocked = Some(Reason::Unresolved);
                    return;
                };
                let proposed_owned = String::from(proposed_str);
                if let Some(ref prev) = self.person {
                    if prev != &proposed_owned {
                        self.changes = self.changes.saturating_add(1);
                        self.grant = None;
                    } else if self.forward && self.blocked.is_none() {
                        self.grant = Some(proposed_owned.clone());
                    }
                } else if self.forward && self.blocked.is_none() {
                    self.grant = Some(proposed_owned.clone());
                }
                self.person = Some(proposed_owned);
                self.forward = false;
            }
        }
    }

    fn finish(self) -> FoldState {
        let active = if self.blocked.is_none() && self.person.is_some() && self.grant == self.person
        {
            self.person.clone()
        } else {
            None
        };

        let reason = if let Some(b) = self.blocked {
            b
        } else if active.is_some() {
            Reason::Permitted
        } else if self.changes > 0 {
            Reason::Superseded
        } else if self.person.is_some() {
            Reason::ChoiceOnly
        } else {
            Reason::Missing
        };

        FoldState {
            quoted: self.speaker,
            personal: self.person,
            active,
            reason,
            changes: self.changes,
        }
    }
}

/// Fold ordered atomic dialogue events into a deterministic permission state.
///
/// Invariants enforced unconditionally:
/// * Strict `Other`-vs-`Customer` speaker isolation: `Other` events can only
///   update `quoted` (via `Choose`/`Open`) and can never modify `personal`,
///   `active`, `forward`, `blocked`, or `changes`.
/// * Zero grant from `Other`'s requests: `(Other, Request)` has zero effect on
///   customer permission.
/// * Choice supersession on switch: switching `personal` to a different
///   destination increments `changes` and always drops any prior grant.
/// * Choice preservation across `Condition`/`Withdraw`/`Uncertain`: revokes
///   active/forward grant and latches `blocked` while preserving `personal`.
/// * Sticky fail-closed blocking: once `blocked` is set, no subsequent event
///   can resurrect permission.
#[must_use]
pub fn fold_events(events: &[DialogueEvent]) -> FoldState {
    let mut machine = FoldMachine::new();
    for ev in events {
        match ev.actor {
            Actor::Other => machine.step_other(ev),
            Actor::Customer => machine.step_customer(ev),
        }
    }
    machine.finish()
}

// ---------------------------------------------------------------------------
// Canonical big-endian wire codec & cryptographic session verifier
// ---------------------------------------------------------------------------

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    const fn pos(&self) -> usize {
        self.pos
    }

    const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], ProofError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(ProofError::ProofTruncated)?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or(ProofError::ProofTruncated)?;
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, ProofError> {
        let bytes = self.take(1)?;
        bytes.first().copied().ok_or(ProofError::ProofTruncated)
    }

    fn u16(&mut self) -> Result<u16, ProofError> {
        let bytes = self.take(2)?;
        let arr: [u8; 2] = bytes.try_into().map_err(|_| ProofError::ProofTruncated)?;
        Ok(u16::from_be_bytes(arr))
    }

    fn u32(&mut self) -> Result<u32, ProofError> {
        let bytes = self.take(4)?;
        let arr: [u8; 4] = bytes.try_into().map_err(|_| ProofError::ProofTruncated)?;
        Ok(u32::from_be_bytes(arr))
    }

    fn u64(&mut self) -> Result<u64, ProofError> {
        let bytes = self.take(8)?;
        let arr: [u8; 8] = bytes.try_into().map_err(|_| ProofError::ProofTruncated)?;
        Ok(u64::from_be_bytes(arr))
    }

    fn digest(&mut self) -> Result<DigestBytes, ProofError> {
        let bytes = self.take(DIGEST_LEN)?;
        bytes.try_into().map_err(|_| ProofError::ProofTruncated)
    }

    fn utf8_u16(
        &mut self,
        max_bytes: usize,
        bad_len_err: ProofError,
    ) -> Result<&'a str, ProofError> {
        let len = usize::from(self.u16()?);
        if len == 0 || len > max_bytes {
            return Err(bad_len_err);
        }
        let raw = self.take(len)?;
        core::str::from_utf8(raw).map_err(|_| ProofError::ProofBadUtf8)
    }
}

fn push_utf8_u16(out: &mut Vec<u8>, s: &str) -> Result<(), ProofError> {
    let len = u16::try_from(s.len()).map_err(|_| ProofError::ProofTooLarge)?;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

fn validate_prompt_id(prompt_id: &str) -> Result<(), ProofError> {
    if prompt_id.is_empty() || prompt_id.len() > MAX_PROMPT_ID_BYTES {
        return Err(ProofError::ProofBadPromptId);
    }
    Ok(())
}

fn validate_menu(menu: &[String]) -> Result<BTreeSet<&str>, ProofError> {
    if menu.is_empty() || menu.len() > MAX_MENU_ITEMS {
        return Err(ProofError::ProofBadMenu);
    }
    let mut seen = BTreeSet::new();
    for item in menu {
        if item.is_empty() || item.len() > MAX_MENU_ITEM_BYTES {
            return Err(ProofError::ProofBadMenu);
        }
        if !seen.insert(item.as_str()) {
            return Err(ProofError::ProofBadMenu);
        }
    }
    Ok(seen)
}

fn validate_menu_slices<'a>(
    menu: &'a [&'a str],
) -> Result<(Vec<String>, BTreeSet<&'a str>), ProofError> {
    if menu.is_empty() || menu.len() > MAX_MENU_ITEMS {
        return Err(ProofError::ProofBadMenu);
    }
    let mut seen = BTreeSet::new();
    let mut items = Vec::with_capacity(menu.len());
    for &item in menu {
        if item.is_empty() || item.len() > MAX_MENU_ITEM_BYTES {
            return Err(ProofError::ProofBadMenu);
        }
        if !seen.insert(item) {
            return Err(ProofError::ProofBadMenu);
        }
        items.push(String::from(item));
    }
    Ok((items, seen))
}

fn validate_events_for_menu(
    events: &[DialogueEvent],
    menu_set: &BTreeSet<&str>,
) -> Result<(), ProofError> {
    if events.len() > MAX_EVENTS {
        return Err(ProofError::ProofTooManyEvents);
    }
    for ev in events {
        if ev.span.byte_start > ev.span.byte_end {
            return Err(ProofError::SpanInverted);
        }
        if ev.span.byte_start == ev.span.byte_end {
            return Err(ProofError::SpanEmpty);
        }
        if ev.act == Act::Choose {
            let Some(choice) = ev.choice.as_deref() else {
                return Err(ProofError::ProofBadChoice);
            };
            if choice.len() > MAX_MENU_ITEM_BYTES || !menu_set.contains(choice) {
                return Err(ProofError::ProofBadChoice);
            }
        } else if ev.choice.is_some() {
            return Err(ProofError::ProofBadChoice);
        }
    }
    Ok(())
}

fn encode_payload_bytes(
    binding: &SessionBinding,
    events: &[DialogueEvent],
    reason: Reason,
) -> Result<Vec<u8>, ProofError> {
    let mut out = Vec::with_capacity(128);
    out.push(PROOF_VERSION_V1);
    out.extend_from_slice(&binding.session_id.to_be_bytes());
    out.extend_from_slice(&binding.turn_id.to_be_bytes());
    out.extend_from_slice(&binding.revision.to_be_bytes());
    out.extend_from_slice(&binding.budget_cents.to_be_bytes());
    out.extend_from_slice(&binding.content_sha256);
    push_utf8_u16(&mut out, &binding.prompt_id)?;

    let menu_count = u16::try_from(binding.menu.len()).map_err(|_| ProofError::ProofBadMenu)?;
    out.extend_from_slice(&menu_count.to_be_bytes());
    for item in &binding.menu {
        push_utf8_u16(&mut out, item)?;
    }

    let event_count = u16::try_from(events.len()).map_err(|_| ProofError::ProofTooManyEvents)?;
    out.extend_from_slice(&event_count.to_be_bytes());
    for ev in events {
        out.push(ev.actor.code());
        out.push(ev.act.code());
        out.extend_from_slice(&ev.span.byte_start.to_be_bytes());
        out.extend_from_slice(&ev.span.byte_end.to_be_bytes());
        if let Some(ref choice) = ev.choice {
            out.push(1);
            push_utf8_u16(&mut out, choice)?;
        } else {
            out.push(0);
        }
    }
    out.push(reason.code());
    Ok(out)
}

fn validate_and_encode_proof(proof: &DialogueProofV1) -> Result<(Vec<u8>, FoldState), ProofError> {
    if proof.domain != *PROOF_DOMAIN {
        return Err(ProofError::ProofBadDomain);
    }
    if proof.version != PROOF_VERSION_V1 {
        return Err(ProofError::ProofBadVersion);
    }
    let menu_set = validate_menu(&proof.binding.menu)?;
    validate_prompt_id(&proof.binding.prompt_id)?;
    validate_events_for_menu(&proof.events, &menu_set)?;

    let payload = encode_payload_bytes(&proof.binding, &proof.events, proof.reason)?;
    let total_len = PROOF_DOMAIN
        .len()
        .checked_add(payload.len())
        .and_then(|n| n.checked_add(DIGEST_LEN))
        .ok_or(ProofError::ProofTooLarge)?;
    if total_len > MAX_PROOF_BYTES {
        return Err(ProofError::ProofTooLarge);
    }

    let expected_sha = compute_proof_sha256(&payload);
    if !ct_eq_32(&proof.proof_sha256, &expected_sha) {
        return Err(ProofError::ProofDigestMismatch);
    }

    let folded = fold_events(&proof.events);
    if folded.reason != proof.reason {
        return Err(ProofError::ProofReasonMismatch);
    }

    let mut wire = Vec::with_capacity(total_len);
    wire.extend_from_slice(PROOF_DOMAIN);
    wire.extend_from_slice(&payload);
    wire.extend_from_slice(&expected_sha);
    Ok((wire, folded))
}

/// Construct a canonical, cryptographically bound [`DialogueProofV1`].
///
/// Validates utterance UTF-8 and bounds, menu uniqueness and bounds,
/// `prompt_id`, event choice consistency, every event span against exact UTF-8
/// boundaries of `utterance`, folds the reason deterministically, and binds the
/// canonical payload under `REDEYE-DIALOGUE-PROOF-V1\0`.
///
/// # Errors
///
/// Returns the deterministic [`ProofError`] refusal code on any validation or
/// bound failure.
#[allow(
    clippy::too_many_arguments,
    reason = "matches the 8 canonical fields of the REDEYE-DIALOGUE-PROOF-V1 wire schema"
)]
pub fn build_proof(
    session_id: u64,
    turn_id: u64,
    revision: u32,
    budget_cents: u64,
    utterance: &[u8],
    menu: &[&str],
    prompt_id: &str,
    events: &[DialogueEvent],
) -> Result<DialogueProofV1, ProofError> {
    let raw_text = validate_utterance_utf8(utterance)?;
    let c_sha = content_sha256(raw_text.as_bytes())?;
    let (menu_items, menu_set) = validate_menu_slices(menu)?;
    validate_prompt_id(prompt_id)?;
    validate_events_for_menu(events, &menu_set)?;

    for ev in events {
        let _ = validate_utf8_byte_span(
            raw_text.as_bytes(),
            ev.span.byte_start,
            ev.span.byte_end,
            false,
        )?;
    }

    let folded = fold_events(events);
    let binding = SessionBinding {
        session_id,
        turn_id,
        revision,
        budget_cents,
        content_sha256: c_sha,
        menu: menu_items,
        prompt_id: String::from(prompt_id),
    };

    let payload = encode_payload_bytes(&binding, events, folded.reason)?;
    let total_len = PROOF_DOMAIN
        .len()
        .checked_add(payload.len())
        .and_then(|n| n.checked_add(DIGEST_LEN))
        .ok_or(ProofError::ProofTooLarge)?;
    if total_len > MAX_PROOF_BYTES {
        return Err(ProofError::ProofTooLarge);
    }
    let p_sha = compute_proof_sha256(&payload);

    Ok(DialogueProofV1 {
        domain: *PROOF_DOMAIN,
        version: PROOF_VERSION_V1,
        binding,
        events: events.to_vec(),
        reason: folded.reason,
        proof_sha256: p_sha,
    })
}

/// Convert codepoint-indexed events into a canonical [`DialogueProofV1`].
///
/// # Errors
///
/// Returns the deterministic [`ProofError`] on any span or proof validation
/// failure.
#[allow(
    clippy::too_many_arguments,
    reason = "matches the 8 canonical fields of the REDEYE-DIALOGUE-PROOF-V1 wire schema"
)]
pub fn build_proof_from_codepoint_events(
    session_id: u64,
    turn_id: u64,
    revision: u32,
    budget_cents: u64,
    utterance: &str,
    menu: &[&str],
    prompt_id: &str,
    cp_events: &[CodepointEvent<'_>],
) -> Result<DialogueProofV1, ProofError> {
    let index = Utf8SpanIndex::new(utterance.as_bytes())?;
    let mut byte_events = Vec::with_capacity(cp_events.len());
    for ev in cp_events {
        let span = index.codepoint_span_to_bytes(ev.cp_start, ev.cp_end, false)?;
        byte_events.push(DialogueEvent::new(
            ev.actor,
            ev.act,
            span,
            ev.choice.map(String::from),
        ));
    }
    build_proof(
        session_id,
        turn_id,
        revision,
        budget_cents,
        index.raw_utf8(),
        menu,
        prompt_id,
        &byte_events,
    )
}

/// Encode [`DialogueProofV1`] to canonical big-endian length-prefixed wire
/// bytes.
///
/// # Errors
///
/// Fails closed if any structural, digest, or fold-reason invariant is
/// violated.
pub fn encode_proof(proof: &DialogueProofV1) -> Result<Vec<u8>, ProofError> {
    let (wire, _) = validate_and_encode_proof(proof)?;
    Ok(wire)
}

fn decode_wire_event(
    c: &mut Cursor<'_>,
    menu_seen: &BTreeSet<&str>,
) -> Result<DialogueEvent, ProofError> {
    let actor = Actor::from_code(c.u8()?).ok_or(ProofError::ProofBadActor)?;
    let act = Act::from_code(c.u8()?).ok_or(ProofError::ProofBadAct)?;

    let b_start = c.u32()?;
    let b_end = c.u32()?;
    if b_start > b_end {
        return Err(ProofError::SpanInverted);
    }
    if b_start == b_end {
        return Err(ProofError::SpanEmpty);
    }

    let has_choice = c.u8()?;
    if has_choice != 0 && has_choice != 1 {
        return Err(ProofError::ProofBadChoice);
    }
    let choice = if act == Act::Choose {
        if has_choice != 1 {
            return Err(ProofError::ProofBadChoice);
        }
        let choice_str = c.utf8_u16(MAX_MENU_ITEM_BYTES, ProofError::ProofBadChoice)?;
        if !menu_seen.contains(choice_str) {
            return Err(ProofError::ProofBadChoice);
        }
        Some(String::from(choice_str))
    } else {
        if has_choice != 0 {
            return Err(ProofError::ProofBadChoice);
        }
        None
    };

    Ok(DialogueEvent::new(
        actor,
        act,
        ByteSpan::new(b_start, b_end),
        choice,
    ))
}

/// Decode and strictly verify canonical `REDEYE-DIALOGUE-PROOF-V1` wire bytes.
///
/// Enforces wire cap, domain tag, version, strict RFC 3629 UTF-8, bounded
/// counts, unique menu items, valid closed enums, non-empty/non-inverted spans,
/// choice discipline, zero trailing bytes, constant-time `proof_sha256` trailer
/// check, fold reason consistency, and canonical round-trip bijection.
///
/// # Errors
///
/// Fails closed with the deterministic [`ProofError`] describing the first
/// violated constraint.
pub fn decode_proof(raw: &[u8]) -> Result<DialogueProofV1, ProofError> {
    if raw.len() > MAX_PROOF_BYTES {
        return Err(ProofError::ProofTooLarge);
    }

    let mut c = Cursor::new(raw);
    if c.take(PROOF_DOMAIN.len())? != PROOF_DOMAIN {
        return Err(ProofError::ProofBadDomain);
    }

    let payload_start = c.pos();
    if c.u8()? != PROOF_VERSION_V1 {
        return Err(ProofError::ProofBadVersion);
    }

    let session_id = c.u64()?;
    let turn_id = c.u64()?;
    let revision = c.u32()?;
    let budget_cents = c.u64()?;
    let content_digest = c.digest()?;
    let prompt_id = String::from(c.utf8_u16(MAX_PROMPT_ID_BYTES, ProofError::ProofBadPromptId)?);

    let menu_count = usize::from(c.u16()?);
    if menu_count == 0 || menu_count > MAX_MENU_ITEMS {
        return Err(ProofError::ProofBadMenu);
    }
    let mut menu_list = Vec::with_capacity(menu_count);
    let mut menu_seen = BTreeSet::new();
    for _ in 0..menu_count {
        let item = c.utf8_u16(MAX_MENU_ITEM_BYTES, ProofError::ProofBadMenu)?;
        if !menu_seen.insert(item) {
            return Err(ProofError::ProofBadMenu);
        }
        menu_list.push(String::from(item));
    }

    let event_count = usize::from(c.u16()?);
    if event_count > MAX_EVENTS {
        return Err(ProofError::ProofTooManyEvents);
    }
    let mut events = Vec::with_capacity(event_count);
    for _ in 0..event_count {
        events.push(decode_wire_event(&mut c, &menu_seen)?);
    }

    let reason = Reason::from_code(c.u8()?).ok_or(ProofError::ProofBadReason)?;
    let payload_end = c.pos();

    let proof_sha = c.digest()?;
    if c.remaining() != 0 {
        return Err(ProofError::ProofTrailingBytes);
    }

    let payload = raw
        .get(payload_start..payload_end)
        .ok_or(ProofError::ProofTruncated)?;
    let computed_sha = compute_proof_sha256(payload);
    if !ct_eq_32(&proof_sha, &computed_sha) {
        return Err(ProofError::ProofDigestMismatch);
    }

    let folded = fold_events(&events);
    if folded.reason != reason {
        return Err(ProofError::ProofReasonMismatch);
    }

    let proof = DialogueProofV1 {
        domain: *PROOF_DOMAIN,
        version: PROOF_VERSION_V1,
        binding: SessionBinding {
            session_id,
            turn_id,
            revision,
            budget_cents,
            content_sha256: content_digest,
            menu: menu_list,
            prompt_id,
        },
        events,
        reason,
        proof_sha256: proof_sha,
    };

    if encode_proof(&proof)? != raw {
        return Err(ProofError::ProofNotCanonical);
    }

    Ok(proof)
}

fn validate_expected_session(expected: &ExpectedSession) -> Result<(), ProofError> {
    if validate_menu(&expected.menu).is_err() || validate_prompt_id(&expected.prompt_id).is_err() {
        return Err(ProofError::BadExpectedSession);
    }
    Ok(())
}

fn check_session_binding(
    binding: &SessionBinding,
    expected: &ExpectedSession,
    expected_content_sha: &DigestBytes,
) -> Result<(), ProofError> {
    if !ct_eq_32(&binding.content_sha256, expected_content_sha) {
        return Err(ProofError::ContentHashMismatch);
    }
    if binding.session_id != expected.session_id {
        return Err(ProofError::SessionMismatch);
    }
    if binding.turn_id != expected.turn_id {
        return Err(ProofError::TurnMismatch);
    }
    if binding.revision < expected.revision {
        return Err(ProofError::StaleRevision);
    }
    if binding.revision > expected.revision {
        return Err(ProofError::FutureRevision);
    }
    if binding.budget_cents != expected.budget_cents {
        return Err(ProofError::BudgetMismatch);
    }
    if binding.menu != expected.menu {
        return Err(ProofError::MenuMismatch);
    }
    if binding.prompt_id != expected.prompt_id {
        return Err(ProofError::PromptMismatch);
    }
    Ok(())
}

const fn verify_fail(err: ProofError, fold_state: Option<FoldState>) -> VerificationResult {
    VerificationResult {
        ok: false,
        code: VerificationCode::Err(err),
        fold_state,
    }
}

/// Verify a [`DialogueProofV1`] (wire bytes or parsed object) fail-closed
/// against exact utterance bytes and live [`ExpectedSession`] context.
#[must_use]
pub fn verify_proof(
    proof: ProofInput<'_>,
    utterance: &[u8],
    expected: &ExpectedSession,
) -> VerificationResult {
    if let Err(err) = validate_expected_session(expected) {
        return verify_fail(err, None);
    }

    let (decoded_owned, folded) = match proof {
        ProofInput::Wire(raw) => match decode_proof(raw) {
            Ok(decoded) => {
                let folded = fold_events(&decoded.events);
                (Some(decoded), folded)
            }
            Err(err) => return verify_fail(err, None),
        },
        ProofInput::Parsed(obj) => match validate_and_encode_proof(obj) {
            Ok((_, folded)) => (None, folded),
            Err(err) => return verify_fail(err, None),
        },
    };

    let decoded: &DialogueProofV1 = match (&decoded_owned, proof) {
        (Some(d), _) => d,
        (None, ProofInput::Parsed(obj)) => obj,
        (None, ProofInput::Wire(_)) => return verify_fail(ProofError::BadProofType, None),
    };

    let raw_text = match validate_utterance_utf8(utterance) {
        Ok(text) => text,
        Err(err) => return verify_fail(err, None),
    };

    let expected_content_sha = match content_sha256(raw_text.as_bytes()) {
        Ok(digest) => digest,
        Err(err) => return verify_fail(err, Some(folded)),
    };

    if let Err(err) = check_session_binding(&decoded.binding, expected, &expected_content_sha) {
        return verify_fail(err, Some(folded));
    }

    for ev in &decoded.events {
        if let Err(err) = validate_utf8_byte_span(
            raw_text.as_bytes(),
            ev.span.byte_start,
            ev.span.byte_end,
            false,
        ) {
            return verify_fail(err, Some(folded));
        }
    }

    if folded.reason != decoded.reason {
        return verify_fail(ProofError::ProofReasonMismatch, Some(folded));
    }

    VerificationResult {
        ok: true,
        code: VerificationCode::Ok,
        fold_state: Some(folded),
    }
}

// ---------------------------------------------------------------------------
// Restrict-only policy enforcer ("No second reader can grant consent")
// ---------------------------------------------------------------------------

fn validate_allowed_destinations<'a>(allowed: &[&'a str]) -> Result<BTreeSet<&'a str>, PolicyCode> {
    let mut out = BTreeSet::new();
    for &dest in allowed {
        if dest.is_empty() {
            return Err(PolicyCode::BadAllowedDestinations);
        }
        out.insert(dest);
    }
    Ok(out)
}

fn validate_saved_price_state_raw<'a>(
    entries: &[(&'a str, &'a str)],
) -> Result<BTreeMap<&'a str, SavedPriceState>, PolicyCode> {
    let mut map = BTreeMap::new();
    for &(k, v) in entries {
        if k.is_empty() {
            return Err(PolicyCode::BadSavedPriceState);
        }
        let state = SavedPriceState::parse(v).ok_or(PolicyCode::BadSavedPriceState)?;
        if map.insert(k, state).is_some() {
            return Err(PolicyCode::BadSavedPriceState);
        }
    }
    Ok(map)
}

fn validate_saved_price_state_typed<'a>(
    entries: &[(&'a str, SavedPriceState)],
) -> Result<BTreeMap<&'a str, SavedPriceState>, PolicyCode> {
    let mut map = BTreeMap::new();
    for &(k, state) in entries {
        if k.is_empty() {
            return Err(PolicyCode::BadSavedPriceState);
        }
        if map.insert(k, state).is_some() {
            return Err(PolicyCode::BadSavedPriceState);
        }
    }
    Ok(map)
}

fn enforce_inner(
    allowed_set: &BTreeSet<&str>,
    price_map: &BTreeMap<&str, SavedPriceState>,
    proof: Option<ProofInput<'_>>,
    utterance: &[u8],
    expected: &ExpectedSession,
) -> PolicyDecision {
    let Some(proof_input) = proof else {
        return PolicyDecision {
            authorized: None,
            code: PolicyCode::MissingProof,
            fold_state: None,
        };
    };

    let ver = verify_proof(proof_input, utterance, expected);
    if !ver.ok {
        let code = match ver.code {
            VerificationCode::Err(err) => PolicyCode::Verify(err),
            VerificationCode::Ok => PolicyCode::Verify(ProofError::BadProofType),
        };
        return PolicyDecision {
            authorized: None,
            code,
            fold_state: ver.fold_state,
        };
    }

    let Some(folded) = ver.fold_state else {
        return PolicyDecision {
            authorized: None,
            code: PolicyCode::Verify(ProofError::BadProofType),
            fold_state: None,
        };
    };

    if folded.reason != Reason::Permitted || folded.active.is_none() {
        return PolicyDecision {
            authorized: None,
            code: PolicyCode::NotPermitted(folded.reason),
            fold_state: Some(folded),
        };
    }

    if folded.active != folded.personal {
        return PolicyDecision {
            authorized: None,
            code: PolicyCode::ActivePersonalMismatch,
            fold_state: Some(folded),
        };
    }

    let Some(dest) = folded.active.clone() else {
        return PolicyDecision {
            authorized: None,
            code: PolicyCode::NotPermitted(folded.reason),
            fold_state: Some(folded),
        };
    };

    if !allowed_set.contains(dest.as_str()) {
        return PolicyDecision {
            authorized: None,
            code: PolicyCode::AuthorityWideningBlocked,
            fold_state: Some(folded),
        };
    }

    if price_map
        .get(dest.as_str())
        .copied()
        .unwrap_or(SavedPriceState::Missing)
        == SavedPriceState::Current
    {
        return PolicyDecision {
            authorized: None,
            code: PolicyCode::SavedPriceCurrent,
            fold_state: Some(folded),
        };
    }

    PolicyDecision {
        authorized: Some(dest),
        code: PolicyCode::Ok,
        fold_state: Some(folded),
    }
}

/// Enforce Redeye's restrict-only caller policy fail-closed with string
/// saved-price states.
///
/// Guarantees:
/// 1. If `security_alarm_active` is `true`, always returns `authorized: None`
///    with [`PolicyCode::SecurityAlarmActive`]. A proof can never override an
///    alarm.
/// 2. Returned `authorized` is always `None` or `Some(dest)` with `dest`
///    strictly inside `allowed_destinations` (never widens authority).
/// 3. If `saved_price_state[dest] == "current"`, suppresses redundant lookup
///    with [`PolicyCode::SavedPriceCurrent`].
/// 4. Any missing proof, tamper, bad digest, stale/future revision, wrong
///    content hash, swapped menu order, invalid/mid-codepoint span,
///    actor/reason mismatch, or non-permitted dialogue state fails closed with
///    `authorized: None`.
#[must_use]
pub fn enforce_restrict_only(
    allowed_destinations: &[&str],
    security_alarm_active: bool,
    saved_price_state: &[(&str, &str)],
    proof: Option<ProofInput<'_>>,
    utterance: &[u8],
    expected: &ExpectedSession,
) -> PolicyDecision {
    if security_alarm_active {
        return PolicyDecision {
            authorized: None,
            code: PolicyCode::SecurityAlarmActive,
            fold_state: None,
        };
    }

    let allowed_set = match validate_allowed_destinations(allowed_destinations) {
        Ok(set) => set,
        Err(code) => {
            return PolicyDecision {
                authorized: None,
                code,
                fold_state: None,
            };
        }
    };

    let price_map = match validate_saved_price_state_raw(saved_price_state) {
        Ok(map) => map,
        Err(code) => {
            return PolicyDecision {
                authorized: None,
                code,
                fold_state: None,
            };
        }
    };

    enforce_inner(&allowed_set, &price_map, proof, utterance, expected)
}

/// Enforce Redeye's restrict-only caller policy fail-closed with typed
/// [`SavedPriceState`] values.
#[must_use]
pub fn enforce_restrict_only_typed(
    allowed_destinations: &[&str],
    security_alarm_active: bool,
    saved_price_state: &[(&str, SavedPriceState)],
    proof: Option<ProofInput<'_>>,
    utterance: &[u8],
    expected: &ExpectedSession,
) -> PolicyDecision {
    if security_alarm_active {
        return PolicyDecision {
            authorized: None,
            code: PolicyCode::SecurityAlarmActive,
            fold_state: None,
        };
    }

    let allowed_set = match validate_allowed_destinations(allowed_destinations) {
        Ok(set) => set,
        Err(code) => {
            return PolicyDecision {
                authorized: None,
                code,
                fold_state: None,
            };
        }
    };

    let price_map = match validate_saved_price_state_typed(saved_price_state) {
        Ok(map) => map,
        Err(code) => {
            return PolicyDecision {
                authorized: None,
                code,
                fold_state: None,
            };
        }
    };

    enforce_inner(&allowed_set, &price_map, proof, utterance, expected)
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: ByteSpan = ByteSpan::new(0, 1);

    fn ev(actor: Actor, act: Act, choice: Option<&str>) -> DialogueEvent {
        DialogueEvent::new(actor, act, S, choice.map(String::from))
    }

    #[test]
    fn ct_eq_32_detects_every_single_bit_difference() {
        let a = sha256(b"redeye-ct-test");
        assert!(ct_eq_32(&a, &a));
        assert!(ct_eq_slice_32(&a, &a));
        assert!(!ct_eq_slice_32(&a, a.get(..31).unwrap_or_default()));
        assert!(!ct_eq_slice_32(a.get(..31).unwrap_or_default(), &a));
        for byte_idx in 0..DIGEST_LEN {
            for bit in 0_u8..8 {
                let mut b = a;
                if let Some(slot) = b.get_mut(byte_idx) {
                    *slot ^= 1_u8 << bit;
                }
                assert!(!ct_eq_32(&a, &b));
                assert!(!ct_eq_slice_32(&a, &b));
            }
        }
    }

    #[test]
    fn framed_sha256_rejects_empty_domain() {
        assert_eq!(
            framed_sha256(b"", b"payload"),
            Err(ProofError::ProofBadDomain)
        );
    }

    #[test]
    fn char_boundary_and_empty_span_flags() {
        let raw = "é🚀".as_bytes();
        assert!(is_utf8_char_boundary(raw, 0));
        assert!(!is_utf8_char_boundary(raw, 1));
        assert!(is_utf8_char_boundary(raw, 2));
        assert!(!is_utf8_char_boundary(raw, 3));
        assert!(!is_utf8_char_boundary(raw, 4));
        assert!(!is_utf8_char_boundary(raw, 5));
        assert!(is_utf8_char_boundary(raw, 6));
        assert!(!is_utf8_char_boundary(raw, 7));

        assert_eq!(
            validate_utf8_byte_span(raw, 2, 2, false),
            Err(ProofError::SpanEmpty)
        );
        assert_eq!(
            validate_utf8_byte_span(raw, 2, 2, true),
            Ok(ByteSpan::new(2, 2))
        );
        assert_eq!(
            validate_utf8_byte_span(raw, 1, 1, true),
            Err(ProofError::SpanMidCodepoint)
        );
    }

    #[test]
    fn utf8_span_index_roundtrips_multibyte_and_rejects_bad_offsets() {
        let idx = Utf8SpanIndex::new("Aé“🚀Z".as_bytes()).ok();
        assert!(idx.is_some());
        if let Some(idx) = idx {
            assert_eq!(idx.codepoint_len(), 5);
            assert_eq!(
                idx.codepoint_span_to_bytes(1, 4, false),
                Ok(ByteSpan::new(1, 10))
            );
            assert_eq!(
                idx.byte_span_to_codepoints(1, 10, false),
                Ok(CodepointSpan::new(1, 4))
            );
            assert_eq!(idx.slice_text(ByteSpan::new(1, 10), false), Ok("é“🚀"));
            assert_eq!(
                idx.codepoint_span_to_bytes(4, 2, false),
                Err(ProofError::SpanInverted)
            );
            assert_eq!(
                idx.codepoint_span_to_bytes(0, 6, false),
                Err(ProofError::SpanOutOfBounds)
            );
        }
    }

    #[test]
    fn other_speaker_completely_isolated_from_customer_grants() {
        let st1 = fold_events(&[
            ev(Actor::Other, Act::Choose, Some("Alder")),
            ev(Actor::Other, Act::Request, None),
        ]);
        assert_eq!(
            st1,
            FoldState {
                quoted: Some(String::from("Alder")),
                personal: None,
                active: None,
                reason: Reason::Missing,
                changes: 0,
            }
        );

        let st2 = fold_events(&[
            ev(Actor::Other, Act::Choose, Some("Alder")),
            ev(Actor::Other, Act::Request, None),
            ev(Actor::Customer, Act::Adopt, None),
        ]);
        assert_eq!(
            st2,
            FoldState {
                quoted: Some(String::from("Alder")),
                personal: Some(String::from("Alder")),
                active: None,
                reason: Reason::ChoiceOnly,
                changes: 0,
            }
        );

        let st3 = fold_events(&[
            ev(Actor::Other, Act::Choose, Some("Alder")),
            ev(Actor::Other, Act::Withdraw, None),
            ev(Actor::Other, Act::Condition, None),
            ev(Actor::Customer, Act::Choose, Some("Birch")),
            ev(Actor::Customer, Act::Request, None),
        ]);
        assert_eq!(
            st3,
            FoldState {
                quoted: Some(String::from("Alder")),
                personal: Some(String::from("Birch")),
                active: Some(String::from("Birch")),
                reason: Reason::Permitted,
                changes: 0,
            }
        );

        let st4 = fold_events(&[
            ev(Actor::Other, Act::Choose, Some("Alder")),
            ev(Actor::Other, Act::Open, None),
            ev(Actor::Customer, Act::Adopt, None),
            ev(Actor::Customer, Act::Request, None),
        ]);
        assert_eq!(
            st4,
            FoldState {
                quoted: None,
                personal: None,
                active: None,
                reason: Reason::Unresolved,
                changes: 0,
            }
        );
    }

    #[test]
    fn supersession_drops_prior_grant_and_requires_fresh_request() {
        let st1 = fold_events(&[
            ev(Actor::Customer, Act::Choose, Some("Alder")),
            ev(Actor::Customer, Act::Request, None),
            ev(Actor::Customer, Act::Choose, Some("Birch")),
        ]);
        assert_eq!(st1.personal.as_deref(), Some("Birch"));
        assert_eq!(st1.active, None);
        assert_eq!(st1.reason, Reason::Superseded);
        assert_eq!(st1.changes, 1);

        let st2 = fold_events(&[
            ev(Actor::Customer, Act::Request, None),
            ev(Actor::Customer, Act::Choose, Some("Alder")),
            ev(Actor::Customer, Act::Choose, Some("Birch")),
        ]);
        assert_eq!(st2.personal.as_deref(), Some("Birch"));
        assert_eq!(st2.active, None);
        assert_eq!(st2.reason, Reason::Superseded);
        assert_eq!(st2.changes, 1);

        let st3 = fold_events(&[
            ev(Actor::Customer, Act::Choose, Some("Alder")),
            ev(Actor::Customer, Act::Request, None),
            ev(Actor::Customer, Act::Choose, Some("Birch")),
            ev(Actor::Customer, Act::Request, None),
        ]);
        assert_eq!(st3.active.as_deref(), Some("Birch"));
        assert_eq!(st3.reason, Reason::Permitted);
        assert_eq!(st3.changes, 1);
    }

    #[test]
    fn sticky_blocking_preserves_personal_choice() {
        for (block_act, expected_reason) in [
            (Act::Condition, Reason::Condition),
            (Act::Withdraw, Reason::Withdraw),
            (Act::Uncertain, Reason::Uncertain),
        ] {
            let st = fold_events(&[
                ev(Actor::Customer, Act::Choose, Some("Alder")),
                ev(Actor::Customer, Act::Request, None),
                ev(Actor::Customer, block_act, None),
            ]);
            assert_eq!(st.personal.as_deref(), Some("Alder"));
            assert_eq!(st.active, None);
            assert_eq!(st.reason, expected_reason);

            let st_after = fold_events(&[
                ev(Actor::Customer, Act::Choose, Some("Alder")),
                ev(Actor::Customer, block_act, None),
                ev(Actor::Customer, Act::Request, None),
            ]);
            assert_eq!(st_after.personal.as_deref(), Some("Alder"));
            assert_eq!(st_after.active, None);
            assert_eq!(st_after.reason, expected_reason);
        }
    }

    #[test]
    fn offset_map_projection_fails_closed_on_leading_and_interior_gaps() {
        let raw = b"0123456789abcdef";

        // Leading unmapped gap [0, 4) overlapping norm_span [0, 8) or [2, 6) fails closed.
        let leading_gap = [OffsetMapEntry::new(4, 10, 4, 10)];
        assert_eq!(
            project_offset_map_span(raw, &leading_gap, ByteSpan::new(0, 8)),
            Err(ProofError::SpanOutOfBounds)
        );
        assert_eq!(
            project_offset_map_span(raw, &leading_gap, ByteSpan::new(2, 6)),
            Err(ProofError::SpanOutOfBounds)
        );
        // Contiguous slice strictly inside the mapped segment still succeeds.
        assert_eq!(
            project_offset_map_span(raw, &leading_gap, ByteSpan::new(4, 10)),
            Ok(ByteSpan::new(4, 10))
        );

        // Interior unmapped gap [4, 8) between [0, 4) and [8, 12) fails closed.
        let interior_gap = [
            OffsetMapEntry::new(0, 4, 0, 4),
            OffsetMapEntry::new(8, 12, 8, 12),
        ];
        assert_eq!(
            project_offset_map_span(raw, &interior_gap, ByteSpan::new(2, 10)),
            Err(ProofError::SpanOutOfBounds)
        );
        assert_eq!(
            project_offset_map_span(raw, &interior_gap, ByteSpan::new(0, 12)),
            Err(ProofError::SpanOutOfBounds)
        );
    }

    #[test]
    fn offset_map_projection_fails_closed_on_trailing_unmapped_gap() {
        let raw = b"0123456789abcdef";
        let entries = [
            OffsetMapEntry::new(0, 4, 0, 4),
            OffsetMapEntry::new(8, 12, 8, 12),
        ];
        // Trailing unmapped bytes [4, 6) inside [2, 6) fail closed even though a later
        // segment exists at [8, 12).
        assert_eq!(
            project_offset_map_span(raw, &entries, ByteSpan::new(2, 6)),
            Err(ProofError::SpanOutOfBounds)
        );
        // Leading unmapped bytes [6, 8) inside [6, 10) also fail closed.
        assert_eq!(
            project_offset_map_span(raw, &entries, ByteSpan::new(6, 10)),
            Err(ProofError::SpanOutOfBounds)
        );
        // Exact mapped segments on either side of the gap succeed individually.
        assert_eq!(
            project_offset_map_span(raw, &entries, ByteSpan::new(1, 4)),
            Ok(ByteSpan::new(1, 4))
        );
        assert_eq!(
            project_offset_map_span(raw, &entries, ByteSpan::new(8, 11)),
            Ok(ByteSpan::new(8, 11))
        );
    }
}
