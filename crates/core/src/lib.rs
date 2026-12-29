//! redeye-core
//!
//! Redeye's model-free core: everything a scan needs except the model.
//! `no_std` plus `alloc`, sans-IO (no file, network, clock or process), and
//! `unsafe` is forbidden.
//!
//! # What is here
//!
//! * [`prepass`]: the text pre-passes (`Boundary`, `DecodeV4` and the bounded,
//!   two-level `DecodeV5`) and the [`prepass::OffsetMap`] from pre-passed
//!   bytes back to the exact raw input bytes they came from.
//! * [`label`]: data labels (influence tags, confidentiality, disclosure
//!   sets, provenance) and their join, which never widens anything.
//! * [`flow`]: the flow facet (trust rank, audience, effects) beside the
//!   label, and the label states known, pending, incomplete and unknown.
//!   Join only restricts; absent is unknown, never public.
//! * [`ir`]: the policy IR and its canonical bytes.
//! * [`appa`]: `OpenAPPA` policy import as the versioned supported profiles
//!   `appa-static-v1` and `appa-v2`, which refuse every unsupported construct
//!   by name and never fall through to a permissive wildcard. [`toml`] is the
//!   bounded reader beneath it.
//! * [`eval`]: the pure evaluator. Facts, a frozen policy and typed evidence
//!   in; a verdict (allow, deny, ask, unknown) and its obligations out.
//! * [`sanitize`]: the built-in outbound DLP sanitizer `OutboundDlpV1`,
//!   which judges whether one search query or fetch URL may leave, and
//!   refuses on any secret, key, credential, local path or private host it
//!   can see.
//! * [`outbound`]: the mandatory outbound checks every externally
//!   transmitting call meets whatever its audience (credentials, keys,
//!   remote images), and the shell's network-capable tool classification.
//! * [`annotate`]: `AnnotateV1`'s bounded codec: the questions a model is
//!   asked about a text and its typed answers.
//! * [`occurrence`]: the approval subject one decision binds and its one-use
//!   life.
//! * [`reasons`]: the stable register of verdict reasons.
//! * [`dialogue_proof`]: canonical `REDEYE-DIALOGUE-PROOF-V1` caller-proof
//!   codec, UTF-8 / [`prepass::OffsetMap`] span projection, deterministic event
//!   fold, and restrict-only policy enforcer.
//! * [`neutral_cal`]: zero-float `Q16` `K`-way neutral-anchor debiasing,
//!   dual-pass `--verify-order` symmetrization, `T >= 1.0` calibration, and
//!   `redeye-decide-v2` / `redeye-receipt-v1` commitments.
//! * [`composed_receipt`]: fail-closed dual-gate composition and verification
//!   (`REDEYE-COMPOSED-RECEIPT-V1`) linking [`dialogue_proof`] and
//!   [`neutral_cal`].
//! * [`multilabel_fold`]: the nine clause event tags as an exact `u16` mask,
//!   their slot-swap involution, and the canonical five-tier expansion of
//!   multi-label clauses into [`dialogue_proof`] events.
//! * [`dual_v4_cal`]: the integer-only `DualV4Calibration` invariant verifier
//!   and the fail-closed dual-model consensus receipt
//!   (`REDEYE-DUAL-CONSENSUS-RECEIPT-V1`) over two [`composed_receipt`]s.
//! * [`hash`]: BLAKE3-256 in the `"REDEYE-CONTENT-V1"` frame, and SHA-256.
//! * [`wire`]: the byte discipline every codec shares, and the digest tags.
//! * [`bounds`]: every bound, as a named constant.
//!
//! # The guarantees
//!
//! **Bytes.** Every encoding is little-endian with bounded, length-prefixed
//! fields; every digest is BLAKE3-256 in the `"REDEYE-CONTENT-V1"` frame
//! under a one-byte structure tag.
//!
//! **State.** None held here. A trajectory's facet only ever becomes more
//! restrictive; an unsettled effect reservation stays until its outcome is
//! known.
//!
//! **Authority.** None: a verdict is additive to whatever already gates an
//! agent, a model's answer only restricts, and an attention mark is met only
//! by a human's approval of the exact action.
//!
//! **Fail closed.** Input past a bound is refused by name, never cut; a
//! construct a profile does not support is refused, never guessed.
//!
//! **Falsifiers.** `tests/algebra.rs` runs the label and facet laws
//! exhaustively over a finite space; `tests/import.rs` refuses every
//! unsupported construct by name; `tests/differential.rs` holds the evaluator
//! to `OpenAPPA`'s documented semantics, case by case; `tests/prepass.rs`
//! holds the pre-passes to their reference definitions' answers and the
//! offset map to the raw bytes; `tests/hash.rs` holds the digests to
//! published and regenerated vectors.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod annotate;
pub mod appa;
pub mod bounds;
#[deny(clippy::float_arithmetic)]
pub mod composed_receipt;
pub mod control_guard;
#[deny(clippy::float_arithmetic)]
pub mod dialogue_proof;
pub mod drift;
#[deny(clippy::float_arithmetic)]
pub mod dual_v4_cal;
pub mod eval;
pub mod flow;
pub mod hash;
pub mod ir;
pub mod label;
pub mod memory_guard;
#[deny(clippy::float_arithmetic)]
pub mod multilabel_fold;
pub mod name;
#[deny(clippy::float_arithmetic)]
pub mod neutral_cal;
pub mod occurrence;
pub mod outbound;
pub mod prepass;
pub mod reasons;
pub mod sanitize;
pub mod scope_guard;
pub mod toml;
pub mod wire;
