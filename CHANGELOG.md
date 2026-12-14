# Changelog

All notable changes to Redeye are documented in this file.

## [Unreleased]

### Added
- **Stateless pinned resident daemon (`redeye daemon`):** Local Unix-domain-socket inference worker (`--daemon auto|require|off`, `--socket`) using a 52-byte little-endian binary protocol (`RDEY` v1) bound to the kit's cryptographic `config_pin` with owner-only `0700`/`0600` directory and lock enforcement (zero `unsafe`). Eliminates per-process cold kit admission on hooks and CLI pipes (1,654 ms → 17 ms warm wall time on short tool outputs).
- **Deterministic multi-threaded Q8 inference (`--threads 1..16`):** Output-partitioned `Executor` trait in `redeye-model` (`#![no_std]`), `ScopedExecutor` in `redeye-cli`, per-pass RoPE sin/cos caching, and parallel row normalization — bit-identical (`0 ULP`) across backends and thread counts `1/2/3/4/8`, delivering 2.5×–3.6× speedups on multi-core CPUs.
- **Single-pass X-Ray:** Classifies document V1/A2 logits and computes X-Ray token spans from a single encoder pass (~2× faster `redeye xray` with 0-ULP document logit parity), plus one-time tokenizer index admission in `LoadedKit`.
- **Turnkey OpenAPPA policy tooling & 7 starter MCP packs (`policies/packs/v1/`):** Curated least-privilege packs for `github`, `filesystem`, `fetch`, `postgres`, `sqlite`, `slack`, and `playwright`, plus `redeye policy packs|compose|draft|simulate|prove` (bounded safety-invariant prover with delta-debugging counterexample shrinking), `redeye explain-flow` (zero-text causal authority timeline), and closed zero-text `audit_v2` JSONL records.
- **Stronger outbound DLP & `DecodeV6`:** Mandatory outbound credential check on all external sinks (including fresh public sessions), pure-Rust Markdown/HTML remote image-exfiltration detector, shell network-sink classification, and bounded iterative `DecodeV6` (`--prepass v6`, depth 3, nested URL/Base64/hex chains, gzip fail-closed refusal) beside an unchanged `DecodeV5`.
- **Multi-host hook adapters & loopback MCP Streamable HTTP proxy:** Shared hook adapter supporting Claude Code, Codex CLI (`Ask` → fail-closed `Deny`), and Cursor (`hooks.json` with `failClosed: true`), plus `redeye mcp-proxy --transport http --listen 127.0.0.1:<port> --upstream http://127.0.0.1:<port>/mcp` with strict RFC 9112 / SSE bounds.
- **Public adversarial & multilingual eval suite (`eval/`) and CI security gate example (`examples/ci-security-gate.yml`).**

### Fixed
- Preserved typed JSON arguments (`Str`, `Strs`, `Other(commitment)`) in `mcp-proxy` instead of stringifying non-string values.
- Reserved OpenAPPA contract effects before dispatch and completed them only on correlated tool success.
- Replaced truncated hook session filenames with domain-separated BLAKE3 digests bound to `policy_digest`.
- Added `--require-audit` fail-closed audit mode, combined task+content settling propagation, strict cascade enforcement when deep kits are missing, and host FP-environment verification on scalar backends.
- Fixed macOS `SO_RCVTIMEO` `EINVAL` handling on peer-closed Unix sockets after `ERROR` frames and eliminated an aarch64 single-variant clippy warning in `crates/simd`.

## [0.1.0] - 2026-12-14

### Added
- Initial public release: pure-Rust, zero-`crates.io`-dependency AI-agent tool firewall (`scan`, `xray`, `mcp-proxy`, `hook claude-code`, `bench`, `kit`, `policy`).
- Deterministic `#![no_std]` `DecodeV5` canonicalizer + `OffsetMap`, OpenAPPA v2 flow policy engine, `OutboundDlpV1` sanitizer, `NATBPE02` byte-level BPE tokenizer, 0-ULP Q8 SIMD kernels (`AVX2`, `AVX-512BW`, `AVX-512 VNNI`, Apple Silicon `NEON`, `Scalar`), and `XRaySpanHead` raw-byte attribution.
- Apache-2.0 model kits `redeye-e-150m-0.1` and `redeye-e-380m-0.1` published on Hugging Face.
