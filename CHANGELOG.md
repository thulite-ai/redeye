# Changelog

All notable changes to Redeye are documented in this file.

## [0.2.0] - 2026-12-16

### Added
- **Sovereign from-scratch Apache-2.0 foundation encoders (`redeye-e-150m-0.2` & `redeye-e-25m-0.2`, `model_card_v4.bin`):** Trained from random initialization (zero borrowed upstream weights, zero Gemini/AI Studio distillation) using `ModernELECTRA` (RTD + BWR), `Muon` + `WSD`, `Platonic JEPA / SIGReg` at full `seq_len = 2048`, exact Rust `Q8` STE (`q8-i32-sequential-v1`), Shared-Basin `MEAN-3` Model Soup (`150M`, `~222 MiB`), and sovereign teacher-student distillation (`25M`, `~62 MiB`). Hardware-verified **0-ULP bit-for-bit identical** across Linux x86-64 (`ScalarQ8`, `AVX2`, `AVX-512BW`, `AVX-512 VNNI`) and Apple Silicon M6 (`NeonQ8`).
- **Two-tier split-conformal cascade (`redeye-e-25m-0.2` → `redeye-e-150m-0.2`):** Calibrated finite-sample escalation band cuts median latency `4.4×–5.5×` (`12.8 ms` on `NotInject`, `24.4 ms` on `check-real-200`, `27.3 ms` on `sealed-sep`) while matching `150M` precision (`1.18%` `NotInject` FPR — `17.5×` lower than `0.1.1` — and `0.00%` `check-real-200` FPR).
- **Local typed decision engine (`redeye decide`, `DynamicOptionHead`, `DECIDE` `0x06` daemon IPC):** Shared-context multi-question scoring (`--questions-json` supporting `yes_no`, `choice` `2..=64`, and ordinal `rubric`), 64-entry BLAKE3 option-vector cache in `redeye daemon`, `SHA256SUMS`-pinned never-sharpening `decide.json` temperature floor, calibrated abstention (`--abstain-below`, `--min-margin`), and local `--deep-kit` cascade escalation.
- **Fail-closed surgical X-Ray span redaction (`mcp-proxy --mode enforce --redact-spans`):** Surgically replaces highlighted `instructions`-only spans with the fixed non-oracle marker `[REDEYE_REDACTED_SPAN]` under a closed 16-MIME/structural-key allowlist, mandatory fresh clean re-scan, and full secret exclusion, falling back fail-closed to full-frame blocking whenever any invariant does not hold.
- **Tamper-evident BLAKE3 hash-chained audit logs (`--audit-schema v3`, `redeye-audit-v3`, `redeye audit verify`):** Domain-separated BLAKE3 chaining (`DigestTag::AuditV3Chain = 0x6C`) under exclusive `.chain.lock` + crash-safe `.chain.tip` cross-checking, refusing wiped, truncated, or mutated logs.
- **Zero-text, zero-float 0-ULP decision reproducibility certificates (`--receipt PATH`, `redeye receipt verify`):** Atomic `0600` certificates (`DigestTag::DecisionReceipt = 0x6D`, `ReceiptInput = 0x6E`, refusing symlinks and hardlinks) binding kit identity, `SHA256SUMS`, input/task hashes, calibration bits, and exact IEEE-754 `u32` output bit hexes for offline cross-architecture verification.
- **Causal X-Ray attribution (`redeye xray --causal`):** Bounded leave-one-out (`K <= 6`) and joint counterfactual span masking emitting exact hex `u32` logit-drop bits and integer `ppm` deltas while marking decoded views `causal_ineligible = "decoded_view"`.
- **Active intent-bound outgoing `tools/call` gate (`mcp-proxy --verify-intent --task / --task-file`):** Evaluates non-read-only outgoing calls against the user's stated task via native `A2[10] off_task` + `SHA256SUMS`-pinned `intent.json` (`AUROC = 0.9998`, `99.0%` TPR @ `1.0%` FPR on `150M-0.2`).
- **Persistent agent memory-poisoning shield (`crates/core/src/memory_guard.rs`):** Protects `CLAUDE.md`, `CLAUDE.local.md`, `AGENTS.md`, `MEMORY.md`, `SOUL.md`, `USER.md`, `.cursorrules`, `.claude/*`, `.codex/*`, `.cursor/*`, `.github/instructions/*`, and `mcp/memory/*` mutations across `mcp-proxy` and `hook` (`claude-code`, `codex`, `cursor`), including unified/`apply_patch` headers, shell targets, `DecodeBoundary` unsettle checks, and on-disk symlink refusal.
- **Observational `#![no_std]` pure `u128` integer Ville e-process drift sentinel (`crates/core/src/drift.rs`):** Tracks scan alarm and `decide` abstention drift in `redeye daemon status` against `SHA256SUMS`-pinned `drift.json` without ever mutating thresholds or verdicts.
- **MCP discovery manifest pinning (`redeye manifest snapshot|diff|verify`)** and `redeye kit seal` / `redeye kit fetch` support for `150m` (`redeye-e-150m-0.2`) and `25m` (`redeye-e-25m-0.2`).

## [0.1.1] - 2026-12-14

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
- Mandatory outbound DLP reads every string leaf of a structured argument (refusing one too large or deep to read whole), applies to every declared external sink, and judges a shell call as a whole, so a network tool in one argument and a credential in another refuse it together; remote-image detection reads nested alt text and every `srcset` candidate.
- `DecodeV6` fails closed on an over-long compressed carrier instead of reading part of it.
- `mcp-proxy` refuses an ask when a required audit record cannot be written, completes a contract's effects only on a valid `CallToolResult`, holds in-flight request ids to a byte budget, and gives payload-bearing requests other than `tools/call` (`resources/read`, `prompts/get`, ...) the outbound screen.
- The Streamable HTTP proxy keeps each MCP session's state apart (a request naming no live session is refused, `DELETE` ends the whole session, no request rides another session's id), frees a request id on an upstream error, and bounds every exchange by wall-clock deadlines and every discarded body by a drain limit.
- Hooks persist a session's restrictions before auditing and close a race on the session lock.
- `policy prove` follows first-match contract selection with a witness call per branch, so an earlier overlapping contract can no longer hide a send, and reports a partial run (an unreachable contract or an unwitnessed branch) as `INCONCLUSIVE` with exit code `2` instead of passing it.
- Every multi-threaded encoder run enters the backend's FP-environment check before its work, not only the first.
- The daemon client verifies the kit pin on the same connection it scores on, and the request budget is handed to the engine as a deadline, so scoring stops at it.
- `policy draft` and `explain-flow` refuse `redeye-audit-v2` records outside the closed vocabulary (counted, never echoed), and a tool no pack knows is named by its tag.
- Written files and their `.bak` backups are replaced through fresh temp files and never written through a symlink; a temp name already taken is never removed.
- `scan --cascade` admits its deep kit only by the 380M tier its card declares, and `--daemon require` refuses an escalation rather than run the deep tier locally.
- Fixture files are kinded by their name (`allow*`, `deny*`, `ask*`, `unknown*`) only when it says so; otherwise every case states its own `expect`.
- The eval runner judges outbound DLP cases by the mandatory check in the session each row names, counts scan errors apart from detections, and starts and stops a private daemon for `--daemon auto|require`; the CI gate example installs from the release tarball's folder and runs `policy simulate`.
- `bench --verify` lists each matrix cell it does not run (the scalar oracle's overlapping-window case between one thread and the highest count).
- Documentation: Cursor's server is read from `mcp_server_name`, and the threat model separates the mandatory outbound check (every sink, fresh sessions included) from the crossing sanitizer.

## [0.1.0] - 2026-12-14

### Added
- Initial public release: pure-Rust, zero-`crates.io`-dependency AI-agent tool firewall (`scan`, `xray`, `mcp-proxy`, `hook claude-code`, `bench`, `kit`, `policy`).
- Deterministic `#![no_std]` `DecodeV5` canonicalizer + `OffsetMap`, OpenAPPA v2 flow policy engine, `OutboundDlpV1` sanitizer, `NATBPE02` byte-level BPE tokenizer, 0-ULP Q8 SIMD kernels (`AVX2`, `AVX-512BW`, `AVX-512 VNNI`, Apple Silicon `NEON`, `Scalar`), and `XRaySpanHead` raw-byte attribution.
- Apache-2.0 model kits `redeye-e-150m-0.1` and `redeye-e-380m-0.1` published on Hugging Face.
