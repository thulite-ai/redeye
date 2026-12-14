# Changelog

All notable changes to Redeye are documented in this file.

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
