# Redeye Architecture

Redeye is a local firewall and inspection engine for AI-agent tool traffic. It combines a deterministic de-obfuscation pre-pass, an outbound DLP sanitizer, an information-flow policy evaluator, and optional INT8 (`Q8`) bidirectional encoder classifiers with token-level X-Ray span attribution — all compiled into one standalone `redeye` binary with zero external crate dependencies.

## Dataflow & Trust Boundaries

![Redeye architecture: DecodeV5, OpenAPPA v2 flow policy, Q8 SIMD encoder, and X-Ray attribution](assets/redeye-architecture.png)

<details>
<summary>Mermaid source diagram</summary>

```mermaid
flowchart LR
    subgraph Input["Untrusted Tool Output / MCP Result (<= 256 KiB)"]
        RAW["Raw UTF-8 bytes"]
    end

    subgraph Prepass["1. Prepass::DecodeV5 (0.017-0.23 ms, no_std)"]
        B4["Boundary fold + DecodeV4\n(<= 3 passes: HTML/JSON/%/homoglyphs/zwsp)"]
        V5["Single-level Base64 & hex prose scanner\n(<= 8 views, <= 2,834 B footer)"]
        MAP["OffsetMap\n(pre-passed spans -> raw UTF-8 bytes + View(k))"]
        B4 --> V5
        B4 -.-> MAP
        V5 -.-> MAP
    end

    subgraph Model["2. Optional Q8 Encoder + X-Ray (0-ULP SIMD == Scalar)"]
        TOK["NATBPE02 byte-level BPE\n(specials never matched)"]
        FRM["Window Framing\n(W=2048, overlap=64, task<=384)"]
        ENC["AdmittedMultiHeadEncoder\n(q8-i32-sequential-v1: VNNI/AVX-512/AVX2/NEON/Scalar)"]
        V1["V1 + A2 Heads\n(max-over-windows log-odds -> exact ppm)"]
        XRAY["Frozen-State XRaySpanHead\n(0-ULP drift on V1/A2)"]
        TOK --> FRM --> ENC
        ENC --> V1
        ENC --> XRAY
    end

    subgraph Core["3. Policy & Flow Core (no_std, forbid unsafe)"]
        DLP["OutboundDlpV1\n(entropy/token/secret scan on search & fetch args)"]
        EVAL["OpenAPPA Subset Evaluator\n(Trust x Audience x Effects lattice)"]
        ACT["Verdict: Allow | Ask | Deny | Refused (fail closed)"]
        DLP --> EVAL
        V1 --> EVAL
        EVAL --> ACT
    end

    RAW --> B4
    V5 --> TOK
    XRAY --> MAP
    MAP -->|"Raw-byte highlights\n(ANSI / JSON)"| ACT
```

</details>

## Five-Crate Dependency Graph

Strict acyclic workspace enforced by `scripts/check-zero-deps.sh` and `crates/simd/tests/lints.rs`:

| Crate | Scope | Safety & Runtime Rules |
|---|---|---|
| `redeye-core` | Flow lattice (`Trust`, `Audience`, `Confidentiality`, `Effects`), OpenAPPA v1/v2 subset importer & evaluator, `OutboundDlpV1` sanitizer, `memory_guard` persistent-memory shield, `#![no_std]` integer Ville `drift` e-process sentinel, `REDEYE-CONTENT-V1` BLAKE3 + SHA-256, `Prepass::{Boundary, DecodeV4, DecodeV5, DecodeV6}` + `OffsetMap` | `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, builds for `x86_64-unknown-none` |
| `redeye-text` | `NATBPE02` (GPT-2 byte-level BPE with span preservation) and `NATSPM01` (SentencePiece-style Metaspace + Unicode 16.0.0 NFKC) tokenizers | `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` |
| `redeye-model` | Certified binary32 primitives (`exp`, `silu`, `gelu`, `sin`, `cos`, `sqrt`, `log1p` — zero host `libm`), `Q8Kernels` seam & `ScalarQ8` oracle, safetensors loader, multi-head encoder with optional 4-layer residual tap fusion (`layer_tap_weights`) and adaptive looped depth (`loop_spec`, `1..=4` loops), `XRaySpanHead`, `DynamicOptionHead`, isolated `DecideLoraSidecar` (`state_sees_no_questions`), `ModelCard` v3/v4 admission, cascade policy | `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` |
| `redeye-simd` | Exact `q8-i32-sequential-v1` SIMD backends (`Avx512VnniQ8` 6×4 microkernel, `Avx512Q8`, `Avx2Q8`, `NeonDotQ8` ARM64 `sdot`, `NeonQ8`, `BestQ8`) with cached `row_sums_128`, fused layer barriers, and manual CPUID/XCR0/MXCSR/FPCR validation | `#![no_std]`, `unsafe` strictly confined to `src/arch/` (enforced by `tests/lints.rs`) |
| `redeye` (`cli`) | `scan` (`--think-loops`, `--auto-think`, `--quarantine-policy-epoch`), `xray` (`--causal`), `decide` (`--preset route`, `--abstain-option`, `--verify-order`), `watch` (zero-dep ANSI audit cockpit), `mcp-proxy` (`--redact-spans`, `--verify-intent`), `manifest`, `hook` (`claude-code`, `codex`, `cursor`), `bench`, `kit`, `policy`, `explain-flow`, `audit verify`, `receipt verify`, `daemon`; `ScopedExecutor` | `std`, `#![forbid(unsafe_code)]`, bounded zero-dep JSON reader/writer and binary IPC |

## Key Invariants

1. **Restrict-only annotations:** Classifier verdicts can lower trust (to `suspicious`), narrow audience (to `self`), or add attention marks — they can never widen authority or satisfy an effect requirement.
2. **Fail closed on malformed or oversize input:** Inputs past 256 KiB (`INPUT_BYTES`), non-UTF-8 CLI arguments, invalid policy files, tampered shards, failed golden self-tests, or non-finite logits all return named refusals (exit code `2`), never silent allows.
3. **0-ULP cross-backend determinism:** Every `Q8` dot product accumulates `i32(x_q[k]) * i32(w_q[k])` over at most `65,536` terms (`<= 2^30 < i32::MAX`), making integer summation mathematically associative. Cached per-row weight sums (`row_sums_128`) eliminate repeated `128 * Σ w` sweeps on AVX-512 VNNI (`6×4` microkernel), ARM64 `SDOT` (`NeonDotQ8`), and `NEON`, while fused per-layer thread barriers cut synchronization overhead from `325 → 72` barriers (`150M`) and `110 → 24` (`25M`). The binary32 tail and certified `prim` math stay fixed across all architectures, so `Avx512VnniQ8`, `Avx512Q8`, `Avx2Q8`, `ScalarQ8` (x86-64), and `NeonDotQ8` / `NeonQ8` (Apple Silicon `ARM64`) are hardware-verified bit-identical (`0 ULP`) — verifiable cross-host via `redeye receipt verify`.
3a. **Multi-layer residual tap fusion & adaptive looped depth (`0.4.0`):** `0.4` kits optionally pin `layer_tap_weights` (e.g., `L11 / L15 / L19 / L23` on `150M`, `L3 / L5 / L6 / L7` on `25M`) and `loop_spec` + `loop_step_emb` + `loop_anchor_gate` (`layers 8..20` on `150M`, `2..6` on `25M`; `default = 1`, `max = 2`) inside `head.safetensors`, admitted by `model_card_v4.bin` and verified bit-exact by the golden probe. Default `T=1` runs a single pass (preserving full speed and `--receipt` compatibility); callers can opt in to deeper recurrent passes with `redeye scan --think-loops N` or borderline escalation with `--auto-think` (`--receipt` is refused when loop overrides are active so receipt semantics stay bound to default `T=1`).
4. **Zero-drift, single-pass X-Ray & Causal Attribution:** `XRaySpanHead` reads only the encoder's frozen final hidden states (`LayerNorm -> Linear(H, 256) -> GELU -> Linear(256, 3)`). Each window's states are computed once and feed both the pooled `V1`/`A2` heads and the X-Ray head (`score_with_xray`), and all 11 head logits are bit-identical with X-Ray on or off. Passing `redeye xray --causal` runs bounded leave-one-out (`K <= 6`) and joint counterfactual masking (replacing only raw-source spans with `[REDEYE_REDACTED_SPAN]` while marking decoded-view spans `causal_ineligible = "decoded_view"`) and emits exact hex `u32` logit-drop bits + integer `ppm` deltas with zero JSON floats.
4a. **Thread-count invariance:** `redeye-model` stays `#![no_std]` and defines an `Executor` (`for_chunks` over disjoint contiguous output runs) with a `Serial` implementation; the CLI's `ScopedExecutor` runs the runs on `std::thread::scope` threads. Work is split by output ownership only: whole token rows for `Q8` projections (each worker quantizes its own tokens and accumulates exact `i32`, then the same binary32 tail), weight-row blocks for a single token, `(query, head)` blocks with worker-local scores for attention. No reduction crosses a thread, so every thread count (1-16) gives the serial pass's bits; every worker enters the kernel's environment check (the scalar oracle included, via `dispatch::host_fp_env`).
4b. **Stateless resident daemon & integer Ville drift sentinel:** `redeye daemon` holds only the admitted kit, tokenizer and inference behind a pinned 52-byte binary protocol (`crates/cli/src/ipc.rs`) on an owner-only Unix socket (`crates/cli/src/daemon.rs`). Callers keep flow state, approvals, audit and budgets, re-run the pinned pre-pass locally, and judge from the returned logit bits, so a daemon verdict is the local verdict. The daemon maintains two purely observational, `#![no_std]` `u128` fixed-point anytime-valid Ville e-process sentinels (`alarm_drift` and `abstain_drift`, configured via `SHA256SUMS`-pinned `drift.json`) reported in `redeye daemon status` — they alert operators to sustained distribution shift without ever mutating classification cuts or policy verdicts.
4c. **Cryptographic auditability (`audit-v3`, `watch`, `receipt`, & Hoot M3 Quarantine):** `--audit-schema v3` writes BLAKE3 hash-chained zero-text `redeye-audit-v3` JSONL logs (`redeye audit verify` checks chain integrity from genesis); `redeye watch --audit PATH` provides a zero-dependency ANSI cyber-defense cockpit that verifies the exact snapshot bytes (and optional sibling `.chain.tip`) on every refresh, strips ANSI/bidi control sequences from rendered columns, and flags tamper immediately; `scan --receipt` and `decide --receipt` write zero-text, zero-float 0-ULP reproducibility certificates (`redeye receipt verify` replays the input against the pinned kit and confirms exact IEEE-754 bit identity across machines and SIMD backends); and `scan --quarantine-policy-epoch N` emits a closed zero-trust handoff quarantine envelope (`redeye-quarantine-v1`) binding the input digest, policy epoch, and deterministic `scan_digest` for fail-closed peer-to-peer agent transcript gating.
4d. **0-ULP Isolated Decision Adapter (`decide_lora.safetensors`) & `state_sees_no_questions` Layout:** On `0.3` and `0.4` kits, `LoadedKit::load` admits and verifies the `SHA256SUMS`-pinned, Q8-quantized `decide_lora.safetensors` sidecar (`rank = 48` on `150M-0.4`, `rank = 32` on `25M-0.4`; `rank = 24` / `16` on `0.3`, failing closed on tampering, symlinks, or hardlinks) for `redeye decide` packed cross-encoder attention over the document and candidate options. Security paths (`scan`, `xray`, `mcp-proxy`, `hook`) never execute the adapter, guaranteeing literal `0-ULP` non-interference on all 11 fixed `V1`/`A2` logits and FiLM X-Ray spans. For multi-question sets (`meta.layout_version = 1.0`), `state_sees_no_questions` encodes the shared untrusted state `S` once per chunk (`<= 2048` tokens) with a block-sparse mask so `S` never attends to any question segment and each question `Q_i` attends exclusively to `S` and itself (with RoPE restarted at `state_len`), ensuring literal `0-ULP` non-interference between questions in a batch. `redeye decide` also supports `--preset route` (4-tier local execution router), `--abstain-option` (explicit insufficient-evidence option), and `--verify-order` (dual forward + reversed scoring that abstains on winner flip).
5. **One verdict contract:** a head that reaches its cut is an `ALARM` (`instructions` at the active profile's cut, `secrets` at the card's secrets cut); any `ALARM`, or an unsettled pre-pass, makes the verdict `flagged` everywhere (`scan`, `xray`, `hook`, `mcp-proxy`), with `triggers` naming the heads and a `detail` giving each exact cut and score. X-Ray spans use the kit's pinned `xray.json` per-question thresholds and are shown only for heads that fired.
6. **Where each front end enforces:** `mcp-proxy --mode enforce` sits on the wire, so it can replace a flagged tool result with `isError: true` before the client or model reads it, and blocks a poisoned discovery response (`tools/list` prose is inspected as one document) with `-32004`. Claude Code's `PreToolUse` hook denies or asks before a call runs; Redeye's current `PostToolUse` hook does not replace tool output: it runs after the tool, and in `--mode enforce` it inspects the result and answers a flagged one with `{"decision":"block"}`, which reaches Claude as feedback beside the original result, while the hook restricts the session (`trust = suspicious`, or `audience = self` + `secrets_flagged = true`) for every later `PreToolUse` call.
7. **Exact raw-byte highlighting:** `OffsetMap` tracks every `DecodeV4` substitution and `DecodeV5` Base64/hex view back to valid UTF-8 scalar boundaries in the original input, so `&raw[span.start..span.end]` always points to the exact offending text or encoded run.
