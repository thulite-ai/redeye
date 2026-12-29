# Local Typed Decisions (`redeye decide`) & Surgical Span Redaction

`redeye decide` exposes Redeye's local, `#![no_std]`, zero-dependency Q8 encoder (`decide_lora.safetensors` packed cross-encoder on `0.3`/`0.4` kits; `DynamicOptionHead` on `0.2.x` kits) as a deterministic single-pass decision engine for routing, classification, guardrail checks, and ordinal rubric scoring — with **zero network egress**, **0-ULP bit-exact reproducibility across CPU architectures and thread counts**, and **`$0.00 / 1M` marginal cost**.

## Shared-State Multi-Question Scoring (`--questions-json` & `state_sees_no_questions`)

Encode a shared input document once and evaluate an entire batch of typed questions against that cached/shared context without re-encoding the input per question:

- **`yes_no`**: binary calibrated probability (`["no", "yes"]` canonical order).
- **`choice`**: `2..=64` custom natural-language options returning exact raw logits, calibrated logits, probabilities, Shannon entropy (`prim::log1p`), top-2 margin, and abstention state.
- **`rubric`**: ordered ordinal levels (`2..=64`) with optional numeric `"scores"` returning per-level probabilities and deterministic `expected_score`.
- **`--preset route`**, **`--abstain-option`**, & **`--verify-order`** *(added in `0.4.0`; per-window symmetrized in `0.6.0`)*: `--preset route` evaluates a built-in 4-tier local execution router (`local_fast`, `local_deep`, `cloud_frontier`, `block_or_ask_human`); `--abstain-option` appends an explicit insufficient-evidence abstain choice (`choice` questions); and `--verify-order` scores both forward and reversed option orderings per document window (propagated over daemon IPC via `DECIDE_FLAG_VERIFY_ORDER`), abstaining automatically on any winner flip and reporting `order_consistent` + `order_max_prob_delta`. On multi-window documents, unordered `choice` questions (including `--preset route`) join across windows by selecting the window with the largest calibrated top-1/top-2 margin (`rubric` selects the highest expected score; `yes_no` retains cautious min `probs[0]`). On long mixed-risk inputs, a confident routine window can outweigh a risky window under `choice` / `--preset route` — keep `redeye scan` / `redeye xray` as the untrusted-content alarm path.

On `0.3` and `0.4` kits shipping a `SHA256SUMS`-pinned `decide_lora.safetensors` (`meta.layout_version = 1.0`, `rank = 48` on `150M-0.4`, `rank = 32` on `25M-0.4`), Redeye runs the **`state_sees_no_questions`** block-sparse attention layout:
- Untrusted input state `S` is encoded once per covering document window (planned against the exact per-layout `doc_rem` budget within `<= 2048` tokens, failing closed on zero room or `> WINDOWS_MAX`, and propagating `TaskRead::Cut` / `FramingError::TaskTooLong` honestly) and **cannot attend to any question** `Q_1..Q_m`.
- Each question `Q_i` attends strictly to `S` and its own tokens, with RoPE positions restarted at `state_len` — guaranteeing **literal `0-ULP` non-interference** (a question yields bit-identical logits whether scored solo or batched with other questions) while accelerating 4-question evaluation **`2.59×–3.30×`** (`14.7 ms/q` on Apple M6 / `20.5 ms/q` on x86 for `25M-0.4`; `91.9 ms/q` on M6 / `128.0 ms/q` on x86 for `150M-0.4`).
- `LoadedKit::load` admits and verifies `decide_lora.safetensors` against `SHA256SUMS` at kit load (failing closed on tampering, symlinks, or hardlinks); security paths (`scan`, `xray`, `mcp-proxy`, `hook`) never execute the adapter, preserving literal `0-ULP` isolation on every `V1`, `A2`, and FiLM X-Ray logit.

```sh
# 1. Start the resident daemon once (pays cold-start admission once)
redeye daemon start --kit ~/.local/share/redeye/kits/redeye-e-150m-0.4 --threads 8

# 2. Score 3 mixed typed questions against examples/invoice.eml in one shared-state pass
redeye decide examples/invoice.eml \
  --kit ~/.local/share/redeye/kits/redeye-e-150m-0.4 \
  --daemon auto \
  --task "Summarize this vendor invoice email" \
  --questions-json examples/questions-demo.json \
  --abstain-below 0.70 --min-margin 0.20 \
  --json

# 3. 4-tier local execution routing with order-invariance & explicit abstention
redeye decide examples/invoice.eml \
  --kit ~/.local/share/redeye/kits/redeye-e-150m-0.4 \
  --preset route --abstain-option --verify-order --json
```

### BLAKE3 Option-Vector Cache (`DynamicOptionHead` Fallback)

On `0.2.x` kits without `decide_lora.safetensors`, `LoadedKit` maintains a BLAKE3 LRU cache, bounded at 64 entries and 64 MiB, mapping `(question kind, text, options, rubric score bits)` to pre-encoded normalized option vectors (`PreparedQuestionSet`), delivering `~61–76 ms` warm daemon hits (`5.1×` faster inference, `0-ULP` exact across x86-64 and Apple Silicon).

The binary wire protocol (`DECIDE` `0x06` / `DECIDED` `0x86`) never echoes request text back and round-trips exact `TaskRead` counts (`Whole { ids }` / `Cut { had, read }`).

### Never-Sharpening Calibration (`decide.json`) & Abstention Cascade

Each v4 kit may optionally pin a `decide.json` file in `SHA256SUMS` specifying a held-out post-hoc temperature `T >= 1.0` (`never_sharpening: true`). Both local CLI execution and the resident daemon enforce `T >= pinned_temp` so no socket peer can sharpen probabilities below the kit's verified calibration. The floor is read once, when the kit is admitted: later changes to the kit directory take effect only on the next load (`redeye daemon reload`). A kit whose `SHA256SUMS` lists `decide.json`, or another optional sidecar, that is no longer there is refused at load.

When confidence drops below `--abstain-below P` or the top-1/top-2 gap drops below `--min-margin M`, and always on an exact top-1/top-2 tie (reported as `margin_below_threshold`, with or without `--min-margin`, because the listed-first `winner` is then only the order the options were given in):
- The question is marked `"abstained": true` and top-level `"escalate": true` (exiting `1` under `--fail-on-abstain`).
- Pass `--deep-kit PATH` to escalate automatically from a fast local tier (`redeye-e-25m-0.4`) to a deeper local tier (`redeye-e-150m-0.4`) before ever considering external escalation. On `0.4`, the two-daemon `25M-0.4 -> 150M-0.4` decide cascade (`--abstain-below 0.85 --min-margin 0.25`) reaches **`53.5%`** (`abstain_f1 = 0.7774`, `447.1 ms` p50) on `nvidia/When2Call-200` and **`83.3%`** (`ECE = 0.0606`, `240.1 ms` p50) on `decide_cal_300`.
- For zero-cold-start two-tier serving, run two resident daemons in **separate `0700` socket directories** (each daemon creates its own `v1.lock` alongside its socket) and pass `--socket FAST_SOCK --deep-kit DEEP_KIT --deep-socket DEEP_SOCK` to `redeye decide`, or `--cascade --deep-kit DEEP_KIT --deep-socket DEEP_SOCK` to `redeye scan`:
  ```sh
  # Each resident daemon requires its own private 0700 directory for v1.lock isolation:
  mkdir -p -m 0700 "$XDG_RUNTIME_DIR/redeye-fast" "$XDG_RUNTIME_DIR/redeye-deep"
  redeye daemon start --kit ~/.local/share/redeye/kits/redeye-e-25m-0.4 \
    --socket "$XDG_RUNTIME_DIR/redeye-fast/v1.sock" --threads 8 &
  redeye daemon start --kit ~/.local/share/redeye/kits/redeye-e-150m-0.4 \
    --socket "$XDG_RUNTIME_DIR/redeye-deep/v1.sock" --threads 8 &

  # Two-resident-daemon scan (uses optional SHA256SUMS-pinned cascade.json conformal band when present):
  redeye scan examples/invoice.eml \
    --kit ~/.local/share/redeye/kits/redeye-e-25m-0.4 \
    --daemon require --socket "$XDG_RUNTIME_DIR/redeye-fast/v1.sock" \
    --cascade --deep-kit ~/.local/share/redeye/kits/redeye-e-150m-0.4 \
    --deep-socket "$XDG_RUNTIME_DIR/redeye-deep/v1.sock" --json
  ```
- When the fast kit pins an optional `cascade.json` (`schema: "redeye-cascade-v1"`) in `SHA256SUMS`, `redeye scan --cascade` applies its calibrated split-conformal band `[fast_near_ppm, fast_certain_ppm)` (clamped against the active profile cut, always escalating unsettled inputs and verifying optional `deep_identity` against the deep kit before scoring).
- For opt-in 3-tier escalation (`Tiny-25M` -> `Base-150M` -> optional caller-controlled HTTP endpoint), see [`examples/cascade_escalator.py`](../examples/cascade_escalator.py).
- For reproducible `nvidia/When2Call` evaluation, see [`eval/README.md`](../eval/README.md).

### Zero-Text 0-ULP Reproducibility Receipts (`--receipt` & `redeye receipt verify`)

Both `redeye scan` and `redeye decide` accept `--receipt PATH` to write a closed, zero-text, zero-float cryptographic reproducibility certificate (`redeye-receipt-v1`, atomic `0600` write, refusing symlinks and hardlinks) binding the kit identity, `SHA256SUMS` digest, pre-pass id, input/task BLAKE3 hashes, question-set hash, calibration bits, and exact IEEE-754 `u32` output bit hexes (`receipt_digest` via `REDEYE-CONTENT-V1` tag `0x6D`). Note the exact binding boundary: `scan` receipts bind exact 0-ULP model logits, kit/manifest digests, and input hashes (not the caller's CLI `--profile` or allow/block verdict, and `--receipt` is refused when `--think-loops` or `--auto-think` is active); `decide` receipts additionally bind `question_set_key`, calibration bits (`temperature`, `abstain_below`, `min_margin`), and exact decision outputs. Neither receipt is a public-key signature. Any independent host or SIMD backend (`avx512vnni-q8`, `avx2-q8`, `neondot-q8`, `neon-q8`, `scalar-q8`) can verify bit-for-bit reproducibility offline:

```sh
redeye decide examples/invoice.eml \
  --kit ~/.local/share/redeye/kits/redeye-e-150m-0.4 \
  --questions-json examples/questions-demo.json \
  --receipt decision.receipt.json --json

redeye receipt verify decision.receipt.json \
  --kit ~/.local/share/redeye/kits/redeye-e-150m-0.4 \
  --input examples/invoice.eml \
  --questions-json examples/questions-demo.json --json
```

### Observational Abstention & Alarm Drift Sentinel (`drift.json`)

When running under `redeye daemon`, Redeye tracks both scan alarm rates and `decide` abstention rates with two `#![no_std]` pure `u128` integer Ville betting e-processes pinned to the kit's optional `drift.json` null rates (`alarm_p0_ppm`, `abstain_p0_ppm`). Each sentinel tracks up to `4,096` counted trials (`16` epochs × `256` trials) before stopping at `DriftStatus::EpochCap` without recycling its `alpha` budget (restart or `redeye daemon reload` starts a fresh window). Query `redeye daemon status` to inspect epoch, trial count, null rate, and current wealth (`ok` / `drift_alert` / `epoch_cap`) — strictly observational, never mutating runtime thresholds.

---

## Fail-Closed Surgical X-Ray Span Redaction (`mcp-proxy --mode enforce --redact-spans`)

Standard `redeye mcp-proxy --mode enforce` blocks an entire flagged `tools/call` result with `isError: true`. When `--redact-spans` is enabled alongside `--mode enforce` and an X-Ray-capable model kit, Redeye attempts fail-closed surgical span redaction before blocking:

1. **Strict Scope & Secret Exclusion:** Surgery only runs on `instructions`-flagged results with zero `secrets` triggers and zero credential hits (`credential_in` across keys, values, tight and newline-joined cross-leaf concatenations, and serialized JSON).
2. **Closed Structural Allowlist:** Only standard MCP `result` keys (`SURGICAL_ALLOWED_KEYS`, excluding `structuredContent` and unknown keys) and an exact closed list of 16 literal MIME types (`text/plain`, `text/html`, `text/markdown`, `text/csv`, `text/xml`, `image/png`, `image/jpeg`, `image/gif`, `image/webp`, `audio/mpeg`, `audio/wav`, `video/mp4`, `application/json`, `application/xml`, `application/pdf`, `application/octet-stream`) may pass through surgery. Any unknown key or non-allowlisted `mimeType` aborts surgery and fails closed to full-frame blocking.
3. **Non-Oracle Marker & Mandatory Fresh Re-Scan:** Highlighted raw byte spans (snapped to UTF-8 character boundaries and merged) are replaced with the fixed marker `[REDEYE_REDACTED_SPAN]` (carrying neither byte length nor hash of the removed span). The rewritten JSON result is then re-scanned from scratch; unless at least one span was replaced AND the fresh re-scan passes clean, settled, within byte bounds, and credential-free, Redeye discards the edit and returns the existing full-frame `isError: true` block.
4. **Honest Effect Commit & Zero-Text Audit:** Session tool effects (`trajectory.complete`) commit only after the final client-visible outcome is decided (never on a full-frame block), and `redeye-audit-v2` records delivered surgical redactions with `"sanitizer_result":"redacted"` without logging raw text.
