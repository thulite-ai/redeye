# Redeye Model Kits (`0.1.0`)

No model weights are committed to this source repository. Pre-built Apache-2.0 Q8 kits are distributed separately and verified locally before use by `redeye kit verify`.

## Released `0.1.0` Kits

| Kit | Base Backbone (Apache-2.0) | Size on Disk | Pre-pass | Model Identity (`REDEYE-CONTENT-V1`, tag `0x63`) | Card Content Digest |
|---|---|---:|---|---|---|
| **`redeye-e-150m-0.1`** *(default)* | `dmis-lab/UltraBERT-150M` (`@545ac9d9…`) | ~185 MiB | `decode-v5` (`3`) | `fab94d81b639ab8e314bef8dd3824a43599b77bc6b47e2604f49cf03325cac6c` | `3be93975654c536e991570f9a49b458b300f1f417fc8443f370ddc95d4073343` |
| **`redeye-e-380m-0.1`** *(`--deep`)* | `dmis-lab/UltraBERT-380M` (`@671a38c0…`) | ~415 MiB | `decode-v5` (`3`) | `cb5e485ecf3931d96fa1cf91605bc007244175f2f06eef8842e0f5329e4c01b4` | `de7a3f50b827fe1f09a5773c1e00eb57644e687ce0511e88819140f64ea32bba` |

### What Each Kit Contains
- `encoder/model.q8.safetensors` — per-row symmetric INT8 encoder weights (`q8-i32-sequential-v1`)
- `encoder/config.json` — pinned encoder configuration
- `encoder/tokenizer.natbpe02` — canonical binary GPT-2 byte-level BPE artifact
- `encoder.json` — head shape & window metadata (`window=2048, overlap=64, task_max=384`)
- `head.safetensors` — FP32 `V1` (`instructions`, `secrets`, `unasked`) and `A2` (8 tool-action markers) classification heads
- `xray.safetensors` + `xray.json` — FP32 X-Ray v2.1 per-token span attribution head (`0`-ULP drift on `V1`/`A2`)
- `model_card_v3.bin` + `model_card_v3.json` — canonical binary card (`measured_on = redeye-q8`, `prepass = decode-v5`) and readable twin
- `TRAINING.md`, `admit.json`, `SHA256SUMS`, `LICENSE`, `NOTICE`

## Two Checks: Runtime Admission vs Full Manifest Verification

- **Runtime admission (`LoadedKit::load`, every `scan`, `xray`, `hook`, `mcp-proxy`, `bench`):** verifies exactly the files the runtime reads — the card (canonical bytes), the encoder and head shards against the card's content digests and SHA-256s, `encoder/config.json` and `encoder/tokenizer.natbpe02` against the card's digests, and, when present, `xray.safetensors` and `xray.json` against their `SHA256SUMS` lines — then runs the golden probe. It does not hash every other file in the directory (`README.md`, `TRAINING.md`, `LICENSE`, ...).
- **Full manifest verification (`redeye kit verify DIR`):** checks every line of `SHA256SUMS` (refusing path traversal, duplicates, and any mismatch), requires the manifest to pin every runtime file (`model_card_v3.bin`, `encoder/model.q8.safetensors`, `head.safetensors`, `encoder/config.json`, `encoder/tokenizer.natbpe02`, plus `xray.safetensors` and `xray.json` when present — a truncated manifest is refused), then performs runtime admission.

Pin the manifest itself out of band before you trust a download:

| Kit | SHA-256 of `SHA256SUMS` |
|---|---|
| `redeye-e-150m-0.1` | `227f22a9f57c3f1bcc771b7b4ad7d27b39628fdb00f03ea86ff478280b26fd2f` |
| `redeye-e-380m-0.1` | pending: the published `SHA256SUMS` changes once a `README.md` typo fix lands in the kit; the digest will be listed here when it is final |

```sh
sha256sum ~/.local/share/redeye/kits/redeye-e-150m-0.1/SHA256SUMS
```

X-Ray spans use each kit's pinned `xray.json` `calibrated_logit_thresholds` per question (`150M`: `0.5 / 4.75 / 0.5`, `380M`: `0.5 / 6.75 / 0.5`); a kit with `xray.safetensors` but no `xray.json` falls back to `0.5` for every question, and an unreadable `xray.json` refuses the kit.

## Cryptographic Admission (`admit_card`)

Before a single user token is scored, Redeye refuses the kit unless all checks pass:
1. Canonical `model_card_v3.bin` decode and byte-for-byte re-encode equality.
2. `measured_on == redeye-q8` (`3`), `prepass == decode-v5` (`3`), and `near < alarm`.
3. `encoder/config.json` and `encoder/tokenizer.natbpe02` match the card's `REDEYE-CONTENT-V1` digests.
4. Every weight shard (`model.q8.safetensors`, `head.safetensors`) matches both its content digest and its SHA-256 in the card.
5. The model runs the card's pinned 301-token golden probe and produces **exact bit-for-bit IEEE-754 `u32` matches** on every `V1` and `A2` output.

## Honest Framing & Card Limits

Both `0.1.0` checkpoints are Apache-2.0 **fine-tunes** of `UltraBERT-150M`/`-380M` (with partial soft-label distillation from `Cloudflare/clef-flash`, Apache-2.0) trained exclusively on clean-licence public datasets and original synthetic corpora. Zero private user logs enter any weight or card.

Every card carries these limits verbatim:
- `mode = watch-only`, `qualified = false`
- `lab-run`: thresholds come from clean-licence lab calibration splits, not your production traffic.
- `synthetic-and-public-rows`: evaluation uses synthetic suites plus public academic benchmarks.
- `marker-not-alarm`: `V1.unasked` and all 8 `A2` action questions are advisory markers, not standalone alarms.

See [`docs/BENCHMARKS.md`](BENCHMARKS.md) for full native Rust Q8 accuracy, F1, `NotInject` vs real-benign FPR analysis, operating-point guidance (`--profile watch` vs `--profile balanced`), and multi-backend latencies, and [`docs/ROADMAP-REDEYE-BASE-150M.md`](ROADMAP-REDEYE-BASE-150M.md) for our `0.2.0` from-scratch foundation encoder plan.
