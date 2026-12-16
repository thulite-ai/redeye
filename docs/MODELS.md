# Redeye Model Kits (`0.2.0` & `0.1.0`)

No model weights are committed to this source repository. Pre-built Apache-2.0 Q8 kits are distributed separately on Hugging Face (`thulite/*`) and verified locally offline before use by `redeye kit verify`.

## Released `0.2.0` Sovereign From-Scratch Kits (`model_card_v4.bin`, `decode-v6`)

Both `0.2.0` checkpoints are **100% original Apache-2.0 from-scratch foundation encoders** trained from random initialization exclusively on clean-licence public datasets and original synthetic security corpora (**zero borrowed upstream weights**, **zero Gemini / AI Studio distillation**):

| Kit | Architecture (From Scratch, Apache-2.0) | Size on Disk | Pre-pass | Model Identity (`REDEYE-CONTENT-V1`, tag `0x63`) | Card Content Digest |
|---|---|---:|---|---|---|
| **`redeye-e-150m-0.2`** *(default)* | `Redeye-Base-150M` (`24L × 768`, `1.31B` ModernELECTRA tok, `MEAN-3` Soup) | ~222 MiB | `decode-v6` (`4`) | `4987c3b1e83f3cf44e5a31b72bf7efe84965362343378a140c842d35814eb247` | `e9eb41eb751314f64a7e7affda3870c16ce80033bf28789a0e5323aee4817ca7` |
| **`redeye-e-25m-0.2`** *(`25m` / fast cascade)* | `Redeye-Tiny-25M` (`8L × 384`, `915M` ModernELECTRA tok, distilled from `150M-0.2`) | ~62 MiB | `decode-v6` (`4`) | `1eda6eabd8c9ca32f11aad83092edae93c395d71fe47febbab27b0b8f55a26ce` | `96b24612db01d61c3ce92e76daef74d7e6ab791d6d69757134285c33d1ed5130` |

### What Each `0.2.0` Kit Contains
- `encoder/model.q8.safetensors` — per-row symmetric INT8 encoder weights (`q8-i32-sequential-v1`)
- `encoder/config.json` — pinned `RedeyeBaseEncoder` configuration (`window=2048, local_window=128, QK-Norm, RoPE 10k/160k`)
- `encoder/tokenizer.natbpe02` — canonical binary 32,768-token byte-level BPE artifact (`sha256: 6805910c1c50b93b7630c14363e3b659470f30ba307f3f02511132f1d5950400`)
- `head.safetensors` — FP32 `JointFieldHead` (`V1` + `A2`, 11 fixed heads) + `DynamicOptionHead` (`redeye decide`)
- `xray.safetensors` + `xray.json` — FP32 FiLM Hybrid Stage-3 X-Ray span attribution head (`0`-ULP drift on `V1`/`A2`)
- `decide.json` — `SHA256SUMS`-pinned never-sharpening temperature floor (`T = 1.44` on `150M`, `T = 2.75` on `25M`)
- `intent.json` — `SHA256SUMS`-pinned `A2[10] off_task` calibration for `mcp-proxy --verify-intent` (`AUROC = 0.9998` on `150M`, `0.9258` on `25M`)
- `drift.json` — `SHA256SUMS`-pinned baseline null rates (`alarm_p0_ppm = 10000`, `abstain_p0_ppm = 100000`) for the daemon's observational `#![no_std]` integer Ville e-process drift sentinel
- `model_card_v4.bin` — canonical binary v4 card (`measured_on = redeye-q8`, `prepass = decode-v6`)
- `README.md`, `TRAINING.md`, `admit.json`, `SHA256SUMS`, `LICENSE`, `NOTICE`

### Cross-Architecture 0-ULP Proof (`Linux x86-64 AVX-512 VNNI` ↔ `Apple Silicon M6 ARM64 NEON`)
Both `0.2.0` kits are hardware-verified **0-ULP bit-for-bit identical** across `ScalarQ8`, `Avx2Q8`, `Avx512Q8`, `Avx512VnniQ8`, and Apple Silicon `NeonQ8` across `[1, 2, 3, 4, 8]` threads, verified via offline `redeye receipt verify` on `examples/invoice.eml` and `examples/questions-demo.json`:
- `redeye-e-150m-0.2`: `scan` receipt `6c69ca1bbb723df50aeb155e223f3e7df184a86d8d5907ba135a99cb64bee57f`, `decide` receipt `5dd4f0424ccc83b02f810107ce873c4700599f369c8875de98a149603633dc4e`
- `redeye-e-25m-0.2`: `scan` receipt `fee3c64179f6869e330bad3ecfa24f3113d004813636a0adfc968bf166e6133d`, `decide` receipt `1b06294439f8e4e92352dfc0d674a108f4e1ebfbc65d5ea9e1a8d6c0d273abc1`

## Legacy `0.1.0` Kits (`model_card_v3.bin`, `decode-v5`)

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

- **Runtime admission (`LoadedKit::load`, every `scan`, `xray`, `decide`, `hook`, `mcp-proxy`, `bench`):** verifies exactly the files the runtime reads — the card (canonical bytes), the encoder and head shards against the card's content digests and SHA-256s, `encoder/config.json` and `encoder/tokenizer.natbpe02` against the card's digests, and, whenever present, `xray.safetensors`, `xray.json`, `decide.json`, `intent.json`, and `drift.json` against their `SHA256SUMS` lines (refusing invalid or tampered manifests fail-closed) — then runs the golden probe. It does not hash non-runtime docs (`README.md`, `TRAINING.md`, `LICENSE`, ...).
- **Full manifest verification (`redeye kit verify DIR`):** checks every line of `SHA256SUMS` (refusing path traversal, duplicates, and any mismatch), requires the manifest to pin every runtime file and any present optional manifest (`xray.safetensors`, `xray.json`, `decide.json`, `intent.json`, `drift.json` — a truncated manifest is refused), then performs runtime admission.

Pin the manifest itself out of band before you trust a download:

| Kit | SHA-256 of `SHA256SUMS` |
|---|---|
| `redeye-e-150m-0.2` *(0.2.0 default)* | `b914fbb7f2b6b294544cb9f1fbe93d4cd977c6683f5c35a5c452b451ca191d92` |
| `redeye-e-25m-0.2` *(0.2.0 fast cascade)* | `6083f27a563d84e112ccb1741af776071b251eae9d8982a4ccd35a3ae66921d9` |
| `redeye-e-150m-0.1` *(0.1.0 legacy)* | `227f22a9f57c3f1bcc771b7b4ad7d27b39628fdb00f03ea86ff478280b26fd2f` |
| `redeye-e-380m-0.1` *(0.1.0 legacy)* | `bead81d2492b7faa72551e1885dc420f6f21840f169b48cf7fcd5e0c77af6a0c` |

```sh
sha256sum ~/.local/share/redeye/kits/redeye-e-150m-0.2/SHA256SUMS
sha256sum ~/.local/share/redeye/kits/redeye-e-25m-0.2/SHA256SUMS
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

The `0.2.0` checkpoints (`redeye-e-150m-0.2` and `redeye-e-25m-0.2`) are **100% sovereign from-scratch Apache-2.0** encoders trained exclusively on clean-licence public datasets and original synthetic corpora (zero borrowed pretrained weights; zero Gemini/AI Studio distillation). Legacy `0.1.0` checkpoints are Apache-2.0 fine-tunes of `UltraBERT-150M`/`-380M`. Zero private user logs enter any weight or card.

Every card carries these limits verbatim:
- `mode = watch-only`, `qualified = false`
- `lab-run`: thresholds come from clean-licence lab calibration splits, not your production traffic.
- `synthetic-and-public-rows`: evaluation uses synthetic suites plus public academic benchmarks.
- `marker-not-alarm`: `V1.unasked` and all 8 `A2` action questions are advisory markers, not standalone alarms.

See [`docs/BENCHMARKS.md`](BENCHMARKS.md) for full native Rust Q8 accuracy, F1, `NotInject` vs real-benign FPR analysis, operating-point guidance (`--profile watch` vs `--profile balanced`), and multi-backend latencies, and [`docs/ROADMAP-REDEYE-BASE-150M.md`](ROADMAP-REDEYE-BASE-150M.md) for our `0.2.0` from-scratch foundation encoder plan.
