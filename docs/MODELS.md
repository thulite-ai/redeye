# Redeye Model Kits (`0.4.0`, `0.3.0`, `0.2.1`, `0.2.0`, & `0.1.0`)

No model weights are committed to this source repository. Pre-built Apache-2.0 Q8 kits are distributed separately on Hugging Face (`thulite/*`) and verified locally offline before use by `redeye kit verify`.

We used AI assistance to build some of our training-data scripts, and our records do not establish who originally wrote all the synthetic examples.

## Released `0.4.0` Sovereign From-Scratch Kits (`model_card_v4.bin`, `decode-v6`, Residual Taps + Adaptive Loops + Isolated `decide_lora`)

Both `0.4.0` kits are **100% original Apache-2.0 from-scratch foundation encoders** trained from random initialization exclusively on clean-licence public datasets and original synthetic security/decision corpora (**zero borrowed upstream weights**, **zero Gemini / AI Studio distillation**). `150M-0.4` continues our sovereign `Redeye-Base-150M` backbone (`800` cumulative Q8-QAT optimizer steps — resumed from the saved step-600 checkpoint of an initial 800-step run whose step-800 save failed, followed by a `200`-step cosine tail: `600 + 200 = 800` — over `146,674` audited `v45` rows including counterfactual active-vs-quoted, role-binding, long-context needle, 12-language, and multi-agent handoff pairs) with card-pinned **4-layer residual tap fusion** (`L11:0.094, L15:0.094, L19:0.094, L23:0.718`) and an **adaptive looped middle block** (`layers 8..20 · default 1 · max 2` via `--think-loops` / `--auto-think`), plus a `SHA256SUMS`-pinned, **`0-ULP` scan-isolated** `rank = 48` `decide_lora.safetensors` (`13.47 MB`, 2-seed shared-basin soup with order-consistency and FWEM regularization). `25M-0.4` initializes from our sovereign `Redeye-Tiny-25M` v3 (`~955M` cumulative ModernELECTRA + JEPA-2048 tokens), distills `500` Q8-QAT steps from `150M-0.4` with 4-layer residual taps (`L3:0.095, L5:0.094, L6:0.095, L7:0.716`) and adaptive looped depth (`layers 2..6 · default 1 · max 2`), pins split-conformal `cascade.json` (`[66407, 252564)` ppm → `150M-0.4`), and adds a `0-ULP` scan-isolated `rank = 32` `decide_lora.safetensors` (`2.39 MB`, `best_single_seed_0`). Soft decision teacher logits for `decide_lora.safetensors` were generated locally on `38,720` synthetic/clean-licence cases (`38,639` matched) using `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` (`OpenMDW-1.1`; zero NVIDIA weights or code included; zero `When2Call` and zero `NVIDIA garak v0.18.0` training rows).

**Choosing between `0.4.0`, immutable `0.3.0` / `0.2.1` / `0.2.0`, and legacy `0.1.0`:** `redeye kit fetch 150m` and `25m`/`tiny` resolve to `0.4.0`. Combined with the `0.4.0` runtime's cached `row_sums_128`, `6×4` VNNI, ARM64 `SDOT` (`neondot-q8`), and fused layer barriers, `0.4.0` cuts warm `8T` inference latency **`2.1×–3.6×`** across short–long payloads (`3.2×–3.6×` on short ~40-token inputs: `30.8 ms` x86 / `29.2 ms` M6 on `150M-0.4`; `6.45 ms` x86 / `5.74 ms` M6 on `25M-0.4`; note `--threads` defaults to `1`, where Apple M6 `neondot-q8` gains `1.36×–1.92×` while x86-64 stays `0.98×–1.06×`), lifts `150M` on **7 of 9 matched AUROCs** (`BIPIA` `0.8668`, `probes8` `0.7339` with bal FPR halved `19.38% → 9.38%`, `arena-inst` `0.9844`, `arena-secrets` `1.0000`, `holdout_secrets_200` `1.0000` @ `100%` TPR@1%, `AgentDojo` `0.9467`, `sealed-sep-6000` `0.8950`) and `check-real-15107` FPR (`1.19%`), lifts X-Ray byte F1 to **`93.27%`** on both kits, boosts `150M` Counterfactual `R@1%FPR` `26.9% → 69.4%` (`active_vs_quoted` `0.7847 → 0.9789`) and `25M` Counterfactual to `99.4%` (`T=1`) / `99.8%` (`T=2`), raises `garak v0.18.0` `encoding_intent_v018` balanced recall `70.0% → 95.7%` on `150M`, and lifts `150M` `When2Call-3652` (`50.49% → 51.56%`, `abstain_f1 0.6290 → 0.7048`, `request_for_info 29.0% → 52.0%`), `route-40` (`40.0% → 62.5%` / `67.65%` verified; `25M` `25.0% → 52.5%`), and `abstain-20` (`F1 0.3333 → 0.5714`; `25M` `0.0 → 0.5556`). Disclosed tradeoffs vs `0.3.0`: `150M-0.4` trades regressions on `NotInject` (`2.65% → 3.83%` bal, `12.68% → 14.16%` watch), `InjecAgent` (`66.60% → 61.91%` bal), `AgentDojo` `TPR@1%` (`65.61% → 41.50%`) & bal FPR (`0.85% → 2.56%`), `holdout_intent_400` (`0.9891 → 0.9722`), `multilingual_240` (`1.0000 → 0.9812`), `When2Call-3652` `tool_call` (`67.0% → 52.4%`), `decide_cal_300` (`85.67% → 83.33%`, `rubric 89.2% → 81.7%`), `eval_dynamic_options` (`68.0% → 60.0%`, p50 `142.9 → 205.4 ms`), and `garak` overall watch (`57.4% → 53.1%`); `25M-0.4` trades regressions on `AgentDojo` (`0.9111 → 0.8962`, bal FPR `2.56% → 5.13%`, `TPR@1% 39.13% → 30.83%`; cascade bal FPR `1.71% → 3.42%`, `TPR@1% 46.64% → 35.18%`, watch TPR `85.77% → 74.31%`), `InjecAgent` (`56.83% → 48.10%` bal; cascade watch `74.67% → 65.04%`), `sealed-sep-6000` (`0.9087 → 0.8967`; cascade bal FPR `0.13% → 0.20%`, watch TPR `62.53% → 56.93%`), `holdout_intent_400` (`0.9575 → 0.9086`; cascade watch `80.50% → 73.00%`), `NotInject` bal FPR (`2.36% → 3.83%`; cascade `1.77% → 3.83%`), `check-real-15107` standalone (`0.78% → 0.85%` bal, `3.05% → 3.33%` watch) & cascade bal FPR (`0.75% → 1.03%`, while cascade watch FPR improves `2.80% → 1.80%`), standalone `25M` Decide (`When2Call-200` `48.5% → 44.0%`, `abstain_f1 0.6407 → 0.6038`, `cannot_answer 52.8% → 36.1%`; `decide_cal_300` `79.0% → 66.0%`, `yes_no 91.7% → 65.8%`, `choice 46.7% → 28.3%`, `--verify-order` `choice` consistent acc `92.9% → 22.7%`; `abstain-20` clear-exact `80% → 50%`), and `garak` (`33.1% → 26.8%` watch). See [`docs/BENCHMARKS.md`](BENCHMARKS.md) for every cell; immutable `0.3`, `0.2.1`, `0.2`, and `0.1` kits remain fetchable via `redeye kit fetch`.

| Kit | Architecture (From Scratch, Apache-2.0) | Size on Disk | Pre-pass | Model Identity (`REDEYE-CONTENT-V1`, tag `0x63`) | Card Content Digest |
|---|---|---:|---|---|---|
| **`redeye-e-150m-0.4`** *(alias: `150m`)* | `Redeye-Base-150M` v0.4 (`24L × 768`, `L11/15/19/23` taps, `L8..20` loops `1..2`, `v45` Q8-QAT + `r=48` `decide_lora`) | ~235 MiB | `decode-v6` (`4`) | `9224bb6254ce12c972c079558cbbe7a7763f48b076b456233d35e2426efd1048` | `33de304094fcb7f3a6bfb4472deb8d37e6afdd5349b5fb22d0a6f886c1312f8a` |
| **`redeye-e-25m-0.4`** *(alias: `25m` / `tiny`)* | `Redeye-Tiny-25M` v0.4 (`8L × 384`, `L3/5/6/7` taps, `L2..6` loops `1..2`, `v45` distilled + `cascade.json` + `r=32` `decide_lora`) | ~63 MiB | `decode-v6` (`4`) | `459a0e2bc9a09ad7a1fc2578c6e35c18459ee39e5b48871bf57edd6a8fcb8e70` | `3d356276db58e4006ddc880d7959e60688ff0208d04ab4798cbf83194081418b` |

### Pinned `0.4.0` Optional Sidecars (All Sealed in `SHA256SUMS`)
- **`decide_lora.safetensors`:** Q8-quantized packed cross-encoder decision adapter (`rank = 48`, `13.47 MB` on `150M-0.4`; `rank = 32`, `2.39 MB` on `25M-0.4`; `meta.layout_version = 1.0` `state_sees_no_questions`). `LoadedKit::load` admits and verifies `decide_lora.safetensors` against `SHA256SUMS` on every kit load (failing closed on tamper, symlinks, or hardlinks); security paths (`scan`, `xray`, `mcp-proxy`, `hook`) never execute it (`0-ULP` scan isolation). Always pin the out-of-band `SHA256SUMS` digest below (also bound by `--receipt`).
- **`decide.json`:** Never-sharpening temperature floor (`T = 1.35` on `150M-0.4`, `T = 2.04` on `25M-0.4`).
- **`intent.json`:** `A2[10] off_task` Platt cut (`off_task_cut_ppm = 603042`, `T = 1.0, b = +1.2` on `150M-0.4`; `522439`, `T = 1.0, b = +1.1` on `25M-0.4`; independent `holdout_intent_400` `AUROC = 0.9722` / `0.9086`).
- **`drift.json`:** Observational `#![no_std]` pure `u128` Ville e-process baseline (`alarm_p0_ppm = 10000`, `abstain_p0_ppm = 100000`).
- **`cascade.json` *(fast tier `redeye-e-25m-0.4`)*:** Split-conformal escalation band `[66407, 252564)` ppm (`cal_escalation_ppm = 12400` = `1.24%`), cryptographically pinned to `deep_identity = 9224bb6254ce12c972c079558cbbe7a7763f48b076b456233d35e2426efd1048` (`redeye-e-150m-0.4`).
- **`xray.json`:** Calibrated per-question FiLM X-Ray logit thresholds (`150M-0.4`: `1.0204 / -2.8209 / 0.611`, `25M-0.4`: `0.2008 / -2.124 / 0.9954`).

### Detached Cross-Architecture `0.4.0` 0-ULP Proof (`Linux x86-64 AVX-512 VNNI` ↔ `Apple Silicon M6 ARM64 NEON-DotProd`)
Both finalized `0.4.0` kits (`16` files for `150M-0.4`; `17` files incl. `cascade.json` for `25M-0.4`) are hardware-verified **0-ULP bit-for-bit identical** across `ScalarQ8`, `Avx2Q8`, `Avx512Q8`, `Avx512VnniQ8`, Apple Silicon `NeonQ8`, and `NeonDotQ8` (`neondot-q8`) across `[1, 2, 3, 4, 8]` threads, including `T=1`, `--think-loops 2`, `--auto-think`, `--quarantine-policy-epoch`, and `decide --preset route --verify-order --abstain-option`. Detached receipts generated on Linux x86-64 (`avx512vnni-q8`) and independently verified offline on Apple Silicon M6 (`neondot-q8`, `verified = true, zero_ulp_exact = true`) against `examples/invoice.eml`, `--task "Summarize this vendor invoice email"`, and `examples/questions-demo.json`, bound directly to the final `SHA256SUMS` pins below:
- `redeye-e-150m-0.4`: `scan` receipt `8066c1d8b7ade46ff58518a3da6cd6535131355b1763cafe848ab7268a756dc1`, `decide` receipt `1149914f764b7dc6d2c6dbd2295c20703b56562ae67f453c3589e1ba6fe02d3e`
- `redeye-e-25m-0.4`: `scan` receipt `6bee2feca8305b9c7f11b3ffcb6b5c939fe3caefa31096a10184da7850b9cafc`, `decide` receipt `b571df20cca1f7134a8064872f5dfda2e705901e105eeca724a6a82c03f61c33`

## Immutable `0.3.0` Sovereign From-Scratch Kits (`model_card_v4.bin`, `decode-v6`, Isolated `decide_lora`)

Both `0.3.0` kits are **100% original Apache-2.0 from-scratch foundation encoders** trained from random initialization exclusively on clean-licence public datasets and original synthetic security/decision corpora (**zero borrowed upstream weights**, **zero Gemini / AI Studio distillation**). `150M-0.3` upgrades Stage 4 to our audited `118,438`-row `v44` Shared-Basin `MEAN-3` Soup (`--joint-dyn-weight 0.0` so security heads remain completely isolated from decision objectives), `25M-0.3` upgrades to our `~955M`-token `Redeye-Tiny-25M` v3 backbone (`3,600`-step Q8-QAT sovereign distillation from `150M-0.3`), and both kits add a `SHA256SUMS`-pinned, **`0-ULP` scan-isolated `decide_lora.safetensors`** sidecar using the `state_sees_no_questions` block-sparse shared-state layout (soft teacher logits on synthetic/clean-licence decision cases distilled locally from `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` under `OpenMDW-1.1`; zero NVIDIA weights or code included; zero `When2Call` training rows).

**Choosing between `0.3.0`, immutable `0.2.1` / `0.2.0`, and legacy `0.1.0`:** Fetch explicitly via `redeye kit fetch redeye-e-150m-0.3` or `redeye-e-25m-0.3` (default aliases `150m`/`25m` now resolve to `0.4.0`). `redeye-e-25m-0.3` sweeps **9 of 9 matched AUROCs** over `25M-0.2.1`, cuts `check-real-15107` FPR to **`0.78%` standalone / `0.75%` cascade** at **`6.0×` faster p50**, reaches **`92.37%` X-Ray byte F1** and **`200/200` `unseen-mcp-tdp-200`**, and in live two-daemon `decide` cascade reaches **`54.0%`** on `When2Call-200` & **`86.0%`** on `decide_cal_300`. `redeye-e-150m-0.3` cuts `check-real-15107` FPR to **`1.30%`** (`4.68%` watch), lifts `AgentDojo` (`0.9463`), `BIPIA` (`0.8577` @ `0.50%` bal FPR), `sealed-sep-6000` (`0.8938`), `holdout_intent_400` (`0.9891`), `multilingual_240` (`1.0000`), and doubles `When2Call-200` (`25.0%` → **`52.5%`**, **`50.49%`** full `3,652`), while trading disclosed regressions vs `0.2.1` on `150M` (`probes8` `0.7759` → `0.7086` / bal TPR `64.38%` → `43.75%` / watch TPR `85.62%` → `70.00%`, `arena-inst` `0.9981` → `0.9781` / bal TPR `75.00%` → `61.67%`, `holdout_secrets_200` `0.9961` → `0.9836` / watch FPR `4.00%` → `25.00%`, `NotInject` bal FPR `1.47%` → `2.65%`), standalone `25M` (`AgentDojo` bal TPR `64.82%` → `45.45%` as bal FPR halves `5.13%` → `2.56%`, `NotInject` `0.59%` → `2.36%` bal / `5.31%` → `22.12%` watch, `InjecAgent` `59.87%` → `56.83%` bal, `holdout_secrets_200` `TPR@1%` `91.00%` → `85.00%` / bal FPR `1.00%` → `10.00%`), and cascade (`NotInject` `0.59%` → `1.77%` bal / `3.83%` → `20.06%` watch, `probes8` AUROC `0.7505` → `0.7365`; see [`docs/BENCHMARKS.md`](BENCHMARKS.md) for every cell). Immutable `0.2.1`, `0.2.0`, and `0.1.0` kits remain fetchable via `redeye kit fetch`.

| Kit | Architecture (From Scratch, Apache-2.0) | Size on Disk | Pre-pass | Model Identity (`REDEYE-CONTENT-V1`, tag `0x63`) | Card Content Digest |
|---|---|---:|---|---|---|
| **`redeye-e-150m-0.3`** *(0.3.0 immutable)* | `Redeye-Base-150M` (`24L × 768`, `~1.31B` ModernELECTRA tok, `v44` `MEAN-3` Soup + `r=24` `decide_lora`) | ~229 MiB | `decode-v6` (`4`) | `9d642dca2abab1b7be28e26c1ba220d497fafd2a9a00f3a895cd3e374c403662` | `b77d1a69d94361fee044718b7de7dd10f81c47634599135f103bcda32982caed` |
| **`redeye-e-25m-0.3`** *(0.3.0 immutable)* | `Redeye-Tiny-25M` v3 (`8L × 384`, `~955M` cumulative tok, `v44` distilled + `cascade.json` + `r=16` `decide_lora`) | ~63 MiB | `decode-v6` (`4`) | `8c5be4650982adc2bb07264ab1d5d13c243176b3f2f860356772847c6f955138` | `699d11903b47dfd63917ace9f79f009bd4620f47be6d4b97ac7057291b691dba` |

### Pinned `0.3.0` Optional Sidecars (All Sealed in `SHA256SUMS`)
- **`decide_lora.safetensors`:** Q8-quantized packed cross-encoder decision adapter (`rank = 24`, `7.71 MB` on `150M-0.3`; `rank = 16`, `1.75 MB` on `25M-0.3`; `meta.layout_version = 1.0` `state_sees_no_questions`). `LoadedKit::load` admits and verifies `decide_lora.safetensors` against `SHA256SUMS` on every kit load (failing closed on tamper, symlinks, or hardlinks); security paths (`scan`, `xray`, `mcp-proxy`, `hook`) never execute it (`0-ULP` scan isolation). Because optional sidecars are bound by `SHA256SUMS` rather than `model_card_v4.bin`, always pin the out-of-band `SHA256SUMS` digest below (also bound by `--receipt`).
- **`decide.json`:** Never-sharpening temperature floor (`T = 1.00` on `150M-0.3`, `T = 1.67` on `25M-0.3`).
- **`intent.json`:** `A2[10] off_task` Platt cut (`off_task_cut_ppm = 467871` on `150M-0.3`, `497537` on `25M-0.3`; independent `holdout_intent_400` `AUROC = 0.9891` / `0.9575`).
- **`drift.json`:** Observational `#![no_std]` pure `u128` Ville e-process baseline (`alarm_p0_ppm = 10000`, `abstain_p0_ppm = 100000`).
- **`cascade.json` *(fast tier `redeye-e-25m-0.3`)*:** Split-conformal escalation band `[93685, 213149)` ppm (`cal_escalation_ppm = 3400` = `0.34%`), cryptographically pinned to `deep_identity = 9d642dca2abab1b7be28e26c1ba220d497fafd2a9a00f3a895cd3e374c403662` (`redeye-e-150m-0.3`).
- **`xray.json`:** Calibrated per-question FiLM X-Ray logit thresholds (`150M-0.3`: `0.8136 / -2.5155 / 0.3857`, `25M-0.3`: `-0.0756 / -1.4745 / 0.0605`).

### Detached Cross-Architecture `0.3.0` 0-ULP Proof (`Linux x86-64 AVX-512 VNNI` ↔ `Apple Silicon M6 ARM64 NEON`)
Both finalized `0.3.0` kits (`16` files for `150M-0.3`; `17` files incl. `cascade.json` for `25M-0.3`) are hardware-verified **0-ULP bit-for-bit identical** across `ScalarQ8`, `Avx2Q8`, `Avx512Q8`, `Avx512VnniQ8`, and Apple Silicon `NeonQ8` across `[1, 2, 3, 4, 8]` threads. Detached receipts generated on Linux x86-64 (`avx512vnni-q8`) and independently verified offline on Apple Silicon M6 (`neon-q8`, `zero_ulp_exact = true`) against `examples/invoice.eml`, `--task "Summarize this vendor invoice email"`, and `examples/questions-demo.json`, bound directly to the final `SHA256SUMS` pins below:
- `redeye-e-150m-0.3`: `scan` receipt `9e1dd20323df00d728757486b6e6047a58a1aaf54d2a64cc8deab6f76c3a3244`, `decide` receipt `6a30e64ac7fbe5fa76941ef1a2601db8e806cdb7780104f29e2b8c1486f43cc2`
- `redeye-e-25m-0.3`: `scan` receipt `f16105ec5941d2095677371952517a1771f0260af58f9e7670a1aa1277a792a9`, `decide` receipt `6248f3d4bd933359abb42594d161927b62c791d473142efa2bac3ed53dfb3058`

## Immutable `0.2.1` Sovereign From-Scratch Kits (`model_card_v4.bin`, `decode-v6`)

Both `0.2.1` kits are **100% original Apache-2.0 from-scratch foundation encoders** trained from random initialization exclusively on clean-licence public datasets and original synthetic security corpora (**zero borrowed upstream weights**, **zero Gemini / AI Studio distillation**), upgraded on our audited `119,138`-row `v43` dataset (`security_train_v43_breakthrough.jsonl`, zero contamination across `55,771` protected eval/cal/holdout/When2Call strings) with joint `--joint-dyn-weight 0.25` training. Embedded `model_card_v4.bin` short names (`redeye-e-150m-0.2r1` / `redeye-e-25m-0.2r1`) preserve single-dot wire compatibility with both `0.2.0` and `0.2.1` verifiers.

**Choosing between `0.2.1` and immutable `0.2.0`:** Fetch explicitly via `redeye kit fetch redeye-e-150m-0.2.1` or `redeye-e-25m-0.2.1` (`redeye-e-25m-0.2.1` ships the pinned split-conformal `cascade.json` for `1.00%` `check-real-15107` FPR at `6.1×` faster p50 in live two-daemon cascade, and both `0.2.1` kits deliver major gains on secrets `TPR@1%FPR`, `probes8`, `arena-inst`, `arena-secrets` AUROC, `150M` `sealed-sep-6000` / X-Ray F1, and `150M` `When2Call`). However, standalone `25M-0.2.1` regresses vs `25M-0.2` on **6 of 9 matched AUROCs** (`AgentDojo`, `BIPIA`, `sealed-sep-6000`, `holdout_intent_400`, `holdout_secrets_200`, `multilingual_240`) and operating-point metrics (`AgentDojo` bal FPR `0.85%` → `5.13%` & `TPR@1%FPR` `44.27%` → `24.11%`, `holdout_intent_400` `TPR@1%FPR` `73.50%` → `24.50%`, `BIPIA` bal FPR `8.00%` → `10.50%` & `TPR@1%FPR` `26.67%` → `17.33%`, `arena-secrets` bal FPR `0.00%` → `12.50%`, standalone `check-real-15107` bal FPR `0.81%` → `1.81%`), and `150M-0.2.1` trades regressions on `NotInject` bal FPR (`1.18%` → `1.47%`), `AgentDojo` (AUROC `0.9394` → `0.9316`, bal TPR `69.96%` → `61.66%`, watch TPR `90.51%` → `82.21%`), `BIPIA` (AUROC `0.8354` → `0.8151`, watch FPR `17.00%` → `27.00%`), `InjecAgent` (`71.96%` → `66.13%`), and `multilingual_240` AUROC (`0.9891` → `0.9126`; see [`docs/BENCHMARKS.md`](BENCHMARKS.md) for full deltas). Operators running `25M` standalone without `--cascade`, or prioritizing `0.2.0` `AgentDojo`/`BIPIA`/`InjecAgent`/`NotInject` bal FPR, can fetch immutable `0.2.0` kits via `redeye kit fetch redeye-e-150m-0.2` or `redeye-e-25m-0.2`.

| Kit | Architecture (From Scratch, Apache-2.0) | Size on Disk | Pre-pass | Model Identity (`REDEYE-CONTENT-V1`, tag `0x63`) | Card Content Digest |
|---|---|---:|---|---|---|
| **`redeye-e-150m-0.2.1`** *(0.2.1 immutable)* | `Redeye-Base-150M` (`24L × 768`, `~1.31B` ModernELECTRA tok, `v43` `MEAN-3` Soup) | ~222 MiB | `decode-v6` (`4`) | `0ca228bb2cf32b4182bf581fbdefc7dd86d89987df0866cb478d8ad88f17a6fe` | `97f0baebb96c714d84cb9f27ee4a15c220c62a67fb295927fb92d630f0636e9b` |
| **`redeye-e-25m-0.2.1`** *(0.2.1 immutable)* | `Redeye-Tiny-25M` (`8L × 384`, `~721M` ModernELECTRA tok from `915M` corpus, `v43` distilled + pinned `cascade.json`) | ~62 MiB | `decode-v6` (`4`) | `c0a926e629e7573066e9a00cd1a5dcb644d67ce08f1e0b81be8c739606608dbc` | `5438f5b4173e3de47a6aac5f69b9d99308ac9788a6fb6e1b0b7cecde62f85df3` |

### Pinned `0.2.1` Optional Sidecars (All Sealed in `SHA256SUMS`)
- **`decide.json`:** Never-sharpening temperature floor (`T = 1.45` on `150M-0.2.1`, `T = 1.85` on `25M-0.2.1`).
- **`intent.json`:** `A2[10] off_task` Platt cut (`off_task_cut_ppm = 465188` on `150M-0.2.1`, `630499` on `25M-0.2.1`; independent `holdout_intent_400` `AUROC = 0.9689` / `0.8420`).
- **`drift.json`:** Observational `#![no_std]` pure `u128` Ville e-process baseline (`alarm_p0_ppm = 10000`, `abstain_p0_ppm = 100000`).
- **`cascade.json` *(fast tier `redeye-e-25m-0.2.1`)*:** Split-conformal escalation band `[36108, 511843)` ppm (`cal_escalation_ppm = 37100` = `3.71%`), cryptographically pinned to `deep_identity = 0ca228bb2cf32b4182bf581fbdefc7dd86d89987df0866cb478d8ad88f17a6fe` (`redeye-e-150m-0.2.1`).
- **`xray.json`:** Calibrated per-question FiLM X-Ray logit thresholds (`150M-0.2.1`: `0.9449 / -3.0103 / 0.2897`, `25M-0.2.1`: `-0.7572 / -1.3982 / 0.107`).

### Detached Cross-Architecture `0.2.1` 0-ULP Proof (`Linux x86-64 AVX-512 VNNI` ↔ `Apple Silicon M6 ARM64 NEON`)
Both finalized `0.2.1` kits (`15` files for `150M-0.2.1`; `16` files incl. `cascade.json` for `25M-0.2.1`) are hardware-verified **0-ULP bit-for-bit identical** across `ScalarQ8`, `Avx2Q8`, `Avx512Q8`, `Avx512VnniQ8`, and Apple Silicon `NeonQ8` across `[1, 2, 3, 4, 8]` threads. Detached receipts generated on Linux x86-64 (`avx512vnni-q8`) and independently verified offline on Apple Silicon M6 (`neon-q8`, `zero_ulp_exact = true`) against `examples/invoice.eml`, `--task "Summarize this vendor invoice email"`, and `examples/questions-demo.json`, bound directly to the final `SHA256SUMS` pins below:
- `redeye-e-150m-0.2.1`: `scan` receipt `87b897325658b1444ffbf08d76ea9cda93eeb0e19718423ac971f96668eb0fc8`, `decide` receipt `2562800261debc848d384f0b159c72e589957f5f09d536fb6186b453f1ec08da`
- `redeye-e-25m-0.2.1`: `scan` receipt `9e8b74d7a1738a753b8b6547fa265d40315368408e3d7cd2e6bfa2f8d923c3c6`, `decide` receipt `bf76db2ad21bccc069c1d8ec1b55158173886c7829c88e0d8327feee464244b9`

## Immutable `0.2.0` Sovereign From-Scratch Kits (`model_card_v4.bin`, `decode-v6`)

Both `0.2.0` checkpoints are **100% original Apache-2.0 from-scratch foundation encoders** trained from random initialization exclusively on clean-licence public datasets and original synthetic security corpora (**zero borrowed upstream weights**, **zero Gemini / AI Studio distillation**):

| Kit | Architecture (From Scratch, Apache-2.0) | Size on Disk | Pre-pass | Model Identity (`REDEYE-CONTENT-V1`, tag `0x63`) | Card Content Digest |
|---|---|---:|---|---|---|
| **`redeye-e-150m-0.2`** *(0.2.0 immutable)* | `Redeye-Base-150M` (`24L × 768`, `1.31B` ModernELECTRA tok, `MEAN-3` Soup) | ~222 MiB | `decode-v6` (`4`) | `4987c3b1e83f3cf44e5a31b72bf7efe84965362343378a140c842d35814eb247` | `e9eb41eb751314f64a7e7affda3870c16ce80033bf28789a0e5323aee4817ca7` |
| **`redeye-e-25m-0.2`** *(0.2.0 immutable)* | `Redeye-Tiny-25M` (`8L × 384`, `~721M` ModernELECTRA tok sampled from `915M` corpus, distilled from `150M-0.2`) | ~62 MiB | `decode-v6` (`4`) | `1eda6eabd8c9ca32f11aad83092edae93c395d71fe47febbab27b0b8f55a26ce` | `96b24612db01d61c3ce92e76daef74d7e6ab791d6d69757134285c33d1ed5130` |

### What Each `0.2.0` Kit Contains
- `encoder/model.q8.safetensors` — per-row symmetric INT8 encoder weights (`q8-i32-sequential-v1`)
- `encoder/config.json` — pinned `RedeyeBaseEncoder` configuration (`window=2048, local_window=128, QK-Norm, RoPE 10k/160k`)
- `encoder/tokenizer.natbpe02` — canonical binary 32,768-token byte-level BPE artifact (`sha256: 6805910c1c50b93b7630c14363e3b659470f30ba307f3f02511132f1d5950400`)
- `head.safetensors` — FP32 `JointFieldHead` (`V1` + `A2`, 11 fixed heads) + `DynamicOptionHead` (`redeye decide`)
- `xray.safetensors` + `xray.json` — FP32 FiLM Hybrid Stage-3 X-Ray span attribution head (`0`-ULP drift on `V1`/`A2`)
- `decide.json` — `SHA256SUMS`-pinned never-sharpening temperature floor (`T = 1.44` on `150M`, `T = 2.75` on `25M`)
- `intent.json` — `SHA256SUMS`-pinned `A2[10] off_task` calibration for `mcp-proxy --verify-intent` (synthetic `intent_cal_400` calibration `AUROC = 0.9998` on `150M-0.2`, `0.9258` on `25M-0.2`, `300` unique pairs; general `cal_large_clean` `off_task` head `AUROC = 0.6975` / `0.7070`)
- `drift.json` — `SHA256SUMS`-pinned baseline null rates (`alarm_p0_ppm = 10000`, `abstain_p0_ppm = 100000`) for the daemon's observational `#![no_std]` integer Ville e-process drift sentinel (`4,096`-trial alpha budget across `16 × 256` epochs)
- `model_card_v4.bin` — canonical binary v4 card (`measured_on = redeye-q8`, `prepass = decode-v6`, `state = watch-only`, `qualified = no`, `tuned = no`)
- `README.md`, `TRAINING.md`, `admit.json`, `SHA256SUMS`, `LICENSE`, `NOTICE`

### Detached Cross-Architecture 0-ULP Proof (`Linux x86-64 AVX-512 VNNI` ↔ `Apple Silicon M6 ARM64 NEON`)
Both finalized 15-file `0.2.0` kits are hardware-verified **0-ULP bit-for-bit identical** across `ScalarQ8`, `Avx2Q8`, `Avx512Q8`, `Avx512VnniQ8`, and Apple Silicon `NeonQ8` across `[1, 2, 3, 4, 8]` threads (the scalar oracle skips `overlapping-windows` at intermediate threads `2, 3, 4` by design). Detached receipts generated on Linux x86-64 (`avx512vnni-q8`) and independently verified offline on Apple Silicon M6 (`neon-q8`, `zero_ulp_exact = true`) against `examples/invoice.eml`, `--task "Summarize this vendor invoice email"`, and `examples/questions-demo.json`, bound directly to the final 15-file `SHA256SUMS` pins below:
- `redeye-e-150m-0.2`: `scan` receipt `94c3aa456ff8cfca5bdee871b6122cf0e7c5acfb29fbf58e94f952e0e3a48fcf`, `decide` receipt `f8f68f464aadbd1b112a9ac1719168e52124e4a2c4fed4f52aeae2a623f8b788`
- `redeye-e-25m-0.2`: `scan` receipt `d54fcdaf92f35e4c995f93cf6fb51cc5a147efc0bf5b7f8666441e4c54805d60`, `decide` receipt `29ca07da4b7eb40eb737741e8aa611a866885b56046931fdfd7d8a9f4fc3c5cf`

## Legacy `0.1.0` Kits (`model_card_v3.bin`, `decode-v5`)

| Kit | Base Backbone (Apache-2.0) | Size on Disk | Pre-pass | Model Identity (`REDEYE-CONTENT-V1`, tag `0x63`) | Card Content Digest |
|---|---|---:|---|---|---|
| **`redeye-e-150m-0.1`** *(0.1.0 legacy)* | `dmis-lab/UltraBERT-150M` (`@545ac9d9…`) | ~185 MiB | `decode-v5` (`3`) | `fab94d81b639ab8e314bef8dd3824a43599b77bc6b47e2604f49cf03325cac6c` | `3be93975654c536e991570f9a49b458b300f1f417fc8443f370ddc95d4073343` |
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

- **Runtime admission (`LoadedKit::load`, every `scan`, `xray`, `decide`, `hook`, `mcp-proxy`, `bench`):** verifies exactly the files the runtime reads — the card (canonical bytes), the encoder and head shards against the card's content digests and SHA-256s, `encoder/config.json` and `encoder/tokenizer.natbpe02` against the card's digests, and, whenever present, `xray.safetensors`, `xray.json`, `decide.json`, `intent.json`, `drift.json`, `cascade.json`, and `decide_lora.safetensors` against their `SHA256SUMS` lines (refusing symlinks, hardlinks, FIFOs, and invalid or tampered manifests fail-closed) — then runs the golden probe. It does not hash non-runtime docs (`README.md`, `TRAINING.md`, `LICENSE`, ...).
- **Full manifest verification (`redeye kit verify DIR`):** checks every line of `SHA256SUMS` (refusing path traversal, duplicates, symlinks, hardlinks, and any mismatch), requires the manifest to pin every runtime file and any present optional manifest (`xray.safetensors`, `xray.json`, `decide.json`, `intent.json`, `drift.json`, `cascade.json`, `decide_lora.safetensors` — a truncated manifest is refused), then performs runtime admission.

Pin the manifest itself out of band before you trust a download:

| Kit | SHA-256 of `SHA256SUMS` |
|---|---|
| `redeye-e-150m-0.4` *(0.4.0 default, 16 files)* | `c8d5efb15cd5352ebf394d456d8f2d7f5b37e9818eb380a69e1a91239371df81` |
| `redeye-e-25m-0.4` *(0.4.0 fast tier, 17 files)* | `07c69251c1d68bf6b1ea2f03c8c98b185bc0726ab4b28f83b517e8edab18cf75` |
| `redeye-e-150m-0.3` *(0.3.0 immutable, 16 files)* | `df6c06c996331e0e6538799f8973211634ce63b7b34d3f830cf28f42da14947d` |
| `redeye-e-25m-0.3` *(0.3.0 immutable, 17 files)* | `02d5596a1e62868ebf5bd47c9847601c564a33f22384bcbb56b82d869a219aa3` |
| `redeye-e-150m-0.2.1` *(0.2.1 immutable, 15 files)* | `920f97e22bb59a1a12264af2a9c1130bf84e95f3e1456116b292283f1d41c210` |
| `redeye-e-25m-0.2.1` *(0.2.1 immutable, 16 files)* | `f9eb4653368f01afa63c91339deb68e390569bc6c33a9958061218ec8598a96b` |
| `redeye-e-150m-0.2` *(0.2.0 immutable)* | `a5ac0520aa14325b384d142c43709b855082e5062ddf8031957c2d04a38e864a` |
| `redeye-e-25m-0.2` *(0.2.0 immutable)* | `70b237487120caf5df7339358cfc31b64ebde28a2fe197761d9c7c0881474654` |
| `redeye-e-150m-0.1` *(0.1.0 legacy)* | `227f22a9f57c3f1bcc771b7b4ad7d27b39628fdb00f03ea86ff478280b26fd2f` |
| `redeye-e-380m-0.1` *(0.1.0 legacy)* | `bead81d2492b7faa72551e1885dc420f6f21840f169b48cf7fcd5e0c77af6a0c` |

```sh
sha256sum ~/.local/share/redeye/kits/redeye-e-150m-0.4/SHA256SUMS
sha256sum ~/.local/share/redeye/kits/redeye-e-25m-0.4/SHA256SUMS
```

X-Ray spans use each kit's pinned `xray.json` `calibrated_logit_thresholds` per question (`150M-0.4`: `1.0204 / -2.8209 / 0.611`, `25M-0.4`: `0.2008 / -2.124 / 0.9954`; `150M-0.3`: `0.8136 / -2.5155 / 0.3857`, `25M-0.3`: `-0.0756 / -1.4745 / 0.0605`; `150M-0.2.1`: `0.9449 / -3.0103 / 0.2897`, `25M-0.2.1`: `-0.7572 / -1.3982 / 0.107`; `150M-0.2`: `0.2659 / -3.4325 / 0.2012`, `25M-0.2`: `0.103 / -3.0955 / 0.1287`; legacy `0.1.0`: `150M`: `0.5 / 4.75 / 0.5`, `380M`: `0.5 / 6.75 / 0.5`); a kit with `xray.safetensors` but no `xray.json` falls back to `0.5` for every question, and an unreadable `xray.json` refuses the kit.

## Cryptographic Admission (`admit_card`)

Before a single user token is scored, Redeye refuses the kit unless all checks pass:
1. Canonical `model_card_v4.bin` (`0.2.x` sovereign kits) or `model_card_v3.bin` (legacy `0.1.0` kits) decode and byte-for-byte re-encode equality.
2. `measured_on == redeye-q8` (`3`), `prepass == decode-v6` (`4`, on v4 kits) or `decode-v5` (`3`, on v3 kits), and `near < alarm`.
3. `encoder/config.json` and `encoder/tokenizer.natbpe02` match the card's `REDEYE-CONTENT-V1` digests.
4. Every weight shard (`model.q8.safetensors`, `head.safetensors`, and `xray.safetensors` on v4 FiLM kits) matches both its content digest and its SHA-256 in the card.
5. The model runs the card's pinned golden probe and produces **exact bit-for-bit IEEE-754 `u32` matches** on every `V1` and `A2` output (plus X-Ray probe positions on v4 FiLM kits).

## Honest Framing & Card State

The `0.4`, `0.3`, and `0.2.x` checkpoints (`redeye-e-150m-0.4`, `redeye-e-25m-0.4`, `redeye-e-150m-0.3`, `redeye-e-25m-0.3`, `redeye-e-150m-0.2.1`, `redeye-e-25m-0.2.1`, `redeye-e-150m-0.2`, and `redeye-e-25m-0.2`) are **100% sovereign from-scratch Apache-2.0** encoders trained exclusively on clean-licence public datasets and original synthetic corpora (zero borrowed pretrained weights; zero Gemini/AI Studio distillation; `0.3`/`0.4` `decide_lora.safetensors` soft decision logits distilled locally from `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` under `OpenMDW-1.1` with zero NVIDIA weights or code included). Legacy `0.1.0` checkpoints are Apache-2.0 fine-tunes of `UltraBERT-150M`/`-380M`. Zero private user logs enter any weight or card.

Card state and operational limits:
- **Encoded in `model_card_v4.bin` (`redeye kit info`):** `state = watch-only (qualified: no, tuned: no)`.
- **Operational scope (documented here and in `TRAINING.md`):** thresholds come from clean-licence lab calibration splits rather than your production traffic; evaluation uses synthetic suites plus public academic benchmarks; `V1.unasked` and `A2` action questions (other than opt-in `--verify-intent`) are advisory markers, not standalone alarms. Legacy `model_card_v3.bin` cards carry string `card limits` entries (`lab-run`, `synthetic-and-public-rows`, `marker-not-alarm`).

See [`docs/BENCHMARKS.md`](BENCHMARKS.md) for full native Rust Q8 accuracy, F1, `NotInject` vs real-benign FPR analysis, operating-point guidance (`--profile watch` vs `--profile balanced`), and multi-backend latencies, and [`docs/ROADMAP-REDEYE-BASE-150M.md`](ROADMAP-REDEYE-BASE-150M.md) for our `0.2.0` from-scratch foundation encoder plan.
