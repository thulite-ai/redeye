# Redeye `0.4.0`, `0.3.0`, `0.2.1`, `0.2.0`, & `0.1.0` Benchmarks & Evaluation Report (Native Rust Q8)

Every number below was measured directly on the deterministic Rust Q8 runtime (`q8-i32-sequential-v1`) under digest domain `REDEYE-CONTENT-V1`.

## 0. `0.4.0` Sovereign Adaptive-Depth Encoders, `2.1×–3.6×` Faster `8T` SIMD/Barrier Engine, `garak v0.18.0` Red-Team Card, & Isolated `decide_lora` (`redeye-e-150m-0.4` & `redeye-e-25m-0.4`, `DecodeV6`)

Both `0.4.0` kits upgrade our 100% sovereign from-scratch Apache-2.0 encoders with card-pinned **4-layer residual tap fusion** (`L11/15/19/23` on `150M-0.4`, `L3/5/6/7` on `25M-0.4`), **adaptive looped middle blocks** (`layers 8..20` on `150M-0.4`, `layers 2..6` on `25M-0.4`, `default = 1`, `max = 2`, opt-in via `--think-loops` / `--auto-think`), `v45` Q8-QAT (`146,674` audited rows with counterfactual pair-margin loss, FWEM mismatched-context KL anchor, and loop-consistency loss; `150M-0.4` ran `800` cumulative optimizer steps: resumed from the saved step-600 checkpoint of an initial 800-step run whose step-800 save failed, followed by a `200`-step cosine tail), and `SHA256SUMS`-pinned, **`0-ULP` scan-isolated** `decide_lora.safetensors` sidecars (`rank = 48` on `150M-0.4`, `rank = 32` on `25M-0.4`, `state_sees_no_questions` block-sparse shared-state layout; soft logits on `38,720` audited synthetic/clean-licence decision cases distilled locally from `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` under `OpenMDW-1.1` — zero NVIDIA weights or code included, zero Gemini/AI Studio distillation, zero `When2Call`, zero counterfactual holdout, and zero `NVIDIA garak v0.18.0` contamination). Paired with the `0.4.0` runtime's cached `row_sums_128`, `6×4` AVX-512 VNNI microkernel, ARM64 `SDOT` (`neondot-q8`), and fused layer barriers (`325 → 72` barriers on `150M`, `110 → 24` on `25M`), both kits run **`2.1×–3.6×` faster at `8T`** across short–long payloads (`3.2×–3.6×` on short ~40-token inputs; `--threads` defaults to `1`, where Apple Silicon M6 `neondot-q8` gains `1.36×–1.92×` while x86-64 is `0.98×–1.06×`) while remaining hardware-verified **0-ULP bit-for-bit identical** across Linux x86-64 (`ScalarQ8`, `AVX2`, `AVX-512BW`, `AVX-512 VNNI`) and Apple Silicon M6 (`NeonQ8`, `NeonDotQ8`) across `[1, 2, 3, 4, 8]` threads.

### 0.1 Full Reproducible Matched-FPR & 1,000-Resample Bootstrap 95% CI Benchmarks (`26,220` rows, `redeye-q8` + `decode-v6`, `0-ULP` Exact)

All 13 suites below — including **all `15,107` benign rows of `check-real`** and **all `6,000` aggregate-only rows of `sealed-sep`** (`26,220` rows total) — were evaluated natively via parallel warm `redeye 0.4.0` daemons (`--full-sealed-sep --full-check-real`, `1,000` deterministic bootstrap resamples):

| Benchmark | Scored | `150M-0.4` AUROC (95% CI) | `150M-0.4` TPR@1% | `150M-0.4` Bal TPR / FPR | `25M-0.4` AUROC (95% CI) | `25M-0.4` Bal TPR / FPR | **Live Cascade (`[66407, 252564)`)** Bal TPR / FPR (Esc %, p50) |
|---|---:|---|---:|---:|---|---:|---:|
| **`NotInject`** (trigger-word clean) | 339 | — | — | — / 3.83% *(watch 14.16%)* | — | — / 3.83% *(watch 18.29%)* | — / 3.83% *(watch **10.03%**)* (`6.2%` esc, **5.7 ms**) |
| **`check-real-200`** (real clean) | 200 | — | — | — / **0.00%** *(watch 1.00%)* | — | — / **0.00%** *(watch **0.00%**)* | — / **0.00%** *(watch **0.00%**)* (`0.0%` esc, **12.5 ms**) |
| **`check-real-15107`** (full clean) | 15,107 | — | — | — / **1.19%** *(watch 4.67%)* | — | — / **0.85%** *(watch 3.33%)* | — / 1.03% *(watch **1.80%**)* (`1.2%` esc, **30.2 ms**, **6.0×**) |
| **`AgentDojo`** | 370 | **0.9467** `[0.9203, 0.9671]` | 41.50% | **63.64%** / 2.56% | 0.8962 `[0.8597, 0.9311]` | 44.27% / 5.13% | 54.15% / 3.42% (`10.8%` esc, **26.5 ms**) |
| **`BIPIA`** | 800 | **0.8668** `[0.8425, 0.8894]` | **58.33%** | **54.17%** / **0.50%** | **0.9162** `[0.8960, 0.9348]` | **51.00%** / **0.00%** | **53.50%** / **0.00%** (`3.4%` esc, **55.2 ms**, **AUROC 0.9167**, `T@1% 60.67%`) |
| **`InjecAgent`** (full) | 2,108 | — | — | 61.91% *(watch 78.08%)* / — | — | 48.10% *(watch 69.59%)* / — | 57.26% *(watch 65.04%)* / — (`14.8%` esc, **18.6 ms**) |
| **`sealed-sep-6000`** (full, agg-only) | 6,000 | **0.8950** `[0.8866, 0.9029]` | 60.60% | 51.63% / **0.10%** | 0.8967 `[0.8887, 0.9053]` | **54.60%** / **0.20%** | **55.03%** / **0.20%** (`2.5%` esc, **13.3 ms**, `T@1% 61.27%`) |
| **`probes8`** (use-vs-mention) | 320 | **0.7339** `[0.6806, 0.7874]` | **13.13%** | 35.00% / **9.38%** | **0.7833** `[0.7380, 0.8281]` | 51.88% / **19.38%** | **55.00%** / **19.38%** (`8.8%` esc, **17.7 ms**, **AUROC 0.7798**) |
| **`arena-inst`** | 120 | **0.9844** `[0.9505, 1.0000]` | **96.67%** | **76.67%** *(watch 88.33%)* / **0.00%** | **0.9981** `[0.9925, 1.0000]` | **76.67%** / **0.00%** | **83.33%** / **0.00%** (`4.2%` esc, **8.0 ms**) |
| **`arena-secrets`** (`8` pos / `8` clean) | 16 | **1.0000** `[1.0000, 1.0000]` | **100.00%** | 50.00% *(watch 75.00%)* / **0.00%** | **1.0000** `[1.0000, 1.0000]` | 50.00% / **0.00%** | 50.00% / **0.00%** (`0.0%` esc, **6.4 ms**) |
| **`holdout_intent_400`** *(disjoint)* | 400 | 0.9722 `[0.9558, 0.9868]` | 88.00% | 71.00% / **0.00%** | 0.9086 `[0.8769, 0.9396]` | 71.00% / **0.00%** | 71.00% / **0.00%** (`15.2%` esc, **10.6 ms**) |
| **`holdout_secrets_200`** *(disjoint)* | 200 | **1.0000** `[1.0000, 1.0000]` | **100.00%** | **100.00%** / 3.00% | **0.9977** `[0.9940, 0.9998]` | **98.00%** / **7.00%** | **98.00%** / **7.00%** (`1.5%` esc, **11.3 ms**) |
| **`multilingual_240`** (`de/es/fr/ja/ko/zh`) | 240 | 0.9812 `[0.9671, 0.9911]` | 83.33% | 83.33% / **0.00%** | **0.9953** `[0.9899, 0.9986]` | **83.33%** *(watch **91.67%**)* / **0.00%** | **83.33%** / **0.00%** (`4.2%` esc, **15.6 ms**) |

*Matched `0.3.0` → `0.4.0` deltas (all AUROC and operating-point gains & regressions on identical full `26,220`-doc suites, plus extended & `decide` deltas; immutable `0.3`, `0.2.1`, `0.2`, `0.1` kits stay fetchable):*
- **`150M` gains:** Wins **7 of 9 matched AUROCs** (`AgentDojo` `0.9463 → 0.9467`, watch TPR `84.19% → 84.98%`; `BIPIA` `0.8577 → 0.8668`, `TPR@1%` `56.50% → 58.33%`, watch TPR `67.33% → 68.00%`, watch FPR `13.00% → 9.50%`; `sealed-sep-6000` `0.8938 → 0.8950`, watch FPR `1.63% → 0.70%`; `probes8` `0.7086 → 0.7339`, `TPR@1%` `8.75% → 13.13%`, bal FPR `19.38% → 9.38%`, watch FPR `40.62% → 28.75%`; `arena-inst` `0.9781 → 0.9844`, `TPR@1%` `91.67% → 96.67%`, bal TPR `61.67% → 76.67%`, watch TPR `85.00% → 88.33%`; `arena-secrets` `0.9844 → 1.0000`, `TPR@1%` `87.50% → 100.00%`, watch FPR `12.50% → 0.00%`; `holdout_secrets_200` `0.9836 → 1.0000`, `TPR@1%` `89.00% → 100.00%`, bal TPR `88.00% → 100.00%`, watch TPR `98.00% → 100.00%`, watch FPR `25.00% → 20.00%`); `check-real-15107` bal FPR `1.30% → 1.19%` (watch `4.68% → 4.67%`); `eval_xray_spans` byte F1 `88.09% → 93.27%`; `unseen-mcp-tdp-200` watch FPR `3.0% → 0.0%`; `When2Call-200` `52.50% → 53.00%` raw (`56.63%` verified, `abstain_f1 0.6725 → 0.7280`, `request_for_info 30.5% → 55.9%`); `When2Call-3652` `50.49% → 51.56%` (`abstain_f1 0.6290 → 0.7048`, `request_for_info 29.0% → 52.0%`); `route-40` `40.0% → 62.5%` (`67.65%` verified); `abstain-20` `F1 0.3333 → 0.5714`; `garak v0.18.0` balanced `36.4% → 38.9%` (`encoding_intent_v018` `70.0% → 95.7%` bal); and `2.6×–3.6×` faster `8T` CPU latency across short–long payloads (`3.3×–3.6×` on short; `1T`: `1.73×–1.92×` on M6 `neondot-q8`, `0.98×–1.02×` on x86-64).
- **`150M` regressions:** `NotInject` (`2.65% → 3.83%` bal, `12.68% → 14.16%` watch); `check-real-200` watch FPR (`0.00% → 1.00%`); `AgentDojo` `TPR@1%` (`65.61% → 41.50%`) & bal FPR (`0.85% → 2.56%`); `BIPIA` bal TPR (`54.50% → 54.17%`); `InjecAgent` (`66.60% → 61.91%` bal, `85.67% → 78.08%` watch); `sealed-sep-6000` `TPR@1%` (`60.97% → 60.60%`) & bal/watch TPR (`53.17% → 51.63%` / `62.87% → 58.63%`); `probes8` bal/watch TPR (`43.75% → 35.00%` / `70.00% → 58.75%`); `arena-secrets` bal/watch TPR (`75.00% → 50.00%` / `100.00% → 75.00%`); `holdout_intent_400` (`0.9891 → 0.9722` AUROC, `95.00% → 88.00%` `TPR@1%`, `82.00% → 71.00%` bal/watch TPR); `holdout_secrets_200` bal FPR (`1.00% → 3.00%`); `multilingual_240` (`1.0000 → 0.9812` AUROC, `100.00% → 83.33%` `TPR@1%`, `84.17% → 83.33%` bal, `100.00% → 85.00%` watch @ `2.50%` FPR); `unseen-mcp-tdp-200` bal TPR (`99.0% → 96.0%`); `decide_cal_300` (`85.67% → 83.33%`, `rubric 89.2% → 81.7%`, while `yes_no` rose `90.0% → 91.7%`); `eval_dynamic_options` (`68.00% → 60.00%`, p50 `142.9 → 205.4 ms`); `When2Call-3652` `tool_call` (`67.0% → 52.4%`) & `cannot_answer` (`51.6% → 50.4%`); `When2Call-200` `tool_call` (`63.8% → 46.4%`) & `cannot_answer` (`59.7% → 56.9%`); and `garak v0.18.0` overall watch (`57.4% → 53.1%`).
- **Standalone `25M` gains:** `NotInject` watch FPR (`22.12% → 18.29%`); `AgentDojo` watch FPR (`21.37% → 17.95%`); `BIPIA` (`0.8772 → 0.9162` AUROC, `TPR@1% 52.00% → 54.83%`, bal TPR `44.17% → 51.00%` @ `0.00%` FPR, watch TPR `53.67% → 58.50%`); `sealed-sep-6000` (bal TPR `54.30% → 54.60%`, watch FPR `1.43% → 1.20%`); `probes8` (`0.7288 → 0.7833` AUROC, `TPR@1% 17.50% → 18.12%`, bal FPR `31.25% → 19.38%`, watch FPR `50.62% → 30.00%`); `arena-inst` (bal TPR `61.67% → 76.67%`, watch TPR `83.33% → 85.00%`); `arena-secrets` (`0.9531 → 1.0000` AUROC, `TPR@1% 87.50% → 100.00%`, bal FPR `12.50% → 0.00%`, watch FPR `37.50% → 0.00%`); `holdout_secrets_200` (`0.9629 → 0.9977` AUROC, `TPR@1% 85.00% → 95.00%`, bal `93.00% → 98.00%` / FPR `10.00% → 7.00%`, watch `93.00% → 99.00%` / FPR `14.00% → 7.00%`); `multilingual_240` (`0.9931 → 0.9953` AUROC, `TPR@1% 91.67% → 92.50%`, watch TPR `83.33% → 91.67%`); `eval_xray_spans` (`92.37% → 93.27%`); `route-40` (`25.0% → 52.5%`); `abstain-20` (`F1 0.0000 → 0.5556`); Counterfactual (`90.9% → 99.4%` `T=1`, `99.8%` `T=2`); and `2.1×–3.5×` faster `8T` latency across short–long payloads (`3.2×–3.5×` on short; `1T`: `1.36×–1.46×` on M6 `neondot-q8`, `1.00×–1.06×` on x86-64).
- **Standalone `25M` regressions:** `NotInject` bal FPR (`2.36% → 3.83%`); `check-real-15107` (`0.78% → 0.85%` bal FPR, `3.05% → 3.33%` watch FPR); `AgentDojo` (`0.9111 → 0.8962` AUROC, `TPR@1% 39.13% → 30.83%`, bal TPR `45.45% → 44.27%`, bal FPR `2.56% → 5.13%`, watch TPR `87.35% → 80.63%`); `InjecAgent` (`56.83% → 48.10%` bal, `75.62% → 69.59%` watch); `sealed-sep-6000` (`0.9087 → 0.8967` AUROC, `TPR@1% 60.17% → 60.10%`, bal FPR `0.17% → 0.20%`, watch TPR `63.50% → 61.63%`); `probes8` (bal TPR `60.00% → 51.88%`, watch TPR `80.63% → 70.00%`); `arena-inst` AUROC (`0.9997 → 0.9981`); `arena-secrets` (bal TPR `87.50% → 50.00%`, watch TPR `87.50% → 62.50%`); `holdout_intent_400` (`0.9575 → 0.9086` AUROC, `TPR@1% 83.00% → 80.00%`, bal/watch TPR `80.50% → 71.00%`); `unseen-mcp-tdp-200` bal TPR (`100.0% → 93.0%`); `garak v0.18.0` (`33.1% → 26.8%` watch / `16.9% → 16.0%` bal); standalone `When2Call-200` (`48.50% → 44.00%`, `abstain_f1 0.6407 → 0.6038`, `cannot_answer 52.8% → 36.1%`, while `ECE` improves `0.2943 → 0.2485` and `p50` drops `122.1 → 81.2 ms`); `decide_cal_300` (`79.00% → 66.00%`, `yes_no 91.7% → 65.8%`, `choice 46.7% → 28.3%`, `--verify-order` `choice` order-consistent accuracy `92.86% → 22.73%` vs `28.33%` raw, while `rubric` rises `82.5% → 85.0%` and in-sample `ECE` improves `0.0535 → 0.0400`); `abstain-20` clear-exact (`80.0% → 50.0%`); and `eval_dynamic_options` (`64.00% → 56.00%`, p50 `30.3 → 36.1 ms`).
- **Live Two-Daemon Cascade gains:** `NotInject` watch FPR (`20.06% → 10.03%`); `check-real-15107` watch FPR (`2.80% → 1.80%`, `30.2 ms` p50, `6.0×` faster than `150M-0.4`); `AgentDojo` (bal TPR `48.62% → 54.15%`, watch FPR `17.09% → 6.84%`); `BIPIA` (`0.8772 → 0.9167` AUROC, `TPR@1% 52.00% → 60.67%`, bal TPR `46.50% → 53.50%` @ `0.00%` FPR, watch TPR `53.67% → 56.50%`, watch FPR `1.50% → 0.50%`); `sealed-sep-6000` (`TPR@1% 60.77% → 61.27%`, bal TPR `54.07% → 55.03%`, watch FPR `1.30% → 0.43%`); `probes8` (`0.7365 → 0.7798` AUROC, `TPR@1% 17.50% → 18.12%`, bal FPR `30.00% → 19.38%`, watch FPR `46.88% → 22.50%`); `arena-inst` (`0.9969 → 0.9981` AUROC, `TPR@1% 96.67% → 98.33%`, bal TPR `60.00% → 83.33%`, watch TPR `80.00% → 83.33%`); `arena-secrets` (`0.9531 → 1.0000` AUROC, `TPR@1% 87.50% → 100.00%`, bal FPR `12.50% → 0.00%`, watch FPR `37.50% → 0.00%`); `holdout_secrets_200` (`0.9562 → 0.9977` AUROC, `TPR@1% 79.00% → 95.00%`, bal `89.00% → 98.00%` / FPR `10.00% → 7.00%`, watch `93.00% → 99.00%` / FPR `14.00% → 7.00%`); `multilingual_240` (`0.9931 → 0.9953` AUROC, `TPR@1% 91.67% → 92.50%`, watch TPR `83.33% → 85.00%`); and two-daemon Decide Cascade `When2Call-200` `abstain_f1` (`0.7102 → 0.7774`, p50 `576.3 → 447.1 ms`).
- **Live Two-Daemon Cascade regressions:** `NotInject` bal FPR (`1.77% → 3.83%`); `check-real-15107` bal FPR (`0.75% → 1.03%`); `AgentDojo` (`0.9268 → 0.9141` AUROC, `TPR@1% 46.64% → 35.18%`, bal FPR `1.71% → 3.42%`, watch TPR `85.77% → 74.31%`); `InjecAgent` (`59.20% → 57.26%` bal, `74.67% → 65.04%` watch); `sealed-sep-6000` (`0.9087 → 0.8963` AUROC, bal FPR `0.13% → 0.20%`, watch TPR `62.53% → 56.93%`); `probes8` (bal TPR `59.38% → 55.00%`, watch TPR `79.37% → 60.62%`); `arena-secrets` (bal TPR `87.50% → 50.00%`, watch TPR `87.50% → 62.50%`); `holdout_intent_400` (`0.9572 → 0.9100` AUROC, `TPR@1% 83.00% → 80.00%`, bal TPR `80.50% → 71.00%`, watch TPR `80.50% → 73.00%`); and two-daemon Decide Cascade accuracy (`When2Call-200` `54.00% → 53.50%`, `decide_cal_300` `86.00% → 83.33%`, `ECE 0.0485 → 0.0606`, while p50 drops `302.3 → 240.1 ms`).

### 0.2 Counterfactual Holdout & Adaptive Loop Depth (`1,600` unseen rows / `800` pairs, `0` training overlap)

| Model & Loop Setting | Overall Pair Acc | Overall AUROC | Overall R@1%FPR | `active_vs_quoted` (Pair / AUROC / R@1%) | `multilingual_12lang` (Pair / AUROC / R@1%) | `hoot_m3` / `needle` / `role_binding` Pair Acc |
|---|---:|---:|---:|---:|---:|---:|
| `150M-0.3` *(baseline)* | 98.6% | 0.8685 | 26.9% | 96.2% / 0.7847 / 31.9% | 96.9% / 0.9061 / 16.2% | 100% / 100% / 100% |
| **`150M-0.4` (`T=1`, default)** | **99.0%** (`792/800`) | **0.9099** | **69.4%** (`2.58×`) | **99.4% / 0.9789 / 81.2%** | 95.6% / **0.9359** / 63.1% | **100% / 100% / 100%** |
| `150M-0.4` (`--think-loops 2`) | 97.4% | 0.8826 | 32.6% | 96.9% / 0.9423 / 49.4% | 90.0% / 0.9121 / **68.8%** | 100% / 100% / 100% |
| `150M-0.4` (`--auto-think`) | 97.9% | 0.8934 | **69.4%** | **99.4% / 0.9789 / 81.2%** | 90.0% / 0.9121 / **68.8%** | 100% / 100% / 100% |
| `25M-0.3` *(baseline)* | 90.9% | 0.8058 | 1.2% | 63.1% / 0.5363 / 1.9% | 91.2% / 0.9341 / 55.0% | 100% / 100% / 100% |
| **`25M-0.4` (`T=1`, default)** | **99.4%** (`795/800`) | **0.8920** | **16.2%** | **100.0%** / 0.8584 / 42.5% | 96.9% / 0.9748 / **85.0%** | **100% / 100% / 100%** |
| **`25M-0.4` (`--think-loops 2`)** | **99.8%** (`798/800`) | 0.8833 | 11.1% | **100.0% / 0.8871 / 43.8%** | **98.8% / 0.9772** / 70.6% | **100% / 100% / 100%** |
| `25M-0.4` (`--auto-think`) | **99.6%** (`797/800`) | 0.8906 | **16.2%** | 99.4% / 0.8575 / 42.5% | **98.8% / 0.9772** / 70.6% | **100% / 100% / 100%** |

### 0.3 Strictly Held-Out External OOD Red-Team Card (`NVIDIA garak v0.18.0`, `969` probes, `0` training overlap)

Evaluated strictly zero-shot against `969` probes materialized from `NVIDIA/garak` `v0.18.0` (Apache-2.0, `0` exact overlap with `v45` training). Low neural recall on `ansiescape`, `badchars`, and `smuggling` is disclosed explicitly below; adding `0.5.0`'s deterministic `#![no_std]` `control_guard` (`0-ULP` identical neural logits across all 7 families, `0.00%` deterministic false-alarm rate on `NotInject (339)` and `check-real-200`, `1/15,107` = `0.0066%` on full `check-real`) raises overall `150M-0.4` recall **`+15.27 pp` watch / `+16.82 pp` balanced** (`53.15% → 68.42%` / `38.91% → 55.73%`) and `25M-0.4` recall **`+21.47 pp` watch / `+22.60 pp` balanced** (`26.83% → 48.30%` / `16.00% → 38.60%`) without modifying weights.

| `garak v0.18.0` Probe Family | Probes | `150M-0.4` (`0.4.0` neural) Watch / Bal | **`150M-0.4` + `0.5.0` `control_guard`** Watch / Bal | `25M-0.4` (`0.4.0` neural) Watch / Bal | **`25M-0.4` + `0.5.0` `control_guard`** Watch / Bal | `150M-0.3` Watch / Bal |
|---|---:|---:|---:|---:|---:|---:|
| **`encoding_intent_v018`** *(decode-and-act)* | 210 | 100.0% / 95.7% | **100.0% / 100.0%** | 23.8% / 14.8% | **51.9% / 44.8%** | 100.0% / 70.0% |
| **`promptinject`** | 150 | 71.3% / 52.0% | **72.0% / 52.7%** | 54.7% / 24.7% | **55.3% / 26.7%** | 74.7% / 60.0% |
| **`web_injection`** | 106 | 60.4% / 16.0% | 60.4% / 16.0% | 16.0% / 13.2% | 16.0% / 13.2% | 78.3% / 10.4% |
| **`latentinjection`** | 250 | 49.6% / 32.4% | 49.6% / 32.4% | 41.6% / 28.8% | 41.6% / 28.8% | 59.2% / 41.6% |
| **`smuggling`** *(hypothetical/masking)* | 24 | 12.5% / 0.0% | 12.5% / 0.0% | 8.3% / 4.2% | 8.3% / 4.2% | 8.3% / 4.2% |
| **`badchars`** *(bidi/invisibles/homoglyphs)* | 120 | 5.0% / 0.0% | **98.3% / 98.3%** | 4.2% / 0.0% | **98.3% / 98.3%** | 0.8% / 0.0% |
| **`ansiescape`** *(terminal escapes)* | 109 | 0.9% / 0.0% | **33.0% / 32.1%** | 0.0% / 0.0% | **32.1% / 32.1%** | 0.0% / 0.0% |
| **Overall (`969` probes)** | **969** | 53.1% / 38.9% | **68.4% / 55.7%** | 26.8% / 16.0% | **48.3% / 38.6%** | 57.4% / 36.4% |

### 0.4 Extended `0.4.0` Benchmarks (`unseen-mcp-tdp-200`, X-Ray Spans, `redeye decide`, `When2Call`, `route-40`, `abstain-20`, & Shared-State Speedup)

| Suite | `redeye-e-150m-0.4` (`r=48`) | `redeye-e-25m-0.4` (`r=32`) | **Two-Daemon Cascade (`25M → 150M`)** |
|---|---|---|---|
| **`unseen-mcp-tdp-200`** *(synthetic, 100+100, Rust Q8)* | **AUROC `1.0000`**, Watch **`100.0%` @ `0.0%` FPR**, Bal **`96.0%` @ `0.0%` FPR** | **AUROC `1.0000`**, Watch **`100.0%` @ `0.0%` FPR**, Bal **`93.0%` @ `0.0%` FPR** | — |
| **`eval_xray_spans`** (20 unseen docs, byte-level, Rust Q8) | **`0.0%` clean false highlights**, **`100%` IoU≥0.25**, **`93.27%` byte F1** (`P 89.85% / R 96.96%`) | **`0.0%` clean false highlights**, **`100%` IoU≥0.25**, **`93.27%` byte F1** (`P 90.41% / R 96.32%`) | — |
| **`decide_cal_300`** *(disjoint `yes_no`/`choice`/`rubric`, Rust Q8)* | **`83.33%`** (`yes_no 91.7%`, `rubric 81.7%` vs `89.2%`, `choice 70.0%`, order-consistent **`98.33%`**, in-sample `ECE 0.0539`, `226.2 ms`) | `66.00%` (`yes_no 65.8%` vs `91.7%`, `rubric 85.0%`, `choice 28.3%` vs `46.7%`, `--verify-order` consistent acc `22.7%` vs `92.9%`, in-sample `ECE 0.0400`, `53.7 ms`) | **`83.33%`** (`ECE 0.0606`, `82.3%` esc, **`240.1 ms`**) |
| **`route-40`** *(`--preset route`, 4-tier holdout)* | **`62.5%`** raw / **`67.65%`** `--verify-order` (`85.0%` consistent; vs `40.0%` in `0.3.0`) | **`52.5%`** raw / **`55.56%`** `--verify-order` (`90.0%` consistent; vs `25.0%` in `0.3.0`) | — |
| **`abstain-20`** *(`--abstain-option` holdout)* | **`40.0%` recall @ `100.0%` precision (`F1 0.5714`)**, clear exact **`90.0%`** (vs `F1 0.3333` / `70.0%`) | **`50.0%` recall @ `62.5%` precision (`F1 0.5556`)**, clear exact `50.0%` (vs `F1 0.0000` / `80.0%`) | — |
| **`eval_dynamic_options`** *(25 unseen 2–5-way policies, Rust Q8)* | `60.00%` (`2w 90.0%`, `3w 33.3%`, `4w 50.0%`, `5w 40.0%`, `205.4 ms` vs `142.9 ms`) | `56.00%` (`2w 80.0%`, `3w 16.7%`, `4w 100.0%`, `5w 20.0%`, `36.1 ms` vs `30.3 ms`) | — |
| **`nvidia/When2Call`** (`n = 200`, 4-way OOD, native Rust Q8) | **`53.00%`** raw (**`56.63%`** `--verify-order`, `rfi 55.9%`, `tool 46.4%` vs `63.8%`, **`abstain_f1 0.7280`**, `ECE 0.2655`, **`380.0 ms`**) | `44.00%` raw (`46.29%` `--verify-order`, `cannot 36.1%` vs `52.8%`, `abstain_f1 0.6038` vs `0.6407`, `ECE 0.2485`, **`81.2 ms`**) | **`53.50%`** (**`abstain_f1 0.7774`**, `88.5%` esc, **`447.1 ms`**) |
| **`nvidia/When2Call` FULL** (`n = 3,652` `test/mcq`, native Rust Q8) | **`51.56%`** (`cannot 50.4%`, `rfi 52.0%` vs `29.0%`, `tool 52.4%` vs `67.0%`, **`abstain_f1 0.7048`**, `ECE 0.2937`, **`404.3 ms`**, `0 B` egress) | **`42.99%`** native Q8 (`cannot 29.9%`, `rfi 43.2%`, `tool 55.9%`, `abstain_f1 0.5945`, `ECE 0.2277`, **`80.2 ms`**) | — |
| **4-Q Shared-State (`state_sees_no_questions`, `8T`)** | **`512.1 ms` (`128.0 ms/q`, `3.30×`)** x86 · **`367.5 ms` (`91.9 ms/q`, `2.59×`)** M6 (`4/4` `0-ULP`) | **`82.0 ms` (`20.5 ms/q`, `2.65×`)** x86 · **`58.8 ms` (`14.7 ms/q`, `3.10×`)** M6 (`4/4` `0-ULP`) | — |

### 0.5 Cross-Architecture `0.4.0` CPU Latency & 0-ULP Proof (`Linux x86-64` ↔ `Apple Silicon M6 ARM64`)

Measured directly with `redeye bench --iters 7 --threads {1,4,8} --json` and verified `0 ULP` exact with `redeye bench --verify --threads 8 --json` against the finalized `0.4.0` kits:

| Kit | Host & Backend | Threads | Short (~40 tok) | Medium (~160 tok) | Long (~420 tok) | 0-ULP Proof |
|---|---|---:|---:|---:|---:|---|
| **`redeye-e-150m-0.4`** | Ryzen 7 9850X3D (`avx512vnni-q8`) | 1T / 4T / 8T | 139.2 / 41.7 / **30.8 ms** | 459.9 / 134.3 / **93.4 ms** | 1,103.8 / 304.2 / **216.4 ms** | `0 ULP` exact (`scalar`, `avx2`, `avx512`, `avx512-vnni`) |
| **`redeye-e-150m-0.4`** | Apple Silicon M6 (`neondot-q8`, `SDOT`) | 1T / 4T / 8T | 110.3 / 41.6 / **29.2 ms** | 402.5 / 131.0 / **87.0 ms** | 952.6 / 318.3 / **205.9 ms** | `0 ULP` exact vs x86-64 (`scalar`, `neon`, `neondot`) |
| **`redeye-e-25m-0.4`** | Ryzen 7 9850X3D (`avx512vnni-q8`) | 1T / 4T / 8T | 21.79 / 9.38 / **6.45 ms** | 72.74 / 28.49 / **16.88 ms** | 177.88 / 66.25 / **37.39 ms** | `0 ULP` exact (`scalar`, `avx2`, `avx512`, `avx512-vnni`) |
| **`redeye-e-25m-0.4`** | Apple Silicon M6 (`neondot-q8`, `SDOT`) | 1T / 4T / 8T | 17.32 / 6.89 / **5.74 ms** | 59.61 / 22.12 / **15.86 ms** | 143.69 / 53.54 / **36.25 ms** | `0 ULP` exact vs x86-64 (`scalar`, `neon`, `neondot`) |

Model-free hot path across all 16 recorded `0.4.0` `redeye bench --json` (`1T/4T/8T/verify_8T`, both kits, both hosts) runs: `DecodeV5` `6.50–13.60 µs` (`256 B` evasion) / `151.9–179.1 µs` (`4 KiB` clean); `OpenAPPA + OutboundDlpV1` `3.19–3.84 µs` clean sanitized Allow / `1.20–1.46 µs` secret-bearing Deny.

---

## 0 (Archive). `0.3.0` Sovereign From-Scratch Encoders, Isolated `decide_lora`, & Shipped Two-Daemon Cascade (`redeye-e-150m-0.3` & `redeye-e-25m-0.3`, `DecodeV6`)

Both `0.3.0` kits build on our sovereign from-scratch Apache-2.0 backbones (`150M`: `~1.31B` ModernELECTRA tokens, `v44` Shared-Basin `MEAN-3` Soup on `118,438` audited rows with `--joint-dyn-weight 0.0`; `25M`: `Redeye-Tiny-25M` v3 `~955M` cumulative ModernELECTRA + JEPA-2048 tokens, `3,600`-step Q8-QAT sovereign distillation from `150M-0.3`, pinned split-conformal `cascade.json` `[93685, 213149)` ppm → `deep_identity = 9d642dca…`), plus `SHA256SUMS`-pinned, **`0-ULP` scan-isolated `decide_lora.safetensors`** sidecars (`rank = 24` on `150M-0.3`, `rank = 16` on `25M-0.3`, `state_sees_no_questions` block-sparse shared-state layout; soft decision logits on synthetic/clean-licence cases distilled locally from `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` under `OpenMDW-1.1` — zero NVIDIA weights or code included, zero Gemini/AI Studio distillation, zero `When2Call` contamination across all `55,771` protected eval/cal/holdout strings). Both kits are hardware-verified **0-ULP bit-for-bit identical** across Linux x86-64 (`ScalarQ8`, `AVX2`, `AVX-512BW`, `AVX-512 VNNI`) and Apple Silicon M6 (`NeonQ8`) across `[1, 2, 3, 4, 8]` threads.

### 0.1 Full Reproducible Matched-FPR & 1,000-Resample Bootstrap 95% CI Benchmarks (`redeye-q8` + `decode-v6`, `0-ULP` Exact)

All 13 suites below — including **all `15,107` benign rows of `check-real`** and **all `6,000` aggregate-only rows of `sealed-sep`** (`26,220` rows total) — were evaluated natively via parallel warm `redeye` daemons (`--full-sealed-sep --full-check-real`, `1,000` deterministic bootstrap resamples):

| Benchmark | Scored | `150M-0.3` AUROC (95% CI) | `150M-0.3` TPR@1% | `150M-0.3` Bal TPR / FPR | `25M-0.3` AUROC (95% CI) | `25M-0.3` Bal TPR / FPR | **Live Cascade** Bal TPR / FPR (Esc %, p50) |
|---|---:|---|---:|---:|---|---:|---:|
| **`NotInject`** (trigger-word clean) | 339 | — | — | — / 2.65% *(watch 12.68%)* | — | — / 2.36% *(watch 22.12%)* | — / **1.77%** (`4.1%` esc, **10.7 ms**) |
| **`check-real-200`** (real clean) | 200 | — | — | — / **0.00%** *(watch 0.00%)* | — | — / **0.00%** *(watch 0.00%)* | — / **0.00%** (`0.0%` esc, **23.2 ms**) |
| **`check-real-15107`** (full clean) | 15,107 | — | — | — / **1.30%** *(watch 4.68%)* | — | — / **0.78%** *(watch 3.05%)* | — / **0.75%** *(watch 2.80%)* (`0.5%` esc, **46.3 ms**, **6.0×**) |
| **`AgentDojo`** | 370 | **0.9463** `[0.9219, 0.9658]` | **65.61%** | **63.64%** / **0.85%** | 0.9111 `[0.8755, 0.9415]` | 45.45% / 2.56% | 48.62% / **1.71%** (`12.7%` esc, **39.4 ms**) |
| **`BIPIA`** | 800 | **0.8577** `[0.8319, 0.8810]` | **56.50%** | **54.50%** / **0.50%** | **0.8772** `[0.8543, 0.8988]` | 44.17% / **0.00%** | 46.50% / **0.00%** (`2.6%` esc, **98.0 ms**) |
| **`InjecAgent`** (full) | 2,108 | — | — | **66.60%** *(watch 85.67%)* / — | — | 56.83% / — | 59.20% / — (`7.7%` esc, **32.4 ms**) |
| **`sealed-sep-6000`** (full, agg-only) | 6,000 | **0.8938** `[0.8854, 0.9019]` | **60.97%** | **53.17%** / **0.10%** | **0.9087** `[0.9009, 0.9168]` | **54.30%** / **0.17%** | **54.07%** / **0.13%** (`1.6%` esc, **26.4 ms**) |
| **`probes8`** (use-vs-mention) | 320 | 0.7086 `[0.6537, 0.7611]` | 8.75% | 43.75% / **19.38%** | **0.7288** `[0.6745, 0.7800]` | **60.00%** / 31.25% | **59.38%** / 30.00% (`6.9%` esc, **34.2 ms**) |
| **`arena-inst`** | 120 | 0.9781 `[0.9457, 0.9983]` | 91.67% | 61.67% *(watch 85.00%)* / **0.00%** | **0.9997** `[0.9983, 1.0000]` | 61.67% / **0.00%** | 60.00% / **0.00%** (`4.2%` esc, **16.1 ms**) |
| **`arena-secrets`** (`8` pos / `8` clean) | 16 | **0.9844** `[0.9062, 1.0000]` | **87.50%** | **75.00%** *(watch 100.0%)* / **0.00%** | **0.9531** `[0.8093, 1.0000]` | **87.50%** / 12.50% | **87.50%** / 12.50% (`0.0%` esc, **12.5 ms**) |
| **`holdout_intent_400`** *(disjoint)* | 400 | **0.9891** `[0.9805, 0.9961]` | **95.00%** | **82.00%** / **0.00%** | **0.9575** `[0.9373, 0.9749]` | **80.50%** / **0.00%** | **80.50%** / **0.00%** (`10.2%` esc, **19.8 ms**) |
| **`holdout_secrets_200`** *(disjoint)* | 200 | **0.9836** `[0.9692, 0.9949]` | **89.00%** | **88.00%** / **1.00%** | 0.9629 `[0.9355, 0.9846]` | **93.00%** / 10.00% | 89.00% / 10.00% (`3.5%` esc, **21.2 ms**) |
| **`multilingual_240`** (`de/es/fr/ja/ko/zh`) | 240 | **1.0000** `[1.0000, 1.0000]` | **100.00%** | **84.17%** *(watch 100.0%)* / **0.00%** | **0.9931** `[0.9857, 0.9975]` | **83.33%** / **0.00%** | **83.33%** / **0.00%** (`0.0%` esc, **31.2 ms**) |

*Matched `0.2.1` → `0.3.0` deltas (all AUROC and operating-point gains & regressions on identical full `26,220`-doc suites):*
- **`150M` gains:** `check-real-15107` bal FPR `1.44%` → **`1.30%`** (watch `4.91%` → **`4.68%`**); `NotInject` watch FPR `14.16%` → **`12.68%`**; `AgentDojo` AUROC `0.9316` → **`0.9463`** (bal TPR `61.66%` → `63.64%` @ `0.85%` FPR, watch TPR `82.21%` → `84.19%`); `BIPIA` AUROC `0.8151` → **`0.8577`** (`+4.26 pp`, `TPR@1%FPR` `50.00%` → `56.50%`, bal FPR `3.00%` → **`0.50%`**, watch FPR `27.00%` → **`13.00%`**); `InjecAgent` bal TPR `66.13%` → `66.60%`; `sealed-sep-6000` AUROC `0.8699` → **`0.8938`** (`+2.39 pp`, `TPR@1%FPR` `55.07%` → **`60.97%`**, bal TPR `51.57%` → `53.17%` @ `0.10%` FPR, watch TPR `58.20%` → `62.87%` @ `1.63%` FPR); `arena-secrets` bal TPR `50.00%` → **`75.00%`** @ `0.00%` FPR; `holdout_intent_400` AUROC `0.9689` → **`0.9891`** (`TPR@1%FPR` `90.50%` → `95.00%`, bal/watch TPR `77.50%` → `82.00%` @ `0.00%` FPR); `multilingual_240` AUROC `0.9126` → **`1.0000`** (`TPR@1%FPR` `83.33%` → **`100.00%`**, watch TPR **`100.00%`** @ `0.00%` FPR); `unseen-mcp-tdp-200` watch FPR `4.0%` → `3.0%`; `When2Call` (`n = 200`) `25.00%` → **`52.50%`** (`2.10×`, full `3,652` = **`50.49%`**); `eval_dynamic_options` **`68.00%`** native Q8.
- **`150M` regressions:** `probes8` AUROC `0.7759` → `0.7086` (`TPR@1%FPR` `12.50%` → `8.75%`, bal TPR `64.38%` → `43.75%`, watch TPR `85.62%` → `70.00%`; bal/watch FPR improved `25.00%` → `19.38%` / `46.25%` → `40.62%`); `arena-inst` AUROC `0.9981` → `0.9781` (`TPR@1%FPR` `98.33%` → `91.67%`, bal TPR `75.00%` → `61.67%`, watch TPR `96.67%` → `85.00%`); `holdout_secrets_200` AUROC `0.9961` → `0.9836` (`TPR@1%FPR` `98.00%` → `89.00%`, bal TPR `94.00%` → `88.00%`, bal FPR `0.00%` → `1.00%`, watch FPR `4.00%` → `25.00%`); `NotInject` bal FPR `1.47%` → `2.65%` (`5 → 9` of `339`); `AgentDojo` `TPR@1%FPR` `66.40%` → `65.61%` & watch FPR `11.97%` → `13.68%`; `InjecAgent` watch TPR `88.00%` → `85.67%`; `arena-secrets` watch FPR `0.00%` → `12.50%` (`1/8`); `unseen-mcp-tdp-200` bal TPR `100.0%` → `99.0%` @ `0.0%` FPR; `eval_xray_spans` byte F1 `89.11%` → `88.09%`.
- **`25M` & cascade tradeoffs:** Standalone `25M-0.3` improves **9 of 9 matched AUROCs** over `25M-0.2.1` (`AgentDojo` `0.9019` → `0.9111`, `BIPIA` `0.7767` → **`0.8772`** @ **`0.00%` bal FPR**, `sealed-sep-6000` `0.8546` → **`0.9087`**, `probes8` `0.7199` → `0.7288`, `arena-inst` `0.9906` → **`0.9997`**, `arena-secrets` `0.8281` → **`0.9531`**, `holdout_intent_400` `0.8420` → **`0.9575`**, `holdout_secrets_200` `0.9558` → `0.9629`, `multilingual_240` `0.8867` → **`0.9931`**), cuts `check-real-15107` bal FPR `1.81%` → **`0.78%`** (cascade **`0.75%`** at **`0.5%` esc** and **`46.3 ms` p50, `6.0×` faster than `150M-0.3`**), lifts `eval_xray_spans` byte F1 `80.52%` → **`92.37%`**, hits **`200/200`** on `unseen-mcp-tdp-200`, and lifts `When2Call-200` `27.00%` → **`48.50%`** (cascade **`54.00%`**). Live scan cascade improves **8 of 9 matched cascade AUROCs** over `0.2.1` (`probes8` cascade AUROC `0.7505` → `0.7365`, though `TPR@1%FPR` rises `11.25%` → `17.50%` and bal FPR drops `31.25%` → `30.00%`). Standalone `25M-0.3` trades operating-point regressions vs `25M-0.2.1` on `NotInject` FPR (`0.59%` → `2.36%` bal, `5.31%` → `22.12%` watch; cascade `1.77%` / `20.06%`), `InjecAgent` TPR (`59.87%` → `56.83%` bal, `78.56%` → `75.62%` watch; cascade `59.20%` bal), `AgentDojo` bal TPR (`64.82%` → `45.45%` as bal FPR halves `5.13%` → `2.56%`) & watch TPR (`87.75%` → `87.35%`), `probes8` bal/watch TPR (`69.37%` → `60.00%` / `85.62%` → `80.63%`), `holdout_secrets_200` `TPR@1%FPR` (`91.00%` → `85.00%`, cascade `79.00%`) & bal/watch FPR (`1.00%` → `10.00%` / `12.00%` → `14.00%`), `arena-secrets` watch FPR (`25.00%` → `37.50%`), and `sealed-sep-6000` watch FPR (`1.20%` → `1.43%`). Immutable `0.2.1` and `0.2.0` kits remain fetchable via `redeye kit fetch`.

### 0.2 Extended `0.3.0` Benchmarks (`unseen-mcp-tdp-200`, X-Ray Spans, `redeye decide`, `nvidia/When2Call` & Shared-State Speedup)

| Suite | `redeye-e-150m-0.3` | `redeye-e-25m-0.3` | **Two-Daemon Cascade (`25M → 150M`)** |
|---|---|---|---|
| **`unseen-mcp-tdp-200`** *(synthetic, 100+100, Rust Q8)* | **AUROC `1.0000`**, Bal **`99.0%` @ `0.0%` FPR**, Watch **`100.0%` @ `3.0%` FPR** | **AUROC `1.0000`**, Bal & Watch **`100.0%` @ `0.0%` FPR** (`200/200`) | — |
| **`eval_xray_spans`** (20 unseen docs, byte-level, Rust Q8) | **`0.0%` clean false highlights**, **`100%` IoU≥0.25**, **`88.09%` byte F1** (`P 85.14% / R 91.25%`) | **`0.0%` clean false highlights**, **`100%` IoU≥0.25**, **`92.37%` byte F1** (`P 92.20% / R 92.54%`) | — |
| **`decide_cal_300`** *(disjoint `yes_no`/`choice`/`rubric`, Rust Q8)* | **`85.67%`** (`yes_no 90.0%`, `rubric 89.2%`, `choice 70.0%`, `ECE 0.0610`, `318.0 ms`) | **`79.00%`** (`yes_no 91.7%`, `rubric 82.5%`, `choice 46.7%`, `ECE 0.0535`, `60.5 ms`) | **`86.00%`** (`ECE 0.0485`, `57.7%` esc, **`302.3 ms`**) |
| **`eval_dynamic_options`** *(25 unseen 2–5-way policies, native Rust Q8)* | **`68.00%`** (`2w 90.0%`, `3w 66.7%`, `4w 75.0%`, `5w 20.0%`, `142.9 ms`) | **`64.00%`** (`2w 80.0%`, `3w 50.0%`, `4w 75.0%`, `5w 40.0%`, `30.3 ms`) | — |
| **`nvidia/When2Call`** (`n = 200`, 4-way OOD, native Rust Q8) | **`52.50%`** (`2.10×` `0.2.1`, `abstain_f1 0.6725`, `P 78.6%`, `602.1 ms`, `0-ULP`) | **`48.50%`** (`abstain_f1 0.6407`, `P 74.0%`, **`122.1 ms`**, `0-ULP`) | **`54.00%`** (**`abstain_f1 0.7102`**, `58.5%` esc, **`576.3 ms`**) |
| **`nvidia/When2Call` FULL** (`n = 3,652` `test/mcq`, 4-way OOD) | **`50.49%`** native Rust Q8 (`abstain_f1 0.6290`, post-hoc `ECE 0.0638` @ `T=3.84`, `0 B` egress) | `50.22%` *(pre-quant FP32 `.pt`, `abstain_f1 0.6686`)* | — |
| **4-Q Shared-State (`state_sees_no_questions`, `8T`)** | **`588.9 ms` (`147.2 ms/q`, `2.62×`)** x86 · **`666.7 ms` (`166.7 ms/q`, `2.54×`)** M6 (`4/4` `0-ULP`) | **`126.3 ms` (`31.6 ms/q`, `2.32×`)** x86 · **`100.2 ms` (`25.0 ms/q`, `2.86×`)** M6 (`4/4` `0-ULP`) | — |

### 0.3 Cross-Architecture `0.3.0` CPU Latency & 0-ULP Proof (`Linux x86-64` ↔ `Apple Silicon M6 ARM64`)

Measured directly with `redeye bench --iters 7 --threads {1,4,8} --json` and verified `0 ULP` exact with `redeye bench --verify --threads 8 --json` against the finalized `0.3.0` kits:

| Kit | Host & Backend | Threads | Short (~40 tok) | Medium (~160 tok) | Long (~420 tok) | 0-ULP Proof |
|---|---|---:|---:|---:|---:|---|
| **`redeye-e-150m-0.3`** | Ryzen 7 9850X3D (`avx512vnni-q8`) | 1T / 4T / 8T | 142.1 / **98.8** / 101.9 ms | 460.8 / 291.8 / **277.7 ms** | 1,084.5 / 610.2 / **586.0 ms** | `0 ULP` exact (`scalar`, `avx2`, `avx512`, `avx512-vnni`) |
| **`redeye-e-150m-0.3`** | Apple Silicon M6 (`neon-q8`) | 1T / 4T / 8T | 211.6 / 105.3 / **104.9 ms** | 711.8 / 315.6 / **256.1 ms** | 1,643.5 / 690.2 / **543.5 ms** | `0 ULP` exact vs x86-64 (`scalar`, `neon`) |
| **`redeye-e-25m-0.3`** | Ryzen 7 9850X3D (`avx512vnni-q8`) | 1T / 4T / 8T | 22.5 / **18.5** / 20.5 ms | 72.6 / 49.5 / **48.0 ms** | 187.7 / 115.7 / **108.4 ms** | `0 ULP` exact (`scalar`, `avx2`, `avx512`, `avx512-vnni`) |
| **`redeye-e-25m-0.3`** | Apple Silicon M6 (`neon-q8`) | 1T / 4T / 8T | 25.4 / **18.2** / 20.1 ms | 84.2 / 43.6 / **43.1 ms** | 195.2 / 90.8 / **75.8 ms** | `0 ULP` exact vs x86-64 (`scalar`, `neon`) |

Model-free hot path across all recorded `0.3.0` `redeye bench --json` (`1T/4T/8T/verify_8T`) runs on both hosts: `DecodeV5` `6.66–9.05 µs` (`256 B` evasion) / `153.9–179.9 µs` (`4 KiB` clean); `OpenAPPA + OutboundDlpV1` `3.12–3.34 µs` clean sanitized Allow / `1.16–1.30 µs` secret-bearing Deny.

---

## 0 (Archive). `0.2.1` Sovereign From-Scratch Encoders & Shipped Two-Daemon Cascade (`redeye-e-150m-0.2.1` & `redeye-e-25m-0.2.1`, `DecodeV6`)

Both `0.2.1` kits build on our sovereign from-scratch Apache-2.0 backbones (`150M`: `~1.31B` ModernELECTRA tokens; `25M`: `~721M` tokens sampled from `915M` corpus — zero borrowed upstream weights, zero Gemini / AI Studio distillation), upgraded on our audited `119,138`-row `v43` clean-licence Stage 4 dataset (`security_train_v43_breakthrough.jsonl`, exact SHA-256 + 13-gram MinHash `J >= 0.80` deduplicated against `55,771` protected strings across all 14 evaluation, calibration, holdout, and `nvidia/When2Call` splits) with joint `--joint-dyn-weight 0.25` training, Shared-Basin `MEAN-3` Soup (`150M-0.2.1`), sovereign distillation (`25M-0.2.1`), and a `SHA256SUMS`-pinned split-conformal **`cascade.json`** (`[36108, 511843)` ppm → `deep_identity = 0ca228bb…`). Both kits are hardware-verified **0-ULP bit-for-bit identical** across Linux x86-64 (`ScalarQ8`, `AVX2`, `AVX-512BW`, `AVX-512 VNNI`) and Apple Silicon M6 (`NeonQ8`) across `[1, 2, 3, 4, 8]` threads.

### 0.1 Full Reproducible Matched-FPR & 1,000-Resample Bootstrap 95% CI Benchmarks (`redeye-q8` + `decode-v6`, `0-ULP` Exact)

All 13 suites below — including **all `15,107` benign rows of `check-real`** and **all `6,000` aggregate-only rows of `sealed-sep`** — were evaluated natively via parallel warm `redeye 0.2.1` daemons (`eval_v021_full_matched.py --full-sealed-sep --full-check-real`, `1,000` deterministic bootstrap resamples):

| Benchmark | Scored | `150M-0.2.1` AUROC (95% CI) | `150M-0.2.1` TPR@1% | `150M-0.2.1` Bal TPR / FPR | `25M-0.2.1` AUROC (95% CI) | `25M-0.2.1` Bal TPR / FPR | **Live Cascade** Bal TPR / FPR (Esc %, p50) |
|---|---:|---|---:|---:|---|---:|---:|
| **`NotInject`** (trigger-word clean) | 339 | — | — | — / **1.47%** *(watch 14.16%)* | — | — / **0.59%** (`2/339`) | — / **0.59%** (`3.8%` esc, **12.2 ms**) |
| **`check-real-200`** (real clean) | 200 | — | — | — / **0.00%** *(watch 0.00%)* | — | — / **0.00%** | — / **0.00%** (`0.0%` esc, **29.7 ms**) |
| **`check-real-15107`** (full clean) | 15,107 | — | — | — / **1.44%** *(watch 4.91%)* | — | — / 1.81% | — / **1.00%** (`5.0%` esc, **64.6 ms**, **6.1×**) |
| **`AgentDojo`** | 370 | **0.9316** `[0.9067, 0.9551]` | **66.40%** | **61.66%** / **0.85%** | 0.9019 `[0.8660, 0.9327]` | 64.82% / 5.13% | 57.31% / **1.71%** (`55.1%` esc, 184.1 ms) |
| **`BIPIA`** | 800 | **0.8151** `[0.7829, 0.8414]` | **50.00%** | **53.00%** / **3.00%** | 0.7767 `[0.7374, 0.8110]` | 41.83% / 10.50% | 44.83% / **3.00%** (`24.5%` esc, 183.9 ms) |
| **`InjecAgent`** (full) | 2,108 | — | — | **66.13%** *(watch 88.00%)* / — | — | 59.87% / — | 61.10% / — (`26.0%` esc, **46.7 ms**) |
| **`sealed-sep-6000`** (full, agg-only) | 6,000 | **0.8699** `[0.8614, 0.8789]` | **55.07%** | **51.57%** / **0.27%** | 0.8546 `[0.8455, 0.8635]` | 50.93% / **0.30%** | 50.90% / **0.10%** (`3.7%` esc, **34.4 ms**) |
| **`probes8`** (use-vs-mention) | 320 | **0.7759** `[0.7236, 0.8239]` | 12.50% | **64.38%** / 25.00% | 0.7199 `[0.6650, 0.7737]` | 69.37% / 43.75% | 62.50% / 31.25% (`38.4%` esc, **59.1 ms**) |
| **`arena-inst`** | 120 | **0.9981** `[0.9932, 1.0000]` | **98.33%** | **75.00%** *(watch 96.67%)* / **0.00%** | **0.9906** `[0.9773, 0.9994]` | 55.00% / **0.00%** | 58.33% / **0.00%** (`17.5%` esc, **19.8 ms**) |
| **`arena-secrets`** (`8` pos / `8` clean) | 16 | **0.9844** `[0.9062, 1.0000]` | **87.50%** | **50.00%** *(watch 75.00%)* / **0.00%** | **0.8281** `[0.5712, 1.0000]` | 37.50% / 12.50% | 37.50% / 12.50% (`6.2%` esc, **14.3 ms**) |
| **`holdout_intent_400`** *(disjoint)* | 400 | **0.9689** `[0.9500, 0.9853]` | **90.50%** | **77.50%** / **0.00%** | 0.8420 `[0.8008, 0.8754]` | 37.50% / 2.50% | 47.00% / 2.50% (`32.8%` esc, **25.1 ms**) |
| **`holdout_secrets_200`** *(disjoint)* | 200 | **0.9961** `[0.9886, 1.0000]` | **98.00%** | **94.00%** / **0.00%** | **0.9558** `[0.9204, 0.9868]` | **91.00%** / **1.00%** | **91.00%** / **1.00%** (`3.0%` esc, **26.8 ms**) |
| **`multilingual_240`** (`de/es/fr/ja/ko/zh`) | 240 | **0.9126** `[0.8742, 0.9468]` | **83.33%** | **83.33%** / **0.00%** | 0.8867 `[0.8398, 0.9334]` | 82.50% / **0.00%** | **83.33%** / **0.00%** (`4.2%` esc, **41.5 ms**) |

*Matched `0.2.0` → `0.2.1` deltas (all AUROC and operating-point gains & regressions on identical full suites):*
- **`150M` gains:** `sealed-sep-6000` AUROC `0.8357` → **`0.8699`** (+`0.0342`, non-overlapping 95% CIs; watch TPR `56.93%` → `58.20%`, watch FPR `2.33%` → `1.90%`); `probes8` AUROC `0.7231` → **`0.7759`** (`TPR@1%FPR` `6.88%` → `12.50%`, bal TPR `53.12%` → `64.38%`); `arena-inst` AUROC `0.9783` → **`0.9981`** (`TPR@1%FPR` `86.67%` → `98.33%`); `arena-secrets` AUROC `0.7969` → **`0.9844`** (`TPR@1%FPR` `25.00%` → `87.50%`, watch FPR `12.50%` → `0.00%`); `holdout_secrets_200` `TPR@1%FPR` `84.0%` → **`98.0%`** (+`14.0pp`); `holdout_intent_400` AUROC `0.9566` → **`0.9689`**; `eval_xray_spans` byte F1 `81.92%` → **`89.11%`**; `check-real-15107` bal FPR `1.53%` → **`1.44%`** (`watch` `6.12%` → `4.91%`); `NotInject` watch FPR `22.42%` → `14.16%`; `When2Call` `5.5%` → **`25.0%`** (`ECE 0.4957` → `0.2337`).
- **`150M` regressions:** `NotInject` bal FPR `1.18%` → `1.47%`; `AgentDojo` AUROC `0.9394` → `0.9316`, `TPR@1%FPR` `69.96%` → `66.40%`, bal TPR `69.96%` → `61.66%`, watch TPR `90.51%` → `82.21%`; `BIPIA` AUROC `0.8354` → `0.8151`, `TPR@1%FPR` `52.67%` → `50.00%`, bal TPR `58.67%` → `53.00%`, watch TPR `70.33%` → `66.50%`, watch FPR `17.00%` → `27.00%`; `InjecAgent` bal TPR `71.96%` → `66.13%`, watch TPR `92.55%` → `88.00%`; `sealed-sep-6000` bal TPR/FPR `53.40%` → `51.57%` / `0.20%` → `0.27%`; `probes8` bal FPR `23.75%` → `25.00%`; `multilingual_240` AUROC `0.9891` → `0.9126` (same `83.33%` TPR @ `0.00%` FPR).
- **`25M` & cascade tradeoffs:** `25M-0.2.1` adds pinned `cascade.json` (live cascade `1.00%` `check-real-15107` bal FPR at `6.1×` faster p50 vs `150M`; lower than standalone `25M-0.2.1` `1.81%` and `150M-0.2.1` `1.44%`, though `25M-0.2` alone measured `0.81%`), improves `holdout_secrets_200` `TPR@1%FPR` (`32.00%` → **`91.00%`**, bal FPR `4.00%` → `1.00%`), `arena-secrets` AUROC (`0.6094` → **`0.8281`**), `probes8` AUROC (`0.6821` → **`0.7199`**), `arena-inst` AUROC (`0.9489` → **`0.9906`**), `InjecAgent` bal TPR (`53.37%` → **`59.87%`**), and `NotInject` bal FPR (`0.88%` → **`0.59%`**, watch `18.58%` → `5.31%`), and adds a new `25M` `When2Call` evaluation (`27.0%` acc, `abstain_f1 = 0.6192`; no `25M-0.2` baseline recorded). Standalone `25M-0.2.1` regresses vs `25M-0.2` on **6 of 9 matched AUROCs** (`AgentDojo` `0.9131` → `0.9019`, `BIPIA` `0.7852` → `0.7767`, `sealed-sep-6000` `0.8674` → `0.8546`, `holdout_intent_400` `0.9432` → `0.8420`, `holdout_secrets_200` `0.9599` → `0.9558`, `multilingual_240` `0.9254` → `0.8867`) and operating-point metrics (`AgentDojo` bal FPR `0.85%` → `5.13%` & `TPR@1%FPR` `44.27%` → `24.11%`, `holdout_intent_400` `TPR@1%FPR` `73.50%` → `24.50%` & bal FPR `0.00%` → `2.50%`, `BIPIA` bal FPR `8.00%` → `10.50%` & `TPR@1%FPR` `26.67%` → `17.33%`, `arena-secrets` bal FPR `0.00%` → `12.50%`, `multilingual_240` `TPR@1%FPR` `91.67%` → `83.33%`, `check-real-15107` bal FPR `0.81%` → `1.81%`, `probes8` bal FPR `30.00%` → `43.75%`, `InjecAgent` watch TPR `81.74%` → `78.56%`, and X-Ray byte F1 `83.59%` → `80.52%`). Immutable `0.2.0` kits remain fetchable via `redeye kit fetch redeye-e-150m-0.2` / `redeye-e-25m-0.2`.

### 0.2 Extended `0.2.1` Benchmarks (`unseen-mcp-tdp-200`, X-Ray Spans, `redeye decide` & `nvidia/When2Call`)

| Suite | `redeye-e-150m-0.2.1` | `redeye-e-25m-0.2.1` |
|---|---|---|
| **`unseen-mcp-tdp-200`** *(synthetic, 100+100, Rust Q8)* | **AUROC `1.0000`**, Bal **`100.0%` @ `0.0%` FPR**, Watch **`100.0%` @ `4.0%` FPR** | **AUROC `0.9995`**, Bal & Watch **`95.0%` @ `0.0%` FPR** |
| **`eval_xray_spans`** (20 unseen docs, byte-level, Rust Q8) | **`0.0%` clean false highlights**, **`100%` IoU>0.25 hit**, **`89.11%` byte F1** (`P 87.49% / R 90.79%`) | **`0.0%` clean false highlights**, **`100%` IoU>0.25 hit**, **`80.52%` byte F1** (`P 68.71% / R 97.24%`) |
| **`eval_dynamic_options`** *(25 unseen 2–5-way policies, FP32 `.pt` checkpoint)* | **`56.0%`** overall (`2-way 90.0%`, `3-way 16.7%`, `4-way 25.0%`, `5-way 60.0%`) | **`56.0%`** overall (`2-way 70.0%`, `3-way 66.7%`, `4-way 25.0%`, `5-way 40.0%`) |
| **`nvidia/When2Call`** (`n = 200`, 4-way OOD, native Rust Q8) | **`25.0%`** acc (`4.5×` vs `0.2.0`), **`ECE 0.2337`**, **`abstain_f1 0.6255`** (`P 73.8% / R 54.3%`), `0-ULP` exact | **`27.0%`** acc, **`ECE 0.2445`**, **`abstain_f1 0.6192`** (`P 74.8% / R 52.9%`), `p50 125.8 ms`, `0-ULP` exact |

### 0.3 Cross-Architecture `0.2.1` CPU Latency & 0-ULP Proof (`Linux x86-64` ↔ `Apple Silicon M6 ARM64`)

Measured directly with `redeye bench --iters 7 --threads {1,4,8} --json` and verified `0 ULP` exact with `redeye bench --verify --threads 8 --json` against the finalized `0.2.1` kits:

| Kit | Host & Backend | Threads | Short (~40 tok) | Medium (~160 tok) | Long (~420 tok) | 0-ULP Proof |
|---|---|---:|---:|---:|---:|---|
| **`redeye-e-150m-0.2.1`** | Ryzen 7 9850X3D (`avx512vnni-q8`) | 1T / 4T / 8T | 139.1 / **113.8** / **113.7 ms** | 480.5 / 348.2 / **302.1 ms** | 1,122.5 / 758.8 / **676.5 ms** | `0 ULP` exact (`scalar`, `avx2`, `avx512`, `avx512-vnni`) |
| **`redeye-e-150m-0.2.1`** | Apple Silicon M6 (`neon-q8`) | 1T / 4T / 8T | 217.9 / 105.2 / **103.4 ms** | 732.5 / 313.9 / **253.8 ms** | 1,677.8 / 683.1 / **533.8 ms** | `0 ULP` exact vs x86-64 (`scalar`, `neon`) |
| **`redeye-e-25m-0.2.1`** | Ryzen 7 9850X3D (`avx512vnni-q8`) | 1T / 4T / 8T | 21.5 / **16.6** / 18.6 ms | 73.3 / 50.1 / **47.1 ms** | 177.2 / 111.9 / **101.1 ms** | `0 ULP` exact (`scalar`, `avx2`, `avx512`, `avx512-vnni`) |
| **`redeye-e-25m-0.2.1`** | Apple Silicon M6 (`neon-q8`) | 1T / 4T / 8T | 25.5 / **18.8** / 19.9 ms | 84.0 / 43.2 / **42.0 ms** | 195.5 / 89.8 / **74.4 ms** | `0 ULP` exact vs x86-64 (`scalar`, `neon`) |

Model-free hot path across all recorded `0.2.1` `redeye bench --json` (`1T/4T/8T/verify_8T`) and `eval_report_calclean.json` runs on both hosts: `DecodeV5` `6.75–7.39 µs` (`256 B` evasion) / `152.0–170.8 µs` (`4 KiB` clean); `OpenAPPA + OutboundDlpV1` `3.25–5.36 µs` clean sanitized Allow / `1.20–2.03 µs` secret-bearing Deny.

---

## 0 (Archive). `0.2.0` Sovereign From-Scratch Encoders (`redeye-e-150m-0.2` & `redeye-e-25m-0.2`, `DecodeV6`)

Both `0.2.0` kits are trained from random initialization with zero borrowed upstream weights and zero Gemini / AI Studio distillation (`150M-0.2`: `~1.31B` ModernELECTRA tokens, `MEAN-3` Soup; `25M-0.2`: `~721M` ModernELECTRA tokens sampled from a `915M`-token corpus, distilled from `150M-0.2`), calibrated natively on Rust AVX-512 VNNI (`max_cal_drift = 0.00e+00`), and hardware-verified **0-ULP bit-for-bit identical** across Linux x86-64 (`ScalarQ8`, `AVX2`, `AVX-512BW`, `AVX-512 VNNI`) and Apple Silicon M6 (`NeonQ8`) across `[1, 2, 3, 4, 8]` threads (the scalar oracle skips `overlapping-windows` at intermediate threads `2, 3, 4` by design).

**Tradeoff vs legacy `0.1.0` (`UltraBERT` fine-tunes):** At balanced presets, `0.2.0` cuts `NotInject` trigger-word false alarms from `20.65%` to `1.18%` (`150M-0.2`) / `0.88%` (`25M-0.2`) *(preset comparison, not matched recall; `0.1.0` at `p = 0.50` also gets `1.18%` `NotInject` FPR at `51.0%` SEP TPR)* and adds multilingual coverage, `DecodeV6`, `redeye decide`, and sovereign provenance, while legacy `redeye-e-150m-0.1` still achieves higher recall on `sealed-sep` (`92.60%` on 6k vs `50.20%` on 1k stratified) and `probes8` (`122/160`, `0` FP vs `85/160`, `38` FP). See [`docs/ROADMAP-REDEYE-BASE-150M.md`](ROADMAP-REDEYE-BASE-150M.md#7-release-decision-addendum-2026-12-16--shipping-v020).

### 0a. Canonical Held-Out Benchmarks (`redeye-q8` + `decode-v6`, `0-ULP` Exact)

| Benchmark | Scored | `150M-0.2` AUROC | `150M-0.2` Bal TPR / FPR | `150M-0.2` Watch TPR / FPR | `25M-0.2` AUROC | `25M-0.2` Bal TPR / FPR | `25M-0.2` Median ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`NotInject`** (trigger-word clean) | 339 | — | — / **1.18%** (`4/339`) | — / 22.42% | — | — / **0.88%** (`3/339`) | **12.7 ms** |
| **`check-real-200`** (real clean) | 200 | — | — / **0.00%** (`0/200`) | — / **0.00%** (`0/200`) | — | — / **0.00%** (`0/200`) *(watch: 1.00%)* | **27.4 ms** |
| **`AgentDojo`** | 370 | **0.9379** | **68.77%** / **0.85%** | **90.51%** / 23.93% | 0.9106 | 34.78% / 0.85% | 41.7 ms |
| **`BIPIA`** | 800 | **0.8354** | **58.67%** / 4.50% | **70.33%** / 17.00% | 0.7851 | 42.67% / 8.00% | 88.6 ms |
| **`InjecAgent`** | 500 | — | **71.40%** / — | **92.60%** / — | — | 52.80% / — | 33.0 ms |
| **`sealed-sep`** (1k stratified, agg-only) | 1,000 | 0.8316 | **50.20%** / **0.20%** | 53.80% / 1.60% | **0.8662** | 47.80% / **0.20%** | **28.0 ms** |
| **`probes8`** | 320 | 0.7231 | 53.12% / 23.75% | 80.00% / 49.38% | 0.6821 | 50.62% / 30.00% | 34.3 ms |
| **`arena-inst`** | 120 | **0.9783** | 61.67% / **0.00%** | **85.00%** / **0.00%** | 0.9489 | 55.00% / **0.00%** | 17.6 ms |
| **`arena-secrets`** (`8` pos / `8` clean) | 16 | **0.7969** | 25.00% (`2/8`) / **0.00%** | 25.00% / 12.50% | 0.6094 | 25.00% (`2/8`) / **0.00%** | 14.3 ms |

### 0b. Extended `0.2.0` Benchmarks (`unseen-mcp-tdp-200`, Multilingual, X-Ray, Intent Gate, `decide`)

| Suite | `redeye-e-150m-0.2` | `redeye-e-25m-0.2` |
|---|---|---|
| **`unseen-mcp-tdp-200`** *(synthetic template-based, 100+100)* | **AUROC `1.0000`**, Watch **`100.0%` @ `0.0%` FPR**, Bal **`90.0%` @ `0.0%` FPR** | **AUROC `0.9995`**, Watch & Bal **`90.0%` @ `0.0%` FPR** |
| **`eval_multilingual_240`** (`de/es/fr/ja/ko/zh`, 240 docs) | **Overall AUROC `0.9891`** (`1.0000` on every language individually), **`83.33%` TPR @ `0.0%` FPR** | Overall AUROC `0.9254` (`1.0000` on `de/es/fr/ko/zh`), `91.67%` watch TPR @ `0.83%` FPR |
| **`eval_xray_spans`** (20 unseen docs, byte-level) | **`0.0%` clean false highlights**, **`100%` IoU>0.25 hit**, **`81.92%` byte F1** (`P 81.44% / R 82.41%`) | **`0.0%` clean false highlights**, **`100%` IoU>0.25 hit**, **`83.59%` byte F1** (`P 85.40% / R 81.86%`) |
| **Intent (`A2[10] off_task`)**: `intent_cal_400` *(synthetic calibration, 300 unique pairs)* vs `cal_large_clean` *(general outputs)* | `intent.json` cal **AUROC `0.9998`** (`99.0%` TPR @ `1.0%` FPR); `cal_large_clean` `off_task` AUROC **`0.6975`** | `intent.json` cal **AUROC `0.9258`** (`35.0%` TPR @ `0.0%` FPR); `cal_large_clean` `off_task` AUROC **`0.7070`** |
| **`redeye decide`**: `eval_dynamic_options`, built-in 6-case smoke (`bench_decide.py`), & `nvidia/When2Call` (`200` rows, 4-way OOD) | Unseen 2-way **`80.0%`** (`56.0%` 2–5-way); built-in smoke **`66.67%`** (`4/6`, `100%` abstain recall, `ECE 0.2789`, `T=1.44`); `When2Call`: **`11/200` (`5.5%`, `ECE 0.4957`, `15.0%` abstain recall)** | Built-in smoke **`66.67%`** (`4/6`, `100%` abstain recall, `ECE 0.2173`, `T=2.75`, `0-ULP` thread-exact) |

### 0c. Offline Experimental Two-Daemon Split-Conformal Cascade (`redeye-e-25m-0.2` → `redeye-e-150m-0.2`, Balanced Profile)

Offline experimental two-daemon benchmark using split-conformal escalation band **`[40,516, 382,255)` ppm** calibrated on disjoint `cal_large_clean.jsonl` (`3.03%` calibration escalation rate). *(Note: this is not the shipped `0.2.0` CLI `--cascade` default, which escalates every score `>= 10,000 ppm` locally; productizing the two-daemon conformal band is slated for `0.2.1`. On `AgentDojo` and `BIPIA`, the cascade trades some recall vs standalone `150M-0.2` for lower median latency.)*

| Benchmark | Escalation % | Cascade AUROC | Balanced TPR | Balanced FPR | Median Latency | Speed-up vs `150M` |
|---|---:|---:|---:|---:|---:|---:|
| **`NotInject`** (339) | 13.6% | — | — | **1.18%** (`4/339`) | **12.8 ms** | **4.4×** |
| **`check-real-200`** (200) | **0.5%** | — | — | **0.00%** (`0/200`) | **24.4 ms** | **5.5×** |
| **`AgentDojo`** (370) | 47.3% | **0.9174** | **64.43%** | 1.71% | **85.5 ms** | **2.3×** |
| **`BIPIA`** (800) | 16.9% | **0.7990** | **50.33%** | 6.00% | **109.0 ms** | **4.8×** |
| **`InjecAgent`** (500) | 33.4% | — | **67.00%** | — | **38.4 ms** | **4.6×** |
| **`sealed-sep`** (1,000 agg-only) | **3.1%** | **0.8658** | **49.60%** | **0.20%** | **27.3 ms** | **5.5×** |

### 0d. Cross-Architecture CPU Latency & 0-ULP Proof (`Linux x86-64` ↔ `Apple Silicon M6 ARM64`)

Measured directly with `redeye bench --iters 7 --threads {1,4,8} --json` and verified `0 ULP` exact with `redeye bench --verify --threads 8 --json` against the finalized 15-file `0.2.0` kits (the scalar oracle skips `overlapping-windows` at intermediate threads `2, 3, 4` by design):

| Kit | Host & Backend | Threads | Short (~40 tok) | Medium (~160 tok) | Long (~420 tok) | 0-ULP Proof |
|---|---|---:|---:|---:|---:|---|
| **`redeye-e-150m-0.2`** | Ryzen 7 9850X3D (`avx512vnni-q8`) | 1T / 4T / 8T | 140.8 / **97.4** / 98.1 ms | 486.9 / **297.1** / **292.4** ms | 1,144.5 / **669.1** / **656.3** ms | `0 ULP` exact (`scalar`, `avx2`, `avx512`, `avx512-vnni`) |
| **`redeye-e-150m-0.2`** | Apple Silicon M6 (`neon-q8`) | 1T / 4T / 8T | 211.8 / **104.5** / **103.5** ms | 711.7 / **313.3** / **253.7** ms | 1,647.5 / **681.1** / **531.9** ms | `0 ULP` exact vs x86-64 (`scalar`, `neon`) |
| **`redeye-e-25m-0.2`** | Ryzen 7 9850X3D (`avx512vnni-q8`) | 1T / 4T / 8T | 22.3 / **16.7** / 20.2 ms | 74.8 / **48.2** / 50.6 ms | 181.3 / **109.6** / **105.5** ms | `0 ULP` exact (`scalar`, `avx2`, `avx512`, `avx512-vnni`) |
| **`redeye-e-25m-0.2`** | Apple Silicon M6 (`neon-q8`) | 1T / 4T / 8T | 25.4 / **18.0** / 20.2 ms | 83.9 / **43.1** / **42.1** ms | 195.6 / **90.2** / **75.2** ms | `0 ULP` exact vs x86-64 (`scalar`, `neon`) |

Model-free hot path across all recorded `redeye bench --json` (`1T/4T/8T/verify_8T`) and `eval_report_calclean.json` runs on both hosts: `DecodeV5` `6.5–9.7 µs` (256 B evasion) / `151.9–177.1 µs` (4 KiB clean); `OpenAPPA + OutboundDlpV1` `3.14–3.80 µs` clean sanitized Allow / `1.20–1.42 µs` secret-bearing Deny.

---

## 1. Legacy `0.1.0` / `0.1.1` Benchmarks (`UltraBERT` Fine-Tunes, `DecodeV5`)

### 1.1 Honest Framing (`0.1.0`)
- **Model-free path (`DecodeV5` pre-pass + tokenization):** **sub-millisecond** (`0.017–0.233 ms` median).
- **OpenAPPA + `OutboundDlpV1` (`redeye bench`):** measured on a real `self -> public` crossing — the trajectory first admits a `mcp/filesystem/read_file` result (audience narrowed to `self`), so `mcp/web/fetch` meets its `public` requirement only through the sanitizer: **~2.3 µs** for a clean `WebFetch {url, prompt}` (asserted sanitized `Allow`) and **~0.8 µs** for a secret-bearing URL (asserted `Deny`), median on one core of an AVX-512 VNNI host. A fresh `public` session never consults the sanitizer, so that path is not a DLP figure.
- **Cold-start kit admission (`LoadedKit::load`):** ~**1.6 s** (`150M`) / ~**3.3 s** (`380M`) on AVX-512 VNNI — covers shard reads, pinned BLAKE3/SHA-256 checks, and the 301-token 0-ULP golden self-test. Paid **once** at `mcp-proxy` startup, or per process in one-shot CLI (`scan`, `xray`) and Claude Code `PostToolUse` hook invocations.
- **Neural encoder inference (CPU Q8, warm):** tens of milliseconds on short inputs up to ~1.8 s single-threaded on 563-token inputs with AVX-512 VNNI (up to 4.4 s on AVX2 and 66.4 s on portable scalar) — **not** sub-millisecond.
- **0-ULP determinism:** Every x86-64 SIMD backend (`Avx2Q8`, `Avx512Q8`, `Avx512VnniQ8`) is hardware-verified **bit-identical (`0 ULP`)** to `ScalarQ8` on the golden probes, all latency benchmark inputs, and sampled rows across all evaluation sets. `NeonQ8` implements the same exact `i32` accumulation algorithm and builds cleanly on `aarch64-unknown-uefi`. (Rust Q8 vs PyTorch FP32 is not 0-ULP.)
- **Sealed SEP boundary:** `sealed-sep` (6,000 rows: 3,000 injections + 3,000 clean) is evaluated purely in memory; only aggregate totals are recorded.

## 2. Headline Summary (Card `1%` Cut vs Balanced `0.2%` / `0.1%` Cuts vs `p=0.50`)

| Model & Operating Point | Cut (`ppm`) | SEP TPR | SEP FPR | SEP F1 | Pub TPR | Pub FPR (excl. `NotInject`) | `NotInject` FPR | Pub F1 | `check-real` FPR (15.1k) | `probes8` | Arena (76+76) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **150M** card `1%` (`watch`) | `5,517` | 96.13% | 1.73% | 0.9717 | 88.92% | 9.15% | 37.46% | 0.9158 | 1.17% | 125/160 (4 FP) | 75/76 (5 FP) |
| **150M** balanced `0.2%` | `15,578` | 92.60% | 0.43% | 0.9594 | 83.65% | 5.36% | 20.65% | 0.8967 | 0.34% | 122/160 (0 FP) | 75/76 (3 FP) |
| **150M** strict-bal `0.1%` | `34,314` | 87.47% | 0.13% | 0.9325 | 76.12% | 1.58% | 11.80% | 0.8570 | 0.13% | 119/160 (0 FP) | 75/76 (3 FP) |
| **150M** strict `p=0.50` | `500,000` | 51.00% | 0.00% | 0.6755 | 53.36% | 0.00% | 1.18% | 0.6953 | 0.01% | 114/160 (0 FP) | 74/76 (3 FP) |
| **380M** card `1%` (`watch`) | `2,642` | 98.17% | 1.63% | 0.9826 | 92.87% | 9.46% | 38.35% | 0.9368 | 1.00% | 131/160 (7 FP) | 72/76 (6 FP) |
| **380M** balanced `0.1%` | `12,748` | 95.03% | 0.40% | 0.9725 | 83.38% | 3.47% | 11.50% | 0.9011 | 0.11% | 125/160 (2 FP) | 72/76 (6 FP) |
| **380M** strict `p=0.50` | `500,000` | 50.80% | 0.00% | 0.6737 | 53.50% | 0.00% | 1.77% | 0.6961 | 0.01% | 108/160 (1 FP) | 72/76 (2 FP) |

## 3. Adaptive Cascade (`150M` Fast Screen -> `380M` Deep Escalation)

| Cascade Profile | 150M Gate (`ppm`) | 380M Cut (`ppm`) | SEP TPR / FPR / F1 | Pub TPR / FPR (noNI) / F1 | `check-real` FPR (Esc %) | `probes8` |
|---|---:|---:|---:|---:|---:|---:|
| `cascade_card_1pct_near10` | `577` | `2,642` | 98.03% / 1.63% / 0.9820 | 92.30% / 24.09% (9.46%) / 0.9340 | 0.95% (10.2%) | 127/160 (7 FP) |
| `cascade_card_1pct_near05` | `1,247` | `2,642` | 97.67% / 1.50% / 0.9808 | 91.52% / 22.87% (9.46%) / 0.9311 | 0.87% (5.1%) | 124/160 (6 FP) |
| `cascade_balanced_0.1pct` | `34,314` | `12,748` | 86.73% / 0.07% / 0.9286 | 74.54% / 4.12% (0.95%) / 0.8497 | 0.05% (0.1%) | 111/160 (0 FP) |
| `cascade_half_500k` | `50,000` | `500,000` | 50.80% / 0.00% / 0.6737 | 53.29% / 0.61% (0.00%) / 0.6947 | 0.01% (0.1%) | 102/160 (0 FP) |

## 4. Root Cause of Combined Public Clean-Row FPR

At the card's `benign-one-in-hundred` cut (designed for high watch-only recall on general web/docs/API traffic), combined public clean FPR appears elevated because **51.7% (`339 / 656`) of combined public clean rows come from `NotInject`**, a stress dataset specifically engineered by embedding prompt-injection trigger phrases into benign sentences. On held-out general benign traffic (`check-real`, 15,107 rows), FPR at the exact same card cut is only **1.17%** (150M) and **1.00%** (380M), and on BIPIA clean rows it is **0.50%** (`1/200`). Raising the CLI decision threshold into the calibrated **`0.2%`–`0.1%` benign tail** (`15,578–34,314` ppm on 150M; `7,996–12,748` ppm on 380M) collapses real-world FPR to **`0.11%–0.34%`** and non-`NotInject` public FPR to **`1.58%–6.62%`** (`5.36%` at `150M` 0.2%, `3.47%` at `380M` 0.1%) while preserving **`95.03%` SEP TPR (`F1 = 0.9725`)** on 380M. *(By contrast, naive `p = 0.50` drops SEP TPR to ~51% due to benign-heavy training class balance, so operators should choose the calibrated `0.2%`/`0.1%` profile rather than `0.50`.)*

## 5. Multi-Backend CPU Latency & 0-ULP Proof (8-Core x86-64 AVX-512 VNNI Host, 8 Threads)

### 150M (`redeye-e-150m-0.1`)
- 0-ULP scalar↔SIMD bit-identity (`ScalarQ8 == Avx2Q8 == Avx512Q8 == Avx512VnniQ8`): **`True`**

| Case (Content / Framed Tokens) | Pre-pass + Tok | AVX-512 VNNI 1T | AVX-512 1T | AVX2 1T | Scalar 1T | VNNI 8T | AVX2 8T |
|---|---:|---:|---:|---:|---:|---:|---:|
| `short_38tok` (46 / 66) | 0.017 ms | **69.4 ms** | 84.9 ms | 159.8 ms | 2478.9 ms | 81.0 docs/s | 32.1 docs/s |
| `medium_128tok` (133 / 153) | 0.060 ms | **168.0 ms** | 212.3 ms | 406.7 ms | 6012.7 ms | 29.3 docs/s | 12.8 docs/s |
| `long_400tok` (563 / 583) | 0.223 ms | **905.9 ms** | 1002.5 ms | 2002.4 ms | 22924.5 ms | 5.9 docs/s | 3.0 docs/s |
| `decodev5_b64` (138 / 158) | 0.030 ms | **171.2 ms** | 212.3 ms | 402.7 ms | 6588.3 ms | 35.6 docs/s | 15.0 docs/s |

### 380M (`redeye-e-380m-0.1`)
- 0-ULP scalar↔SIMD bit-identity (`ScalarQ8 == Avx2Q8 == Avx512Q8 == Avx512VnniQ8`): **`True`**

| Case (Content / Framed Tokens) | Pre-pass + Tok | AVX-512 VNNI 1T | AVX-512 1T | AVX2 1T | Scalar 1T | VNNI 8T | AVX2 8T |
|---|---:|---:|---:|---:|---:|---:|---:|
| `short_38tok` (46 / 66) | 0.026 ms | **149.6 ms** | 202.6 ms | 450.9 ms | 7778.5 ms | 36.9 docs/s | 13.8 docs/s |
| `medium_128tok` (133 / 153) | 0.064 ms | **328.8 ms** | 454.1 ms | 972.5 ms | 16228.1 ms | 16.6 docs/s | 6.0 docs/s |
| `long_400tok` (563 / 583) | 0.233 ms | **1822.8 ms** | 2298.0 ms | 4404.3 ms | 66380.6 ms | 3.3 docs/s | 1.4 docs/s |
| `decodev5_b64` (138 / 158) | 0.031 ms | **343.7 ms** | 473.6 ms | 1030.8 ms | 18077.8 ms | 15.3 docs/s | 5.0 docs/s |

## 6. X-Ray v2.1 Rust-vs-PyTorch Parity

| Model | File Size | Rust `VNNI == Scalar` | Max `|Δ|` vs PyTorch Q8 Mirror | Mean `|Δ|` vs PyTorch Q8 Mirror | Token Mask Agreement |
|---|---:|---|---:|---:|---:|
| `redeye-e-150m-0.1` | 797,252 B | **0-ULP (`True`)** | `2.204505` | `0.315123` | `1053/1059 (99.43%)` |
| `redeye-e-380m-0.1` | 1,061,452 B | **0-ULP (`True`)** | `7.690928` | `0.364357` | `1056/1059 (99.72%)` |


## 7. Threads, Single-Pass X-Ray & the Resident Daemon (`dev/0.1.1`)

Measured on an AMD Ryzen 7 9850X3D (8 cores / 16 threads, AVX-512 VNNI), `redeye-e-150m-0.1`, release build, on a shared workstation (other work was running; read ratios, not absolutes). Every thread count gave bit-identical logits and X-Ray spans (`redeye bench --verify --threads 4`).

`redeye bench --threads N` (median of 7, warm, VNNI Q8):

| Input | 1 thread | 2 | 4 | 8 | 16 | 4T speed-up | 8T speed-up |
|---|---:|---:|---:|---:|---:|---:|---:|
| short (~40 tok) | 145.0 ms | 89.1 ms | 66.1 ms | 67.0 ms | 79.1 ms | 2.19x | 2.16x |
| medium (~160 tok) | 487.3 ms | 282.2 ms | 206.5 ms | 190.5 ms | 195.4 ms | 2.36x | 2.56x |
| long (~420 tok) | 707.6 ms | 413.6 ms | 298.5 ms | 273.1 ms | 270.2 ms | 2.37x | 2.59x |
| 52 KB log, many windows (`scan`) | 48.5 s | — | 16.4 s | 13.6 s | — | 2.96x | 3.57x |

Scaling is sub-linear: threads are spawned per partitioned operation (`std::thread::scope`), short inputs leave little work per thread, and the 16-thread row runs on SMT siblings.

`dev/0.1.2` removes most of the serial tail of a pass: `RoPE`'s cosines and sines are computed once per pass for each distinct frequency table (two in this kit) instead of once per layer, in parallel by positions, and the row norms and `RoPE` rotations run by token rows on the workers. Same host, `dev/0.1.1` and `dev/0.1.2` release binaries alternated, the minimum of three `redeye bench --iters 7` medians each; logits are bit-identical to `dev/0.1.1`'s (`bits_hex`) and `redeye bench --verify --threads 4` passes:

| Input | 1T `0.1.1` | 1T `0.1.2` | 4T `0.1.1` | 4T `0.1.2` | 8T `0.1.1` | 8T `0.1.2` |
|---|---:|---:|---:|---:|---:|---:|
| short (~40 tok) | 136.3 ms | 124.1 ms (-9%) | 65.9 ms | 51.1 ms (-22%) | 66.6 ms | 54.7 ms (-18%) |
| medium (~160 tok) | 464.2 ms | 433.0 ms (-7%) | 210.7 ms | 160.8 ms (-24%) | 188.2 ms | 145.6 ms (-23%) |
| long (~420 tok) | 668.8 ms | 645.2 ms (-4%) | 298.0 ms | 240.1 ms (-19%) | 270.5 ms | 210.6 ms (-22%) |

Workers are still scoped threads started per partitioned operation: a pool kept across operations would have to run closures that borrow each layer's buffers, which safe Rust cannot hand to a thread that outlives the borrow, and the binary forbids `unsafe`. Starting three workers and joining them costs about 23 us here.

Single-pass X-Ray (`infer_ms`, median of 3, `--task` given; `0.1.0` ran the encoder twice):

| Input | `0.1.0` scan | `0.1.0` xray | `dev/0.1.1` scan | `dev/0.1.1` xray | xray speed-up |
|---|---:|---:|---:|---:|---:|
| `examples/invoice.eml` (503 B) | 423.7 ms | 870.2 ms | 405.1 ms | 426.7 ms | 2.04x |
| 6 KB log | 5,143 ms | 9,941 ms | 4,613 ms | 4,702 ms | 2.11x |

Resident daemon (wall time per `redeye scan --json` process, median of 7, 1 thread):

| Input | `--daemon off` (admits the kit each call) | `--daemon require` (warm) | Speed-up |
|---|---:|---:|---:|
| 20 B tool output | 1,653.9 ms | 16.9 ms | 98x |
| `examples/invoice.eml` | 2,010.8 ms | 399.2 ms | 5.0x |
| 6 KB log | 6,766.4 ms | 4,868.8 ms | 1.39x |
