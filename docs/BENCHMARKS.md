# Redeye `0.1.0` Benchmarks & Evaluation Report (Native Rust Q8 + `DecodeV5`)

Every number below was measured directly on the deterministic Rust Q8 runtime (`q8-i32-sequential-v1`) under `Prepass::DecodeV5` (`prepass = 3`) and digest domain `REDEYE-CONTENT-V1`.

## 1. Honest Framing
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
