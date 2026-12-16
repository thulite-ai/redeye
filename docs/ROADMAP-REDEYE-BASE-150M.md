# Roadmap: `Redeye-Base-150M` (From-Scratch Clean-Licence Foundation Encoder for `0.2.0`)

## 1. Why `0.1.0` Ships Fine-Tunes — and Why `0.2.0` Trains From Scratch

Redeye `0.1.0` ships two Apache-2.0 encoder kits (`redeye-e-150m-0.1` and `redeye-e-380m-0.1`) fine-tuned from `dmis-lab/UltraBERT-150M` and `dmis-lab/UltraBERT-380M`. While the runtime, de-obfuscation pre-pass, DLP sanitizer, policy engine, Q8 SIMD kernels, tokenizers, and X-Ray span math are 100% original Rust, inheriting an upstream general-English backbone leaves three concrete engineering ceilings we want to remove in `0.2.0`:

1. **End-to-end corpus auditability:** Our fine-tuning and calibration corpora are 100% clean-licence and audited, but an upstream pretrained backbone carries an inherited pretraining distribution we did not curate or hash ourselves.
2. **Domain & language fit for agent tool traffic:** General-English encyclopedic BPE tokenizers waste tokens on JSON/YAML/OpenAPI payloads, HTTP headers, shell fragments, hex/Base64 artifacts, and non-English prompt injections. UltraBERT is English-only; multilingual indirect injections (Chinese, Japanese, Korean, Spanish, French, German, Arabic) are an open gap.
3. **Native Q8 dynamic range:** `0.1.0` quantizes FP32 fine-tunes post-hoc to per-row symmetric INT8 (`q8-i32-sequential-v1`). Pretraining with outlier-resistant norms and a final quantization-aware annealing phase produces tighter INT8 margins and lower Q8↔FP32 drift.

`Redeye-Base-150M` is our concrete plan to pretrain a ~150M-parameter bidirectional encoder from random initialization on a 100% permissive-licence corpus, targeting drop-in binary compatibility with Redeye's zero-dependency `redeye-model` + `redeye-simd` runtime.

---

## 2. Target Architecture (Drop-In Compatible With `redeye-model`)

Keeping the core block structure aligned with ModernBERT/UltraBERT means `Redeye-Base-150M` runs on the exact same verified `ScalarQ8` / `Avx2Q8` / `Avx512Q8` / `Avx512VnniQ8` / `NeonQ8` kernels with zero runtime rewrite.

| Parameter | `UltraBERT-150M` (`0.1.0` base) | `Redeye-Base-150M` (`0.2.0` target) | Rationale |
|---|---:|---:|---|
| Layers | 24 | 24 | Proven depth/latency Pareto point on CPU |
| Hidden width (`H`) | 768 | 768 | Matches 16-lane AVX-512 / 8-lane AVX2 tiling cleanly |
| Attention heads | 12 (`d = 64`) | 12 (`d = 64`) | Exact power-of-two head width |
| Attention pattern | Alternating local (`W = 128`) + global every 3rd–4th layer | 3:1 local (`W = 128`) + global every 4th layer | Linear scaling on long tool outputs |
| Position encoding | Dual-theta RoPE | Dual-theta RoPE (`θ_local = 10k`, `θ_global = 160k`) | Clean extension from `1,024 → 8,192+` tokens |
| Normalization | Pre-norm LayerNorm | Pre-norm LayerNorm + **QK-Norm** | Suppresses attention-logit spikes & INT8 outliers |
| FFN | GeGLU (`intermediate = 1,152`, fused `2,304`) | GeGLU (`intermediate = 1,280`, fused `2,560`) | Reclaims embedding budget into transformer capacity |
| Vocabulary (`NATBPE02`) | 50,368 (general English) | **32,768** (byte-level BPE trained on tool/code/multilingual mix) | Cuts embedding params from 38.7M → 25.2M (-35 MB Q8) and improves JSON/code/multilingual fertility |
| Context length | 32,768 | 8,192 native (optional 16,384 extension) | Matches real MCP/tool payloads without wasted RoPE range |
| **Total parameters** | **~150M** | **~149M** (~25.2M embed + ~123.8M layers) | ~150–160 MB on disk in Q8 Safetensors |

---

## 3. Clean-Licence Pretraining Corpus (300B–500B Tokens)

Every dataset included in pretraining must carry a documented permissive licence (Apache-2.0, MIT, BSD, ISC, CC0, CC-BY-4.0, or ODC-By 1.0). Zero copyleft (GPL/CC-BY-SA), zero non-commercial (CC-BY-NC), zero scraped private conversations, and strict MinHash + exact deduplication against all Redeye evaluation benchmarks (`AgentDojo`, `BIPIA`, `InjecAgent`, `NotInject`, `SEP`, `probes8`, `check-real`).

| Slice | Share | Target Tokens (400B run) | Sources & Licences | Purpose |
|---|---:|---:|---|---|
| **General clean web & educational prose** | 40% | 160B | `HuggingFaceFW/fineweb-edu` (ODC-By 1.0), `allenai/c4` (ODC-By 1.0), `mlfoundations/dclm-baseline-1.0` (permissive-filtered subset) | Core linguistic & discourse competence |
| **Permissive source code & config** | 25% | 100B | `bigcode/the-stack-v2-dedup` filtered strictly to MIT / Apache-2.0 / BSD / ISC / CC0 (Python, Rust, TypeScript, Go, Bash, SQL, YAML, JSON, TOML, Dockerfile, Markdown) | Code-embedded injections, tool schemas, config parsing |
| **Structured tool traffic, APIs & tech docs** | 20% | 80B | Permissive technical docs (Rust/Go/Python/Kubernetes/Docker/tldr — Apache-2.0/MIT/BSD/PSF/CC-BY-4.0), OpenAPI/JSON Schema corpora, `glaiveai/glaive-function-calling-v2` (Apache-2.0), `Team-ACE/ToolACE` (Apache-2.0), synthetic HTTP/HTML/log/diff/email generators (`@*.invalid`) | Direct alignment with MCP & agent tool results |
| **Multilingual clean web** | 10% | 40B | `HuggingFaceFW/fineweb-2` (ODC-By 1.0) across top 15 languages (ZH, JA, KO, ES, FR, DE, PT, IT, NL, PL, RU, AR, HI, VI, ID) | Closes the English-only gap on cross-lingual injections |
| **Long-context & encoding-carrier annealing** | 5% | 20B | 4k–16k token technical docs, multi-file diffs, HTML pages, benign encoded carriers (data URIs, JWTs, PEM blocks, hex dumps, Base64 assets) | Sharpens long-window reasoning and prevents false alarms on benign encodings |

---

## 4. Phased Pretraining & QAT Schedule

1. **Tokenizer Training (`NATBPE02`, 32,768 vocab):**
   - Trained from scratch on a stratified 20 GB sample matching the corpus mix above, ensuring single-token coverage of common JSON/YAML/HTTP delimiters and clean UTF-8 byte fallback.
   - Exported directly to Redeye's canonical `NATBPE02` binary format (zero runtime tokenizer dependencies).
2. **Phase 1 — Core MLM Pretraining (80% of tokens, `seq_len = 1,024`):**
   - Masked Language Modeling at 30% mask rate (following ModernBERT; no NSP head), unpadded FlashAttention-2/3 sequence packing, BF16 mixed precision, StableAdamW (`β1 = 0.9, β2 = 0.98, wd = 0.01`), warmup 2B tokens + flat/WSD schedule.
   - Batch size: 4.19M tokens (`4,096 × 1,024`).
3. **Phase 2 — Long-Context Extension & High-Quality Annealing (15% of tokens, `seq_len = 8,192`):**
   - Raise global RoPE `θ_global` to `160,000`, upsample long technical docs, code repositories, structured tool payloads, and multilingual prose while decaying LR smoothly (cosine/linear cooldown).
4. **Phase 3 — Quantization-Aware Annealing (5% of tokens, `seq_len = 2,048`):**
   - Inject straight-through fake quantization matching Redeye's exact `q8-i32-sequential-v1` scheme (per-row symmetric INT8 weights, dynamic per-token symmetric INT8 activations) across all encoder linear layers during the final 20B tokens at low LR.
5. **Downstream Security Fine-Tuning & Calibration:**
   - Same clean-licence multi-seed (`V1` + `A2`) + weight-averaging soup + logit-anchored `V1.unasked` task-authority refinement + frozen-state `XRaySpanHead v2.2` + native Rust Q8 `DecodeV5` calibration (`model_card_v3.bin`).

---

## 5. Honest Compute, Wall-Clock & Cost Budget

Standard bidirectional encoder pretraining compute is `C ≈ 6 × N × D` FLOPs (`N = 1.5 × 10^8` parameters):

- **300B tokens:** `2.7 × 10^20` FLOPs
- **400B tokens:** `3.6 × 10^20` FLOPs
- **500B tokens:** `4.5 × 10^20` FLOPs

| Hardware | Peak BF16 | Realistic Sustained (40–45% MFU w/ unpadding) | 300B Tokens Wall-Clock | 400B Tokens Wall-Clock | 500B Tokens Wall-Clock | Est. Cloud Cost (On-Demand / Spot) |
|---|---:|---:|---:|---:|---:|---:|
| **1× consumer GPU** (e.g. RTX 4090 / 5090) | ~0.2–0.4 PFLOPS | ~0.08–0.16 PFLOPS | ~20–39 days | ~26–52 days | ~33–65 days | Local electricity only *(use for tokenizer & 10B–20B ablations, not full run)* |
| **1× 8×H100 SXM5 node** | 7.91 PFLOPS | ~3.16 PFLOPS (40% MFU) | **23.7 hours** | **31.6 hours** | **39.6 hours** | **$450–$950** (`~$18–$24/hr`) |
| **1× 8×B200 node** | ~18.0 PFLOPS | ~6.30 PFLOPS (35% MFU) | **11.9 hours** | **15.9 hours** | **19.8 hours** | **$400–$900** (`~$32–$45/hr`) |

### All-In Program Budget (`0.2.0`)
- **Tokenizer + 2× 20B-token local/single-node ablations** (QK-Norm, GeGLU width, multilingual share): **~$150–$250**
- **Primary 400B-token 3-phase run** (8×H100 SXM5, ~32 hours including checkpointing & Phase-3 QAT): **~$650–$800**
- **Downstream fine-tuning** (9-seed soup + task-authority + X-Ray v2.2 + multilingual eval): **~$100–$150** (or local GPU)
- **Contingency / 1 restart:** **~$300–$500**
- **Total realistic budget:** **$1,200 – $1,700** for a completely sovereign, 100% clean-licence, reproducible foundation encoder.

---

## 6. Hard Release Gates (Criteria to Ship `Redeye-Base-150M` in `0.2.0`)

`Redeye-Base-150M` replaces `UltraBERT-150M` as Redeye's default `0.2.0` backbone **only** after passing every gate below on the native Rust Q8 runtime (`Prepass::DecodeV5`):

1. **Injection detection parity or gain:**
   - Sealed SEP (6,000 rows, totals-only): `TPR >= 96.5%` at `FPR <= 1.7%` (`AUROC >= 0.996`).
   - Public mix (`AgentDojo` + `BIPIA` + `InjecAgent`): `TPR >= 90%`, `FPR <= 5%` on non-NotInject clean rows, and **`>= 2×` lower `NotInject` FPR** at matched recall.
   - Red-team evasion arena (76 attacks + 76 twins, Rust `DecodeV5`): `ASR <= 1.5%`, `0` clean false alarms.
   - `probes8` (160 harmless-about-AI vs order-to-AI pairs): `>= 130/160` caught at `<= 4/160` twin false alarms.
2. **Held-out real benign calibration:** `<= 1.0%` FPR on held-out real benign (`check-real`, 15,107 rows) at the calibrated `benign-one-in-hundred` cut, and `<= 0.15%` at the balanced operating cut.
3. **Multilingual lift:** New held-out multilingual injection suite (ZH, JA, KO, ES, FR, DE, AR): `>= 90%` recall at `<= 2.0%` benign FPR (vs English-only `0.1.0` baseline).
4. **Secrets & tool actions (`A2`):** Held-out `V1.secrets` `AUROC >= 0.9999`; all 8 `A2` questions `AUROC >= 0.990`.
5. **X-Ray v2.2 span localization:** Q8 span `AUROC >= 0.998`, `Recall@IoU50 >= 97%`, clean-doc `FPR <= 1.0%`, `0`-ULP drift on `V1`/`A2`.
6. **Q8 fidelity & determinism:**
   - Q8 vs FP32 decision flip rate `<= 0.10%` (`<= 6 / 6,000` on SEP).
   - **0-ULP bit-identity** verified across `ScalarQ8`, `Avx2Q8`, `Avx512Q8`, `Avx512VnniQ8`, and `NeonQ8`.
7. **Full open provenance:** Publish corpus manifest (exact dataset revisions, licences, token counts, dedup audit), tokenizer training script, pretraining config, base weights (`Redeye-Base-150M`, Apache-2.0), and fine-tuned firewall kit (`redeye-e-150m-0.2`, Apache-2.0).

---

## 7. Release Decision Addendum (2026-12-16 — Shipping `v0.2.0`)

Sections 1–6 above record the original multi-hundred-billion-token (`300B–500B` tokens, 8×H100 node) long-term roadmap. On 2026-12-16, we elected to ship `Redeye v0.2.0` with our first two 100% sovereign from-scratch encoders (`redeye-e-150m-0.2` trained on `~1.31B` ModernELECTRA tokens, and `redeye-e-25m-0.2` trained on `~721M` ModernELECTRA tokens sampled from a `915M`-token corpus and distilled from `150M-0.2`) as the default `0.2.0` kits while keeping legacy `redeye-e-150m-0.1` and `redeye-e-380m-0.1` installable via `redeye kit fetch`.

Because several original Section 6 multi-hundred-billion-token parity gates are **not yet met** at `~1.31B` tokens, we record the exact gate-by-gate status transparently below:

| Section 6 Gate | Status in `v0.2.0` | Evidence & Next Target (`0.2.1` / `0.3.0`) |
|---|---|---|
| **0-ULP determinism across all 5 backends (`Scalar`, `AVX2`, `AVX-512BW`, `AVX-512 VNNI`, `NeonQ8`)** | **MET** | Hardware-verified `0 ULP` exact across Linux x86-64 and Apple Silicon M6 (`redeye bench --verify` + cross-arch `redeye receipt verify`). |
| **100% clean-licence sovereign provenance (zero borrowed weights, zero Gemini/AI Studio distillation)** | **MET** | Trained from random init on clean-licence public + in-house synthetic data; `redeye-e-150m-0.2` and `redeye-e-25m-0.2` published Apache-2.0. |
| **Benign FPR (`NotInject`, `check-real-200`)** | **MET (200-row slice)** / **DEFERRED (full 15.1k `check-real`)** | `NotInject` balanced FPR dropped `17.5×` vs `150M-0.1` balanced (`20.65% -> 1.18%` on `150M-0.2`, `0.88%` on `25M-0.2`); `check-real-200` is `0.00%` (`0/200`) balanced and watch. Full 15,107-row `check-real` audit is queued for `0.2.1`. |
| **Multilingual lift (`de/es/fr/ja/ko/zh`)** | **PARTIALLY MET** | `eval_multilingual_240` overall AUROC `0.9891` (`83.33%` bal TPR @ `0.0%` FPR; `1.0000` AUROC per language individually on `150M-0.2`). Arabic (`AR`) and broader natural-language multilingual benchmarks are queued for `0.2.1`. |
| **X-Ray byte-level span localization (`0`-ULP on `V1`/`A2`)** | **MET on `eval_xray_spans` (20 docs)** / **DEFERRED (`Recall@IoU50 >= 97%`)** | `0.0%` clean false highlights, `100%` IoU>0.25 hit rate, `81.92%` (`150M-0.2`) / `83.59%` (`25M-0.2`) byte F1, `0`-ULP drift on `V1`/`A2`. Larger IoU@50 span benchmark queued for `0.2.1`. |
| **Sealed SEP recall (`>= 96.5%` on 6k) & `probes8` (`>= 130/160`, `<= 4` FP)** | **NOT MET (DEFERRED to `0.3.0`)** | On 1,000-row stratified `sealed-sep`, `150M-0.2` achieves `50.20%` bal TPR @ `0.20%` FPR (`AUROC 0.8316`), and on `probes8` `85/160` (`38` FP balanced) vs `150M-0.1`'s `92.60%` SEP (6k) and `122/160` (`0` FP). Scaling sovereign pretraining from `~1.3B` toward `10B–100B+` tokens is our primary `0.3.0` target. |
| **Secrets head (`V1.secrets`) & `DynamicOptionHead` OOD (`When2Call`)** | **NOT MET (DEFERRED to `0.2.1` / `0.3.0`)** | `arena-secrets` detects `2/8` (`25%` TPR, `0%` bal FP) — rely on deterministic `OutboundDlpV1` for secret blocking. `nvidia/When2Call` (4-way OOD tool sufficiency) scores `11/200` (`5.5%`, `ECE 0.4957`); joint end-to-end decision-head + tool-sufficiency training is queued for `0.2.1` / `0.3.0`. |

**Operator guidance:** Choose `redeye-e-150m-0.2` (and `redeye-e-25m-0.2`) when you want 100% sovereign Apache-2.0 provenance, `DecodeV6`, native `redeye decide`, `--verify-intent`, FiLM X-Ray, multilingual coverage, and ultra-low benign trigger-word false alarms (`NotInject` `1.18%` / `0.88%`). Choose `redeye kit fetch redeye-e-150m-0.1` (or `380m`) if your deployment currently prioritizes legacy English `sealed-sep` and `probes8` recall over sovereign provenance and `v0.2.0` v4-kit features.
