# Redeye `decide` Public Evaluation Harness

Reproducible benchmark suite for `redeye decide` (local, zero-egress, 0-ULP deterministic single-pass classification, tool-routing, rubric scoring, and calibrated abstention).

## Quick Start

```bash
# Built-in offline When2Call / policy / rubric smoke check + 0-ULP thread invariance
python3 eval/bench_decide.py --kit /path/to/redeye-e-150m-0.4

# Shared-state 4-question speedup & 0-ULP non-interference benchmark (state_sees_no_questions)
python3 eval/bench_decide.py --kit /path/to/redeye-e-150m-0.4 --multi-question-bench --daemon auto --threads 8

# Public HuggingFace `nvidia/When2Call` tool-routing & abstention slice
python3 eval/bench_decide.py --kit /path/to/redeye-e-150m-0.4 --hf-when2call --limit 200 --abstain-below 0.70 --min-margin 0.20

# Local 2-tier two-daemon cascade (Tiny-25M -> Base-150M on abstention)
python3 eval/bench_decide.py --kit /path/to/redeye-e-25m-0.4 --deep-kit /path/to/redeye-e-150m-0.4 \
  --socket /path/to/fast/v1.sock --deep-socket /path/to/deep/v1.sock \
  --hf-when2call --limit 200 --abstain-below 0.85 --min-margin 0.25
```

## Standardized JSONL Schema (`--suite`)

Each line of a custom `--suite` JSONL file (e.g., converted `When2Call`, `RewardBench 2`, or `BRIGHT` routing slices) has:

```json
{"id":"case_01","type":"choice","task":"Optional task","text":"Shared input content","question":"Question text","options":["opt0","opt1"],"target_index":1,"should_abstain":false}
```

Supported `type` values: `yes_no`, `choice` (`2..=64` options), `rubric` (optional `"scores": [...]`).

## Local vs. Cloud Reference Positioning

| Dimension | `redeye decide` (`25M-0.4` -> `150M-0.4`) | Cloud Decisions API (reference) |
|---|---|---|
| Deployment | 100% local CPU (`x86 AVX2/AVX-512 VNNI`, `ARM64 NEON/SDOT`), zero crates | Hosted cloud API |
| Network egress | **0 bytes** (air-gapped / sovereign safe) | Full prompt/document egress |
| Determinism | **0-ULP bit-exact** across CPU archs, thread counts, and shared-state batches | Floating-point non-deterministic |
| Variable cost | **$0.00 / 1M tokens** | ~$0.10 / 1M input tokens |
| Measured warm CPU latency (`8T`) | **~15–21 ms/q** (`25M-0.4` 4-q batch) / **~92–128 ms/q** (`150M-0.4` 4-q batch) | ~120–170 ms cloud RTT |
| Cascade option | Native `--abstain-below` / `--min-margin` / `--verify-order` + `--deep-kit` / `--deep-socket` + `examples/cascade_escalator.py` | Single remote tier |
