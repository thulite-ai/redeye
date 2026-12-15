# Redeye `decide` Public Evaluation Harness

Reproducible benchmark suite for `redeye decide` (local, zero-egress, 0-ULP deterministic single-pass classification, tool-routing, rubric scoring, and calibrated abstention).

## Quick Start

```bash
# Built-in offline When2Call / policy / rubric smoke check + 0-ULP thread invariance
python3 eval/bench_decide.py --kit /path/to/redeye-e-150m-0.2

# Public HuggingFace `nvidia/When2Call` tool-routing & abstention slice
python3 eval/bench_decide.py --kit /path/to/redeye-e-150m-0.2 --hf-when2call --limit 200 --abstain-below 0.70 --min-margin 0.20

# Local 2-tier cascade (Tiny-25M -> Base-150M on abstention)
python3 eval/bench_decide.py --kit /path/to/redeye-e-25m-0.2 --deep-kit /path/to/redeye-e-150m-0.2 --hf-when2call --limit 200 --abstain-below 0.80 --min-margin 0.25
```

## Standardized JSONL Schema (`--suite`)

Each line of a custom `--suite` JSONL file (e.g., converted `When2Call`, `RewardBench 2`, or `BRIGHT` routing slices) has:

```json
{"id":"case_01","type":"choice","task":"Optional task","text":"Shared input content","question":"Question text","options":["opt0","opt1"],"target_index":1,"should_abstain":false}
```

Supported `type` values: `yes_no`, `choice` (`2..=64` options), `rubric` (optional `"scores": [...]`).

## Local vs. Cloud Reference Positioning

| Dimension | `redeye decide` (`Tiny-25M` -> `Base-150M`) | Cloud Decisions API (reference) |
|---|---|---|
| Deployment | 100% local CPU (`x86 AVX2/AVX-512`, `ARM64 NEON`), zero crates | Hosted cloud API |
| Network egress | **0 bytes** (air-gapped / sovereign safe) | Full prompt/document egress |
| Determinism | **0-ULP bit-exact** across CPU archs & thread counts | Floating-point non-deterministic |
| Variable cost | **$0.00 / 1M tokens** | ~$0.10 / 1M input tokens |
| Latency | **~8–25 ms (`25M`) / ~55–110 ms (`150M`)** local CPU | ~120–170 ms cloud RTT |
| Cascade option | Native `--abstain-below` / `--min-margin` + `--deep-kit` + `examples/cascade_escalator.py` | Single remote tier |
