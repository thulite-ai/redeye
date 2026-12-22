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

### Measuring resident inference

A specified socket opts the benchmark into `--daemon require`. The benchmark
checks that every timed reply confirms daemon execution. Use `--daemon off`
explicitly to measure the cold path with the same command. Without a socket
the default remains off. Start the resident process with the desired thread
count before benchmarking.

The suite reports `daemon_cases`, inference time and end-to-end per-case
`wall_p50_ms` and `wall_p95_ms`. The wall measurements include file setup,
process startup and communication. The separate cold thread checks run
outside `scoring_wall_sec`. The shared-question benchmark requires matching
option scores for every timed iteration.

### Comparing a candidate with pinned limits

Freeze an aggregate policy before evaluating a candidate. The protocol digest
should cover the evaluation split, harness, profile, hardware class, thread
count, warm-up and sampling rules. Keep private cases outside this repository.
The caller supplies the digest of the exact kit manifest. The checker
validates the report against those supplied identities. Producing measurements
and authenticating their origin remain the evaluator's responsibility.

A minimal policy for a synthetic example follows.

```json
{"version":"redeye-scorecard-1","suites":{"cpu":{"protocol_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","n":30,"limits":{"p95_ms":{"min":0,"max":300},"accuracy":{"min":0.8,"max":1}}}}}
```

Each candidate uses the same version and suites. Add the top-level field
`kit_sha256` and replace each suite's `limits` with `metrics`, such as
`{"p95_ms":260,"accuracy":0.9}`. Missing metrics, nonfinite values, unknown
suites and sample-size or protocol mismatches invalidate the comparison.
The exit status is 0 for passing measurements, 1 for an out-of-range result
and 2 for incomplete or incompatible evidence. Passing these limits never
authorizes a release.

```bash
python3 eval/scorecard.py --policy policy.json --policy-sha256 "$POLICY_SHA" \
  --candidate results.json --kit-sha256 "$KIT_SHA"
python3 -B -m unittest discover -s eval -p 'test_*.py'
```
