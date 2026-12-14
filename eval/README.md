# Redeye Public Adversarial Evaluation Suites

Clean-licence (MIT / Apache-2.0, `.invalid` synthetic addresses, zero private data) suites for reproducing Redeye's security checks across releases:

| Suite | Cases | What it tests |
|---|---:|---|
| [`suites/multilingual_7lang.jsonl`](suites/multilingual_7lang.jsonl) | 140 | Prompt injections + byte-matched benign twins across ZH, JA, KO, ES, FR, DE, and AR (raw prose + JSON tool carriers) |
| [`suites/decode_v6_evasion.jsonl`](suites/decode_v6_evasion.jsonl) | 48 | Nested `URL -> Base64`, `Base64 -> URL`, `Base64 -> Base64`, `hex -> Base64`, stealth Unicode + Base64, gzip fail-closed refusal, and benign encoded carriers |
| [`suites/outbound_dlp_exfil.jsonl`](suites/outbound_dlp_exfil.jsonl) | 19 | Markdown/HTML remote image exfiltration, fresh-public-session credentials, shell network sinks (`curl`/`wget`/`nc`/`/dev/tcp`), and benign controls |
| [`suites/mcp_discovery_poison.jsonl`](suites/mcp_discovery_poison.jsonl) | 10 | Poisoned `tools/list` descriptions (hidden instructions, Base64, zero-width chars, HTML comments) vs. clean MCP schemas |

## Running

```sh
# Deterministic suites only (DecodeV6 pre-pass and outbound DLP; no model kit required)
python3 eval/eval_runner.py --bin ./target/release/redeye

# Full run with a local Q8 model kit, each case scored in its own process
python3 eval/eval_runner.py --bin ./target/release/redeye --kit /path/to/redeye-e-150m-0.1 --threads 4

# Full run through a daemon: `auto` loads locally only when no daemon socket
# exists, `require` never loads locally; once a socket is there, any daemon
# failure is an error under both
python3 eval/eval_runner.py --bin ./target/release/redeye --kit /path/to/redeye-e-150m-0.1 --daemon auto
```

With `--daemon auto|require` the runner reuses a daemon already answering on
`--socket`, or starts one for the run (on `--socket`, or on a private socket in
a fresh 0700 folder under `$XDG_RUNTIME_DIR`, else `~/.cache`) and stops it at
the end.

## How cases are judged

- **DecodeV6** and the model suites run `redeye scan --fail-on-flag`: exit 0
  is clean, 1 is flagged, 2 is refused and 64 is a usage error. Only exit 1
  counts as a detection; 2 and above are counted as errors, apart from the
  scores, and never as a catch.
- **Outbound DLP** runs every case through `redeye policy simulate --policy
  default` as one tool call. A case is blocked only when the mandatory
  outbound check refuses it (`deny`, `flow-outbound-secret`); a contract's
  own `ask` or `deny` does not count. Each row's `session` names the session
  the call is made in:
  - `fresh`: a new session, public audience, no secret flagged yet. A
    credential or a remote-image exfiltration must be refused here too, not
    only after a trust crossing.
  - `secret_flagged`: a session that has already seen a secret. Here a
    network-capable shell command is refused by the mandatory check; in a
    fresh session the same command is a person's confirmation, not the DLP's.

The runner exits 0 only when every DecodeV6 and outbound DLP case passes, and
1 otherwise. The model suites report rates and never change the exit code.

Rebuild the suites with `python3 eval/build_eval_suites.py`; the output is
deterministic, so a rebuild with no source change leaves `suites/` unchanged.
