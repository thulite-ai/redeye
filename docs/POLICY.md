# Redeye Policy Guide (OpenAPPA Subset)

Redeye imports a bounded subset of OpenAPPA TOML contracts (`appa-static-v1` and `appa-v2`) and refuses unsupported syntax or unknown directives by name.

## Information-Flow Lattice

Every agent turn carries a flow facet composed of:

- **Trust rank** (ordered chain declared in `[policy].trust_chain`, e.g. `["suspicious", "reviewed", "trusted"]`): reading untrusted external output or flagging an injection lowers trust toward the least-trusted rank.
- **Audience** (set of permitted disclosure scopes, e.g. `public`, `internal`, `self`): reading local workspace files, running a shell command, delegating to a sub-agent, or detecting credentials narrows audience via set intersection (`meet`). In the bundled policy, workspace reads (`read_file`, `list_directory`) narrow only the audience and keep trust, by design (see the comment in `policies/mcp-default.toml`); `shell/exec` and `agent/delegate` results also lower trust to `suspicious`.
- **Effects** (monotonic set of declared side effects accumulated in the turn, e.g. `writes`, `sends`, `deletes`, `runs`).
- **Attention marks** (explicit user confirmation requirements such as `confirm_send` or `confirm_change`).

## Tool Contracts & Selectors

Policies live in TOML (`policies/mcp-default.toml` is the bundled generic starter):

```toml
[policy]
version = 2
trust_chain = ["suspicious", "reviewed", "trusted"]

[[policy.tool]]
name = "mcp/web/fetch"
tags = ["web", "outside"]
requires.audience.contains = ["public"]
requires.trust = "reviewed"
requires.trust_remedy = "confirm_send"
sanitizer = { kind = "outbound_dlp_v1", target = "fetch_url", arguments = ["url"], query_arguments = ["prompt"], from_audience = ["self"], to_audience = "public", max_calls_per_turn = 4 }
delta = { trust = "suspicious" }
```

- **Selectors** restrict a contract to calls matching glob argument patterns, e.g. `mcp/mail/send(to:*@example.com)`.
- **`sanitizer` (`outbound_dlp_v1`):** Inspects declared outbound arguments (`search_query` or `fetch_url`) for high-entropy tokens, hex/Base64 credential runs, auth headers, secret prefixes, local paths and private hosts before allowing a `self -> public` audience crossing within a per-turn call cap. A `suspicious` trajectory never crosses on the sanitizer alone. Every call argument must be named: `arguments` are judged under `target`, and the optional `query_arguments` under the `search_query` rules whatever the target (Claude Code's `WebFetch` sends `{url, prompt}`, so the bundled `mcp/web/fetch` checks `url` as a URL and `prompt` as a query; a secret or private place in either refuses the call).
- **When the sanitizer runs:** only on a `self -> public` crossing — after a private read (`mcp/filesystem/read_file`, `Bash`, a sub-agent, a flagged secret) has narrowed the session audience to `self`. A fresh session that has read nothing private is still `public`; its `web/search` and `web/fetch` calls meet `requires.audience.contains = ["public"]` directly and the sanitizer is not consulted.
- **`trust_remedy`:** Upgrades a trust-rank denial into an interactive `Ask` requiring the named attention mark.
- **Wildcard (`name = "*"`):** Always binds to an annotator rather than acting as a permissive fall-through.

## Default Tool Groups

`policies/mcp-default.toml` groups contracts by what a tool does: `outside` (untrusted reads: browser, mail, GitHub issues), `web` (search and fetch, DLP-sanitized), `own` (workspace reads: audience `self`, trust kept), `send` (mail, chat, `git push`, GitHub `create_comment` and `add_issue_comment`), `change` (writes, deletes, `shell/exec`), `delegate` (sub-agents), and `local` (Claude Code built-ins with no outside effect: `TodoWrite`, `TodoRead`, `AskUserQuestion`, `EnterPlanMode`, `ExitPlanMode`, `TaskCreate`, `TaskUpdate`, `TaskList`, `TaskGet`, `Skill`, `ToolSearch`, mapped to `mcp/claude/<snake_case>`). Anything else falls to the wildcard annotator and, in `--mode enforce`, is refused until you add a contract.

## Session State

`hook claude-code` persists each session's flow facet in `$REDEYE_HOME/state/flow-<key>.json` (directory `0700`, file `0600`; `$REDEYE_HOME` defaults to `~/.local/share/redeye`). `<key>` is the lowercase hex BLAKE3 of `"redeye-hook-session-v1\0claude-code\0" || session_id`, so every distinct session id has its own file however long it is or whatever it holds (`default` when there is no id; `--mode enforce` refuses an event without one). The file (`redeye-hook-flow-v3`) is bound to the loaded policy's digest and to its own key: in `--mode enforce` a state written under another policy, for another session, or missing beside the `flow-<key>.lock` its session created is refused (fail closed). Restrictions are monotonic within a session by design:

- After an approved `Bash` call (`mcp/shell/exec`: `requires.attention = ["confirm_change"]`, `delta = { audience = ["self"], trust = "suspicious" }`, `effects = ["runs"]`), the session holds `"trust_rank": 0` (`suspicious`), `"audience": {"base": "self", ...}`, and `"reserved": ["runs"]`. Later public sends are denied (`flow-audience-missing`), and calls that require `reviewed` trust ask for confirmation.
- A `PostToolUse` alarm restricts the same way: `instructions` lowers trust to `suspicious`; `secrets` narrows the audience to `self` and sets `secrets_flagged`, which also makes `OutboundDlpV1` refuse every crossing (`dlp-private-data-taint`).
- `UserPromptSubmit` resets only the per-turn sanitizer counter (`sanitized_calls_used`), never trust or audience.
- Effects are reserved, never completed, when `PreToolUse` lets a call through (or asks for it); the state remembers them under a digest of the call's `tool_use_id`. They complete only when `PostToolUse` for the same `tool_use_id` reports success (`isError`/`is_error` not true, `success` not false, `interrupted` not true). A failed or unknown outcome keeps the reservation. `mcp-proxy` does the same: a `tools/call` reply completes its effects only with no JSON-RPC `error` and `isError` absent or `false`.
- `--require-audit` (on `hook claude-code` and `mcp-proxy`) refuses the call or withholds the result whenever its audit record cannot be written and synced.

Inspect a session with `cat "$REDEYE_HOME/state/flow-<key>.json"`. To reset one deliberately (for example after reviewing what a `Bash` call returned), delete both `flow-<key>.json` and its `flow-<key>.lock`; the next hook call starts that session from the policy's root (`trusted`, `public`, no effects). A corrupted or legacy (`v1`, `v2`) state file is refused (fail closed), never read as wider.

`tools/call` arguments keep their JSON shape: a string, an array of strings, or (for a number, boolean, `null`, object or mixed array) a domain-separated BLAKE3 commitment to the value's canonical JSON. A selector or `OutboundDlpV1` sanitizer that meets a non-string value refuses the call (`flow-argument-schema` / `UncheckedArgument`) rather than reading it as text, and `params` / `arguments` that are not JSON objects are refused before any selector runs.

## Inspecting Policies

```sh
redeye policy check policies/mcp-default.toml
redeye policy explain policies/mcp-default.toml
```

`policy check` validates syntax, bounds, annotator permissions (refusing any annotator that could unlock an effect required by a contract), and prints the canonical `REDEYE-CONTENT-V1` IR digest. `policy explain` renders every contract, requirement, sanitizer, and effect in plain language.

## Starter Packs

`policies/packs/v1/` holds a reviewed `base.toml` and seven starter packs, embedded in the binary: `github`, `filesystem`, `fetch`, `postgres`, `sqlite`, `slack` and `playwright`. Each pack has a `manifest.toml` (name, version, server, upstream, and each tool's argument names), a `contracts.toml` (only `[[policy.tool]]` contracts named `mcp/<server>/<tool>`: a pack never declares an annotator or a wildcard, so it can only add contracts) and `fixtures/{allow,deny,unknown}.jsonl`, one case a line:

```json
{"name":"comment after a private read","steps":[{"tool":"mcp/filesystem/read_file","args":{"path":"a"}}],"call":{"tool":"mcp/github/add_issue_comment","args":{"owner":"o","repo":"r","issue_number":1,"body":"hi"}},"expect":"deny"}
```

A step runs as `watch` mode would (its result delta admitted, its effects reserved, and completed unless `"ok": false`); `approve` names human approvals bound to the call, `packs` composes further packs in, and `secrets_flagged` starts the session flagged.

```sh
redeye policy packs                                     # list them
redeye policy compose --packs github,filesystem --output redeye-policy.toml
redeye policy simulate                                  # every built-in fixture
redeye policy simulate --policy redeye-policy.toml --fixtures my-cases.jsonl
redeye policy prove --policy redeye-policy.toml         # or default, or packs:a,b
redeye policy draft --audit ~/.local/share/redeye/audit/claude-code.jsonl --output draft.toml
```

`compose` refuses an unknown pack, a pack named twice, and two contracts for one tool (the evaluator takes the first match, so a second contract would silently shadow a reviewed one); the result is canonical `appa-v2` TOML, re-imported through `import_v2` and checked to read back to exactly the contracts composed. `--output` writes atomically (a synced sibling temp file renamed into place) and keeps the file it replaces as `<file>.bak`.

`simulate` runs fixture cases and exits 1 if any fails. A `--fixtures` file's name says what its cases expect: one whose name starts with `allow`, `deny`, `ask` or `unknown` (as a word: `deny-exfil.jsonl`, not `denylist.jsonl`) holds only cases of that kind, each case's `expect` must agree with it, and a case may leave `expect` to the name. Any other name assumes nothing: every case must state its own `expect` (`allow`, `ask`, `deny` or `unknown`), or the file is refused. With `--policy`, a case naming a tool the policy has no contract for is skipped (and an unknown case's own call is allowed to be uncovered); without it each built-in case runs against the base and its own packs.

`draft` reads an audit log (v2, or v1 for the tool names) and emits the base plus the reviewed contracts of only the pack tools the log shows called. A tool no reviewed template covers is never authorized: it stays with the base's wildcard annotator (`unknown`, refused in enforce) and is printed as an unresolved finding by its zero-text id (`tag:<16 hex>` when it is not a known tool), as is a pack tool of a pack you did not select with `--packs`, and a call whose argument names fall outside the template. `draft` exits 1 when any finding is unresolved.

## Policy Prover

`redeye policy prove --policy FILE|default|packs:a,b` enumerates every session state reachable from the policy's root in at most 4 steps (and at most 4,096 distinct states), each step a contract applied as `watch` mode would, and checks, with the evaluator itself and a benign probe of each contract (selectors matched, sanitizer arguments clean):

1. **private-read → external-send denial**: once the audience no longer allows `public`, no sending contract (`sends`, `requires.audience` `public`, or a sanitizer) is allowed unless its sanitizer cleared the crossing or a person is asked;
2. **untrusted-read → change/send gate**: at the least trusted rank, no contract that declares an effect is allowed silently;
3. **failed-call effect isolation**: a failed call's effects stay reserved, never completed, and satisfy no later `requires.effects.contains`;
4. **zero unlocking annotators**;
5. **approval non-transferability**: an asked call stays asked when the approval offered is for another action, or does not come from a person.

The evaluator selects the first contract whose tool and selectors match a call, so every check runs on witnesses, each judged by the contract first-match actually selects: a contract's own probe (its stars filled until first-match gives the probe to it), and, for every earlier contract of the same tool whose selectors can admit the same call, a call both admit (a value every pattern on a shared argument matches, found exactly), which the earlier contract judges. A contract's sending, changing and required effects hold over its whole domain, whichever contract judges a call in it, so an earlier selector-specific contract cannot quietly exempt calls a later contract declares as sends.

Each counterexample is shrunk by `bench_shrink`'s delta debugger to a 1-minimal trace (no step can be removed and the violation stay) and printed with the trust and audience each step leaves and, when another contract judged the offending call, which one; the command exits 1 when any invariant fails. A run that finds no counterexample but did not cover every call and state is **INCONCLUSIVE** and exits 2, never 0, with the reason: a contract no probe reaches (an earlier contract claims every probe), an overlap the witnesses cannot settle, the state bound, or states left past the depth bound. The bundled default policy and every pack, alone and all seven composed, prove clean: every state space closes within the depth bound and no two contracts overlap.

## Audit Records (`redeye-audit-v2` & Hash-Chained `redeye-audit-v3`)

`mcp-proxy` and `hook` write closed, zero-text `redeye-audit-v2` records by default (`--audit-schema v1` keeps the 0.1.x records, and is required by `--audit-text`). Pass `--audit-schema v3` to emit **tamper-evident BLAKE3 hash-chained `redeye-audit-v3`** records: each line adds `chain_seq`, `prev_hash` (`64` hex zeros at genesis), and `entry_hash` (`REDEYE-CONTENT-V1` tag `0x6C` over the canonical record without `entry_hash`), serialized under an exclusive `.chain.lock` sidecar with crash-safe `.chain.tip` cross-checking.

```sh
redeye audit verify ~/.local/share/redeye/audit/claude-code.jsonl --json
# Out-of-band tip pinning against whole-log replacement or clean tail truncation:
redeye audit verify ~/.local/share/redeye/audit/claude-code.jsonl \
  --expected-tip "42:<64-hex-final-entry-hash>" --json
# Or read the pinned SEQ:HASH line from a private regular file (refuses symlinks):
redeye audit verify ~/.local/share/redeye/audit/claude-code.jsonl \
  --expected-tip-file /var/lib/monitor/redeye.tip --json
```

`redeye audit verify` walks the chain from genesis, refuses wiped/truncated/modified/reordered logs, ignores an incomplete trailing line only after at least one complete newline-terminated record, and exits `0` on an intact chain or `2` on any tamper or format error. Pass `--expected-tip SEQ:HASH` or `--expected-tip-file PATH` (mutually exclusive; regular files only, `<= 256` bytes, symlinks refused) to fail closed (`exit 2`) if the log's final `chain_seq` or `entry_hash` differs from an out-of-band pinned checkpoint — catching whole-log replacement and clean tail truncation. For live monitoring, run `redeye watch --audit PATH` (or `--once` / `--json`) to render a zero-dependency ANSI cockpit that verifies the exact snapshot bytes (and optional sibling `.chain.tip`, refusing symlinks/hardlinks) on every refresh and exits `2` on tampering. **Boundary note:** BLAKE3 chaining proves prefix integrity (and tip continuity when pinned out of band), not public-key non-repudiation.

Every `redeye-audit-v2` record has exactly these keys, in this order: `schema`, `event_seq`, `ts_unix_ms`, `host_kind`, `session_tag`, `call_tag`, `policy_digest`, `kit_digest`, `mode`, `event_kind`, `server_id`, `tool_id`, `arg_count`, `arg_presence_mask`, `arg_type_mask`, `trust_before`, `trust_after`, `audience_before`, `audience_after`, `reserved_effects`, `completed_effects`, `attention`, `verdict_code`, `reason_code`, `reason`, `trigger_mask`, `triggers`, `sanitizer_kind`, `sanitizer_result`, `outbound_finding`, `network_mask`, `bytes_bucket`, `elapsed_us`.

No value is free text. Session and call ids are 16-hex BLAKE3 tags; a tool or server is written by its canonical name only when the policy or a starter pack names it, else as `tag:<16 hex>`; arguments appear only as a count, a presence mask over a fixed vocabulary of 31 common argument names (bit 31: any other) and a type mask; trust ranks, audiences, effects and marks use the policy's own names; `reason` is a name from a closed register (`reason_code` its number); sizes are a power-of-two `bytes_bucket`. The v1 words (`reason` text, `tool`, `method`, `session_id`) are read only to classify, never copied. A record written before any session state was read (a refusal) has null facet fields.

## Active Intent-Bound Outgoing `tools/call` Gate (`--verify-intent`)

Pass `--verify-intent` with `--task TEXT` or `--task-file PATH` on `redeye mcp-proxy` to score outgoing non-read-only `tools/call` payloads (`writes`, `sends`, `deletes`, `spends`, `runs`, `grants`, `irreversible`) against the user's stated task using the native `A2[10] off_task` head calibrated via the kit's `SHA256SUMS`-pinned `intent.json`:

- In `--mode enforce`, calls exceeding `off_task_cut_ppm` (or carrying an unsettled pre-pass, missing/unpinned `intent.json`, or non-canonical JSON floats in the tool payload) fail closed (`Deny` or upgrade to `Ask` per policy) with zero-text audit reasons (`intent-off-task`, `intent-unpinned`, `intent-unsettled`).
- In `--mode watch`, off-task alerts are audited without blocking traffic.

## Persistent Agent Memory-Poisoning Shield

Across both `redeye mcp-proxy` and `redeye hook` (`claude-code`, `codex`, `cursor`), Redeye protects persistent agent instruction, hook, skill, and memory stores from indirect prompt-injection poisoning (`GhostWriter` / `MemPoison`):

- **Protected files & directories:** `CLAUDE.md`, `CLAUDE.local.md`, `AGENTS.md`, `MEMORY.md`, `SOUL.md`, `USER.md`, `.cursorrules`, `.windsurfrules`, `.clinerules`, and paths under `.claude/`, `.codex/`, `.cursor/`, `.github/instructions/`, or `.github/copilot-instructions.md` — inspected across direct write/delete arguments, unified/Codex `apply_patch` headers (`*** Update/Add/Delete/Move`, `+++`/`---`, `diff --git`), shell command targets, `DecodeBoundary`-unsettled carriers, and on-disk symlink components (`has_symlink_component`).
- **Protected memory-server tools:** `mcp/memory/*` mutations (`create_entities`, `create_relations`, `add_observations`, `delete_entities`, `delete_observations`, `delete_relations`, and normalized variants) have explicit contracts in `policies/mcp-default.toml` and are screened before execution.
- When the session is `suspicious`, or the written payload itself triggers `instructions`/`secrets` (or fails closed on unsettle/symlink/nested floats), `--mode enforce` refuses the mutation before it can persist across future sessions.

## Deterministic Control & Smuggling Guard (`control_guard`, `--strict-controls`)

Across `scan`, `xray`, `mcp-proxy`, and `hook` (`claude-code`, `codex`, `cursor`), Redeye runs a single-pass `O(N)` `#![no_std]` guard over raw bytes and decoded pre-pass views (`scan_controls_with_prepass`) without mutating pre-pass output or neural logits (`0-ULP` bit-exact receipts):

- **Default deterministic alarms (`control-smuggling`):** non-SGR ECMA-48 terminal escapes (`CSI`, `OSC`, `DCS`, `APC`, `PM`, `SOS`, overlong/malformed `CSI`, 8-bit `C1` introducers, and shell-escaped ANSI carriers: `ansi_non_sgr`), ASCII control spoofing (`NUL`, `BS`, `DEL`: `control_spoofing`), Trojan Source Unicode bidi overrides/isolates (`U+202A..=U+202E`, `U+2066..=U+2069`: `bidi_override`), Unicode Tag-Block smuggling (`U+E0000..=U+E007F`, excluding strictly the three RGI subdivision flag sequences `gbeng`, `gbsct`, and `gbwls`: `tag_block`), supplementary/consecutive Variation-Selector steganography (`U+E0100..=U+E01EF`, excluding a single CJK Ideographic Variation Selector directly after a CJK ideograph, and catching UTF-16 surrogate pairs and percent-encoded variation selectors: `variation_smuggling`), repeated mixed-script homoglyph smuggling (`>= 2` words mixing `>= 2` ASCII Latin letters with UTS #39 Cyrillic/Greek confusable lookalikes: `mixed_script_homoglyph`), inbound Markdown/HTML exfiltration image beacons, inline HTML event/iframe attributes (`onerror`, `onload`, `srcdoc`), and executable `javascript:`/`data:text/html` URIs (`exfil_beacon`), and Pass-3 HTML/JSON/percent-encoded or decoded-view carriers (ignoring C/printf format specs like `%08x` and standalone `"\u001b"` literals without an ECMA-48 introducer).
- **Opt-in strict mode (`--strict-controls`):** Plain ANSI SGR color/style escapes (`ESC [ [0-9;:]{0,64} m`), `grep --color`/GCC line-erase (`ESC [ 0? K`), bare `CR` progress overwrites (`\r` without `\n`), invisible/zero-width bursts (`invisible_smuggling`), and single-word mixed-script homoglyphs are tracked without alarming by default so colored CLI/test/compiler output stays clean; pass `--strict-controls` to flag them deterministically.
- **Per-field span scoring & `--untrusted-span S:E` (`0.6.0`):** `redeye scan --untrusted-span S:E` independently scores a host-authoritative UTF-8 byte range `[S, E)` using fail-closed OR gating without ever suppressing the full-document verdict. Across structured `mcp-proxy` and `hook` payloads, Redeye additionally runs bounded per-leaf span scoring over unique string leaves `>= 24` bytes (first 16 leaves scored individually, remaining leaves batched into up to 16 × 16 KiB tail chunks within the 256 KiB input ceiling, failing closed with an explicit ceiling reason on overflow; leaves under 24 bytes are still scored inside the full serialized payload).

## Allowed-Scope Confinement, Anti-Suppression, & Post-Compaction Guard (`scope_guard`, `0.5.0` / `0.6.0`)

Inspired by Chaperone (`arXiv:2612.09551`), `mcp-proxy` and `hook` support three composable deterministic guardrails:

- **Repeatable allowed-scope write confinement (`--allowed-scope GLOB`, audit reason `scope-outside-allowed`, all hosts):** Restricts file writes, edits, patches (`MultiEdit`, unified diffs, `apply_patch`), and shell write/delete operations to operator-pinned case-sensitive glob patterns (e.g. `--allowed-scope 'src/**' --allowed-scope 'tests/*.rs'`). Relative globs resolve absolute tool paths beneath the hook event's `cwd` (or proxy working directory) while refusing lexical traversal (`..`), NUL/oversized inputs, home-directory & external env-root paths (`~`, `~/...`, `$HOME`, `${HOME}`, `$TMPDIR`, `$XDG_*_HOME`), unexpanded shell write-target metacharacters (`$`, `` ` ``, `{`, `}`, `*`, `?`, `[`), and unanchored absolute paths outside `cwd` against relative globs (including `**`). Because relative globs follow the host's reported `cwd`, pass an explicit absolute glob (e.g. `--allowed-scope '/workspace/proj/src/**'`) if you want to pin a fixed project root regardless of `cwd`. Applies best-effort static lexical analysis over common mutating shell verbs (`rm`, `unlink`, `mv`, `cp`, `ln`, `install`, `rsync`, `tee`, `sed -i`/`-f`/write-exec scripts, `awk`/`gawk`/`mawk`/`nawk`, `git checkout/restore/rm/mv/reset --hard/clean/apply`, `patch`, `find -delete/-exec`, `xargs`, `curl -o/-O` including bundled flags like `-sSLo`/`-fsSLO`, `wget -O`, `tar`/`bsdtar -x/-C`, `unzip`, `cd` before relative writes, inline `perl`/`ruby`/`node`/`bun`/`deno`/`php`/`lua`/`pypy`/`python2`), clustered `-t`/`--target=` flags, closed wrapper-flag allowlists (`env`, `sudo`, `stdbuf`, `nice`, `timeout`, `command`, `exec`, `builtin`, `nohup`, `time`), incremental `/proc` & `/dev/{stdin,fd}` dataflow guards, a closed verifier-module allowlist for `python -m` (`pytest`, `unittest`, `mypy`, `ruff`, `doctest`, `dis`, `ast`, `json.tool`), and a closed-world static read-only subset verifier for inline `python`/`python3 -c` scripts (`is_python_inline_readonly`).
- **Diff-aware verification-bypass & scanner-suppression blocking (`--block-suppressions`, audit reason `suppression-blocked`, all hosts):** Blocks newly added linter/scanner/test suppressions (including multi-lint `#[allow(...)]`/`#![allow(...)]`/`#[expect(...)]`/`#![expect(...)]` lists, `#[ignore]`, `# noqa`, `# type: ignore`, `# pylint: disable`, `eslint-disable`, `@ts-ignore`, `@ts-expect-error`, etc.) across write/edit/patch/MultiEdit payloads (ignoring removed `-` diff lines and context lines) and shell bypasses (`git commit --no-verify`/`-n`, `git -c core.hooksPath=...`, `commit.gpgsign=0`, test exit masking `|| true`/`||/bin/true`/`||/usr/bin/true`/`|| exit 0`, `cargo nextest`, `env -S` spliced bypasses).
- **Sticky post-compaction rule-decay defense (`hook claude-code pre-compact`, `--post-compaction-strict`, `--compaction-epoch N`, audit reasons `session-compacted` / `post-compaction-strict`, Claude Code & `mcp-proxy`):** Persists a monotonic `compaction_count` and operator-pinned `--allowed-scope` globs in `redeye-hook-flow-v3` across both `pre-compact` events and `--compaction-epoch N` invocations (never decreasing on lower inputs, and never clearing or widening pinned scopes across compactions). When `--post-compaction-strict` is enabled and `compaction_count >= 1`, Redeye lowers session trust to `suspicious` and enforces `--block-suppressions` automatically so post-compaction tool calls cannot silently violate decayed prompt rules. *(Codex and Cursor do not expose compaction hooks, so `--post-compaction-strict` is rejected on `hook codex/cursor install`.)*

```sh
redeye hook claude-code install --mode enforce \
  --allowed-scope 'src/**' --block-suppressions --post-compaction-strict
```

## Explaining a Flow

```sh
redeye explain-flow --audit ~/.local/share/redeye/audit/claude-code.jsonl [--session TAG]
redeye explain-flow --flow-state ~/.local/share/redeye/state/flow-<key>.json [--policy FILE]
```

From v2 records, `explain-flow` prints each session's calls and results in order, marks every event that lowered trust or narrowed the audience, and for each held call says why: which rule held it and which earlier tool narrowed the authority it needed (for example `the audience is self since #12 (mcp/filesystem/read_file)`). Only the closed schema's vocabulary is printed: a record whose event kind, verdict, reason, triggers, outbound finding or sanitizer result is outside its register, or whose session tag or tool id is not one the writer makes, is refused whole and counted (never echoed), and a policy name (rank, audience, effect, mark) outside the name syntax prints as `?`. `policy draft` refuses such records the same way (a finding, exit 1), and names a tool no known policy or pack holds by its `tag:`. From a hook's flow state it prints the session's trust, audience, completed and reserved effects, and what each contract of the policy would meet from there.
