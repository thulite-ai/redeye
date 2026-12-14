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
