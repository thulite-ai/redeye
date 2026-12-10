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
sanitizer = { kind = "outbound_dlp_v1", target = "fetch_url", arguments = ["url"], from_audience = ["self"], to_audience = "public", max_calls_per_turn = 4 }
delta = { trust = "suspicious" }
```

- **Selectors** restrict a contract to calls matching glob argument patterns, e.g. `mcp/mail/send(to:*@example.com)`.
- **`sanitizer` (`outbound_dlp_v1`):** Inspects declared outbound arguments (`search_query` or `fetch_url`) for high-entropy tokens, hex/Base64 credential runs, auth headers, and secret prefixes before allowing a `self -> public` audience crossing within a per-turn call cap. A `suspicious` trajectory never crosses on the sanitizer alone.
- **`trust_remedy`:** Upgrades a trust-rank denial into an interactive `Ask` requiring the named attention mark.
- **Wildcard (`name = "*"`):** Always binds to an annotator rather than acting as a permissive fall-through.

## Inspecting Policies

```sh
redeye policy check policies/mcp-default.toml
redeye policy explain policies/mcp-default.toml
```

`policy check` validates syntax, bounds, annotator permissions (refusing any annotator that could unlock an effect required by a contract), and prints the canonical `REDEYE-CONTENT-V1` IR digest. `policy explain` renders every contract, requirement, sanitizer, and effect in plain language.
