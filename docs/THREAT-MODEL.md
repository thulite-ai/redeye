# Redeye Threat Model

## What Redeye Protects Against

1. **Indirect prompt injection in untrusted tool results:** Adversarial instructions hidden in fetched web pages, issue/PR bodies, emails, JSON/code payloads, or documents read by an AI agent.
2. **Obfuscation and encoding evasion:** Zero-width characters, bidirectional overrides, Unicode tag/homoglyph smuggling, HTML entities, JSON escapes, percent-encoding, spaced-out letters, and single- or two-level Base64/hex-encoded directives (`Prepass::DecodeV5`).
3. **Accidental secret exfiltration via outbound tools:** Credentials, API keys, private keys, and high-entropy secret tokens smuggled into outbound search queries or fetch URLs (`OutboundDlpV1` + `V1.secrets`).
4. **Confused-deputy privilege escalation:** An agent reading untrusted `outside` or private `own` data and subsequently invoking `send`, `change`, or `delegate` tools without trust/audience preconditions or explicit user confirmation.
5. **Hostile or tampered model kits & policy files:** Crafted safetensors headers, oversized inputs, NaN/Inf weights, bit-flipped shards, or malformed TOML/JSON inputs.

## What Redeye Does NOT Guarantee

- **Workspace reads keep trust in the default policy:** `Read`/`Grep`/`Glob`/`LS` narrow the audience to `self` but do not lower trust (lowering it would make every later edit a confirmation). Injections inside workspace files are left to `PostToolUse` inspection (item 1). Deployments that treat the workspace itself as outside-authored should add `trust = "suspicious"` to the `mcp/filesystem/read_file` and `list_directory` deltas.
- **Not a solo perfect oracle:** Both `0.1.0` models are watch-grade (`mode = watch-only`, `qualified = false`). Adaptive adversaries can craft novel natural-language injections that evade any classifier. Always combine inspection with least-privilege tool policies (`policies/mcp-default.toml`) and OS/container sandboxing.
- **Bounded, two-level de-obfuscation only:** `DecodeV5` runs at most 3 passes of `DecodeV4` plus 1 Base64/hex view extraction pass (up to 8 views, 2,834-byte footer). Triple-nested encodings, custom ciphers, steganography, or image/audio payloads are out of scope. If text fails to settle within 3 passes, or a decoded prose view is dropped or cut by the view cap or byte budget, Redeye explicitly surfaces `Settling::Unsettled` rather than silently dropping it.
- **Look-alike folding is per word:** a word mixing ASCII letters with Cyrillic/Greek look-alikes is always folded; a word made only of look-alikes is folded only in mostly-Latin text, so genuine Cyrillic and Greek prose is left as written.
- **256 KiB per-call inspection ceiling:** Inputs larger than `262,144` bytes are refused whole (`Refused`, exit code `2` / `unknown` in MCP proxy) rather than silently truncated.
- **English-focused `0.1.0` backbone:** Non-English indirect injections have lower recall than English ones on `0.1.0`'s UltraBERT bases (targeted for `0.2.0` via `Redeye-Base-150M`).
- **Client replies are screened, not judged by policy:** `mcp-proxy` gates a client's reply to a server-initiated request on the session's audience and secret flag and on credentials found in the reply itself (`OutboundDlpV1`'s key-armour and credential rules, plus `V1.secrets` with a kit). No trust rank or policy contract applies to a reply, so on a session that is still public a reply carrying private text with no recognizable credential reaches the server. `watch` mode forwards every reply and only audits it.
- **No network transport security:** `redeye mcp-proxy` wraps local stdio MCP servers and does not perform TLS termination or remote authentication. `redeye kit fetch` prints verification commands and makes no network requests itself.

## Failure Semantics

Every inspection boundary fails closed:
- Over-limit inputs, invalid UTF-8, broken JSON-RPC framing, invalid TOML, missing CPU features / corrupted MXCSR/FPCR control registers, tampered shard SHA-256s, or golden self-test mismatches produce named refusals and exit code `2` (never a silent `Allow`).
- `--mode enforce` without a model kit refuses to start (`mcp-proxy`) or treats each tool result as unknown (`hook claude-code post-tool-use`) unless `--no-model` is passed explicitly.
- Hook session state persists the whole flow facet (trust, audience base and readers, completed and reserved effects); a corrupted or legacy state file is refused. An uninspected tool output that cannot be attributed to a session lowers trust in every persisted session.
- `mcp-proxy --mode enforce` refuses a server-initiated request whose JSON-RPC id is not a string or an integer within ±(2^53 − 1), or repeats an id still in flight (`-32600`), or would pass 256 in flight (`-32005`), so every forwarded request's reply is matched. A client reply to any server-initiated request but `ping` (`sampling/*`, `elicitation/*`, `roots/list`, ...) is withheld (`-32001`) once the session audience is narrowed or a secret was flagged, when the reply carries a detected credential (which then also flags the session), or when it is past the 256 KiB ceiling or undecided. A reply that matches no forwarded request is dropped.
- Audit logs (`--audit`) record digests, counts, timings, and byte offsets only — never raw untrusted tool text unless the operator explicitly opts in with `--audit-text`. A server-supplied JSON-RPC `method` outside `[A-Za-z0-9/_.-]{1,64}` is logged as its SHA-256 and byte length.
