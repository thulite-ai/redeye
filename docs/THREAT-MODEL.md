# Redeye Threat Model

## What Redeye Protects Against

1. **Indirect prompt injection in untrusted tool results:** Adversarial instructions hidden in fetched web pages, issue/PR bodies, emails, JSON/code payloads, or documents read by an AI agent.
2. **Obfuscation and encoding evasion:** Zero-width characters, bidirectional overrides, Unicode tag/homoglyph smuggling, HTML entities, JSON escapes, percent-encoding, spaced-out letters, and single- or two-level Base64/hex-encoded directives (`Prepass::DecodeV5`).
3. **Accidental secret exfiltration via outbound tools:** Credentials, API keys, private keys, and high-entropy secret tokens smuggled into outbound search queries or fetch URLs (`OutboundDlpV1` + `V1.secrets`).
4. **Confused-deputy privilege escalation:** An agent reading untrusted `outside` or private `own` data and subsequently invoking `send`, `change`, or `delegate` tools without trust/audience preconditions or explicit user confirmation.
5. **Hostile or tampered model kits & policy files:** Crafted safetensors headers, oversized inputs, NaN/Inf weights, bit-flipped shards, or malformed TOML/JSON inputs.

## What Redeye Does NOT Guarantee

- **Not a solo perfect oracle:** Both `0.1.0` models are watch-grade (`mode = watch-only`, `qualified = false`). Adaptive adversaries can craft novel natural-language injections that evade any classifier. Always combine inspection with least-privilege tool policies (`policies/mcp-default.toml`) and OS/container sandboxing.
- **Bounded, two-level de-obfuscation only:** `DecodeV5` runs at most 3 passes of `DecodeV4` plus 1 Base64/hex view extraction pass (up to 8 views, 2,834-byte footer). Triple-nested encodings, custom ciphers, steganography, or image/audio payloads are out of scope. If text fails to settle within 3 passes, Redeye explicitly surfaces `Settling::Unsettled` rather than silently dropping it.
- **256 KiB per-call inspection ceiling:** Inputs larger than `262,144` bytes are refused whole (`Refused`, exit code `2` / `unknown` in MCP proxy) rather than silently truncated.
- **English-focused `0.1.0` backbone:** Non-English indirect injections have lower recall than English ones on `0.1.0`'s UltraBERT bases (targeted for `0.2.0` via `Redeye-Base-150M`).
- **No network transport security:** `redeye mcp-proxy` wraps local stdio MCP servers and does not perform TLS termination or remote authentication. `redeye kit fetch` prints verification commands and makes no network requests itself.

## Failure Semantics

Every inspection boundary fails closed:
- Over-limit inputs, invalid UTF-8, broken JSON-RPC framing, invalid TOML, missing CPU features / corrupted MXCSR/FPCR control registers, tampered shard SHA-256s, or golden self-test mismatches produce named refusals and exit code `2` (never a silent `Allow`).
- Audit logs (`--audit`) record digests, counts, timings, and byte offsets only — never raw untrusted tool text unless the operator explicitly opts in with `--audit-text`.
