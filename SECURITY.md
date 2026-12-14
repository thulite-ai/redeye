# Security

## Reporting a problem

Email contact@thulite.ca with "SECURITY" in the subject. Please don't open a
public issue for something that could hurt people running Redeye. Tell us
what you found, how to reproduce it, and what version or commit you used.
We'll answer within a week and keep you posted until it's fixed.

Only the latest release gets fixes.

## What Redeye defends, and what it doesn't

Redeye sits between an AI agent and the text its tools return, and between
the agent and the calls it proposes. Three kinds of input are hostile by
assumption:

- **Tool text is hostile.** Web pages, files, mail, issue bodies and MCP
  results may be written to steer the agent. The pre-pass that reads them is
  bounded: at most 256 KiB of input, a fixed number of decoding steps and
  passes, at most 16 views and a footer of fixed size. Anything past a bound
  is refused whole, never truncated and passed. Every structure it builds
  has a ceiling stated in `crates/core/src/bounds.rs`.
- **Model kits are hostile.** Every run admits a kit only after each file
  the runtime reads matches its pin (the encoder and head shards, config
  and tokenizer against the card's digests and SHA-256s; `xray.safetensors`
  and `xray.json` against `SHA256SUMS`), its card decodes and re-encodes to
  the same bytes, and the model reproduces its pinned golden output to the
  bit. `redeye kit verify` additionally checks every line of `SHA256SUMS`
  and refuses a manifest that does not pin every runtime file. A kit that
  fails any step is refused, and nothing it holds is run. Pin the
  `SHA256SUMS` digest itself out of band (docs/MODELS.md lists it).
- **Policy files are hostile.** The TOML subset reader and the OpenAPPA
  import refuse what they don't understand, by name, and bound every count
  and length before they allocate.

Redeye fails closed: input it cannot judge is `unknown`, which enforce mode
refuses and watch mode flags.

What it does not do:

- **Redeye's current `PostToolUse` hook does not replace tool output.** It
  runs after the tool; a `block` reaches Claude as feedback beside the original
  result, and the hook restricts the session's later calls. Withholding a
  result before the model reads it needs `redeye mcp-proxy --mode enforce`.
- **The models flag; they do not decide alone.** Their cards say they are
  not qualified as a sole control. A clean scan is not a promise that the
  text is safe.
- **No network.** Redeye never fetches anything. Kits are downloaded by you
  and verified by `redeye kit verify`.
- **Unsafe code lives in one place**, `crates/simd/src/arch`, where every
  block has a `// SAFETY:` comment. Every other file forbids `unsafe`, and
  `crates/simd/tests/lints.rs` checks that.

Out of scope: someone who can already write files as your user or as root,
and an agent that ignores Redeye's verdict.
