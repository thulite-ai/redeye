# Redeye

Redeye is a pure-Rust, `no_std`, zero-dependency firewall for AI-agent tool
traffic. It runs a bounded de-obfuscation pre-pass, a built-in outbound-DLP
sanitizer and an OpenAPPA-subset information-flow policy engine. Optionally
it runs fine-tuned open-weight encoder classifiers (`UltraBERT` 150M and
380M bases, Apache-2.0) on an exact Q8 runtime whose SIMD backends are
bit-identical to its scalar reference.

**Status: under construction.** This tree holds the complete policy core
and the interfaces of the other crates; the tokenizer, the encoder runtime,
the SIMD backends and the command line are being ported into them.

| Crate | What it holds | State |
|---|---|---|
| `redeye-core` | labels and their join, flow algebra, policy IR, OpenAPPA import, evaluator, DLP sanitizer, wire codecs, the pre-pass and its raw-byte offset map, BLAKE3 and SHA-256, every bound | complete |
| `redeye-text` | the `UltraBERT` and `ModernBERT` tokenizers | interface |
| `redeye-model` | the encoder runtime; the exact Q8 seam (`Q8Kernels`, `ScalarQ8`) | Q8 seam complete, rest interface |
| `redeye-simd` | AVX2, AVX-512, VNNI and NEON Q8 backends | interface (scalar only) |
| `redeye` | the `redeye` binary: `scan`, `xray`, `mcp-proxy`, `hook`, `bench` | interface |

## Building

```sh
cargo build --release
cargo test --workspace
```

The toolchain is pinned in `rust-toolchain.toml`. There are no
dependencies to download.

## Licence

MIT OR Apache-2.0, at your option. See `NOTICE` for the models and the
third-party data this project credits.
