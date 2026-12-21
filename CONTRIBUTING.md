# Contributing

Thanks for looking. A few rules keep this codebase the way it is.

## The rules

1. **No dependencies.** The workspace is five crates and nothing else.
   `sh scripts/check-zero-deps.sh` must pass. If you need something a crate
   would give you, write the small piece you need.
2. **Unsafe only in `crates/simd/src/arch`**, and every `unsafe` block gets
   a `// SAFETY:` comment saying why it holds. `crates/simd/tests/lints.rs`
   reads every `.rs` file of the five crates (`src/`, `tests/`,
   `examples/`, `benches/`, `build.rs`) as code, comments and literals
   aside, and fails on an `unsafe` or a loosened `unsafe_code` lint outside
   `src/arch`, or on a file it can't read.
3. **Fail closed.** Code that reads tool text, a policy, a kit or a request
   refuses what it doesn't understand instead of guessing. Every buffer and
   count has a bound in `crates/core/src/bounds.rs`.
4. **Exact means exact.** A SIMD backend must give the scalar reference's
   output bits, every one. Digests and goldens are frozen by tests; a change
   that moves one is a new version, never an edit.
5. **`redeye-core`, `redeye-text` and `redeye-model` stay `no_std`.**
   `cargo build --target x86_64-unknown-none -p redeye-core` must pass.
6. **Every change keeps `cargo fmt`, `cargo clippy -D warnings` and the
   tests clean.**

## Checks to run

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
sh scripts/check-zero-deps.sh
sh scripts/leak-scan.sh
```

`leak-scan.sh` holds generic checks only; point `REDEYE_LEAK_EXTRA` at a
pattern file kept outside the repository to scan the tree for names of
your own.

Note on daemon tests: `redeye daemon` refuses world-writable directories
(such as `/tmp`) and Unix socket paths exceeding `SUN_LEN`, so keep your
checkout and `CARGO_TARGET_DIR` under an owner-only (`0700`-parent) short
path when running `cargo test --workspace`.

## Licence

Redeye is MIT OR Apache-2.0. By sending a change you agree it's licensed
the same way.
