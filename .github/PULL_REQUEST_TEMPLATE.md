## Summary

<!-- Briefly describe what changed and why. -->

## Verification

- [ ] `cargo fmt --all --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo test --workspace`
- [ ] `sh scripts/check-zero-deps.sh`
- [ ] `sh scripts/leak-scan.sh`
- [ ] No new `unsafe` outside `crates/simd/src/arch/`
