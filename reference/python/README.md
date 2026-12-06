# Python Reference & Table Generators (Stdlib Only)

These standalone Python scripts (standard library only, zero external packages) reproduce Redeye's pinned tables and reference pre-passes:

- `unicode_tables.py` — generates `crates/text/src/unicode_data.rs` from Python's pinned Unicode 16.0.0 `unicodedata` module and computes its SHA-256 identity digest.
- `nfkc_tables.py` — generates `crates/text/src/nfkc_data.rs` (canonical combining classes, compatibility decompositions, and canonical composition pairs) for Unicode 16.0.0 NFKC normalization.
- `sanitize.py` — reference Python implementation of `Prepass::Boundary` and `Prepass::DecodeV4` (`sanitize_boundary` / `decode_boundary`).
- `sanitize_v5.py` — reference Python implementation of `Prepass::DecodeV5` (`decode_boundary_v5`, bounded two-level Base64/hex prose view footer).
