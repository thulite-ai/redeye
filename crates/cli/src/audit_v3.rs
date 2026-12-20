//! Opt-in tamper-evident BLAKE3 hash-chained audit logs (`redeye-audit-v3`)
//! and offline verifier (`redeye audit verify`).
//!
//! Keeps `redeye-audit-v2` and [`crate::audit_v2::V2_KEYS`] completely
//! untouched. Each v3 JSONL line contains the exact 33 closed zero-text fields
//! in `V2_KEYS` order (with `"schema": "redeye-audit-v3"`), followed by:
//!
//! - `chain_seq`: `u64` strictly sequential from `1` (genesis)
//! - `prev_hash`: 64 lowercase hex chars (`00..00` for genesis)
//! - `entry_hash`: 64 lowercase hex chars, computed via framed BLAKE3
//!   (`DigestTag::AuditV3Chain`) over `chain_seq:u64le || prev_hash:32B ||
//!   canonical_json_of_33_non_chain_fields`.
//!
//! Concurrent hook/proxy writers serialize via an exclusive `File::lock()` on
//! a sibling `O_NOFOLLOW` regular `.chain.lock` file and maintain a 40-byte
//! sibling `.chain.tip` cache (`seq:u64le || hash:32B`). `verify_v3_log`
//! ignores `.chain.tip` and recomputes the entire chain from parsed JSONL
//! fields from genesis.

use std::fs::{self, File, OpenOptions};
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::{MetadataExt as _, OpenOptionsExt as _, PermissionsExt as _};

use redeye_core::wire::{DigestTag, tagged};

use crate::audit_v2::V2_KEYS;
use crate::json::{self, Value};

/// Schema identifier carried by every hash-chained v3 record.
pub(crate) const SCHEMA_V3: &str = "redeye-audit-v3";

/// Size of the binary `.chain.tip` cache (`chain_seq: u64le || hash: [u8; 32]`).
const TIP_LEN: usize = 40;

/// Maximum audit log size verified in one pass (64 MiB).
const MAX_VERIFY_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum tail window read when cross-checking `.chain.tip` against the log's final line.
const TAIL_CHECK_BYTES: u64 = 64 * 1024;

/// All-zero genesis `prev_hash`.
const GENESIS_PREV_HASH: [u8; 32] = [0_u8; 32];

/// Summary returned by [`verify_v3_log`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AuditVerifyReport {
    /// Total verified complete v3 records.
    pub records: u64,
    /// Final verified `chain_seq` (`0` for an empty log).
    pub final_chain_seq: u64,
    /// Final verified `entry_hash` (64 lowercase hex, or 64 zeros for empty log).
    pub final_entry_hash: String,
    /// Whether a single trailing partial line without `\n` was ignored.
    pub incomplete_tail_ignored: bool,
}

/// Parse an out-of-band expected tip specification `<decimal_seq>:<64_lowercase_hex>`.
///
/// # Errors
///
/// Refuses malformed syntax, non-decimal sequence numbers, or non-64-lowercase-hex hashes.
pub(crate) fn parse_expected_tip(spec: &str) -> Result<(u64, String), String> {
    let trimmed = spec.trim();
    let Some((seq_s, hash_s)) = trimmed.split_once(':') else {
        return Err("expected tip must have format `<chain_seq>:<64_lowercase_hex>`".to_owned());
    };
    if seq_s.is_empty() || !seq_s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "expected tip chain_seq `{seq_s}` must be unsigned decimal"
        ));
    }
    let seq = seq_s
        .parse::<u64>()
        .map_err(|_| format!("expected tip chain_seq `{seq_s}` overflows u64"))?;
    if hex_decode_32(hash_s).is_none() {
        return Err("expected tip entry_hash must be 64 lowercase hex characters".to_owned());
    }
    Ok((seq, hash_s.to_owned()))
}

/// Read an out-of-band expected tip file (`<chain_seq>:<64_lowercase_hex>`),
/// refusing symlinks, hardlinks, FIFOs, directories, and oversized files (`> 256` bytes).
///
/// # Errors
///
/// Refuses non-regular files, multi-link files, unreadable paths, or invalid tip syntax.
pub(crate) fn read_expected_tip_file(path: &Path) -> Result<(u64, String), String> {
    let buf = crate::kit::read_single_link_regular_bounded(path, "expected-tip file", 256)?;
    let text = core::str::from_utf8(&buf)
        .map_err(|_| format!("expected-tip file `{}` is not valid UTF-8", path.display()))?;
    parse_expected_tip(text)
}

fn hex_encode(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn hex_decode_32(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let mut out = [0_u8; 32];
    let bytes = s.as_bytes();
    for (idx, slot) in out.iter_mut().enumerate() {
        let hi = bytes.get(idx.checked_mul(2)?)?;
        let lo = bytes.get(idx.checked_mul(2)?.checked_add(1)?)?;
        let nibble = |c: u8| match c {
            b'0'..=b'9' => c.saturating_sub(b'0'),
            b'a'..=b'f' => c.saturating_sub(b'a').saturating_add(10),
            _ => 0,
        };
        *slot = (nibble(*hi) << 4) | nibble(*lo);
    }
    Some(out)
}

fn sibling_path(log_path: &Path, suffix: &str) -> PathBuf {
    let mut os = log_path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// Compute the framed BLAKE3 `entry_hash` over `chain_seq`, `prev_hash`, and
/// the canonical JSON object of the 33 non-chain fields in exact `V2_KEYS` order.
#[must_use]
pub(crate) fn compute_entry_hash(
    chain_seq: u64,
    prev_hash: &[u8; 32],
    non_chain_fields: &[(String, Value)],
) -> [u8; 32] {
    let body_json = Value::Object(non_chain_fields.to_vec()).to_json_string();
    let mut buf = Vec::with_capacity(40_usize.saturating_add(body_json.len()));
    buf.extend_from_slice(&chain_seq.to_le_bytes());
    buf.extend_from_slice(prev_hash);
    buf.extend_from_slice(body_json.as_bytes());
    tagged(DigestTag::AuditV3Chain, &buf)
}

/// Open a regular owner-only (`0600`) `O_NOFOLLOW` file; refuses symlinks, FIFOs,
/// device nodes, directories, and multi-link files.
#[allow(
    clippy::fn_params_excessive_bools,
    reason = "maps directly to OpenOptions mode flags"
)]
fn open_regular_0600(
    path: &Path,
    read: bool,
    write: bool,
    append: bool,
    create: bool,
    label: &str,
) -> Result<File, String> {
    if let Ok(md) = fs::symlink_metadata(path) {
        if md.file_type().is_symlink() {
            return Err(format!(
                "refusing {label} `{}`: it is a symbolic link",
                path.display()
            ));
        }
        if !md.is_file() {
            return Err(format!(
                "refusing {label} `{}`: v3 chaining requires a regular file",
                path.display()
            ));
        }
    }
    let mut opts = OpenOptions::new();
    opts.read(read).write(write).append(append).create(create);
    #[cfg(unix)]
    {
        opts.mode(0o600);
        crate::mcp_proxy::no_follow(&mut opts);
    }
    let file = opts
        .open(path)
        .map_err(|e| format!("cannot open {label} `{}`: {e}", path.display()))?;
    let md = file
        .metadata()
        .map_err(|e| format!("cannot inspect {label} `{}`: {e}", path.display()))?;
    if !md.is_file() {
        return Err(format!(
            "refusing {label} `{}`: not a regular file",
            path.display()
        ));
    }
    #[cfg(unix)]
    {
        if md.nlink() != 1 {
            return Err(format!(
                "refusing {label} `{}`: must be a single-link file",
                path.display()
            ));
        }
        if md.mode() & 0o777 != 0o600 {
            file.set_permissions(fs::Permissions::from_mode(0o600))
                .map_err(|e| format!("cannot tighten {label} `{}` to 0600: {e}", path.display()))?;
        }
    }
    Ok(file)
}

/// Extract the exact 33 non-chain fields in `V2_KEYS` order with `"schema"` set
/// to [`SCHEMA_V3`].
fn canonical_non_chain_from_v2(v2_record: Value) -> Result<Vec<(String, Value)>, String> {
    let Value::Object(entries) = v2_record else {
        return Err("v3 audit record input must be a JSON object".to_owned());
    };
    if entries.len() != V2_KEYS.len() {
        return Err(format!(
            "v3 audit record expected {} base fields, got {}",
            V2_KEYS.len(),
            entries.len()
        ));
    }
    let mut out = Vec::with_capacity(V2_KEYS.len());
    for (idx, expected_key) in V2_KEYS.iter().enumerate() {
        let Some((k, v)) = entries.get(idx) else {
            return Err("missing base audit field".to_owned());
        };
        if k != expected_key {
            return Err(format!(
                "unexpected v3 field order: got `{k}`, expected `{expected_key}`"
            ));
        }
        if idx == 0 {
            out.push(((*expected_key).to_owned(), Value::Str(SCHEMA_V3.to_owned())));
        } else {
            out.push((k.clone(), v.clone()));
        }
    }
    Ok(out)
}

fn read_tip(tip_file: &mut File) -> Result<Option<(u64, [u8; 32])>, String> {
    let len = tip_file
        .metadata()
        .map_err(|e| format!("cannot stat chain tip: {e}"))?
        .len();
    if len == 0 {
        return Ok(None);
    }
    if len != TIP_LEN as u64 {
        return Err(format!(
            "corrupt chain tip size ({len} bytes, expected {TIP_LEN})"
        ));
    }
    tip_file
        .seek(SeekFrom::Start(0))
        .map_err(|e| format!("cannot seek chain tip: {e}"))?;
    let mut buf = [0_u8; TIP_LEN];
    tip_file
        .read_exact(&mut buf)
        .map_err(|e| format!("cannot read chain tip: {e}"))?;
    let mut seq_b = [0_u8; 8];
    seq_b.copy_from_slice(&buf[..8]);
    let mut hash_b = [0_u8; 32];
    hash_b.copy_from_slice(&buf[8..40]);
    Ok(Some((u64::from_le_bytes(seq_b), hash_b)))
}

fn write_tip(tip_file: &mut File, seq: u64, hash: &[u8; 32], sync: bool) -> Result<(), String> {
    let mut buf = [0_u8; TIP_LEN];
    buf[..8].copy_from_slice(&seq.to_le_bytes());
    buf[8..40].copy_from_slice(hash);
    tip_file
        .seek(SeekFrom::Start(0))
        .map_err(|e| format!("cannot seek chain tip: {e}"))?;
    tip_file
        .set_len(0)
        .map_err(|e| format!("cannot truncate chain tip: {e}"))?;
    tip_file
        .write_all(&buf)
        .map_err(|e| format!("cannot write chain tip: {e}"))?;
    if sync {
        tip_file
            .sync_data()
            .map_err(|e| format!("cannot sync chain tip: {e}"))?;
    }
    Ok(())
}

/// Append one hash-chained `redeye-audit-v3` record under an exclusive sibling
/// file lock (`<log>.chain.lock`) and update `<log>.chain.tip`.
///
/// Inspect and cryptographically check the final newline-terminated JSONL line
/// of `log_file` so `.chain.tip` is always cross-checked against the log itself
/// under the exclusive lock.
#[allow(
    clippy::too_many_lines,
    reason = "parses and cryptographically verifies the final v3 record with explicit error contexts"
)]
fn read_last_complete_record(
    log_file: &mut File,
    log_path: &Path,
    log_len: u64,
) -> Result<(u64, [u8; 32]), String> {
    let read_start = log_len.saturating_sub(TAIL_CHECK_BYTES);
    log_file
        .seek(SeekFrom::Start(read_start))
        .map_err(|e| format!("cannot seek `{}`: {e}", log_path.display()))?;
    let mut tail = Vec::new();
    log_file
        .read_to_end(&mut tail)
        .map_err(|e| format!("cannot read tail of `{}`: {e}", log_path.display()))?;
    if !tail.ends_with(b"\n") {
        return Err(format!(
            "audit log `{}` ends with an incomplete line; refusing to append v3 record",
            log_path.display()
        ));
    }
    let without_nl = tail.get(..tail.len().saturating_sub(1)).unwrap_or(&[]);
    let line_bytes = match without_nl.iter().rposition(|&b| b == b'\n') {
        Some(pos) => without_nl.get(pos.saturating_add(1)..).unwrap_or(&[]),
        None if read_start == 0 => without_nl,
        None => {
            // Single final line exceeded 64 KiB tail window: fall back to full verify.
            let rep = verify_v3_log(log_path)?;
            if rep.incomplete_tail_ignored {
                return Err(format!(
                    "audit log `{}` ends with an incomplete line; refusing to append v3 record",
                    log_path.display()
                ));
            }
            let h = hex_decode_32(&rep.final_entry_hash)
                .ok_or_else(|| "internal tip decode failure".to_owned())?;
            return Ok((rep.final_chain_seq, h));
        }
    };
    let line = std::str::from_utf8(line_bytes)
        .map_err(|_| format!("last line of `{}` is not valid UTF-8", log_path.display()))?;
    let val = json::parse(line).map_err(|e| {
        format!(
            "last line of `{}` is invalid JSON: {e:?}",
            log_path.display()
        )
    })?;
    let Value::Object(entries) = val else {
        return Err(format!(
            "last line of `{}` must be a JSON object",
            log_path.display()
        ));
    };
    let expected_total = V2_KEYS.len().saturating_add(3);
    if entries.len() != expected_total {
        return Err(format!(
            "last line of `{}` has {} keys (expected {expected_total})",
            log_path.display(),
            entries.len()
        ));
    }
    let mut non_chain = Vec::with_capacity(V2_KEYS.len());
    for &req_key in &V2_KEYS {
        let mut found = None;
        for (k, v) in &entries {
            if k == req_key {
                if found.is_some() {
                    return Err(format!(
                        "last line of `{}` duplicates key `{req_key}`",
                        log_path.display()
                    ));
                }
                found = Some(v.clone());
            }
        }
        let Some(v) = found else {
            return Err(format!(
                "last line of `{}` missing key `{req_key}`",
                log_path.display()
            ));
        };
        if req_key == "schema" && v.as_str() != Some(SCHEMA_V3) {
            return Err(format!(
                "last line of `{}` is not `{SCHEMA_V3}`",
                log_path.display()
            ));
        }
        non_chain.push((req_key.to_owned(), v));
    }
    let find_req = |k: &str| entries.iter().find(|(ek, _)| ek == k).map(|(_, v)| v);
    let seq = find_req("chain_seq")
        .and_then(Value::as_u64)
        .filter(|&s| s >= 1)
        .ok_or_else(|| {
            format!(
                "last line of `{}` has invalid chain_seq",
                log_path.display()
            )
        })?;
    let prev_hash = find_req("prev_hash")
        .and_then(Value::as_str)
        .and_then(hex_decode_32)
        .ok_or_else(|| {
            format!(
                "last line of `{}` has invalid prev_hash",
                log_path.display()
            )
        })?;
    let entry_hash = find_req("entry_hash")
        .and_then(Value::as_str)
        .and_then(hex_decode_32)
        .ok_or_else(|| {
            format!(
                "last line of `{}` has invalid entry_hash",
                log_path.display()
            )
        })?;
    if compute_entry_hash(seq, &prev_hash, &non_chain) != entry_hash {
        return Err(format!(
            "last line of `{}` failed entry_hash check; refusing to extend tampered log",
            log_path.display()
        ));
    }
    Ok((seq, entry_hash))
}

/// # Errors
///
/// Refuses symlinks, non-regular files (such as FIFOs or `/dev/null`), corrupt
/// tips, or I/O failures. Never silently repairs a broken chain.
#[allow(
    clippy::too_many_lines,
    reason = "serialized lock-verify-append-tip critical section for hash-chained audit logs"
)]
pub(crate) fn append_v3_record(
    log_path: &Path,
    v2_record: Value,
    require_sync: bool,
) -> Result<(), String> {
    let lock_path = sibling_path(log_path, ".chain.lock");
    let tip_path = sibling_path(log_path, ".chain.tip");

    let lock_file = open_regular_0600(&lock_path, true, true, false, true, "audit chain lock")?;
    lock_file
        .lock()
        .map_err(|e| format!("cannot lock `{}`: {e}", lock_path.display()))?;

    let result = (|| -> Result<(), String> {
        let mut log_file = open_regular_0600(log_path, true, true, true, true, "v3 audit log")?;
        let log_len = log_file
            .metadata()
            .map_err(|e| format!("cannot inspect `{}`: {e}", log_path.display()))?
            .len();

        let mut tip_file =
            open_regular_0600(&tip_path, true, true, false, true, "audit chain tip")?;
        let tip_opt = read_tip(&mut tip_file)?;
        let (prev_seq, prev_hash) = if log_len == 0 {
            if let Some((seq, _)) = tip_opt
                && seq > 0
            {
                return Err(format!(
                    "chain tip `{}` reports seq={seq} but audit log `{}` is empty; refusing to fork",
                    tip_path.display(),
                    log_path.display()
                ));
            }
            (0_u64, GENESIS_PREV_HASH)
        } else {
            let (last_seq, last_hash) =
                read_last_complete_record(&mut log_file, log_path, log_len)?;
            match tip_opt {
                Some((seq, hash)) if seq == last_seq && hash == last_hash => (last_seq, last_hash),
                None => {
                    // Missing tip: verify entire log from genesis before adopting its tip.
                    let rep = verify_v3_log(log_path)?;
                    if rep.incomplete_tail_ignored {
                        return Err(format!(
                            "audit log `{}` ends with an incomplete line; refusing to append v3 record",
                            log_path.display()
                        ));
                    }
                    let h = hex_decode_32(&rep.final_entry_hash)
                        .ok_or_else(|| "internal tip decode failure".to_owned())?;
                    (rep.final_chain_seq, h)
                }
                Some((seq, _)) if seq.saturating_add(1) == last_seq => {
                    // Crash window between JSONL append and `.chain.tip` update:
                    // verify the full log from genesis; if completely valid, recover tip.
                    let rep = verify_v3_log(log_path)?;
                    if rep.incomplete_tail_ignored {
                        return Err(format!(
                            "audit log `{}` ends with an incomplete line; refusing to append v3 record",
                            log_path.display()
                        ));
                    }
                    let h = hex_decode_32(&rep.final_entry_hash)
                        .ok_or_else(|| "internal tip decode failure".to_owned())?;
                    (rep.final_chain_seq, h)
                }
                Some((seq, _)) => {
                    return Err(format!(
                        "chain tip `{}` (seq={seq}) disagrees with audit log `{}` (last_seq={last_seq}); refusing to fork",
                        tip_path.display(),
                        log_path.display()
                    ));
                }
            }
        };

        let chain_seq = prev_seq
            .checked_add(1)
            .ok_or_else(|| "v3 audit chain_seq overflow".to_owned())?;
        let non_chain = canonical_non_chain_from_v2(v2_record)?;
        let entry_hash = compute_entry_hash(chain_seq, &prev_hash, &non_chain);

        let mut full_fields = Vec::with_capacity(non_chain.len().saturating_add(3));
        full_fields.extend(non_chain);
        full_fields.push((
            "chain_seq".to_owned(),
            Value::Int(i64::try_from(chain_seq).map_err(|_| "chain_seq exceeds i64".to_owned())?),
        ));
        full_fields.push(("prev_hash".to_owned(), Value::Str(hex_encode(&prev_hash))));
        full_fields.push(("entry_hash".to_owned(), Value::Str(hex_encode(&entry_hash))));

        let mut line = Value::Object(full_fields).to_json_string();
        line.push('\n');
        log_file
            .write_all(line.as_bytes())
            .map_err(|e| format!("v3 audit write failed on `{}`: {e}", log_path.display()))?;
        if require_sync {
            log_file
                .sync_data()
                .map_err(|e| format!("v3 audit sync failed on `{}`: {e}", log_path.display()))?;
        }
        write_tip(&mut tip_file, chain_seq, &entry_hash, require_sync)?;
        Ok(())
    })();

    let _ = lock_file.unlock();
    result
}

/// Independently verify a `redeye-audit-v3` JSONL log from genesis.
///
/// Ignores any sibling `.chain.tip` cache and recomputes every `entry_hash`
/// from parsed JSON fields in exact `V2_KEYS` order. At most one trailing
/// partial line with no terminating `\n` is ignored as an incomplete write;
/// any schema error, gap, duplicate `chain_seq`, fork, or hash mismatch
/// fails closed at the exact 1-based line number.
///
/// # Errors
/// Read and parse an optional sibling `.chain.tip` cache safely (refusing
/// symlinks, hardlinks, FIFOs, devices, or malformed lengths). Returns
/// `Ok(None)` when `.chain.tip` does not exist or is empty.
///
/// # Errors
///
/// Refuses symlinked/hardlinked/non-regular `.chain.tip` or corrupt tip bytes.
pub(crate) fn read_sibling_tip_snapshot(log_path: &Path) -> Result<Option<(u64, String)>, String> {
    let tip_path = sibling_path(log_path, ".chain.tip");
    match fs::symlink_metadata(&tip_path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(format!(
                "cannot inspect chain tip `{}`: {e}",
                tip_path.display()
            ));
        }
        Ok(_) => {}
    }
    let buf = crate::kit::read_single_link_regular_bounded(&tip_path, "audit chain tip", TIP_LEN)?;
    if buf.is_empty() {
        return Ok(None);
    }
    if buf.len() != TIP_LEN {
        return Err(format!(
            "corrupt chain tip `{}`: expected {TIP_LEN} bytes, found {}",
            tip_path.display(),
            buf.len()
        ));
    }
    let mut seq_bytes = [0_u8; 8];
    let mut hash_bytes = [0_u8; 32];
    seq_bytes.copy_from_slice(buf.get(..8).ok_or_else(|| "corrupt chain tip".to_owned())?);
    hash_bytes.copy_from_slice(
        buf.get(8..40)
            .ok_or_else(|| "corrupt chain tip".to_owned())?,
    );
    Ok(Some((
        u64::from_le_bytes(seq_bytes),
        hex_encode(&hash_bytes),
    )))
}

/// Verify an already-read raw `redeye-audit-v3` log buffer from genesis to tip
/// without reopening the filesystem (eliminating split-read TOCTOU races).
///
/// # Errors
///
/// Returns an error naming the first failing line, truncation, or chain mismatch.
#[allow(
    clippy::too_many_lines,
    reason = "strict sequential genesis-to-tip verification of every v3 audit record"
)]
pub(crate) fn verify_v3_bytes(
    raw: &[u8],
    display_label: &str,
) -> Result<AuditVerifyReport, String> {
    if raw.is_empty() {
        return Ok(AuditVerifyReport {
            records: 0,
            final_chain_seq: 0,
            final_entry_hash: hex_encode(&GENESIS_PREV_HASH),
            incomplete_tail_ignored: false,
        });
    }

    let mut incomplete_tail_ignored = false;
    let complete_bytes = if raw.ends_with(b"\n") {
        raw
    } else {
        match raw.iter().rposition(|&b| b == b'\n') {
            Some(pos) => {
                incomplete_tail_ignored = true;
                raw.get(..=pos).unwrap_or(&[])
            }
            None => {
                return Err(format!(
                    "audit log `{display_label}` is non-empty with no complete newline-terminated v3 record"
                ));
            }
        }
    };

    let text = std::str::from_utf8(complete_bytes)
        .map_err(|_| format!("audit log `{display_label}` contains non-UTF-8 bytes"))?;

    let mut expected_seq = 1_u64;
    let mut expected_prev = GENESIS_PREV_HASH;
    let mut records = 0_u64;

    for (zero_idx, line) in text.split('\n').enumerate() {
        let line_no = zero_idx.saturating_add(1);
        if line.is_empty() {
            // Final trailing empty slice after terminating '\n'
            if zero_idx.saturating_add(1) == text.split('\n').count() {
                break;
            }
            return Err(format!(
                "line {line_no}: unexpected blank line inside v3 chain"
            ));
        }
        let val = json::parse(line).map_err(|e| format!("line {line_no}: invalid JSON: {e:?}"))?;
        let Value::Object(entries) = val else {
            return Err(format!("line {line_no}: record must be a JSON object"));
        };
        let expected_total = V2_KEYS.len().saturating_add(3);
        if entries.len() != expected_total {
            return Err(format!(
                "line {line_no}: expected {expected_total} keys, found {}",
                entries.len()
            ));
        }

        // Reconstruct non-chain fields strictly in V2_KEYS order (checking for duplicates/missing/extra).
        let mut non_chain = Vec::with_capacity(V2_KEYS.len());
        for &req_key in &V2_KEYS {
            let mut found = None;
            for (k, v) in &entries {
                if k == req_key {
                    if found.is_some() {
                        return Err(format!("line {line_no}: duplicate key `{req_key}`"));
                    }
                    found = Some(v.clone());
                }
            }
            let Some(v) = found else {
                return Err(format!("line {line_no}: missing required key `{req_key}`"));
            };
            non_chain.push((req_key.to_owned(), v));
        }

        if non_chain.first().and_then(|(_, v)| v.as_str()) != Some(SCHEMA_V3) {
            return Err(format!("line {line_no}: schema must be `{SCHEMA_V3}`"));
        }

        let get_unique = |name: &str| -> Result<&Value, String> {
            let mut found = None;
            for (k, v) in &entries {
                if k == name {
                    if found.is_some() {
                        return Err(format!("line {line_no}: duplicate key `{name}`"));
                    }
                    found = Some(v);
                }
            }
            found.ok_or_else(|| format!("line {line_no}: missing required key `{name}`"))
        };

        let seq_val = get_unique("chain_seq")?
            .as_u64()
            .ok_or_else(|| format!("line {line_no}: `chain_seq` must be a non-negative integer"))?;
        if seq_val != expected_seq {
            return Err(format!(
                "line {line_no}: chain_seq mismatch (got {seq_val}, expected {expected_seq})"
            ));
        }

        let prev_str = get_unique("prev_hash")?
            .as_str()
            .ok_or_else(|| format!("line {line_no}: `prev_hash` must be a 64-hex string"))?;
        let prev_bytes = hex_decode_32(prev_str)
            .ok_or_else(|| format!("line {line_no}: malformed `prev_hash`"))?;
        if prev_bytes != expected_prev {
            return Err(format!(
                "line {line_no}: prev_hash mismatch (chain fork or tampering detected)"
            ));
        }

        let entry_str = get_unique("entry_hash")?
            .as_str()
            .ok_or_else(|| format!("line {line_no}: `entry_hash` must be a 64-hex string"))?;
        let entry_bytes = hex_decode_32(entry_str)
            .ok_or_else(|| format!("line {line_no}: malformed `entry_hash`"))?;

        let recomputed = compute_entry_hash(seq_val, &prev_bytes, &non_chain);
        if recomputed != entry_bytes {
            return Err(format!(
                "line {line_no}: entry_hash mismatch (record tampered)"
            ));
        }

        expected_prev = entry_bytes;
        expected_seq = expected_seq
            .checked_add(1)
            .ok_or_else(|| "chain_seq overflow during verify".to_owned())?;
        records = records.saturating_add(1);
    }

    Ok(AuditVerifyReport {
        records,
        final_chain_seq: records,
        final_entry_hash: hex_encode(&expected_prev),
        incomplete_tail_ignored,
    })
}

/// Verify a `redeye-audit-v3` log file on disk from genesis to tip.
///
/// # Errors
///
/// Returns an error naming the first failing line or I/O defect.
pub(crate) fn verify_v3_log(log_path: &Path) -> Result<AuditVerifyReport, String> {
    let mut file = open_regular_0600_readonly(log_path)?;
    let len = file
        .metadata()
        .map_err(|e| format!("cannot stat `{}`: {e}", log_path.display()))?
        .len();
    if len > MAX_VERIFY_BYTES {
        return Err(format!(
            "audit log `{}` ({len} B) exceeds verify ceiling ({MAX_VERIFY_BYTES} B)",
            log_path.display()
        ));
    }
    let mut raw = Vec::new();
    file.read_to_end(&mut raw)
        .map_err(|e| format!("cannot read `{}`: {e}", log_path.display()))?;
    verify_v3_bytes(&raw, &log_path.display().to_string())
}

fn open_regular_0600_readonly(path: &Path) -> Result<File, String> {
    if let Ok(md) = fs::symlink_metadata(path) {
        if md.file_type().is_symlink() {
            return Err(format!(
                "refusing `{}`: it is a symbolic link",
                path.display()
            ));
        }
        if !md.is_file() {
            return Err(format!("refusing `{}`: not a regular file", path.display()));
        }
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    crate::mcp_proxy::no_follow(&mut opts);
    let file = opts
        .open(path)
        .map_err(|e| format!("cannot open `{}`: {e}", path.display()))?;
    if !file
        .metadata()
        .map_err(|e| format!("cannot inspect `{}`: {e}", path.display()))?
        .is_file()
    {
        return Err(format!("refusing `{}`: not a regular file", path.display()));
    }
    Ok(file)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::audit_v2::{AuditContext, EventFacts, HostKind, SCHEMA_V2, record};

    fn sample_v2(seq_ms: i64) -> Value {
        let policy = crate::policy::load_policy(crate::DEFAULT_POLICY_TOML).unwrap();
        let ctx = AuditContext::new(
            HostKind::McpStdio,
            &policy,
            None,
            Some("sess-1".to_owned()),
            0,
        );
        let v1 = vec![
            ("ts_unix_ms".to_owned(), Value::Int(seq_ms)),
            (
                "direction".to_owned(),
                Value::Str("client->server".to_owned()),
            ),
            ("mode".to_owned(), Value::Str("enforce".to_owned())),
            ("verdict".to_owned(), Value::Str("allow".to_owned())),
            (
                "tool".to_owned(),
                Value::Str("mcp/github/get_issue".to_owned()),
            ),
            ("bytes".to_owned(), Value::Int(128)),
            ("elapsed_us".to_owned(), Value::Int(42)),
        ];
        let v2 = record(&ctx, &v1, &EventFacts::default());
        assert_eq!(v2.get("schema").and_then(Value::as_str), Some(SCHEMA_V2));
        v2
    }

    fn temp_log(name: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        std::env::temp_dir().join(format!(
            "redeye-v3-{name}-{}-{nanos}.jsonl",
            std::process::id()
        ))
    }

    fn cleanup(p: &Path) {
        let _ = fs::remove_file(p);
        let _ = fs::remove_file(sibling_path(p, ".chain.lock"));
        let _ = fs::remove_file(sibling_path(p, ".chain.tip"));
    }

    #[test]
    fn appends_verifies_and_detects_tampering_and_partial_tail() {
        let log = temp_log("tamper");
        cleanup(&log);

        append_v3_record(&log, sample_v2(1_700_000_000_001), false).unwrap();
        append_v3_record(&log, sample_v2(1_700_000_000_002), false).unwrap();
        append_v3_record(&log, sample_v2(1_700_000_000_003), true).unwrap();

        let rep = verify_v3_log(&log).unwrap();
        assert_eq!(rep.records, 3);
        assert_eq!(rep.final_chain_seq, 3);
        assert!(!rep.incomplete_tail_ignored);
        assert_eq!(rep.final_entry_hash.len(), 64);

        // Appending one trailing partial line without '\n' is tolerated and flagged.
        {
            let mut f = OpenOptions::new().append(true).open(&log).unwrap();
            f.write_all(b"{\"schema\":\"redeye-audit-v3\",\"truncated")
                .unwrap();
        }
        let rep_partial = verify_v3_log(&log).unwrap();
        assert_eq!(rep_partial.records, 3);
        assert!(rep_partial.incomplete_tail_ignored);
        assert_eq!(rep_partial.final_entry_hash, rep.final_entry_hash);

        // Editing ts_unix_ms on line 2 breaks the chain at line 2.
        let raw = fs::read_to_string(&log).unwrap();
        let tampered = raw.replacen("1700000000002", "1700000000099", 1);
        fs::write(&log, tampered).unwrap();
        let err = verify_v3_log(&log).unwrap_err();
        assert!(
            err.contains("line 2") && err.contains("entry_hash mismatch"),
            "unexpected err: {err}"
        );

        cleanup(&log);
    }

    #[test]
    fn concurrent_writers_produce_one_valid_unforked_chain() {
        let log = temp_log("concurrent");
        cleanup(&log);

        let mut handles = Vec::new();
        for t in 0..4_i64 {
            let p = log.clone();
            handles.push(std::thread::spawn(move || {
                for j in 0..5_i64 {
                    append_v3_record(&p, sample_v2(1_700_000_000_000 + t * 100 + j), false)
                        .unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let rep = verify_v3_log(&log).unwrap();
        assert_eq!(rep.records, 20);
        assert_eq!(rep.final_chain_seq, 20);
        cleanup(&log);
    }

    #[test]
    fn refuses_newline_free_wiped_log_and_recovers_stale_tip_without_forking() {
        let log = temp_log("wipe-and-crash");
        cleanup(&log);

        // P0 #1: Non-empty newline-free replacement ("wiped") MUST refuse, never verify as 0 records!
        fs::write(&log, b"wiped").unwrap();
        let err = verify_v3_log(&log).unwrap_err();
        assert!(
            err.contains("no complete newline-terminated"),
            "unexpected err: {err}"
        );
        cleanup(&log);

        // P1 #4: Simulate crash right after appending seq=2 before `.chain.tip` updated from seq=1.
        append_v3_record(&log, sample_v2(1_700_000_000_001), false).unwrap();
        let tip_path = sibling_path(&log, ".chain.tip");
        let saved_tip_seq1 = fs::read(&tip_path).unwrap();
        append_v3_record(&log, sample_v2(1_700_000_000_002), false).unwrap();
        // Roll `.chain.tip` back to seq=1 to reproduce a crash between log write and tip write.
        fs::write(&tip_path, &saved_tip_seq1).unwrap();
        // Next append must detect stale tip (seq=1 vs log last_seq=2), verify chain, and write seq=3 cleanly!
        append_v3_record(&log, sample_v2(1_700_000_000_003), false).unwrap();
        let rep = verify_v3_log(&log).unwrap();
        assert_eq!(rep.records, 3);
        assert_eq!(rep.final_chain_seq, 3);

        // Truncating the log behind the tip (tip seq=3, log only seq=1) must REFUSE to fork!
        let all_lines = fs::read_to_string(&log).unwrap();
        let first_line = format!("{}\n", all_lines.lines().next().unwrap());
        fs::write(&log, first_line).unwrap();
        let fork_err = append_v3_record(&log, sample_v2(1_700_000_000_004), false).unwrap_err();
        assert!(
            fork_err.contains("disagrees with audit log"),
            "unexpected err: {fork_err}"
        );

        cleanup(&log);
    }

    #[test]
    fn expected_tip_parsing_and_file_symlink_refusal() -> Result<(), Box<dyn std::error::Error>> {
        let valid_hash = "a".repeat(64);
        let (seq, h) = parse_expected_tip(&format!("42:{valid_hash}\n"))?;
        assert_eq!(seq, 42);
        assert_eq!(h, valid_hash);

        assert!(parse_expected_tip("not-a-tip").is_err());
        assert!(parse_expected_tip(&format!("abc:{valid_hash}")).is_err());
        assert!(parse_expected_tip("1:short").is_err());
        assert!(parse_expected_tip(&format!("1:{}", "A".repeat(64))).is_err());

        let tip_file = temp_log("expected-tip.txt");
        let _ = fs::remove_file(&tip_file);
        fs::write(&tip_file, format!("7:{valid_hash}\n"))?;
        let (fseq, fh) = read_expected_tip_file(&tip_file)?;
        assert_eq!(fseq, 7);
        assert_eq!(fh, valid_hash);

        #[cfg(unix)]
        {
            let link_path = temp_log("expected-tip-symlink.txt");
            let _ = fs::remove_file(&link_path);
            std::os::unix::fs::symlink(&tip_file, &link_path)?;
            let err = read_expected_tip_file(&link_path).err().unwrap_or_default();
            assert!(err.contains("regular file"), "unexpected err: {err}");
            let _ = fs::remove_file(&link_path);

            let hard_path = temp_log("expected-tip-hardlink.txt");
            let _ = fs::remove_file(&hard_path);
            fs::hard_link(&tip_file, &hard_path)?;
            let err = read_expected_tip_file(&tip_file).err().unwrap_or_default();
            assert!(err.contains("single-link"), "unexpected err: {err}");
            let _ = fs::remove_file(&hard_path);
        }

        let _ = fs::remove_file(&tip_file);
        Ok(())
    }
}
