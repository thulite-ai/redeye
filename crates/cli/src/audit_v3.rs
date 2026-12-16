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

/// All-zero genesis `prev_hash`.
const GENESIS_PREV_HASH: [u8; 32] = [0_u8; 32];

/// `O_NOFOLLOW` flag for this platform (zero external crates).
#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64"
    )
))]
const O_NOFOLLOW: i32 = 0o100_000;
#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    not(any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64"
    ))
))]
const O_NOFOLLOW: i32 = 0o400_000;
#[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
const O_NOFOLLOW: i32 = 0x100;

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
            return Err(format!("refusing {label} `{}`: it is a symbolic link", path.display()));
        }
        if !md.is_file() {
            return Err(format!("refusing {label} `{}`: v3 chaining requires a regular file", path.display()));
        }
    }
    let mut opts = OpenOptions::new();
    opts.read(read).write(write).append(append).create(create);
    #[cfg(unix)]
    {
        opts.mode(0o600).custom_flags(O_NOFOLLOW);
    }
    let file = opts
        .open(path)
        .map_err(|e| format!("cannot open {label} `{}`: {e}", path.display()))?;
    let md = file
        .metadata()
        .map_err(|e| format!("cannot inspect {label} `{}`: {e}", path.display()))?;
    if !md.is_file() {
        return Err(format!("refusing {label} `{}`: not a regular file", path.display()));
    }
    #[cfg(unix)]
    {
        if md.nlink() != 1 {
            return Err(format!("refusing {label} `{}`: must be a single-link file", path.display()));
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
            return Err(format!("unexpected v3 field order: got `{k}`, expected `{expected_key}`"));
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
        return Err(format!("corrupt chain tip size ({len} bytes, expected {TIP_LEN})"));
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
/// # Errors
///
/// Refuses symlinks, non-regular files (such as FIFOs or `/dev/null`), corrupt
/// tips, or I/O failures. Never silently repairs a broken chain.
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

        let mut tip_file = open_regular_0600(&tip_path, true, true, false, true, "audit chain tip")?;
        let (prev_seq, prev_hash) = match read_tip(&mut tip_file)? {
            Some((seq, hash)) => {
                if log_len == 0 && seq > 0 {
                    return Err(format!(
                        "chain tip `{}` reports seq={seq} but audit log `{}` is empty; refusing to fork",
                        tip_path.display(),
                        log_path.display()
                    ));
                }
                (seq, hash)
            }
            None => {
                if log_len == 0 {
                    (0_u64, GENESIS_PREV_HASH)
                } else {
                    // Recover tip strictly by full verification of existing log; never guess.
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
///
/// Returns an error naming the first failing line or I/O defect.
#[allow(
    clippy::too_many_lines,
    reason = "strict sequential genesis-to-tip verification of every v3 audit record"
)]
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
        &raw[..]
    } else {
        incomplete_tail_ignored = true;
        match raw.iter().rposition(|&b| b == b'\n') {
            Some(pos) => raw.get(..=pos).unwrap_or(&[]),
            None => &[],
        }
    };

    let text = std::str::from_utf8(complete_bytes)
        .map_err(|_| format!("audit log `{}` contains non-UTF-8 bytes", log_path.display()))?;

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
            return Err(format!("line {line_no}: unexpected blank line inside v3 chain"));
        }
        let val = json::parse(line)
            .map_err(|e| format!("line {line_no}: invalid JSON: {e:?}"))?;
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

fn open_regular_0600_readonly(path: &Path) -> Result<File, String> {
    if let Ok(md) = fs::symlink_metadata(path) {
        if md.file_type().is_symlink() {
            return Err(format!("refusing `{}`: it is a symbolic link", path.display()));
        }
        if !md.is_file() {
            return Err(format!("refusing `{}`: not a regular file", path.display()));
        }
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        opts.custom_flags(O_NOFOLLOW);
    }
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
            ("direction".to_owned(), Value::Str("client->server".to_owned())),
            ("mode".to_owned(), Value::Str("enforce".to_owned())),
            ("verdict".to_owned(), Value::Str("allow".to_owned())),
            ("tool".to_owned(), Value::Str("mcp/github/get_issue".to_owned())),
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
        std::env::temp_dir().join(format!("redeye-v3-{name}-{}-{nanos}.jsonl", std::process::id()))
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
            f.write_all(b"{\"schema\":\"redeye-audit-v3\",\"truncated").unwrap();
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
        assert!(err.contains("line 2") && err.contains("entry_hash mismatch"), "unexpected err: {err}");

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
}
