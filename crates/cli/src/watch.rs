//! Zero-dependency live Thulite cyber-defense cockpit (`redeye watch --audit PATH`).
//!
//! Tails a closed zero-text `redeye-audit-v3` (or `v2`) JSONL log, verifies the
//! BLAKE3 hash chain from genesis on every refresh (flagging any tamper or
//! `.chain.tip` divergence immediately), computes live verdict and latency
//! percentiles, and renders a sanitized ANSI terminal dashboard or JSON snapshot.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{self, Write as _};
use std::path::Path;
use std::thread;
use std::time::Duration;

use crate::audit_v2::SCHEMA_V2;
use crate::audit_v3::{self, SCHEMA_V3};
use crate::json::{self, Value};
use crate::kit::read_single_link_regular_bounded;

/// Maximum audit log size loaded per cockpit refresh (64 MiB, matches `audit_v3`).
const MAX_WATCH_BYTES: usize = 64 * 1024 * 1024;

/// Default tail window of recent events displayed.
pub(crate) const DEFAULT_TAIL: usize = 15;

/// Maximum tail window accepted by `--tail`.
pub(crate) const MAX_TAIL: usize = 200;

/// Default poll interval in milliseconds.
pub(crate) const DEFAULT_INTERVAL_MS: u64 = 500;

/// Minimum poll interval in milliseconds.
pub(crate) const MIN_INTERVAL_MS: u64 = 100;

/// Maximum poll interval in milliseconds.
pub(crate) const MAX_INTERVAL_MS: u64 = 60_000;

/// Options controlling `redeye watch`.
#[derive(Clone, Debug)]
pub(crate) struct WatchOptions {
    pub audit_path: std::path::PathBuf,
    pub tail: usize,
    pub interval_ms: u64,
    pub once: bool,
    pub as_json: bool,
    pub ansi: bool,
}

/// Chain verification state for a single watch snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ChainStatus {
    /// Empty log (`0` records); awaiting first event.
    Empty,
    /// Full `redeye-audit-v3` BLAKE3 hash chain verified from genesis.
    VerifiedV3 {
        records: u64,
        final_seq: u64,
        final_hash: String,
        incomplete_tail_ignored: bool,
    },
    /// Legacy `redeye-audit-v2` (zero-text, no hash chain).
    UnverifiedV2 { records: u64 },
    /// Hash chain failure, truncation, schema mix, or tampering detected.
    Tampered { reason: String },
}

/// Sanitized recent event row extracted from one closed JSONL record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WatchEvent {
    pub seq: u64,
    pub host: String,
    pub event_kind: String,
    pub verdict: String,
    pub tool: String,
    pub trust_after: String,
    pub triggers: String,
    pub elapsed_us: u64,
    pub reason: String,
}

/// Snapshot computed from a single safe read of the audit log.
#[derive(Clone, Debug)]
pub(crate) struct WatchSnapshot {
    pub chain: ChainStatus,
    pub total_events: u64,
    pub counts_by_verdict: BTreeMap<String, u64>,
    pub counts_by_host: BTreeMap<String, u64>,
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    pub max_us: u64,
    pub recent: Vec<WatchEvent>,
}

/// Strip ASCII/C1 control characters and Unicode bidi overrides so no log field
/// can inject ANSI escapes or spoof terminal directionality.
#[must_use]
pub(crate) fn sanitize_terminal_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        let code = u32::from(ch);
        let is_ctrl = ch.is_control()
            || matches!(
                code,
                0x200E..=0x200F | 0x202A..=0x202E | 0x2066..=0x2069 | 0x061C
            );
        if !is_ctrl {
            out.push(ch);
        }
    }
    out
}

fn percentile_sorted(sorted: &[u64], num: usize, den: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = sorted
        .len()
        .saturating_sub(1)
        .saturating_mul(num)
        .checked_div(den)
        .unwrap_or(0);
    sorted.get(idx).copied().unwrap_or(0)
}

fn parse_event(obj: &Value, fallback_seq: u64) -> WatchEvent {
    let get_str = |k: &str| {
        obj.get(k)
            .and_then(Value::as_str)
            .map(sanitize_terminal_text)
            .unwrap_or_default()
    };
    let seq = obj
        .get("chain_seq")
        .or_else(|| obj.get("event_seq"))
        .and_then(Value::as_u64)
        .unwrap_or(fallback_seq);
    let host = {
        let s = get_str("host_kind");
        if s.is_empty() { "-".to_owned() } else { s }
    };
    let event_kind = {
        let s = get_str("event_kind");
        if s.is_empty() { "-".to_owned() } else { s }
    };
    let verdict = {
        let s = get_str("verdict_code");
        if s.is_empty() {
            let v1 = get_str("verdict");
            if v1.is_empty() {
                "unknown".to_owned()
            } else {
                v1
            }
        } else {
            s
        }
    };
    let tool = {
        let s = get_str("tool_id");
        if s.is_empty() {
            let t1 = get_str("tool");
            if t1.is_empty() { "-".to_owned() } else { t1 }
        } else {
            s
        }
    };
    let trust_after = {
        let s = get_str("trust_after");
        if s.is_empty() { "-".to_owned() } else { s }
    };
    let triggers = match obj.get("triggers") {
        Some(Value::Array(arr)) if !arr.is_empty() => arr
            .iter()
            .filter_map(Value::as_str)
            .map(sanitize_terminal_text)
            .collect::<Vec<_>>()
            .join(","),
        _ => "-".to_owned(),
    };
    let elapsed_us = obj.get("elapsed_us").and_then(Value::as_u64).unwrap_or(0);
    let reason = {
        let s = get_str("reason");
        if s.is_empty() { "-".to_owned() } else { s }
    };
    WatchEvent {
        seq,
        host,
        event_kind,
        verdict,
        tool,
        trust_after,
        triggers,
        elapsed_us,
        reason,
    }
}

/// Safely read and verify an audit log snapshot.
///
/// # Errors
///
/// Refuses symlinks, hardlinks, FIFOs, devices, directories, oversized logs,
/// unreadable paths, or invalid UTF-8.
#[allow(
    clippy::too_many_lines,
    reason = "single bounded read, v2/v3 schema detection, BLAKE3 chain check, and percentile aggregation"
)]
pub(crate) fn load_snapshot(path: &Path, tail: usize) -> Result<WatchSnapshot, String> {
    let raw = read_single_link_regular_bounded(path, "audit log", MAX_WATCH_BYTES)?;
    let text = core::str::from_utf8(&raw)
        .map_err(|_| format!("audit log `{}` is not valid UTF-8", path.display()))?;

    let mut counts_by_verdict: BTreeMap<String, u64> = BTreeMap::new();
    let mut counts_by_host: BTreeMap<String, u64> = BTreeMap::new();
    let mut latencies: Vec<u64> = Vec::new();
    let mut all_events: Vec<WatchEvent> = Vec::new();
    let mut saw_v3 = false;
    let mut saw_v2 = false;
    let mut saw_other = false;

    if text.is_empty() {
        return Ok(WatchSnapshot {
            chain: ChainStatus::Empty,
            total_events: 0,
            counts_by_verdict,
            counts_by_host,
            p50_us: 0,
            p95_us: 0,
            p99_us: 0,
            max_us: 0,
            recent: Vec::new(),
        });
    }

    let complete_part = match text.rfind('\n') {
        Some(pos) => &text[..pos],
        None => "",
    };

    let mut line_idx = 0_u64;
    for raw_line in complete_part.split('\n') {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        line_idx = line_idx.saturating_add(1);
        if let Ok(val) = json::parse(line) {
            match val.get("schema").and_then(Value::as_str) {
                Some(SCHEMA_V3) => saw_v3 = true,
                Some(SCHEMA_V2) => saw_v2 = true,
                _ => saw_other = true,
            }
            let ev = parse_event(&val, line_idx);
            let vc = counts_by_verdict.entry(ev.verdict.clone()).or_insert(0);
            *vc = vc.saturating_add(1);
            let hc = counts_by_host.entry(ev.host.clone()).or_insert(0);
            *hc = hc.saturating_add(1);
            latencies.push(ev.elapsed_us);
            all_events.push(ev);
        } else {
            // Keep counting malformed lines; v3 verification below will flag tamper.
            saw_v3 = true;
        }
    }

    let label = path.display().to_string();
    let chain = if saw_v3 || (!saw_v2 && !saw_other) {
        // Verify the EXACT in-memory byte snapshot we just parsed (zero TOCTOU split-read).
        match audit_v3::verify_v3_bytes(&raw, &label) {
            Ok(rep) => {
                let displayed_count = u64::try_from(all_events.len()).unwrap_or(u64::MAX);
                if displayed_count == rep.records {
                    match audit_v3::read_sibling_tip_snapshot(path) {
                        Ok(Some((tip_seq, tip_hash)))
                            if tip_seq != rep.final_chain_seq
                                || tip_hash != rep.final_entry_hash =>
                        {
                            ChainStatus::Tampered {
                                reason: sanitize_terminal_text(&format!(
                                    "sibling .chain.tip (seq #{tip_seq}, {tip_hash}) disagrees with verified v3 log tip (seq #{}, {})",
                                    rep.final_chain_seq, rep.final_entry_hash
                                )),
                            }
                        }
                        Err(tip_err) => ChainStatus::Tampered {
                            reason: sanitize_terminal_text(&tip_err),
                        },
                        Ok(_) => ChainStatus::VerifiedV3 {
                            records: rep.records,
                            final_seq: rep.final_chain_seq,
                            final_hash: rep.final_entry_hash,
                            incomplete_tail_ignored: rep.incomplete_tail_ignored,
                        },
                    }
                } else {
                    ChainStatus::Tampered {
                        reason: format!(
                            "parsed event count ({displayed_count}) disagrees with verified v3 chain ({})",
                            rep.records
                        ),
                    }
                }
            }
            Err(reason) => ChainStatus::Tampered {
                reason: sanitize_terminal_text(&reason),
            },
        }
    } else if saw_v2 && !saw_other {
        ChainStatus::UnverifiedV2 {
            records: u64::try_from(all_events.len()).unwrap_or(u64::MAX),
        }
    } else {
        ChainStatus::Tampered {
            reason: "mixed or non-closed audit schema lines detected".to_owned(),
        }
    };

    latencies.sort_unstable();
    let p50_us = percentile_sorted(&latencies, 50, 100);
    let p95_us = percentile_sorted(&latencies, 95, 100);
    let p99_us = percentile_sorted(&latencies, 99, 100);
    let max_us = latencies.last().copied().unwrap_or(0);

    let keep = tail.clamp(1, MAX_TAIL);
    let start = all_events.len().saturating_sub(keep);
    let recent = all_events.split_off(start);

    Ok(WatchSnapshot {
        chain,
        total_events: u64::try_from(latencies.len()).unwrap_or(u64::MAX),
        counts_by_verdict,
        counts_by_host,
        p50_us,
        p95_us,
        p99_us,
        max_us,
        recent,
    })
}

/// Convert a [`WatchSnapshot`] into structured machine-readable JSON.
#[must_use]
#[allow(
    clippy::too_many_lines,
    reason = "single flat structured JSON serialization of watch telemetry"
)]
pub(crate) fn snapshot_to_json(path: &Path, snap: &WatchSnapshot) -> Value {
    let (chain_state, chain_verified, chain_seq, chain_hash, tamper_reason) = match &snap.chain {
        ChainStatus::Empty => ("empty", true, 0_u64, String::new(), None),
        ChainStatus::VerifiedV3 {
            final_seq,
            final_hash,
            ..
        } => ("verified_v3", true, *final_seq, final_hash.clone(), None),
        ChainStatus::UnverifiedV2 { .. } => ("unverified_v2", false, 0_u64, String::new(), None),
        ChainStatus::Tampered { reason } => (
            "tampered",
            false,
            0_u64,
            String::new(),
            Some(reason.as_str()),
        ),
    };
    let verdict_obj = Value::Object(
        snap.counts_by_verdict
            .iter()
            .map(|(k, v)| (k.clone(), Value::Int(i64::try_from(*v).unwrap_or(i64::MAX))))
            .collect(),
    );
    let host_obj = Value::Object(
        snap.counts_by_host
            .iter()
            .map(|(k, v)| (k.clone(), Value::Int(i64::try_from(*v).unwrap_or(i64::MAX))))
            .collect(),
    );
    let recent_arr: Vec<Value> = snap
        .recent
        .iter()
        .map(|ev| {
            Value::Object(vec![
                (
                    "seq".to_owned(),
                    Value::Int(i64::try_from(ev.seq).unwrap_or(i64::MAX)),
                ),
                ("host".to_owned(), Value::Str(ev.host.clone())),
                ("event_kind".to_owned(), Value::Str(ev.event_kind.clone())),
                ("verdict".to_owned(), Value::Str(ev.verdict.clone())),
                ("tool".to_owned(), Value::Str(ev.tool.clone())),
                ("trust_after".to_owned(), Value::Str(ev.trust_after.clone())),
                ("triggers".to_owned(), Value::Str(ev.triggers.clone())),
                (
                    "elapsed_us".to_owned(),
                    Value::Int(i64::try_from(ev.elapsed_us).unwrap_or(i64::MAX)),
                ),
                ("reason".to_owned(), Value::Str(ev.reason.clone())),
            ])
        })
        .collect();

    Value::Object(vec![
        (
            "version".to_owned(),
            Value::Str(env!("CARGO_PKG_VERSION").to_owned()),
        ),
        (
            "audit_path".to_owned(),
            Value::Str(sanitize_terminal_text(&path.display().to_string())),
        ),
        ("chain_state".to_owned(), Value::Str(chain_state.to_owned())),
        ("chain_verified".to_owned(), Value::Bool(chain_verified)),
        (
            "chain_seq".to_owned(),
            Value::Int(i64::try_from(chain_seq).unwrap_or(i64::MAX)),
        ),
        (
            "final_entry_hash".to_owned(),
            if chain_hash.is_empty() {
                Value::Null
            } else {
                Value::Str(chain_hash)
            },
        ),
        (
            "tamper_reason".to_owned(),
            tamper_reason.map_or(Value::Null, |r| Value::Str(r.to_owned())),
        ),
        (
            "total_events".to_owned(),
            Value::Int(i64::try_from(snap.total_events).unwrap_or(i64::MAX)),
        ),
        ("counts_by_verdict".to_owned(), verdict_obj),
        ("counts_by_host".to_owned(), host_obj),
        (
            "p50_us".to_owned(),
            Value::Int(i64::try_from(snap.p50_us).unwrap_or(i64::MAX)),
        ),
        (
            "p95_us".to_owned(),
            Value::Int(i64::try_from(snap.p95_us).unwrap_or(i64::MAX)),
        ),
        (
            "p99_us".to_owned(),
            Value::Int(i64::try_from(snap.p99_us).unwrap_or(i64::MAX)),
        ),
        (
            "max_us".to_owned(),
            Value::Int(i64::try_from(snap.max_us).unwrap_or(i64::MAX)),
        ),
        ("recent".to_owned(), Value::Array(recent_arr)),
    ])
}

fn format_us_as_ms(us: u64) -> String {
    #[allow(
        clippy::integer_division,
        reason = "exact fixed-point microsecond-to-millisecond formatting"
    )]
    let whole_ms = us / 1_000;
    #[allow(
        clippy::integer_division,
        reason = "exact fixed-point hundredths of a millisecond"
    )]
    let frac_hundredths = (us % 1_000) / 10;
    format!("{whole_ms}.{frac_hundredths:02}")
}

fn truncate_col(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (idx, ch) in s.chars().enumerate() {
        if idx >= max_chars {
            if max_chars > 1 {
                out.pop();
                out.push('~');
            }
            break;
        }
        out.push(ch);
    }
    out
}

/// Render a Thulite-styled ANSI (or plain text) frame of a [`WatchSnapshot`].
#[must_use]
#[allow(
    clippy::too_many_lines,
    reason = "single formatted cockpit frame with header, chain badge, metrics, and table"
)]
pub(crate) fn render_frame(path: &Path, snap: &WatchSnapshot, ansi: bool) -> String {
    let rose = if ansi { "\x1b[1;38;2;234;115;152m" } else { "" };
    let green = if ansi { "\x1b[1;38;2;82;214;154m" } else { "" };
    let amber = if ansi { "\x1b[1;38;2;242;184;75m" } else { "" };
    let crimson = if ansi { "\x1b[1;38;2;242;92;120m" } else { "" };
    let dim = if ansi { "\x1b[38;2;148;148;148m" } else { "" };
    let bold = if ansi { "\x1b[1m" } else { "" };
    let reset = if ansi { "\x1b[0m" } else { "" };

    let mut out = String::with_capacity(2048);
    let safe_path = sanitize_terminal_text(&path.display().to_string());
    let _ = writeln!(
        out,
        "{rose}REDEYE WATCH{reset} {dim}// zero-trust audit cockpit · v{}{reset}",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(out, "{dim}log:{reset} {bold}{safe_path}{reset}");

    match &snap.chain {
        ChainStatus::Empty => {
            let _ = writeln!(
                out,
                "{dim}chain:{reset} {amber}EMPTY{reset} {dim}(0 records · awaiting events){reset}"
            );
        }
        ChainStatus::VerifiedV3 {
            records,
            final_seq,
            final_hash,
            incomplete_tail_ignored,
        } => {
            let short_hash: String = final_hash.chars().take(16).collect();
            let tail_note = if *incomplete_tail_ignored {
                " · partial tail ignored"
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "{dim}chain:{reset} {green}VERIFIED BLAKE3 v3{reset} · {records} records · seq #{final_seq} · tip {short_hash}…{tail_note}"
            );
        }
        ChainStatus::UnverifiedV2 { records } => {
            let _ = writeln!(
                out,
                "{dim}chain:{reset} {amber}UNVERIFIED v2{reset} · {records} records {dim}(use --audit-schema v3 for BLAKE3 chain){reset}"
            );
        }
        ChainStatus::Tampered { reason } => {
            let _ = writeln!(
                out,
                "{crimson}!!! CHAIN TAMPER ALERT !!!{reset} {crimson}{reason}{reset}"
            );
        }
    }

    let allow = snap.counts_by_verdict.get("allow").copied().unwrap_or(0);
    let ask = snap.counts_by_verdict.get("ask").copied().unwrap_or(0);
    let deny = snap.counts_by_verdict.get("deny").copied().unwrap_or(0);
    let flagged = snap
        .counts_by_verdict
        .get("flagged")
        .copied()
        .unwrap_or(0)
        .saturating_add(snap.counts_by_verdict.get("block").copied().unwrap_or(0));
    let refused = snap
        .counts_by_verdict
        .get("refused")
        .copied()
        .unwrap_or(0)
        .saturating_add(snap.counts_by_verdict.get("unknown").copied().unwrap_or(0));

    let p50_ms = format_us_as_ms(snap.p50_us);
    let p95_ms = format_us_as_ms(snap.p95_us);
    let p99_ms = format_us_as_ms(snap.p99_us);
    let _ = writeln!(
        out,
        "{dim}----------------------------------------------------------------------------------------{reset}"
    );
    let _ = writeln!(
        out,
        "events {bold}{}{reset}  |  {green}allow {allow}{reset}  {amber}ask {ask}{reset}  {crimson}deny {deny}{reset}  {crimson}flag/block {flagged}{reset}  {crimson}refused {refused}{reset}  |  lat p50={p50_ms}ms p95={p95_ms}ms p99={p99_ms}ms",
        snap.total_events
    );
    let _ = writeln!(
        out,
        "{dim}----------------------------------------------------------------------------------------{reset}"
    );
    let _ = writeln!(
        out,
        "{dim}{:>6}  {:<11}  {:<8}  {:<20}  {:<10}  {:>7}  REASON{reset}",
        "SEQ", "HOST", "VERDICT", "TOOL", "TRUST", "LAT_MS"
    );
    if snap.recent.is_empty() {
        let _ = writeln!(out, "{dim}  (no events recorded yet){reset}");
    } else {
        for ev in &snap.recent {
            let v_color = match ev.verdict.as_str() {
                "allow" => green,
                "ask" => amber,
                "deny" | "block" | "flagged" | "refused" | "unknown" => crimson,
                _ => dim,
            };
            let lat_ms = format_us_as_ms(ev.elapsed_us);
            let _ = writeln!(
                out,
                "{:>6}  {:<11}  {v_color}{:<8}{reset}  {:<20}  {:<10}  {:>7}  {}",
                ev.seq,
                truncate_col(&ev.host, 11),
                truncate_col(&ev.verdict, 8),
                truncate_col(&ev.tool, 20),
                truncate_col(&ev.trust_after, 10),
                lat_ms,
                truncate_col(&ev.reason, 36),
            );
        }
    }
    out
}

/// Run the live (or single-shot `--once`) watch loop.
///
/// Returns `Ok(true)` if the audit chain is intact (or empty/v2), `Ok(false)`
/// if `--once` detected chain tampering, or `Err(msg)` on file/safety refusal.
///
/// # Errors
///
/// Refuses symlinks, hardlinks, non-regular files, unreadable paths, or invalid UTF-8.
pub(crate) fn run_watch(opts: &WatchOptions) -> Result<bool, String> {
    let mut stdout = io::stdout().lock();
    loop {
        let snap = load_snapshot(&opts.audit_path, opts.tail)?;
        let tampered = matches!(snap.chain, ChainStatus::Tampered { .. });
        if opts.as_json {
            let doc = snapshot_to_json(&opts.audit_path, &snap);
            if writeln!(stdout, "{}", doc.to_json_string()).is_err() {
                return Ok(!tampered);
            }
        } else {
            if !opts.once && opts.ansi {
                let _ = write!(stdout, "\x1b[2J\x1b[H");
            }
            let frame = render_frame(&opts.audit_path, &snap, opts.ansi);
            if write!(stdout, "{frame}").is_err() {
                return Ok(!tampered);
            }
        }
        let _ = stdout.flush();
        if opts.once {
            return Ok(!tampered);
        }
        thread::sleep(Duration::from_millis(opts.interval_ms));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_v2::{AuditContext, EventFacts, HostKind, record};
    use crate::audit_v3::append_v3_record;

    fn sample_v2_record(
        verdict: &str,
        elapsed_us: i64,
    ) -> Result<Value, Box<dyn std::error::Error>> {
        let policy = crate::policy::load_policy(crate::DEFAULT_POLICY_TOML)
            .map_err(|e| format!("policy load failed: {e:?}"))?;
        let ctx = AuditContext::new(
            HostKind::McpStdio,
            &policy,
            None,
            Some("sess-watch-test".to_owned()),
            0,
        );
        let v1 = vec![
            ("ts_unix_ms".to_owned(), Value::Int(1_700_000_000_001)),
            (
                "direction".to_owned(),
                Value::Str("client->server".to_owned()),
            ),
            ("mode".to_owned(), Value::Str("enforce".to_owned())),
            ("verdict".to_owned(), Value::Str(verdict.to_owned())),
            (
                "tool".to_owned(),
                Value::Str("mcp/github/get_issue".to_owned()),
            ),
            ("bytes".to_owned(), Value::Int(128)),
            ("elapsed_us".to_owned(), Value::Int(elapsed_us)),
        ];
        Ok(record(&ctx, &v1, &EventFacts::default()))
    }

    #[test]
    fn sanitize_strips_ansi_and_bidi_controls() {
        let evil = "tool\x1b[31mRED\x1b[0m\u{202E}spoof\nline";
        assert_eq!(sanitize_terminal_text(evil), "tool[31mRED[0mspoofline");
    }

    #[test]
    fn watch_verifies_v3_chain_and_flags_tampering() -> Result<(), Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!("redeye_watch_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let log_path = dir.join("audit.jsonl");

        append_v3_record(&log_path, sample_v2_record("allow", 420)?, false)?;
        append_v3_record(&log_path, sample_v2_record("deny", 1280)?, false)?;

        let snap = load_snapshot(&log_path, 10)?;
        assert!(matches!(
            snap.chain,
            ChainStatus::VerifiedV3 {
                records: 2,
                final_seq: 2,
                ..
            }
        ));
        assert_eq!(snap.total_events, 2);
        assert_eq!(snap.counts_by_verdict.get("allow"), Some(&1));
        assert_eq!(snap.counts_by_verdict.get("deny"), Some(&1));
        assert_eq!(snap.max_us, 1280);

        let rendered = render_frame(&log_path, &snap, false);
        assert!(rendered.contains("VERIFIED BLAKE3 v3"));
        assert!(rendered.contains("allow 1"));
        assert!(rendered.contains("deny 1"));

        // Divergent sibling `.chain.tip` must surface as a tamper alert even on an intact log.
        let tip_path = dir.join("audit.jsonl.chain.tip");
        let saved_tip = std::fs::read(&tip_path)?;
        let mut stale_tip = saved_tip.clone();
        if let Some(b0) = stale_tip.first_mut() {
            *b0 = b0.wrapping_add(1);
        }
        std::fs::write(&tip_path, &stale_tip)?;
        let tip_bad = load_snapshot(&log_path, 10)?;
        assert!(matches!(tip_bad.chain, ChainStatus::Tampered { .. }));
        assert!(render_frame(&log_path, &tip_bad, false).contains("CHAIN TAMPER ALERT"));
        std::fs::write(&tip_path, &saved_tip)?;

        // Tamper one character in the verified log and ensure immediate alert.
        let mut raw = std::fs::read_to_string(&log_path)?;
        raw = raw.replacen("\"allow\"", "\"alxow\"", 1);
        std::fs::write(&log_path, raw)?;

        let bad = load_snapshot(&log_path, 10)?;
        assert!(matches!(bad.chain, ChainStatus::Tampered { .. }));
        let bad_frame = render_frame(&log_path, &bad, false);
        assert!(bad_frame.contains("CHAIN TAMPER ALERT"));

        // Symlink refusal (fail closed).
        #[cfg(unix)]
        {
            let link_path = dir.join("link.jsonl");
            std::os::unix::fs::symlink(&log_path, &link_path)?;
            assert!(load_snapshot(&link_path, 10).is_err());
        }

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
