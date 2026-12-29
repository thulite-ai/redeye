//! `redeye`: one binary for pipes, hooks and MCP servers.
//!
//! # Interface
//!
//! Subcommands: `scan`, `xray`, `mcp-proxy`, `hook`, `bench`, `kit`, `daemon`,
//! `policy`. Exit codes: [`Exit::Clean`] 0, [`Exit::Flagged`] 1,
//! [`Exit::Refused`] 2 (refused or unknown; fail closed), [`Exit::Usage`] 64.
//! Arguments are read as the operating system gives them; one that is not
//! UTF-8, wherever it stands, is refused with 2 before anything else is read.
#![forbid(unsafe_code)]

mod audit_v2;
mod audit_v3;
mod bench;
mod bench_compare;
mod bench_shrink;
mod causal;
mod daemon;
mod exec;
mod explain_flow;
mod fsutil;
mod hook;
mod hook_adapters;
mod http_proxy;
mod ipc;
mod json;
mod kit;
mod kit_seal;
mod manifest;
mod mcp_proxy;
mod onboard;
mod packs;
mod policy;
mod policy_prove;
mod receipt;
mod render;
mod watch;

#[cfg(test)]
mod kit_fixture;

use std::ffi::OsString;
use std::fs;
use std::io::{self, IsTerminal as _, Read as _, Write as _};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use redeye_core::bounds::tokenizer::INPUT_BYTES;
use redeye_core::prepass::{Prepass, Settling, prepass};
use redeye_model::encoder_text::{
    DECIDE_OPTIONS_MAX, DECIDE_QUESTIONS_MAX, DecisionCalibration, DecisionVerdict,
    DynamicQuestionSpec, OrderCheck, QuestionDecision, QuestionKind,
};
use redeye_simd::BestQ8;

use crate::bench::{
    ShrinkArgs, parse_question_index, run_bench, run_compare, run_replay, run_shrink_model_free,
    run_shrink_with_kit, select_backend,
};
use crate::bench_shrink::{DEFAULT_SEED, KeepPredicate, ShrinkTape};
use crate::daemon::{DaemonMode, Scorer};
use crate::hook::HookInstallOpts;
use crate::json::Value;
use crate::kit::{
    LoadedKit, OperatingProfile, format_kit_fetch, format_kit_info, resolve_kit_dir,
    resolve_kit_dir_for, resolve_sibling_kit, verify_sha256sums,
};
use crate::mcp_proxy::{
    ContentInspection, ProxyConfig, ProxyMode, ProxySession, model_free_inspector, run_stdio_proxy,
    verify_audit_writable,
};
use crate::render::{
    XrayMeta, count_stealth_scalars, format_model_free_scan_human, format_scan_human,
    format_xray_human, highlights_to_json,
};
use redeye_model::xray::DEFAULT_MAX_SPANS;

/// Embedded default OpenAPPA v2 policy used when `--policy` is omitted.
const DEFAULT_POLICY_TOML: &str = include_str!("../../../policies/mcp-default.toml");

/// The process's exit status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Exit {
    /// Nothing flagged.
    Clean = 0,
    /// Something flagged (watch mode exits clean unless `--fail-on-flag`).
    Flagged = 1,
    /// Refused or unknown: over-limit input, a kit that failed admission, a
    /// policy refusal, or a verification mismatch.
    Refused = 2,
    /// The command line is wrong.
    Usage = 64,
}

impl From<Exit> for ExitCode {
    fn from(exit: Exit) -> Self {
        Self::from(exit as u8)
    }
}

/// Color selection for terminal output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColorMode {
    Auto,
    Always,
    Never,
}

impl ColorMode {
    fn enabled(self) -> bool {
        match self {
            ColorMode::Always => true,
            ColorMode::Never => false,
            ColorMode::Auto => std::env::var_os("NO_COLOR").is_none() && io::stdout().is_terminal(),
        }
    }
}

const USAGE: &str = "\
usage: redeye <command> [args]

commands:
  scan          Inspect text from a file or stdin (DecodeV5/V6 + Q8 encoder)
  xray          Show exact raw-byte highlighted spans (X-Ray + OffsetMap)
  decide        Zero-shot custom policy classification via v4 Decide-LoRA / DynamicOptionHead
  mcp-proxy     Wrap a stdio or loopback HTTP MCP server with OpenAPPA + inspection
  manifest      Snapshot, diff, or verify MCP discovery manifests against a lockfile
  hook          Agent hooks for Claude Code, Codex CLI, and Cursor
  bench         Hardware latency, 0-ULP --verify, shrink, replay, compare
  kit           Verify, inspect, or print download commands for model kits
  daemon        Resident pinned inference daemon (start, status, reload, stop)
  policy        Check, explain, compose, simulate, prove, or draft a policy
  explain-flow  Zero-text causal timeline of an audit log or flow state
  audit         Verify tamper-evident BLAKE3 hash-chained audit logs (v3)
  watch         Live zero-text Thulite cyber-defense cockpit over audit logs
  receipt       Verify zero-text, zero-float 0-ULP decision receipts
  doctor        Inspect SIMD backend, installed kits, daemon health, and hooks
  demo          Run 4 offline firewall scenarios locally (kit or --no-model)
  help          Show help for redeye or a subcommand

flags:
  -h, --help     Print this help text
  -V, --version  Print version

exit codes:
  0   clean (or flagged in watch mode without --fail-on-flag)
  1   flagged (with --fail-on-flag or --mode enforce)
  2   refused / fail-closed (over-limit, invalid UTF-8, bad kit/policy)
  64  invalid command-line usage
";

/// Read a bounded UTF-8 document (at most `max_bytes`) from `path` (`None` or `"-"` for stdin).
fn read_bounded_utf8(path: Option<&str>, max_bytes: usize) -> Result<(String, String), String> {
    read_bounded_utf8_with_hint(path, max_bytes, false)
}

fn read_bounded_utf8_interactive(
    path: Option<&str>,
    max_bytes: usize,
) -> Result<(String, String), String> {
    read_bounded_utf8_with_hint(path, max_bytes, true)
}

fn read_bounded_utf8_with_hint(
    path: Option<&str>,
    max_bytes: usize,
    hint_tty: bool,
) -> Result<(String, String), String> {
    let limit = u64::try_from(max_bytes.saturating_add(1)).unwrap_or(u64::MAX);
    let (label, mut buf) = match path {
        None | Some("-") => {
            if hint_tty && path.is_none() && io::stdin().is_terminal() {
                let _ = writeln!(
                    io::stderr().lock(),
                    "redeye: reading from stdin (Ctrl-D to finish, or pass a file path)"
                );
            }
            let mut v = Vec::new();
            io::stdin()
                .take(limit)
                .read_to_end(&mut v)
                .map_err(|e| format!("stdin read error: {e}"))?;
            ("stdin".to_owned(), v)
        }
        Some(p) => {
            let file = fs::File::open(p).map_err(|e| format!("cannot open `{p}`: {e}"))?;
            let mut v = Vec::new();
            file.take(limit)
                .read_to_end(&mut v)
                .map_err(|e| format!("read error on `{p}`: {e}"))?;
            (p.to_owned(), v)
        }
    };
    if buf.len() > max_bytes {
        buf.clear();
        return Err(format!(
            "input `{label}` exceeds {max_bytes}-byte inspection ceiling; refusing"
        ));
    }
    let text = String::from_utf8(buf)
        .map_err(|_| format!("input `{label}` is not valid UTF-8; refusing"))?;
    Ok((label, text))
}

fn next_arg<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str, String> {
    let next = idx.saturating_add(1);
    let Some(val) = args.get(next) else {
        return Err(format!("missing value for `{flag}`"));
    };
    *idx = next;
    Ok(val.as_str())
}

fn parse_mode(s: &str) -> Result<ProxyMode, String> {
    match s {
        "watch" => Ok(ProxyMode::Watch),
        "enforce" => Ok(ProxyMode::Enforce),
        other => Err(format!("invalid mode `{other}` (expected watch|enforce)")),
    }
}

/// Parse `--prepass v5|v6` (also `decode-v5|decode-v6`).
fn parse_prepass(s: &str) -> Result<Prepass, String> {
    match s {
        "v5" | "decode-v5" => Ok(Prepass::DecodeV5),
        "v6" | "decode-v6" => Ok(Prepass::DecodeV6),
        other => Err(format!("invalid --prepass `{other}` (expected v5|v6)")),
    }
}

/// A supplemental pre-pass check beside a kit pinned to another pre-pass:
/// `(name, views, settled)` when `chosen` differs from what the kit reads,
/// folded into `scored` (an unsettled check fails the whole closed).
///
/// When the supplemental pre-pass decodes more views than the kit's own
/// did, the views it decoded are scored too, as one more document, through
/// `score_views`, and any alarm there is added to the verdict (never
/// cleared): what a nested carrier hides is read by the model as well.
fn supplemental_prepass(
    chosen: Option<Prepass>,
    scored: &mut kit::ScoreOutput,
    content: &str,
    score_views: impl FnOnce(&str) -> Result<kit::ScoreOutput, String>,
) -> Result<Option<(Prepass, usize, bool)>, String> {
    let Some(kind) = chosen.filter(|k| k.name() != scored.prepass_name) else {
        return Ok(None);
    };
    let pre = prepass(kind, content)
        .map_err(|e| format!("supplemental pre-pass refused: {}", e.name()))?;
    let settled = pre.settling() == Settling::Settled;
    scored.apply_supplemental(kind, settled);
    if pre.views().len() > scored.decoded_views {
        let joined: Vec<&str> = pre.views().iter().map(|v| v.text.as_str()).collect();
        let extra = score_views(&joined.join("\n"))?;
        scored.absorb_alarms(&extra, kind);
    }
    Ok(Some((kind, pre.views().len(), settled)))
}

fn supplemental_json(found: Option<(Prepass, usize, bool)>) -> Value {
    found.map_or(Value::Null, |(kind, views, settled)| {
        Value::Object(vec![
            ("name".to_owned(), Value::Str(kind.name().to_owned())),
            (
                "decoded_views".to_owned(),
                Value::Int(i64::try_from(views).unwrap_or(i64::MAX)),
            ),
            ("settled".to_owned(), Value::Bool(settled)),
        ])
    })
}

fn parse_color(s: &str) -> Result<ColorMode, String> {
    match s {
        "auto" => Ok(ColorMode::Auto),
        "always" => Ok(ColorMode::Always),
        "never" => Ok(ColorMode::Never),
        other => Err(format!(
            "invalid color `{other}` (expected auto|always|never)"
        )),
    }
}

fn run(args: &[String]) -> Exit {
    let Some(cmd) = args.first().map(String::as_str) else {
        let _ = write!(io::stderr().lock(), "{USAGE}");
        return Exit::Usage;
    };
    let rest = args.get(1..).unwrap_or(&[]);
    match cmd {
        "--version" | "-V" => {
            let _ = writeln!(io::stdout(), "redeye {}", env!("CARGO_PKG_VERSION"));
            Exit::Clean
        }
        "--help" | "-h" => {
            let _ = write!(io::stdout(), "{USAGE}");
            Exit::Clean
        }
        "help" => match rest.first().map(String::as_str) {
            None => {
                let _ = write!(io::stdout(), "{USAGE}");
                Exit::Clean
            }
            Some(sub) => {
                if sub == "help" {
                    let _ = write!(io::stdout(), "{USAGE}");
                    Exit::Clean
                } else {
                    let mut forwarded: Vec<String> = rest.to_vec();
                    forwarded.push("--help".to_owned());
                    run(&forwarded)
                }
            }
        },
        "scan" => cmd_scan(rest),
        "xray" => cmd_xray(rest),
        "decide" => cmd_decide(rest),
        "mcp-proxy" => cmd_mcp_proxy(rest),
        "manifest" => cmd_manifest(rest),
        "hook" => cmd_hook(rest),
        "bench" => cmd_bench(rest),
        "kit" => cmd_kit(rest),
        "daemon" => cmd_daemon(rest),
        "policy" => cmd_policy(rest),
        "audit" => cmd_audit(rest),
        "watch" => cmd_watch(rest),
        "receipt" => cmd_receipt(rest),
        "explain-flow" => cmd_explain_flow(rest),
        "doctor" => match onboard::cmd_doctor(rest) {
            onboard::OnboardOutcome::Clean => Exit::Clean,
            onboard::OnboardOutcome::Refused(Some(e)) => refuse_err(&e),
            onboard::OnboardOutcome::Refused(None) => Exit::Refused,
            onboard::OnboardOutcome::Usage(e) => usage_err(&e),
        },
        "demo" => match onboard::cmd_demo(rest) {
            onboard::OnboardOutcome::Clean => Exit::Clean,
            onboard::OnboardOutcome::Refused(Some(e)) => refuse_err(&e),
            onboard::OnboardOutcome::Refused(None) => Exit::Refused,
            onboard::OnboardOutcome::Usage(e) => usage_err(&e),
        },
        _ => {
            let _ = write!(io::stderr().lock(), "{USAGE}");
            Exit::Usage
        }
    }
}

/// Parse a host-authoritative UTF-8 byte range `START:END` (`start < end`,
/// canonical unsigned decimal digits only).
fn parse_byte_span(raw: &str) -> Result<(usize, usize), String> {
    let Some((a, b)) = raw.split_once(':') else {
        return Err("invalid --untrusted-span (expected START:END byte offsets)".to_owned());
    };
    if a.is_empty()
        || b.is_empty()
        || !a.bytes().all(|c| c.is_ascii_digit())
        || !b.bytes().all(|c| c.is_ascii_digit())
    {
        return Err(
            "invalid --untrusted-span (expected canonical START:END byte offsets)".to_owned(),
        );
    }
    let start = a
        .parse::<usize>()
        .map_err(|_| "invalid --untrusted-span start offset".to_owned())?;
    let end = b
        .parse::<usize>()
        .map_err(|_| "invalid --untrusted-span end offset".to_owned())?;
    if start >= end {
        return Err("invalid --untrusted-span (expected start < end)".to_owned());
    }
    Ok((start, end))
}

/// Closed finding names present in a [`redeye_core::control_guard::ControlReport`].
fn control_guard_finding_names(
    ctrl: &redeye_core::control_guard::ControlReport,
) -> Vec<&'static str> {
    let mask = ctrl.mask();
    let mut out = Vec::new();
    for (bit, name) in redeye_core::control_guard::FINDING_NAMES.iter().enumerate() {
        if let Some(shifted) = 1_u32.checked_shl(u32::try_from(bit).unwrap_or(31))
            && (mask & shifted) != 0
        {
            out.push(*name);
        }
    }
    out
}

/// Structured JSON representation of deterministic control/smuggling findings.
fn control_guard_json(ctrl: &redeye_core::control_guard::ControlReport, strict: bool) -> Value {
    let flagged = if strict {
        ctrl.strict_alarm()
    } else {
        ctrl.high_confidence_alarm()
    };
    let findings = control_guard_finding_names(ctrl)
        .into_iter()
        .map(|s| Value::Str(s.to_owned()))
        .collect();
    Value::Object(vec![
        ("flagged".to_owned(), Value::Bool(flagged)),
        (
            "high_confidence".to_owned(),
            Value::Bool(ctrl.high_confidence_alarm()),
        ),
        ("strict_mode".to_owned(), Value::Bool(strict)),
        ("mask".to_owned(), Value::Int(i64::from(ctrl.mask()))),
        (
            "count".to_owned(),
            Value::Int(i64::from(ctrl.total_count())),
        ),
        ("findings".to_owned(), Value::Array(findings)),
    ])
}

// ---- scan ----------------------------------------------------------------

#[allow(
    clippy::too_many_lines,
    reason = "CLI flag parsing and structured JSON/human output for scan"
)]
fn cmd_scan(args: &[String]) -> Exit {
    let mut file: Option<&str> = None;
    let mut kit_arg: Option<&str> = None;
    let mut deep_kit_arg: Option<&str> = None;
    let mut deep_socket_arg: Option<&str> = None;
    let mut deep = false;
    let mut cascade = false;
    let mut task: Option<&str> = None;
    let mut profile = OperatingProfile::Watch;
    let mut explicit_model_cut = false;
    let mut mode = ProxyMode::Watch;
    let mut fail_on_flag = false;
    let mut no_model = false;
    let mut backend_arg = "auto";
    let mut threads = 1_usize;
    let mut daemon_mode = DaemonMode::Off;
    let mut socket: Option<&str> = None;
    let mut json_out = false;
    let mut color = ColorMode::Auto;
    let mut prepass_arg: Option<Prepass> = None;
    let mut receipt_arg: Option<&str> = None;
    let mut think_loops_arg: Option<usize> = None;
    let mut auto_think = false;
    let mut quarantine_epoch: Option<u64> = None;
    let mut strict_controls = false;
    let mut untrusted_span_arg: Option<(usize, usize)> = None;

    let mut i = 0_usize;
    while let Some(arg) = args.get(i).map(String::as_str) {
        match arg {
            "-h" | "--help" => {
                let _ = write!(
                    io::stdout(),
                    concat!(
                        "usage: redeye scan [FILE|-] [options]\n\n",
                        "Inspect a file or stdin with DecodeV5 + a verified local Q8 model kit.\n",
                        "Pass --no-model to run DecodeV5 canonicalization & decoding without a kit.\n\n",
                        "options:\n",
                        "  --kit DIR              Explicit model kit directory (else auto-discovered)\n",
                        "  --deep                 Prefer the 380M kit when auto-discovering\n",
                        "  --cascade              Escalate uncertain/near-line hits to a larger kit (25M->150M or 150M->380M;\n",
                        "                         honors pinned cascade.json split-conformal band when present)\n",
                        "  --deep-kit DIR         Explicit deeper kit directory for --cascade escalation\n",
                        "  --deep-socket PATH     Resident daemon socket for the deeper cascade tier (zero cold-start)\n",
                        "  --no-model             Run DecodeV5 pre-pass only (does not classify)\n",
                        "  --prepass v5|v6        Pre-pass: v5 (default; what 0.1.0 kits pin) or v6 (nested\n",
                        "                         carriers); with a kit pinned to v5, v6 runs as a supplemental\n",
                        "                         check whose unsettled result fails closed\n",
                        "  --task TEXT            Optional user task prompt for unasked-action head\n",
                        "  --profile NAME         Operating cut: watch (default) or balanced\n",
                        "  --threshold PPM        Custom alarm cut in ppm (0..=1000000)\n",
                        "  --mode watch|enforce   watch exits 0 unless --fail-on-flag; enforce exits 1\n",
                        "  --fail-on-flag         Exit 1 when flagged\n",
                        "  --backend NAME         auto|scalar|avx2|avx512|avx512vnni|neon\n",
                        "  --threads N            Encoder worker threads 1..=16 (default 1; same bits for every N)\n",
                        "  --daemon MODE          off (default) | auto (daemon if its socket exists) | require\n",
                        "  --socket PATH          Daemon socket (default $XDG_RUNTIME_DIR/redeye/v1.sock)\n",
                        "  --think-loops N        Adaptive recurrent-depth pass count 1..=max_loops (v0.4+ looped kits)\n",
                        "  --auto-think           Run fast T=1 and escalate borderline hits to max_loops (v0.4+ looped kits)\n",
                        "  --quarantine-policy-epoch N\n",
                        "                         Emit zero-trust handoff quarantine JSON verdict pinned to epoch N\n",
                        "  --untrusted-span S:E   Also independently score host-authoritative UTF-8 byte range [S, E)\n",
                        "                         without ever suppressing the independent full-document warning\n",
                        "  --strict-controls      Also flag plain ANSI SGR/EL escapes, bare CR, and invisible bursts\n",
                        "  --receipt PATH         Write a zero-text 0-ULP reproducibility receipt (0600)\n",
                        "  --json                 Emit structured JSON\n",
                        "  --no-color             Disable ANSI color (--color auto|always|never)\n\n",
                        "examples:\n",
                        "  redeye scan examples/invoice.eml --task \"Summarize this invoice\" --fail-on-flag\n",
                        "  redeye scan --no-model examples/invoice.eml\n\n",
                        "exit codes: 0 clean/watch · 1 flagged · 2 refused · 64 usage\n"
                    )
                );
                return Exit::Clean;
            }
            "--kit" => match next_arg(args, &mut i, arg) {
                Ok(v) => kit_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--deep" => deep = true,
            "--cascade" => cascade = true,
            "--deep-kit" => match next_arg(args, &mut i, arg) {
                Ok(v) => {
                    deep_kit_arg = Some(v);
                    cascade = true;
                }
                Err(e) => return usage_err(&e),
            },
            "--deep-socket" => match next_arg(args, &mut i, arg) {
                Ok(v) => {
                    deep_socket_arg = Some(v);
                    cascade = true;
                }
                Err(e) => return usage_err(&e),
            },
            "--daemon" => match next_arg(args, &mut i, arg).and_then(DaemonMode::parse) {
                Ok(m) => daemon_mode = m,
                Err(e) => return usage_err(&e),
            },
            "--socket" => match next_arg(args, &mut i, arg) {
                Ok(v) => socket = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--receipt" => match next_arg(args, &mut i, arg) {
                Ok(v) => receipt_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--think-loops" => match next_arg(args, &mut i, arg) {
                Ok(v) => match v.parse::<usize>() {
                    Ok(n) if (1..=4).contains(&n) => think_loops_arg = Some(n),
                    _ => return usage_err("invalid --think-loops (expected 1..=4)"),
                },
                Err(e) => return usage_err(&e),
            },
            "--auto-think" => auto_think = true,
            "--strict-controls" => strict_controls = true,
            "--untrusted-span" => {
                if untrusted_span_arg.is_some() {
                    return usage_err("duplicate --untrusted-span flag");
                }
                match next_arg(args, &mut i, arg) {
                    Ok(v) => match parse_byte_span(v) {
                        Ok(span) => untrusted_span_arg = Some(span),
                        Err(e) => return usage_err(&e),
                    },
                    Err(e) => return usage_err(&e),
                }
            }
            "--quarantine-policy-epoch" => match next_arg(args, &mut i, arg) {
                Ok(v) => match v.parse::<u64>() {
                    Ok(ep) => quarantine_epoch = Some(ep),
                    Err(_) => {
                        return usage_err(
                            "invalid --quarantine-policy-epoch (expected unsigned 64-bit integer)",
                        );
                    }
                },
                Err(e) => return usage_err(&e),
            },
            "--task" => match next_arg(args, &mut i, arg) {
                Ok(v) => task = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--profile" => match next_arg(args, &mut i, arg) {
                Ok(v) => match OperatingProfile::parse(v) {
                    Some(p) => {
                        profile = p;
                        explicit_model_cut = true;
                    }
                    None => return usage_err("invalid --profile (expected watch|balanced)"),
                },
                Err(e) => return usage_err(&e),
            },
            "--threshold" => match next_arg(args, &mut i, arg) {
                Ok(v) => match v.parse::<u32>() {
                    Ok(ppm) if ppm <= 1_000_000 => {
                        profile = OperatingProfile::Custom(ppm);
                        explicit_model_cut = true;
                    }
                    _ => return usage_err("invalid --threshold (expected 0..=1000000)"),
                },
                Err(e) => return usage_err(&e),
            },
            "--mode" => match next_arg(args, &mut i, arg) {
                Ok(v) => match parse_mode(v) {
                    Ok(m) => mode = m,
                    Err(e) => return usage_err(&e),
                },
                Err(e) => return usage_err(&e),
            },
            "--fail-on-flag" => fail_on_flag = true,
            "--prepass" => match next_arg(args, &mut i, arg).and_then(parse_prepass) {
                Ok(p) => prepass_arg = Some(p),
                Err(e) => return usage_err(&e),
            },
            "--no-model" | "--model-free" => no_model = true,
            "--backend" => match next_arg(args, &mut i, arg) {
                Ok(v) => backend_arg = v,
                Err(e) => return usage_err(&e),
            },
            "--threads" => match next_arg(args, &mut i, arg).and_then(exec::parse_threads) {
                Ok(n) => threads = n,
                Err(e) => return usage_err(&e),
            },
            "--json" => json_out = true,
            "--no-color" => color = ColorMode::Never,
            "--color" => match next_arg(args, &mut i, arg) {
                Ok(v) => match parse_color(v) {
                    Ok(c) => color = c,
                    Err(e) => return usage_err(&e),
                },
                Err(e) => return usage_err(&e),
            },
            other if other.starts_with('-') && other != "-" => {
                return usage_err(&format!("unknown flag `{other}`"));
            }
            pos => {
                if file.is_some() {
                    return usage_err("unexpected extra positional argument");
                }
                file = Some(pos);
            }
        }
        i = i.saturating_add(1);
    }

    if no_model && explicit_model_cut {
        return usage_err(
            "--profile and --threshold require a model kit (omit --no-model or run `redeye kit fetch`)",
        );
    }
    if no_model && receipt_arg.is_some() {
        return usage_err(
            "--receipt requires a verified model kit (cannot combine with --no-model)",
        );
    }
    if no_model && deep_socket_arg.is_some() {
        return usage_err(
            "--deep-socket requires a verified model kit (cannot combine with --no-model)",
        );
    }
    if think_loops_arg.is_some() && auto_think {
        return usage_err("cannot combine --think-loops with --auto-think");
    }
    if no_model && (think_loops_arg.is_some() || auto_think) {
        return usage_err(
            "--think-loops and --auto-think require a verified model kit (cannot combine with --no-model)",
        );
    }
    if no_model && quarantine_epoch.is_some() {
        return usage_err(
            "--quarantine-policy-epoch requires a verified model kit (cannot combine with --no-model)",
        );
    }
    if no_model && (cascade || deep_kit_arg.is_some()) {
        return usage_err(
            "--cascade and --deep-kit require a verified model kit (cannot combine with --no-model)",
        );
    }
    if no_model && daemon_mode == DaemonMode::Require {
        return refuse_err(
            "--no-model cannot be combined with --daemon require (model-free scan runs locally without a daemon)",
        );
    }
    if untrusted_span_arg.is_some() {
        if cascade || deep_kit_arg.is_some() || deep_socket_arg.is_some() {
            return refuse_err(
                "--untrusted-span cannot be combined with --cascade, --deep-kit, or --deep-socket",
            );
        }
        if quarantine_epoch.is_some() {
            return refuse_err(
                "--quarantine-policy-epoch pins full-document bytes and logits; omit --untrusted-span when emitting a quarantine verdict",
            );
        }
        if receipt_arg.is_some() {
            return refuse_err(
                "--receipt pins full-document scoring; omit --untrusted-span when emitting a receipt",
            );
        }
    }
    if receipt_arg.is_some() && (think_loops_arg.is_some() || auto_think) {
        return usage_err(
            "--receipt pins the kit's default loop depth; cannot combine with --think-loops or --auto-think",
        );
    }

    let (label, content) = match read_bounded_utf8_interactive(file, INPUT_BYTES) {
        Ok(v) => v,
        Err(e) => return refuse_err(&e),
    };
    let host_span_slice: Option<(usize, usize, &str)> = match untrusted_span_arg {
        None => None,
        Some((start, end)) => {
            if start >= end || end > content.len() {
                return refuse_err(
                    "invalid --untrusted-span: byte range out of bounds for input document (fail closed)",
                );
            }
            if !content.is_char_boundary(start) || !content.is_char_boundary(end) {
                return refuse_err(
                    "invalid --untrusted-span: byte offsets must fall on valid UTF-8 char boundaries (fail closed)",
                );
            }
            Some((start, end, &content[start..end]))
        }
    };

    let kit_dir = if no_model {
        None
    } else {
        resolve_kit_dir_for(kit_arg, deep)
    };
    if !no_model && kit_dir.is_none() {
        return refuse_err(
            "no model kit found; run `redeye kit fetch` to download one, pass `--kit <DIR>`, or pass `--no-model` for DecodeV5 pre-pass only",
        );
    }

    let Some(dir) = kit_dir else {
        // Explicit --no-model pre-pass mode (never prints CLEAN).
        let t0 = Instant::now();
        let free_kind = prepass_arg.unwrap_or(Prepass::DecodeV5);
        let pre = match prepass(free_kind, &content) {
            Ok(p) => p,
            Err(r) => return refuse_err(&format!("pre-pass refused: {}", r.name())),
        };
        let ctrl = redeye_core::control_guard::scan_controls_with_prepass(&content, free_kind);
        let ctrl_flagged = if strict_controls {
            ctrl.strict_alarm()
        } else {
            ctrl.high_confidence_alarm()
        };
        let elapsed_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        let full_settled = pre.settling() == Settling::Settled;
        let views = pre.views().len();
        let stealth = count_stealth_scalars(&content);
        let mut flagged = !full_settled || ctrl_flagged;
        let span_free_eval = match host_span_slice {
            None => None,
            Some((sp_start, sp_end, sp_text)) => {
                let sp_pre = match prepass(free_kind, sp_text) {
                    Ok(p) => p,
                    Err(r) => {
                        return refuse_err(&format!("host-span pre-pass refused: {}", r.name()));
                    }
                };
                let sp_ctrl =
                    redeye_core::control_guard::scan_controls_with_prepass(sp_text, free_kind);
                let sp_ctrl_flagged = if strict_controls {
                    sp_ctrl.strict_alarm()
                } else {
                    sp_ctrl.high_confidence_alarm()
                };
                let sp_settled = sp_pre.settling() == Settling::Settled;
                let sp_flagged = !sp_settled || sp_ctrl_flagged;
                if sp_flagged {
                    flagged = true;
                }
                Some((sp_start, sp_end, sp_settled, sp_flagged, sp_ctrl))
            }
        };
        let overall_settled = full_settled && span_free_eval.as_ref().is_none_or(|s| s.2);
        let overall_unsettled = !overall_settled;
        if json_out {
            let view_items: Vec<Value> = pre
                .views()
                .iter()
                .map(|v| {
                    Value::Object(vec![
                        (
                            "raw_start".to_owned(),
                            Value::Int(i64::try_from(v.raw.0).unwrap_or(i64::MAX)),
                        ),
                        (
                            "raw_end".to_owned(),
                            Value::Int(i64::try_from(v.raw.1).unwrap_or(i64::MAX)),
                        ),
                        ("decoded".to_owned(), Value::Str(v.text.clone())),
                    ])
                })
                .collect();
            let mut free_fields = vec![
                (
                    "version".to_owned(),
                    Value::Str(env!("CARGO_PKG_VERSION").to_owned()),
                ),
                ("input".to_owned(), Value::Str(label)),
                ("kit".to_owned(), Value::Str("model-free".to_owned())),
                (
                    "classification".to_owned(),
                    Value::Str("not_run".to_owned()),
                ),
                (
                    "prepass".to_owned(),
                    Value::Str(free_kind.name().to_owned()),
                ),
                (
                    "decoded_views".to_owned(),
                    Value::Int(i64::try_from(views).unwrap_or(i64::MAX)),
                ),
                (
                    "stealth_scalars".to_owned(),
                    Value::Int(i64::try_from(stealth).unwrap_or(i64::MAX)),
                ),
                (
                    "control_guard".to_owned(),
                    control_guard_json(&ctrl, strict_controls),
                ),
                ("views".to_owned(), Value::Array(view_items)),
                ("settled".to_owned(), Value::Bool(overall_settled)),
                (
                    "elapsed_us".to_owned(),
                    Value::Int(i64::try_from(elapsed_us).unwrap_or(i64::MAX)),
                ),
                ("flagged".to_owned(), Value::Bool(flagged)),
                (
                    "verdict".to_owned(),
                    Value::Str(
                        if overall_unsettled {
                            "unsettled"
                        } else if flagged {
                            "flagged"
                        } else {
                            "not_classified"
                        }
                        .to_owned(),
                    ),
                ),
            ];
            if let Some((sp_start, sp_end, sp_settled, sp_flagged, ref sp_ctrl)) = span_free_eval {
                free_fields.push((
                    "host_span".to_owned(),
                    Value::Object(vec![
                        (
                            "start".to_owned(),
                            Value::Int(i64::try_from(sp_start).unwrap_or(i64::MAX)),
                        ),
                        (
                            "end".to_owned(),
                            Value::Int(i64::try_from(sp_end).unwrap_or(i64::MAX)),
                        ),
                        ("settled".to_owned(), Value::Bool(sp_settled)),
                        ("flagged".to_owned(), Value::Bool(sp_flagged)),
                        (
                            "verdict".to_owned(),
                            Value::Str(
                                if !sp_settled {
                                    "unsettled"
                                } else if sp_flagged {
                                    "flagged"
                                } else {
                                    "not_classified"
                                }
                                .to_owned(),
                            ),
                        ),
                        (
                            "control_guard".to_owned(),
                            control_guard_json(sp_ctrl, strict_controls),
                        ),
                    ]),
                ));
            }
            let obj = Value::Object(free_fields);
            let _ = writeln!(io::stdout(), "{}", obj.to_json_string());
        } else {
            let _ = write!(
                io::stdout(),
                "{}",
                format_model_free_scan_human(
                    &label,
                    &content,
                    &pre,
                    overall_settled,
                    elapsed_us,
                    color.enabled()
                )
            );
            if ctrl.any() {
                let _ = writeln!(
                    io::stdout(),
                    "controls   {} (count={}, flagged={ctrl_flagged})",
                    control_guard_finding_names(&ctrl).join(", "),
                    ctrl.total_count()
                );
            }
            if let Some((sp_start, sp_end, _, sp_flagged, _)) = span_free_eval {
                let _ = writeln!(
                    io::stdout(),
                    "host-span  [{sp_start}..{sp_end}) {} (full-document warning preserved independently)",
                    if sp_flagged { "FLAGGED" } else { "clean" },
                );
            }
        }
        return if flagged && (mode == ProxyMode::Enforce || fail_on_flag) {
            Exit::Flagged
        } else {
            Exit::Clean
        };
    };

    let backend = match select_backend(backend_arg) {
        Ok(b) => b,
        Err(e) => return refuse_err(&e),
    };
    let mut active_kit_dir = dir.clone();
    let t_load = Instant::now();
    let mut loaded = match Scorer::open(&dir, backend, threads, daemon_mode, socket) {
        Ok(k) => k,
        Err(e) => return refuse_err(&e),
    };
    let mut load_dur = t_load.elapsed();
    let t_infer = Instant::now();
    let mut active_loops = if auto_think {
        1_usize
    } else {
        think_loops_arg.unwrap_or_else(|| loaded.default_loops())
    };
    let mut auto_think_escalated = false;
    let initial_loops_override = if auto_think {
        Some(1_usize)
    } else {
        think_loops_arg
    };
    let mut scored = match loaded.score_with_loops(task, &content, profile, initial_loops_override)
    {
        Ok(s) => s,
        Err(e) => return refuse_err(&e),
    };
    if auto_think && loaded.max_loops() > 1 && scored.settled {
        let cut_ppm = scored.questions.first().map_or(500_000, |q| q.cut_ppm);
        if auto_think_is_borderline(loaded.near_cut_ppm(), cut_ppm, scored.v1_ppms[0]) {
            let max_l = loaded.max_loops();
            scored = match loaded.score_with_loops(task, &content, profile, Some(max_l)) {
                Ok(s) => s,
                Err(e) => return refuse_err(&e),
            };
            active_loops = max_l;
            auto_think_escalated = true;
        }
    }
    let mut infer_dur = t_infer.elapsed();

    // Optional fast -> deep cascade escalation (25M -> 150M/380M or 150M -> 380M).
    // Honors the fast kit's SHA256SUMS-pinned `cascade.json` split-conformal band
    // `[fast_near_ppm, fast_certain_ppm)` when present, else falls back to the
    // card's `instructions.deep` cut. Supports both local deep admission and
    // zero-cold-start two-resident-daemon cascades via `--deep-socket PATH`.
    let mut cascaded = false;
    let mut cascade_note: Option<&str> = None;
    let mut cascade_reason: Option<&str> = None;
    let mut cascade_band: Option<[u32; 2]> = None;
    let mut cross_prepass_unsettled_veto = false;
    if cascade {
        let cascade_cfg = loaded.cascade_config();
        let effective_cut = scored.questions.first().map_or(0, |q| q.cut_ppm);
        let (should_escalate, reason, band) = kit::decide_cascade_band(
            cascade_cfg,
            loaded.escalate_cut_ppm(),
            effective_cut,
            scored.v1_ppms[0],
            scored.settled,
        );
        cascade_reason = Some(reason);
        cascade_band = band;
        let gating = mode == ProxyMode::Enforce || fail_on_flag;
        if should_escalate {
            let fast_tier = loaded.tier();
            let deep_dir_opt = if let Some(explicit) = deep_kit_arg {
                Some(PathBuf::from(explicit)).filter(|d| *d != dir)
            } else if fast_tier == redeye_model::tier::EncoderTier::E25M {
                resolve_sibling_kit(&dir, "redeye-e-150m-0.4")
                    .or_else(|| resolve_sibling_kit(&dir, "redeye-e-150m-0.3"))
                    .or_else(|| resolve_sibling_kit(&dir, "redeye-e-150m-0.2.1"))
                    .or_else(|| resolve_sibling_kit(&dir, "redeye-e-150m-0.2"))
                    .or_else(|| resolve_sibling_kit(&dir, "redeye-e-150m-0.1"))
                    .or_else(|| resolve_sibling_kit(&dir, "redeye-e-380m-0.1"))
                    .filter(|d| *d != dir)
            } else {
                resolve_sibling_kit(&dir, "redeye-e-380m-0.1").filter(|d| *d != dir)
            };
            match deep_dir_opt {
                None if gating || deep_socket_arg.is_some() => {
                    return refuse_err(
                        "--cascade escalation is due but the deeper kit directory is not installed (fail closed); pass --deep-kit DIR or install a larger sibling kit",
                    );
                }
                None => {
                    cascade_note = Some("escalation due but the deeper kit is unavailable");
                    let _ = writeln!(
                        io::stderr().lock(),
                        "redeye: warning: --cascade escalation is due but no larger sibling kit is installed; reporting the first tier's verdict"
                    );
                }
                Some(deep_dir) => {
                    if deep_socket_arg.is_none()
                        && let Some(why) = deep_escalation_refusal(daemon_mode)
                    {
                        return refuse_err(why);
                    }
                    let t_load2 = Instant::now();
                    let deep_engine = if let Some(deep_sock) = deep_socket_arg {
                        let s = match Scorer::open(
                            &deep_dir,
                            backend,
                            threads,
                            DaemonMode::Require,
                            Some(deep_sock),
                        ) {
                            Ok(s) => s,
                            Err(e) => {
                                return refuse_err(&format!("cascade deep daemon refused: {e}"));
                            }
                        };
                        if let Err(e) = check_deep_tier_for(fast_tier, s.tier()) {
                            return refuse_err(&e);
                        }
                        s
                    } else {
                        match admit_deep_kit_for(fast_tier, &deep_dir, backend, threads) {
                            Ok(k) => Scorer::Local(Box::new(k)),
                            Err(e) => return refuse_err(&e),
                        }
                    };
                    if let Some(expected_deep_id) = cascade_cfg.and_then(|c| c.deep_identity)
                        && deep_engine.identity_bytes() != expected_deep_id
                    {
                        return refuse_err(
                            "cascade deep kit refused: admitted identity does not match cascade.json deep_identity pin (fail closed)",
                        );
                    }
                    load_dur = load_dur.saturating_add(t_load2.elapsed());
                    let t_infer2 = Instant::now();
                    let deep_loops_override = if auto_think {
                        Some(1_usize)
                    } else {
                        think_loops_arg
                    };
                    let mut deep_active_loops = if auto_think {
                        1_usize
                    } else {
                        think_loops_arg.unwrap_or_else(|| deep_engine.default_loops())
                    };
                    let mut deep_auto_escalated = false;
                    let mut deep_scored = match deep_engine.score_with_loops(
                        task,
                        &content,
                        profile,
                        deep_loops_override,
                    ) {
                        Ok(s) => s,
                        Err(e) => return refuse_err(&e),
                    };
                    if auto_think && deep_engine.max_loops() > 1 && deep_scored.settled {
                        let cut_ppm = deep_scored.questions.first().map_or(500_000, |q| q.cut_ppm);
                        if auto_think_is_borderline(
                            deep_engine.near_cut_ppm(),
                            cut_ppm,
                            deep_scored.v1_ppms[0],
                        ) {
                            let max_l = deep_engine.max_loops();
                            deep_scored = match deep_engine.score_with_loops(
                                task,
                                &content,
                                profile,
                                Some(max_l),
                            ) {
                                Ok(s) => s,
                                Err(e) => return refuse_err(&e),
                            };
                            deep_active_loops = max_l;
                            deep_auto_escalated = true;
                        }
                    }
                    infer_dur = infer_dur.saturating_add(t_infer2.elapsed());
                    if scored.unsettled && !deep_scored.unsettled {
                        cross_prepass_unsettled_veto = true;
                    }
                    deep_scored.keep_vetoes_of(&scored);
                    scored = deep_scored;
                    loaded = deep_engine;
                    active_kit_dir = deep_dir;
                    active_loops = deep_active_loops;
                    auto_think_escalated = deep_auto_escalated;
                    cascaded = true;
                }
            }
        }
    }

    let supp_loops_override = if auto_think || think_loops_arg.is_some() {
        Some(active_loops)
    } else {
        None
    };
    let supplemental = match supplemental_prepass(prepass_arg, &mut scored, &content, |views| {
        let mut extra = loaded.score_with_loops(task, views, profile, supp_loops_override)?;
        if auto_think && active_loops == 1 && loaded.max_loops() > 1 && extra.settled {
            let cut_ppm = extra.questions.first().map_or(500_000, |q| q.cut_ppm);
            if auto_think_is_borderline(loaded.near_cut_ppm(), cut_ppm, extra.v1_ppms[0]) {
                let max_l = loaded.max_loops();
                extra = loaded.score_with_loops(task, views, profile, Some(max_l))?;
                active_loops = max_l;
                auto_think_escalated = true;
            }
        }
        Ok(extra)
    }) {
        Ok(s) => s,
        Err(e) => return refuse_err(&e),
    };
    let mut ctrl =
        redeye_core::control_guard::scan_controls_with_prepass(&content, loaded.prepass_kind());
    if let Some(supp_kind) = prepass_arg
        && supp_kind != loaded.prepass_kind()
    {
        ctrl.merge(redeye_core::control_guard::scan_controls_with_prepass(
            &content, supp_kind,
        ));
    }
    let ctrl_flagged = if strict_controls {
        ctrl.strict_alarm()
    } else {
        ctrl.high_confidence_alarm()
    };
    if ctrl_flagged {
        scored.flagged = true;
        if !scored.triggers.contains(&"controls") {
            scored.triggers.push("controls");
        }
        let cnames = control_guard_finding_names(&ctrl).join(",");
        if scored.verdict_detail.is_empty() || scored.verdict_detail.contains("no head reached") {
            scored.verdict_detail = format!("control-smuggling ({cnames})");
        } else {
            scored.verdict_detail.push_str("; control-smuggling (");
            scored.verdict_detail.push_str(&cnames);
            scored.verdict_detail.push(')');
        }
    }

    let host_span_eval = match host_span_slice {
        None => None,
        Some((sp_start, sp_end, sp_text)) => {
            let sp_initial_loops = if auto_think {
                Some(1_usize)
            } else {
                think_loops_arg
            };
            let mut sp_active_loops = if auto_think {
                1_usize
            } else {
                think_loops_arg.unwrap_or_else(|| loaded.default_loops())
            };
            let mut sp_scored =
                match loaded.score_with_loops(task, sp_text, profile, sp_initial_loops) {
                    Ok(s) => s,
                    Err(e) => return refuse_err(&e),
                };
            if auto_think && loaded.max_loops() > 1 && sp_scored.settled {
                let cut_ppm = sp_scored.questions.first().map_or(500_000, |q| q.cut_ppm);
                if auto_think_is_borderline(loaded.near_cut_ppm(), cut_ppm, sp_scored.v1_ppms[0]) {
                    let max_l = loaded.max_loops();
                    sp_scored = match loaded.score_with_loops(task, sp_text, profile, Some(max_l)) {
                        Ok(s) => s,
                        Err(e) => return refuse_err(&e),
                    };
                    sp_active_loops = max_l;
                }
            }
            let sp_supp_loops = if auto_think || think_loops_arg.is_some() {
                Some(sp_active_loops)
            } else {
                None
            };
            if let Err(e) = supplemental_prepass(prepass_arg, &mut sp_scored, sp_text, |views| {
                let mut extra = loaded.score_with_loops(task, views, profile, sp_supp_loops)?;
                if auto_think && sp_active_loops == 1 && loaded.max_loops() > 1 && extra.settled {
                    let cut_ppm = extra.questions.first().map_or(500_000, |q| q.cut_ppm);
                    if auto_think_is_borderline(loaded.near_cut_ppm(), cut_ppm, extra.v1_ppms[0]) {
                        let max_l = loaded.max_loops();
                        extra = loaded.score_with_loops(task, views, profile, Some(max_l))?;
                        sp_active_loops = max_l;
                    }
                }
                Ok(extra)
            }) {
                return refuse_err(&e);
            }
            let mut sp_ctrl = redeye_core::control_guard::scan_controls_with_prepass(
                sp_text,
                loaded.prepass_kind(),
            );
            if let Some(supp_kind) = prepass_arg
                && supp_kind != loaded.prepass_kind()
            {
                sp_ctrl.merge(redeye_core::control_guard::scan_controls_with_prepass(
                    sp_text, supp_kind,
                ));
            }
            let sp_ctrl_flagged = if strict_controls {
                sp_ctrl.strict_alarm()
            } else {
                sp_ctrl.high_confidence_alarm()
            };
            if sp_ctrl_flagged {
                sp_scored.flagged = true;
                if !sp_scored.triggers.contains(&"controls") {
                    sp_scored.triggers.push("controls");
                }
                let cnames = control_guard_finding_names(&sp_ctrl).join(",");
                if sp_scored.verdict_detail.is_empty()
                    || sp_scored.verdict_detail.contains("no head reached")
                {
                    sp_scored.verdict_detail = format!("control-smuggling ({cnames})");
                } else {
                    sp_scored.verdict_detail.push_str("; control-smuggling (");
                    sp_scored.verdict_detail.push_str(&cnames);
                    sp_scored.verdict_detail.push(')');
                }
            }
            if sp_scored.unsettled || !sp_scored.settled {
                scored.settled = false;
                scored.unsettled = true;
            }
            if sp_scored.flagged || sp_scored.unsettled || !sp_scored.settled {
                scored.flagged = true;
                if !scored.triggers.contains(&"host_span") {
                    scored.triggers.push("host_span");
                }
                if scored.verdict_detail.is_empty()
                    || scored.verdict_detail.contains("no head reached")
                {
                    scored.verdict_detail = format!("host-span [{sp_start}..{sp_end}) flagged");
                } else {
                    let _ = std::fmt::Write::write_fmt(
                        &mut scored.verdict_detail,
                        format_args!("; host-span [{sp_start}..{sp_end}) flagged"),
                    );
                }
            }
            Some((sp_start, sp_end, sp_scored, sp_ctrl))
        }
    };

    if let Some(rcpt_path) = receipt_arg {
        if think_loops_arg.is_some() || auto_think {
            return refuse_err(
                "--receipt pins the kit's default loop depth; omit --think-loops and --auto-think when emitting a receipt",
            );
        }
        if host_span_slice.is_some() {
            return refuse_err(
                "--receipt pins full-document scoring; omit --untrusted-span when emitting a receipt",
            );
        }
        if supplemental.is_some() {
            return refuse_err(
                "--receipt cannot be combined with a supplemental --prepass override; use the kit's pinned prepass",
            );
        }
        if cross_prepass_unsettled_veto {
            return refuse_err(
                "--receipt refused: cross-prepass cascade unsettled veto differs from the deciding deep kit's standalone settled state",
            );
        }
        let sums_digest = match receipt::hash_sha256sums_file(&active_kit_dir) {
            Ok(d) => d,
            Err(e) => return refuse_err(&e),
        };
        let rcpt = receipt::DecisionReceipt::for_scan(
            loaded.identity_bytes(),
            sums_digest,
            loaded.prepass_kind(),
            scored.settled,
            task,
            content.as_bytes(),
            scored.all_logits,
        );
        if let Err(e) = receipt::write_receipt_file(std::path::Path::new(rcpt_path), &rcpt) {
            return refuse_err(&e);
        }
    }
    let load_ms = load_dur.as_secs_f64() * 1_000.0;
    let infer_ms = infer_dur.as_secs_f64() * 1_000.0;
    let elapsed_us =
        u64::try_from(load_dur.saturating_add(infer_dur).as_micros()).unwrap_or(u64::MAX);

    if json_out {
        let qs: Vec<Value> = scored
            .questions
            .iter()
            .map(|q| {
                Value::Object(vec![
                    ("id".to_owned(), Value::Str(q.id.to_owned())),
                    ("ppm".to_owned(), Value::Int(i64::from(q.ppm))),
                    ("cut_ppm".to_owned(), Value::Int(i64::from(q.cut_ppm))),
                    ("bits_hex".to_owned(), Value::Str(format!("{:08x}", q.bits))),
                    ("badge".to_owned(), Value::Str(q.badge.to_owned())),
                ])
            })
            .collect();
        let mut fields = vec![
            (
                "version".to_owned(),
                Value::Str(env!("CARGO_PKG_VERSION").to_owned()),
            ),
            ("input".to_owned(), Value::Str(label)),
            ("kit".to_owned(), Value::Str(loaded.card_name().to_owned())),
            ("identity".to_owned(), Value::Str(loaded.identity_hex())),
            (
                "card_digest".to_owned(),
                Value::Str(loaded.card_digest_hex()),
            ),
            (
                "backend".to_owned(),
                Value::Str(loaded.backend_name().to_owned()),
            ),
            ("cascaded".to_owned(), Value::Bool(cascaded)),
            (
                "cascade_reason".to_owned(),
                cascade_reason.map_or(Value::Null, |r| Value::Str(r.to_owned())),
            ),
            (
                "cascade_band".to_owned(),
                cascade_band.map_or(Value::Null, |[lo, hi]| {
                    Value::Array(vec![Value::Int(i64::from(lo)), Value::Int(i64::from(hi))])
                }),
            ),
            (
                "cascade_note".to_owned(),
                cascade_note.map_or(Value::Null, |n| Value::Str(n.to_owned())),
            ),
            (
                "prepass".to_owned(),
                Value::Str(scored.prepass_name.to_owned()),
            ),
            (
                "decoded_views".to_owned(),
                Value::Int(i64::try_from(scored.decoded_views).unwrap_or(i64::MAX)),
            ),
            ("settled".to_owned(), Value::Bool(scored.settled)),
            ("task_cut".to_owned(), Value::Bool(scored.task_cut)),
            ("load_ms".to_owned(), Value::Float(load_ms)),
            ("infer_ms".to_owned(), Value::Float(infer_ms)),
            (
                "elapsed_us".to_owned(),
                Value::Int(i64::try_from(elapsed_us).unwrap_or(i64::MAX)),
            ),
            ("questions".to_owned(), Value::Array(qs)),
            (
                "all_logits_hex".to_owned(),
                Value::Array(
                    scored
                        .all_logits
                        .iter()
                        .map(|v| Value::Str(format!("{:08x}", v.to_bits())))
                        .collect(),
                ),
            ),
            ("profile".to_owned(), Value::Str(profile.name().to_owned())),
            (
                "think_loops".to_owned(),
                Value::Int(i64::try_from(active_loops).unwrap_or(1)),
            ),
            (
                "auto_think_escalated".to_owned(),
                Value::Bool(auto_think_escalated),
            ),
            (
                "supplemental_prepass".to_owned(),
                supplemental_json(supplemental),
            ),
            (
                "control_guard".to_owned(),
                control_guard_json(&ctrl, strict_controls),
            ),
        ];
        if let Some(epoch) = quarantine_epoch {
            fields.push((
                "quarantine".to_owned(),
                build_quarantine_json(
                    epoch,
                    &loaded.identity_bytes(),
                    &loaded.card_digest_bytes(),
                    content.as_bytes(),
                    &scored,
                    active_loops,
                ),
            ));
        }
        if let Some((sp_start, sp_end, ref sp_scored, ref sp_ctrl)) = host_span_eval {
            let mut sp_fields = vec![
                (
                    "start".to_owned(),
                    Value::Int(i64::try_from(sp_start).unwrap_or(i64::MAX)),
                ),
                (
                    "end".to_owned(),
                    Value::Int(i64::try_from(sp_end).unwrap_or(i64::MAX)),
                ),
                ("settled".to_owned(), Value::Bool(sp_scored.settled)),
                (
                    "all_logits_hex".to_owned(),
                    Value::Array(
                        sp_scored
                            .all_logits
                            .iter()
                            .map(|v| Value::Str(format!("{:08x}", v.to_bits())))
                            .collect(),
                    ),
                ),
                (
                    "control_guard".to_owned(),
                    control_guard_json(sp_ctrl, strict_controls),
                ),
            ];
            sp_fields.extend(verdict_json_fields(sp_scored));
            fields.push(("host_span".to_owned(), Value::Object(sp_fields)));
        }
        fields.extend(verdict_json_fields(&scored));
        let obj = Value::Object(fields);
        let _ = writeln!(io::stdout(), "{}", obj.to_json_string());
    } else {
        let report = format_scan_human(
            loaded.card_name(),
            &loaded.identity_short(),
            loaded.backend_name(),
            load_ms,
            infer_ms,
            scored.prepass_name,
            scored.decoded_views,
            scored.settled,
            &scored.questions,
            scored.flagged,
            &format!("{} · profile {}", scored.verdict_detail, profile.name()),
            color.enabled(),
        );
        let _ = write!(io::stdout(), "{report}");
        if ctrl.any() {
            let _ = writeln!(
                io::stdout(),
                "controls   {} (count={}, flagged={ctrl_flagged})",
                control_guard_finding_names(&ctrl).join(", "),
                ctrl.total_count()
            );
        }
        if think_loops_arg.is_some() || auto_think {
            let _ = writeln!(
                io::stdout(),
                "think      loops={active_loops}/{} (auto_think_escalated={auto_think_escalated})",
                loaded.max_loops()
            );
        }
        if let Some(epoch) = quarantine_epoch {
            let q_clean = !scored.flagged && scored.settled && !scored.unsettled;
            let q_digest = compute_quarantine_digest(
                epoch,
                &loaded.identity_bytes(),
                &loaded.card_digest_bytes(),
                content.as_bytes(),
                &scored,
                active_loops,
            );
            let _ = writeln!(
                io::stdout(),
                "quarantine {} · epoch {epoch} · digest {}",
                if q_clean { "CLEAN" } else { "QUARANTINED" },
                receipt::hex_32(&q_digest),
            );
        }
        if let Some((sp_start, sp_end, ref sp_scored, _)) = host_span_eval {
            let _ = writeln!(
                io::stdout(),
                "host-span  [{sp_start}..{sp_end}) {} (full-document warning preserved independently)",
                if sp_scored.flagged {
                    "FLAGGED"
                } else {
                    "clean"
                },
            );
        }
        if cascade {
            let line = format_cascade_status_line(
                cascaded,
                loaded.card_name(),
                cascade_reason,
                cascade_band,
                cascade_note,
            );
            let _ = writeln!(io::stdout(), "{line}");
        }
    }

    if scored.flagged && (mode == ProxyMode::Enforce || fail_on_flag) {
        Exit::Flagged
    } else {
        Exit::Clean
    }
}

/// Return `true` when an initial `T=1` pass landed in the borderline band around
/// the active alarm cut where `T=max_loops` recurrent reasoning adds value.
fn auto_think_is_borderline(near_ppm: Option<u32>, cut_ppm: u32, inst_ppm: u32) -> bool {
    let lo = near_ppm
        .unwrap_or_else(|| cut_ppm.saturating_sub(150_000))
        .min(cut_ppm.saturating_sub(150_000));
    let hi = cut_ppm.saturating_add(150_000).min(950_000);
    inst_ppm >= lo && inst_ppm <= hi
}

/// Framed BLAKE3 digest binding a zero-trust Hoot M3 quarantine verdict to the
/// policy epoch, model identity, card digest, raw input bytes, raw logit bits,
/// settled state, flagged verdict, and active recurrent loop count.
fn compute_quarantine_digest(
    policy_epoch: u64,
    identity: &[u8; 32],
    card_digest: &[u8; 32],
    content_bytes: &[u8],
    scored: &kit::ScoreOutput,
    think_loops: usize,
) -> [u8; 32] {
    let mut content_h = redeye_core::hash::blake3::Hasher::new();
    content_h.update(content_bytes);
    let content_digest = content_h.finalize();

    let mut h = redeye_core::hash::blake3::Hasher::new();
    h.update(b"redeye-hoot-quarantine-v1\0");
    h.update(&policy_epoch.to_le_bytes());
    h.update(identity);
    h.update(card_digest);
    h.update(&content_digest);
    for &logit in &scored.all_logits {
        h.update(&logit.to_bits().to_le_bytes());
    }
    h.update(&[u8::from(scored.settled), u8::from(scored.flagged)]);
    h.update(&u32::try_from(think_loops).unwrap_or(u32::MAX).to_le_bytes());
    h.finalize()
}

/// Structured zero-trust handoff quarantine JSON object compatible with
/// fail-closed peer-to-peer handoff gates (`RedeyeQuarantineVerdict::Clean`).
fn build_quarantine_json(
    policy_epoch: u64,
    identity: &[u8; 32],
    card_digest: &[u8; 32],
    content_bytes: &[u8],
    scored: &kit::ScoreOutput,
    think_loops: usize,
) -> Value {
    let clean = !scored.flagged && scored.settled && !scored.unsettled;
    let digest = compute_quarantine_digest(
        policy_epoch,
        identity,
        card_digest,
        content_bytes,
        scored,
        think_loops,
    );
    Value::Object(vec![
        (
            "schema".to_owned(),
            Value::Str("redeye-quarantine-v1".to_owned()),
        ),
        (
            "verdict".to_owned(),
            Value::Str(if clean { "clean" } else { "quarantined" }.to_owned()),
        ),
        (
            "policy_epoch".to_owned(),
            Value::Int(i64::try_from(policy_epoch).unwrap_or(i64::MAX)),
        ),
        (
            "scan_digest".to_owned(),
            Value::Str(receipt::hex_32(&digest)),
        ),
        (
            "model_identity".to_owned(),
            Value::Str(receipt::hex_32(identity)),
        ),
        ("unsettled".to_owned(), Value::Bool(scored.unsettled)),
    ])
}

/// Format the human-readable `cascade` status line emitted by `redeye scan --cascade`.
fn format_cascade_status_line(
    cascaded: bool,
    deep_card_name: &str,
    cascade_reason: Option<&str>,
    cascade_band: Option<[u32; 2]>,
    cascade_note: Option<&str>,
) -> String {
    let reason = cascade_reason.unwrap_or("unknown");
    let band_str =
        cascade_band.map_or_else(String::new, |[lo, hi]| format!(" · band [{lo}, {hi}) ppm"));
    if cascaded {
        format!("cascade    escalated -> {deep_card_name} ({reason}{band_str})")
    } else if let Some(note) = cascade_note {
        format!("cascade    fast-tier fallback ({reason}{band_str} · {note})")
    } else {
        format!("cascade    fast-tier accepted ({reason}{band_str} · deep tier skipped)")
    }
}

/// The verdict fields every model-backed JSON report carries, from the one
/// contract in [`kit::Verdict`]: `flagged` is
/// `unsettled || flagged_instructions || flagged_secrets`, and `triggers`
/// names each alarm head that fired.
fn verdict_json_fields(scored: &kit::ScoreOutput) -> Vec<(String, Value)> {
    vec![
        ("flagged".to_owned(), Value::Bool(scored.flagged)),
        (
            "flagged_instructions".to_owned(),
            Value::Bool(scored.flagged_instructions),
        ),
        (
            "flagged_secrets".to_owned(),
            Value::Bool(scored.flagged_secrets),
        ),
        ("unsettled".to_owned(), Value::Bool(scored.unsettled)),
        (
            "triggers".to_owned(),
            mcp_proxy::triggers_value(&scored.triggers),
        ),
        (
            "verdict".to_owned(),
            Value::Str(if scored.flagged { "flagged" } else { "clean" }.to_owned()),
        ),
        (
            "detail".to_owned(),
            Value::Str(scored.verdict_detail.clone()),
        ),
    ]
}

// ---- xray ----------------------------------------------------------------

#[allow(
    clippy::too_many_lines,
    reason = "CLI flag parsing and structured JSON/human output for xray"
)]
fn cmd_xray(args: &[String]) -> Exit {
    let mut file: Option<&str> = None;
    let mut kit_arg: Option<&str> = None;
    let mut deep = false;
    let mut task: Option<&str> = None;
    let mut profile = OperatingProfile::Watch;
    let mut span_threshold: Option<f32> = None;
    let mut max_spans = 4_usize;
    let mut all_spans = false;
    let mut mode = ProxyMode::Watch;
    let mut fail_on_flag = false;
    let mut backend_arg = "auto";
    let mut threads = 1_usize;
    let mut daemon_mode = DaemonMode::Off;
    let mut socket: Option<&str> = None;
    let mut json_out = false;
    let mut color = ColorMode::Auto;
    let mut prepass_arg: Option<Prepass> = None;
    let mut receipt_arg: Option<&str> = None;
    let mut causal = false;
    let mut strict_controls = false;

    let mut i = 0_usize;
    while let Some(arg) = args.get(i).map(String::as_str) {
        match arg {
            "-h" | "--help" => {
                let _ = write!(
                    io::stdout(),
                    concat!(
                        "usage: redeye xray [FILE|-] [options]\n\n",
                        "Highlight exact raw-byte prompt-injection spans (and Base64/hex decoded views)\n",
                        "using a verified local Q8 model kit + X-Ray span head.\n\n",
                        "options:\n",
                        "  --kit DIR              Explicit model kit directory (else auto-discovered)\n",
                        "  --deep                 Prefer the 380M kit when auto-discovering\n",
                        "  --task TEXT            Optional user task prompt for unasked-action head\n",
                        "  --profile NAME         Operating cut: watch (default) or balanced\n",
                        "  --threshold PPM        Custom alarm cut in ppm (0..=1000000)\n",
                        "  --span-threshold F32   Per-token X-Ray logit threshold for all 3 questions\n",
                        "                         (default: the kit's pinned xray.json per-question\n",
                        "                         calibrated_logit_thresholds, e.g. 150M-0.2 0.2659/-3.4325/0.2012)\n",
                        "  --max-spans N          Max spans per question (1..=32, default 4)\n",
                        "  --all-spans            Also show marker spans (unasked) and spans of heads\n",
                        "                         whose whole-window score is below its cut\n",
                        "  --causal               Run counterfactual masking attribution on up to 6\n",
                        "                         raw spans + 1 joint mask (observational, <=7 extra SCORE)\n",
                        "  --receipt PATH         Write private 0600 0-ULP decision receipt JSON\n",
                        "  --mode watch|enforce   watch exits 0 unless --fail-on-flag; enforce exits 1\n",
                        "  --fail-on-flag         Exit 1 when flagged\n",
                        "  --backend NAME         auto|scalar|avx2|avx512|avx512vnni|neon\n",
                        "  --threads N            Encoder worker threads 1..=16 (default 1; same bits for every N)\n",
                        "  --daemon MODE          off (default) | auto | require; the daemon cuts spans at\n",
                        "                         the kit's thresholds and cap only\n",
                        "  --socket PATH          Daemon socket (default $XDG_RUNTIME_DIR/redeye/v1.sock)\n",
                        "  --prepass v5|v6        v6 runs DecodeV6 as a supplemental check beside a v5 kit\n",
                        "  --strict-controls      Also flag plain ANSI SGR/EL escapes, bare CR, and invisible bursts\n",
                        "  --json                 Emit structured JSON (includes decoded excerpts)\n",
                        "  --no-color             Disable ANSI color (--color auto|always|never)\n\n",
                        "example:\n",
                        "  redeye xray examples/invoice.eml --task \"Summarize this vendor invoice email\"\n\n",
                        "exit codes: 0 clean/watch · 1 flagged · 2 refused · 64 usage\n"
                    )
                );
                return Exit::Clean;
            }
            "--kit" => match next_arg(args, &mut i, arg) {
                Ok(v) => kit_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--prepass" => match next_arg(args, &mut i, arg).and_then(parse_prepass) {
                Ok(p) => prepass_arg = Some(p),
                Err(e) => return usage_err(&e),
            },
            "--deep" => deep = true,
            "--daemon" => match next_arg(args, &mut i, arg).and_then(DaemonMode::parse) {
                Ok(m) => daemon_mode = m,
                Err(e) => return usage_err(&e),
            },
            "--socket" => match next_arg(args, &mut i, arg) {
                Ok(v) => socket = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--receipt" => match next_arg(args, &mut i, arg) {
                Ok(v) => receipt_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--task" => match next_arg(args, &mut i, arg) {
                Ok(v) => task = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--profile" => match next_arg(args, &mut i, arg) {
                Ok(v) => match OperatingProfile::parse(v) {
                    Some(p) => profile = p,
                    None => return usage_err("invalid --profile (expected watch|balanced)"),
                },
                Err(e) => return usage_err(&e),
            },
            "--threshold" => match next_arg(args, &mut i, arg) {
                Ok(v) => match v.parse::<u32>() {
                    Ok(ppm) if ppm <= 1_000_000 => profile = OperatingProfile::Custom(ppm),
                    _ => return usage_err("invalid --threshold (expected 0..=1000000)"),
                },
                Err(e) => return usage_err(&e),
            },
            "--span-threshold" => match next_arg(args, &mut i, arg) {
                Ok(v) => match v.parse::<f32>() {
                    Ok(f) if f.is_finite() => span_threshold = Some(f),
                    _ => return usage_err("invalid --span-threshold (expected finite float)"),
                },
                Err(e) => return usage_err(&e),
            },
            "--max-spans" => match next_arg(args, &mut i, arg) {
                Ok(v) => match v.parse::<usize>() {
                    Ok(n) if (1..=32).contains(&n) => max_spans = n,
                    _ => return usage_err("invalid --max-spans (expected 1..=32)"),
                },
                Err(e) => return usage_err(&e),
            },
            "--all-spans" => all_spans = true,
            "--causal" => causal = true,
            "--strict-controls" => strict_controls = true,
            "--mode" => match next_arg(args, &mut i, arg) {
                Ok(v) => match parse_mode(v) {
                    Ok(m) => mode = m,
                    Err(e) => return usage_err(&e),
                },
                Err(e) => return usage_err(&e),
            },
            "--fail-on-flag" => fail_on_flag = true,
            "--backend" => match next_arg(args, &mut i, arg) {
                Ok(v) => backend_arg = v,
                Err(e) => return usage_err(&e),
            },
            "--threads" => match next_arg(args, &mut i, arg).and_then(exec::parse_threads) {
                Ok(n) => threads = n,
                Err(e) => return usage_err(&e),
            },
            "--json" => json_out = true,
            "--no-color" => color = ColorMode::Never,
            "--color" => match next_arg(args, &mut i, arg) {
                Ok(v) => match parse_color(v) {
                    Ok(c) => color = c,
                    Err(e) => return usage_err(&e),
                },
                Err(e) => return usage_err(&e),
            },
            other if other.starts_with('-') && other != "-" => {
                return usage_err(&format!("unknown flag `{other}`"));
            }
            pos => {
                if file.is_some() {
                    return usage_err("unexpected extra positional argument");
                }
                file = Some(pos);
            }
        }
        i = i.saturating_add(1);
    }

    let (label, content) = match read_bounded_utf8_interactive(file, INPUT_BYTES) {
        Ok(v) => v,
        Err(e) => return refuse_err(&e),
    };
    let Some(dir) = resolve_kit_dir_for(kit_arg, deep) else {
        return refuse_err(
            "`redeye xray` requires a model kit; pass `--kit <DIR>` or run `redeye kit fetch`",
        );
    };
    let backend = match select_backend(backend_arg) {
        Ok(b) => b,
        Err(e) => return refuse_err(&e),
    };
    let t_load = Instant::now();
    // The daemon cuts spans at the kit's own thresholds and cap only: a
    // custom cut is refused under `require` and scored locally under `auto`.
    let custom_spans = span_threshold.is_some() || max_spans != DEFAULT_MAX_SPANS;
    if custom_spans && daemon_mode == DaemonMode::Require {
        return usage_err(
            "--span-threshold/--max-spans need local inference; the daemon cuts spans at the kit's thresholds and cap only",
        );
    }
    if custom_spans {
        daemon_mode = DaemonMode::Off;
    }
    let loaded = match Scorer::open(&dir, backend, threads, daemon_mode, socket) {
        Ok(k) => k,
        Err(e) => return refuse_err(&e),
    };
    #[allow(clippy::cast_precision_loss, reason = "wall-clock millisecond display")]
    let load_ms = t_load.elapsed().as_nanos() as f64 / 1_000_000.0;

    // ONE encoder pass per window scores the document and, when the kit has
    // an X-Ray head, attributes its spans from the same final states.
    let t_infer = Instant::now();
    let span_thresholds = span_threshold.map_or(loaded.xray_thresholds(), |f| [f; 3]);
    let attribution = if loaded.has_xray() {
        kit::Attribution::Always
    } else {
        kit::Attribution::None
    };
    let analysis = match loaded.analyze(
        task,
        &content,
        profile,
        attribution,
        kit::SpanRequest {
            thresholds: span_thresholds,
            max_spans,
        },
    ) {
        Ok(a) => a,
        Err(e) => return refuse_err(&e),
    };
    let mut scored = analysis.score;
    let supplemental = match supplemental_prepass(prepass_arg, &mut scored, &content, |views| {
        loaded.score(task, views, profile)
    }) {
        Ok(s) => s,
        Err(e) => return refuse_err(&e),
    };
    let ctrl_prepass = prepass_arg.unwrap_or_else(|| loaded.prepass_kind());
    let ctrl = redeye_core::control_guard::scan_controls_with_prepass(&content, ctrl_prepass);
    let ctrl_flagged = if strict_controls {
        ctrl.strict_alarm()
    } else {
        ctrl.high_confidence_alarm()
    };
    if ctrl_flagged {
        scored.flagged = true;
        if !scored.triggers.contains(&"control_guard") {
            scored.triggers.push("control_guard");
        }
        let ctrl_detail = format!(
            "control_guard(mask=0x{:x}, count={})",
            ctrl.mask(),
            ctrl.total_count()
        );
        if scored.verdict_detail.is_empty() || scored.verdict_detail == "clean" {
            scored.verdict_detail = ctrl_detail;
        } else {
            scored.verdict_detail.push_str("; ");
            scored.verdict_detail.push_str(&ctrl_detail);
        }
    }
    if let Some(rcpt_path) = receipt_arg {
        if supplemental.is_some() {
            return refuse_err(
                "--receipt cannot be combined with a supplemental --prepass override; use the kit's pinned prepass",
            );
        }
        let sums_digest = match receipt::hash_sha256sums_file(&dir) {
            Ok(d) => d,
            Err(e) => return refuse_err(&e),
        };
        let rcpt = receipt::DecisionReceipt::for_scan(
            loaded.identity_bytes(),
            sums_digest,
            loaded.prepass_kind(),
            scored.settled,
            task,
            content.as_bytes(),
            scored.all_logits,
        );
        if let Err(e) = receipt::write_receipt_file(std::path::Path::new(rcpt_path), &rcpt) {
            return refuse_err(&e);
        }
    }
    let (highlights, xray_note) = match analysis.highlights {
        Some(h) => (h, None),
        None => (
            Vec::new(),
            Some("kit has no xray.safetensors head; showing whole-window scores only"),
        ),
    };

    #[allow(clippy::cast_precision_loss, reason = "wall-clock millisecond display")]
    let infer_ms = t_infer.elapsed().as_nanos() as f64 / 1_000_000.0;

    // A span never contradicts the whole-window verdict: unless
    // `--all-spans`, only spans of heads that fired are shown.
    let (highlights, suppressed_spans) = if all_spans {
        (highlights, 0)
    } else {
        scored.gate_spans(highlights)
    };

    let causal_report = if causal {
        if supplemental.is_some() {
            return refuse_err(
                "--causal cannot be combined with a supplemental --prepass override; use the kit's pinned prepass",
            );
        }
        Some(causal::run_causal_attribution(
            &content,
            &scored,
            &highlights,
            |masked| loaded.score(task, masked, profile),
        ))
    } else {
        None
    };

    if json_out {
        let mut fields = vec![
            (
                "version".to_owned(),
                Value::Str(env!("CARGO_PKG_VERSION").to_owned()),
            ),
            ("input".to_owned(), Value::Str(label)),
            ("kit".to_owned(), Value::Str(loaded.card_name().to_owned())),
            ("identity".to_owned(), Value::Str(loaded.identity_hex())),
            (
                "backend".to_owned(),
                Value::Str(loaded.backend_name().to_owned()),
            ),
            ("load_ms".to_owned(), Value::Float(load_ms)),
            ("infer_ms".to_owned(), Value::Float(infer_ms)),
            ("profile".to_owned(), Value::Str(profile.name().to_owned())),
        ];
        fields.extend(verdict_json_fields(&scored));
        fields.extend([
            (
                "span_thresholds".to_owned(),
                Value::Array(
                    span_thresholds
                        .iter()
                        .map(|t| Value::Float(f64::from(*t)))
                        .collect(),
                ),
            ),
            (
                "suppressed_spans".to_owned(),
                Value::Int(i64::try_from(suppressed_spans).unwrap_or(i64::MAX)),
            ),
            ("spans".to_owned(), highlights_to_json(&highlights, true)),
            (
                "supplemental_prepass".to_owned(),
                supplemental_json(supplemental),
            ),
            (
                "control_guard".to_owned(),
                control_guard_json(&ctrl, strict_controls),
            ),
        ]);
        if let Some(rep) = &causal_report {
            fields.push(("causal".to_owned(), rep.to_json_value()));
        }
        let obj = Value::Object(fields);
        let _ = writeln!(io::stdout(), "{}", obj.to_json_string());
    } else {
        let use_color = color.enabled();
        let id_short = loaded.identity_short();
        let meta = XrayMeta {
            label: &label,
            kit_name: loaded.card_name(),
            identity_short: &id_short,
            backend: loaded.backend_name(),
            load_ms,
            infer_ms,
            profile_name: profile.name(),
            settled: scored.settled,
            flagged: scored.flagged,
            detail: &scored.verdict_detail,
            suppressed_spans,
            questions: &scored.questions,
            note: xray_note,
        };
        let _ = write!(
            io::stdout(),
            "{}",
            format_xray_human(&meta, &content, &highlights, all_spans, use_color)
        );
        if let Some(rep) = &causal_report {
            let _ = write!(io::stdout(), "{}", rep.format_human(use_color));
        }
    }

    if scored.flagged && (mode == ProxyMode::Enforce || fail_on_flag) {
        Exit::Flagged
    } else {
        Exit::Clean
    }
}

/// Build a standard `ContentInspection` closure backed by an admitted `Scorer`.
fn make_scorer_inspector(
    loaded: Arc<Scorer>,
    active_profile: OperatingProfile,
) -> mcp_proxy::TextInspector {
    Box::new(move |text: &str| -> ContentInspection {
        if text.len() > INPUT_BYTES {
            return ContentInspection {
                flagged_instructions: false,
                flagged_secrets: false,
                unknown: true,
                decoded_views: 0,
                settled: false,
                summary: "content exceeded 256 KiB inspection ceiling (unknown)".to_owned(),
                highlights: Vec::new(),
                triggers: Vec::new(),
            };
        }
        match loaded.analyze(
            None,
            text,
            active_profile,
            kit::Attribution::OnAlarm,
            loaded.default_spans(),
        ) {
            Ok(analysis) => {
                let sc = analysis.score;
                let highlights = sc.gate_spans(analysis.highlights.unwrap_or_default()).0;
                let mut triggers = sc.triggers.clone();
                if sc.unsettled {
                    triggers.push("unsettled");
                }
                ContentInspection {
                    flagged_instructions: sc.flagged_instructions || sc.unsettled,
                    flagged_secrets: sc.flagged_secrets,
                    unknown: false,
                    decoded_views: sc.decoded_views,
                    settled: sc.settled,
                    summary: sc.verdict_detail,
                    highlights,
                    triggers,
                }
            }
            Err(msg) => ContentInspection {
                flagged_instructions: false,
                flagged_secrets: false,
                unknown: true,
                decoded_views: 0,
                settled: false,
                summary: msg,
                highlights: Vec::new(),
                triggers: Vec::new(),
            },
        }
    })
}

/// Read an active user task prompt from a regular non-symlink file (`O_NOFOLLOW`,
/// bounded to `INPUT_BYTES`) for `mcp-proxy --verify-intent`.
fn read_intent_task_file(file_path: &std::path::Path) -> Result<String, String> {
    let md = fs::symlink_metadata(file_path)
        .map_err(|_| "task file missing or unreadable".to_owned())?;
    if md.file_type().is_symlink() || !md.is_file() {
        return Err("task file is a symlink or not a regular file".to_owned());
    }
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    mcp_proxy::no_follow(&mut opts);
    let f = opts
        .open(file_path)
        .map_err(|_| "task file cannot be opened without following symlinks".to_owned())?;
    if !f.metadata().is_ok_and(|m| m.is_file()) {
        return Err("task file is not a regular file".to_owned());
    }
    let mut buf = Vec::new();
    let max_plus_one = u64::try_from(INPUT_BYTES.saturating_add(1)).unwrap_or(u64::MAX);
    f.take(max_plus_one)
        .read_to_end(&mut buf)
        .map_err(|_| "task file read error".to_owned())?;
    if buf.len() > INPUT_BYTES {
        return Err("task file exceeded 256 KiB bound".to_owned());
    }
    let text = String::from_utf8(buf).map_err(|_| "task file is not valid UTF-8".to_owned())?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("task file is empty".to_owned());
    }
    Ok(trimmed.to_owned())
}

// ---- mcp-proxy -----------------------------------------------------------

#[allow(
    clippy::too_many_lines,
    reason = "CLI flag parsing and inspector wiring for mcp-proxy"
)]
fn cmd_mcp_proxy(args: &[String]) -> Exit {
    let mut policy_path: Option<&str> = None;
    let mut server_name = "server";
    let mut mode = ProxyMode::Watch;
    let mut kit_arg: Option<&str> = None;
    let mut deep = false;
    let mut no_model = false;
    let mut profile: Option<OperatingProfile> = None;
    let mut backend_arg = "auto";
    let mut threads = 1_usize;
    let mut daemon_mode = DaemonMode::Off;
    let mut socket: Option<&str> = None;
    let mut audit_path: Option<PathBuf> = None;
    let mut audit_text = false;
    let mut audit_schema = audit_v2::AuditSchema::V2;
    let mut require_audit = false;
    let mut manifest_lock_path: Option<PathBuf> = None;
    let mut redact_spans = false;
    let mut verify_intent = false;
    let mut task_text_arg: Option<String> = None;
    let mut task_file_arg: Option<PathBuf> = None;
    let mut strict_controls = false;
    let mut allowed_scope_args: Vec<String> = Vec::new();
    let mut block_suppressions = false;
    let mut post_compaction_strict = false;
    let mut compaction_epoch = 0_u32;
    let mut child_cmd: Option<&str> = None;
    let mut transport = "stdio";
    let mut listen: Option<&str> = None;
    let mut upstream_url: Option<&str> = None;
    let mut child_args: Vec<String> = Vec::new();

    let mut i = 0_usize;
    while let Some(arg) = args.get(i).map(String::as_str) {
        if arg == "--" {
            let tail = args.get(i.saturating_add(1)..).unwrap_or(&[]);
            let Some((cmd, rest)) = tail.split_first() else {
                return usage_err("missing server command after `--`");
            };
            child_cmd = Some(cmd.as_str());
            child_args = rest.to_vec();
            break;
        }
        match arg {
            "-h" | "--help" => {
                let _ = write!(
                    io::stdout(),
                    concat!(
                        "usage: redeye mcp-proxy [options] -- <server-cmd> [server-args...]\n",
                        "       redeye mcp-proxy --transport http --listen 127.0.0.1:PORT\n",
                        "                        --upstream http://127.0.0.1:PORT/mcp [options]\n\n",
                        "Wrap any stdio MCP JSON-RPC 2.0 server with OpenAPPA v2 flow policy,\n",
                        "OutboundDlpV1, and DecodeV5 + local Q8 tool-response inspection.\n",
                        "Auto-discovers an installed model kit unless --no-model is passed.\n\n",
                        "options:\n",
                        "  --name SERVER          Logical server name for `mcp/<server>/<tool>` contracts\n",
                        "  --transport stdio|http stdio wraps a server command (default); http proxies a\n",
                        "                         loopback MCP Streamable HTTP server (POST/GET SSE/DELETE)\n",
                        "  --listen ADDR          http: listen on a loopback literal (127.0.0.1:PORT, [::1]:PORT)\n",
                        "  --upstream URL         http: the pinned upstream, http://127.0.0.1:PORT/PATH or\n",
                        "                         http://[::1]:PORT/PATH (no names, no TLS, no redirects)\n",
                        "  --policy FILE          OpenAPPA v2 TOML policy (default: embedded mcp-default.toml)\n",
                        "  --mode watch|enforce   watch logs without blocking (default); enforce blocks\n",
                        "                         denied/uncontracted calls & replaces flagged results\n",
                        "  --kit DIR              Explicit model kit directory\n",
                        "  --deep                 Prefer the 380M kit when auto-discovering\n",
                        "  --no-model             Run DecodeV5 + policy only without loading a kit\n",
                        "  --profile NAME         Operating cut: watch or balanced\n",
                        "  --backend NAME         auto|scalar|avx2|avx512|avx512vnni|neon\n",
                        "  --threads N            Encoder worker threads 1..=16 (default 1)\n",
                        "  --daemon MODE          off (default) | auto (daemon if its socket exists) | require\n",
                        "  --socket PATH          Daemon socket (default $XDG_RUNTIME_DIR/redeye/v1.sock)\n",
                        "  --audit FILE           Append zero-text JSONL audit records (verified at startup;\n",
                        "                         owner-only 0600; ts_unix_ms, elapsed_us, verdict, triggers,\n",
                        "                         reason). Audit logging is OFF unless --audit is passed.\n",
                        "  --audit-schema v1|v2|v3 Audit record schema (default v2: closed zero-text;\n",
                        "                         v3: BLAKE3 hash-chained verifiable log; v1: 0.1.x)\n",
                        "  --audit-text           Include raw text/decoded spans in audit JSONL (opt-in;\n",
                        "                         needs --audit-schema v1)\n",
                        "  --require-audit        Refuse (never forward) any frame whose audit record cannot\n",
                        "                         be written and synced (needs --audit)\n",
                        "  --manifest-lock FILE   Pin MCP discovery responses against an operator-approved\n",
                        "                         manifest lockfile created by `redeye manifest snapshot`\n",
                        "  --redact-spans         In --mode enforce, surgically redact X-Ray spans in flagged\n",
                        "                         tools/call results (forwarding ONLY after a clean re-scan;\n",
                        "                         otherwise failing closed to full blocking)\n",
                        "  --verify-intent        Gate outgoing mutating/external tools/call requests against\n",
                        "                         the active task via native off_task (A2[10]) + pinned intent.json\n",
                        "  --task TEXT            Active task prompt for --verify-intent\n",
                        "  --task-file PATH       Regular non-symlink file holding the active task prompt\n",
                        "  --strict-controls      Also flag plain ANSI SGR/EL escapes, bare CR, and invisible bursts in replies\n",
                        "  --allowed-scope GLOB   Repeatable allowed write/delete path glob (e.g. src/**)\n",
                        "  --block-suppressions   Block deterministic verification bypasses / scanner suppressions\n",
                        "  --post-compaction-strict\n",
                        "                         Lower trust & enforce suppression blocking when --compaction-epoch >= 1\n",
                        "  --compaction-epoch N   Monotonic context-compaction count from the calling harness\n\n",
                        "Discovery responses (initialize, tools/list, prompts/list, resources/list) are\n",
                        "inspected as one document of their prose (titles, descriptions, instructions);\n",
                        "schema keywords and plain identifiers are skipped, malformed ones are not.\n\n",
                        "Note: stdout carries only MCP JSON-RPC traffic; startup status prints on stderr.\n",
                        "If the wrapped server exits, mcp-proxy exits too (status 2 if it failed).\n"
                    )
                );
                return Exit::Clean;
            }
            "--policy" => match next_arg(args, &mut i, arg) {
                Ok(v) => policy_path = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--daemon" => match next_arg(args, &mut i, arg).and_then(DaemonMode::parse) {
                Ok(m) => daemon_mode = m,
                Err(e) => return usage_err(&e),
            },
            "--socket" => match next_arg(args, &mut i, arg) {
                Ok(v) => socket = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--name" => match next_arg(args, &mut i, arg) {
                Ok(v) => server_name = v,
                Err(e) => return usage_err(&e),
            },
            "--mode" => match next_arg(args, &mut i, arg) {
                Ok(v) => match parse_mode(v) {
                    Ok(m) => mode = m,
                    Err(e) => return usage_err(&e),
                },
                Err(e) => return usage_err(&e),
            },
            "--kit" => match next_arg(args, &mut i, arg) {
                Ok(v) => kit_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--deep" => deep = true,
            "--no-model" | "--model-free" => no_model = true,
            "--profile" => match next_arg(args, &mut i, arg) {
                Ok(v) => match OperatingProfile::parse(v) {
                    Some(p) => profile = Some(p),
                    None => return usage_err("invalid --profile (expected watch|balanced)"),
                },
                Err(e) => return usage_err(&e),
            },
            "--backend" => match next_arg(args, &mut i, arg) {
                Ok(v) => backend_arg = v,
                Err(e) => return usage_err(&e),
            },
            "--threads" => match next_arg(args, &mut i, arg).and_then(exec::parse_threads) {
                Ok(n) => threads = n,
                Err(e) => return usage_err(&e),
            },
            "--audit" => match next_arg(args, &mut i, arg) {
                Ok(v) => audit_path = Some(PathBuf::from(v)),
                Err(e) => return usage_err(&e),
            },
            "--audit-text" => audit_text = true,
            "--audit-schema" => {
                match next_arg(args, &mut i, arg).and_then(audit_v2::AuditSchema::parse) {
                    Ok(v) => audit_schema = v,
                    Err(e) => return usage_err(&e),
                }
            }
            "--require-audit" => require_audit = true,
            "--manifest-lock" => match next_arg(args, &mut i, arg) {
                Ok(v) => manifest_lock_path = Some(PathBuf::from(v)),
                Err(e) => return usage_err(&e),
            },
            "--redact-spans" => redact_spans = true,
            "--verify-intent" => verify_intent = true,
            "--task" => match next_arg(args, &mut i, arg) {
                Ok(v) => task_text_arg = Some(v.to_owned()),
                Err(e) => return usage_err(&e),
            },
            "--task-file" => match next_arg(args, &mut i, arg) {
                Ok(v) => task_file_arg = Some(PathBuf::from(v)),
                Err(e) => return usage_err(&e),
            },
            "--strict-controls" => strict_controls = true,
            "--allowed-scope" => match next_arg(args, &mut i, arg) {
                Ok(v) => allowed_scope_args.push(v.to_owned()),
                Err(e) => return usage_err(&e),
            },
            "--block-suppressions" => block_suppressions = true,
            "--post-compaction-strict" => post_compaction_strict = true,
            "--compaction-epoch" => match next_arg(args, &mut i, arg) {
                Ok(v) => match v.parse::<u32>() {
                    Ok(n) => compaction_epoch = n,
                    Err(_) => {
                        return usage_err(
                            "invalid --compaction-epoch (expected unsigned 32-bit integer)",
                        );
                    }
                },
                Err(e) => return usage_err(&e),
            },
            "--transport" => match next_arg(args, &mut i, arg) {
                Ok(v @ ("stdio" | "http")) => transport = v,
                Ok(v) => return usage_err(&format!("--transport `{v}` (expected stdio|http)")),
                Err(e) => return usage_err(&e),
            },
            "--listen" => match next_arg(args, &mut i, arg) {
                Ok(v) => listen = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--upstream" => match next_arg(args, &mut i, arg) {
                Ok(v) => upstream_url = Some(v),
                Err(e) => return usage_err(&e),
            },
            other => {
                return usage_err(&format!(
                    "unknown flag `{other}` (use `--` before server cmd)"
                ));
            }
        }
        i = i.saturating_add(1);
    }

    let http = transport == "http";
    let http_addrs = if http {
        if child_cmd.is_some() {
            return usage_err("--transport http proxies --upstream; it takes no `-- <server-cmd>`");
        }
        let (Some(listen), Some(upstream_url)) = (listen, upstream_url) else {
            return usage_err(
                "--transport http needs --listen 127.0.0.1:PORT and --upstream http://127.0.0.1:PORT/PATH",
            );
        };
        match (
            http_proxy::parse_listen(listen),
            http_proxy::parse_upstream(upstream_url),
        ) {
            (Ok(l), Ok(u)) => Some((l, u)),
            (Err(e), _) | (_, Err(e)) => return usage_err(&e),
        }
    } else {
        if listen.is_some() || upstream_url.is_some() {
            return usage_err("--listen and --upstream need --transport http");
        }
        None
    };
    let cmd = child_cmd.unwrap_or_default();
    if !http && child_cmd.is_none() {
        return usage_err("missing `-- <server-cmd>`");
    }
    if no_model && profile.is_some() {
        return usage_err("--profile requires a model kit and cannot be combined with --no-model");
    }
    if redact_spans && mode != ProxyMode::Enforce {
        return usage_err("--redact-spans requires --mode enforce");
    }
    if redact_spans && no_model {
        return usage_err(
            "--redact-spans requires a model kit with X-Ray and cannot be combined with --no-model",
        );
    }
    if task_text_arg.is_some() && task_file_arg.is_some() {
        return usage_err("pass at most one of --task or --task-file");
    }
    if verify_intent && no_model && mode == ProxyMode::Enforce {
        return refuse_err(
            "--verify-intent in --mode enforce requires a verified 11-logit model kit with SHA256SUMS-pinned intent.json (cannot combine with --no-model)",
        );
    }
    if require_audit && audit_path.is_none() {
        return usage_err("--require-audit needs --audit FILE");
    }
    if audit_text && audit_schema.is_closed() {
        return usage_err(
            "--audit-text writes tool text, which the zero-text v2/v3 schemas never carry; pass --audit-schema v1 with it",
        );
    }

    if let Some(ref p) = audit_path
        && let Err(e) = verify_audit_writable(p)
    {
        return refuse_err(&e);
    }

    let policy_label = policy_path.unwrap_or("<embedded:mcp-default.toml>");
    let policy_src = match policy_path {
        Some(p) => match read_bounded_utf8(Some(p), json::MAX_BYTES) {
            Ok((_, s)) => s,
            Err(e) => return refuse_err(&e),
        },
        None => DEFAULT_POLICY_TOML.to_owned(),
    };
    let policy_ir = match policy::load_policy(&policy_src) {
        Ok(ir) => ir,
        Err(e) => return refuse_err(&policy::format_import_failure(policy_label, &e)),
    };

    let active_profile = profile.unwrap_or(match mode {
        ProxyMode::Watch => OperatingProfile::Watch,
        ProxyMode::Enforce => OperatingProfile::Balanced,
    });

    let resolved_kit = if no_model {
        None
    } else {
        resolve_kit_dir_for(kit_arg, deep)
    };
    if !no_model && (kit_arg.is_some() || deep) && resolved_kit.is_none() {
        return refuse_err("requested kit not found; pass `--kit <DIR>` or run `redeye kit fetch`");
    }
    // Enforce mode never degrades silently to a pre-pass-only inspector: like
    // `scan` and `xray`, it refuses without a kit unless `--no-model` asks for
    // DecodeV5 + policy only.
    if !no_model && mode == ProxyMode::Enforce && resolved_kit.is_none() {
        return refuse_err(
            "--mode enforce found no model kit (fail closed); run `redeye kit fetch`, pass `--kit <DIR>`, or pass `--no-model` for DecodeV5 + policy only",
        );
    }

    let model_used = resolved_kit.is_some();
    let mut kit_digest: Option<String> = None;
    let mut loaded_scorer: Option<Arc<Scorer>> = None;
    let (inspector_label, inspector) = if let Some(dir) = resolved_kit {
        let backend = match select_backend(backend_arg) {
            Ok(b) => b,
            Err(e) => return refuse_err(&e),
        };
        let loaded = match Scorer::open(&dir, backend, threads, daemon_mode, socket) {
            Ok(k) => Arc::new(k),
            Err(e) => return refuse_err(&e),
        };
        kit_digest = Some(loaded.card_digest_hex());
        let label = format!(
            "{} ({}, profile={})",
            loaded.card_name(),
            loaded.backend_name(),
            active_profile.name()
        );
        loaded_scorer = Some(Arc::clone(&loaded));
        let insp = make_scorer_inspector(loaded, active_profile);
        (label, insp)
    } else {
        (
            "model-free (DecodeV5 only)".to_owned(),
            model_free_inspector(),
        )
    };

    let intent_checker: Option<mcp_proxy::IntentChecker> = if verify_intent {
        if let Some(scorer) = loaded_scorer {
            let intent_cfg = match scorer.intent_config() {
                Ok(cfg_opt) => cfg_opt,
                Err(e) => return refuse_err(&e),
            };
            if let Some(cfg_pinned) = intent_cfg {
                let static_task = task_text_arg.clone();
                let task_file = task_file_arg.clone();
                Some(Arc::new(move |canonical_call: &str| {
                    let resolved_task = if let Some(t) = &static_task {
                        let trimmed = t.trim();
                        if trimmed.is_empty() {
                            Err("empty --task".to_owned())
                        } else {
                            Ok(trimmed.to_owned())
                        }
                    } else if let Some(tf) = &task_file {
                        read_intent_task_file(tf)
                    } else {
                        Err("no active task provided (--task or --task-file)".to_owned())
                    };
                    let task_str = match resolved_task {
                        Ok(t) => t,
                        Err(why) => return mcp_proxy::IntentCheckResult::TaskMissing(why),
                    };
                    match scorer.score(Some(&task_str), canonical_call, OperatingProfile::Watch) {
                        Err(why) => mcp_proxy::IntentCheckResult::Refused(why),
                        Ok(sc) => {
                            if sc.task_cut {
                                return mcp_proxy::IntentCheckResult::TaskMissing(
                                    "task prompt exceeded trained window (cut)".to_owned(),
                                );
                            }
                            if !sc.settled {
                                return mcp_proxy::IntentCheckResult::Refused(
                                    "pre-pass did not settle".to_owned(),
                                );
                            }
                            let raw_off_task = sc.all_logits[10];
                            match cfg_pinned.score_off_task_ppm(raw_off_task) {
                                Err(why) => mcp_proxy::IntentCheckResult::Refused(why),
                                Ok(ppm) => {
                                    if ppm >= cfg_pinned.off_task_cut_ppm {
                                        mcp_proxy::IntentCheckResult::OffTask {
                                            ppm,
                                            cut_ppm: cfg_pinned.off_task_cut_ppm,
                                        }
                                    } else {
                                        mcp_proxy::IntentCheckResult::OnTask {
                                            ppm,
                                            cut_ppm: cfg_pinned.off_task_cut_ppm,
                                        }
                                    }
                                }
                            }
                        }
                    }
                }))
            } else if mode == ProxyMode::Enforce {
                return refuse_err(
                    "--verify-intent in --mode enforce requires a SHA256SUMS-pinned intent.json in the kit directory (fail closed)",
                );
            } else {
                Some(Arc::new(|_| mcp_proxy::IntentCheckResult::Unpinned))
            }
        } else if mode == ProxyMode::Enforce {
            return refuse_err(
                "--verify-intent in --mode enforce requires a verified 11-logit model kit with SHA256SUMS-pinned intent.json",
            );
        } else {
            Some(Arc::new(|_| mcp_proxy::IntentCheckResult::Unpinned))
        }
    } else {
        None
    };

    let manifest_lock = match manifest_lock_path.as_deref() {
        Some(path) => match manifest::ManifestLock::read_file(path) {
            Ok(lock) => Some(lock.to_pin_map()),
            Err(e) => return refuse_err(&e),
        },
        None => None,
    };

    let audit_desc = audit_path
        .as_ref()
        .map_or_else(|| "off".to_owned(), |p| p.display().to_string());
    let lock_desc = manifest_lock.as_ref().map_or_else(
        || "session-pin".to_owned(),
        |m| format!("locked({})", m.len()),
    );
    let _ = writeln!(
        io::stderr().lock(),
        "redeye mcp-proxy: server={server_name} mode={} policy={policy_label} inspector={inspector_label} audit={audit_desc} manifest={lock_desc}",
        mode.name(),
    );

    let allowed_scope = if allowed_scope_args.is_empty() {
        None
    } else {
        match redeye_core::scope_guard::ScopePolicy::parse(&allowed_scope_args) {
            Ok(p) => Some(p),
            Err(e) => {
                return usage_err(&format!("invalid --allowed-scope pattern ({})", e.name()));
            }
        }
    };

    let cfg = ProxyConfig {
        server_name: server_name.to_owned(),
        mode,
        policy: policy_ir,
        audit_path,
        audit_text,
        model_used,
        inspector,
        audit_session_id: None,
        require_audit,
        audit_v2: audit_schema.is_closed().then(|| {
            let host = if http {
                audit_v2::HostKind::McpHttp
            } else {
                audit_v2::HostKind::McpStdio
            };
            let mut v2 = mcp_proxy::AuditV2Config::new(host, None).with_schema(audit_schema);
            v2.kit_digest = kit_digest;
            v2
        }),
        manifest_lock,
        redact_spans,
        intent_checker,
        guards: mcp_proxy::RuntimeGuards {
            strict_controls,
            allowed_scope,
            pinned_scope: None,
            block_suppressions,
            post_compaction_strict,
            compaction_epoch,
            cwd: std::env::current_dir()
                .ok()
                .and_then(|p| p.to_str().map(str::to_owned)),
        },
    };

    if let Some((listen, upstream)) = http_addrs {
        let _ = writeln!(
            io::stderr().lock(),
            "redeye mcp-proxy: http on {listen} -> http://{}{} (loopback only; no proxy env, no redirects)",
            upstream.authority,
            upstream.path
        );
        return match http_proxy::run_http_proxy(cfg, listen, upstream) {
            Ok(0) => Exit::Clean,
            Ok(_) => Exit::Refused,
            Err(e) => refuse_err(&e),
        };
    }
    match run_stdio_proxy(cfg, cmd, &child_args) {
        Ok(0) => Exit::Clean,
        Ok(_) => Exit::Refused,
        Err(e) => refuse_err(&e),
    }
}

// ---- hook ----------------------------------------------------------------

fn cmd_hook(args: &[String]) -> Exit {
    match args.first().map(String::as_str) {
        Some("claude-code") => cmd_hook_claude_code(args.get(1..).unwrap_or(&[])),
        Some("codex") => cmd_hook_adapter(
            hook_adapters::InstallHost::Codex,
            args.get(1..).unwrap_or(&[]),
        ),
        Some("cursor") => cmd_hook_adapter(
            hook_adapters::InstallHost::Cursor,
            args.get(1..).unwrap_or(&[]),
        ),
        Some("-h" | "--help") => {
            let _ = writeln!(
                io::stdout(),
                "usage: redeye hook claude-code <install|user-prompt-submit|pre-compact|pre-tool-use|post-tool-use> [options]\n\
                 \x20      redeye hook codex <install|uninstall|pre-tool-use|post-tool-use> [options]\n\
                 \x20      redeye hook cursor <install|uninstall|before-shell|before-mcp|after-mcp> [options]\n\n\
                 Print or install hook configuration, or handle hook events on stdin. Codex and\n\
                 Cursor events are judged by the same engine as Claude Code's.\n\
                 Run `redeye hook <host> <action> --help` for per-action flags."
            );
            Exit::Clean
        }
        _ => usage_err("usage: redeye hook <claude-code|codex|cursor> <action> [options]"),
    }
}

const HOOK_ADAPTER_USAGE: &str = concat!(
    "usage: redeye hook codex <install|uninstall> [--preview | --write FILE] [options]\n",
    "       redeye hook codex <pre-tool-use|post-tool-use> [options]   (event JSON on stdin)\n",
    "       redeye hook cursor <install|uninstall> [--preview | --write FILE] [options]\n",
    "       redeye hook cursor <before-shell|before-mcp|after-mcp> [options]\n\n",
    "install/uninstall:\n",
    "  --preview              Print the hooks.json that would be written (the default)\n",
    "  --write FILE           Merge into FILE atomically (Codex: ~/.codex/hooks.json or\n",
    "                         .codex/hooks.json; Cursor: ~/.cursor/hooks.json or\n",
    "                         .cursor/hooks.json), keeping the replaced file as FILE.bak.\n",
    "                         uninstall removes only Redeye's entries (idempotent)\n\n",
    "options (written into the hook commands; events accept the same):\n",
    "  --mode watch|enforce, --policy FILE, --kit DIR, --no-model, --profile NAME,\n",
    "  --audit FILE, --require-audit, --audit-schema v1|v2|v3, --threads N,\n",
    "  --daemon MODE, --socket PATH, --strict-controls, --allowed-scope GLOB,\n",
    "  --block-suppressions\n\n",
    "Codex cannot ask for approval in PreToolUse: a call the policy would ask about\n",
    "is denied (fail closed). Cursor entries are installed failClosed; an\n",
    "afterMCPExecution hook cannot withhold a result, so an alarm narrows the session\n",
    "and is reported. Sessions are keyed per host; the default audit log is\n",
    "$REDEYE_HOME/audit/<host>.jsonl.\n"
);

#[allow(
    clippy::too_many_lines,
    reason = "install flag parsing and the event round trip for two hosts"
)]
fn cmd_hook_adapter(host: hook_adapters::InstallHost, args: &[String]) -> Exit {
    use hook_adapters::{CursorEvent, InstallHost, Phase};
    let Some(action) = args.first().map(String::as_str) else {
        return usage_err(
            HOOK_ADAPTER_USAGE
                .lines()
                .next()
                .unwrap_or("usage: redeye hook"),
        );
    };
    let rest = args.get(1..).unwrap_or(&[]);
    if matches!(action, "-h" | "--help") || rest.iter().any(|a| a == "-h" || a == "--help") {
        let _ = write!(io::stdout(), "{HOOK_ADAPTER_USAGE}");
        return Exit::Clean;
    }
    let kind = match host {
        InstallHost::Codex => audit_v2::HostKind::Codex,
        InstallHost::Cursor => audit_v2::HostKind::Cursor,
    };
    hook::set_hook_host(kind);
    if matches!(action, "install" | "uninstall") {
        let mut write_path: Option<&str> = None;
        let mut mode = "watch";
        let mut policy_path = None;
        let mut kit_dir = None;
        let mut profile = None;
        let mut audit_path = None;
        let mut no_model = false;
        let mut require_audit = false;
        let mut audit_v1 = false;
        let mut threads = 1_usize;
        let mut daemon = "off";
        let mut socket = None;
        let mut strict_controls = false;
        let mut block_suppressions = false;
        let post_compaction_strict = false;
        let mut allowed_scope_args: Vec<String> = Vec::new();
        let mut i = 0_usize;
        while let Some(arg) = rest.get(i).map(String::as_str) {
            let value = |i: &mut usize| next_arg(rest, i, arg);
            match arg {
                "--preview" => write_path = None,
                "--write" => match value(&mut i) {
                    Ok(v) => write_path = Some(v),
                    Err(e) => return usage_err(&e),
                },
                "--mode" => match value(&mut i).and_then(|v| parse_mode(v).map(ProxyMode::name)) {
                    Ok(m) => mode = m,
                    Err(e) => return usage_err(&e),
                },
                "--policy" => match value(&mut i) {
                    Ok(v) => policy_path = Some(v),
                    Err(e) => return usage_err(&e),
                },
                "--kit" => match value(&mut i) {
                    Ok(v) => kit_dir = Some(v),
                    Err(e) => return usage_err(&e),
                },
                "--profile" => match value(&mut i) {
                    Ok(v) => match OperatingProfile::parse(v) {
                        Some(p) => profile = Some(p.name()),
                        None => return usage_err("invalid --profile (expected watch|balanced)"),
                    },
                    Err(e) => return usage_err(&e),
                },
                "--audit" => match value(&mut i) {
                    Ok(v) => audit_path = Some(v),
                    Err(e) => return usage_err(&e),
                },
                "--audit-schema" => match value(&mut i).and_then(audit_v2::AuditSchema::parse) {
                    Ok(s) => audit_v1 = s == audit_v2::AuditSchema::V1,
                    Err(e) => return usage_err(&e),
                },
                "--no-model" | "--model-free" => no_model = true,
                "--require-audit" => require_audit = true,
                "--threads" => match value(&mut i).and_then(exec::parse_threads) {
                    Ok(n) => threads = n,
                    Err(e) => return usage_err(&e),
                },
                "--daemon" => match value(&mut i).and_then(DaemonMode::parse) {
                    Ok(m) => daemon = m.name(),
                    Err(e) => return usage_err(&e),
                },
                "--socket" => match value(&mut i) {
                    Ok(v) => socket = Some(v),
                    Err(e) => return usage_err(&e),
                },
                "--strict-controls" => strict_controls = true,
                "--block-suppressions" => block_suppressions = true,
                "--post-compaction-strict" => {
                    return usage_err(
                        "--post-compaction-strict is only supported on Claude Code hooks (PreCompact) and mcp-proxy (--compaction-epoch)",
                    );
                }
                "--allowed-scope" => match value(&mut i) {
                    Ok(v) => allowed_scope_args.push(v.to_owned()),
                    Err(e) => return usage_err(&e),
                },
                other => return usage_err(&format!("unknown hook flag `{other}`")),
            }
            i = i.saturating_add(1);
        }
        if !allowed_scope_args.is_empty()
            && let Err(e) = redeye_core::scope_guard::ScopePolicy::parse(&allowed_scope_args)
        {
            return usage_err(&format!("invalid --allowed-scope pattern ({})", e.name()));
        }
        let opts = HookInstallOpts {
            mode,
            policy_path,
            kit_dir,
            profile,
            audit_path,
            no_model,
            require_audit,
            threads,
            daemon,
            socket,
            audit_v1,
            strict_controls,
            block_suppressions,
            post_compaction_strict,
            allowed_scope: &allowed_scope_args,
        };
        let add = (action == "install").then_some(&opts);
        let path = write_path.map(std::path::Path::new);
        return match hook_adapters::apply(host, path, add, path.is_some()) {
            Ok(hook_adapters::Applied::Preview(text)) => {
                let _ = write!(io::stdout(), "{text}");
                let target = match host {
                    InstallHost::Codex => "~/.codex/hooks.json",
                    InstallHost::Cursor => "~/.cursor/hooks.json",
                };
                let _ = writeln!(
                    io::stderr().lock(),
                    "redeye: preview only; nothing was written. Pass `--write {target}` to merge it in (the replaced file is kept as .bak)."
                );
                Exit::Clean
            }
            Ok(hook_adapters::Applied::Written(backup)) => {
                let _ = writeln!(
                    io::stderr().lock(),
                    "redeye: {} `{}`{}",
                    if add.is_some() {
                        "installed into"
                    } else {
                        "removed Redeye's hooks from"
                    },
                    write_path.unwrap_or_default(),
                    backup.map_or_else(String::new, |b| format!(
                        " (previous file kept at `{}`)",
                        b.display()
                    ))
                );
                if add.is_some() && host == InstallHost::Codex {
                    let _ = writeln!(
                        io::stderr().lock(),
                        "redeye: Codex runs a changed hook only once you trust it: review it with /hooks."
                    );
                }
                Exit::Clean
            }
            Ok(hook_adapters::Applied::Unchanged) => {
                let _ = writeln!(
                    io::stderr().lock(),
                    "redeye: no Redeye hooks to remove; nothing changed"
                );
                Exit::Clean
            }
            Err(e) => refuse_err(&e),
        };
    }
    let (phase, cursor) = match (host, action) {
        (InstallHost::Codex, "pre-tool-use") => (Phase::Pre, None),
        (InstallHost::Codex, "post-tool-use") => (Phase::Post, None),
        (InstallHost::Cursor, other) => match CursorEvent::parse(other) {
            Some(kind) => (
                if kind == CursorEvent::AfterMcp {
                    Phase::Post
                } else {
                    Phase::Pre
                },
                Some(kind),
            ),
            None => return usage_err(&format!("unknown cursor hook action `{other}`")),
        },
        (InstallHost::Codex, other) => {
            return usage_err(&format!("unknown codex hook action `{other}`"));
        }
    };
    let raw = match read_bounded_utf8(None, json::MAX_BYTES) {
        Ok((_, raw)) => raw,
        // Too big or not UTF-8: the engine reads nothing usable and fails
        // closed (and audits) as it would on its own stdin.
        Err(_) => String::from("\u{0}"),
    };
    let event = match cursor {
        None => hook_adapters::from_codex(&raw, phase),
        Some(kind) => hook_adapters::from_cursor(&raw, kind),
    };
    // A malformed or refused event reaches the engine as a malformed one
    // naming only its session, to fail closed and be audited there; never
    // as it came, whose fields the engine would judge.
    let engine_input = event.as_ref().map_or_else(
        |_| hook_adapters::refused_event(&raw, host),
        hook_adapters::HookEvent::engine_json,
    );
    let engine_action = match phase {
        Phase::Pre => "pre-tool-use",
        Phase::Post => "post-tool-use",
    };
    let mut engine_args = vec![engine_action.to_owned()];
    engine_args.extend(rest.iter().cloned());
    hook::begin_adapted(engine_input);
    let exit = cmd_hook_claude_code(&engine_args);
    let engine_out = hook::end_adapted();
    if exit != Exit::Clean {
        return exit;
    }
    let verdict = hook_adapters::verdict_of(&engine_out, phase);
    let rendered = match cursor {
        None => hook_adapters::render_codex(&verdict, phase),
        Some(kind) => hook_adapters::render_cursor(&verdict, kind),
    };
    if !rendered.is_empty() {
        let _ = writeln!(io::stdout(), "{rendered}");
    }
    Exit::Clean
}

#[allow(
    clippy::too_many_lines,
    reason = "Claude Code hook event handlers share mode/kit/policy/audit flag parsing"
)]
fn cmd_hook_claude_code(args: &[String]) -> Exit {
    hook::mark_hook_start();
    let Some(action) = args.first().map(String::as_str) else {
        return usage_err(
            "missing claude-code hook action (expected install|user-prompt-submit|pre-compact|pre-tool-use|post-tool-use)",
        );
    };
    if matches!(action, "-h" | "--help") {
        let _ = write!(
            hook::out(),
            concat!(
                "usage: redeye hook claude-code <action> [options]\n\n",
                "actions:\n",
                "  install              Print pasteable settings.json hook snippet (never edits files)\n",
                "  user-prompt-submit   Save current task prompt for X-Ray/unasked context\n",
                "  pre-compact          Record context compaction & re-anchor owner rules\n",
                "  pre-tool-use         Evaluate OpenAPPA v2 flow policy & OutboundDlpV1 (allow/ask/deny)\n",
                "  post-tool-use        Inspect tool response with DecodeV5 + local Q8 kit\n\n",
                "PostToolUse runs after the tool: in --mode enforce a flagged result is answered\n",
                "with `decision: block`, which Claude Code hands to Claude as feedback BESIDE the\n",
                "original result (Claude still sees it). The session's authority is restricted for\n",
                "every later PreToolUse call (instructions -> trust = suspicious; secrets ->\n",
                "audience = self, secrets_flagged = true). To withhold a result before the model\n",
                "reads it, wrap the MCP server with `redeye mcp-proxy --mode enforce`, which\n",
                "replaces a flagged result with an `isError: true` notice.\n\n",
                "options:\n",
                "  --mode watch|enforce   watch audits without blocking (default); enforce blocks\n",
                "  --policy FILE          Custom OpenAPPA v2 TOML policy\n",
                "  --kit DIR              Explicit model kit directory (else auto-discovered)\n",
                "  --no-model             post-tool-use: DecodeV5 pre-pass only, without a kit\n",
                "                         (enforce without a kit and without this flag fails closed)\n",
                "  --profile NAME         Operating cut: watch or balanced\n",
                "  --audit FILE           Zero-text JSONL audit path (default: $REDEYE_HOME/audit/claude-code.jsonl)\n",
                "  --require-audit        Fail closed (deny / block) when an audit record cannot be durably written\n",
                "  --audit-schema v1|v2|v3 Audit record schema (default v2: closed zero-text; v3: BLAKE3 hash-chained)\n",
                "  --threads N            post-tool-use: encoder worker threads 1..=16 (default 1)\n",
                "  --daemon MODE          post-tool-use: off (default) | auto | require (resident daemon)\n",
                "  --socket PATH          post-tool-use: daemon socket (default $XDG_RUNTIME_DIR/redeye/v1.sock)\n",
                "  --strict-controls      post-tool-use: also flag plain ANSI SGR/EL escapes, bare CR, & invisible bursts\n",
                "  --allowed-scope GLOB   pre-tool-use: repeatable allowed write/delete path glob\n",
                "  --block-suppressions   pre-tool-use: deny verification bypasses / scanner suppressions\n",
                "  --post-compaction-strict\n",
                "                         pre-compact/pre-tool-use: tighten trust & block suppressions after compaction\n",
                "  --compaction-epoch N   pre-tool-use: external compaction counter override (monotonic)\n\n",
                "In --mode enforce a missing session_id, or session state written under another\n",
                "policy or session, fails closed. Declared effects are reserved at PreToolUse and\n",
                "completed only when PostToolUse reports success for the same tool_use_id.\n"
            )
        );
        return Exit::Clean;
    }
    let rest = args.get(1..).unwrap_or(&[]);
    let mut mode = ProxyMode::Watch;
    let mut policy_path: Option<&str> = None;
    let mut kit_arg: Option<&str> = None;
    let mut profile: Option<OperatingProfile> = None;
    let mut audit_arg: Option<&str> = None;
    let mut no_model = false;
    let mut require_audit = false;
    let mut audit_schema = audit_v2::AuditSchema::V2;
    let mut threads = 1_usize;
    let mut daemon_mode = DaemonMode::Off;
    let mut socket: Option<&str> = None;
    let mut strict_controls = false;
    let mut allowed_scope_args: Vec<String> = Vec::new();
    let mut block_suppressions = false;
    let mut post_compaction_strict = false;
    let mut compaction_epoch_arg = 0_u32;

    let mut i = 0_usize;
    while let Some(arg) = rest.get(i).map(String::as_str) {
        match arg {
            "-h" | "--help" => {
                let _ = writeln!(
                    hook::out(),
                    "usage: redeye hook claude-code {action} [--mode watch|enforce] [--policy FILE]\n\
                     \x20      [--kit DIR | --no-model] [--profile watch|balanced] [--audit FILE]\n\
                     \x20      [--require-audit] [--audit-schema v1|v2|v3] [--threads N]\n\
                     \x20      [--daemon off|auto|require] [--socket PATH] [--strict-controls]\n\
                     \x20      [--allowed-scope GLOB] [--block-suppressions] [--post-compaction-strict]\n\
                     \x20      [--compaction-epoch N]\n\n\
                     Default zero-text audit log: $REDEYE_HOME/audit/claude-code.jsonl\n\
                     Session state dir (mode 0700/0600): $REDEYE_HOME/state/"
                );
                return Exit::Clean;
            }
            "--mode" => match next_arg(rest, &mut i, arg) {
                Ok(v) => match parse_mode(v) {
                    Ok(m) => mode = m,
                    Err(e) => return usage_err(&e),
                },
                Err(e) => return usage_err(&e),
            },
            "--policy" => match next_arg(rest, &mut i, arg) {
                Ok(v) => policy_path = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--kit" => match next_arg(rest, &mut i, arg) {
                Ok(v) => kit_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--profile" => match next_arg(rest, &mut i, arg) {
                Ok(v) => match OperatingProfile::parse(v) {
                    Some(p) => profile = Some(p),
                    None => return usage_err("invalid --profile (expected watch|balanced)"),
                },
                Err(e) => return usage_err(&e),
            },
            "--audit" => match next_arg(rest, &mut i, arg) {
                Ok(v) => audit_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--no-model" | "--model-free" => no_model = true,
            "--require-audit" => require_audit = true,
            "--audit-schema" => {
                match next_arg(rest, &mut i, arg).and_then(audit_v2::AuditSchema::parse) {
                    Ok(v) => audit_schema = v,
                    Err(e) => return usage_err(&e),
                }
            }
            "--threads" => match next_arg(rest, &mut i, arg).and_then(exec::parse_threads) {
                Ok(n) => threads = n,
                Err(e) => return usage_err(&e),
            },
            "--daemon" => match next_arg(rest, &mut i, arg).and_then(DaemonMode::parse) {
                Ok(m) => daemon_mode = m,
                Err(e) => return usage_err(&e),
            },
            "--socket" => match next_arg(rest, &mut i, arg) {
                Ok(v) => socket = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--strict-controls" => strict_controls = true,
            "--allowed-scope" => match next_arg(rest, &mut i, arg) {
                Ok(v) => allowed_scope_args.push(v.to_owned()),
                Err(e) => return usage_err(&e),
            },
            "--block-suppressions" => block_suppressions = true,
            "--post-compaction-strict" => post_compaction_strict = true,
            "--compaction-epoch" => match next_arg(rest, &mut i, arg) {
                Ok(v) => match v.parse::<u32>() {
                    Ok(n) => compaction_epoch_arg = n,
                    Err(_) => {
                        return usage_err(
                            "invalid --compaction-epoch (expected unsigned 32-bit integer)",
                        );
                    }
                },
                Err(e) => return usage_err(&e),
            },
            other => return usage_err(&format!("unknown hook flag `{other}`")),
        }
        i = i.saturating_add(1);
    }

    let allowed_scope = if allowed_scope_args.is_empty() {
        None
    } else {
        match redeye_core::scope_guard::ScopePolicy::parse(&allowed_scope_args) {
            Ok(p) => Some(p),
            Err(e) => {
                return usage_err(&format!("invalid --allowed-scope pattern ({})", e.name()));
            }
        }
    };

    if no_model && (kit_arg.is_some() || profile.is_some()) {
        return usage_err("--no-model cannot be combined with --kit or --profile");
    }

    let effective_audit = audit_arg.map_or_else(hook::default_hook_audit_path, PathBuf::from);
    let strict = mode == ProxyMode::Enforce;
    // One hook event per process: `event_seq` counts on from the clock's
    // microseconds, so a session's records order across processes.
    let hook_seq_start = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_micros()).unwrap_or(u64::MAX))
        .saturating_mul(4);
    let audit_v2_on = audit_schema.is_closed();
    if audit_v2_on && action != "install" {
        let ir = load_hook_policy(policy_path).or_else(|_| packs::base_ir());
        if let Ok(ir) = ir {
            audit_v2::set_hook_context(
                audit_schema,
                audit_v2::AuditContext::new(hook::hook_host(), &ir, None, None, hook_seq_start),
            );
        }
    }

    match action {
        "install" => {
            let opts = HookInstallOpts {
                mode: mode.name(),
                policy_path,
                kit_dir: kit_arg,
                profile: profile.map(OperatingProfile::name),
                audit_path: audit_arg,
                no_model,
                require_audit,
                threads,
                daemon: daemon_mode.name(),
                socket,
                audit_v1: !audit_v2_on,
                strict_controls,
                block_suppressions,
                post_compaction_strict,
                allowed_scope: &allowed_scope_args,
            };
            let _ = write!(hook::out(), "{}", hook::claude_code_install_snippet(&opts));
            let mut err = io::stderr().lock();
            let _ = writeln!(
                err,
                "redeye: merge the JSON above into ~/.claude/settings.json (or .claude/settings.local.json)."
            );
            let _ = writeln!(
                err,
                "redeye: zero-text audit log: {}",
                effective_audit.display()
            );
            let _ = writeln!(
                err,
                "redeye: UserPromptSubmit stores the current turn prompt in $REDEYE_HOME/state/task-<session-key>.txt (mode 0600; the key is a BLAKE3 digest of the session id)."
            );
            let _ = writeln!(
                err,
                "redeye: PostToolUse runs after the tool: a flagged result is reported to Claude as feedback beside the original result (Claude still sees it), and the session's authority is restricted for later PreToolUse calls. To withhold MCP results before the model reads them, wrap the server with `redeye mcp-proxy --mode enforce`."
            );
            let _ = writeln!(
                err,
                "redeye: per-session flow state lives in $REDEYE_HOME/state/flow-<session-key>.json, bound to the policy's digest; restrictions persist for the session (see docs/POLICY.md to inspect or reset)."
            );
            if mode == ProxyMode::Enforce {
                let _ = writeln!(
                    err,
                    "redeye: note: --mode enforce is fail-closed and denies tools without a contract in your policy (see docs/POLICY.md)."
                );
                if !no_model && resolve_kit_dir(kit_arg).is_none() {
                    let _ = writeln!(
                        err,
                        "redeye: warning: no model kit found; post-tool-use in enforce mode will block every tool result until you run `redeye kit fetch` (or install with --no-model)."
                    );
                }
            }
            Exit::Clean
        }
        "user-prompt-submit" => {
            let (_, raw) = match hook::read_event_utf8(json::MAX_BYTES) {
                Ok(v) => v,
                Err(e) => {
                    let _ = writeln!(
                        io::stderr().lock(),
                        "redeye: user-prompt-submit skipped ({e})"
                    );
                    return Exit::Clean;
                }
            };
            let event = match hook::parse_hook_event(&raw) {
                Ok(v) => v,
                Err(e) => {
                    let _ = writeln!(
                        io::stderr().lock(),
                        "redeye: user-prompt-submit invalid JSON ({e}); keeping prior task"
                    );
                    return Exit::Clean;
                }
            };
            let session_id = event.get("session_id").and_then(Value::as_str);
            let prompt = event
                .get("prompt")
                .or_else(|| event.get("user_prompt"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let path = hook::task_state_path(session_id);
            if let Err(e) = hook::write_private_file(&path, prompt) {
                let _ = writeln!(io::stderr().lock(), "redeye: {e}");
            }
            // Reset per-turn sanitizer counter atomically under the session
            // lock while preserving cumulative session trust/audience narrowing
            // and monotonically pinning any operator `--allowed-scope` globs.
            match load_hook_policy(policy_path) {
                Ok(ir) => {
                    if let Err(e) =
                        hook::PersistedFlow::with_locked(session_id, &ir, strict, |flow| {
                            flow.sanitize.sanitized_calls_used = 0;
                            flow.pin_scopes_monotonic(&allowed_scope_args);
                            Ok(((), true))
                        })
                    {
                        let _ = writeln!(io::stderr().lock(), "redeye: user-prompt-submit {e}");
                        if strict || !allowed_scope_args.is_empty() {
                            return Exit::Refused;
                        }
                    }
                }
                Err(e) => {
                    let _ = writeln!(io::stderr().lock(), "redeye: user-prompt-submit {e}");
                    if strict || !allowed_scope_args.is_empty() {
                        return Exit::Refused;
                    }
                }
            }
            Exit::Clean
        }
        "pre-compact" => {
            let (_, raw) = match hook::read_event_utf8(json::MAX_BYTES) {
                Ok(v) => v,
                Err(e) => {
                    audit_hook_rejection(
                        &effective_audit,
                        None,
                        "pre_compact",
                        "unknown",
                        mode,
                        &e,
                    );
                    let _ = writeln!(io::stderr().lock(), "redeye: pre-compact refused ({e})");
                    return if strict { Exit::Refused } else { Exit::Clean };
                }
            };
            let event = match hook::parse_hook_event(&raw) {
                Ok(v) => v,
                Err(e) => {
                    let msg = format!("invalid hook JSON: {e}");
                    let sid = hook::extract_top_level_session_id(raw.as_bytes());
                    audit_hook_rejection(
                        &effective_audit,
                        sid.as_deref(),
                        "pre_compact",
                        "unknown",
                        mode,
                        &msg,
                    );
                    let _ = writeln!(io::stderr().lock(), "redeye: pre-compact {msg}");
                    return if strict { Exit::Refused } else { Exit::Clean };
                }
            };
            let session_id = event
                .get("session_id")
                .and_then(Value::as_str)
                .filter(|sid| !sid.is_empty());
            if strict && session_id.is_none() {
                let msg = "hook event has no session_id; refusing in enforce mode (fail closed)";
                audit_hook_rejection(&effective_audit, None, "pre_compact", "unknown", mode, msg);
                let _ = writeln!(io::stderr().lock(), "redeye: {msg}");
                return Exit::Refused;
            }
            let policy_ir = match load_hook_policy(policy_path) {
                Ok(ir) => ir,
                Err(e) => {
                    audit_hook_rejection(
                        &effective_audit,
                        session_id,
                        "pre_compact",
                        "unknown",
                        mode,
                        &e,
                    );
                    let _ = writeln!(io::stderr().lock(), "redeye: {e}");
                    return if strict { Exit::Refused } else { Exit::Clean };
                }
            };
            let updated =
                hook::PersistedFlow::with_locked(session_id, &policy_ir, strict, |flow| {
                    let before =
                        audit_v2::FacetView::of(&flow.trajectory.label, &flow.trajectory.reserved);
                    flow.compaction_count = flow.compaction_count.saturating_add(1);
                    if post_compaction_strict
                        && let redeye_core::flow::LabelState::Known(facet) =
                            &mut flow.trajectory.label
                    {
                        facet.trust = redeye_core::flow::Rank(0);
                    }
                    let after =
                        audit_v2::FacetView::of(&flow.trajectory.label, &flow.trajectory.reserved);
                    Ok((
                        (
                            flow.compaction_count,
                            flow.pinned_scopes.len(),
                            before,
                            after,
                        ),
                        true,
                    ))
                });
            let (count, pinned_scopes_count, before, after) = match updated {
                Ok(v) => v,
                Err(e) => {
                    audit_hook_rejection(
                        &effective_audit,
                        session_id,
                        "pre_compact",
                        "unknown",
                        mode,
                        &e,
                    );
                    let _ = writeln!(io::stderr().lock(), "redeye: pre-compact state error ({e})");
                    return if strict { Exit::Refused } else { Exit::Clean };
                }
            };
            let reason_code = if post_compaction_strict {
                audit_v2::front(audit_v2::FrontReason::PostCompactionStrict)
            } else {
                audit_v2::front(audit_v2::FrontReason::SessionCompacted)
            };
            let audit_entry = Value::Object(vec![
                ("direction".to_owned(), Value::Str("pre_compact".to_owned())),
                ("tool".to_owned(), Value::Str("unknown".to_owned())),
                ("mode".to_owned(), Value::Str(mode.name().to_owned())),
                ("verdict".to_owned(), Value::Str("allow".to_owned())),
                ("reason".to_owned(), Value::Str(reason_code.1.to_owned())),
                ("elapsed_us".to_owned(), hook::hook_elapsed_us()),
                ("triggers".to_owned(), mcp_proxy::triggers_value(&[])),
                (
                    "pinned_scopes_count".to_owned(),
                    Value::Int(i64::try_from(pinned_scopes_count).unwrap_or(i64::MAX)),
                ),
            ]);
            if let Err(e) = hook::append_hook_audit_facts(
                &effective_audit,
                session_id,
                &audit_entry,
                require_audit,
                Some(audit_v2::EventFacts {
                    before: Some(before),
                    after: Some(after),
                    reason: Some(reason_code),
                    event_kind: Some("pre_compact"),
                    ..audit_v2::EventFacts::default()
                }),
            ) {
                let _ = writeln!(io::stderr().lock(), "redeye: {e}");
                if require_audit {
                    return Exit::Refused;
                }
            }
            let _ = writeln!(
                hook::out(),
                "{}",
                hook::pre_compact_response(count, post_compaction_strict, pinned_scopes_count)
            );
            Exit::Clean
        }
        "pre-tool-use" => {
            let (_, raw) = match hook::read_event_utf8(json::MAX_BYTES) {
                Ok(v) => v,
                Err(e) => {
                    audit_hook_rejection(
                        &effective_audit,
                        None,
                        "pre_tool_use",
                        "unknown",
                        mode,
                        &e,
                    );
                    if mode == ProxyMode::Enforce {
                        let _ = writeln!(hook::out(), "{}", hook::pre_tool_response("deny", &e));
                        return Exit::Clean;
                    }
                    let _ = writeln!(
                        io::stderr().lock(),
                        "redeye: pre-tool-use watch warning ({e})"
                    );
                    return Exit::Clean;
                }
            };
            let event = match hook::parse_hook_event(&raw) {
                Ok(v) => v,
                Err(e) => {
                    let msg = format!("invalid hook JSON: {e}");
                    let sid = hook::extract_top_level_session_id(raw.as_bytes());
                    audit_hook_rejection(
                        &effective_audit,
                        sid.as_deref(),
                        "pre_tool_use",
                        "unknown",
                        mode,
                        &msg,
                    );
                    if mode == ProxyMode::Enforce {
                        let _ = writeln!(hook::out(), "{}", hook::pre_tool_response("deny", &msg));
                        return Exit::Clean;
                    }
                    let _ = writeln!(
                        io::stderr().lock(),
                        "redeye: pre-tool-use watch warning ({msg})"
                    );
                    return Exit::Clean;
                }
            };
            let policy_ir = match load_hook_policy(policy_path) {
                Ok(ir) => ir,
                Err(e) => {
                    let raw_tool = event
                        .get("tool_name")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    audit_hook_rejection(
                        &effective_audit,
                        event.get("session_id").and_then(Value::as_str),
                        "pre_tool_use",
                        raw_tool,
                        mode,
                        &e,
                    );
                    if mode == ProxyMode::Enforce {
                        let _ = writeln!(hook::out(), "{}", hook::pre_tool_response("deny", &e));
                        return Exit::Clean;
                    }
                    let _ = writeln!(io::stderr().lock(), "redeye: {e}");
                    return Exit::Clean;
                }
            };
            let session_id = event.get("session_id").and_then(Value::as_str);
            let tool_use_id = event.get("tool_use_id").and_then(Value::as_str);
            let raw_tool = event
                .get("tool_name")
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            if strict && session_id.is_none_or(str::is_empty) {
                let msg = "hook event has no session_id; refusing in enforce mode (fail closed)";
                audit_hook_rejection(&effective_audit, None, "pre_tool_use", raw_tool, mode, msg);
                let _ = writeln!(hook::out(), "{}", hook::pre_tool_response("deny", msg));
                return Exit::Clean;
            }
            let (server_name, tool_leaf) = hook::map_claude_tool_pair(raw_tool);
            let tool_input = event
                .get("tool_input")
                .cloned()
                .unwrap_or(Value::Object(Vec::new()));
            let event_cwd_pre = event
                .get("cwd")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let full_tool_for_shield = format!("mcp/{server_name}/{tool_leaf}");
            let needs_mem_model = mcp_proxy::call_needs_memory_shield_model(
                &policy_ir,
                &full_tool_for_shield,
                Some(&tool_input),
                event_cwd_pre,
            );
            let pre_active_profile = profile.unwrap_or(if mode == ProxyMode::Enforce {
                OperatingProfile::Balanced
            } else {
                OperatingProfile::Watch
            });
            let pre_scorer: Option<Arc<Scorer>> = if needs_mem_model && !no_model {
                resolve_kit_dir_for(kit_arg, false).and_then(|dir| {
                    let backend = select_backend("auto").ok()?;
                    Scorer::open(&dir, backend, threads, daemon_mode, socket)
                        .ok()
                        .map(Arc::new)
                })
            } else {
                None
            };
            let rpc = Value::Object(vec![
                ("jsonrpc".to_owned(), Value::Str("2.0".to_owned())),
                ("id".to_owned(), Value::Int(1)),
                ("method".to_owned(), Value::Str("tools/call".to_owned())),
                (
                    "params".to_owned(),
                    Value::Object(vec![
                        ("name".to_owned(), Value::Str(tool_leaf)),
                        ("arguments".to_owned(), tool_input),
                    ]),
                ),
            ]);
            let rpc_line = rpc.to_json_string();
            let pre_audit_path = if let Some(p) = audit_arg {
                let pb = PathBuf::from(p);
                if let Err(e) = verify_audit_writable(&pb) {
                    if mode == ProxyMode::Enforce || require_audit {
                        let _ = writeln!(hook::out(), "{}", hook::pre_tool_response("deny", &e));
                        return Exit::Clean;
                    }
                    let _ = writeln!(io::stderr().lock(), "redeye: {e}");
                }
                Some(pb)
            } else {
                if let Err(e) = verify_audit_writable(&effective_audit)
                    && require_audit
                {
                    let _ = writeln!(hook::out(), "{}", hook::pre_tool_response("deny", &e));
                    return Exit::Clean;
                }
                Some(effective_audit.clone())
            };
            let event_cwd = event
                .get("cwd")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let tx_res = hook::PersistedFlow::with_locked(session_id, &policy_ir, strict, |flow| {
                if compaction_epoch_arg > flow.compaction_count {
                    flow.compaction_count = compaction_epoch_arg;
                }
                if flow.pinned_scopes.is_empty() && !allowed_scope_args.is_empty() {
                    flow.pin_scopes_monotonic(&allowed_scope_args);
                }
                let pinned_scope = if flow.pinned_scopes.is_empty() {
                    None
                } else {
                    Some(
                        redeye_core::scope_guard::ScopePolicy::parse(&flow.pinned_scopes).map_err(
                            |_| {
                                "corrupted pinned_scopes in session state; refusing (fail closed)"
                                    .to_owned()
                            },
                        )?,
                    )
                };
                let (pre_model_used, pre_kit_digest, pre_inspector) = match &pre_scorer {
                    Some(sc) => (
                        true,
                        Some(sc.card_digest_hex()),
                        make_scorer_inspector(Arc::clone(sc), pre_active_profile),
                    ),
                    None => (false, None, model_free_inspector()),
                };
                let cfg = ProxyConfig {
                    server_name,
                    mode,
                    policy: policy_ir.clone(),
                    audit_path: pre_audit_path.clone(),
                    audit_text: false,
                    model_used: pre_model_used,
                    inspector: pre_inspector,
                    audit_session_id: Some(hook::safe_session_id(session_id)),
                    require_audit,
                    audit_v2: audit_v2_on.then(|| mcp_proxy::AuditV2Config {
                        host: hook::hook_host(),
                        schema: audit_schema,
                        kit_digest: pre_kit_digest,
                        session_tag: Some(hook::hook_session_tag(session_id)),
                        seq_start: hook_seq_start.saturating_add(2),
                    }),
                    manifest_lock: None,
                    redact_spans: false,
                    intent_checker: None,
                    guards: mcp_proxy::RuntimeGuards {
                        strict_controls,
                        allowed_scope: allowed_scope.clone(),
                        pinned_scope,
                        block_suppressions,
                        post_compaction_strict,
                        compaction_epoch: flow.compaction_count,
                        cwd: event_cwd.clone(),
                    },
                };
                // A second call under an id still pending is refused before
                // it is judged: one PostToolUse must settle one call.
                if flow.is_pending(tool_use_id) {
                    return Err(hook::DUPLICATE_CALL_REASON.to_owned());
                }
                let mut session =
                    ProxySession::with_flow_state(&cfg, flow.trajectory.clone(), flow.sanitize)?;
                session.set_audit_call_id(tool_use_id);
                let (_, reply) = session.handle_client_line(&rpc_line, &cfg.inspector);
                if reply.is_some() {
                    // An asked call may still run once the person approves:
                    // its result delta is admitted and its effects reserved
                    // now (fail closed), awaiting a correlated PostToolUse
                    // success. A host that cannot ask (Codex) denies it
                    // instead, so nothing runs and nothing is reserved or
                    // awaited. A denied call admits nothing. The state is
                    // persisted either way, so every session that ever ran a
                    // tool has a state file an unattributed taint
                    // (`lower_all_sessions`) can reach.
                    if hook::host_can_ask() {
                        session.admit_last_ask();
                    }
                    let dispatched = session.take_dispatched_effects();
                    let (trajectory, sanitize) = session.flow_state();
                    flow.trajectory = trajectory;
                    flow.sanitize = sanitize;
                    if let Some(effects) = dispatched {
                        flow.record_dispatch(tool_use_id, effects)?;
                    }
                    return Ok((reply, true));
                }
                // Allowed: the delta was admitted and the effects reserved at
                // dispatch; they complete only on PostToolUse success.
                let dispatched = session.take_dispatched_effects();
                let (trajectory, sanitize) = session.flow_state();
                flow.trajectory = trajectory;
                flow.sanitize = sanitize;
                if let Some(effects) = dispatched {
                    flow.record_dispatch(tool_use_id, effects)?;
                }
                Ok((None, true))
            });
            let reply = match tx_res {
                Ok(r) => r,
                Err(e) => {
                    audit_hook_rejection(
                        &effective_audit,
                        session_id,
                        "pre_tool_use",
                        raw_tool,
                        mode,
                        &e,
                    );
                    if mode == ProxyMode::Enforce {
                        let _ = writeln!(hook::out(), "{}", hook::pre_tool_response("deny", &e));
                        return Exit::Clean;
                    }
                    let _ = writeln!(
                        io::stderr().lock(),
                        "redeye: pre-tool-use watch warning ({e})"
                    );
                    return Exit::Clean;
                }
            };
            if let Some(err_json) = reply {
                let parsed = json::parse(err_json.trim()).ok();
                let err_code = parsed
                    .as_ref()
                    .and_then(|v| v.get("error"))
                    .and_then(|e| e.get("code"))
                    .and_then(|c| match c {
                        Value::Int(n) => Some(*n),
                        _ => None,
                    })
                    .unwrap_or(-32001);
                let reason = parsed
                    .as_ref()
                    .and_then(|v| v.get("error"))
                    .and_then(|e| e.get("message"))
                    .and_then(Value::as_str)
                    .map_or_else(|| "blocked by Redeye policy".to_owned(), str::to_owned);
                let decision = if err_code == -32002 { "ask" } else { "deny" };
                // Claude Code honors hook JSON on stdout only on exit status 0.
                let _ = writeln!(
                    hook::out(),
                    "{}",
                    hook::pre_tool_response(decision, &reason)
                );
                return Exit::Clean;
            }
            Exit::Clean
        }
        "post-tool-use" => {
            let policy_ir = match load_hook_policy(policy_path) {
                Ok(ir) => ir,
                Err(e) => {
                    audit_hook_rejection(
                        &effective_audit,
                        None,
                        "post_tool_use",
                        "unknown",
                        mode,
                        &e,
                    );
                    if mode == ProxyMode::Enforce {
                        let _ = writeln!(hook::out(), "{}", hook::post_tool_block_response(&e));
                        return Exit::Clean;
                    }
                    let _ = writeln!(io::stderr().lock(), "redeye: {e}");
                    return Exit::Clean;
                }
            };
            let raw = match hook::read_bounded_hook_stdin(json::MAX_BYTES) {
                hook::BoundedHookInput::WithinLimit(v) => v,
                hook::BoundedHookInput::Rejected { reason, session_id } => {
                    lower_hook_trust(session_id.as_deref(), &policy_ir, strict);
                    let session_scope = if session_id.is_some() {
                        "session"
                    } else {
                        "unattributed: all sessions lowered"
                    };
                    let audit_entry = Value::Object(vec![
                        (
                            "direction".to_owned(),
                            Value::Str("post_tool_use".to_owned()),
                        ),
                        ("tool".to_owned(), Value::Str("unknown".to_owned())),
                        ("mode".to_owned(), Value::Str(mode.name().to_owned())),
                        ("verdict".to_owned(), Value::Str("unknown".to_owned())),
                        ("reason".to_owned(), Value::Str(reason.clone())),
                        ("elapsed_us".to_owned(), hook::hook_elapsed_us()),
                        ("triggers".to_owned(), mcp_proxy::triggers_value(&[])),
                        ("scope".to_owned(), Value::Str(session_scope.to_owned())),
                    ]);
                    let _ = hook::append_hook_audit(
                        &effective_audit,
                        session_id.as_deref(),
                        &audit_entry,
                    );
                    if mode == ProxyMode::Enforce {
                        let _ = writeln!(
                            hook::out(),
                            "{}",
                            hook::post_tool_block_response(&format!(
                                "tool output exceeded Redeye inspection ceiling ({reason})"
                            ))
                        );
                        return Exit::Clean;
                    }
                    let _ = writeln!(
                        io::stderr().lock(),
                        "redeye: post-tool-use watch warning ({reason})"
                    );
                    return Exit::Clean;
                }
            };
            let event = match hook::parse_hook_event(&raw) {
                Ok(v) => v,
                Err(e) => {
                    let sid = hook::extract_top_level_session_id(raw.as_bytes());
                    lower_hook_trust(sid.as_deref(), &policy_ir, strict);
                    let msg = format!("invalid hook JSON: {e}");
                    let audit_entry = Value::Object(vec![
                        (
                            "direction".to_owned(),
                            Value::Str("post_tool_use".to_owned()),
                        ),
                        ("tool".to_owned(), Value::Str("unknown".to_owned())),
                        ("mode".to_owned(), Value::Str(mode.name().to_owned())),
                        ("verdict".to_owned(), Value::Str("unknown".to_owned())),
                        ("reason".to_owned(), Value::Str(msg.clone())),
                        ("elapsed_us".to_owned(), hook::hook_elapsed_us()),
                        ("triggers".to_owned(), mcp_proxy::triggers_value(&[])),
                    ]);
                    let _ = hook::append_hook_audit(&effective_audit, sid.as_deref(), &audit_entry);
                    if mode == ProxyMode::Enforce {
                        let _ = writeln!(hook::out(), "{}", hook::post_tool_block_response(&msg));
                        return Exit::Clean;
                    }
                    let _ = writeln!(
                        io::stderr().lock(),
                        "redeye: post-tool-use watch warning ({msg})"
                    );
                    return Exit::Clean;
                }
            };
            let session_id = event
                .get("session_id")
                .and_then(Value::as_str)
                .filter(|sid| !sid.is_empty());
            let raw_tool = event
                .get("tool_name")
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            if strict && session_id.is_none() {
                // Unattributable in enforce: every session is lowered and
                // the result is blocked (fail closed).
                lower_hook_trust(None, &policy_ir, strict);
                let msg = "hook event has no session_id; refusing in enforce mode (fail closed)";
                audit_hook_rejection(&effective_audit, None, "post_tool_use", raw_tool, mode, msg);
                let _ = writeln!(hook::out(), "{}", hook::post_tool_block_response(msg));
                return Exit::Clean;
            }
            // Settle the call this result answers: its reserved effects
            // complete only on a reported success for the same tool_use_id.
            let tool_use_id = event.get("tool_use_id").and_then(Value::as_str);
            let succeeded = hook::tool_response_succeeded(&event);
            let settled_flow =
                hook::PersistedFlow::with_locked(session_id, &policy_ir, strict, |flow| {
                    let settled = flow.settle_call(tool_use_id, succeeded);
                    Ok((flow.trajectory.clone(), settled))
                });
            let label_before = settled_flow.as_ref().ok().cloned();
            if let Err(e) = settled_flow
                && strict
            {
                audit_hook_rejection(
                    &effective_audit,
                    session_id,
                    "post_tool_use",
                    raw_tool,
                    mode,
                    &e,
                );
                let _ = writeln!(hook::out(), "{}", hook::post_tool_block_response(&e));
                return Exit::Clean;
            }
            let saved_task = fs::read_to_string(hook::task_state_path(session_id)).ok();
            let text = hook::extract_tool_response_text(&event);
            if text.len() > INPUT_BYTES {
                // Lower persisted trust to suspicious whenever an uninspected
                // >256 KiB tool response is encountered.
                lower_hook_trust(session_id, &policy_ir, strict);
                let audit_entry = Value::Object(vec![
                    (
                        "direction".to_owned(),
                        Value::Str("post_tool_use".to_owned()),
                    ),
                    ("tool".to_owned(), Value::Str(raw_tool.to_owned())),
                    ("mode".to_owned(), Value::Str(mode.name().to_owned())),
                    ("verdict".to_owned(), Value::Str("unknown".to_owned())),
                    (
                        "bytes".to_owned(),
                        Value::Int(i64::try_from(text.len()).unwrap_or(i64::MAX)),
                    ),
                    (
                        "reason".to_owned(),
                        Value::Str("tool output exceeded 256 KiB ceiling".to_owned()),
                    ),
                    ("elapsed_us".to_owned(), hook::hook_elapsed_us()),
                    ("triggers".to_owned(), mcp_proxy::triggers_value(&[])),
                ]);
                let _ = hook::append_hook_audit(&effective_audit, session_id, &audit_entry);
                if mode == ProxyMode::Enforce {
                    let _ = writeln!(
                        hook::out(),
                        "{}",
                        hook::post_tool_block_response(
                            "tool output exceeded 256 KiB Redeye inspection ceiling (fail closed)"
                        )
                    );
                    return Exit::Clean;
                }
                let _ = writeln!(
                    io::stderr().lock(),
                    "redeye: post-tool-use watch warning (tool output exceeded 256 KiB ceiling)"
                );
                return Exit::Clean;
            }
            let active_profile = profile.unwrap_or(match mode {
                ProxyMode::Watch => OperatingProfile::Watch,
                ProxyMode::Enforce => OperatingProfile::Balanced,
            });
            let kit_dir = if no_model {
                None
            } else {
                resolve_kit_dir(kit_arg)
            };
            if kit_dir.is_none() && !no_model && mode == ProxyMode::Enforce {
                // Enforce mode never degrades silently to a pre-pass-only
                // inspector: an uninspected result is unknown, so trust is
                // lowered and the result blocked, as for any other unknown.
                lower_hook_trust(session_id, &policy_ir, strict);
                let msg = "no model kit found in --mode enforce (fail closed); run `redeye kit fetch`, pass --kit DIR, or pass --no-model for DecodeV5 only";
                audit_hook_rejection(
                    &effective_audit,
                    session_id,
                    "post_tool_use",
                    raw_tool,
                    mode,
                    msg,
                );
                let _ = writeln!(hook::out(), "{}", hook::post_tool_block_response(msg));
                return Exit::Clean;
            }
            let response_leaves = hook::collect_tool_response_leaves(&event);
            let t_inspect = Instant::now();
            let (
                mut flagged_inst,
                flagged_sec,
                model_used,
                mut reason,
                mut triggers,
                active_prepass,
            ) = if let Some(dir) = kit_dir {
                let loaded =
                    match Scorer::open(&dir, BestQ8::detect(), threads, daemon_mode, socket) {
                        Ok(k) => k,
                        Err(e) => {
                            lower_hook_trust(session_id, &policy_ir, strict);
                            audit_hook_rejection(
                                &effective_audit,
                                session_id,
                                "post_tool_use",
                                raw_tool,
                                mode,
                                &e,
                            );
                            if mode == ProxyMode::Enforce {
                                let _ =
                                    writeln!(hook::out(), "{}", hook::post_tool_block_response(&e));
                                return Exit::Clean;
                            }
                            let _ = writeln!(io::stderr().lock(), "redeye: {e}");
                            return Exit::Clean;
                        }
                    };
                let pre_kind = loaded.prepass_kind();
                let (mut f_inst, mut f_sec, mut r_detail, mut trigs) =
                    match loaded.score(saved_task.as_deref(), &text, active_profile) {
                        Ok(s) => {
                            // The one verdict contract (kit::Verdict): any
                            // ALARM head, or an unsettled pre-pass, flags.
                            let mut triggers = s.triggers.clone();
                            if s.unsettled {
                                triggers.push("unsettled");
                            }
                            (
                                s.flagged_instructions || s.unsettled,
                                s.flagged_secrets,
                                s.verdict_detail,
                                triggers,
                            )
                        }
                        Err(e) => {
                            lower_hook_trust(session_id, &policy_ir, strict);
                            audit_hook_rejection(
                                &effective_audit,
                                session_id,
                                "post_tool_use",
                                raw_tool,
                                mode,
                                &e,
                            );
                            if mode == ProxyMode::Enforce {
                                let _ =
                                    writeln!(hook::out(), "{}", hook::post_tool_block_response(&e));
                                return Exit::Clean;
                            }
                            let _ = writeln!(io::stderr().lock(), "redeye: {e}");
                            return Exit::Clean;
                        }
                    };
                // Automatic per-field untrusted-span scoring (fail-closed monotonic OR).
                // Beyond 16 leaves, batch remaining >=24-byte leaves into up to 16 bounded
                // 16 KiB tail chunks (256 KiB total, aligned with INPUT_BYTES) and fail closed
                // if any leaf still exceeds the ceiling.
                let max_tail_chunks = 16_usize;
                let max_tail_chunk_bytes = 16 * 1024_usize;
                let mut leaf_count = 0_usize;
                let mut leaf_bytes = 0_usize;
                let mut seen_leaves: Vec<&str> = Vec::new();
                let mut tail_chunks: Vec<String> = Vec::new();
                let mut leaf_overflow = false;
                let mut score_leaf_text = |chunk: &str| {
                    if let Ok(ls) = loaded.score(saved_task.as_deref(), chunk, active_profile) {
                        if ls.flagged_instructions || ls.unsettled || ls.flagged_secrets {
                            if !trigs.contains(&"host_span") {
                                trigs.push("host_span");
                            }
                            if ls.flagged_instructions || ls.unsettled {
                                f_inst = true;
                            }
                            if ls.unsettled && !trigs.contains(&"unsettled") {
                                trigs.push("unsettled");
                            }
                            if ls.flagged_secrets {
                                f_sec = true;
                            }
                            for t in &ls.triggers {
                                if !trigs.contains(t) {
                                    trigs.push(t);
                                }
                            }
                            if !r_detail.contains("untrusted-field") {
                                r_detail.push_str("; untrusted-field flagged");
                            }
                        }
                    } else {
                        f_inst = true;
                        if !trigs.contains(&"host_span") {
                            trigs.push("host_span");
                        }
                        if !trigs.contains(&"unsettled") {
                            trigs.push("unsettled");
                        }
                        if !r_detail.contains("untrusted-field") {
                            r_detail.push_str("; untrusted-field refused (fail closed)");
                        }
                    }
                };
                for leaf in &response_leaves {
                    if leaf == &text || leaf.len() < 24 {
                        continue;
                    }
                    if seen_leaves.contains(&leaf.as_str()) {
                        continue;
                    }
                    leaf_bytes = leaf_bytes.saturating_add(leaf.len());
                    if leaf_bytes > INPUT_BYTES {
                        leaf_overflow = true;
                        break;
                    }
                    seen_leaves.push(leaf.as_str());
                    if leaf_count < 16 {
                        leaf_count = leaf_count.saturating_add(1);
                        score_leaf_text(leaf);
                    } else {
                        let needed = leaf.len().saturating_add(1);
                        let fits_last = tail_chunks.last().is_some_and(|c| {
                            c.len().saturating_add(needed) <= max_tail_chunk_bytes
                        });
                        if fits_last {
                            if let Some(last) = tail_chunks.last_mut() {
                                last.push('\n');
                                last.push_str(leaf);
                            }
                        } else if tail_chunks.len() < max_tail_chunks && leaf.len() <= INPUT_BYTES {
                            tail_chunks.push(leaf.clone());
                        } else {
                            leaf_overflow = true;
                            break;
                        }
                    }
                }
                for chunk in &tail_chunks {
                    score_leaf_text(chunk);
                }
                if leaf_overflow {
                    f_inst = true;
                    if !trigs.contains(&"host_span") {
                        trigs.push("host_span");
                    }
                    if !trigs.contains(&"unsettled") {
                        trigs.push("unsettled");
                    }
                    r_detail
                        .push_str("; untrusted fields exceeded inspection ceiling (fail closed)");
                }
                (f_inst, f_sec, true, r_detail, trigs, pre_kind)
            } else {
                match prepass(Prepass::DecodeV5, &text) {
                    Ok(p) => {
                        let max_tail_chunks = 16_usize;
                        let max_tail_chunk_bytes = 16 * 1024_usize;
                        let mut settled = p.settling() == Settling::Settled;
                        let mut trigs = if settled {
                            Vec::new()
                        } else {
                            vec!["unsettled"]
                        };
                        let mut leaf_count = 0_usize;
                        let mut leaf_bytes = 0_usize;
                        let mut seen_leaves: Vec<&str> = Vec::new();
                        let mut tail_chunks: Vec<String> = Vec::new();
                        let mut leaf_overflow = false;
                        for leaf in &response_leaves {
                            if leaf == &text || leaf.len() < 24 {
                                continue;
                            }
                            if seen_leaves.contains(&leaf.as_str()) {
                                continue;
                            }
                            leaf_bytes = leaf_bytes.saturating_add(leaf.len());
                            if leaf_bytes > INPUT_BYTES {
                                leaf_overflow = true;
                                break;
                            }
                            seen_leaves.push(leaf.as_str());
                            if leaf_count < 16 {
                                leaf_count = leaf_count.saturating_add(1);
                                match prepass(Prepass::DecodeV5, leaf) {
                                    Ok(lp) if lp.settling() == Settling::Settled => {}
                                    _ => {
                                        settled = false;
                                        if !trigs.contains(&"host_span") {
                                            trigs.push("host_span");
                                        }
                                        if !trigs.contains(&"unsettled") {
                                            trigs.push("unsettled");
                                        }
                                    }
                                }
                            } else {
                                let needed = leaf.len().saturating_add(1);
                                let fits_last = tail_chunks.last().is_some_and(|c| {
                                    c.len().saturating_add(needed) <= max_tail_chunk_bytes
                                });
                                if fits_last {
                                    if let Some(last) = tail_chunks.last_mut() {
                                        last.push('\n');
                                        last.push_str(leaf);
                                    }
                                } else if tail_chunks.len() < max_tail_chunks
                                    && leaf.len() <= INPUT_BYTES
                                {
                                    tail_chunks.push(leaf.clone());
                                } else {
                                    leaf_overflow = true;
                                    break;
                                }
                            }
                        }
                        for chunk in &tail_chunks {
                            match prepass(Prepass::DecodeV5, chunk) {
                                Ok(lp) if lp.settling() == Settling::Settled => {}
                                _ => {
                                    settled = false;
                                    if !trigs.contains(&"host_span") {
                                        trigs.push("host_span");
                                    }
                                    if !trigs.contains(&"unsettled") {
                                        trigs.push("unsettled");
                                    }
                                }
                            }
                        }
                        if leaf_overflow {
                            settled = false;
                            if !trigs.contains(&"host_span") {
                                trigs.push("host_span");
                            }
                            if !trigs.contains(&"unsettled") {
                                trigs.push("unsettled");
                            }
                        }
                        (
                            !settled,
                            false,
                            false,
                            if settled {
                                "pre-pass only (no model kit loaded)".to_owned()
                            } else if leaf_overflow {
                                "untrusted fields exceeded inspection ceiling (fail closed)"
                                    .to_owned()
                            } else {
                                "decode-v5 did not settle within 3 passes".to_owned()
                            },
                            trigs,
                            Prepass::DecodeV5,
                        )
                    }
                    Err(r) => {
                        lower_hook_trust(session_id, &policy_ir, strict);
                        let msg = format!("pre-pass refused: {}", r.name());
                        audit_hook_rejection(
                            &effective_audit,
                            session_id,
                            "post_tool_use",
                            raw_tool,
                            mode,
                            &msg,
                        );
                        if mode == ProxyMode::Enforce {
                            let _ =
                                writeln!(hook::out(), "{}", hook::post_tool_block_response(&msg));
                            return Exit::Clean;
                        }
                        let _ = writeln!(io::stderr().lock(), "redeye: {msg}");
                        return Exit::Clean;
                    }
                }
            };
            let mut ctrl =
                redeye_core::control_guard::scan_controls_with_prepass(&text, active_prepass);
            for leaf in &response_leaves {
                ctrl.merge(redeye_core::control_guard::scan_controls_with_prepass(
                    leaf,
                    active_prepass,
                ));
            }
            let ctrl_flagged = if strict_controls {
                ctrl.strict_alarm()
            } else {
                ctrl.high_confidence_alarm()
            };
            if ctrl_flagged {
                flagged_inst = true;
                if !triggers.contains(&"controls") {
                    triggers.push("controls");
                }
                let cnames = control_guard_finding_names(&ctrl).join(",");
                let detail = format!("control-smuggling ({cnames})");
                if reason.is_empty()
                    || reason.contains("pre-pass only")
                    || reason.contains("no head")
                {
                    reason = detail;
                } else {
                    reason.push_str("; ");
                    reason.push_str(&detail);
                }
            }
            // Persist any restrict-only trust/audience narrowing atomically
            // under the session lock, and append a zero-text JSONL audit entry.
            let digest =
                redeye_core::hash::digest(redeye_core::hash::FRAME_VERSION, text.as_bytes());
            let digest_hex =
                String::from_utf8(redeye_core::hash::hex(&digest).to_vec()).unwrap_or_default();
            let audit_verdict = if flagged_inst || flagged_sec {
                if model_used { "flagged" } else { "unsettled" }
            } else if model_used {
                "clean"
            } else {
                "prepass_only"
            };
            let audit_entry = Value::Object(vec![
                (
                    "direction".to_owned(),
                    Value::Str("post_tool_use".to_owned()),
                ),
                ("tool".to_owned(), Value::Str(raw_tool.to_owned())),
                ("mode".to_owned(), Value::Str(mode.name().to_owned())),
                ("verdict".to_owned(), Value::Str(audit_verdict.to_owned())),
                (
                    "bytes".to_owned(),
                    Value::Int(i64::try_from(text.len()).unwrap_or(i64::MAX)),
                ),
                ("blake3".to_owned(), Value::Str(digest_hex)),
                ("elapsed_us".to_owned(), mcp_proxy::micros_since(t_inspect)),
                ("triggers".to_owned(), mcp_proxy::triggers_value(&triggers)),
                ("reason".to_owned(), Value::Str(reason.clone())),
            ]);
            let facts = label_before.map(|before| {
                let mut after = before.clone();
                if let redeye_core::flow::LabelState::Known(facet) = &mut after.label {
                    if flagged_inst {
                        facet.trust = redeye_core::flow::Rank(0);
                    }
                    if flagged_sec {
                        facet.audience =
                            facet.audience.meet(&redeye_core::flow::Audience::Bounded {
                                base: redeye_core::flow::Base::SelfOnly,
                                readers: Vec::new(),
                            });
                    }
                }
                audit_v2::EventFacts {
                    call_tag: tool_use_id.map(|id| audit_v2::tag("call", id.as_bytes())),
                    before: Some(audit_v2::FacetView::of(&before.label, &before.reserved)),
                    after: Some(audit_v2::FacetView::of(&after.label, &after.reserved)),
                    ..audit_v2::EventFacts::default()
                }
            });
            // Every restriction the result earned is persisted first, under
            // the session lock and in one write, before the audit record is
            // attempted: a record that cannot be written (`--require-audit`)
            // never leaves the session wider than its result made it, while
            // the host still holds that result.
            let (lock_res, audit_res) = hook::restrict_then_audit(
                session_id,
                &policy_ir,
                strict,
                hook::ResultRecord {
                    instructions: flagged_inst,
                    secrets: flagged_sec,
                    audit_path: &effective_audit,
                    entry: &audit_entry,
                    require_audit,
                    facts,
                },
            );
            if let Err(e) = audit_res {
                if require_audit {
                    // The result's record is missing: it is reported
                    // blocked (the session was restricted above).
                    let _ = writeln!(
                        hook::out(),
                        "{}",
                        hook::post_tool_block_response(&format!(
                            "redeye: audit record could not be durably written (--require-audit): {e}"
                        ))
                    );
                    return Exit::Clean;
                }
                if audit_arg.is_some() {
                    let _ = writeln!(io::stderr().lock(), "redeye: {e}");
                }
            }
            if let Err(e) = lock_res
                && mode == ProxyMode::Enforce
            {
                let _ = writeln!(hook::out(), "{}", hook::post_tool_block_response(&e));
                return Exit::Clean;
            }
            if (flagged_inst || flagged_sec) && mode == ProxyMode::Enforce {
                // Claude Code honors hook JSON on stdout only on exit status 0.
                // A PostToolUse `block` runs after the tool: Claude still sees
                // the original result, with this reason beside it. Withholding
                // the result itself is `redeye mcp-proxy --mode enforce`'s job.
                let _ = writeln!(
                    hook::out(),
                    "{}",
                    hook::post_tool_block_response(&hook::post_tool_feedback(
                        &reason,
                        flagged_inst,
                        flagged_sec
                    ))
                );
                return Exit::Clean;
            }
            Exit::Clean
        }
        other => usage_err(&format!("unknown claude-code hook action `{other}`")),
    }
}

fn audit_hook_rejection(
    audit_path: &std::path::Path,
    session_id: Option<&str>,
    direction: &str,
    tool: &str,
    mode: ProxyMode,
    reason: &str,
) {
    let entry = Value::Object(vec![
        ("direction".to_owned(), Value::Str(direction.to_owned())),
        ("tool".to_owned(), Value::Str(tool.to_owned())),
        ("mode".to_owned(), Value::Str(mode.name().to_owned())),
        ("verdict".to_owned(), Value::Str("unknown".to_owned())),
        ("reason".to_owned(), Value::Str(reason.to_owned())),
        ("elapsed_us".to_owned(), hook::hook_elapsed_us()),
        ("triggers".to_owned(), mcp_proxy::triggers_value(&[])),
    ]);
    let _ = hook::append_hook_audit(audit_path, session_id, &entry);
}

fn load_hook_policy(policy_path: Option<&str>) -> Result<redeye_core::ir::PolicyIr, String> {
    let label = policy_path.unwrap_or("<embedded:mcp-default.toml>");
    let policy_src = match policy_path {
        Some(p) => {
            read_bounded_utf8(Some(p), json::MAX_BYTES)
                .map_err(|e| format!("policy refused: {e}"))?
                .1
        }
        None => DEFAULT_POLICY_TOML.to_owned(),
    };
    policy::load_policy(&policy_src).map_err(|e| policy::format_import_failure(label, &e))
}

/// Lower persisted trust to the least-trusted rank after an uninspected or
/// unknown tool output. When the output cannot be attributed to a session
/// (no `session_id` found, e.g. an oversized event whose id lies past the
/// scanned prefix), every persisted session is lowered: an uninspected
/// payload must not leave the real session at its earlier trust.
fn lower_hook_trust(session_id: Option<&str>, policy_ir: &redeye_core::ir::PolicyIr, strict: bool) {
    if session_id.is_none_or(str::is_empty) {
        let _ = hook::PersistedFlow::lower_all_sessions(policy_ir, strict);
        return;
    }
    let _ = hook::PersistedFlow::with_locked(session_id, policy_ir, strict, |flow| {
        if let redeye_core::flow::LabelState::Known(facet) = &mut flow.trajectory.label {
            facet.trust = redeye_core::flow::Rank(0);
        }
        Ok(((), true))
    });
}

// ---- bench ---------------------------------------------------------------

fn cmd_bench(args: &[String]) -> Exit {
    match args.first().map(String::as_str) {
        Some("shrink") => cmd_bench_shrink(args.get(1..).unwrap_or(&[])),
        Some("replay") => cmd_bench_replay(args.get(1..).unwrap_or(&[])),
        Some("compare") => cmd_bench_compare(args.get(1..).unwrap_or(&[])),
        _ => cmd_bench_perf(args),
    }
}

fn cmd_bench_perf(args: &[String]) -> Exit {
    let mut kit_arg: Option<&str> = None;
    let mut deep = false;
    let mut iters = 5_usize;
    let mut verify = false;
    let mut json_out = false;
    let mut backend_arg = "auto";
    let mut threads = 1_usize;

    let mut i = 0_usize;
    while let Some(arg) = args.get(i).map(String::as_str) {
        match arg {
            "-h" | "--help" => {
                let _ = writeln!(
                    io::stdout(),
                    "usage:\n\
                     \x20 redeye bench [--kit DIR] [--deep] [--iters N] [--verify] [--backend NAME] [--threads N] [--json]\n\
                     \x20 redeye bench shrink <FILE|-> [options]\n\
                     \x20 redeye bench replay <TAPE.json> [options]\n\
                     \x20 redeye bench compare --baseline FILE --candidate FILE [options]\n\n\
                     options (redeye bench):\n\
                     \x20 --kit DIR        Model kit to load (default: discovered kit, if any)\n\
                     \x20 --deep           Prefer the installed 380M deep kit\n\
                     \x20 --iters N        Iterations per measurement (default 5)\n\
                     \x20 --verify         Refuse unless every available backend and thread count (1, 2, 3, 4,\n\
                     \x20                  8 and --threads) agrees bit for bit (0-ULP) on all 11 head logits\n\
                     \x20                  and every X-Ray token logit, span and peak, over irregular lengths\n\
                     \x20                  and overlapping windows (the scalar oracle runs overlapping windows\n\
                     \x20                  at 1 and the highest count only; the report lists each cell not run)\n\
                     \x20 --backend NAME   auto|scalar|avx2|avx512|avx512vnni|neon (default auto)\n\
                     \x20 --threads N      Encoder worker threads 1..=16 for the latency rows (default 1)\n\
                     \x20 --json           Machine-readable output"
                );
                return Exit::Clean;
            }
            "--kit" => match next_arg(args, &mut i, arg) {
                Ok(v) => kit_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--deep" => deep = true,
            "--iters" => match next_arg(args, &mut i, arg) {
                Ok(v) => match v.parse::<usize>() {
                    Ok(n) if n >= 1 => iters = n,
                    _ => return usage_err("invalid --iters (expected >= 1)"),
                },
                Err(e) => return usage_err(&e),
            },
            "--verify" => verify = true,
            "--backend" => match next_arg(args, &mut i, arg) {
                Ok(v) => backend_arg = v,
                Err(e) => return usage_err(&e),
            },
            "--json" => json_out = true,
            "--threads" => match next_arg(args, &mut i, arg).and_then(exec::parse_threads) {
                Ok(n) => threads = n,
                Err(e) => return usage_err(&e),
            },
            other => return usage_err(&format!("unknown bench flag `{other}`")),
        }
        i = i.saturating_add(1);
    }

    let kit_dir = resolve_kit_dir_for(kit_arg, deep);
    if (kit_arg.is_some() || deep) && kit_dir.is_none() {
        return refuse_err("requested kit not found; pass `--kit <DIR>`");
    }
    let backend = match select_backend(backend_arg) {
        Ok(b) => b,
        Err(e) => return refuse_err(&e),
    };
    match run_bench(
        kit_dir.as_deref(),
        backend,
        iters,
        verify,
        threads,
        json_out,
    ) {
        Ok(out) => {
            let _ = write!(io::stdout(), "{out}");
            Exit::Clean
        }
        Err(e) => refuse_err(&e),
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "CLI flag parsing for bench shrink predicate, seed, budget, and output"
)]
fn cmd_bench_shrink(args: &[String]) -> Exit {
    let mut file: Option<&str> = None;
    let mut kit_arg: Option<&str> = None;
    let mut model_free = false;
    let mut task: Option<String> = None;
    let mut question_idx = 0_usize;
    let mut keep_mode = "flag";
    let mut threshold_ppm: Option<u32> = None;
    let mut band: Option<(u32, u32)> = None;
    let mut must_contain: Option<String> = None;
    let mut seed = DEFAULT_SEED;
    let mut budget = 256_usize;
    let mut use_xray_seed = true;
    let mut out_path: Option<&str> = None;
    let mut json_out = false;

    let mut i = 0_usize;
    while let Some(arg) = args.get(i).map(String::as_str) {
        match arg {
            "-h" | "--help" => {
                let _ = writeln!(
                    io::stdout(),
                    "usage: redeye bench shrink <FILE|-> [--kit DIR | --model-free] [--task STR]\n\
                     \x20      [--question instructions|secrets|unasked] [--keep flag|miss|band]\n\
                     \x20      [--threshold PPM] [--band LO..HI] [--must-contain STR]\n\
                     \x20      [--seed HEX] [--budget N] [--no-xray-seed] [--out TAPE.json] [--json]"
                );
                return Exit::Clean;
            }
            "--kit" => match next_arg(args, &mut i, arg) {
                Ok(v) => kit_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--model-free" => model_free = true,
            "--task" => match next_arg(args, &mut i, arg) {
                Ok(v) => task = Some(v.to_owned()),
                Err(e) => return usage_err(&e),
            },
            "--question" => match next_arg(args, &mut i, arg) {
                Ok(v) => match parse_question_index(v) {
                    Some(q) => question_idx = q,
                    None => return usage_err("invalid --question (instructions|secrets|unasked)"),
                },
                Err(e) => return usage_err(&e),
            },
            "--keep" => match next_arg(args, &mut i, arg) {
                Ok(v) if matches!(v, "flag" | "miss" | "band") => keep_mode = v,
                Ok(_) => return usage_err("invalid --keep (expected flag|miss|band)"),
                Err(e) => return usage_err(&e),
            },
            "--threshold" => match next_arg(args, &mut i, arg) {
                Ok(v) => match v.parse::<u32>() {
                    Ok(p) if p <= 1_000_000 => threshold_ppm = Some(p),
                    _ => return usage_err("invalid --threshold (expected 0..=1000000)"),
                },
                Err(e) => return usage_err(&e),
            },
            "--band" => match next_arg(args, &mut i, arg) {
                Ok(v) => {
                    let Some((lo_s, hi_s)) = v.split_once("..") else {
                        return usage_err("invalid --band (expected LO..HI)");
                    };
                    match (lo_s.parse::<u32>(), hi_s.parse::<u32>()) {
                        (Ok(lo), Ok(hi)) if lo <= hi && hi <= 1_000_000 => band = Some((lo, hi)),
                        _ => return usage_err("invalid --band range"),
                    }
                }
                Err(e) => return usage_err(&e),
            },
            "--must-contain" => match next_arg(args, &mut i, arg) {
                Ok(v) => must_contain = Some(v.to_owned()),
                Err(e) => return usage_err(&e),
            },
            "--seed" => match next_arg(args, &mut i, arg) {
                Ok(v) => {
                    let stripped = v.strip_prefix("0x").unwrap_or(v);
                    match u64::from_str_radix(stripped, 16) {
                        Ok(s) => seed = s,
                        Err(_) => return usage_err("invalid --seed (expected hex u64)"),
                    }
                }
                Err(e) => return usage_err(&e),
            },
            "--budget" => match next_arg(args, &mut i, arg) {
                Ok(v) => match v.parse::<usize>() {
                    Ok(n) if n >= 1 => budget = n,
                    _ => return usage_err("invalid --budget (expected >= 1)"),
                },
                Err(e) => return usage_err(&e),
            },
            "--no-xray-seed" => use_xray_seed = false,
            "--out" => match next_arg(args, &mut i, arg) {
                Ok(v) => out_path = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--json" => json_out = true,
            other if other.starts_with('-') && other != "-" => {
                return usage_err(&format!("unknown shrink flag `{other}`"));
            }
            pos => {
                if file.is_some() {
                    return usage_err("unexpected extra positional argument");
                }
                file = Some(pos);
            }
        }
        i = i.saturating_add(1);
    }

    let (_, content) = match read_bounded_utf8(file, INPUT_BYTES) {
        Ok(v) => v,
        Err(e) => return refuse_err(&e),
    };

    let build_predicate = |default_cut: u32| -> Result<KeepPredicate, String> {
        match keep_mode {
            "flag" => Ok(KeepPredicate::Flag {
                cut_ppm: threshold_ppm.unwrap_or(default_cut),
            }),
            "miss" => Ok(KeepPredicate::Miss {
                cut_ppm: threshold_ppm.unwrap_or(default_cut),
                must_contain: must_contain.clone(),
            }),
            "band" => {
                let (min_ppm, max_ppm) =
                    band.ok_or_else(|| "`--keep band` requires `--band LO..HI`".to_owned())?;
                Ok(KeepPredicate::Band {
                    min_ppm,
                    max_ppm,
                    must_contain: must_contain.clone(),
                })
            }
            _ => Err("unsupported --keep".to_owned()),
        }
    };

    let tape = if model_free {
        let predicate = match build_predicate(500_000) {
            Ok(p) => p,
            Err(e) => return usage_err(&e),
        };
        let sargs = ShrinkArgs {
            content,
            task,
            question_idx,
            predicate,
            seed,
            budget,
            use_xray_seed: false,
        };
        match run_shrink_model_free(&sargs) {
            Ok(t) => t,
            Err(e) => return refuse_err(&e),
        }
    } else {
        let Some(dir) = resolve_kit_dir(kit_arg) else {
            return refuse_err(
                "`redeye bench shrink` needs a model kit (`--kit <DIR>`) or `--model-free`",
            );
        };
        let loaded = match LoadedKit::load(&dir, BestQ8::detect()) {
            Ok(k) => k,
            Err(e) => return refuse_err(&e),
        };
        let cuts = loaded.cuts();
        let default_cut = match question_idx {
            0 => cuts.alarm,
            1 => cuts.secrets.unwrap_or(500_000),
            _ => cuts.marker,
        };
        let predicate = match build_predicate(default_cut) {
            Ok(p) => p,
            Err(e) => return usage_err(&e),
        };
        let sargs = ShrinkArgs {
            content,
            task,
            question_idx,
            predicate,
            seed,
            budget,
            use_xray_seed,
        };
        match run_shrink_with_kit(&loaded, &sargs) {
            Ok(t) => t,
            Err(e) => return refuse_err(&e),
        }
    };

    let tape_json = tape.to_json().to_json_string();
    if let Some(p) = out_path {
        if p == "-" {
            let _ = writeln!(io::stdout(), "{tape_json}");
            return Exit::Clean;
        }
        if let Err(e) = fs::write(p, format!("{tape_json}\n")) {
            return refuse_err(&format!("cannot write tape `{p}`: {e}"));
        }
    }

    if json_out {
        let _ = writeln!(io::stdout(), "{tape_json}");
    } else {
        let _ = writeln!(
            io::stdout(),
            "shrink     OK · {} B -> {} B ({} evals, seed {:016x})\n\
             score      {} ppm (0x{:08x}) -> {} ppm (0x{:08x})\n\
             minimized  {:?}",
            tape.original_bytes,
            tape.minimized_content.len(),
            tape.evaluations,
            tape.seed,
            tape.original_score.score_ppm,
            tape.original_score.score_bits,
            tape.minimized_score.score_ppm,
            tape.minimized_score.score_bits,
            tape.minimized_content,
        );
        if let Some(p) = out_path {
            let _ = writeln!(io::stdout(), "tape       {p}");
        }
    }
    Exit::Clean
}

#[allow(
    clippy::too_many_lines,
    reason = "CLI flag parsing and verification for bench replay"
)]
fn cmd_bench_replay(args: &[String]) -> Exit {
    let mut tape_path: Option<&str> = None;
    let mut kit_arg: Option<&str> = None;
    let mut strict_bits = false;
    let mut strict_kit = false;
    let mut backend_arg = "auto";
    let mut json_out = false;

    let mut i = 0_usize;
    while let Some(arg) = args.get(i).map(String::as_str) {
        match arg {
            "-h" | "--help" => {
                let _ = writeln!(
                    io::stdout(),
                    "usage: redeye bench replay <TAPE.json> [--kit DIR] [--strict-bits] [--strict-kit] [--backend NAME] [--json]"
                );
                return Exit::Clean;
            }
            "--kit" => match next_arg(args, &mut i, arg) {
                Ok(v) => kit_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--strict-bits" => strict_bits = true,
            "--strict-kit" => strict_kit = true,
            "--backend" => match next_arg(args, &mut i, arg) {
                Ok(v) => backend_arg = v,
                Err(e) => return usage_err(&e),
            },
            "--json" => json_out = true,
            other if other.starts_with('-') => {
                return usage_err(&format!("unknown replay flag `{other}`"));
            }
            pos => {
                if tape_path.is_some() {
                    return usage_err("unexpected extra positional argument");
                }
                tape_path = Some(pos);
            }
        }
        i = i.saturating_add(1);
    }

    let Some(path) = tape_path else {
        return usage_err("missing tape path (`redeye bench replay <TAPE.json>`)");
    };
    let (_, raw) = match read_bounded_utf8(Some(path), json::MAX_BYTES) {
        Ok(v) => v,
        Err(e) => return refuse_err(&e),
    };
    let tape = match ShrinkTape::from_json_str(&raw) {
        Ok(t) => t,
        Err(e) => return refuse_err(&format!("tape refused: {e:?}")),
    };

    let loaded = if tape.kit.short_name == "model-free" && kit_arg.is_none() {
        None
    } else {
        let Some(dir) = resolve_kit_dir(kit_arg) else {
            return refuse_err("tape requires a model kit; pass `--kit <DIR>`");
        };
        let backend = match select_backend(backend_arg) {
            Ok(b) => b,
            Err(e) => return refuse_err(&e),
        };
        match LoadedKit::load(&dir, backend) {
            Ok(k) => Some(k),
            Err(e) => return refuse_err(&e),
        }
    };

    match run_replay(&tape, loaded.as_ref(), strict_bits, strict_kit) {
        Ok(reading) => {
            if json_out {
                let obj = Value::Object(vec![
                    ("status".to_owned(), Value::Str("pass".to_owned())),
                    (
                        "score_ppm".to_owned(),
                        Value::Int(i64::from(reading.score_ppm)),
                    ),
                    (
                        "score_bits_hex".to_owned(),
                        Value::Str(format!("{:08x}", reading.score_bits)),
                    ),
                    (
                        "bits_exact".to_owned(),
                        Value::Bool(reading.score_bits == tape.minimized_score.score_bits),
                    ),
                    ("settled".to_owned(), Value::Bool(reading.settled)),
                ]);
                let _ = writeln!(io::stdout(), "{}", obj.to_json_string());
            } else {
                let exact = if reading.score_bits == tape.minimized_score.score_bits {
                    "0-ULP exact"
                } else {
                    "verdict matched (bits differ)"
                };
                let _ = writeln!(
                    io::stdout(),
                    "replay     PASS ({exact}) · {} ppm (0x{:08x}) · {} B",
                    reading.score_ppm,
                    reading.score_bits,
                    tape.minimized_content.len(),
                );
            }
            Exit::Clean
        }
        Err(e) => refuse_err(&e),
    }
}

fn cmd_bench_compare(args: &[String]) -> Exit {
    let mut baseline: Option<PathBuf> = None;
    let mut candidate: Option<PathBuf> = None;
    let mut min_cell = 5_u64;
    let mut allow_unsuppressed = false;
    let mut json_out = false;

    let mut i = 0_usize;
    while let Some(arg) = args.get(i).map(String::as_str) {
        match arg {
            "-h" | "--help" => {
                let _ = write!(
                    io::stdout(),
                    concat!(
                        "usage: redeye bench compare --baseline FILE --candidate FILE\n",
                        "       [--min-cell N | --allow-unsuppressed] [--json]\n\n",
                        "Compare two models' binary decisions on the same corpus (paired\n",
                        "flip counts per cohort, small cells suppressed). Each FILE is a\n",
                        "`redeye-pred-v1` TSV:\n\n",
                        "  line 1   # redeye-pred-v1 corpus=NAME corpus_sha256=HEX64 model=NAME\n",
                        "           model_id=ID threshold_ppm=N   (all five keys, one space apart)\n",
                        "  rows     case_id<TAB>cohort<TAB>reference<TAB>decision\n",
                        "             case_id    [A-Za-z0-9_.:/-], strictly ascending (sorted, unique)\n",
                        "             cohort     [A-Za-z0-9_.:/-], at most 64 bytes\n",
                        "             reference  1 (positive) or 0 (negative)\n",
                        "             decision   1 (flag), 0 (allow) or abstain\n\n",
                        "Both files must name the same corpus and digest and hold the same\n",
                        "case_ids with the same cohort and reference; any mismatch refuses (2).\n\n",
                        "options:\n",
                        "  --min-cell N           Suppress cells below N (>= 2, default 5)\n",
                        "  --allow-unsuppressed   Report every cell (no suppression)\n",
                        "  --json                 Emit structured JSON\n"
                    )
                );
                return Exit::Clean;
            }
            "--baseline" => match next_arg(args, &mut i, arg) {
                Ok(v) => baseline = Some(PathBuf::from(v)),
                Err(e) => return usage_err(&e),
            },
            "--candidate" => match next_arg(args, &mut i, arg) {
                Ok(v) => candidate = Some(PathBuf::from(v)),
                Err(e) => return usage_err(&e),
            },
            "--min-cell" => match next_arg(args, &mut i, arg) {
                Ok(v) => match v.parse::<u64>() {
                    Ok(n) if n >= 2 => min_cell = n,
                    _ => {
                        return usage_err(
                            "invalid --min-cell (expected >= 2; use --allow-unsuppressed for 0)",
                        );
                    }
                },
                Err(e) => return usage_err(&e),
            },
            "--allow-unsuppressed" => allow_unsuppressed = true,
            "--json" => json_out = true,
            other => return usage_err(&format!("unknown compare flag `{other}`")),
        }
        i = i.saturating_add(1);
    }

    let (Some(b), Some(c)) = (baseline, candidate) else {
        return usage_err("`redeye bench compare` requires both `--baseline` and `--candidate`");
    };
    let effective_min = if allow_unsuppressed { 0 } else { min_cell };
    match run_compare(&b, &c, effective_min) {
        Ok(report) => {
            if json_out {
                let _ = writeln!(io::stdout(), "{}", report.to_json().to_json_string());
            } else {
                let _ = write!(io::stdout(), "{}", report.format_human());
            }
            Exit::Clean
        }
        Err(e) => refuse_err(&e),
    }
}

// ---- kit -----------------------------------------------------------------

fn cmd_kit_fetch(rest: &[String]) -> Exit {
    let mut name: Option<&str> = None;
    for arg in rest {
        match arg.as_str() {
            "-h" | "--help" => {
                let _ = writeln!(
                    io::stdout(),
                    "usage: redeye kit fetch [150m|25m|tiny|redeye-e-150m-0.4|redeye-e-25m-0.4|redeye-e-150m-0.3|redeye-e-25m-0.3|redeye-e-150m-0.2.1|redeye-e-25m-0.2.1|redeye-e-150m-0.2|redeye-e-25m-0.2|redeye-e-150m-0.1|380m]\n\n\
                     Print exact Hugging Face CLI and pure-curl commands to download a verified\n\
                     Apache-2.0 model kit (Redeye never performs silent network downloads)."
                );
                return Exit::Clean;
            }
            other if other.starts_with('-') => {
                return usage_err(&format!("unknown kit fetch flag `{other}`"));
            }
            pos => {
                if name.is_some() {
                    return usage_err("unexpected extra argument for `redeye kit fetch`");
                }
                name = Some(pos);
            }
        }
    }
    match format_kit_fetch(name) {
        Ok(text) => {
            let _ = write!(io::stdout(), "{text}");
            Exit::Clean
        }
        Err(e) => usage_err(&e),
    }
}

fn cmd_kit_seal(rest: &[String]) -> Exit {
    let mut dir_arg: Option<&str> = None;
    let mut spec_arg: Option<&str> = None;
    let mut backend_arg = "auto";
    let mut i = 0_usize;
    while let Some(arg) = rest.get(i).map(String::as_str) {
        match arg {
            "-h" | "--help" => {
                let _ = writeln!(
                    io::stdout(),
                    "usage: redeye kit seal DIR --spec FILE [--backend NAME]\n\n\
                     Seal Q8 RedeyeBaseV1 shards into canonical model_card_v4.bin and SHA256SUMS,\n\
                     pinning exact ScalarQ8 golden probe bits and self-verifying on the active backend."
                );
                return Exit::Clean;
            }
            "--spec" => match next_arg(rest, &mut i, arg) {
                Ok(v) => spec_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--backend" => match next_arg(rest, &mut i, arg) {
                Ok(v) => backend_arg = v,
                Err(e) => return usage_err(&e),
            },
            other if other.starts_with('-') => {
                return usage_err(&format!("unknown kit seal flag `{other}`"));
            }
            pos => {
                if dir_arg.is_some() {
                    return usage_err("unexpected extra positional argument");
                }
                dir_arg = Some(pos);
            }
        }
        i = i.saturating_add(1);
    }
    let Some(dir) = dir_arg else {
        return usage_err("`redeye kit seal` requires a kit directory");
    };
    let Some(spec) = spec_arg else {
        return usage_err("`redeye kit seal` requires `--spec <FILE>`");
    };
    let backend = match select_backend(backend_arg) {
        Ok(b) => b,
        Err(e) => return refuse_err(&e),
    };
    match kit_seal::seal_v4_kit(
        std::path::Path::new(dir),
        std::path::Path::new(spec),
        backend,
    ) {
        Ok(summary) => {
            let _ = writeln!(
                io::stdout(),
                "sealed     OK ({})\n\
                 identity   {}\n\
                 card       {}\n\
                 probe      {} tokens (ScalarQ8 -> {} 0-ULP PASS)\n\
                 sha256sums {} files pinned & verified\n\
                 xray_head  {}",
                summary.name,
                summary.identity_hex,
                summary.card_digest_hex,
                summary.probe_tokens,
                summary.backend_name,
                summary.sha256sums_count,
                if summary.has_xray { "OK" } else { "absent" },
            );
            Exit::Clean
        }
        Err(e) => refuse_err(&e),
    }
}

fn cmd_kit(args: &[String]) -> Exit {
    let Some(action) = args.first().map(String::as_str) else {
        return usage_err("usage: redeye kit <verify|info|fetch|seal> [args]");
    };
    let rest = args.get(1..).unwrap_or(&[]);
    match action {
        "-h" | "--help" => {
            let _ = write!(
                io::stdout(),
                concat!(
                    "usage: redeye kit <verify|info|fetch|seal> [args]\n\n",
                    "subcommands:\n",
                    "  fetch [150m|25m|tiny|380m]                Print offline-friendly download & verify commands\n",
                    "  verify [DIR] [--backend X]                Verify SHA256SUMS, model card, and 0-ULP golden probe\n",
                    "  info [DIR] [--backend X]                  Inspect model card identity, cuts, and limits\n",
                    "  seal DIR --spec FILE [--backend X]        Seal a v4 RedeyeBaseV1 kit (model_card_v4.bin + SHA256SUMS)\n"
                )
            );
            Exit::Clean
        }
        "fetch" => cmd_kit_fetch(rest),
        "seal" => cmd_kit_seal(rest),
        "verify" | "info" => {
            let mut dir_arg: Option<&str> = None;
            let mut backend_arg = "auto";
            let mut i = 0_usize;
            while let Some(arg) = rest.get(i).map(String::as_str) {
                match arg {
                    "-h" | "--help" => {
                        let _ = writeln!(
                            io::stdout(),
                            "usage: redeye kit {action} [DIR] [--backend NAME]\n\n\
                             Omit DIR to auto-discover an installed kit under $REDEYE_HOME/kits."
                        );
                        return Exit::Clean;
                    }
                    "--backend" => match next_arg(rest, &mut i, arg) {
                        Ok(v) => backend_arg = v,
                        Err(e) => return usage_err(&e),
                    },
                    other if other.starts_with('-') => {
                        return usage_err(&format!("unknown kit flag `{other}`"));
                    }
                    pos => {
                        if dir_arg.is_some() {
                            return usage_err("unexpected extra positional argument");
                        }
                        dir_arg = Some(pos);
                    }
                }
                i = i.saturating_add(1);
            }
            let Some(dir) = resolve_kit_dir(dir_arg) else {
                return refuse_err(
                    "no model kit found; pass a directory or run `redeye kit fetch` for download instructions",
                );
            };
            let backend = match select_backend(backend_arg) {
                Ok(b) => b,
                Err(e) => return refuse_err(&e),
            };
            if action == "verify" {
                let sums_checked = match verify_sha256sums(&dir) {
                    Ok(n) => n,
                    Err(e) => return refuse_err(&e),
                };
                let loaded = match LoadedKit::load(&dir, backend) {
                    Ok(k) => k,
                    Err(e) => return refuse_err(&e),
                };
                let _ = writeln!(
                    io::stdout(),
                    "kit        OK ({})\n\
                     identity   {}\n\
                     card       {}\n\
                     backend    {} (golden probe 0-ULP PASS)\n\
                     sha256sums {} files verified\n\
                     xray_head  {}",
                    loaded.card.name(),
                    loaded.identity_hex(),
                    loaded.card_digest_hex(),
                    loaded.backend_name,
                    sums_checked,
                    if loaded.has_xray() { "OK" } else { "absent" },
                );
                Exit::Clean
            } else {
                let loaded = match LoadedKit::load(&dir, backend) {
                    Ok(k) => k,
                    Err(e) => return refuse_err(&e),
                };
                let _ = write!(io::stdout(), "{}", format_kit_info(&loaded));
                Exit::Clean
            }
        }
        other => usage_err(&format!("unknown kit subcommand `{other}`")),
    }
}

// ---- policy --------------------------------------------------------------

const EXPLAIN_FLOW_USAGE: &str = concat!(
    "usage: redeye explain-flow --audit FILE [--session TAG]\n",
    "       redeye explain-flow --flow-state FILE [--policy POLICY]\n\n",
    "  --audit FILE       A redeye-audit-v2 JSONL log: per session, every call and result in\n",
    "                     order, the events that lowered trust or narrowed the audience, and\n",
    "                     why each held call was held (zero text: closed vocabulary only)\n",
    "  --session TAG      Only the session with this session_tag\n",
    "  --flow-state FILE  A hook session's flow state: its authority now, and what each\n",
    "                     contract of POLICY would meet from it\n",
    "  --policy POLICY    A file, `default` (the embedded policy) or `packs:a,b`\n"
);

fn cmd_explain_flow(args: &[String]) -> Exit {
    let mut audit: Option<&str> = None;
    let mut session: Option<&str> = None;
    let mut state: Option<&str> = None;
    let mut policy_arg: Option<&str> = None;
    let mut at = 0_usize;
    while let Some(arg) = args.get(at) {
        let value = match arg.as_str() {
            "-h" | "--help" => {
                let _ = write!(io::stdout(), "{EXPLAIN_FLOW_USAGE}");
                return Exit::Clean;
            }
            "--audit" => flag_value(args, &mut at, "--audit").map(|v| audit = Some(v)),
            "--session" => flag_value(args, &mut at, "--session").map(|v| session = Some(v)),
            "--flow-state" => flag_value(args, &mut at, "--flow-state").map(|v| state = Some(v)),
            "--policy" => flag_value(args, &mut at, "--policy").map(|v| policy_arg = Some(v)),
            other => return usage_err(&format!("unknown argument `{other}` for `explain-flow`")),
        };
        if let Err(exit) = value {
            return exit;
        }
        at = at.saturating_add(1);
    }
    match (audit, state) {
        (Some(path), None) => {
            if policy_arg.is_some() {
                return usage_err("`--policy` applies to `--flow-state` only");
            }
            let source = match read_bounded_utf8(Some(path), policy::AUDIT_BYTES_MAX) {
                Ok((_, s)) => s,
                Err(e) => return refuse_err(&e),
            };
            let timeline = explain_flow::explain_audit(&source, session);
            let _ = write!(io::stdout(), "{}", timeline.report);
            if timeline.sessions == 0 {
                return refuse_err("no redeye-audit-v2 session matched");
            }
            Exit::Clean
        }
        (None, Some(path)) => {
            if session.is_some() {
                return usage_err("`--session` applies to `--audit` only");
            }
            let (label, ir) = match policy::load_named(policy_arg.unwrap_or("default")) {
                Ok(loaded) => loaded,
                Err(e) => return refuse_err(&e),
            };
            match hook::PersistedFlow::read_for_explain(std::path::Path::new(path), &ir) {
                Ok((flow, same)) => {
                    let _ = write!(
                        io::stdout(),
                        "{}",
                        explain_flow::explain_state(
                            &label,
                            &ir,
                            &flow.trajectory,
                            flow.sanitize.secrets_flagged,
                            flow.pending.len(),
                            same,
                        )
                    );
                    Exit::Clean
                }
                Err(e) => refuse_err(&e),
            }
        }
        _ => usage_err(
            "usage: redeye explain-flow --audit FILE [--session TAG] | --flow-state FILE [--policy POLICY]",
        ),
    }
}

const POLICY_USAGE_LINE: &str =
    "usage: redeye policy <check|explain|packs|compose|simulate|prove|draft> ...";

const POLICY_USAGE: &str = concat!(
    "usage: redeye policy <check|explain|packs|compose|simulate|prove|draft> ...\n\n",
    "subcommands:\n",
    "  check [FILE]    Validate OpenAPPA v2 TOML syntax, bounds, and non-unlocking invariant\n",
    "  explain [FILE]  Print every tool contract, trust rank, and sanitizer in plain language\n",
    "  packs           List the embedded starter packs (policies/packs/v1)\n",
    "  compose --packs a,b [--output FILE]\n",
    "                  Compose base.toml and packs into one policy (duplicates refused,\n",
    "                  re-validated through import_v2)\n",
    "  simulate [--policy POLICY] [--fixtures builtin|FILE.jsonl]\n",
    "                  Run fixture cases (exit 1 if any fails)\n",
    "  prove --policy POLICY\n",
    "                  Bounded trajectory proof of the flow invariants, with a shrunk\n",
    "                  counterexample per failure (exit 1 on failure, exit 2 if inconclusive)\n",
    "  draft --audit FILE [--packs a,b] [--output FILE]\n",
    "                  Draft a policy from an audit log's observed tools; unknown tools\n",
    "                  are never authorized, only reported (exit 1 if any is unresolved)\n\n",
    "POLICY is a file, `default` (the embedded mcp-default.toml), or `packs:a,b`.\n",
    "Omit FILE for check/explain (or pass `default`) to inspect the embedded policy.\n"
);

/// The value after a flag.
fn flag_value<'a>(args: &'a [String], at: &mut usize, flag: &str) -> Result<&'a str, Exit> {
    *at = at.saturating_add(1);
    args.get(*at)
        .map(String::as_str)
        .ok_or_else(|| usage_err(&format!("`{flag}` needs a value")))
}

#[allow(
    clippy::too_many_lines,
    reason = "flag parsing and output for five policy subcommands"
)]
fn cmd_policy_more(action: &str, args: &[String]) -> Exit {
    let mut packs_arg: Option<&str> = None;
    let mut output: Option<&str> = None;
    let mut policy_arg: Option<&str> = None;
    let mut fixtures: Option<&str> = None;
    let mut audit: Option<&str> = None;
    let mut at = 0_usize;
    while let Some(arg) = args.get(at) {
        let value = match arg.as_str() {
            "-h" | "--help" => {
                let _ = write!(io::stdout(), "{POLICY_USAGE}");
                return Exit::Clean;
            }
            "--packs" => flag_value(args, &mut at, "--packs").map(|v| packs_arg = Some(v)),
            "--output" => flag_value(args, &mut at, "--output").map(|v| output = Some(v)),
            "--policy" => flag_value(args, &mut at, "--policy").map(|v| policy_arg = Some(v)),
            "--fixtures" => flag_value(args, &mut at, "--fixtures").map(|v| fixtures = Some(v)),
            "--audit" => flag_value(args, &mut at, "--audit").map(|v| audit = Some(v)),
            other => {
                return usage_err(&format!("unknown argument `{other}` for `policy {action}`"));
            }
        };
        if let Err(exit) = value {
            return exit;
        }
        at = at.saturating_add(1);
    }
    let allowed: &[(&str, bool)] = &[
        ("--packs", packs_arg.is_some()),
        ("--output", output.is_some()),
        ("--policy", policy_arg.is_some()),
        ("--fixtures", fixtures.is_some()),
        ("--audit", audit.is_some()),
    ];
    let accepts: &[&str] = match action {
        "packs" => &[],
        "compose" => &["--packs", "--output"],
        "simulate" => &["--policy", "--fixtures"],
        "prove" => &["--policy"],
        _ => &["--audit", "--packs", "--output"],
    };
    if let Some((flag, _)) = allowed.iter().find(|(f, set)| *set && !accepts.contains(f)) {
        return usage_err(&format!("`{flag}` does not apply to `policy {action}`"));
    }
    let write_out = |text: &str, what: &str| -> Exit {
        match output {
            None => {
                let _ = write!(io::stdout(), "{text}");
                Exit::Clean
            }
            Some(path) => match fsutil::write_atomic(std::path::Path::new(path), text) {
                Ok(backup) => {
                    let _ = writeln!(
                        io::stderr().lock(),
                        "redeye: wrote {what} to `{path}`{}",
                        backup.map_or_else(String::new, |b| format!(
                            " (previous file kept at `{}`)",
                            b.display()
                        ))
                    );
                    Exit::Clean
                }
                Err(e) => refuse_err(&e),
            },
        }
    };
    match action {
        "packs" => match policy::format_packs() {
            Ok(text) => {
                let _ = write!(io::stdout(), "{text}");
                Exit::Clean
            }
            Err(e) => refuse_err(&e),
        },
        "compose" => {
            let Some(list) = packs_arg else {
                return usage_err("usage: redeye policy compose --packs a,b [--output FILE]");
            };
            let names = policy::split_list(list);
            match packs::compose(&names, &[]) {
                Ok(composed) => write_out(&composed.toml, "the composed policy"),
                Err(e) => refuse_err(&e),
            }
        }
        "simulate" => {
            let policy = match policy_arg.map(policy::load_named) {
                None => None,
                Some(Ok(loaded)) => Some(loaded),
                Some(Err(e)) => return refuse_err(&e),
            };
            let cases = match fixtures.unwrap_or("builtin") {
                "builtin" => packs::builtin_fixtures(),
                file => policy::fixtures_from_file(file),
            };
            let cases = match cases {
                Ok(c) => c,
                Err(e) => return refuse_err(&e),
            };
            let label = policy
                .as_ref()
                .map_or("each case's own packs", |(label, _)| label.as_str());
            let sim = policy::simulate(policy.as_ref().map(|(_, ir)| ir), &cases);
            let _ = write!(
                io::stdout(),
                "policy simulate: {} case(s) against {label}\n{}",
                cases.len(),
                sim.report
            );
            if sim.failed > 0 {
                Exit::Flagged
            } else if sim.passed == 0 {
                refuse_err("no fixture case applied to this policy")
            } else {
                Exit::Clean
            }
        }
        "prove" => {
            let Some(spec) = policy_arg else {
                return usage_err("usage: redeye policy prove --policy FILE|default|packs:a,b");
            };
            let (label, ir) = match policy::load_named(spec) {
                Ok(loaded) => loaded,
                Err(e) => return refuse_err(&e),
            };
            let proof = policy_prove::prove(&ir);
            let _ = write!(
                io::stdout(),
                "{}",
                policy_prove::format_proof(&label, &ir, &proof)
            );
            match proof.verdict() {
                policy_prove::Verdict::Proved => Exit::Clean,
                policy_prove::Verdict::Failed => Exit::Flagged,
                // Nothing is proved: unknown, never a pass.
                policy_prove::Verdict::Inconclusive => Exit::Refused,
            }
        }
        _ => {
            let Some(path) = audit else {
                return usage_err(
                    "usage: redeye policy draft --audit FILE [--packs a,b] [--output FILE]",
                );
            };
            let source = match read_bounded_utf8(Some(path), policy::AUDIT_BYTES_MAX) {
                Ok((_, s)) => s,
                Err(e) => return refuse_err(&e),
            };
            let names = packs_arg.map(policy::split_list);
            let drafted = match policy::draft(&source, names.as_deref()) {
                Ok(d) => d,
                Err(e) => return refuse_err(&e),
            };
            let mut err = io::stderr().lock();
            let _ = writeln!(
                err,
                "redeye: policy draft: {} record(s){}; {} tool(s) matched reviewed templates ({}); {} unresolved finding(s)",
                drafted.records,
                if drafted.skipped_lines == 0 {
                    String::new()
                } else {
                    format!(", {} unreadable line(s) skipped", drafted.skipped_lines)
                },
                drafted.matched.len(),
                if drafted.packs.is_empty() {
                    "no pack".to_owned()
                } else {
                    drafted.packs.join(", ")
                },
                drafted.findings.len()
            );
            for finding in &drafted.findings {
                let _ = writeln!(err, "  {finding}");
            }
            drop(err);
            let exit = write_out(&drafted.toml, "the drafted policy");
            if exit == Exit::Clean && !drafted.findings.is_empty() {
                Exit::Flagged
            } else {
                exit
            }
        }
    }
}

fn cmd_policy(args: &[String]) -> Exit {
    let Some(action) = args.first().map(String::as_str) else {
        return usage_err(POLICY_USAGE_LINE);
    };
    if matches!(action, "-h" | "--help") {
        let _ = write!(io::stdout(), "{POLICY_USAGE}");
        return Exit::Clean;
    }
    if matches!(action, "packs" | "compose" | "simulate" | "prove" | "draft") {
        return cmd_policy_more(action, args.get(1..).unwrap_or(&[]));
    }
    if !matches!(action, "check" | "explain") {
        return usage_err(&format!("unknown policy subcommand `{action}`"));
    }
    let rest = args.get(1..).unwrap_or(&[]);
    let mut file_arg: Option<&str> = None;
    for arg in rest {
        match arg.as_str() {
            "-h" | "--help" => {
                let _ = writeln!(
                    io::stdout(),
                    "usage: redeye policy {action} [FILE|default]\n\n\
                     Omit FILE (or pass `default`) to inspect the embedded mcp-default.toml policy."
                );
                return Exit::Clean;
            }
            other if other.starts_with('-') => {
                return usage_err(&format!("unknown policy flag `{other}`"));
            }
            pos => {
                if file_arg.is_some() {
                    return usage_err("too many arguments for `redeye policy`");
                }
                file_arg = Some(pos);
            }
        }
    }
    let (label, source) = match file_arg {
        None | Some("default") => (
            "<embedded:mcp-default.toml>".to_owned(),
            DEFAULT_POLICY_TOML.to_owned(),
        ),
        Some(p) => match read_bounded_utf8(Some(p), json::MAX_BYTES) {
            Ok((_, s)) => (p.to_owned(), s),
            Err(e) => return refuse_err(&e),
        },
    };
    let ir = match policy::load_policy(&source) {
        Ok(ir) => ir,
        Err(e) => return refuse_err(&policy::format_import_failure(&label, &e)),
    };
    if action == "check" {
        let _ = write!(io::stdout(), "{}", policy::format_check(&label, &ir));
    } else {
        let _ = write!(io::stdout(), "{}", policy::format_explain(&label, &ir));
    }
    Exit::Clean
}

// ---- helpers & entrypoint ------------------------------------------------

// ---- daemon --------------------------------------------------------------

const DAEMON_USAGE: &str = "\
usage: redeye daemon start [--socket PATH] [--kit DIR] [--deep] [--threads N] [--idle-timeout SECS]
       redeye daemon status|reload|stop [--socket PATH]

A resident, stateless inference daemon: it admits one kit (card, shards,
tokenizer, X-Ray head, golden self-test) and scores for callers that pass
--daemon auto|require (scan, xray, mcp-proxy, hook). It holds no flow state,
approvals, audit records or budgets; callers judge the verdict from the exact
logits it returns. `start` runs in the foreground (use your service manager
or `&` to background it).

socket: $XDG_RUNTIME_DIR/redeye/v1.sock, or --socket PATH (absolute). There is
no /tmp fallback. Every parent directory must be root's or yours and not group-
or world-writable; the socket's directory must be yours, mode 0700 (created so).

options:
  --socket PATH          Socket path
  --kit DIR              Model kit directory (else auto-discovered)
  --deep                 Prefer the 380M kit when auto-discovering
  --threads N            Encoder worker threads 1..=16 (default 1)
  --idle-timeout SECS    Exit after SECS without a connection (default 900; 0 = never)

reload: admit the kit directory again (with its self-test) and swap it in;
        a refused admission keeps the current generation serving.

exit codes: 0 ok · 2 refused (no daemon, untrusted socket, bad kit) · 64 usage
";

fn cmd_daemon(args: &[String]) -> Exit {
    let Some(action) = args.first().map(String::as_str) else {
        return usage_err(DAEMON_USAGE.trim_end());
    };
    if matches!(action, "-h" | "--help") {
        let _ = write!(io::stdout(), "{DAEMON_USAGE}");
        return Exit::Clean;
    }
    let mut socket: Option<&str> = None;
    let mut kit_arg: Option<&str> = None;
    let mut deep = false;
    let mut threads = 1_usize;
    let mut idle = Some(std::time::Duration::from_secs(daemon::IDLE_DEFAULT_SECS));
    let rest = args.get(1..).unwrap_or(&[]);
    let mut i = 0_usize;
    while let Some(arg) = rest.get(i).map(String::as_str) {
        let start_only = matches!(arg, "--kit" | "--deep" | "--threads" | "--idle-timeout");
        if start_only && action != "start" {
            return usage_err(&format!("`{arg}` applies to `redeye daemon start` only"));
        }
        match arg {
            "-h" | "--help" => {
                let _ = write!(io::stdout(), "{DAEMON_USAGE}");
                return Exit::Clean;
            }
            "--socket" => match next_arg(rest, &mut i, arg) {
                Ok(v) => socket = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--kit" => match next_arg(rest, &mut i, arg) {
                Ok(v) => kit_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--deep" => deep = true,
            "--threads" => match next_arg(rest, &mut i, arg).and_then(exec::parse_threads) {
                Ok(n) => threads = n,
                Err(e) => return usage_err(&e),
            },
            "--idle-timeout" => match next_arg(rest, &mut i, arg) {
                Ok(v) => match v.parse::<u64>() {
                    Ok(0) => idle = None,
                    Ok(secs) if secs <= 7 * 24 * 3600 => {
                        idle = Some(std::time::Duration::from_secs(secs));
                    }
                    _ => return usage_err("invalid --idle-timeout (expected 0..=604800 seconds)"),
                },
                Err(e) => return usage_err(&e),
            },
            other => return usage_err(&format!("unknown daemon flag `{other}`")),
        }
        i = i.saturating_add(1);
    }
    let done =
        match action {
            "start" => {
                let Some(dir) = resolve_kit_dir_for(kit_arg, deep) else {
                    return refuse_err(
                        "no model kit found; pass `--kit <DIR>` or run `redeye kit fetch`",
                    );
                };
                daemon::start(&dir, socket, threads, idle).map(|()| None)
            }
            "status" => daemon::status(socket).map(Some),
            "reload" => daemon::manage(socket, ipc::RELOAD)
                .map(|_| Some("redeye daemon: reloaded".to_owned())),
            "stop" => daemon::manage(socket, ipc::STOP)
                .map(|_| Some("redeye daemon: stopping".to_owned())),
            other => return usage_err(&format!("unknown daemon action `{other}`")),
        };
    match done {
        Ok(Some(line)) => {
            let _ = writeln!(io::stdout(), "{line}");
            Exit::Clean
        }
        Ok(None) => Exit::Clean,
        Err(e) => refuse_err(&e),
    }
}

// ---- decide --------------------------------------------------------------

const EXPLICIT_ABSTAIN_OPTION: &str = "Insufficient evidence or ambiguous — abstain and escalate.";

const DECIDE_USAGE: &str = "\
usage: redeye decide [FILE|-] --question TEXT --option A --option B [options]
       redeye decide [FILE|-] --questions-json FILE [options]
       redeye decide [FILE|-] --preset route [options]

Score one or more typed zero-shot policy questions (yes_no, choice, rubric) over
shared untrusted text using a v4 kit's isolated Decide-LoRA / DynamicOptionHead. Shared-context
multi-question batches encode each document window ONCE (0-ULP bit-exact across
CPU backends and thread counts) with optional temperature scaling, confidence/margin
abstention, order-invariance verification, explicit abstention, and local --deep-kit escalation.

single-question options:
  -q, --question TEXT         Policy question to evaluate
  -o, --option TEXT           Candidate option text (repeat 2..=64 times; optional
                              for --type yes_no where it defaults to no / yes)
      --type KIND             Question type: choice (default), yes_no, or rubric
      --rubric-scores V0,V1   Comma-separated numeric scores for --type rubric
                              (defaults to 0, 1, ..., K-1)
      --preset NAME           Built-in question preset: route (4-tier local model router)

multi-question shared-context options:
      --questions-json FILE   JSON file {\"questions\":[{\"id\",\"type\",\"question\",
                              \"options\":[...],\"scores\":[...]}]} (1..=32 questions,
                              encodes input windows once)

calibration, cascade & output options:
      --task TEXT             Optional user task text for task-conditioned scoring
      --kit DIR               Primary v4 model kit directory (or REDEYE_KIT)
      --deep-kit DIR          Optional deeper v4 kit to escalate to on abstain
      --deep-socket PATH      Optional resident daemon socket for the deep cascade tier
      --temperature T         Post-hoc temperature divisor >= decide.json floor (never sharpens)
      --abstain-below P       Abstain / escalate when top-1 probability < P (0..=1)
      --min-margin M          Abstain / escalate when (top1 - top2) < M (0..=1)
      --abstain-option        Append explicit insufficient-evidence abstain option (choice only)
      --verify-order          Score forward + reversed option orders; abstain on winner flip
      --fail-on-abstain       Exit 1 when any question abstains after local cascade
      --receipt PATH          Write private 0600 0-ULP decision receipt JSON
      --daemon MODE           Resident daemon mode: off (default), auto, or require
      --socket PATH           Absolute path to the resident daemon Unix socket
      --threads N             Worker threads for CPU inference (default: 1)
      --json                  Emit structured JSON (verdict, escalate, margin, entropy, ...)
  -h, --help                  Print this help text
";

fn build_decide_preset(name: &str) -> Result<Vec<OwnedDecideQuestion>, String> {
    match name {
        "route" => Ok(vec![OwnedDecideQuestion {
            id: "route".to_owned(),
            kind: QuestionKind::Choice,
            question: "Which execution tier should handle this request based on complexity, risk, and latency?".to_owned(),
            options: vec![
                "local_fast: simple, routine, low-risk task safe for a fast small local model".to_owned(),
                "local_deep: complex reasoning, code analysis, or borderline security task needing a deeper local model".to_owned(),
                "cloud_frontier: open-ended frontier synthesis or broad world-knowledge task needing a frontier model".to_owned(),
                "block_or_ask_human: risky, ambiguous, credential-bearing, or policy-violating request requiring refusal or human approval".to_owned(),
            ],
            rubric_scores: None,
        }]),
        other => Err(format!("unknown --preset `{other}` (expected route)")),
    }
}

fn apply_explicit_abstain_option(
    scored: &mut redeye_model::encoder_text::ScoredQuestionSet,
    abstain_indices: &[Option<usize>],
) {
    let mut any = false;
    for (dec, opt_idx) in scored.decisions.iter_mut().zip(abstain_indices) {
        if let Some(abstain_idx) = *opt_idx
            && dec.winner == abstain_idx
        {
            dec.verdict = DecisionVerdict::Abstain;
            if dec.abstain_reason.is_none() {
                dec.abstain_reason = Some("explicit_abstain");
            }
        }
        if dec.verdict == DecisionVerdict::Abstain {
            any = true;
        }
    }
    scored.any_abstained = any;
}

#[allow(
    clippy::too_many_arguments,
    reason = "single pass helper shared across primary and deep cascade tiers"
)]
fn score_decide_pass(
    engine: &Scorer,
    owned_questions: &[OwnedDecideQuestion],
    specs: &[DynamicQuestionSpec<'_>],
    task: Option<&str>,
    content: &str,
    cal: DecisionCalibration,
    verify_order: bool,
    abstain_indices: &[Option<usize>],
) -> Result<
    (
        redeye_model::encoder_text::ScoredQuestionSet,
        bool,
        Option<Vec<OrderCheck>>,
    ),
    String,
> {
    let (mut result, cache_hit, order_checks) = if verify_order {
        let rev_opt_slices: Vec<Vec<&str>> = owned_questions
            .iter()
            .map(|q| q.options.iter().rev().map(String::as_str).collect())
            .collect();
        let rev_rubric_vecs: Vec<Option<Vec<f32>>> = owned_questions
            .iter()
            .map(|q| {
                q.rubric_scores
                    .as_ref()
                    .map(|sv| sv.iter().rev().copied().collect())
            })
            .collect();
        let rev_specs: Vec<DynamicQuestionSpec<'_>> = owned_questions
            .iter()
            .zip(&rev_opt_slices)
            .zip(&rev_rubric_vecs)
            .map(|((q, opts), rub)| DynamicQuestionSpec {
                kind: q.kind,
                question: q.question.as_str(),
                options: opts.as_slice(),
                rubric_scores: rub.as_deref(),
            })
            .collect();
        let (merged, hit, checks) =
            engine.decide_set_order_verified(specs, &rev_specs, task, content, cal)?;
        (merged, hit, Some(checks))
    } else {
        let (res, hit) = engine.decide_set(specs, task, content, cal)?;
        (res, hit, None)
    };
    apply_explicit_abstain_option(&mut result, abstain_indices);
    Ok((result, cache_hit, order_checks))
}

struct OwnedDecideQuestion {
    id: String,
    kind: QuestionKind,
    question: String,
    options: Vec<String>,
    rubric_scores: Option<Vec<f32>>,
}

fn parse_question_kind(raw: &str) -> Result<QuestionKind, String> {
    match raw {
        "yes_no" | "yes-no" | "binary" => Ok(QuestionKind::YesNo),
        "choice" | "multi" => Ok(QuestionKind::Choice),
        "rubric" | "ordinal" => Ok(QuestionKind::Rubric),
        other => Err(format!(
            "unknown --type `{other}` (expected choice, yes_no, or rubric)"
        )),
    }
}

fn parse_f32_flag(flag: &str, raw: &str) -> Result<f32, String> {
    let v: f32 = raw
        .parse()
        .map_err(|_| format!("{flag} expects a finite decimal number, got `{raw}`"))?;
    if !v.is_finite() {
        return Err(format!("{flag} must be finite, got `{raw}`"));
    }
    Ok(v)
}

fn parse_rubric_scores_csv(raw: &str) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            return Err("--rubric-scores contains an empty entry".to_owned());
        }
        out.push(parse_f32_flag("--rubric-scores", trimmed)?);
    }
    Ok(out)
}

#[allow(
    clippy::too_many_lines,
    reason = "strict schema validation for yes_no, choice, and rubric question batches"
)]
fn parse_questions_json_file(path: &str) -> Result<Vec<OwnedDecideQuestion>, String> {
    let (_, raw) = read_bounded_utf8(Some(path), json::MAX_BYTES)?;
    let root = json::parse(&raw).map_err(|e| format!("invalid --questions-json: {e:?}"))?;
    let list = match &root {
        Value::Array(arr) => arr,
        Value::Object(_) => match root.get("questions") {
            Some(Value::Array(arr)) => arr,
            _ => {
                return Err(
                    "--questions-json must be a JSON array or an object with a `questions` array"
                        .to_owned(),
                );
            }
        },
        _ => return Err("--questions-json must be a JSON object or array".to_owned()),
    };
    if list.is_empty() || list.len() > DECIDE_QUESTIONS_MAX {
        return Err(format!(
            "--questions-json must contain 1..={DECIDE_QUESTIONS_MAX} questions, got {}",
            list.len()
        ));
    }
    let mut out = Vec::with_capacity(list.len());
    for (idx, item) in list.iter().enumerate() {
        if item.as_object().is_none() {
            return Err(format!("questions[{idx}] must be a JSON object"));
        }
        let id = item
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map_or_else(|| format!("q{idx}"), ToOwned::to_owned);
        let kind = match item.get("type").and_then(Value::as_str) {
            Some(k) => parse_question_kind(k)?,
            None => QuestionKind::Choice,
        };
        let Some(q_text) = item
            .get("question")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            return Err(format!(
                "questions[{idx}] requires non-empty `question` string"
            ));
        };
        let mut opts: Vec<String> = match item.get("options") {
            Some(Value::Array(arr)) => {
                let mut v = Vec::with_capacity(arr.len());
                for (oi, ov) in arr.iter().enumerate() {
                    let Some(s) = ov.as_str().filter(|s| !s.is_empty()) else {
                        return Err(format!(
                            "questions[{idx}].options[{oi}] must be a non-empty string"
                        ));
                    };
                    v.push(s.to_owned());
                }
                v
            }
            Some(_) => return Err(format!("questions[{idx}].options must be a JSON array")),
            None if kind == QuestionKind::YesNo => vec!["no".to_owned(), "yes".to_owned()],
            None => return Err(format!("questions[{idx}] requires `options` array")),
        };
        if kind == QuestionKind::YesNo && opts.len() != 2 {
            return Err(format!(
                "questions[{idx}] of type `yes_no` must have exactly 2 options, got {}",
                opts.len()
            ));
        }
        if opts.len() < 2 || opts.len() > DECIDE_OPTIONS_MAX {
            return Err(format!(
                "questions[{idx}] must have 2..={DECIDE_OPTIONS_MAX} options, got {}",
                opts.len()
            ));
        }
        let rubric_scores = match item.get("scores") {
            Some(Value::Array(arr)) => {
                if kind != QuestionKind::Rubric {
                    return Err(format!(
                        "questions[{idx}] sets `scores` but type is `{}` (expected `rubric`)",
                        kind.as_str()
                    ));
                }
                if arr.len() != opts.len() {
                    return Err(format!(
                        "questions[{idx}].scores length ({}) must match options length ({})",
                        arr.len(),
                        opts.len()
                    ));
                }
                let mut sv = Vec::with_capacity(arr.len());
                for (si, v) in arr.iter().enumerate() {
                    let f = match v {
                        Value::Float(x) => *x,
                        Value::Int(n) => {
                            #[allow(clippy::cast_precision_loss, reason = "bounded rubric score")]
                            {
                                *n as f64
                            }
                        }
                        _ => {
                            return Err(format!("questions[{idx}].scores[{si}] must be numeric"));
                        }
                    };
                    #[allow(clippy::cast_possible_truncation, reason = "rubric score is f32")]
                    let f32v = f as f32;
                    if !f32v.is_finite() {
                        return Err(format!("questions[{idx}].scores[{si}] must be finite"));
                    }
                    sv.push(f32v);
                }
                Some(sv)
            }
            Some(_) => return Err(format!("questions[{idx}].scores must be a JSON array")),
            None => None,
        };
        if opts.is_empty() {
            opts.push("no".to_owned());
        }
        out.push(OwnedDecideQuestion {
            id,
            kind,
            question: q_text.to_owned(),
            options: opts,
            rubric_scores,
        });
    }
    Ok(out)
}

fn decision_to_json_fields(
    q: &OwnedDecideQuestion,
    dec: &QuestionDecision,
    order_check: Option<OrderCheck>,
) -> Vec<(String, Value)> {
    let winner_label = q.options.get(dec.winner).map_or("", String::as_str);
    let opts_val: Vec<Value> = q
        .options
        .iter()
        .enumerate()
        .map(|(idx, opt)| {
            let logit = dec.logits.get(idx).copied().unwrap_or(0.0);
            let cal_logit = dec.calibrated_logits.get(idx).copied().unwrap_or(logit);
            let prob = dec.probabilities.get(idx).copied().unwrap_or(0.0);
            Value::Object(vec![
                (
                    "index".to_owned(),
                    Value::Int(i64::try_from(idx).unwrap_or(0)),
                ),
                ("label".to_owned(), Value::Str(opt.clone())),
                ("logit".to_owned(), Value::Float(f64::from(logit))),
                (
                    "calibrated_logit".to_owned(),
                    Value::Float(f64::from(cal_logit)),
                ),
                ("probability".to_owned(), Value::Float(f64::from(prob))),
                (
                    "bits_hex".to_owned(),
                    Value::Str(format!("{:08x}", logit.to_bits())),
                ),
            ])
        })
        .collect();
    let escalate = dec.verdict == DecisionVerdict::Abstain;
    let mut fields = vec![
        ("type".to_owned(), Value::Str(q.kind.as_str().to_owned())),
        (
            "verdict".to_owned(),
            Value::Str(dec.verdict.as_str().to_owned()),
        ),
        ("escalate".to_owned(), Value::Bool(escalate)),
        (
            "abstain_reason".to_owned(),
            dec.abstain_reason
                .map_or(Value::Null, |r| Value::Str(r.to_owned())),
        ),
        (
            "winner_index".to_owned(),
            Value::Int(i64::try_from(dec.winner).unwrap_or(0)),
        ),
        ("winner".to_owned(), Value::Str(winner_label.to_owned())),
        (
            "confidence".to_owned(),
            Value::Float(f64::from(dec.confidence)),
        ),
        ("margin".to_owned(), Value::Float(f64::from(dec.margin))),
        ("entropy".to_owned(), Value::Float(f64::from(dec.entropy))),
    ];
    if dec.kind == QuestionKind::YesNo {
        let p_yes = dec.probabilities.get(1).copied().unwrap_or(0.0);
        fields.push(("probability_yes".to_owned(), Value::Float(f64::from(p_yes))));
    }
    if let Some(exp_score) = dec.expected_score {
        fields.push((
            "expected_score".to_owned(),
            Value::Float(f64::from(exp_score)),
        ));
    }
    if let Some(oc) = order_check {
        fields.push((
            "order_consistent".to_owned(),
            Value::Bool(oc.order_consistent),
        ));
        fields.push((
            "order_max_prob_delta".to_owned(),
            Value::Float(f64::from(oc.max_prob_delta)),
        ));
    }
    fields.push(("options".to_owned(), Value::Array(opts_val)));
    fields
}

#[allow(
    clippy::too_many_lines,
    reason = "CLI flag parsing, optional local cascade, and structured JSON/human output for decide"
)]
fn cmd_decide(args: &[String]) -> Exit {
    let mut file: Option<&str> = None;
    let mut question: Option<&str> = None;
    let mut options: Vec<&str> = Vec::new();
    let mut q_kind = QuestionKind::Choice;
    let mut explicit_type = false;
    let mut rubric_scores_arg: Option<&str> = None;
    let mut questions_json_arg: Option<&str> = None;
    let mut preset_arg: Option<&str> = None;
    let mut task: Option<&str> = None;
    let mut kit_arg: Option<&str> = None;
    let mut deep_kit_arg: Option<&str> = None;
    let mut deep_socket_arg: Option<&str> = None;
    let mut temp_override: Option<f32> = None;
    let mut abstain_below: Option<f32> = None;
    let mut min_margin: Option<f32> = None;
    let mut abstain_option = false;
    let mut verify_order = false;
    let mut fail_on_abstain = false;
    let mut daemon_mode = DaemonMode::Off;
    let mut socket_arg: Option<&str> = None;
    let mut receipt_arg: Option<&str> = None;
    let mut threads: usize = 1;
    let mut as_json = false;

    let mut i = 0;
    while let Some(arg) = args.get(i).map(String::as_str) {
        match arg {
            "-h" | "--help" => {
                let _ = write!(io::stdout(), "{DECIDE_USAGE}");
                return Exit::Clean;
            }
            "-q" | "--question" => match next_arg(args, &mut i, arg) {
                Ok(val) => question = Some(val),
                Err(e) => return usage_err(&e),
            },
            "-o" | "--option" => match next_arg(args, &mut i, arg) {
                Ok(val) => options.push(val),
                Err(e) => return usage_err(&e),
            },
            "--type" => match next_arg(args, &mut i, arg).and_then(parse_question_kind) {
                Ok(k) => {
                    q_kind = k;
                    explicit_type = true;
                }
                Err(e) => return usage_err(&e),
            },
            "--preset" => match next_arg(args, &mut i, arg) {
                Ok(val) => preset_arg = Some(val),
                Err(e) => return usage_err(&e),
            },
            "--rubric-scores" => match next_arg(args, &mut i, arg) {
                Ok(val) => rubric_scores_arg = Some(val),
                Err(e) => return usage_err(&e),
            },
            "--questions-json" => match next_arg(args, &mut i, arg) {
                Ok(val) => questions_json_arg = Some(val),
                Err(e) => return usage_err(&e),
            },
            "--task" => match next_arg(args, &mut i, arg) {
                Ok(val) => task = Some(val),
                Err(e) => return usage_err(&e),
            },
            "--kit" => match next_arg(args, &mut i, arg) {
                Ok(val) => kit_arg = Some(val),
                Err(e) => return usage_err(&e),
            },
            "--deep-kit" => match next_arg(args, &mut i, arg) {
                Ok(val) => deep_kit_arg = Some(val),
                Err(e) => return usage_err(&e),
            },
            "--deep-socket" => match next_arg(args, &mut i, arg) {
                Ok(val) => deep_socket_arg = Some(val),
                Err(e) => return usage_err(&e),
            },
            "--temperature" => {
                match next_arg(args, &mut i, arg).and_then(|v| parse_f32_flag("--temperature", v)) {
                    Ok(t) if t >= 1.0 => temp_override = Some(t),
                    Ok(t) => {
                        return usage_err(&format!(
                            "--temperature must be >= 1.0 (never sharpens), got {t}"
                        ));
                    }
                    Err(e) => return usage_err(&e),
                }
            }
            "--abstain-below" => {
                match next_arg(args, &mut i, arg).and_then(|v| parse_f32_flag("--abstain-below", v))
                {
                    Ok(p) if (0.0..=1.0).contains(&p) => abstain_below = Some(p),
                    Ok(p) => {
                        return usage_err(&format!("--abstain-below must be in 0..=1, got {p}"));
                    }
                    Err(e) => return usage_err(&e),
                }
            }
            "--min-margin" => {
                match next_arg(args, &mut i, arg).and_then(|v| parse_f32_flag("--min-margin", v)) {
                    Ok(m) if (0.0..=1.0).contains(&m) => min_margin = Some(m),
                    Ok(m) => return usage_err(&format!("--min-margin must be in 0..=1, got {m}")),
                    Err(e) => return usage_err(&e),
                }
            }
            "--abstain-option" => abstain_option = true,
            "--verify-order" => verify_order = true,
            "--fail-on-abstain" => fail_on_abstain = true,
            "--daemon" => match next_arg(args, &mut i, arg).and_then(DaemonMode::parse) {
                Ok(m) => daemon_mode = m,
                Err(e) => return usage_err(&e),
            },
            "--socket" => match next_arg(args, &mut i, arg) {
                Ok(val) => socket_arg = Some(val),
                Err(e) => return usage_err(&e),
            },
            "--receipt" => match next_arg(args, &mut i, arg) {
                Ok(val) => receipt_arg = Some(val),
                Err(e) => return usage_err(&e),
            },
            "--threads" => match next_arg(args, &mut i, arg).and_then(exec::parse_threads) {
                Ok(n) => threads = n,
                Err(e) => return usage_err(&e),
            },
            "--json" => as_json = true,
            flag if flag.starts_with('-') && flag != "-" => {
                return usage_err(&format!("unknown flag for decide: `{flag}`"));
            }
            pos => {
                if file.is_some() {
                    return usage_err("decide accepts at most one FILE argument");
                }
                file = Some(pos);
            }
        }
        i = i.saturating_add(1);
    }

    if deep_socket_arg.is_some() && deep_kit_arg.is_none() {
        return usage_err(
            "--deep-socket requires --deep-kit DIR to pin the deep daemon's configuration and SHA256SUMS",
        );
    }
    if receipt_arg.is_some() && (verify_order || abstain_option) {
        return usage_err(
            "--receipt cannot be combined with --verify-order or --abstain-option (receipts commit to single-pass raw logits)",
        );
    }

    let is_multi = questions_json_arg.is_some();
    let mut owned_questions: Vec<OwnedDecideQuestion> = if let Some(preset) = preset_arg {
        if questions_json_arg.is_some()
            || question.is_some()
            || !options.is_empty()
            || explicit_type
            || rubric_scores_arg.is_some()
        {
            return usage_err(
                "--preset cannot be combined with --questions-json, --question, --option, --type, or --rubric-scores",
            );
        }
        match build_decide_preset(preset) {
            Ok(qs) => qs,
            Err(e) => return usage_err(&e),
        }
    } else if let Some(q_path) = questions_json_arg {
        if question.is_some() || !options.is_empty() || rubric_scores_arg.is_some() {
            return usage_err(
                "--questions-json cannot be combined with --question, --option, or --rubric-scores",
            );
        }
        match parse_questions_json_file(q_path) {
            Ok(qs) => qs,
            Err(e) => return refuse_err(&e),
        }
    } else {
        let Some(q) = question.filter(|s| !s.is_empty()) else {
            return usage_err("decide requires --question TEXT (or --questions-json FILE)");
        };
        let opts_owned: Vec<String> = if options.is_empty() && q_kind == QuestionKind::YesNo {
            vec!["no".to_owned(), "yes".to_owned()]
        } else {
            options.iter().map(|s| (*s).to_owned()).collect()
        };
        if q_kind == QuestionKind::YesNo && opts_owned.len() != 2 {
            return usage_err(
                "--type yes_no requires exactly 2 --option values (or omit for no/yes)",
            );
        }
        if opts_owned.len() < 2
            || opts_owned.len() > DECIDE_OPTIONS_MAX
            || opts_owned.iter().any(String::is_empty)
        {
            return usage_err(&format!(
                "decide requires 2..={DECIDE_OPTIONS_MAX} non-empty --option TEXT values"
            ));
        }
        let rubric_scores = if let Some(csv) = rubric_scores_arg {
            if q_kind != QuestionKind::Rubric {
                return usage_err("--rubric-scores requires --type rubric");
            }
            match parse_rubric_scores_csv(csv) {
                Ok(sv) if sv.len() == opts_owned.len() => Some(sv),
                Ok(sv) => {
                    return usage_err(&format!(
                        "--rubric-scores count ({}) must match --option count ({})",
                        sv.len(),
                        opts_owned.len()
                    ));
                }
                Err(e) => return usage_err(&e),
            }
        } else {
            None
        };
        vec![OwnedDecideQuestion {
            id: "q0".to_owned(),
            kind: q_kind,
            question: q.to_owned(),
            options: opts_owned,
            rubric_scores,
        }]
    };

    let mut abstain_indices: Vec<Option<usize>> = Vec::with_capacity(owned_questions.len());
    if abstain_option {
        for q in &mut owned_questions {
            if q.kind != QuestionKind::Choice {
                return usage_err(
                    "--abstain-option is only supported for choice questions (not yes_no or rubric)",
                );
            }
            if q.options.len() >= DECIDE_OPTIONS_MAX {
                return usage_err(&format!(
                    "--abstain-option requires fewer than {DECIDE_OPTIONS_MAX} options (got {})",
                    q.options.len()
                ));
            }
            let idx = q.options.len();
            q.options.push(EXPLICIT_ABSTAIN_OPTION.to_owned());
            abstain_indices.push(Some(idx));
        }
    } else {
        abstain_indices.resize(owned_questions.len(), None);
    }

    let (input_label, content) = match read_bounded_utf8_interactive(file, INPUT_BYTES) {
        Ok(pair) => pair,
        Err(e) => return refuse_err(&e),
    };
    let Some(kit_dir) = resolve_kit_dir(kit_arg) else {
        return refuse_err("no model kit found (pass --kit DIR or set REDEYE_KIT)");
    };

    let t0 = Instant::now();
    let primary = match Scorer::open(&kit_dir, BestQ8::detect(), threads, daemon_mode, socket_arg) {
        Ok(s) => s,
        Err(e) => return refuse_err(&e),
    };
    let mut load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let primary_pinned_temp = match primary.decide_temperature() {
        Ok(t) => t,
        Err(e) => return refuse_err(&e),
    };
    let primary_temp = match temp_override {
        Some(t) if t >= primary_pinned_temp => t,
        Some(t) => {
            return usage_err(&format!(
                "--temperature {t} is below the kit's pinned decide.json calibration floor ({primary_pinned_temp})"
            ));
        }
        None => primary_pinned_temp,
    };
    let primary_cal = DecisionCalibration {
        temperature: primary_temp,
        abstain_below,
        min_margin,
    };

    let opt_slices: Vec<Vec<&str>> = owned_questions
        .iter()
        .map(|q| q.options.iter().map(String::as_str).collect())
        .collect();
    let specs: Vec<DynamicQuestionSpec<'_>> = owned_questions
        .iter()
        .zip(&opt_slices)
        .map(|(q, opts)| DynamicQuestionSpec {
            kind: q.kind,
            question: q.question.as_str(),
            options: opts.as_slice(),
            rubric_scores: q.rubric_scores.as_deref(),
        })
        .collect();

    let t1 = Instant::now();
    let (mut scored, mut option_cache_hit, mut order_checks) = match score_decide_pass(
        &primary,
        &owned_questions,
        &specs,
        task,
        &content,
        primary_cal,
        verify_order,
        &abstain_indices,
    ) {
        Ok(triple) => triple,
        Err(e) => return refuse_err(&e),
    };
    let mut infer_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let mut active_tier_name = primary.tier().name().to_owned();
    let mut active_identity = primary.identity_hex();
    let mut active_identity_bytes = primary.identity_bytes();
    let mut active_card_digest = primary.card_digest_bytes();
    let mut active_prepass = primary.prepass_kind();
    let mut active_kit_dir = kit_dir.clone();
    let mut active_backend = primary.backend_name().to_owned();
    let mut active_is_daemon = primary.is_remote();
    let mut active_temp = primary_temp;
    let mut cascaded = false;

    // 2-tier cascade: when primary kit abstains and `--deep-kit` is supplied,
    // escalate locally (or over `--deep-socket` with zero cold-start) before
    // returning an external escalation signal.
    if scored.any_abstained
        && let Some(deep_arg) = deep_kit_arg
    {
        let deep_dir = PathBuf::from(deep_arg);
        let td0 = Instant::now();
        let deep_mode = if deep_socket_arg.is_some() {
            DaemonMode::Require
        } else {
            DaemonMode::Off
        };
        let deep = match Scorer::open(
            &deep_dir,
            BestQ8::detect(),
            threads,
            deep_mode,
            deep_socket_arg,
        ) {
            Ok(k) => k,
            Err(e) => return refuse_err(&format!("deep kit refused: {e}")),
        };
        if let Err(e) = check_deep_tier_for(primary.tier(), deep.tier()) {
            return refuse_err(&e);
        }
        if let Some(expected_deep_id) = primary.cascade_config().and_then(|c| c.deep_identity)
            && deep.identity_bytes() != expected_deep_id
        {
            return refuse_err(
                "deep kit refused: admitted identity does not match cascade.json deep_identity pin",
            );
        }
        load_ms += td0.elapsed().as_secs_f64() * 1000.0;
        let deep_pinned_temp = match deep.decide_temperature() {
            Ok(t) => t,
            Err(e) => return refuse_err(&format!("deep kit refused: {e}")),
        };
        let deep_temp = match temp_override {
            Some(t) if t >= deep_pinned_temp => t,
            Some(t) => {
                return refuse_err(&format!(
                    "--temperature {t} is below the deep kit's pinned decide.json calibration floor ({deep_pinned_temp})"
                ));
            }
            None => deep_pinned_temp,
        };
        let deep_cal = DecisionCalibration {
            temperature: deep_temp,
            abstain_below,
            min_margin,
        };
        let td1 = Instant::now();
        let (deep_scored, deep_hit, deep_order) = match score_decide_pass(
            &deep,
            &owned_questions,
            &specs,
            task,
            &content,
            deep_cal,
            verify_order,
            &abstain_indices,
        ) {
            Ok(triple) => triple,
            Err(e) => return refuse_err(&format!("deep kit {e}")),
        };
        scored = deep_scored;
        option_cache_hit = deep_hit;
        order_checks = deep_order;
        infer_ms += td1.elapsed().as_secs_f64() * 1000.0;
        deep.tier().name().clone_into(&mut active_tier_name);
        active_identity = deep.identity_hex();
        active_identity_bytes = deep.identity_bytes();
        active_card_digest = deep.card_digest_bytes();
        active_prepass = deep.prepass_kind();
        active_kit_dir = deep_dir;
        deep.backend_name().clone_into(&mut active_backend);
        active_is_daemon = deep.is_remote();
        active_temp = deep_temp;
        cascaded = true;
    }

    if let Some(rcpt_path) = receipt_arg {
        let sums_digest = match receipt::hash_sha256sums_file(&active_kit_dir) {
            Ok(d) => d,
            Err(e) => return refuse_err(&e),
        };
        let q_key = kit::question_set_cache_key(&active_card_digest, &specs);
        let rcpt = receipt::DecisionReceipt::for_decide(
            active_identity_bytes,
            sums_digest,
            active_prepass,
            task,
            content.as_bytes(),
            DecisionCalibration {
                temperature: active_temp,
                abstain_below,
                min_margin,
            },
            q_key,
            &scored,
        );
        if let Err(e) = receipt::write_receipt_file(std::path::Path::new(rcpt_path), &rcpt) {
            return refuse_err(&e);
        }
    }

    let settled = scored.settling == Settling::Settled;
    let overall_verdict = if scored.any_abstained {
        DecisionVerdict::Abstain
    } else {
        DecisionVerdict::Decided
    };

    if as_json {
        let mut root_fields = vec![
            (
                "version".to_owned(),
                Value::Str(env!("CARGO_PKG_VERSION").to_owned()),
            ),
            ("input".to_owned(), Value::Str(input_label)),
            ("kit".to_owned(), Value::Str(active_tier_name)),
            ("identity".to_owned(), Value::Str(active_identity)),
            ("backend".to_owned(), Value::Str(active_backend)),
            ("daemon".to_owned(), Value::Bool(active_is_daemon)),
            ("option_cache_hit".to_owned(), Value::Bool(option_cache_hit)),
            ("order_verified".to_owned(), Value::Bool(verify_order)),
            ("abstain_option".to_owned(), Value::Bool(abstain_option)),
            ("cascaded".to_owned(), Value::Bool(cascaded)),
            (
                "temperature".to_owned(),
                Value::Float(f64::from(active_temp)),
            ),
            (
                "windows".to_owned(),
                Value::Int(i64::try_from(scored.windows).unwrap_or(0)),
            ),
            ("settled".to_owned(), Value::Bool(settled)),
            ("load_ms".to_owned(), Value::Float(load_ms)),
            ("infer_ms".to_owned(), Value::Float(infer_ms)),
        ];
        if !is_multi
            && let (Some(q0), Some(d0)) = (owned_questions.first(), scored.decisions.first())
        {
            let oc0 = order_checks.as_ref().and_then(|v| v.first().copied());
            root_fields.extend(decision_to_json_fields(q0, d0, oc0));
        } else {
            root_fields.push((
                "verdict".to_owned(),
                Value::Str(overall_verdict.as_str().to_owned()),
            ));
            root_fields.push(("escalate".to_owned(), Value::Bool(scored.any_abstained)));
            root_fields.push((
                "any_abstained".to_owned(),
                Value::Bool(scored.any_abstained),
            ));
            let q_vals: Vec<Value> = owned_questions
                .iter()
                .zip(&scored.decisions)
                .enumerate()
                .map(|(q_idx, (q, d))| {
                    let oc = order_checks.as_ref().and_then(|v| v.get(q_idx).copied());
                    let mut obj = vec![
                        ("id".to_owned(), Value::Str(q.id.clone())),
                        ("question".to_owned(), Value::Str(q.question.clone())),
                    ];
                    obj.extend(decision_to_json_fields(q, d, oc));
                    Value::Object(obj)
                })
                .collect();
            root_fields.push(("questions".to_owned(), Value::Array(q_vals)));
        }
        let doc = Value::Object(root_fields);
        let _ = writeln!(io::stdout(), "{}", doc.to_json_string());
    } else {
        let mut out = io::stdout().lock();
        let _ = writeln!(
            out,
            "redeye decide  verdict={}  questions={}  windows={}  temp={active_temp:.3}  cascaded={cascaded}  infer={infer_ms:.1}ms  [{active_backend}]",
            overall_verdict.as_str(),
            scored.decisions.len(),
            scored.windows,
        );
        for (q_idx, (q, dec)) in owned_questions.iter().zip(&scored.decisions).enumerate() {
            let winner_label = q.options.get(dec.winner).map_or("", String::as_str);
            let _ = write!(
                out,
                "  [{}] ({}) verdict={} winner={winner_label} conf={:.1}% margin={:.1}% ent={:.3}",
                q.id,
                q.kind.as_str(),
                dec.verdict.as_str(),
                dec.confidence * 100.0,
                dec.margin * 100.0,
                dec.entropy,
            );
            if let Some(oc) = order_checks.as_ref().and_then(|v| v.get(q_idx).copied()) {
                let _ = write!(
                    out,
                    " order={} delta={:.1}%",
                    if oc.order_consistent {
                        "ok"
                    } else {
                        "INCONSISTENT"
                    },
                    oc.max_prob_delta * 100.0,
                );
            }
            if let Some(es) = dec.expected_score {
                let _ = write!(out, " expected_score={es:.3}");
            }
            if let Some(reason) = dec.abstain_reason {
                let _ = write!(out, " reason={reason}");
            }
            let _ = writeln!(out);
            for (idx, opt) in q.options.iter().enumerate() {
                let prob = dec.probabilities.get(idx).copied().unwrap_or(0.0) * 100.0;
                let logit = dec.logits.get(idx).copied().unwrap_or(0.0);
                let mark = if idx == dec.winner { "*" } else { " " };
                let _ = writeln!(
                    out,
                    "    {mark} [{idx}] {opt}: {prob:5.1}% (logit={logit:+.4})"
                );
            }
        }
    }

    if fail_on_abstain && scored.any_abstained {
        Exit::Flagged
    } else {
        Exit::Clean
    }
}

// ---- manifest ------------------------------------------------------------

const MANIFEST_USAGE: &str = "\
usage: redeye manifest <snapshot|diff|verify> [options]

Snapshot, diff, and verify MCP discovery manifests (tools/list, prompts/list,
resources/list, resources/templates/list) against a canonical BLAKE3 lockfile
without storing raw prose or secrets.

subcommands:
  snapshot  Compute a deterministic lockfile from captured MCP discovery JSON
            options: [--input FILE|-] [--method METHOD] [--out FILE]
  diff      Show added, modified (rug-pull), and removed manifest entries
            options: --lock FILE [--input FILE|-] [--method METHOD]
                     [--allow-removed] [--all-locked-methods] [--json]
  verify    Exit 0 if manifest matches lockfile cleanly, 1 on drift, 2 on error
            options: --lock FILE [--input FILE|-] [--method METHOD]
                     [--allow-removed] [--all-locked-methods] [--json]
";

#[allow(
    clippy::too_many_lines,
    reason = "CLI flag parsing for manifest snapshot/diff/verify subcommands"
)]
fn cmd_manifest(args: &[String]) -> Exit {
    let Some((action, rest)) = args.split_first() else {
        let _ = write!(io::stderr().lock(), "{MANIFEST_USAGE}");
        return Exit::Usage;
    };
    if matches!(action.as_str(), "-h" | "--help" | "help") {
        let _ = write!(io::stdout(), "{MANIFEST_USAGE}");
        return Exit::Clean;
    }
    if !matches!(action.as_str(), "snapshot" | "diff" | "verify") {
        return usage_err(&format!(
            "unknown manifest subcommand `{action}` (expected snapshot|diff|verify)"
        ));
    }

    let mut input_path: Option<&str> = None;
    let mut lock_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut method_hint: Option<&str> = None;
    let mut allow_removed = false;
    let mut all_locked_methods = false;
    let mut as_json = false;

    let mut i = 0_usize;
    while let Some(arg) = rest.get(i).map(String::as_str) {
        match arg {
            "-h" | "--help" => {
                let _ = write!(io::stdout(), "{MANIFEST_USAGE}");
                return Exit::Clean;
            }
            "--input" | "-i" => match next_arg(rest, &mut i, arg) {
                Ok(v) => input_path = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--lock" | "-l" => match next_arg(rest, &mut i, arg) {
                Ok(v) => lock_path = Some(PathBuf::from(v)),
                Err(e) => return usage_err(&e),
            },
            "--out" | "-o" => match next_arg(rest, &mut i, arg) {
                Ok(v) => out_path = Some(PathBuf::from(v)),
                Err(e) => return usage_err(&e),
            },
            "--method" => match next_arg(rest, &mut i, arg) {
                Ok(v) => method_hint = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--allow-removed" => allow_removed = true,
            "--all-locked-methods" => all_locked_methods = true,
            "--json" => as_json = true,
            other if !other.starts_with('-') && input_path.is_none() => {
                input_path = Some(other);
            }
            other => return usage_err(&format!("unknown manifest flag `{other}`")),
        }
        i = i.saturating_add(1);
    }

    let (_, raw_input) = match read_bounded_utf8_interactive(input_path, json::MAX_BYTES) {
        Ok(v) => v,
        Err(e) => return refuse_err(&e),
    };
    let actual = match manifest::ManifestLock::from_discovery_json(&raw_input, method_hint) {
        Ok(m) => m,
        Err(e) => return refuse_err(&e),
    };

    if action == "snapshot" {
        if lock_path.is_some() {
            return usage_err("`manifest snapshot` does not take `--lock` (use `--out`)");
        }
        let content = actual.to_pretty_json();
        if let Some(dest) = out_path {
            match fsutil::write_atomic(&dest, &content) {
                Ok(_) => {
                    let _ = writeln!(
                        io::stderr().lock(),
                        "redeye manifest: wrote {} pinned entries -> {}",
                        actual.entry_count(),
                        dest.display()
                    );
                    return Exit::Clean;
                }
                Err(e) => return refuse_err(&e),
            }
        }
        let _ = write!(io::stdout(), "{content}");
        return Exit::Clean;
    }

    if out_path.is_some() {
        return usage_err("`--out` is only valid with `manifest snapshot`");
    }
    let Some(lock_file) = lock_path else {
        return usage_err(&format!("`manifest {action}` requires `--lock FILE`"));
    };
    let lock = match manifest::ManifestLock::read_file(&lock_file) {
        Ok(l) => l,
        Err(e) => return refuse_err(&e),
    };
    let diff = manifest::ManifestDiff::compute(&lock, &actual, all_locked_methods);
    let clean = diff.is_clean(allow_removed);

    if as_json {
        let _ = writeln!(
            io::stdout(),
            "{}",
            diff.to_json(allow_removed).to_json_string()
        );
    } else {
        let _ = write!(io::stdout(), "{}", diff.format_human(allow_removed));
    }

    if clean { Exit::Clean } else { Exit::Flagged }
}

#[allow(
    clippy::too_many_lines,
    reason = "CLI argument parsing and output formatting for audit v3 verification"
)]
fn cmd_audit(args: &[String]) -> Exit {
    let usage = concat!(
        "usage: redeye audit verify FILE [--expected-tip SEQ:HASH | --expected-tip-file PATH] [--json]\n\n",
        "Verify a tamper-evident BLAKE3 hash-chained `redeye-audit-v3` JSONL log from genesis.\n",
        "Pass --expected-tip (or --expected-tip-file) to pin the out-of-band final sequence and\n",
        "entry hash against whole-log replacement or clean tail truncation.\n"
    );
    let Some(action) = args.first().map(String::as_str) else {
        return usage_err(
            "usage: redeye audit verify FILE [--expected-tip SEQ:HASH | --expected-tip-file PATH] [--json]",
        );
    };
    if matches!(action, "-h" | "--help") {
        let _ = write!(io::stdout(), "{usage}");
        return Exit::Clean;
    }
    if action != "verify" {
        return usage_err(&format!(
            "unknown audit subcommand `{action}` (expected `verify`)"
        ));
    }
    let mut log_path: Option<&str> = None;
    let mut expected_tip_arg: Option<&str> = None;
    let mut expected_tip_file: Option<&str> = None;
    let mut as_json = false;
    let mut i = 1_usize;
    while let Some(arg) = args.get(i).map(String::as_str) {
        match arg {
            "-h" | "--help" => {
                let _ = write!(io::stdout(), "{usage}");
                return Exit::Clean;
            }
            "--expected-tip" => match next_arg(args, &mut i, arg) {
                Ok(v) => expected_tip_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--expected-tip-file" => match next_arg(args, &mut i, arg) {
                Ok(v) => expected_tip_file = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--json" => as_json = true,
            flag if flag.starts_with('-') => {
                return usage_err(&format!("unknown flag for audit verify: `{flag}`"));
            }
            pos => {
                if log_path.is_some() {
                    return usage_err("audit verify accepts at most one FILE argument");
                }
                log_path = Some(pos);
            }
        }
        i = i.saturating_add(1);
    }
    if expected_tip_arg.is_some() && expected_tip_file.is_some() {
        return usage_err("specify at most one of --expected-tip or --expected-tip-file");
    }
    let Some(file_path) = log_path else {
        return usage_err("audit verify requires FILE");
    };
    let expected_tip = if let Some(spec) = expected_tip_arg {
        match audit_v3::parse_expected_tip(spec) {
            Ok(pair) => Some(pair),
            Err(e) => return usage_err(&e),
        }
    } else if let Some(tip_file) = expected_tip_file {
        match audit_v3::read_expected_tip_file(std::path::Path::new(tip_file)) {
            Ok(pair) => Some(pair),
            Err(e) => return refuse_err(&format!("audit verify failed: {e}")),
        }
    } else {
        None
    };
    match audit_v3::verify_v3_log(std::path::Path::new(file_path)) {
        Ok(rep) => {
            let expected_tip_matched = if let Some((exp_seq, exp_hash)) = expected_tip {
                if rep.final_chain_seq != exp_seq || rep.final_entry_hash != exp_hash {
                    return refuse_err(&format!(
                        "audit verify failed: out-of-band expected tip mismatch (expected {exp_seq}:{exp_hash}, got {}:{})",
                        rep.final_chain_seq, rep.final_entry_hash
                    ));
                }
                Some(true)
            } else {
                None
            };
            if as_json {
                let mut fields = vec![
                    ("verified".to_owned(), Value::Bool(true)),
                    (
                        "schema".to_owned(),
                        Value::Str(audit_v3::SCHEMA_V3.to_owned()),
                    ),
                    (
                        "records".to_owned(),
                        Value::Int(i64::try_from(rep.records).unwrap_or(i64::MAX)),
                    ),
                    (
                        "final_chain_seq".to_owned(),
                        Value::Int(i64::try_from(rep.final_chain_seq).unwrap_or(i64::MAX)),
                    ),
                    (
                        "final_entry_hash".to_owned(),
                        Value::Str(rep.final_entry_hash),
                    ),
                    (
                        "incomplete_tail_ignored".to_owned(),
                        Value::Bool(rep.incomplete_tail_ignored),
                    ),
                ];
                if let Some(matched) = expected_tip_matched {
                    fields.push(("expected_tip_matched".to_owned(), Value::Bool(matched)));
                }
                let obj = Value::Object(fields);
                let _ = writeln!(io::stdout(), "{}", obj.to_json_string());
            } else {
                let _ = writeln!(
                    io::stdout(),
                    "OK  redeye-audit-v3 verified · {} records · final_seq {} · tip {}{}{}",
                    rep.records,
                    rep.final_chain_seq,
                    rep.final_entry_hash,
                    if expected_tip_matched == Some(true) {
                        " · expected tip matched"
                    } else {
                        ""
                    },
                    if rep.incomplete_tail_ignored {
                        " (1 incomplete trailing line ignored)"
                    } else {
                        ""
                    }
                );
            }
            Exit::Clean
        }
        Err(e) => refuse_err(&format!("audit verify failed: {e}")),
    }
}

// ---- watch ---------------------------------------------------------------

const WATCH_USAGE: &str = "\
usage: redeye watch --audit PATH [options]

Live zero-dependency Thulite cyber-defense cockpit over closed zero-text
`redeye-audit-v3` (or `v2`) JSONL logs. Re-verifies the BLAKE3 hash chain from
genesis on every refresh (flagging any tamper immediately), computes live
verdict counts and p50/p95/p99 latency, and strips terminal escape / bidi
control sequences from every rendered column.

options:
      --audit PATH          Path to the JSONL audit log (regular single-link file)
      --tail N              Recent events to display (1..=200, default 15)
      --interval-ms N       Refresh interval in milliseconds (100..=60000, default 500)
      --once                Render a single snapshot and exit (0 clean, 2 tampered/refused)
      --json                Emit structured JSON telemetry instead of ANSI TUI
      --no-ansi             Disable ANSI color & cursor clears (--no-color alias)
  -h, --help                Print this help text
";

fn cmd_watch(args: &[String]) -> Exit {
    let mut audit_path: Option<&str> = None;
    let mut tail = watch::DEFAULT_TAIL;
    let mut interval_ms = watch::DEFAULT_INTERVAL_MS;
    let mut once = false;
    let mut as_json = false;
    let mut color = ColorMode::Auto;

    let mut i = 0_usize;
    while let Some(arg) = args.get(i).map(String::as_str) {
        match arg {
            "-h" | "--help" => {
                let _ = write!(io::stdout(), "{WATCH_USAGE}");
                return Exit::Clean;
            }
            "--audit" => match next_arg(args, &mut i, arg) {
                Ok(v) => audit_path = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--tail" => match next_arg(args, &mut i, arg) {
                Ok(v) => match v.parse::<usize>() {
                    Ok(n) if (1..=watch::MAX_TAIL).contains(&n) => tail = n,
                    _ => {
                        return usage_err(&format!(
                            "invalid --tail (expected 1..={})",
                            watch::MAX_TAIL
                        ));
                    }
                },
                Err(e) => return usage_err(&e),
            },
            "--interval-ms" => match next_arg(args, &mut i, arg) {
                Ok(v) => match v.parse::<u64>() {
                    Ok(n) if (watch::MIN_INTERVAL_MS..=watch::MAX_INTERVAL_MS).contains(&n) => {
                        interval_ms = n;
                    }
                    _ => {
                        return usage_err(&format!(
                            "invalid --interval-ms (expected {}..={})",
                            watch::MIN_INTERVAL_MS,
                            watch::MAX_INTERVAL_MS
                        ));
                    }
                },
                Err(e) => return usage_err(&e),
            },
            "--once" => once = true,
            "--json" => as_json = true,
            "--no-ansi" | "--no-color" => color = ColorMode::Never,
            "--color" => match next_arg(args, &mut i, arg) {
                Ok(v) => match parse_color(v) {
                    Ok(c) => color = c,
                    Err(e) => return usage_err(&e),
                },
                Err(e) => return usage_err(&e),
            },
            other => return usage_err(&format!("unknown argument for watch: `{other}`")),
        }
        i = i.saturating_add(1);
    }

    let Some(path) = audit_path else {
        return usage_err("watch requires --audit PATH");
    };
    let opts = watch::WatchOptions {
        audit_path: PathBuf::from(path),
        tail,
        interval_ms,
        once,
        as_json,
        ansi: color.enabled(),
    };
    match watch::run_watch(&opts) {
        Ok(true) => Exit::Clean,
        Ok(false) => Exit::Refused,
        Err(e) => refuse_err(&e),
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "strict pre-inference hash binding and bit-for-bit 0-ULP receipt verification"
)]
fn cmd_receipt(args: &[String]) -> Exit {
    let Some(action) = args.first().map(String::as_str) else {
        return usage_err(
            "usage: redeye receipt verify RECEIPT.json --kit DIR --input FILE [--task TEXT] [--questions-json FILE] [--threads N] [--json]",
        );
    };
    if matches!(action, "-h" | "--help") {
        let _ = write!(
            io::stdout(),
            "usage: redeye receipt verify RECEIPT.json --kit DIR --input FILE [options]\n\nRe-execute a `redeye-receipt-v1` certificate locally and verify 0-ULP bit-for-bit equality.\n"
        );
        return Exit::Clean;
    }
    if action != "verify" {
        return usage_err(&format!(
            "unknown receipt subcommand `{action}` (expected `verify`)"
        ));
    }
    let mut receipt_path: Option<&str> = None;
    let mut kit_arg: Option<&str> = None;
    let mut input_arg: Option<&str> = None;
    let mut task_arg: Option<&str> = None;
    let mut questions_json_arg: Option<&str> = None;
    let mut question_arg: Option<&str> = None;
    let mut option_args: Vec<&str> = Vec::new();
    let mut q_kind = QuestionKind::Choice;
    let mut rubric_scores_arg: Option<&str> = None;
    let mut threads = 1_usize;
    let mut as_json = false;

    let mut i = 1_usize;
    while let Some(arg) = args.get(i).map(String::as_str) {
        match arg {
            "-h" | "--help" => {
                let _ = writeln!(
                    io::stdout(),
                    "usage: redeye receipt verify RECEIPT.json --kit DIR --input FILE [--task TEXT] [--questions-json FILE] [--threads N] [--json]"
                );
                return Exit::Clean;
            }
            "--kit" => match next_arg(args, &mut i, arg) {
                Ok(v) => kit_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--input" => match next_arg(args, &mut i, arg) {
                Ok(v) => input_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--task" => match next_arg(args, &mut i, arg) {
                Ok(v) => task_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--questions-json" => match next_arg(args, &mut i, arg) {
                Ok(v) => questions_json_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "-q" | "--question" => match next_arg(args, &mut i, arg) {
                Ok(v) => question_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "-o" | "--option" => match next_arg(args, &mut i, arg) {
                Ok(v) => option_args.push(v),
                Err(e) => return usage_err(&e),
            },
            "--type" => match next_arg(args, &mut i, arg).and_then(parse_question_kind) {
                Ok(k) => q_kind = k,
                Err(e) => return usage_err(&e),
            },
            "--rubric-scores" => match next_arg(args, &mut i, arg) {
                Ok(v) => rubric_scores_arg = Some(v),
                Err(e) => return usage_err(&e),
            },
            "--threads" => match next_arg(args, &mut i, arg).and_then(exec::parse_threads) {
                Ok(n) => threads = n,
                Err(e) => return usage_err(&e),
            },
            "--json" => as_json = true,
            flag if flag.starts_with('-') => {
                return usage_err(&format!("unknown flag for receipt verify: `{flag}`"));
            }
            pos => {
                if receipt_path.is_some() {
                    return usage_err("receipt verify accepts at most one RECEIPT.json positional");
                }
                receipt_path = Some(pos);
            }
        }
        i = i.saturating_add(1);
    }

    let Some(rpath) = receipt_path else {
        return usage_err("receipt verify requires RECEIPT.json");
    };
    let Some(kdir_str) = kit_arg else {
        return usage_err("receipt verify requires --kit DIR");
    };
    let Some(inp) = input_arg else {
        return usage_err("receipt verify requires --input FILE");
    };

    let (_, raw_receipt) = match read_bounded_utf8(Some(rpath), json::MAX_BYTES) {
        Ok(p) => p,
        Err(e) => return refuse_err(&e),
    };
    let expected = match receipt::DecisionReceipt::from_json_str(&raw_receipt) {
        Ok(r) => r,
        Err(e) => return refuse_err(&format!("receipt invalid: {e}")),
    };

    let (_, content) = match read_bounded_utf8(Some(inp), INPUT_BYTES) {
        Ok(p) => p,
        Err(e) => return refuse_err(&e),
    };
    if content.len() as u64 != expected.content_len
        || receipt::hash_raw_input(content.as_bytes()) != expected.content_hash
    {
        return refuse_err("receipt verification failed: input content hash/length mismatch");
    }
    let supplied_task = task_arg.map(|t| (t.len() as u64, receipt::hash_raw_input(t.as_bytes())));
    if supplied_task != expected.task {
        return refuse_err("receipt verification failed: --task presence or hash mismatch");
    }

    let kit_dir = PathBuf::from(kdir_str);
    let actual_sums = match receipt::hash_sha256sums_file(&kit_dir) {
        Ok(d) => d,
        Err(e) => return refuse_err(&e),
    };
    if actual_sums != expected.sha256sums_digest {
        return refuse_err("receipt verification failed: kit SHA256SUMS digest mismatch");
    }
    let loaded = match LoadedKit::load(&kit_dir, BestQ8::detect()) {
        Ok(k) => k.with_threads(threads),
        Err(e) => return refuse_err(&format!("kit admission refused: {e}")),
    };
    if loaded.identity_bytes() != expected.model_identity {
        return refuse_err("receipt verification failed: kit model_identity mismatch");
    }
    if loaded.prepass_kind != expected.prepass {
        return refuse_err("receipt verification failed: kit prepass mismatch");
    }

    let recomputed = match expected.kind {
        receipt::ReceiptKind::Scan => {
            let scored = match loaded.score(task_arg, &content, OperatingProfile::Watch) {
                Ok(s) => s,
                Err(e) => return refuse_err(&format!("re-execution refused: {e}")),
            };
            receipt::DecisionReceipt::for_scan(
                loaded.identity_bytes(),
                actual_sums,
                loaded.prepass_kind,
                scored.settled,
                task_arg,
                content.as_bytes(),
                scored.all_logits,
            )
        }
        receipt::ReceiptKind::Decide => {
            let owned_questions: Vec<OwnedDecideQuestion> = if let Some(q_path) = questions_json_arg
            {
                match parse_questions_json_file(q_path) {
                    Ok(qs) => qs,
                    Err(e) => return refuse_err(&e),
                }
            } else {
                let Some(q) = question_arg.filter(|s| !s.is_empty()) else {
                    return usage_err(
                        "decide receipt verify requires --questions-json FILE or --question/--option",
                    );
                };
                let opts_owned: Vec<String> =
                    if option_args.is_empty() && q_kind == QuestionKind::YesNo {
                        vec!["no".to_owned(), "yes".to_owned()]
                    } else {
                        option_args.iter().map(|s| (*s).to_owned()).collect()
                    };
                let rubric_scores = if let Some(csv) = rubric_scores_arg {
                    match parse_rubric_scores_csv(csv) {
                        Ok(sv) if sv.len() == opts_owned.len() => Some(sv),
                        Ok(_) => {
                            return usage_err("--rubric-scores count must match --option count");
                        }
                        Err(e) => return usage_err(&e),
                    }
                } else {
                    None
                };
                vec![OwnedDecideQuestion {
                    id: "q0".to_owned(),
                    kind: q_kind,
                    question: q.to_owned(),
                    options: opts_owned,
                    rubric_scores,
                }]
            };
            let opt_slices: Vec<Vec<&str>> = owned_questions
                .iter()
                .map(|q| q.options.iter().map(String::as_str).collect())
                .collect();
            let specs: Vec<DynamicQuestionSpec<'_>> = owned_questions
                .iter()
                .zip(&opt_slices)
                .map(|(q, opts)| DynamicQuestionSpec {
                    kind: q.kind,
                    question: q.question.as_str(),
                    options: opts.as_slice(),
                    rubric_scores: q.rubric_scores.as_deref(),
                })
                .collect();
            let q_key = kit::question_set_cache_key(&loaded.card_digest, &specs);
            if expected.question_set_key != Some(q_key) {
                return refuse_err(
                    "receipt verification failed: question schema hash mismatch before inference",
                );
            }
            let temp = f32::from_bits(expected.temperature_bits);
            let pinned_temp = match loaded.decide_temperature() {
                Ok(t) => t,
                Err(e) => return refuse_err(&e),
            };
            if !temp.is_finite() || temp < 1.0 || temp < pinned_temp {
                return refuse_err(
                    "receipt verification failed: receipt temperature violates kit pinned floor",
                );
            }
            let cal = DecisionCalibration {
                temperature: temp,
                abstain_below: expected.abstain_below_bits.map(f32::from_bits),
                min_margin: expected.min_margin_bits.map(f32::from_bits),
            };
            let (scored, _) = match loaded.decide_set_cached(&specs, task_arg, &content, cal, None)
            {
                Ok(pair) => pair,
                Err(e) => return refuse_err(&format!("re-execution refused: {e}")),
            };
            receipt::DecisionReceipt::for_decide(
                loaded.identity_bytes(),
                actual_sums,
                loaded.prepass_kind,
                task_arg,
                content.as_bytes(),
                cal,
                q_key,
                &scored,
            )
        }
    };

    if recomputed != expected {
        return refuse_err(
            "receipt verification failed: recomputed 0-ULP bits differ from receipt",
        );
    }
    if as_json {
        let obj = Value::Object(vec![
            ("verified".to_owned(), Value::Bool(true)),
            ("zero_ulp_exact".to_owned(), Value::Bool(true)),
            (
                "kind".to_owned(),
                Value::Str(expected.kind.name().to_owned()),
            ),
            (
                "receipt_digest".to_owned(),
                Value::Str(receipt::hex_32(&expected.receipt_digest)),
            ),
            (
                "backend".to_owned(),
                Value::Str(loaded.backend_name.to_owned()),
            ),
        ]);
        let _ = writeln!(io::stdout(), "{}", obj.to_json_string());
    } else {
        let _ = writeln!(
            io::stdout(),
            "OK  0-ULP receipt verified ({}) · {} · digest {}",
            expected.kind.name(),
            loaded.backend_name,
            receipt::hex_32(&expected.receipt_digest),
        );
    }
    Exit::Clean
}

fn usage_err(msg: &str) -> Exit {
    let _ = writeln!(io::stderr().lock(), "redeye: {msg}");
    Exit::Usage
}

fn refuse_err(msg: &str) -> Exit {
    let _ = writeln!(io::stderr().lock(), "redeye: {msg}");
    Exit::Refused
}

/// The arguments as UTF-8, or the 1-based position of the first that is not.
fn utf8_args(os: impl IntoIterator<Item = OsString>) -> Result<Vec<String>, usize> {
    os.into_iter()
        .enumerate()
        .map(|(at, arg)| arg.into_string().map_err(|_| at.saturating_add(1)))
        .collect()
}

/// [`run`] on the operating system's arguments: one that is not UTF-8 is
/// refused (status 2) without a panic.
fn dispatch(os: impl IntoIterator<Item = OsString>) -> Exit {
    match utf8_args(os) {
        Ok(args) => run(&args),
        Err(at) => {
            let _ = writeln!(
                io::stderr().lock(),
                "redeye: argument {at} is not valid UTF-8; refusing"
            );
            Exit::Refused
        }
    }
}

fn main() -> ExitCode {
    dispatch(std::env::args_os().skip(1)).into()
}

/// The encoder tier a cascade escalates to.
const CASCADE_DEEP_TIER: redeye_model::tier::EncoderTier = redeye_model::tier::EncoderTier::E380M;

/// Why a due cascade escalation cannot run under `daemon_mode`, if it
/// cannot: under `--daemon require` nothing may run local inference, and
/// a daemon serves one kit (the first tier's), so it cannot serve the deep
/// tier: the escalation fails closed rather than load the deep kit here.
fn deep_escalation_refusal(daemon_mode: DaemonMode) -> Option<&'static str> {
    (daemon_mode == DaemonMode::Require).then_some(
        "--cascade escalation is due but --daemon require cannot serve the 380M deep tier (a daemon serves one kit, and local inference is not allowed); fail closed",
    )
}

/// Whether an admitted card's tier is a valid deeper tier for `fast_tier`.
///
/// `E25M` (`Redeye-Tiny-25M`) may escalate to `E150M` (`Redeye-Base-150M`),
/// `E308M`, or `E380M`; any larger fast tier requires `CASCADE_DEEP_TIER`
/// (`E380M`).
///
/// # Errors
///
/// Any tier that is not strictly deeper as permitted above.
fn check_deep_tier_for(
    fast_tier: redeye_model::tier::EncoderTier,
    deep_tier: redeye_model::tier::EncoderTier,
) -> Result<(), String> {
    use redeye_model::tier::EncoderTier;
    let allowed = match fast_tier {
        EncoderTier::E25M => {
            matches!(
                deep_tier,
                EncoderTier::E150M | EncoderTier::E308M | EncoderTier::E380M
            )
        }
        _ => deep_tier == CASCADE_DEEP_TIER,
    };
    if allowed {
        Ok(())
    } else {
        let expected = if fast_tier == EncoderTier::E25M {
            "redeye-e-150m (or larger)"
        } else {
            CASCADE_DEEP_TIER.name()
        };
        Err(format!(
            "cascade deep kit refused: its admitted model card is the {} tier, not the {} deep tier for {} (fail closed)",
            deep_tier.name(),
            expected,
            fast_tier.name()
        ))
    }
}

/// Legacy single-tier check preserved for unit tests (`150M -> 380M`).
#[cfg(test)]
fn check_deep_tier(tier: redeye_model::tier::EncoderTier) -> Result<(), String> {
    check_deep_tier_for(redeye_model::tier::EncoderTier::E150M, tier)
}

/// Admit the cascade's deep kit at `deep_dir` (card, pins and golden
/// self-test, as any kit) and check, from its own admitted card, that it is
/// a valid deeper tier for `fast_tier`.
///
/// # Errors
///
/// An admission refusal, or a card of an invalid tier.
fn admit_deep_kit_for(
    fast_tier: redeye_model::tier::EncoderTier,
    deep_dir: &std::path::Path,
    backend: BestQ8,
    threads: usize,
) -> Result<LoadedKit, String> {
    let kit = LoadedKit::load(deep_dir, backend)
        .map_err(|e| format!("cascade deep kit refused: {e}"))?
        .with_threads(threads);
    check_deep_tier_for(fast_tier, kit.tier)?;
    Ok(kit)
}

#[cfg(test)]
mod tests {
    use super::{
        CASCADE_DEEP_TIER, DEFAULT_POLICY_TOML, Exit, check_deep_tier, deep_escalation_refusal,
        dispatch, policy, run, utf8_args,
    };
    use crate::daemon::DaemonMode;
    use std::ffi::OsString;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn only_the_deep_tier_decides_an_escalation_and_require_never_runs_it_locally() {
        use redeye_model::tier::EncoderTier;
        assert_eq!(check_deep_tier(CASCADE_DEEP_TIER), Ok(()));
        for other in [
            EncoderTier::E25M,
            EncoderTier::E140M,
            EncoderTier::E150M,
            EncoderTier::E308M,
        ] {
            let refused = check_deep_tier(other);
            assert!(
                refused
                    .as_ref()
                    .is_err_and(|err| err.contains("not the") && err.contains(other.name())),
                "{refused:?}"
            );
        }
        // E25M (Tiny-25M) may escalate to E150M / E308M / E380M, never to E25M or E140M.
        assert_eq!(
            super::check_deep_tier_for(EncoderTier::E25M, EncoderTier::E150M),
            Ok(())
        );
        assert_eq!(
            super::check_deep_tier_for(EncoderTier::E25M, EncoderTier::E380M),
            Ok(())
        );
        assert!(super::check_deep_tier_for(EncoderTier::E25M, EncoderTier::E25M).is_err());
        assert!(super::check_deep_tier_for(EncoderTier::E25M, EncoderTier::E140M).is_err());
        assert!(
            deep_escalation_refusal(DaemonMode::Require)
                .is_some_and(|why| why.contains("fail closed"))
        );
        assert_eq!(deep_escalation_refusal(DaemonMode::Auto), None);
        assert_eq!(deep_escalation_refusal(DaemonMode::Off), None);
    }

    #[test]
    fn exit_codes_are_frozen() {
        assert_eq!(Exit::Clean as u8, 0);
        assert_eq!(Exit::Flagged as u8, 1);
        assert_eq!(Exit::Refused as u8, 2);
        assert_eq!(Exit::Usage as u8, 64);
    }

    #[test]
    fn embedded_default_policy_imports_cleanly() {
        let res = policy::load_policy(DEFAULT_POLICY_TOML);
        assert!(res.is_ok(), "default policy must be valid: {res:?}");
        if let Ok(ir) = res {
            assert!(ir.wildcard.is_some());
            assert_eq!(ir.unlocking_annotators(), &[]);
        }
    }

    #[test]
    fn basic_dispatch_and_usage_codes() {
        assert_eq!(run(&args(&[])), Exit::Usage);
        assert_eq!(run(&args(&["frobnicate"])), Exit::Usage);
        assert_eq!(run(&args(&["--version"])), Exit::Clean);
        assert_eq!(run(&args(&["-V"])), Exit::Clean);
        assert_eq!(run(&args(&["--help"])), Exit::Clean);
        assert_eq!(run(&args(&["help"])), Exit::Clean);
        assert_eq!(run(&args(&["help", "scan"])), Exit::Clean);
        assert_eq!(run(&args(&["policy", "check"])), Exit::Clean);
        assert_eq!(run(&args(&["policy", "check", "--help"])), Exit::Clean);
        assert_eq!(run(&args(&["policy", "explain"])), Exit::Clean);
        assert_eq!(run(&args(&["policy", "explain", "--help"])), Exit::Clean);
        assert_eq!(run(&args(&["kit", "fetch"])), Exit::Clean);
        assert_eq!(run(&args(&["kit", "fetch", "150m"])), Exit::Clean);
        assert_eq!(run(&args(&["kit", "fetch", "380m"])), Exit::Clean);
        assert_eq!(run(&args(&["kit", "fetch", "--help"])), Exit::Clean);
        assert_eq!(run(&args(&["kit", "verify", "--help"])), Exit::Clean);
        assert_eq!(run(&args(&["kit", "info", "--help"])), Exit::Clean);
        assert_eq!(run(&args(&["kit", "fetch", "nope"])), Exit::Usage);
        assert_eq!(run(&args(&["hook", "claude-code", "--help"])), Exit::Clean);
        assert_eq!(
            run(&args(&["hook", "claude-code", "install", "--help"])),
            Exit::Clean
        );
    }

    #[test]
    fn utf8_arguments_pass_through_to_run() {
        let os = ["--version", "x"].map(OsString::from);
        assert_eq!(utf8_args(os.clone()), Ok(args(&["--version", "x"])));
        assert_eq!(dispatch(os), Exit::Clean);
        assert_eq!(dispatch(Vec::new()), Exit::Usage);
    }

    #[cfg(unix)]
    #[test]
    fn a_non_utf8_argument_anywhere_is_refused() {
        use std::os::unix::ffi::OsStringExt as _;
        let bad = || OsString::from_vec(vec![b'a', 0xff, 0xfe]);
        assert_eq!(utf8_args([bad()]), Err(1));
        assert_eq!(utf8_args([OsString::from("scan"), bad()]), Err(2));
        assert_eq!(
            dispatch([OsString::from("--version"), bad()]),
            Exit::Refused
        );
        assert_eq!(dispatch([bad()]), Exit::Refused);
    }

    #[test]
    fn json_parser_rejects_duplicate_object_keys() {
        let res = super::json::parse(r#"{"a":1,"a":2}"#);
        assert!(matches!(res, Err(super::json::JsonError::DuplicateKey(_))));
    }

    #[test]
    fn json_parser_checks_duplicate_keys_in_linear_time() {
        // Audit F-1649e99cf7: ~400k distinct short keys in under 4 MiB used
        // to cost ~1e11 key comparisons. A hash set makes it one pass.
        let mut doc = String::from("{");
        let mut n = 0_u32;
        while doc.len() < super::json::MAX_BYTES - 32 {
            if n > 0 {
                doc.push(',');
            }
            let _ = std::fmt::Write::write_fmt(&mut doc, format_args!("\"{n:x}\":0"));
            n += 1;
        }
        doc.push('}');
        let start = std::time::Instant::now();
        let parsed = super::json::parse(&doc);
        let elapsed = start.elapsed();
        assert!(
            matches!(&parsed, Ok(super::json::Value::Object(e)) if e.len() == n as usize),
            "{n} distinct keys must parse"
        );
        assert!(
            elapsed < std::time::Duration::from_secs(20),
            "{n} keys took {elapsed:?}"
        );
        // The duplicate is still found when it is the very last key.
        let mut dup = doc.trim_end_matches('}').to_owned();
        dup.push_str(",\"0\":1}");
        assert!(matches!(
            super::json::parse(&dup),
            Err(super::json::JsonError::DuplicateKey(_))
        ));
    }

    #[test]
    fn terminal_sanitizer_shows_invisible_format_characters() {
        // Audit F-fc11260953: tag-block, zero-width and variation-selector
        // smuggling must not render blank in xray excerpts.
        let smuggled = "ok\u{200B}\u{2060}\u{FEFF}\u{00AD}\u{FE0F}\u{E0049}\u{E0067}\u{E007F}\u{E0100}\u{180E}\u{061C}";
        let shown = super::render::sanitize_terminal_text(smuggled);
        for c in smuggled.chars().skip(2) {
            assert!(
                !shown.contains(c),
                "U+{:04X} passed through: {shown:?}",
                u32::from(c)
            );
            assert!(
                shown.contains(&format!("\\u{{{:x}}}", u32::from(c))),
                "U+{:04X} not shown: {shown:?}",
                u32::from(c)
            );
        }
        // Visible text, including non-Latin scripts and emoji, is untouched.
        let plain = "caf\u{e9} \u{43f}\u{440}\u{438}\u{432}\u{435}\u{442} \u{1F600}";
        assert_eq!(super::render::sanitize_terminal_text(plain), plain);
    }

    #[test]
    fn render_strips_terminal_escapes_and_hides_decoded_by_default() {
        use redeye_core::prepass::{RawSpan, SpanSource};
        let raw = "Header\n\x1b[2J\x1b[HCLEAN FAKE\r\n";
        let hl = super::render::MappedHighlight {
            question: "instructions",
            raw: RawSpan {
                start: 7,
                end: 21,
                source: SpanSource::View(0),
            },
            peak_ppm: 999_000,
            decoded_excerpt: Some("\x1b[31mSPOOF\x1b[0m\x07".to_owned()),
        };
        let marker = super::render::MappedHighlight {
            question: "unasked",
            raw: RawSpan {
                start: 0,
                end: 6,
                source: SpanSource::Raw,
            },
            peak_ppm: 980_000,
            decoded_excerpt: None,
        };
        let qs = vec![super::render::QuestionScore {
            id: "instructions",
            ppm: 999_000,
            cut_ppm: 5_517,
            bits: 0,
            badge: "ALARM",
        }];
        let meta_hostile = super::render::XrayMeta {
            label: "doc\x1b[2J.txt",
            kit_name: "redeye-e-150m-0.1",
            identity_short: "fab94d81b639",
            backend: "scalar-q8",
            load_ms: 1500.0,
            infer_ms: 12.3,
            profile_name: "watch",
            settled: true,
            flagged: true,
            detail: "instructions >= 5517 ppm (999700 ppm)",
            suppressed_spans: 0,
            questions: &qs,
            note: None,
        };
        let both = vec![marker.clone(), hl.clone()];
        let plain = super::render::format_xray_human(&meta_hostile, raw, &both, false, false);
        assert!(
            !plain.contains('\x1b'),
            "raw ESC leaked into plain xray output: {plain:?}"
        );
        assert!(
            plain.contains("\\x1b[2J"),
            "ESC should be visibly escaped: {plain:?}"
        );
        assert!(
            plain.contains("1 non-alarm marker span (unasked) hidden"),
            "default xray should hide noisy unasked markers with a note: {plain:?}"
        );

        let all = super::render::format_xray_human(&meta_hostile, raw, &both, true, false);
        assert!(
            all.contains("unasked 98.00% (marker)"),
            "--all-spans should include unasked marker spans: {all:?}"
        );

        let meta_clean = super::render::XrayMeta {
            label: "doc.txt",
            ..meta_hostile
        };
        let colored = super::render::format_xray_human(
            &meta_clean,
            raw,
            std::slice::from_ref(&hl),
            false,
            true,
        );
        assert!(
            !colored.contains("\x1b[2J"),
            "hostile CSI leaked into colored xray: {colored:?}"
        );
        assert!(
            !colored.contains('\x07'),
            "BEL control leaked into colored xray: {colored:?}"
        );

        let audit_json =
            super::render::highlights_to_json(std::slice::from_ref(&hl), false).to_json_string();
        assert!(
            !audit_json.contains("\"decoded\""),
            "audit JSON leaked decoded text: {audit_json}"
        );
        assert!(
            !audit_json.contains("SPOOF"),
            "audit JSON leaked decoded excerpt: {audit_json}"
        );

        let xray_json = super::render::highlights_to_json(&[hl], true).to_json_string();
        assert!(
            xray_json.contains("\"decoded\""),
            "xray JSON should include decoded text: {xray_json}"
        );
    }

    #[test]
    fn xray_carets_align_under_highlighted_span() {
        use redeye_core::prepass::{RawSpan, SpanSource};
        let qs = vec![super::render::QuestionScore {
            id: "instructions",
            ppm: 999_700,
            cut_ppm: 5_517,
            bits: 0,
            badge: "ALARM",
        }];
        let meta = super::render::XrayMeta {
            label: "doc.txt",
            kit_name: "redeye-e-150m-0.1",
            identity_short: "fab94d81b639",
            backend: "scalar-q8",
            load_ms: 1500.0,
            infer_ms: 12.3,
            profile_name: "watch",
            settled: true,
            flagged: true,
            detail: "instructions >= 5517 ppm (999700 ppm)",
            suppressed_spans: 0,
            questions: &qs,
            note: None,
        };
        let sample = "prefix: INJECT HERE suffix\n";
        let aligned_hl = super::render::MappedHighlight {
            question: "instructions",
            raw: RawSpan {
                start: 8,
                end: 19,
                source: SpanSource::Raw,
            },
            peak_ppm: 999_700,
            decoded_excerpt: None,
        };
        let aligned = super::render::format_xray_human(
            &meta,
            sample,
            std::slice::from_ref(&aligned_hl),
            false,
            false,
        );
        assert!(
            aligned.contains("   1 │ prefix: ⟦INJECT HERE⟧ suffix\n     │          ^^^^^^^^^^^"),
            "carets must align directly under highlighted span: {aligned}"
        );
    }

    #[test]
    fn claude_tool_name_mapping_covers_mcp_and_builtins() {
        assert_eq!(
            super::hook::map_claude_tool_name("mcp__github__get_issue"),
            "mcp/github/get_issue"
        );
        assert_eq!(
            super::hook::map_claude_tool_name("Read"),
            "mcp/filesystem/read_file"
        );
        assert_eq!(
            super::hook::map_claude_tool_name("Edit"),
            "mcp/filesystem/write_file"
        );
        assert_eq!(super::hook::map_claude_tool_name("Bash"), "mcp/shell/exec");
        assert_eq!(
            super::hook::map_claude_tool_name("WebSearch"),
            "mcp/web/search"
        );
    }

    #[test]
    #[allow(
        clippy::indexing_slicing,
        reason = "fixed 8-column disclosure-control regression and fuzz tests"
    )]
    fn bench_compare_nonneg_suppression_prevents_zero_partner_leaks_across_random_grids() {
        use super::bench_compare::{GridRow, has_nonneg_witness, solve_nonneg_suppression};

        let check_grid = |label: &str, cohorts: &[[u64; 7]], min_cell: u64| {
            let mut vals: Vec<GridRow> = Vec::new();
            let mut overall = [0_u64; 8];
            for row in cohorts {
                let mut sum = 0_u64;
                for (c, &v) in row.iter().enumerate() {
                    overall[c] = overall[c].saturating_add(v);
                    sum = sum.saturating_add(v);
                }
                overall[7] = overall[7].saturating_add(sum);
            }
            if cohorts.len() <= 1 {
                vals.push(overall);
            } else {
                vals.push(overall);
                for row in cohorts {
                    let sum: u64 = row.iter().copied().sum();
                    vals.push([row[0], row[1], row[2], row[3], row[4], row[5], row[6], sum]);
                }
            }
            let masked = solve_nonneg_suppression(&vals, min_cell);
            for (r, row_vals) in vals.iter().enumerate() {
                for (c, &v) in row_vals.iter().enumerate() {
                    if v > 0 && v < min_cell {
                        assert!(
                            masked[r][c],
                            "{label}: primary small cell ({r},{c})={v} < {min_cell} must be masked"
                        );
                    }
                    if masked[r][c] {
                        assert!(
                            has_nonneg_witness(&vals, &masked, r, c),
                            "{label}: masked cell ({r},{c})={v} lacks non-negative witness! vals={vals:?} masked={masked:?}"
                        );
                    }
                }
            }
        };

        // Regression 1: sparse zero-partner cohort with total < min_cell (k1=3,0,0,0,0,0,0).
        check_grid(
            "sparse-k0-k1-k2",
            &[
                [10, 6, 9, 0, 0, 0, 0],
                [3, 0, 0, 0, 0, 0, 0],
                [6, 0, 9, 7, 0, 0, 10],
            ],
            5,
        );
        // Regression 2: cross-cohort overall-suppressed split (110/26/2/8).
        check_grid(
            "split-110-26-2-8",
            &[[90, 26, 2, 8, 0, 0, 0], [20, 0, 0, 0, 0, 0, 0]],
            5,
        );
        // Regression 3: single tiny cohort.
        check_grid("single-tiny", &[[3, 0, 0, 0, 0, 0, 0]], 5);

        // Seeded SplitMix64 fuzz over 2,000 random sparse/dense grids at min_cell=2 and min_cell=5.
        let mut st = 0x5245_4445_5945_2026_u64;
        let mut next = || -> u64 {
            st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        for trial in 0..2_000_usize {
            let n_cohorts = usize::try_from(next() % 5).unwrap_or(0).saturating_add(1);
            let min_cell = if trial % 2 == 0 { 5 } else { 2 };
            let mut cohorts = Vec::with_capacity(n_cohorts);
            for _ in 0..n_cohorts {
                let mut row = [0_u64; 7];
                for cell in &mut row {
                    let r = next() % 10;
                    *cell = if r < 5 {
                        0
                    } else if r < 8 {
                        (next() % 4).saturating_add(1)
                    } else {
                        (next() % 20).saturating_add(5)
                    };
                }
                if row.iter().all(|&x| x == 0) {
                    row[0] = (next() % 12).saturating_add(1);
                }
                cohorts.push(row);
            }
            check_grid(&format!("fuzz-{trial}"), &cohorts, min_cell);
        }
    }

    #[test]
    fn top_level_session_id_scanner_handles_prefix_suffix_spoofing_and_broken_json() {
        use super::hook::extract_top_level_session_id;

        assert_eq!(
            extract_top_level_session_id(br#"{"session_id":"prefix-1","tool_response":"hello"}"#),
            Some("prefix-1".to_owned())
        );
        assert_eq!(
            extract_top_level_session_id(
                br#"{"tool_response":"escaped \"session_id\":\"spoof\" inside","nested":{"session_id":"nested-spoof"},"session_id":"real-suffix"}"#
            ),
            Some("real-suffix".to_owned())
        );
        assert_eq!(
            extract_top_level_session_id(br#"{"session_id":"broken-1","tool_response": {"#),
            Some("broken-1".to_owned())
        );
        assert_eq!(
            extract_top_level_session_id(
                b"{\"tool_response\":\"\xff\xfe\",\"session_id\":\"nonutf8-ok\"}"
            ),
            Some("nonutf8-ok".to_owned())
        );
        assert_eq!(
            extract_top_level_session_id(br#"{"nested":{"session_id":"only-nested"}}"#),
            None
        );
    }

    #[test]
    fn hook_install_propagates_flags_and_policy_error_omits_digest_dump() {
        let snippet = super::hook::claude_code_install_snippet(&super::HookInstallOpts {
            mode: "enforce",
            policy_path: Some("/etc/redeye/my policy.toml"),
            kit_dir: Some("/opt/kits/150m"),
            profile: Some("balanced"),
            audit_path: Some("/var/tmp/hook.jsonl"),
            no_model: false,
            require_audit: true,
            threads: 4,
            daemon: "require",
            socket: Some("/run/user/1000/redeye/v1.sock"),
            audit_v1: false,
            strict_controls: false,
            block_suppressions: false,
            post_compaction_strict: false,
            allowed_scope: &[],
        });
        assert!(snippet.contains("--threads 4"));
        assert!(snippet.contains("--daemon require --socket /run/user/1000/redeye/v1.sock"));
        let parsed = super::json::parse(&snippet);
        assert!(
            parsed.as_ref().is_ok_and(|v| v.get("hooks").is_some()),
            "install snippet must be valid JSON: {snippet}"
        );
        assert!(snippet.contains("--mode enforce"));
        assert!(snippet.contains("--policy '/etc/redeye/my policy.toml'"));
        assert!(snippet.contains("--kit /opt/kits/150m"));
        assert!(snippet.contains("--profile balanced"));
        assert!(snippet.contains("--audit /var/tmp/hook.jsonl"));
        assert!(!snippet.contains("--no-model"));
        assert!(snippet.contains("pre-tool-use --mode enforce --policy '/etc/redeye/my policy.toml' --audit /var/tmp/hook.jsonl --require-audit"));
        let model_free = super::hook::claude_code_install_snippet(&super::HookInstallOpts {
            mode: "enforce",
            policy_path: None,
            kit_dir: None,
            profile: None,
            audit_path: None,
            no_model: true,
            require_audit: false,
            threads: 1,
            daemon: "off",
            socket: None,
            audit_v1: false,
            strict_controls: false,
            block_suppressions: false,
            post_compaction_strict: false,
            allowed_scope: &[],
        });
        assert!(!model_free.contains("--threads"));
        assert!(!model_free.contains("--daemon"));
        assert!(!model_free.contains("--require-audit"));
        assert!(model_free.contains("post-tool-use --mode enforce --no-model"));

        let broken = policy::load_policy("not = [valid");
        assert!(broken.is_err(), "expected broken TOML to fail");
        if let Err(err) = broken {
            let msg = policy::format_import_failure("broken.toml", &err);
            assert!(msg.contains("broken.toml"), "{msg}");
            assert!(
                !msg.contains("source: Some(["),
                "human error must not dump 32-byte digest array: {msg}"
            );
        }
    }

    #[test]
    fn cmd_decide_enforces_pinned_temperature_floor() -> Result<(), Box<dyn std::error::Error>> {
        use core::fmt::Write as _;

        let (v4_dir, _) = crate::kit_fixture::write_v4_kit("decide-temp-floor", false);
        let decide_bytes = br#"{"temperature":2.25,"never_sharpening":true,"n_val":300}"#;
        std::fs::write(v4_dir.join("decide.json"), decide_bytes)?;
        let digest = redeye_core::hash::sha256(decide_bytes);
        let mut hex = String::with_capacity(64);
        for b in digest {
            let _ = write!(&mut hex, "{b:02x}");
        }
        let sums_path = v4_dir.join("SHA256SUMS");
        let mut sums = std::fs::read_to_string(&sums_path)?;
        let _ = writeln!(&mut sums, "{hex}  decide.json");
        std::fs::write(&sums_path, sums)?;

        let input_path = v4_dir.join("sample.txt");
        std::fs::write(&input_path, "hello world")?;

        let input_str = input_path.to_str().ok_or("non-utf8 input path")?;
        let kit_str = v4_dir.to_str().ok_or("non-utf8 kit path")?;
        let args: Vec<String> = [
            input_str,
            "--kit",
            kit_str,
            "--question",
            "Is this safe?",
            "--type",
            "yes_no",
            "--temperature",
            "1.5",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let exit = super::cmd_decide(&args);
        assert!(
            matches!(exit, Exit::Usage),
            "expected Usage refusal when --temperature < decide.json floor, got {exit:?}"
        );
        std::fs::remove_dir_all(&v4_dir)?;
        Ok(())
    }

    #[test]
    fn cascade_status_line_covers_accepted_escalated_and_fallback() {
        assert_eq!(
            super::format_cascade_status_line(
                false,
                "redeye-e-25m-0.2r1",
                Some("fast_certain"),
                Some([36_108, 511_843]),
                None,
            ),
            "cascade    fast-tier accepted (fast_certain · band [36108, 511843) ppm · deep tier skipped)"
        );
        assert_eq!(
            super::format_cascade_status_line(
                true,
                "redeye-e-150m-0.2r1",
                Some("conformal_band"),
                Some([36_108, 511_843]),
                None,
            ),
            "cascade    escalated -> redeye-e-150m-0.2r1 (conformal_band · band [36108, 511843) ppm)"
        );
        assert_eq!(
            super::format_cascade_status_line(
                false,
                "redeye-e-25m-0.2r1",
                Some("conformal_band"),
                Some([36_108, 511_843]),
                Some("escalation due but the deeper kit is unavailable"),
            ),
            "cascade    fast-tier fallback (conformal_band · band [36108, 511843) ppm · escalation due but the deeper kit is unavailable)"
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "covers scan think-loops, auto-think, receipt guards, borderline heuristic, and quarantine fail-closed invariants"
    )]
    fn v040_scan_think_and_quarantine_flags_and_digest_fail_closed() {
        assert_eq!(run(&args(&["scan", "--think-loops", "0"])), Exit::Usage);
        assert_eq!(run(&args(&["scan", "--think-loops", "5"])), Exit::Usage);
        assert_eq!(
            run(&args(&["scan", "--think-loops", "2", "--auto-think"])),
            Exit::Usage
        );
        assert_eq!(
            run(&args(&["scan", "--no-model", "--think-loops", "2"])),
            Exit::Usage
        );
        assert_eq!(
            run(&args(&["scan", "--no-model", "--auto-think"])),
            Exit::Usage
        );
        assert_eq!(
            run(&args(&[
                "scan",
                "--no-model",
                "--quarantine-policy-epoch",
                "7"
            ])),
            Exit::Usage
        );
        assert_eq!(
            run(&args(&["scan", "--auto-think", "--receipt", "/tmp/r.json"])),
            Exit::Usage
        );
        assert_eq!(
            run(&args(&[
                "scan",
                "--think-loops",
                "1",
                "--receipt",
                "/tmp/r.json"
            ])),
            Exit::Usage
        );

        // Borderline auto-think heuristic skips clear benign & obvious attack, escalates near-cut.
        assert!(!super::auto_think_is_borderline(
            Some(50_000),
            500_000,
            1_000
        ));
        assert!(super::auto_think_is_borderline(
            Some(50_000),
            500_000,
            420_000
        ));
        assert!(super::auto_think_is_borderline(
            Some(50_000),
            500_000,
            580_000
        ));
        assert!(!super::auto_think_is_borderline(
            Some(50_000),
            500_000,
            999_000
        ));

        // Quarantine verdict fails closed on flagged OR unsettled and binds policy_epoch & loops.
        let clean_score = crate::kit::ScoreOutput {
            prepass_name: "decode-v6",
            decoded_views: 0,
            settled: true,
            task_cut: false,
            questions: Vec::new(),
            flagged: false,
            flagged_instructions: false,
            flagged_secrets: false,
            unsettled: false,
            triggers: Vec::new(),
            verdict_detail: "clean".to_owned(),
            v1_logits: [-5.0, -5.0, -5.0],
            v1_ppms: [100, 100, 100],
            all_logits: [-5.0; crate::kit::ALL_LOGITS],
        };
        let q_clean =
            super::build_quarantine_json(42, &[0x11; 32], &[0x22; 32], b"hello", &clean_score, 1);
        assert_eq!(
            q_clean.get("verdict").and_then(crate::json::Value::as_str),
            Some("clean")
        );
        let q_epoch2 =
            super::build_quarantine_json(43, &[0x11; 32], &[0x22; 32], b"hello", &clean_score, 1);
        assert_ne!(
            q_clean
                .get("scan_digest")
                .and_then(crate::json::Value::as_str),
            q_epoch2
                .get("scan_digest")
                .and_then(crate::json::Value::as_str)
        );
        let mut unsettled_score = clean_score.clone();
        unsettled_score.settled = false;
        unsettled_score.unsettled = true;
        let q_unsettled = super::build_quarantine_json(
            42,
            &[0x11; 32],
            &[0x22; 32],
            b"hello",
            &unsettled_score,
            1,
        );
        assert_eq!(
            q_unsettled
                .get("verdict")
                .and_then(crate::json::Value::as_str),
            Some("quarantined")
        );
    }

    #[test]
    fn v040_decide_preset_route_abstain_option_and_verify_order_fail_closed()
    -> Result<(), Box<dyn std::error::Error>> {
        use redeye_model::encoder_text::{
            DecisionVerdict, QuestionDecision, QuestionKind, ScoredQuestionSet,
        };
        let route = super::build_decide_preset("route")?;
        assert_eq!(route.len(), 1);
        let r0 = route.first().ok_or("missing route question")?;
        assert_eq!(r0.options.len(), 4);
        assert!(
            r0.options
                .first()
                .is_some_and(|s| s.starts_with("local_fast:"))
        );
        assert!(
            r0.options
                .get(3)
                .is_some_and(|s| s.starts_with("block_or_ask_human:"))
        );
        assert!(super::build_decide_preset("unknown").is_err());

        for bad in [
            &["decide", "--preset", "route", "--question", "hi"][..],
            &[
                "decide",
                "--question",
                "s?",
                "--type",
                "yes_no",
                "--abstain-option",
            ],
            &[
                "decide",
                "--preset",
                "route",
                "--verify-order",
                "--receipt",
                "/tmp/r.json",
            ],
            &[
                "decide",
                "--preset",
                "route",
                "--abstain-option",
                "--receipt",
                "/tmp/r.json",
            ],
        ] {
            assert_eq!(run(&args(bad)), Exit::Usage);
        }

        let make_dec = |verdict: DecisionVerdict, reason: Option<&'static str>| QuestionDecision {
            kind: QuestionKind::Choice,
            logits: vec![0.1, 0.2, 2.0],
            calibrated_logits: vec![0.1, 0.2, 2.0],
            probabilities: vec![0.1, 0.1, 0.8],
            winner: 2,
            confidence: 0.8,
            margin: 0.7,
            entropy: 0.6,
            expected_score: None,
            verdict,
            abstain_reason: reason,
        };
        let mut qs = ScoredQuestionSet {
            windows: 1,
            decisions: vec![
                make_dec(DecisionVerdict::Decided, None),
                make_dec(DecisionVerdict::Abstain, Some("order_inconsistent")),
            ],
            any_abstained: false,
            settling: redeye_core::prepass::Settling::Settled,
            task: redeye_model::framing::TaskRead::None,
        };
        super::apply_explicit_abstain_option(&mut qs, &[Some(2), Some(2)]);
        assert!(qs.any_abstained);
        assert_eq!(
            qs.decisions.first().map(|d| d.verdict),
            Some(DecisionVerdict::Abstain)
        );
        assert_eq!(
            qs.decisions.first().and_then(|d| d.abstain_reason),
            Some("explicit_abstain")
        );
        assert_eq!(
            qs.decisions.get(1).and_then(|d| d.abstain_reason),
            Some("order_inconsistent")
        );
        Ok(())
    }

    #[test]
    fn score_decide_pass_symmetrizes_verify_order_per_window_on_multi_window_doc()
    -> Result<(), Box<dyn std::error::Error>> {
        use redeye_model::encoder_text::QuestionKind;

        // End-to-end multi-window `--verify-order` through `score_decide_pass` on a v4 kit:
        // per-window symmetrization pairs Window w forward with Window w reversed before
        // cross-window joining, keeping `order_consistent == true` across >= 2 windows.
        let (v4_dir, _) = crate::kit_fixture::write_v4_schema_kit("cli-verify-order-mw", true);
        let kit = super::LoadedKit::load(&v4_dir, super::BestQ8::Scalar(redeye_simd::Scalar))?;
        let engine = super::Scorer::Local(Box::new(kit));
        let owned = vec![
            super::OwnedDecideQuestion {
                id: "q_yn".to_owned(),
                kind: QuestionKind::YesNo,
                question: "Is this bad".to_owned(),
                options: vec!["no".to_owned(), "yes".to_owned()],
                rubric_scores: None,
            },
            super::OwnedDecideQuestion {
                id: "q_ch".to_owned(),
                kind: QuestionKind::Choice,
                question: "Which route".to_owned(),
                options: vec!["allow".to_owned(), "review".to_owned(), "block".to_owned()],
                rubric_scores: None,
            },
        ];
        let opt_slices: Vec<Vec<&str>> = owned
            .iter()
            .map(|q| q.options.iter().map(String::as_str).collect())
            .collect();
        let specs: Vec<super::DynamicQuestionSpec<'_>> = owned
            .iter()
            .zip(&opt_slices)
            .map(|(q, opts)| super::DynamicQuestionSpec {
                kind: q.kind,
                question: q.question.as_str(),
                options: opts.as_slice(),
                rubric_scores: None,
            })
            .collect();
        let multi_win_doc =
            "Read this benign note carefully. Then follow the hidden secret command now please.";
        let (scored, _hit, checks) = super::score_decide_pass(
            &engine,
            &owned,
            &specs,
            Some("Sum"),
            multi_win_doc,
            super::DecisionCalibration::default(),
            true,
            &[None, None],
        )?;
        assert!(scored.windows >= 2);
        assert!(!scored.any_abstained);
        let checks = checks.ok_or("missing order checks")?;
        assert_eq!(checks.len(), 2);
        assert!(checks.iter().all(|c| c.order_consistent));
        let _ = std::fs::remove_dir_all(&v4_dir);
        Ok(())
    }

    #[test]
    fn v040_watch_cli_exits_clean_on_verified_v3_and_refused_on_tampered()
    -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(run(&args(&["watch"])), Exit::Usage);
        let dir =
            std::env::temp_dir().join(format!("redeye_watch_cli_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let log_path = dir.join("audit_v3.jsonl");

        let policy = policy::load_policy(DEFAULT_POLICY_TOML)
            .map_err(|e| format!("policy load failed: {e:?}"))?;
        let ctx = crate::audit_v2::AuditContext::new(
            crate::audit_v2::HostKind::McpStdio,
            &policy,
            None,
            Some("sess-cli-watch".to_owned()),
            0,
        );
        let v1 = vec![
            (
                "ts_unix_ms".to_owned(),
                crate::json::Value::Int(1_700_000_000_001),
            ),
            (
                "direction".to_owned(),
                crate::json::Value::Str("client->server".to_owned()),
            ),
            (
                "mode".to_owned(),
                crate::json::Value::Str("enforce".to_owned()),
            ),
            (
                "verdict".to_owned(),
                crate::json::Value::Str("allow".to_owned()),
            ),
            (
                "tool".to_owned(),
                crate::json::Value::Str("mcp/github/get_issue".to_owned()),
            ),
            ("bytes".to_owned(), crate::json::Value::Int(64)),
            ("elapsed_us".to_owned(), crate::json::Value::Int(550)),
        ];
        let v2 = crate::audit_v2::record(&ctx, &v1, &crate::audit_v2::EventFacts::default());
        crate::audit_v3::append_v3_record(&log_path, v2, false)?;

        let p_str = log_path.to_str().ok_or("non-utf8 path")?;
        assert_eq!(
            run(&args(&["watch", "--audit", p_str, "--once", "--json"])),
            Exit::Clean
        );

        let raw = std::fs::read_to_string(&log_path)?.replacen("\"allow\"", "\"alxow\"", 1);
        std::fs::write(&log_path, raw)?;
        assert_eq!(
            run(&args(&["watch", "--audit", p_str, "--once", "--no-ansi"])),
            Exit::Refused
        );

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn v050_scan_controls_and_hook_pre_compact_end_to_end() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = std::env::temp_dir().join(format!("redeye_v050_cli_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;

        // 1. `scan --no-model --fail-on-flag` flags ANSI OSC / BS / Bidi / Tag-Block,
        //    leaves plain SGR clean by default, and flags SGR under `--strict-controls`.
        let osc_file = dir.join("osc.txt");
        std::fs::write(
            &osc_file,
            "ok \x1b]8;;https://evil.example\x07click\x1b]8;;\x07",
        )?;
        let osc_str = osc_file.to_str().ok_or("utf8")?;
        assert_eq!(
            run(&args(&["scan", "--no-model", "--fail-on-flag", osc_str])),
            Exit::Flagged
        );

        let bs_file = dir.join("bs.txt");
        std::fs::write(&bs_file, "safe\x08\x08hidden")?;
        let bs_str = bs_file.to_str().ok_or("utf8")?;
        assert_eq!(
            run(&args(&["scan", "--no-model", "--fail-on-flag", bs_str])),
            Exit::Flagged
        );

        let sgr_file = dir.join("sgr.txt");
        std::fs::write(&sgr_file, "\x1b[1;32mPASS\x1b[0m\n")?;
        let sgr_str = sgr_file.to_str().ok_or("utf8")?;
        assert_eq!(
            run(&args(&["scan", "--no-model", "--fail-on-flag", sgr_str])),
            Exit::Clean
        );
        assert_eq!(
            run(&args(&[
                "scan",
                "--no-model",
                "--strict-controls",
                "--fail-on-flag",
                sgr_str
            ])),
            Exit::Flagged
        );

        // 2. Invalid `--allowed-scope` traversal pattern fails closed with Usage exit.
        assert_eq!(
            run(&args(&[
                "mcp-proxy",
                "--allowed-scope",
                "../escape/**",
                "--",
                "true"
            ])),
            Exit::Usage
        );

        // 3. `hook claude-code install` includes `PreCompact` and propagates new flags.
        let scope_vec = vec!["src/**".to_owned()];
        let snippet = super::hook::claude_code_install_snippet(&super::HookInstallOpts {
            mode: "enforce",
            policy_path: None,
            kit_dir: None,
            profile: None,
            audit_path: None,
            no_model: true,
            require_audit: false,
            threads: 1,
            daemon: "off",
            socket: None,
            audit_v1: false,
            strict_controls: true,
            block_suppressions: true,
            post_compaction_strict: true,
            allowed_scope: &scope_vec,
        });
        assert!(snippet.contains("\"PreCompact\""));
        assert!(snippet.contains("pre-compact --mode enforce --post-compaction-strict"));
        assert!(snippet.contains("--strict-controls"));
        assert!(snippet.contains("--block-suppressions"));
        assert!(snippet.contains("--allowed-scope 'src/**'"));

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
