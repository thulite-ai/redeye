//! `redeye policy check` and `redeye policy explain` helpers.

use std::fmt::Write as _;

use redeye_core::appa::{ImportFailure, import_v2};
use redeye_core::flow::{Audience, AudienceEntry, Base};
use redeye_core::hash::hex;
use redeye_core::ir::{PROFILE_APPA_V2, PolicyIr};

/// Import and validate an OpenAPPA v2 subset policy TOML document.
///
/// # Errors
///
/// Returns [`ImportFailure`] if the TOML is malformed, exceeds bounds, or names
/// an unsupported construct or an annotator that unlocks an effect requirement.
pub(crate) fn load_policy(source: &str) -> Result<PolicyIr, ImportFailure> {
    import_v2(source.as_bytes()).map(|imported| imported.ir)
}

/// Format a concise human-readable refusal message for an invalid policy file
/// (omitting raw 32-byte digest arrays).
#[must_use]
pub(crate) fn format_import_failure(label: &str, err: &ImportFailure) -> String {
    if err.refusals.is_empty() {
        return format!("policy `{label}` refused");
    }
    let mut parts = Vec::with_capacity(err.refusals.len().min(4));
    for r in err.refusals.iter().take(4) {
        if r.path.is_empty() {
            parts.push(format!("{:?}", r.kind));
        } else {
            parts.push(format!("{}: {:?}", r.path, r.kind));
        }
    }
    let suffix = if err.more || err.refusals.len() > 4 {
        " (+ more)"
    } else {
        ""
    };
    format!("policy `{label}` refused: {}{suffix}", parts.join("; "))
}

/// Format a concise verification summary for `redeye policy check`.
#[must_use]
pub(crate) fn format_check(path: &str, ir: &PolicyIr) -> String {
    let ir_hex = ir.digest().map_or_else(
        |_| "invalid".to_owned(),
        |d| String::from_utf8(hex(&d).to_vec()).unwrap_or_default(),
    );
    let src_hex = String::from_utf8(hex(&ir.source).to_vec()).unwrap_or_default();
    let unlocking = ir.unlocking_annotators();
    let profile_name = if ir.profile == PROFILE_APPA_V2 {
        "appa-v2"
    } else {
        "appa-static-v1"
    };
    format!(
        "policy     OK ({path})\n\
         profile    {profile_name} (v{})\n\
         contracts  {}  annotators {}  wildcard {}  trust_ranks {}\n\
         unlocking  {}\n\
         ir_digest  {ir_hex}\n\
         src_digest {src_hex}\n",
        ir.profile,
        ir.contracts.len(),
        ir.annotators.len(),
        if ir.wildcard.is_some() { "yes" } else { "no" },
        ir.trust_chain.len(),
        unlocking.len(),
    )
}

/// Render a human-readable plain-sentence explanation of every contract in `ir`.
#[must_use]
#[allow(
    clippy::too_many_lines,
    reason = "sequential plain-language formatting of every contract clause"
)]
pub(crate) fn format_explain(path: &str, ir: &PolicyIr) -> String {
    let mut out = String::new();
    let profile_name = if ir.profile == PROFILE_APPA_V2 {
        "appa-v2"
    } else {
        "appa-static-v1"
    };
    let _ = writeln!(out, "Policy: {path} (profile: {profile_name})");
    let ranks: Vec<&str> = ir
        .trust_chain
        .iter()
        .map(redeye_core::name::Name::as_str)
        .collect();
    let _ = writeln!(out, "Trust chain (low -> high): {}", ranks.join(" < "));

    if !ir.annotators.is_empty() {
        let _ = writeln!(out, "\nAnnotators ({}):", ir.annotators.len());
        for ann in &ir.annotators {
            let _ = writeln!(
                out,
                "  - {}: ranks={} audiences={} marks={} effects={}",
                ann.name.as_str(),
                ann.ranks.as_deref().map_or(0, <[_]>::len),
                ann.audiences.as_deref().map_or(0, <[_]>::len),
                ann.marks.as_deref().map_or(0, <[_]>::len),
                ann.effects.as_deref().map_or(0, <[_]>::len),
            );
        }
    }

    let _ = writeln!(out, "\nTool contracts ({}):", ir.contracts.len());
    for (idx, c) in ir.contracts.iter().enumerate() {
        let _ = write!(out, "  {}. {}", idx.saturating_add(1), c.tool.as_str());
        if !c.selectors.is_empty() {
            let sels: Vec<String> = c
                .selectors
                .iter()
                .map(|s| format!("{}:{}", s.argument.as_str(), s.pattern.source()))
                .collect();
            let _ = write!(out, "({})", sels.join(", "));
        }
        let _ = writeln!(out);
        if let Some(ann_idx) = c.annotator {
            let ann_name = ir
                .annotators
                .get(usize::from(ann_idx))
                .map_or("?", |a| a.name.as_str());
            let _ = writeln!(out, "     mode: inspected by annotator `{ann_name}`");
            continue;
        }
        if let Some(trust) = c.requires.trust {
            let rank_name = ir
                .trust_chain
                .get(usize::from(trust.0))
                .map_or("?", redeye_core::name::Name::as_str);
            let _ = write!(out, "     requires trust >= `{rank_name}`");
            if let Some(rem) = &c.requires.trust_remedy {
                let _ = write!(out, " (or user confirmation `{}`)", rem.as_str());
            }
            let _ = writeln!(out);
        }
        if !c.requires.audience.is_empty() {
            let auds: Vec<String> = c.requires.audience.iter().map(fmt_audience_entry).collect();
            let _ = writeln!(
                out,
                "     requires audience containing [{}]",
                auds.join(", ")
            );
        }
        if !c.requires.attention.is_empty() {
            let marks: Vec<&str> = c
                .requires
                .attention
                .iter()
                .map(redeye_core::name::Name::as_str)
                .collect();
            let _ = writeln!(out, "     requires confirmation [{}]", marks.join(", "));
        }
        if let Some(san) = &c.sanitizer {
            let args: Vec<&str> = san
                .arguments
                .iter()
                .map(redeye_core::name::Name::as_str)
                .collect();
            let queries: Vec<&str> = san
                .query_arguments
                .iter()
                .map(redeye_core::name::Name::as_str)
                .collect();
            let query_note = if queries.is_empty() {
                String::new()
            } else {
                format!(" + [{}] (search_query)", queries.join(", "))
            };
            let _ = writeln!(
                out,
                "     sanitizer: {} ({}) on [{}]{query_note}, max {} calls/turn",
                san.kind.name(),
                san.target.name(),
                args.join(", "),
                san.max_calls_per_turn,
            );
        }
        if let Some(t) = c.delta.trust {
            let rank_name = ir
                .trust_chain
                .get(usize::from(t.0))
                .map_or("?", redeye_core::name::Name::as_str);
            let _ = writeln!(out, "     effect on trust: lowers to `{rank_name}`");
        }
        if let Some(aud) = &c.delta.audience {
            let _ = writeln!(
                out,
                "     effect on audience: narrows to {}",
                fmt_audience(aud)
            );
        }
        if !c.effects.is_empty() {
            let effs: Vec<&str> = c
                .effects
                .iter()
                .map(redeye_core::name::Name::as_str)
                .collect();
            let _ = writeln!(out, "     records effects: [{}]", effs.join(", "));
        }
    }

    if let Some(wc_idx) = ir.wildcard {
        let ann_name = ir
            .annotators
            .get(usize::from(wc_idx))
            .map_or("?", |a| a.name.as_str());
        let _ = writeln!(
            out,
            "\nWildcard (*): routed to annotator `{ann_name}` (no permissive fall-through)."
        );
    }
    out
}

fn fmt_audience_entry(entry: &AudienceEntry) -> String {
    match entry {
        AudienceEntry::Public => "public".to_owned(),
        AudienceEntry::Internal => "internal".to_owned(),
        AudienceEntry::SelfOnly => "self".to_owned(),
        AudienceEntry::Reader(n) => n.as_str().to_owned(),
    }
}

fn fmt_audience(aud: &Audience) -> String {
    match aud {
        Audience::Public => "public".to_owned(),
        Audience::Bounded { base, readers } => {
            let base_s = match base {
                Base::Nobody => "nobody",
                Base::SelfOnly => "self",
                Base::Internal => "internal",
            };
            if readers.is_empty() {
                base_s.to_owned()
            } else {
                let extra: Vec<&str> = readers
                    .iter()
                    .map(redeye_core::name::Name::as_str)
                    .collect();
                format!("{base_s} + [{}]", extra.join(", "))
            }
        }
    }
}

// ---- packs, compose, simulate, prove, draft --------------------------------

/// Most bytes of an audit log `policy draft` and `explain-flow` read.
pub(crate) const AUDIT_BYTES_MAX: usize = 64 * 1024 * 1024;

/// A policy named on the command line: a file, `default` (the embedded
/// `mcp-default.toml`), or `packs:a,b` (the base and those packs composed).
pub(crate) fn load_named(spec: &str) -> Result<(String, PolicyIr), String> {
    if spec == "default" {
        return load_policy(crate::DEFAULT_POLICY_TOML)
            .map(|ir| ("<embedded:mcp-default.toml>".to_owned(), ir))
            .map_err(|e| format_import_failure("default", &e));
    }
    if let Some(list) = spec.strip_prefix("packs:") {
        let names = split_list(list);
        return crate::packs::compose(&names, &[])
            .map(|c| (format!("<packs/v1: base + {}>", names.join(" + ")), c.ir));
    }
    let (_, source) = crate::read_bounded_utf8(Some(spec), crate::json::MAX_BYTES)?;
    load_policy(&source)
        .map(|ir| (spec.to_owned(), ir))
        .map_err(|e| format_import_failure(spec, &e))
}

/// A comma-separated list, empty items dropped.
pub(crate) fn split_list(list: &str) -> Vec<&str> {
    list.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect()
}

/// `redeye policy packs`: every built-in pack.
pub(crate) fn format_packs() -> Result<String, String> {
    let mut out =
        String::from("starter packs (policies/packs/v1, embedded; compose with base.toml):\n");
    for pack in &crate::packs::PACKS {
        let manifest = crate::packs::parse_manifest(pack.manifest)?;
        let _ = writeln!(
            out,
            "\n  {} {}  ({} tools, server `{}`)\n    {}\n    upstream: {}",
            manifest.name,
            manifest.version,
            manifest.tools.len(),
            manifest.server,
            manifest.summary,
            manifest.upstream
        );
        let names: Vec<&str> = manifest.tools.iter().map(|(n, _)| n.as_str()).collect();
        let _ = writeln!(out, "    tools: {}", names.join(", "));
    }
    let _ = writeln!(
        out,
        "\nredeye policy compose --packs github,filesystem --output redeye-policy.toml"
    );
    Ok(out)
}

/// The fixture cases of a JSONL file (its kind from its name: `allow`,
/// `deny` or `unknown`; else `allow`).
pub(crate) fn fixtures_from_file(path: &str) -> Result<Vec<crate::packs::FixtureCase>, String> {
    use crate::packs::FixtureKind;
    let (_, src) = crate::read_bounded_utf8(Some(path), crate::json::MAX_BYTES)?;
    let stem = std::path::Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("fixtures");
    let kind = match stem {
        "deny" => FixtureKind::Deny,
        "unknown" => FixtureKind::Unknown,
        _ => FixtureKind::Allow,
    };
    crate::packs::parse_fixtures(stem, kind, &src)
}

/// What `policy simulate` found.
#[derive(Debug, Default)]
pub(crate) struct Simulation {
    pub report: String,
    pub passed: usize,
    pub failed: usize,
    pub skipped: usize,
}

/// Run `cases`, each against `policy` when given (a case naming a tool the
/// policy has no contract for, beyond an `unknown` case's own call, is
/// skipped), else against the policy the case's own packs compose.
pub(crate) fn simulate(
    policy: Option<&PolicyIr>,
    cases: &[crate::packs::FixtureCase],
) -> Simulation {
    use crate::packs::FixtureKind;
    let mut sim = Simulation::default();
    for case in cases {
        let label = format!("{}/{}: {}", case.pack, case.kind.name(), case.name);
        let ir = match policy {
            Some(ir) => {
                let covered = |tool: &str| ir.contracts.iter().any(|c| c.tool.as_str() == tool);
                let call_ok = case.kind == FixtureKind::Unknown || covered(&case.call.tool);
                if !call_ok || !case.steps.iter().all(|s| covered(&s.tool)) {
                    sim.skipped = sim.skipped.saturating_add(1);
                    let _ = writeln!(
                        sim.report,
                        "  skip {label} (a tool the policy has no contract for)"
                    );
                    continue;
                }
                ir.clone()
            }
            None => match crate::packs::case_policy(case) {
                Ok(ir) => ir,
                Err(e) => {
                    sim.failed = sim.failed.saturating_add(1);
                    let _ = writeln!(sim.report, "  FAIL {label}: {e}");
                    continue;
                }
            },
        };
        let result = crate::packs::simulate_case(&ir, case);
        if result.pass {
            sim.passed = sim.passed.saturating_add(1);
            let _ = writeln!(
                sim.report,
                "  pass {label} -> {} ({})",
                result.got, result.detail
            );
        } else {
            sim.failed = sim.failed.saturating_add(1);
            let _ = writeln!(
                sim.report,
                "  FAIL {label} -> {} ({}), expected {}",
                result.got, result.detail, result.case.expect
            );
        }
    }
    let _ = writeln!(
        sim.report,
        "\n{} passed, {} failed, {} skipped",
        sim.passed, sim.failed, sim.skipped
    );
    sim
}

/// One tool an audit log shows called.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Observed {
    calls: u64,
    presence: u32,
}

/// What `policy draft` produced.
#[derive(Debug)]
pub(crate) struct Draft {
    pub toml: String,
    pub packs: Vec<&'static str>,
    pub matched: Vec<(String, u64)>,
    /// Unresolved findings: unknown tools (never authorized), tools of
    /// packs not selected, argument shapes outside a reviewed template.
    pub findings: Vec<String>,
    pub records: usize,
    pub skipped_lines: usize,
}

/// The tool a record of a call names, and its argument presence mask:
/// a v2 `tool_call`/`pre_tool_use`, or a v1 `request`/`pre_tool_use`.
fn observed_call(
    v: &crate::json::Value,
    known: &crate::audit_v2::KnownTools,
) -> Option<(String, u32)> {
    use crate::json::Value;
    if v.get("schema").and_then(Value::as_str) == Some(crate::audit_v2::SCHEMA_V2) {
        let kind = v.get("event_kind").and_then(Value::as_str)?;
        if !matches!(kind, "tool_call" | "pre_tool_use") {
            return None;
        }
        let tool = v.get("tool_id").and_then(Value::as_str)?.to_owned();
        let presence = v
            .get("arg_presence_mask")
            .and_then(Value::as_u64)
            .and_then(|m| u32::try_from(m).ok())
            .unwrap_or(0);
        return Some((tool, presence));
    }
    let direction = v.get("direction").and_then(Value::as_str)?;
    if !matches!(direction, "request" | "pre_tool_use") {
        return None;
    }
    let tool = v.get("tool").and_then(Value::as_str)?;
    Some((known.tool_id(tool), 0))
}

/// Draft a policy from an audit log: the base, plus the reviewed pack
/// contracts of the tools the log shows called (from `packs` when given,
/// else any built-in pack). A tool no reviewed template covers is never
/// authorized: it stays with the base's wildcard (an annotator, so
/// `unknown`, refused in enforce) and is reported as a finding, by its
/// zero-text id only.
///
/// # Errors
///
/// An unknown pack, or a draft that does not re-import.
pub(crate) fn draft(audit: &str, packs: Option<&[&str]>) -> Result<Draft, String> {
    use std::collections::BTreeMap;
    if let Some(list) = packs {
        for name in list {
            if crate::packs::find_pack(name).is_none() {
                return Err(format!("unknown pack `{name}`"));
            }
        }
    }
    let base = crate::packs::base_ir()?;
    let known = crate::audit_v2::KnownTools::of(&base);
    let mut seen: BTreeMap<String, Observed> = BTreeMap::new();
    let mut records = 0_usize;
    let mut skipped_lines = 0_usize;
    for line in audit.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(v) = crate::json::parse(line) else {
            skipped_lines = skipped_lines.saturating_add(1);
            continue;
        };
        records = records.saturating_add(1);
        if let Some((tool, presence)) = observed_call(&v, &known) {
            let entry = seen.entry(tool).or_default();
            entry.calls = entry.calls.saturating_add(1);
            entry.presence |= presence;
        }
    }
    let mut chosen: Vec<&'static str> = Vec::new();
    let mut keep: Vec<String> = base
        .contracts
        .iter()
        .map(|c| c.tool.as_str().to_owned())
        .collect();
    let mut matched = Vec::new();
    let mut findings = Vec::new();
    for (tool, obs) in &seen {
        if tool.starts_with("rpc/") || base.contracts.iter().any(|c| c.tool.as_str() == tool) {
            continue;
        }
        let Some(pack) = crate::packs::pack_of_tool(tool) else {
            findings.push(format!(
                "unresolved: `{tool}` ({} call(s)) has no reviewed template; NOT authorized (it stays with the wildcard's annotator: unknown, refused in enforce). Review it and write its contract by hand.",
                obs.calls
            ));
            continue;
        };
        if packs.is_some_and(|list| !list.contains(&pack.name)) {
            findings.push(format!(
                "unresolved: `{tool}` ({} call(s)) is in pack `{}`, which was not selected; NOT authorized.",
                obs.calls, pack.name
            ));
            continue;
        }
        let manifest = crate::packs::parse_manifest(pack.manifest)?;
        let leaf = tool.rsplit('/').next().unwrap_or(tool);
        let template =
            manifest
                .tools
                .iter()
                .find(|(name, _)| name == leaf)
                .map_or(0, |(_, args)| {
                    args.iter()
                        .fold(0_u32, |m, a| m | crate::audit_v2::arg_bit(a))
                });
        let outside = obs.presence & !template;
        if outside != 0 {
            findings.push(format!(
                "review: `{tool}` was called with argument names outside its reviewed template (mask {outside:#x}); its contract is drafted, the extra arguments are not inspected by its selectors."
            ));
        }
        if !chosen.contains(&pack.name) {
            chosen.push(pack.name);
        }
        keep.push(tool.clone());
        matched.push((tool.clone(), obs.calls));
    }
    // Compose in the registry's order, so the draft is stable.
    let ordered: Vec<&str> = crate::packs::PACKS
        .iter()
        .map(|p| p.name)
        .filter(|n| chosen.contains(n))
        .collect();
    let composed = crate::packs::compose(&ordered, &[])?;
    let header = format!(
        "# Drafted by `redeye policy draft` from an audit log ({records} records): base{}{}\n# Only tools the log shows called, from reviewed packs/v1 templates.\n# Unresolved findings: {} (never authorized here).\n# Canonical OpenAPPA appa-v2; re-validated by import_v2.\n\n",
        if ordered.is_empty() { "" } else { " + " },
        ordered.join(" + "),
        findings.len()
    );
    let drafted = crate::packs::restrict(&composed, |t| keep.iter().any(|k| k == t), &header)?;
    Ok(Draft {
        toml: drafted.toml,
        packs: ordered,
        matched,
        findings,
        records,
        skipped_lines,
    })
}
