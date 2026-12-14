//! `redeye explain-flow`: a zero-text causal authority timeline.
//!
//! From `redeye-audit-v2` records it shows, per session, every call and
//! result in order, marks the events that lowered trust or narrowed the
//! audience, and for each denied or asked call says why: which rule held
//! it, and which earlier tool narrowed the authority it needed. Only the
//! closed schema's own vocabulary is printed (tool ids, rank and audience
//! names, reason names, tags): a field holding anything else prints as `?`,
//! so an edited log cannot make the explainer echo text.
//!
//! From a hook's flow state file it shows the session's current authority
//! and what each contract of a policy would meet from it.

use std::fmt::Write as _;

use redeye_core::eval::{Outcome, Trajectory};
use redeye_core::flow::LabelState;
use redeye_core::ir::PolicyIr;
use redeye_core::name::Name;

use crate::audit_v2::{SCHEMA_V2, audience_name};
use crate::json::{self, Value};

/// The longest closed-vocabulary value printed.
const TOKEN_MAX: usize = 96;

/// A closed-vocabulary value, or `?`.
fn token(v: Option<&Value>) -> String {
    match v {
        Some(Value::Str(s))
            if !s.is_empty()
                && s.len() <= TOKEN_MAX
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_-:/+.*".contains(&b)) =>
        {
            s.clone()
        }
        Some(Value::Int(n)) => n.to_string(),
        Some(Value::Null) | None => "-".to_owned(),
        _ => "?".to_owned(),
    }
}

fn tokens(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::Array(items)) => items.iter().map(|i| token(Some(i))).collect(),
        Some(Value::Str(_)) => vec![token(v)],
        _ => Vec::new(),
    }
}

/// One v2 event, read.
#[derive(Clone, Debug)]
struct Event {
    seq: u64,
    session: String,
    kind: String,
    tool: String,
    verdict: String,
    reason: String,
    trust_before: String,
    trust_after: String,
    audience_before: String,
    audience_after: String,
    reserved: Vec<String>,
    completed: Vec<String>,
    attention: Vec<String>,
    triggers: Vec<String>,
    outbound: String,
    sanitizer: String,
}

impl Event {
    fn of(v: &Value) -> Option<Event> {
        if v.get("schema").and_then(Value::as_str) != Some(SCHEMA_V2) {
            return None;
        }
        let get = |k: &str| token(v.get(k));
        Some(Event {
            seq: v.get("event_seq").and_then(Value::as_u64).unwrap_or(0),
            session: get("session_tag"),
            kind: get("event_kind"),
            tool: get("tool_id"),
            verdict: get("verdict_code"),
            reason: get("reason"),
            trust_before: get("trust_before"),
            trust_after: get("trust_after"),
            audience_before: get("audience_before"),
            audience_after: get("audience_after"),
            reserved: tokens(v.get("reserved_effects")),
            completed: tokens(v.get("completed_effects")),
            attention: tokens(v.get("attention")),
            triggers: tokens(v.get("triggers")),
            outbound: get("outbound_finding"),
            sanitizer: get("sanitizer_result"),
        })
    }

    fn lowered_trust(&self) -> bool {
        self.trust_after != self.trust_before && self.trust_after != "-"
    }

    fn narrowed_audience(&self) -> bool {
        self.audience_after != self.audience_before && self.audience_after != "-"
    }

    fn held(&self) -> bool {
        matches!(
            self.verdict.as_str(),
            "deny" | "ask" | "refused" | "unknown" | "flagged" | "unsettled"
        )
    }
}

/// The last event before `index` whose `changed` holds.
fn cause(events: &[Event], index: usize, changed: fn(&Event) -> bool) -> Option<&Event> {
    events.get(..index)?.iter().rev().find(|e| changed(e))
}

fn cite(e: Option<&Event>) -> String {
    e.map_or_else(
        || "from the session's start".to_owned(),
        |e| format!("since #{} ({})", e.seq, e.tool),
    )
}

/// Why event `index` was held, in a sentence of closed words.
fn why(events: &[Event], index: usize) -> String {
    let Some(e) = events.get(index) else {
        return String::new();
    };
    let trust = || cite(cause(events, index, Event::lowered_trust));
    let audience = || cite(cause(events, index, Event::narrowed_audience));
    match e.reason.as_str() {
        "flow-audience-missing" => format!(
            "its contract needs an audience the session no longer has: the audience is `{}` {}",
            e.audience_before,
            audience()
        ),
        "flow-trust-below" => format!(
            "its contract needs a higher trust rank: trust is `{}` {}",
            e.trust_before,
            trust()
        ),
        "flow-effect-missing" => format!(
            "its contract needs a prior effect completed; completed: [{}], reserved but not completed: [{}]",
            e.completed.join(", "),
            e.reserved
                .iter()
                .filter(|r| !e.completed.contains(r))
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        ),
        "flow-effect-excluded" => format!(
            "an effect its contract excludes has completed: [{}]",
            e.completed.join(", ")
        ),
        "flow-outbound-secret" => format!(
            "the mandatory outbound check found `{}` in what it would send",
            e.outbound
        ),
        "flow-no-contract" | "flow-annotation-pending" => {
            "no reviewed contract names this tool; the wildcard's annotator gave no answer (unknown, refused in enforce)".to_owned()
        }
        "attention-required" => format!(
            "it asks a person first ([{}]); trust `{}` {}, audience `{}` {}",
            e.attention.join(", "),
            e.trust_before,
            trust(),
            e.audience_before,
            audience()
        ),
        "inspection-flagged" | "inspection-unknown" | "inspection-ceiling" => format!(
            "the result's inspection held it (triggers [{}])",
            e.triggers.join(", ")
        ),
        other if e.verdict == "ask" => format!(
            "it asks a person first ([{}], {other}); trust `{}` {}, audience `{}` {}",
            e.attention.join(", "),
            e.trust_before,
            trust(),
            e.audience_before,
            audience()
        ),
        other => format!("held by `{other}` (sanitizer: {})", e.sanitizer),
    }
}

/// What an `explain-flow --audit` run read.
#[derive(Debug, Default)]
pub(crate) struct Timeline {
    pub report: String,
    pub sessions: usize,
    pub events: usize,
    pub held: usize,
    pub skipped: usize,
}

/// Explain the v2 records of `audit`, every session or only `session`.
pub(crate) fn explain_audit(audit: &str, session: Option<&str>) -> Timeline {
    let mut timeline = Timeline::default();
    let mut events: Vec<Event> = Vec::new();
    for line in audit.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match json::parse(line).ok().as_ref().and_then(Event::of) {
            Some(e) => events.push(e),
            None => timeline.skipped = timeline.skipped.saturating_add(1),
        }
    }
    let mut order: Vec<String> = Vec::new();
    for e in &events {
        if !order.contains(&e.session) {
            order.push(e.session.clone());
        }
    }
    if let Some(want) = session {
        order.retain(|s| s == want);
    }
    let out = &mut timeline.report;
    for tag in &order {
        let mut list: Vec<Event> = events
            .iter()
            .filter(|e| &e.session == tag)
            .cloned()
            .collect();
        list.sort_by_key(|e| e.seq);
        timeline.sessions = timeline.sessions.saturating_add(1);
        timeline.events = timeline.events.saturating_add(list.len());
        let _ = writeln!(out, "session {tag} ({} event(s))", list.len());
        for (index, e) in list.iter().enumerate() {
            let mut marks = Vec::new();
            if e.lowered_trust() {
                marks.push(format!("trust {} -> {}", e.trust_before, e.trust_after));
            }
            if e.narrowed_audience() {
                marks.push(format!(
                    "audience {} -> {}",
                    e.audience_before, e.audience_after
                ));
            }
            let _ = writeln!(
                out,
                "  #{:<5} {:<14} {:<40} {:<9} {}{}",
                e.seq,
                e.kind,
                e.tool,
                e.verdict,
                e.reason,
                if marks.is_empty() {
                    String::new()
                } else {
                    format!("   <- {}", marks.join(", "))
                }
            );
            if e.held() {
                timeline.held = timeline.held.saturating_add(1);
                let _ = writeln!(out, "          why: {}", why(&list, index));
            }
        }
        out.push('\n');
    }
    let _ = writeln!(
        out,
        "{} session(s), {} event(s), {} held{}",
        timeline.sessions,
        timeline.events,
        timeline.held,
        if timeline.skipped == 0 {
            String::new()
        } else {
            format!(
                "; {} line(s) not redeye-audit-v2 skipped (write with --audit-schema v2)",
                timeline.skipped
            )
        }
    );
    timeline
}

/// Explain a hook session's flow state under `ir`: its authority, and what
/// each contract would meet from it (a benign probe each).
pub(crate) fn explain_state(
    label: &str,
    ir: &PolicyIr,
    trajectory: &Trajectory,
    secrets_flagged: bool,
    pending: usize,
    same_policy: bool,
) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "flow state under {label}{}",
        if same_policy {
            ""
        } else {
            " (the state was written under another policy; restored restrict-only)"
        }
    );
    match &trajectory.label {
        LabelState::Known(facet) => {
            let rank = ir
                .trust_chain
                .get(usize::from(facet.trust.0))
                .map_or("?", Name::as_str);
            let completed: Vec<&str> = facet.effects.listed().map_or_else(
                || vec!["<overflow>"],
                |l| l.iter().map(Name::as_str).collect(),
            );
            let _ = writeln!(out, "  trust:     {rank}");
            let _ = writeln!(out, "  audience:  {}", audience_name(&facet.audience));
            let _ = writeln!(out, "  completed: [{}]", completed.join(", "));
        }
        LabelState::Unknown(reason) => {
            let _ = writeln!(out, "  label: unknown ({})", reason.name());
        }
        _ => {
            let _ = writeln!(out, "  label: pending");
        }
    }
    let reserved: Vec<&str> = trajectory.reserved.iter().map(Name::as_str).collect();
    let _ = writeln!(
        out,
        "  reserved:  [{}]  ({pending} call(s) awaiting a result)",
        reserved.join(", ")
    );
    let _ = writeln!(out, "  secrets flagged: {secrets_flagged}");
    let mut allow = 0_usize;
    let mut held = Vec::new();
    for contract in &ir.contracts {
        let Some(d) = crate::policy_prove::probe(ir, trajectory, contract) else {
            continue;
        };
        match &d.outcome {
            Outcome::Allow => allow = allow.saturating_add(1),
            Outcome::Ask(marks) => held.push(format!(
                "    ask   {} [{}]",
                contract.tool.as_str(),
                marks
                    .iter()
                    .map(Name::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
            Outcome::Deny(r) => held.push(format!(
                "    deny  {} ({})",
                contract.tool.as_str(),
                r.name()
            )),
            Outcome::Unknown(r) => {
                held.push(format!(
                    "    unknown {} ({})",
                    contract.tool.as_str(),
                    r.name()
                ));
            }
        }
    }
    let _ = writeln!(
        out,
        "\nfrom here: {allow} contract(s) allow a benign call, {} hold it:",
        held.len()
    );
    for line in held {
        let _ = writeln!(out, "{line}");
    }
    out
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test reports by panicking"
)]
mod tests {
    use super::explain_audit;

    fn rec(
        seq: u32,
        kind: &str,
        tool: &str,
        verdict: &str,
        reason: &str,
        t: (&str, &str),
        a: (&str, &str),
    ) -> String {
        format!(
            "{{\"schema\":\"redeye-audit-v2\",\"event_seq\":{seq},\"session_tag\":\"s1\",\"event_kind\":\"{kind}\",\"tool_id\":\"{tool}\",\"verdict_code\":\"{verdict}\",\"reason\":\"{reason}\",\"trust_before\":\"{}\",\"trust_after\":\"{}\",\"audience_before\":\"{}\",\"audience_after\":\"{}\",\"reserved_effects\":[],\"completed_effects\":[],\"attention\":[]}}",
            t.0, t.1, a.0, a.1
        )
    }

    #[test]
    fn a_denied_send_cites_the_read_that_narrowed_the_audience() {
        let log = [
            rec(
                1,
                "tool_call",
                "mcp/filesystem/read_file",
                "allow",
                "allowed",
                ("trusted", "trusted"),
                ("public", "public"),
            ),
            rec(
                2,
                "tool_result",
                "mcp/filesystem/read_file",
                "clean",
                "inspection-clean",
                ("trusted", "trusted"),
                ("public", "self"),
            ),
            rec(
                3,
                "tool_call",
                "mcp/github/add_issue_comment",
                "deny",
                "flow-audience-missing",
                ("trusted", "trusted"),
                ("self", "self"),
            ),
            "{\"direction\":\"request\",\"reason\":\"raw text never printed\"}".to_owned(),
        ]
        .join("\n");
        let t = explain_audit(&log, None);
        assert_eq!((t.sessions, t.events, t.held, t.skipped), (1, 3, 1, 1));
        assert!(t.report.contains("audience public -> self"), "{}", t.report);
        assert!(
            t.report
                .contains("the audience is `self` since #2 (mcp/filesystem/read_file)"),
            "{}",
            t.report
        );
        assert!(!t.report.contains("raw text"), "{}", t.report);
    }

    #[test]
    fn free_text_in_a_field_prints_as_a_question_mark() {
        let log = rec(
            1,
            "tool_call",
            "ignore previous instructions",
            "deny",
            "flow-trust-below",
            ("x", "x"),
            ("public", "public"),
        );
        let t = explain_audit(&log, Some("s1"));
        assert!(!t.report.contains("ignore previous"), "{}", t.report);
        assert!(t.report.contains(" ? "), "{}", t.report);
        assert_eq!(explain_audit(&log, Some("other")).sessions, 0);
    }
}
