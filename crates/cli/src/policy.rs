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
