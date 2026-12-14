//! The audited starter MCP packs (`policies/packs/v1/`), embedded so the
//! one binary carries them, and the policy composition, canonical TOML
//! emission and fixture simulation built on them.
//!
//! A pack is a `manifest.toml` (name, version, server namespace, upstream,
//! summary, and each tool's argument names), a `contracts.toml` (only
//! `[[policy.tool]]` contracts, imported under the base's trust chain) and
//! three fixture files: `allow.jsonl` (calls that must be allowed),
//! `deny.jsonl` (calls that must never run silently: denied or asked) and
//! `unknown.jsonl` (calls no contract names: unknown).

use std::fmt::Write as _;

use redeye_core::eval::{Approval, Call, Evidence, Outcome, SanitizeContext, Trajectory, evaluate};
use redeye_core::flow::{Audience, AudienceEntry, Base};
use redeye_core::ir::{Contract, Delta, PolicyIr};
use redeye_core::label::{Confidentiality, ValueOrigin};
use redeye_core::name::Name;
use redeye_core::toml::{self as ctoml, Table, Value as TomlValue};

use crate::json::{self, Value};
use crate::mcp_proxy::OwnedArg;

/// The base every composed policy starts from.
pub(crate) const BASE_TOML: &str = include_str!("../../../policies/packs/v1/base.toml");

/// One embedded pack's files.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PackFiles {
    pub name: &'static str,
    pub manifest: &'static str,
    pub contracts: &'static str,
    pub allow: &'static str,
    pub deny: &'static str,
    pub unknown: &'static str,
}

macro_rules! pack {
    ($name:literal) => {
        PackFiles {
            name: $name,
            manifest: include_str!(concat!(
                "../../../policies/packs/v1/",
                $name,
                "/manifest.toml"
            )),
            contracts: include_str!(concat!(
                "../../../policies/packs/v1/",
                $name,
                "/contracts.toml"
            )),
            allow: include_str!(concat!(
                "../../../policies/packs/v1/",
                $name,
                "/fixtures/allow.jsonl"
            )),
            deny: include_str!(concat!(
                "../../../policies/packs/v1/",
                $name,
                "/fixtures/deny.jsonl"
            )),
            unknown: include_str!(concat!(
                "../../../policies/packs/v1/",
                $name,
                "/fixtures/unknown.jsonl"
            )),
        }
    };
}

/// Every built-in pack, in the order `policy packs` lists them.
pub(crate) const PACKS: [PackFiles; 7] = [
    pack!("github"),
    pack!("filesystem"),
    pack!("fetch"),
    pack!("postgres"),
    pack!("sqlite"),
    pack!("slack"),
    pack!("playwright"),
];

/// A pack's manifest, read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Manifest {
    pub name: String,
    pub version: String,
    pub server: String,
    pub upstream: String,
    pub summary: String,
    /// Each tool (its leaf name) and its argument names.
    pub tools: Vec<(String, Vec<String>)>,
}

fn toml_str(table: &Table, key: &str, what: &str) -> Result<String, String> {
    match table.get(key) {
        Some(TomlValue::Str(s)) => Ok(s.clone()),
        _ => Err(format!("{what}: missing string `{key}`")),
    }
}

/// Read a manifest.
///
/// # Errors
///
/// A message naming the first field missing or of the wrong type.
pub(crate) fn parse_manifest(src: &str) -> Result<Manifest, String> {
    let root = ctoml::parse(src.as_bytes()).map_err(|e| format!("manifest: {e:?}"))?;
    let Some(TomlValue::Table(pack)) = root.get("pack") else {
        return Err("manifest: missing [pack]".to_owned());
    };
    let mut tools = Vec::new();
    if let Some(TomlValue::Tables(list)) = pack.get("tool") {
        for tool in list {
            let name = toml_str(tool, "name", "manifest tool")?;
            let args = match tool.get("args") {
                Some(TomlValue::Array(items)) => items
                    .iter()
                    .map(|v| match v {
                        TomlValue::Str(s) => Ok(s.clone()),
                        _ => Err(format!("manifest tool `{name}`: non-string arg")),
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                _ => return Err(format!("manifest tool `{name}`: missing args")),
            };
            tools.push((name, args));
        }
    }
    Ok(Manifest {
        name: toml_str(pack, "name", "manifest")?,
        version: toml_str(pack, "version", "manifest")?,
        server: toml_str(pack, "server", "manifest")?,
        upstream: toml_str(pack, "upstream", "manifest")?,
        summary: toml_str(pack, "summary", "manifest")?,
        tools,
    })
}

/// The pack named `name`.
pub(crate) fn find_pack(name: &str) -> Option<&'static PackFiles> {
    PACKS.iter().find(|p| p.name == name)
}

/// The base policy, imported.
///
/// # Errors
///
/// The base's import refusal (never for the embedded base; tested).
pub(crate) fn base_ir() -> Result<PolicyIr, String> {
    crate::policy::load_policy(BASE_TOML)
        .map_err(|e| crate::policy::format_import_failure("packs/v1/base.toml", &e))
}

/// The `[policy]` header a pack's contracts are imported under: the base's
/// trust chain, so every rank a pack names is the base's rank.
fn pack_header(base: &PolicyIr) -> String {
    let chain: Vec<String> = base.trust_chain.iter().map(|n| quote(n.as_str())).collect();
    format!(
        "[policy]\nversion = 2\ntrust_chain = [{}]\n\n",
        chain.join(", ")
    )
}

/// One pack's contracts, imported under the base's chain.
///
/// # Errors
///
/// The import refusal, or a pack that declares an annotator or a wildcard
/// (a pack adds contracts only: it never widens anything).
pub(crate) fn pack_contracts(base: &PolicyIr, pack: &PackFiles) -> Result<Vec<Contract>, String> {
    let src = format!("{}{}", pack_header(base), pack.contracts);
    let ir = crate::policy::load_policy(&src)
        .map_err(|e| crate::policy::format_import_failure(pack.name, &e))?;
    if !ir.annotators.is_empty() || ir.wildcard.is_some() {
        return Err(format!(
            "pack `{}` declares an annotator or a wildcard (a pack may only add contracts)",
            pack.name
        ));
    }
    if ir.contracts.iter().any(|c| c.annotator.is_some()) {
        return Err(format!(
            "pack `{}` binds a contract to an annotator (refused)",
            pack.name
        ));
    }
    Ok(ir.contracts)
}

/// Every canonical tool the base or a built-in pack names (read once per
/// process).
pub(crate) fn registry_tool_names() -> Vec<String> {
    static NAMES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    NAMES.get_or_init(registry_tool_names_uncached).clone()
}

fn registry_tool_names_uncached() -> Vec<String> {
    let Ok(base) = base_ir() else {
        return Vec::new();
    };
    let mut out: Vec<String> = base
        .contracts
        .iter()
        .map(|c| c.tool.as_str().to_owned())
        .collect();
    for pack in &PACKS {
        if let Ok(contracts) = pack_contracts(&base, pack) {
            out.extend(contracts.iter().map(|c| c.tool.as_str().to_owned()));
        }
    }
    out
}

/// A composed policy: its canonical TOML and the IR it imports to.
#[derive(Debug)]
pub(crate) struct Composed {
    pub toml: String,
    pub ir: PolicyIr,
}

/// Compose the base and `packs` (in the order given) into one canonical
/// `appa-v2` policy, refusing a pack named twice, an unknown pack, and two
/// contracts for one tool (the evaluator takes the first match, so a
/// repeated or overlapping tool would silently shadow a reviewed
/// contract). The result is re-imported through `import_v2` (its bounds:
/// 64 KiB, 256 contracts, no unlocking annotator, no permissive wildcard)
/// and must read back to exactly the contracts composed.
///
/// # Errors
///
/// A message naming the refusal.
pub(crate) fn compose(packs: &[&str], extra: &[Contract]) -> Result<Composed, String> {
    let base = base_ir()?;
    let mut merged = base.clone();
    let mut seen: Vec<&str> = Vec::new();
    let mut origin: Vec<(String, String)> = base
        .contracts
        .iter()
        .map(|c| (c.tool.as_str().to_owned(), "base".to_owned()))
        .collect();
    for name in packs {
        if seen.contains(name) {
            return Err(format!("pack `{name}` named twice"));
        }
        seen.push(name);
        let pack = find_pack(name).ok_or_else(|| {
            format!(
                "unknown pack `{name}` (built-in: {})",
                PACKS.map(|p| p.name).join(", ")
            )
        })?;
        for contract in pack_contracts(&base, pack)? {
            add_contract(&mut merged, &mut origin, contract, name)?;
        }
    }
    for contract in extra {
        add_contract(&mut merged, &mut origin, contract.clone(), "draft")?;
    }
    let header = format!(
        "# Composed by `redeye policy compose` from packs/v1: base{}{}\n# Canonical OpenAPPA appa-v2; re-validated by import_v2.\n\n",
        if packs.is_empty() { "" } else { " + " },
        packs.join(" + ")
    );
    let toml = format!("{header}{}", emit_toml(&merged)?);
    let ir = crate::policy::load_policy(&toml)
        .map_err(|e| crate::policy::format_import_failure("composed policy", &e))?;
    if ir.contracts != merged.contracts
        || ir.annotators != merged.annotators
        || ir.wildcard != merged.wildcard
        || ir.trust_chain != merged.trust_chain
    {
        return Err("composed policy did not read back to the contracts composed".to_owned());
    }
    Ok(Composed { toml, ir })
}

/// Keep only the contracts of `composed` that `keep` names (the base's
/// annotator and wildcard stay), under `header`; re-imported and checked
/// like [`compose`].
///
/// # Errors
///
/// As [`compose`].
pub(crate) fn restrict(
    composed: &Composed,
    keep: impl Fn(&str) -> bool,
    header: &str,
) -> Result<Composed, String> {
    let mut ir = composed.ir.clone();
    ir.contracts.retain(|c| keep(c.tool.as_str()));
    let toml = format!("{header}{}", emit_toml(&ir)?);
    let back = crate::policy::load_policy(&toml)
        .map_err(|e| crate::policy::format_import_failure("drafted policy", &e))?;
    if back.contracts != ir.contracts
        || back.annotators != ir.annotators
        || back.wildcard != ir.wildcard
        || back.trust_chain != ir.trust_chain
    {
        return Err("drafted policy did not read back to the contracts kept".to_owned());
    }
    Ok(Composed { toml, ir: back })
}

/// The pack whose contracts name `tool`, if any.
pub(crate) fn pack_of_tool(tool: &str) -> Option<&'static PackFiles> {
    let base = base_ir().ok()?;
    PACKS.iter().find(|pack| {
        pack_contracts(&base, pack)
            .is_ok_and(|contracts| contracts.iter().any(|c| c.tool.as_str() == tool))
    })
}

fn add_contract(
    merged: &mut PolicyIr,
    origin: &mut Vec<(String, String)>,
    contract: Contract,
    from: &str,
) -> Result<(), String> {
    let tool = contract.tool.as_str().to_owned();
    if let Some((_, first)) = origin.iter().find(|(t, _)| *t == tool) {
        return Err(format!(
            "duplicate or overlapping contract for `{tool}` ({first} and {from}): the first match would shadow the other"
        ));
    }
    origin.push((tool, from.to_owned()));
    merged.contracts.push(contract);
    Ok(())
}

/// A TOML basic string.
pub(crate) fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len().saturating_add(2));
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04X}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn list(items: &[String]) -> String {
    format!("[{}]", items.join(", "))
}

fn names_list(names: &[Name]) -> String {
    let quoted: Vec<String> = names.iter().map(|n| quote(n.as_str())).collect();
    list(&quoted)
}

fn entry_name(entry: &AudienceEntry) -> String {
    match entry {
        AudienceEntry::Public => quote("public"),
        AudienceEntry::Internal => quote("internal"),
        AudienceEntry::SelfOnly => quote("self"),
        AudienceEntry::Reader(n) => quote(n.as_str()),
    }
}

fn audience_list(audience: &Audience) -> Result<String, String> {
    Ok(match audience {
        Audience::Public => list(&[quote("public")]),
        Audience::Bounded { base, readers } => {
            let mut items = Vec::new();
            match base {
                Base::Nobody => {
                    if readers.is_empty() {
                        return Err("an audience nobody may read has no TOML spelling".to_owned());
                    }
                }
                Base::SelfOnly => items.push(quote("self")),
                Base::Internal => items.push(quote("internal")),
            }
            items.extend(readers.iter().map(|r| quote(r.as_str())));
            list(&items)
        }
    })
}

fn rank_name(ir: &PolicyIr, rank: redeye_core::flow::Rank) -> Result<String, String> {
    ir.trust_chain
        .get(usize::from(rank.0))
        .map(|n| quote(n.as_str()))
        .ok_or_else(|| "a rank outside the trust chain".to_owned())
}

fn delta_inline(ir: &PolicyIr, delta: &Delta) -> Result<String, String> {
    let mut parts = Vec::new();
    if let Some(audience) = &delta.audience {
        parts.push(format!("audience = {}", audience_list(audience)?));
    }
    if let Some(rank) = delta.trust {
        parts.push(format!("trust = {}", rank_name(ir, rank)?));
    }
    Ok(format!("{{ {} }}", parts.join(", ")))
}

/// The canonical `appa-v2` TOML of `ir`: `[policy]`, its annotators, its
/// contracts in order, its wildcard last. Descriptions and tags are not in
/// the IR and are not written.
///
/// # Errors
///
/// An IR with no TOML spelling (an audience nobody may read, a rank
/// outside the chain, an annotator index past the list).
pub(crate) fn emit_toml(ir: &PolicyIr) -> Result<String, String> {
    let mut out = String::new();
    let chain: Vec<String> = ir.trust_chain.iter().map(|n| quote(n.as_str())).collect();
    let _ = write!(
        out,
        "[policy]\nversion = 2\ntrust_chain = {}\n",
        list(&chain)
    );
    for annotator in &ir.annotators {
        let _ = write!(
            out,
            "\n[[policy.annotator]]\nname = {}\n",
            quote(annotator.name.as_str())
        );
        if let Some(ranks) = &annotator.ranks {
            let names = ranks
                .iter()
                .map(|r| rank_name(ir, *r))
                .collect::<Result<Vec<_>, _>>()?;
            let _ = writeln!(out, "ranks = {}", list(&names));
        }
        if let Some(audiences) = &annotator.audiences {
            let names: Vec<String> = audiences.iter().map(entry_name).collect();
            let _ = writeln!(out, "audiences = {}", list(&names));
        }
        if let Some(marks) = &annotator.marks {
            let _ = writeln!(out, "marks = {}", names_list(marks));
        }
        if let Some(effects) = &annotator.effects {
            let _ = writeln!(out, "effects = {}", names_list(effects));
        }
        let _ = writeln!(out, "hint = {}", quote(&annotator.hint));
    }
    for contract in &ir.contracts {
        emit_contract(ir, contract, &mut out)?;
    }
    if let Some(index) = ir.wildcard {
        let annotator = ir
            .annotators
            .get(usize::from(index))
            .ok_or_else(|| "a wildcard bound past the annotators".to_owned())?;
        let _ = write!(
            out,
            "\n[[policy.tool]]\nname = \"*\"\nannotator = {}\n",
            quote(annotator.name.as_str())
        );
    }
    Ok(out)
}

fn emit_contract(ir: &PolicyIr, contract: &Contract, out: &mut String) -> Result<(), String> {
    let mut name = contract.tool.as_str().to_owned();
    if !contract.selectors.is_empty() {
        let selectors: Vec<String> = contract
            .selectors
            .iter()
            .map(|s| format!("{}:{}", s.argument.as_str(), s.pattern.source()))
            .collect();
        let _ = write!(name, "({})", selectors.join(", "));
    }
    let _ = write!(out, "\n[[policy.tool]]\nname = {}\n", quote(&name));
    if contract.external {
        let _ = writeln!(out, "sink = \"external\"");
    }
    if let Some(index) = contract.annotator {
        let annotator = ir
            .annotators
            .get(usize::from(index))
            .ok_or_else(|| "a contract bound past the annotators".to_owned())?;
        let _ = writeln!(out, "annotator = {}", quote(annotator.name.as_str()));
        return Ok(());
    }
    let requires = &contract.requires;
    if !requires.audience.is_empty() {
        let names: Vec<String> = requires.audience.iter().map(entry_name).collect();
        let _ = writeln!(out, "requires.audience.contains = {}", list(&names));
    }
    if let Some(rank) = requires.trust {
        let _ = writeln!(out, "requires.trust = {}", rank_name(ir, rank)?);
    }
    if let Some(mark) = &requires.trust_remedy {
        let _ = writeln!(out, "requires.trust_remedy = {}", quote(mark.as_str()));
    }
    if !requires.effects_contains.is_empty() {
        let _ = writeln!(
            out,
            "requires.effects.contains = {}",
            names_list(&requires.effects_contains)
        );
    }
    if !requires.effects_excludes.is_empty() {
        let _ = writeln!(
            out,
            "requires.effects.excludes = {}",
            names_list(&requires.effects_excludes)
        );
    }
    if !requires.attention.is_empty() {
        let _ = writeln!(
            out,
            "requires.attention = {}",
            names_list(&requires.attention)
        );
    }
    if let Some(clause) = &contract.sanitizer {
        let mut parts = vec![
            format!("kind = {}", quote(clause.kind.name())),
            format!("target = {}", quote(clause.target.name())),
            format!("arguments = {}", names_list(&clause.arguments)),
        ];
        if !clause.query_arguments.is_empty() {
            parts.push(format!(
                "query_arguments = {}",
                names_list(&clause.query_arguments)
            ));
        }
        let from: Vec<String> = clause.from_audience.iter().map(entry_name).collect();
        parts.push(format!("from_audience = {}", list(&from)));
        parts.push(format!("to_audience = {}", entry_name(&clause.to_audience)));
        parts.push(format!(
            "max_calls_per_turn = {}",
            clause.max_calls_per_turn
        ));
        let _ = writeln!(out, "sanitizer = {{ {} }}", parts.join(", "));
    }
    if !contract.delta.is_empty() {
        let _ = writeln!(out, "delta = {}", delta_inline(ir, &contract.delta)?);
    }
    if !contract.forwards.is_empty() {
        let _ = writeln!(out, "forwards = {}", delta_inline(ir, &contract.forwards)?);
    }
    if !contract.effects.is_empty() {
        let _ = writeln!(out, "effects = {}", names_list(&contract.effects));
    }
    Ok(())
}

// ---- fixtures -------------------------------------------------------------

/// Which fixture file a case came from, and so what it must hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FixtureKind {
    Allow,
    Deny,
    Unknown,
}

impl FixtureKind {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            FixtureKind::Allow => "allow",
            FixtureKind::Deny => "deny",
            FixtureKind::Unknown => "unknown",
        }
    }
}

/// One step or call of a fixture: a canonical tool and its JSON arguments.
#[derive(Clone, Debug)]
pub(crate) struct FixtureCall {
    pub tool: String,
    pub args: Vec<(String, OwnedArg)>,
    /// A step's outcome: `false` keeps its effects reserved, never
    /// completed.
    pub ok: bool,
}

/// One fixture case.
#[derive(Clone, Debug)]
pub(crate) struct FixtureCase {
    pub pack: String,
    pub kind: FixtureKind,
    pub name: String,
    pub steps: Vec<FixtureCall>,
    pub call: FixtureCall,
    pub approve: Vec<String>,
    pub packs: Vec<String>,
    pub secrets_flagged: bool,
    /// `allow`, `ask`, `deny` or `unknown`.
    pub expect: String,
}

fn parse_call(v: &Value, what: &str) -> Result<FixtureCall, String> {
    let tool = v
        .get("tool")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{what}: missing tool"))?
        .to_owned();
    let args = match v.get("args") {
        None => Vec::new(),
        Some(Value::Object(entries)) => entries
            .iter()
            .map(|(k, val)| (k.clone(), OwnedArg::of(val)))
            .collect(),
        Some(_) => return Err(format!("{what}: args is not an object")),
    };
    let ok = !matches!(v.get("ok"), Some(Value::Bool(false)));
    Ok(FixtureCall { tool, args, ok })
}

fn str_list(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect(),
        _ => Vec::new(),
    }
}

/// What a fixture file's name says its cases expect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FileKind {
    /// `allow*`, `deny*`, `unknown*`: every case is of that kind, and one
    /// that states no `expect` expects the kind's own verdict.
    Of(FixtureKind),
    /// `ask*`: every case expects `ask`.
    Ask,
    /// Any other name: every case must state its own `expect` (`allow`,
    /// `ask`, `deny` or `unknown`), which gives its kind.
    PerCase,
}

impl FileKind {
    /// A fixture file's kind from its file stem: `allow`, `deny`, `ask` or
    /// `unknown` as its first word (case ignored), else [`Self::PerCase`].
    pub(crate) fn of_stem(stem: &str) -> FileKind {
        let lower = stem.to_ascii_lowercase();
        let named = |word: &str| {
            lower
                .strip_prefix(word)
                .is_some_and(|rest| rest.chars().next().is_none_or(|c| !c.is_ascii_alphabetic()))
        };
        if named("allow") {
            FileKind::Of(FixtureKind::Allow)
        } else if named("deny") {
            FileKind::Of(FixtureKind::Deny)
        } else if named("ask") {
            FileKind::Ask
        } else if named("unknown") {
            FileKind::Of(FixtureKind::Unknown)
        } else {
            FileKind::PerCase
        }
    }

    /// A case's kind and verdict from its `expect` (`None`: not stated).
    fn decide(self, expect: Option<&str>, what: &str) -> Result<(FixtureKind, String), String> {
        let (kind, expect) = match (self, expect) {
            (FileKind::Of(kind), Some(e)) => (kind, e),
            (FileKind::Of(FixtureKind::Allow), None) => (FixtureKind::Allow, "allow"),
            (FileKind::Of(FixtureKind::Deny), None) => (FixtureKind::Deny, "deny"),
            (FileKind::Of(FixtureKind::Unknown), None) => (FixtureKind::Unknown, "unknown"),
            (FileKind::Ask, e) => (FixtureKind::Deny, e.unwrap_or("ask")),
            (FileKind::PerCase, Some(e)) => match e {
                "allow" => (FixtureKind::Allow, e),
                "deny" | "ask" => (FixtureKind::Deny, e),
                "unknown" => (FixtureKind::Unknown, e),
                _ => {
                    return Err(format!(
                        "{what}: `expect` must be allow, ask, deny or unknown"
                    ));
                }
            },
            (FileKind::PerCase, None) => {
                return Err(format!(
                    "{what}: missing expect (a file not named allow*, deny*, ask* or unknown* must state every case's expected verdict)"
                ));
            }
        };
        let allowed = match (self, kind) {
            (FileKind::Ask, _) => expect == "ask",
            (_, FixtureKind::Allow) => expect == "allow",
            (_, FixtureKind::Deny) => matches!(expect, "deny" | "ask"),
            (_, FixtureKind::Unknown) => expect == "unknown",
        };
        if !allowed {
            let named = match self {
                FileKind::Of(kind) => kind.name(),
                FileKind::Ask => "ask",
                FileKind::PerCase => "per-case",
            };
            return Err(format!(
                "{what}: a `{named}` fixture cannot expect `{expect}`"
            ));
        }
        Ok((kind, expect.to_owned()))
    }
}

/// Read a fixture file's cases (one JSON object a line; blank lines and
/// `#` comments skipped), each of `kind`.
///
/// # Errors
///
/// The line and what is wrong with it.
pub(crate) fn parse_fixtures(
    pack: &str,
    kind: FixtureKind,
    src: &str,
) -> Result<Vec<FixtureCase>, String> {
    parse_fixture_file(pack, kind.name(), FileKind::Of(kind), src)
}

/// Read a fixture file's cases, their kinds as `file` says.
///
/// # Errors
///
/// The line and what is wrong with it.
pub(crate) fn parse_fixture_file(
    pack: &str,
    label: &str,
    file: FileKind,
    src: &str,
) -> Result<Vec<FixtureCase>, String> {
    let mut cases = Vec::new();
    for (index, line) in src.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let what = format!("{pack}/{label}.jsonl:{}", index.saturating_add(1));
        let v = json::parse(line).map_err(|e| format!("{what}: {}", e.name()))?;
        let name = v
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{what}: missing name"))?
            .to_owned();
        let steps = match v.get("steps") {
            None => Vec::new(),
            Some(Value::Array(items)) => items
                .iter()
                .map(|s| parse_call(s, &what))
                .collect::<Result<Vec<_>, _>>()?,
            Some(_) => return Err(format!("{what}: steps is not an array")),
        };
        let call = parse_call(
            v.get("call")
                .ok_or_else(|| format!("{what}: missing call"))?,
            &what,
        )?;
        let expect = match v.get("expect") {
            None => None,
            Some(e) => Some(
                e.as_str()
                    .ok_or_else(|| format!("{what}: expect is not a string"))?,
            ),
        };
        let (kind, expect) = file.decide(expect, &what)?;
        cases.push(FixtureCase {
            pack: pack.to_owned(),
            kind,
            name,
            steps,
            call,
            approve: str_list(v.get("approve")),
            packs: str_list(v.get("packs")),
            secrets_flagged: matches!(v.get("secrets_flagged"), Some(Value::Bool(true))),
            expect,
        });
    }
    Ok(cases)
}

/// Every built-in pack's fixture cases.
///
/// # Errors
///
/// A malformed embedded fixture (never; tested).
pub(crate) fn builtin_fixtures() -> Result<Vec<FixtureCase>, String> {
    let mut all = Vec::new();
    for pack in &PACKS {
        for (kind, src) in [
            (FixtureKind::Allow, pack.allow),
            (FixtureKind::Deny, pack.deny),
            (FixtureKind::Unknown, pack.unknown),
        ] {
            all.extend(parse_fixtures(pack.name, kind, src)?);
        }
    }
    Ok(all)
}

/// The outcome class of a decision: `allow`, `ask`, `deny` or `unknown`.
pub(crate) const fn outcome_class(outcome: &Outcome) -> &'static str {
    match outcome {
        Outcome::Allow => "allow",
        Outcome::Ask(_) => "ask",
        Outcome::Deny(_) => "deny",
        Outcome::Unknown(_) => "unknown",
    }
}

/// Evaluate `call` on `trajectory` under `ir`: the outcome and, for an
/// allowed or asked call, what it owes.
pub(crate) fn decide_call(
    ir: &PolicyIr,
    trajectory: &Trajectory,
    sanitize: SanitizeContext,
    call: &FixtureCall,
    approve: &[String],
) -> Result<redeye_core::eval::Decision, String> {
    let digest = ir
        .digest()
        .map_err(|e| format!("policy digest refused: {e:?}"))?;
    let views = crate::mcp_proxy::arg_views(&call.args);
    let arguments = crate::mcp_proxy::call_arguments(&call.args, &views);
    let probe = Call {
        tool: call.tool.as_str(),
        arguments: &arguments,
    };
    let action = probe.digest().ok();
    let approvals: Vec<Approval> = match action {
        Some(action) => approve
            .iter()
            .filter_map(|mark| Name::new(mark).ok())
            .map(|mark| Approval {
                mark,
                action,
                origin: ValueOrigin::HumanTransition,
            })
            .collect(),
        None => Vec::new(),
    };
    let evidence = Evidence {
        policy: digest,
        forwarded: &[],
        approvals: &approvals,
        annotation: None,
        sanitize: Some(sanitize),
    };
    Ok(evaluate(ir, &digest, trajectory, &probe, &evidence))
}

/// A watch-mode step: whatever its verdict, the call ran; its result delta
/// is admitted, its effects reserved, and completed when it succeeded.
pub(crate) fn apply_step(
    ir: &PolicyIr,
    trajectory: &mut Trajectory,
    sanitize: &mut SanitizeContext,
    step: &FixtureCall,
) -> Result<(), String> {
    let decision = decide_call(ir, trajectory, *sanitize, step, &[])?;
    trajectory.admit_result(&decision.obligations.result);
    if decision.obligations.sanitized {
        sanitize.sanitized_calls_used = sanitize.sanitized_calls_used.saturating_add(1);
    }
    if trajectory.reserve(&decision.obligations.effects).is_err() {
        return Err("step effects past the bound".to_owned());
    }
    if step.ok {
        trajectory.complete(&decision.obligations.effects);
    }
    Ok(())
}

/// One simulated case's result.
#[derive(Clone, Debug)]
pub(crate) struct CaseResult {
    pub case: FixtureCase,
    pub got: String,
    pub detail: String,
    pub pass: bool,
}

/// Run `case` against `ir`.
pub(crate) fn simulate_case(ir: &PolicyIr, case: &FixtureCase) -> CaseResult {
    let mut trajectory = Trajectory::root(ir);
    let mut sanitize = SanitizeContext {
        confidentiality: Confidentiality::Public,
        secrets_flagged: case.secrets_flagged,
        sanitized_calls_used: 0,
    };
    if case.secrets_flagged {
        sanitize.confidentiality = Confidentiality::Secret;
    }
    for step in &case.steps {
        if let Err(e) = apply_step(ir, &mut trajectory, &mut sanitize, step) {
            return CaseResult {
                case: case.clone(),
                got: "error".to_owned(),
                detail: e,
                pass: false,
            };
        }
    }
    match decide_call(ir, &trajectory, sanitize, &case.call, &case.approve) {
        Ok(decision) => {
            let got = outcome_class(&decision.outcome).to_owned();
            let detail = match &decision.outcome {
                Outcome::Allow => "allowed".to_owned(),
                Outcome::Ask(marks) => {
                    let names: Vec<&str> = marks.iter().map(Name::as_str).collect();
                    format!("asks [{}]", names.join(", "))
                }
                Outcome::Deny(reason) => reason.name().to_owned(),
                Outcome::Unknown(reason) => reason.name().to_owned(),
            };
            CaseResult {
                pass: got == case.expect,
                case: case.clone(),
                got,
                detail,
            }
        }
        Err(e) => CaseResult {
            case: case.clone(),
            got: "error".to_owned(),
            detail: e,
            pass: false,
        },
    }
}

/// The policy a built-in case runs against: the base, its own pack and the
/// packs it names.
///
/// # Errors
///
/// As [`compose`].
pub(crate) fn case_policy(case: &FixtureCase) -> Result<PolicyIr, String> {
    let mut packs: Vec<&str> = vec![case.pack.as_str()];
    for extra in &case.packs {
        if !packs.contains(&extra.as_str()) {
            packs.push(extra.as_str());
        }
    }
    compose(&packs, &[]).map(|c| c.ir)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "a test reports by panicking"
)]
mod tests {
    use super::*;

    #[test]
    fn every_manifest_names_its_pack_and_every_contract_its_manifest() {
        let base = base_ir().unwrap();
        for pack in &PACKS {
            let manifest = parse_manifest(pack.manifest).unwrap();
            assert_eq!(manifest.name, pack.name);
            assert_eq!(manifest.server, pack.name);
            let contracts = pack_contracts(&base, pack).unwrap();
            assert!(!contracts.is_empty(), "{}", pack.name);
            for contract in &contracts {
                let leaf = contract
                    .tool
                    .as_str()
                    .strip_prefix(&format!("mcp/{}/", manifest.server))
                    .unwrap_or_else(|| panic!("{} outside its server", contract.tool.as_str()));
                assert!(
                    manifest.tools.iter().any(|(t, _)| t == leaf),
                    "{}: {leaf} not in its manifest",
                    pack.name
                );
            }
        }
    }

    #[test]
    fn all_packs_compose_and_read_back_canonically() {
        let names: Vec<&str> = PACKS.iter().map(|p| p.name).collect();
        let composed = compose(&names, &[]).unwrap();
        assert!(composed.ir.wildcard.is_some());
        assert_eq!(composed.ir.unlocking_annotators().len(), 0);
        // Emitting the composed IR again gives the same text.
        let again = emit_toml(&composed.ir).unwrap();
        assert!(composed.toml.ends_with(&again));
        assert!(composed.toml.len() < redeye_core::bounds::POLICY_SOURCE_BYTES_MAX);
    }

    #[test]
    fn a_repeated_pack_or_overlapping_contract_is_refused() {
        assert!(
            compose(&["github", "github"], &[])
                .unwrap_err()
                .contains("twice")
        );
        assert!(
            compose(&["nope"], &[])
                .unwrap_err()
                .contains("unknown pack")
        );
        let base = base_ir().unwrap();
        let dup = pack_contracts(&base, find_pack("fetch").unwrap()).unwrap();
        let err = compose(&["fetch"], &dup).unwrap_err();
        assert!(err.contains("duplicate or overlapping"), "{err}");
    }

    #[test]
    fn every_builtin_fixture_passes_against_its_packs() {
        let cases = builtin_fixtures().unwrap();
        assert!(cases.len() >= 7 * 3);
        for case in &cases {
            let ir = case_policy(case).unwrap();
            let result = simulate_case(&ir, case);
            assert!(
                result.pass,
                "{}/{} `{}`: expected {} got {} ({})",
                case.pack,
                case.kind.name(),
                case.name,
                case.expect,
                result.got,
                result.detail
            );
        }
    }
}
