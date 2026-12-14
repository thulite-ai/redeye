//! `OpenAPPA` import: a policy file in, the IR and a report out, or every
//! refusal by name.
//!
//! # The supported profile, `appa-static-v1`
//!
//! Read: `[policy]` with `version = 2` and `trust_chain` (default
//! `["suspicious", "trusted"]`, least trusted first); `[[policy.tool]]` with
//! `name` (a canonical `<family>/<namespace>/<tool>` identity, `mcp`,
//! `host` or `agent`, optionally with `(argument:pattern, ...)` selectors),
//! either static rules (`delta`, `forwards`, `requires` (`audience.contains`,
//! `trust`, `effects.contains`, `effects.excludes`, `attention`) and
//! `effects`) or an `annotator`, never both; the one `name = "*"` wildcard,
//! which names an annotator and nothing else; `[[policy.annotator]]` with
//! `name`, `ranks`, `audiences`, `marks`, `effects` and `hint`, bound to
//! Redeye's own `AnnotateV1` adapter, an omitted permit kept apart from an
//! empty one; `description` and `tags`, which are kept out of the IR and
//! listed in the report.
//!
//! This is a subset with no semantic extension of its own:
//! a static rule beside an annotator is the load error `OpenAPPA` documents
//! (`rules-with-annotator`), never a restriction met into the answers. Its
//! one documented divergence fails closed: a selector meeting an argument
//! that is neither a string nor an array of strings refuses the call
//! (`flow-argument-schema`), where the reference reads a non-match. The
//! evaluator's tests hold `OpenAPPA`'s documented text, read 21 October
//! 2026; no upstream revision is frozen and no engine has run beside them,
//! so they are documented-semantics fixtures, not a conformance claim.
//!
//! Refused by name, never weakened: `include` and `aliases`
//! (`unsupported-extension`), `externals` and an annotator's `builtin`
//! (`external-adapter`: an external command or URL never becomes ambient
//! authority, and nothing here runs one), `parameters`
//! (`unsupported-schema`), `policy.audience`, `policy.deployment`,
//! `policy.sanitizer`, `policy.authority`, a tool's `server` and an
//! annotator's `inputs` (`unsupported-extension`), a group or provider
//! audience (`unsupported-audience`), the reserved `blocked` mark, which
//! denies with no remedy there and has no meaning here (`reserved-mark`),
//! any other policy version (`policy-version`), and any key the profile
//! does not name (`unknown-field`). A policy that needs any of them is unsupported, not
//! "compatible with warnings".
//!
//! One refusal is this profile's own rule, not a load error `OpenAPPA`
//! documents: an annotator permitted an effect that some contract's
//! `requires.effects.contains` looks for (`annotator-unlocks`, at that
//! annotator's `effects`). An answer may emit any effect its annotator is
//! permitted, and an emitted effect satisfies such a requirement, so the
//! content an annotator reads could unlock a later call. The rule only
//! refuses: no policy it accepts maps differently, and the IR's codec holds
//! it too ([`PolicyIr::unlocking_annotators`]).
//!
//! # The `appa-v2` profile ([`import_v2`])
//!
//! Everything `appa-static-v1` reads and refuses, read and refused the same
//! way, and on a static `[[policy.tool]]` contract two more keys, which
//! [`import`] keeps refusing (`unknown-field`):
//!
//! * `requires.trust_remedy = "<mark>"`: the mark whose approval of this one
//!   exact action remedies a trust below `requires.trust`. Refused without
//!   a `requires.trust` (`missing-field`, at `requires.trust`), as `blocked`
//!   (`reserved-mark`), and beside an `annotator` (`rules-with-annotator`,
//!   at `requires`).
//! * `sanitizer = { kind = "outbound_dlp_v1", target = "search_query" |
//!   "fetch_url", arguments = [...], from_audience = [...], to_audience =
//!   "public", max_calls_per_turn = N }`: one of Redeye's built-in, pure
//!   sanitizers ([`crate::sanitize`]). Every key is required but
//!   `query_arguments`: 1 to `CHECKED_ARGUMENTS_MAX` more names, each
//!   checked under the `search_query` rules whatever the `target` (a web
//!   fetch's `prompt` beside its `url`), none also in `arguments`
//!   (`bad-selector`). Any other
//!   `kind` is `external-adapter`: a command, a URL or another name never
//!   becomes a sanitizer. `arguments` is 1 to `CHECKED_ARGUMENTS_MAX` names
//!   (`import-bound` outside it), kept as a sorted set; `from_audience` is 1
//!   to `SANITIZER_FROM_AUDIENCE_MAX` entries (`empty-audience`,
//!   `import-bound`), never `public`, a group, a provider or an
//!   interpolation (`unsupported-audience`); `to_audience` is `public`
//!   (`unsupported-audience` otherwise); `max_calls_per_turn` is an integer
//!   from 1 to `SANITIZER_CALLS_PER_TURN_MAX` (`import-bound`), never
//!   unbounded by default. Refused beside an `annotator`
//!   (`rules-with-annotator`), and on a contract whose
//!   `requires.audience.contains` does not name its `to_audience`
//!   (`missing-field`, there).
//! * `sink = "external"`: the contract is declared an external sink: its
//!   arguments reach a host outside the session, so the mandatory outbound
//!   checks ([`crate::outbound`]) read every string it carries, in every
//!   session, whatever else it requires. It only adds checks, so it may
//!   stand on any contract, an annotated one included. Any other value is
//!   `unsupported-extension`; a value that is not a string, `wrong-type`.
//!   A contract without it is classified as before (a `public` audience
//!   requirement, a `sends` effect or a sanitizer makes it external).
//!
//! `policy.sanitizer`, the external sanitizer tables, stays refused in both
//! profiles (`unsupported-extension`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::bounds::appa_v2::{SANITIZER_CALLS_PER_TURN_MAX, SANITIZER_FROM_AUDIENCE_MAX};
use crate::bounds::sanitize::CHECKED_ARGUMENTS_MAX;
use crate::bounds::{
    ANNOTATORS_MAX, CONTRACTS_MAX, EFFECTS_MAX, HINT_CHARS_MAX, LIST_ENTRIES_MAX,
    POLICY_SOURCE_BYTES_MAX, REFUSALS_MAX, SELECTORS_MAX, TOOL_ID_BYTES_MAX, TRUST_RANKS_MAX,
};
use crate::hash::DigestBytes;

use crate::flow::{Audience, AudienceEntry, AudienceError, Rank};
use crate::ir::{
    APPA_POLICY_VERSION, Annotator, COMPILER_VERSION, Contract, Delta, PROFILE_APPA_STATIC_V1,
    PROFILE_APPA_V2, Pattern, PolicyIr, Requires, SanitizerClause, Selector,
};
use crate::name::{Name, name_set};
use crate::sanitize::{OutboundTarget, SanitizerKind};
use crate::toml::{self, Table, TomlErrorKind, Value};
use crate::wire::{DigestTag, WireError, tagged};

/// The tool `OpenAPPA` reserves for its own remedy plans.
pub const RESERVED_TOOL: &str = "appa/execute_remedy_plan";

/// The mark `OpenAPPA` reserves to deny a call outright.
pub const RESERVED_MARK: &str = "blocked";

/// Why an import refused a construct.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RefusalKind {
    /// The file did not read as the TOML subset.
    Toml(TomlErrorKind),
    /// A policy version other than 2, or none.
    PolicyVersion,
    /// An `OpenAPPA` construct the profile does not support.
    UnsupportedExtension,
    /// An external command, URL or built-in adapter.
    ExternalAdapter,
    /// A JSON Schema.
    UnsupportedSchema,
    /// A key the profile does not name.
    UnknownField,
    /// A value of the wrong type.
    WrongType,
    /// A required key is absent.
    MissingField,
    /// A trust rank the chain does not declare.
    UnknownRank,
    /// A rank declared twice.
    DuplicateRank,
    /// A group, provider or interpolated audience.
    UnsupportedAudience,
    /// `public` beside another entry, or `self` beside `internal`.
    AudienceMix,
    /// An empty audience list.
    EmptyAudience,
    /// An annotator no `[[policy.annotator]]` declares.
    UnknownAnnotator,
    /// An annotator declared twice.
    DuplicateAnnotator,
    /// A wildcard with no annotator, or with anything else.
    WildcardShape,
    /// A second wildcard.
    DuplicateWildcard,
    /// `delta`, `forwards`, `requires` or `effects` beside an `annotator`:
    /// `OpenAPPA` allows one source of contract rules, and mixing them is a
    /// load error, not a native extension.
    RulesWithAnnotator,
    /// The reserved `blocked` mark, which in `OpenAPPA` denies a call with
    /// no remedy; this profile has no such mark, and would read it as an
    /// approvable one.
    ReservedMark,
    /// The reserved remedy-plan tool.
    ReservedTool,
    /// Not a canonical `<family>/<namespace>/<tool>` identity.
    BadToolId,
    /// A malformed selector or pattern.
    BadSelector,
    /// A name that is empty, too long, or not printable ASCII.
    NameInvalid,
    /// A hint past 512 characters.
    HintTooLong,
    /// More of something than its bound.
    Bound,
    /// An annotator permitted an effect that some contract's
    /// `requires.effects.contains` looks for. An answer may emit any effect
    /// its annotator is permitted, and an emitted effect satisfies that
    /// requirement, so what the annotator reads could unlock the call. What
    /// to do: list the annotator's `effects` without the required ones. An
    /// omitted `effects` permits every effect the policy declares, the
    /// required ones among them, so an annotator that omits it must list it.
    AnnotatorUnlocks,
}

impl RefusalKind {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            RefusalKind::Toml(kind) => kind.name(),
            RefusalKind::PolicyVersion => "policy-version",
            RefusalKind::UnsupportedExtension => "unsupported-extension",
            RefusalKind::ExternalAdapter => "external-adapter",
            RefusalKind::UnsupportedSchema => "unsupported-schema",
            RefusalKind::UnknownField => "unknown-field",
            RefusalKind::WrongType => "wrong-type",
            RefusalKind::MissingField => "missing-field",
            RefusalKind::UnknownRank => "unknown-rank",
            RefusalKind::DuplicateRank => "duplicate-rank",
            RefusalKind::UnsupportedAudience => "unsupported-audience",
            RefusalKind::AudienceMix => "audience-mix",
            RefusalKind::EmptyAudience => "empty-audience",
            RefusalKind::UnknownAnnotator => "unknown-annotator",
            RefusalKind::DuplicateAnnotator => "duplicate-annotator",
            RefusalKind::WildcardShape => "wildcard-shape",
            RefusalKind::DuplicateWildcard => "duplicate-wildcard",
            RefusalKind::RulesWithAnnotator => "rules-with-annotator",
            RefusalKind::ReservedMark => "reserved-mark",
            RefusalKind::ReservedTool => "reserved-tool",
            RefusalKind::BadToolId => "bad-tool-id",
            RefusalKind::BadSelector => "bad-selector",
            RefusalKind::NameInvalid => "name-invalid",
            RefusalKind::HintTooLong => "hint-bound",
            RefusalKind::Bound => "import-bound",
            RefusalKind::AnnotatorUnlocks => "annotator-unlocks",
        }
    }
}

/// One refusal and where.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Refusal {
    /// What.
    pub kind: RefusalKind,
    /// The key path, `policy.tool[2].requires.trust`, or `line N`.
    pub path: String,
}

/// What an import read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportReport {
    /// The source bytes' digest.
    pub source: DigestBytes,
    /// The IR's digest.
    pub ir: DigestBytes,
    /// The supported profile.
    pub profile: u16,
    /// The compiler.
    pub compiler: u16,
    /// The ranks, the default chain among them.
    pub ranks: usize,
    /// Explicit contracts.
    pub contracts: usize,
    /// Explicit contracts bound to an annotator.
    pub annotated: usize,
    /// Whether a wildcard was read.
    pub wildcard: bool,
    /// Annotators.
    pub annotators: usize,
    /// Keys read and kept out of the IR: `description` and `tags`.
    pub metadata: Vec<String>,
}

/// An imported policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Imported {
    /// The IR.
    pub ir: PolicyIr,
    /// The report.
    pub report: ImportReport,
}

/// A refused import: every refusal found, up to [`REFUSALS_MAX`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportFailure {
    /// The source bytes' digest; `None` for a source refused at
    /// [`POLICY_SOURCE_BYTES_MAX`], which is judged before a byte of it is
    /// read, copied or hashed.
    pub source: Option<DigestBytes>,
    /// The refusals, in the order found.
    pub refusals: Vec<Refusal>,
    /// Whether more were found than are listed.
    pub more: bool,
}

impl ImportFailure {
    /// Whether any refusal is `kind`.
    #[must_use]
    pub fn has(&self, kind: RefusalKind) -> bool {
        self.refusals.iter().any(|refusal| refusal.kind == kind)
    }
}

struct Cx {
    refusals: Vec<Refusal>,
    more: bool,
    metadata: Vec<String>,
    chain: Vec<Name>,
    annotators: Vec<Annotator>,
    /// The table each held annotator was read from, in the same order: a
    /// table with no name is refused and not held, so an annotator's place
    /// here is not always its table's.
    annotator_tables: Vec<String>,
    /// Whether this import reads `appa-v2` ([`import_v2`]) rather than
    /// `appa-static-v1`.
    v2: bool,
}

impl Cx {
    fn refuse(&mut self, kind: RefusalKind, path: &str) {
        if self.refusals.len() < REFUSALS_MAX {
            self.refusals.push(Refusal {
                kind,
                path: String::from(path),
            });
        } else {
            self.more = true;
        }
    }

    fn string<'v>(&mut self, value: &'v Value, path: &str) -> Option<&'v str> {
        if let Value::Str(text) = value {
            Some(text)
        } else {
            self.refuse(RefusalKind::WrongType, path);
            None
        }
    }

    fn strings<'v>(&mut self, value: &'v Value, path: &str) -> Option<Vec<&'v str>> {
        let Value::Array(items) = value else {
            self.refuse(RefusalKind::WrongType, path);
            return None;
        };
        if items.len() > LIST_ENTRIES_MAX {
            self.refuse(RefusalKind::Bound, path);
            return None;
        }
        let mut out = Vec::with_capacity(items.len());
        for (index, item) in items.iter().enumerate() {
            out.push(self.string(item, &format!("{path}[{index}]"))?);
        }
        Some(out)
    }

    fn name(&mut self, text: &str, path: &str) -> Option<Name> {
        let name = Name::new(text).ok();
        if name.is_none() {
            self.refuse(RefusalKind::NameInvalid, path);
        }
        name
    }

    fn names(&mut self, value: &Value, path: &str) -> Option<Vec<Name>> {
        let texts = self.strings(value, path)?;
        let mut names = Vec::with_capacity(texts.len());
        for (index, text) in texts.iter().enumerate() {
            names.push(self.name(text, &format!("{path}[{index}]"))?);
        }
        name_set(names, LIST_ENTRIES_MAX).ok()
    }

    /// Attention marks: names, the reserved `blocked` refused by name.
    fn marks(&mut self, value: &Value, path: &str) -> Option<Vec<Name>> {
        let names = self.names(value, path)?;
        let mut reserved = false;
        if let Value::Array(items) = value {
            for (index, item) in items.iter().enumerate() {
                if matches!(item, Value::Str(text) if text.as_str() == RESERVED_MARK) {
                    self.refuse(RefusalKind::ReservedMark, &format!("{path}[{index}]"));
                    reserved = true;
                }
            }
        }
        (!reserved).then_some(names)
    }

    fn rank(&mut self, text: &str, path: &str) -> Option<Rank> {
        let index = self.chain.iter().position(|rank| rank.as_str() == text);
        let rank = index.and_then(|index| u8::try_from(index).ok()).map(Rank);
        if rank.is_none() {
            self.refuse(RefusalKind::UnknownRank, path);
        }
        rank
    }

    fn entry(&mut self, text: &str, path: &str) -> Option<AudienceEntry> {
        match text {
            "public" => Some(AudienceEntry::Public),
            "internal" => Some(AudienceEntry::Internal),
            "self" => Some(AudienceEntry::SelfOnly),
            _ if text.starts_with('@') || text.contains('$') => {
                self.refuse(RefusalKind::UnsupportedAudience, path);
                None
            }
            _ => self.name(text, path).map(AudienceEntry::Reader),
        }
    }

    fn entries(&mut self, value: &Value, path: &str) -> Option<Vec<AudienceEntry>> {
        let texts = self.strings(value, path)?;
        let mut entries = Vec::with_capacity(texts.len());
        for (index, text) in texts.iter().enumerate() {
            entries.push(self.entry(text, &format!("{path}[{index}]"))?);
        }
        Some(entries)
    }

    fn audience(&mut self, value: &Value, path: &str) -> Option<Audience> {
        let entries = self.entries(value, path)?;
        match Audience::from_entries(&entries) {
            Ok(audience) => Some(audience),
            Err(AudienceError::Mixed) => {
                self.refuse(RefusalKind::AudienceMix, path);
                None
            }
            Err(AudienceError::Empty) => {
                self.refuse(RefusalKind::EmptyAudience, path);
                None
            }
            Err(AudienceError::Bound) => {
                self.refuse(RefusalKind::Bound, path);
                None
            }
        }
    }

    fn table<'v>(&mut self, value: &'v Value, path: &str) -> Option<&'v Table> {
        if let Value::Table(table) = value {
            Some(table)
        } else {
            self.refuse(RefusalKind::WrongType, path);
            None
        }
    }

    fn delta(&mut self, value: &Value, path: &str) -> Delta {
        let mut delta = Delta::default();
        let Some(table) = self.table(value, path) else {
            return delta;
        };
        for (key, value) in &table.entries {
            let here = format!("{path}.{key}");
            match key.as_str() {
                "audience" => delta.audience = self.audience(value, &here),
                "trust" => {
                    delta.trust = self
                        .string(value, &here)
                        .and_then(|text| self.rank(text, &here));
                }
                _ => self.refuse(RefusalKind::UnknownField, &here),
            }
        }
        delta
    }

    fn requires(&mut self, value: &Value, path: &str) -> Requires {
        let mut requires = Requires::default();
        let Some(table) = self.table(value, path) else {
            return requires;
        };
        if self.v2 && table.get("trust_remedy").is_some() && table.get("trust").is_none() {
            // A remedy for a trust requirement there is not.
            self.refuse(RefusalKind::MissingField, &format!("{path}.trust"));
        }
        for (key, value) in &table.entries {
            let here = format!("{path}.{key}");
            match key.as_str() {
                "audience" => {
                    let Some(inner) = self.table(value, &here) else {
                        continue;
                    };
                    for (key, value) in &inner.entries {
                        let deeper = format!("{here}.{key}");
                        if key == "contains" {
                            requires.audience = self.entries(value, &deeper).unwrap_or_default();
                        } else {
                            self.refuse(RefusalKind::UnknownField, &deeper);
                        }
                    }
                }
                "trust" => {
                    requires.trust = self
                        .string(value, &here)
                        .and_then(|text| self.rank(text, &here));
                }
                "effects" => {
                    let Some(inner) = self.table(value, &here) else {
                        continue;
                    };
                    for (key, value) in &inner.entries {
                        let deeper = format!("{here}.{key}");
                        match key.as_str() {
                            "contains" => {
                                requires.effects_contains =
                                    self.names(value, &deeper).unwrap_or_default();
                            }
                            "excludes" => {
                                requires.effects_excludes =
                                    self.names(value, &deeper).unwrap_or_default();
                            }
                            _ => self.refuse(RefusalKind::UnknownField, &deeper),
                        }
                    }
                }
                "attention" => requires.attention = self.marks(value, &here).unwrap_or_default(),
                "trust_remedy" if self.v2 => requires.trust_remedy = self.remedy(value, &here),
                _ => self.refuse(RefusalKind::UnknownField, &here),
            }
        }
        requires
    }

    /// A trust remedy: one attention mark, never the reserved `blocked`.
    fn remedy(&mut self, value: &Value, path: &str) -> Option<Name> {
        let text = self.string(value, path)?;
        if text == RESERVED_MARK {
            self.refuse(RefusalKind::ReservedMark, path);
            return None;
        }
        self.name(text, path)
    }

    /// A sanitizer's argument-name list: 1 to `CHECKED_ARGUMENTS_MAX` names
    /// (`import-bound` outside it), kept as a sorted set.
    fn checked_names(&mut self, value: &Value, path: &str) -> Option<Vec<Name>> {
        self.names(value, path).and_then(|names| {
            if names.is_empty() || names.len() > CHECKED_ARGUMENTS_MAX {
                self.refuse(RefusalKind::Bound, path);
                None
            } else {
                Some(names)
            }
        })
    }

    /// A `sanitizer` clause: every key required, each refused by name.
    fn sanitizer(&mut self, value: &Value, path: &str) -> Option<SanitizerClause> {
        let table = self.table(value, path)?;
        let mut kind = None;
        let mut target = None;
        let mut arguments = None;
        let mut query_arguments: Option<Vec<Name>> = None;
        let mut query_refused = false;
        let mut from_audience = None;
        let mut to_audience = None;
        let mut max_calls_per_turn = None;
        for (key, value) in &table.entries {
            let here = format!("{path}.{key}");
            match key.as_str() {
                "kind" => {
                    // The closed set by name; anything else (a command, a
                    // URL, another adapter) is an external one, refused.
                    kind = self.string(value, &here).and_then(|text| {
                        let found = SanitizerKind::ALL
                            .into_iter()
                            .find(|kind| kind.name() == text);
                        if found.is_none() {
                            self.refuse(RefusalKind::ExternalAdapter, &here);
                        }
                        found
                    });
                }
                "target" => {
                    target = self.string(value, &here).and_then(|text| {
                        let found = OutboundTarget::ALL
                            .into_iter()
                            .find(|target| target.name() == text);
                        if found.is_none() {
                            self.refuse(RefusalKind::UnsupportedExtension, &here);
                        }
                        found
                    });
                }
                "arguments" => arguments = self.checked_names(value, &here),
                "query_arguments" => {
                    query_arguments = self.checked_names(value, &here);
                    query_refused = query_arguments.is_none();
                }
                "from_audience" => from_audience = self.crossing_entries(value, &here),
                "to_audience" => {
                    to_audience = self.string(value, &here).and_then(|text| {
                        if text == "public" {
                            Some(AudienceEntry::Public)
                        } else {
                            self.refuse(RefusalKind::UnsupportedAudience, &here);
                            None
                        }
                    });
                }
                "max_calls_per_turn" => {
                    max_calls_per_turn = if let Value::Int(count) = value {
                        let count = u16::try_from(*count)
                            .ok()
                            .filter(|count| (1..=SANITIZER_CALLS_PER_TURN_MAX).contains(count));
                        if count.is_none() {
                            self.refuse(RefusalKind::Bound, &here);
                        }
                        count
                    } else {
                        self.refuse(RefusalKind::WrongType, &here);
                        None
                    };
                }
                _ => self.refuse(RefusalKind::UnknownField, &here),
            }
        }
        for (key, read) in [
            ("kind", kind.is_some()),
            ("target", target.is_some()),
            ("arguments", arguments.is_some()),
            ("from_audience", from_audience.is_some()),
            ("to_audience", to_audience.is_some()),
            ("max_calls_per_turn", max_calls_per_turn.is_some()),
        ] {
            if !read && table.get(key).is_none() {
                self.refuse(RefusalKind::MissingField, &format!("{path}.{key}"));
            }
        }
        let arguments = arguments?;
        if query_refused {
            return None;
        }
        let query_arguments = query_arguments.unwrap_or_default();
        if query_arguments.iter().any(|name| arguments.contains(name)) {
            self.refuse(RefusalKind::BadSelector, &format!("{path}.query_arguments"));
            return None;
        }
        Some(SanitizerClause {
            kind: kind?,
            target: target?,
            arguments,
            query_arguments,
            from_audience: from_audience?,
            to_audience: to_audience?,
            max_calls_per_turn: max_calls_per_turn?,
        })
    }

    /// A clause's `from_audience`: 1 to `SANITIZER_FROM_AUDIENCE_MAX`
    /// entries, never `public`, kept sorted and once each.
    fn crossing_entries(&mut self, value: &Value, path: &str) -> Option<Vec<AudienceEntry>> {
        let mut entries = self.entries(value, path)?;
        if let Some(index) = entries
            .iter()
            .position(|entry| *entry == AudienceEntry::Public)
        {
            self.refuse(
                RefusalKind::UnsupportedAudience,
                &format!("{path}[{index}]"),
            );
            return None;
        }
        entries.sort_unstable();
        entries.dedup();
        if entries.is_empty() {
            self.refuse(RefusalKind::EmptyAudience, path);
            return None;
        }
        if entries.len() > SANITIZER_FROM_AUDIENCE_MAX {
            self.refuse(RefusalKind::Bound, path);
            return None;
        }
        Some(entries)
    }

    fn annotator(&mut self, table: &Table, path: &str) {
        let mut named: Option<Name> = None;
        // An omitted permit stays `None`: it is not the empty list.
        let mut ranks: Option<Vec<Rank>> = None;
        let mut audiences = None;
        let mut marks = None;
        let mut effects = None;
        let mut hint = String::new();
        for (key, value) in &table.entries {
            let here = format!("{path}.{key}");
            match key.as_str() {
                "name" => {
                    if let Some(name) = self
                        .string(value, &here)
                        .and_then(|text| self.name(text, &here))
                    {
                        if self.annotators.iter().any(|held| held.name == name) {
                            self.refuse(RefusalKind::DuplicateAnnotator, &here);
                        }
                        named = Some(name);
                    }
                }
                "builtin" => self.refuse(RefusalKind::ExternalAdapter, &here),
                "inputs" => self.refuse(RefusalKind::UnsupportedExtension, &here),
                "ranks" => {
                    let texts = self.strings(value, &here).unwrap_or_default();
                    let mut listed = Vec::with_capacity(texts.len());
                    for (index, text) in texts.iter().enumerate() {
                        if let Some(rank) = self.rank(text, &format!("{here}[{index}]")) {
                            listed.push(rank);
                        }
                    }
                    listed.sort_unstable();
                    listed.dedup();
                    ranks = Some(listed);
                }
                "audiences" => audiences = Some(self.entries(value, &here).unwrap_or_default()),
                "marks" => marks = Some(self.marks(value, &here).unwrap_or_default()),
                "effects" => effects = Some(self.names(value, &here).unwrap_or_default()),
                "hint" => {
                    if let Some(text) = self.string(value, &here) {
                        if text.chars().count() > HINT_CHARS_MAX {
                            self.refuse(RefusalKind::HintTooLong, &here);
                        } else {
                            hint = String::from(text);
                        }
                    }
                }
                _ => self.refuse(RefusalKind::UnknownField, &here),
            }
        }
        let Some(name) = named else {
            self.refuse(RefusalKind::MissingField, &format!("{path}.name"));
            return;
        };
        self.annotators.push(Annotator {
            name,
            ranks,
            audiences,
            marks,
            effects,
            hint,
        });
        self.annotator_tables.push(String::from(path));
    }

    fn annotator_index(&mut self, value: &Value, path: &str) -> Option<u16> {
        let text = self.string(value, path)?;
        let index = self
            .annotators
            .iter()
            .position(|annotator| annotator.name.as_str() == text);
        let index = index.and_then(|index| u16::try_from(index).ok());
        if index.is_none() {
            self.refuse(RefusalKind::UnknownAnnotator, path);
        }
        index
    }
}

/// Parse a tool's `name`: its canonical identity and its selectors.
///
/// # Errors
///
/// [`RefusalKind::ReservedTool`], [`RefusalKind::BadToolId`],
/// [`RefusalKind::BadSelector`] or [`RefusalKind::Bound`].
pub fn parse_tool_name(text: &str) -> Result<(Name, Vec<Selector>), RefusalKind> {
    let (id, selectors) = match text.find('(') {
        Some(open) => {
            let (id, rest) = text.split_at(open);
            let inner = rest
                .strip_prefix('(')
                .and_then(|rest| rest.strip_suffix(')'))
                .ok_or(RefusalKind::BadSelector)?;
            (id, Some(inner))
        }
        None => (text, None),
    };
    if id == RESERVED_TOOL {
        return Err(RefusalKind::ReservedTool);
    }
    if id.len() > TOOL_ID_BYTES_MAX {
        return Err(RefusalKind::Bound);
    }
    let parts: Vec<&str> = id.split('/').collect();
    let well_formed = parts.len() == 3
        && matches!(parts.first().copied(), Some("mcp" | "host" | "agent"))
        && parts.iter().all(|part| {
            !part.is_empty()
                && part.bytes().all(|byte| {
                    byte.is_ascii_graphic()
                        && !matches!(byte, b'(' | b')' | b',' | b':' | b'*' | b'\\')
                })
        });
    if !well_formed {
        return Err(RefusalKind::BadToolId);
    }
    let tool = Name::bounded(id, TOOL_ID_BYTES_MAX).map_err(|_| RefusalKind::BadToolId)?;
    let Some(inner) = selectors else {
        return Ok((tool, Vec::new()));
    };
    let mut pieces: Vec<String> = Vec::new();
    let mut piece = String::new();
    let mut escaped = false;
    for ch in inner.chars() {
        if escaped {
            piece.push(ch);
            escaped = false;
        } else if ch == '\\' {
            piece.push(ch);
            escaped = true;
        } else if ch == ',' {
            pieces.push(core::mem::take(&mut piece));
        } else {
            piece.push(ch);
        }
    }
    pieces.push(piece);
    if pieces.len() > SELECTORS_MAX {
        return Err(RefusalKind::Bound);
    }
    let mut out: Vec<Selector> = Vec::with_capacity(pieces.len());
    for piece in &pieces {
        let (argument, pattern) = piece.split_once(':').ok_or(RefusalKind::BadSelector)?;
        let argument = Name::new(argument.trim()).map_err(|_| RefusalKind::BadSelector)?;
        if out.iter().any(|held| held.argument == argument) {
            return Err(RefusalKind::BadSelector);
        }
        let pattern = Pattern::parse(pattern).map_err(|error| match error {
            WireError::Bound => RefusalKind::Bound,
            _ => RefusalKind::BadSelector,
        })?;
        out.push(Selector { argument, pattern });
    }
    Ok((tool, out))
}

fn default_chain() -> Vec<Name> {
    ["suspicious", "trusted"]
        .iter()
        .filter_map(|rank| Name::new(rank).ok())
        .collect()
}

fn read_chain(cx: &mut Cx, value: &Value) {
    let path = "policy.trust_chain";
    let Value::Array(items) = value else {
        cx.refuse(RefusalKind::WrongType, path);
        return;
    };
    if items.len() > TRUST_RANKS_MAX {
        cx.refuse(RefusalKind::Bound, path);
        return;
    }
    if items.is_empty() {
        cx.refuse(RefusalKind::WrongType, path);
        return;
    }
    let mut chain: Vec<Name> = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let here = format!("{path}[{index}]");
        let Some(name) = cx.string(item, &here).and_then(|text| cx.name(text, &here)) else {
            return;
        };
        if chain.contains(&name) {
            cx.refuse(RefusalKind::DuplicateRank, &here);
            return;
        }
        chain.push(name);
    }
    cx.chain = chain;
}

/// The wildcard as read so far: whether one was seen, and its annotator.
#[derive(Default)]
struct Wildcard {
    seen: bool,
    annotator: Option<u16>,
}

fn read_tool(cx: &mut Cx, table: &Table, path: &str, wildcard: &mut Wildcard) -> Option<Contract> {
    let Some(name_value) = table.get("name") else {
        cx.refuse(RefusalKind::MissingField, &format!("{path}.name"));
        return None;
    };
    let name_path = format!("{path}.name");
    let name = cx.string(name_value, &name_path)?;
    if name == "*" {
        let mut annotator = None;
        for (key, value) in &table.entries {
            let here = format!("{path}.{key}");
            match key.as_str() {
                "name" => {}
                "annotator" => annotator = cx.annotator_index(value, &here),
                _ => cx.refuse(RefusalKind::WildcardShape, &here),
            }
        }
        if table.get("annotator").is_none() {
            cx.refuse(RefusalKind::WildcardShape, path);
        }
        if wildcard.seen {
            cx.refuse(RefusalKind::DuplicateWildcard, path);
        }
        wildcard.seen = true;
        wildcard.annotator = annotator;
        return None;
    }
    let (tool, selectors) = match parse_tool_name(name) {
        Ok(parsed) => parsed,
        Err(kind) => {
            cx.refuse(kind, &name_path);
            return None;
        }
    };
    let mut contract = Contract {
        tool,
        selectors,
        delta: Delta::default(),
        forwards: Delta::default(),
        requires: Requires::default(),
        effects: Vec::new(),
        annotator: None,
        sanitizer: None,
        external: false,
    };
    let annotated = table.get("annotator").is_some();
    for (key, value) in &table.entries {
        let here = format!("{path}.{key}");
        match key.as_str() {
            "name" => {}
            "description" => {
                if cx.string(value, &here).is_some() {
                    cx.metadata.push(here);
                }
            }
            "tags" => {
                if cx.strings(value, &here).is_some() {
                    cx.metadata.push(here);
                }
            }
            "server" => cx.refuse(RefusalKind::UnsupportedExtension, &here),
            "parameters" => cx.refuse(RefusalKind::UnsupportedSchema, &here),
            "annotator" => contract.annotator = cx.annotator_index(value, &here),
            // One source of rules: beside an annotator each static rule is
            // refused at its own key, never met into the answers.
            "delta" | "forwards" | "requires" | "effects" if annotated => {
                cx.refuse(RefusalKind::RulesWithAnnotator, &here);
            }
            // appa-v2: a model's answer never has or grants a sanitizer.
            "sanitizer" if cx.v2 && annotated => {
                cx.refuse(RefusalKind::RulesWithAnnotator, &here);
            }
            "delta" => contract.delta = cx.delta(value, &here),
            "forwards" => contract.forwards = cx.delta(value, &here),
            "requires" => contract.requires = cx.requires(value, &here),
            "effects" => contract.effects = cx.names(value, &here).unwrap_or_default(),
            "sanitizer" if cx.v2 => contract.sanitizer = cx.sanitizer(value, &here),
            "sink" if cx.v2 => match cx.string(value, &here) {
                Some("external") => contract.external = true,
                Some(_) => cx.refuse(RefusalKind::UnsupportedExtension, &here),
                None => {}
            },
            _ => cx.refuse(RefusalKind::UnknownField, &here),
        }
    }
    // A sanitizer meets one requirement the contract names; a clause with
    // no such requirement is a mistake, not a no-op.
    if let Some(clause) = &contract.sanitizer
        && !contract.requires.audience.contains(&clause.to_audience)
    {
        cx.refuse(
            RefusalKind::MissingField,
            &format!("{path}.requires.audience.contains"),
        );
    }
    Some(contract)
}

fn read_policy(cx: &mut Cx, policy: &Table) -> (Vec<Contract>, Option<u16>) {
    match policy.get("version") {
        Some(Value::Int(APPA_POLICY_VERSION)) => {}
        _ => cx.refuse(RefusalKind::PolicyVersion, "policy.version"),
    }
    if let Some(value) = policy.get("trust_chain") {
        read_chain(cx, value);
    }
    for (key, _) in &policy.entries {
        let here = format!("policy.{key}");
        match key.as_str() {
            "version" | "trust_chain" | "tool" | "annotator" => {}
            "audience" | "deployment" | "sanitizer" | "authority" => {
                cx.refuse(RefusalKind::UnsupportedExtension, &here);
            }
            _ => cx.refuse(RefusalKind::UnknownField, &here),
        }
    }
    if let Some(value) = policy.get("annotator") {
        match value {
            Value::Tables(tables) if tables.len() <= ANNOTATORS_MAX => {
                for (index, table) in tables.iter().enumerate() {
                    cx.annotator(table, &format!("policy.annotator[{index}]"));
                }
            }
            Value::Tables(_) => cx.refuse(RefusalKind::Bound, "policy.annotator"),
            _ => cx.refuse(RefusalKind::WrongType, "policy.annotator"),
        }
    }
    let mut contracts = Vec::new();
    let mut wildcard = Wildcard::default();
    if let Some(value) = policy.get("tool") {
        match value {
            Value::Tables(tables) if tables.len() <= CONTRACTS_MAX => {
                for (index, table) in tables.iter().enumerate() {
                    let path = format!("policy.tool[{index}]");
                    if let Some(contract) = read_tool(cx, table, &path, &mut wildcard) {
                        contracts.push(contract);
                    }
                }
            }
            Value::Tables(_) => cx.refuse(RefusalKind::Bound, "policy.tool"),
            _ => cx.refuse(RefusalKind::WrongType, "policy.tool"),
        }
    }
    (contracts, wildcard.annotator)
}

/// Import an `OpenAPPA` policy file under `appa-static-v1`.
///
/// # Errors
///
/// An [`ImportFailure`] listing every refusal found.
pub fn import(src: &[u8]) -> Result<Imported, ImportFailure> {
    import_as(src, false)
}

/// Import an `OpenAPPA` policy file under `appa-v2`: `appa-static-v1`, and
/// a static contract's `requires.trust_remedy` and `sanitizer` (the module
/// doc). Its IR is [`PROFILE_APPA_V2`]'s. Dormant: no build imports a
/// policy this way.
///
/// # Errors
///
/// An [`ImportFailure`] listing every refusal found.
pub fn import_v2(src: &[u8]) -> Result<Imported, ImportFailure> {
    import_as(src, true)
}

const fn profile(v2: bool) -> u16 {
    if v2 {
        PROFILE_APPA_V2
    } else {
        PROFILE_APPA_STATIC_V1
    }
}

fn import_as(src: &[u8], v2: bool) -> Result<Imported, ImportFailure> {
    // The bound first, before anything is copied or hashed: the work an
    // oversized input costs is this comparison.
    if src.len() > POLICY_SOURCE_BYTES_MAX {
        return Err(ImportFailure {
            source: None,
            refusals: alloc::vec![Refusal {
                kind: RefusalKind::Toml(TomlErrorKind::TooLarge),
                path: String::from("line 0"),
            }],
            more: false,
        });
    }
    let source = tagged(DigestTag::PolicySource, src);
    let fail = |refusals: Vec<Refusal>, more: bool| ImportFailure {
        source: Some(source),
        refusals,
        more,
    };
    let root = match toml::parse(src) {
        Ok(root) => root,
        Err(error) => {
            return Err(fail(
                alloc::vec![Refusal {
                    kind: RefusalKind::Toml(error.kind),
                    path: format!("line {}", error.line),
                }],
                false,
            ));
        }
    };
    let mut cx = Cx {
        refusals: Vec::new(),
        more: false,
        metadata: Vec::new(),
        chain: default_chain(),
        annotators: Vec::new(),
        annotator_tables: Vec::new(),
        v2,
    };
    let mut read = None;
    for (key, value) in &root.entries {
        match key.as_str() {
            "policy" => {
                if let Some(policy) = cx.table(value, "policy") {
                    read = Some(read_policy(&mut cx, policy));
                }
            }
            "include" | "aliases" => cx.refuse(RefusalKind::UnsupportedExtension, key),
            "externals" => cx.refuse(RefusalKind::ExternalAdapter, key),
            _ => cx.refuse(RefusalKind::UnknownField, key),
        }
    }
    let Some((contracts, wildcard)) = read else {
        if root.get("policy").is_none() {
            cx.refuse(RefusalKind::MissingField, "policy");
        }
        return Err(fail(cx.refusals, cx.more));
    };
    let ir = PolicyIr {
        profile: profile(v2),
        compiler: COMPILER_VERSION,
        source,
        trust_chain: core::mem::take(&mut cx.chain),
        annotators: core::mem::take(&mut cx.annotators),
        contracts,
        wildcard,
    };
    if ir.effect_names().len() > EFFECTS_MAX {
        cx.refuse(RefusalKind::Bound, "policy.tool.effects");
    }
    // No annotator may be permitted an effect that a contract requires: one
    // refusal for each that is, at the table it was declared in.
    for (index, _) in ir.unlocking_annotators() {
        let here = cx.annotator_tables.get(usize::from(index)).map_or_else(
            || format!("policy.annotator[{index}].effects"),
            |table| format!("{table}.effects"),
        );
        cx.refuse(RefusalKind::AnnotatorUnlocks, &here);
    }
    if !cx.refusals.is_empty() || cx.more {
        return Err(fail(cx.refusals, cx.more));
    }
    let Ok(digest) = ir.digest() else {
        cx.refuse(RefusalKind::Bound, "policy");
        return Err(fail(cx.refusals, cx.more));
    };
    let report = ImportReport {
        source,
        ir: digest,
        profile: ir.profile,
        compiler: ir.compiler,
        ranks: ir.trust_chain.len(),
        contracts: ir.contracts.len(),
        annotated: ir
            .contracts
            .iter()
            .filter(|c| c.annotator.is_some())
            .count(),
        wildcard: ir.wildcard.is_some(),
        annotators: ir.annotators.len(),
        metadata: cx.metadata,
    };
    Ok(Imported { ir, report })
}
