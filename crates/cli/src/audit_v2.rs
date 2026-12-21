//! The closed, zero-text `redeye-audit-v2` record.
//!
//! Every field is a number, a digest, a domain-separated BLAKE3 tag, or a
//! name from a closed vocabulary (this module's registers, or the loaded
//! policy's own trust ranks, audiences, effects and marks). No argument
//! value, URL, path, command, tool result, error message, session id or
//! unknown tool name is ever written: an unknown tool is a `tag:` of its
//! name, a session and a call are tags of their ids.
//!
//! ```text
//! schema event_seq ts_unix_ms host_kind session_tag call_tag
//! policy_digest kit_digest mode event_kind server_id tool_id
//! arg_count arg_presence_mask arg_type_mask
//! trust_before trust_after audience_before audience_after
//! reserved_effects completed_effects attention
//! verdict_code reason_code reason trigger_mask triggers
//! sanitizer_kind sanitizer_result outbound_finding network_mask
//! bytes_bucket elapsed_us
//! ```
//!
//! `--audit-schema v1` keeps the earlier record (`direction`, `tool`,
//! `verdict`, `reason` in words) for readers that need it.

use std::collections::BTreeSet;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use redeye_core::eval::{ArgValue, Argument, Outcome};
use redeye_core::flow::{Audience, Base, LabelState};
use redeye_core::hash::blake3;
use redeye_core::ir::PolicyIr;
use redeye_core::reasons::VerdictReason;

use crate::json::Value;

/// The schema name every v2 record carries.
pub(crate) const SCHEMA_V2: &str = "redeye-audit-v2";

/// Which audit record a writer emits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AuditSchema {
    /// The earlier record: words, the tool's name, the session id.
    V1,
    /// The closed zero-text record (the default).
    V2,
    /// Opt-in tamper-evident BLAKE3 hash-chained zero-text record (`redeye-audit-v3`).
    V3,
}

impl AuditSchema {
    /// Parse `--audit-schema v1|v2|v3`.
    ///
    /// # Errors
    ///
    /// A usage message for anything else.
    pub(crate) fn parse(s: &str) -> Result<Self, String> {
        match s {
            "v1" => Ok(AuditSchema::V1),
            "v2" => Ok(AuditSchema::V2),
            "v3" => Ok(AuditSchema::V3),
            other => Err(format!(
                "invalid --audit-schema `{other}` (expected v1|v2|v3)"
            )),
        }
    }

    /// Whether this schema emits closed zero-text records (`v2` or `v3`).
    pub(crate) const fn is_closed(self) -> bool {
        matches!(self, Self::V2 | Self::V3)
    }
}

/// The host a record came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HostKind {
    /// `redeye mcp-proxy` over stdio.
    McpStdio,
    /// `redeye mcp-proxy --transport http`.
    McpHttp,
    /// Claude Code hooks.
    ClaudeCode,
    /// Codex CLI hooks.
    Codex,
    /// Cursor hooks.
    Cursor,
}

impl HostKind {
    /// Its stable name.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            HostKind::McpStdio => "mcp-stdio",
            HostKind::McpHttp => "mcp-http",
            HostKind::ClaudeCode => "claude-code",
            HostKind::Codex => "codex",
            HostKind::Cursor => "cursor",
        }
    }
}

/// The argument names whose presence a record notes, by bit (bit 31: an
/// argument outside this list). A closed list: a name is never written.
pub(crate) const ARG_VOCAB: [&str; 31] = [
    "body",
    "branch",
    "channel_id",
    "command",
    "content",
    "description",
    "element",
    "file_path",
    "function",
    "headers",
    "issue_number",
    "message",
    "owner",
    "path",
    "paths",
    "pattern",
    "prompt",
    "pull_number",
    "query",
    "ref",
    "repo",
    "schema_name",
    "sql",
    "source",
    "destination",
    "text",
    "title",
    "to",
    "url",
    "content_type",
    "name",
];

/// The bit for an argument outside [`ARG_VOCAB`].
pub(crate) const ARG_OTHER_BIT: u32 = 1 << 31;

/// The bit of `name` in an argument presence mask.
pub(crate) fn arg_bit(name: &str) -> u32 {
    ARG_VOCAB
        .iter()
        .position(|known| *known == name)
        .and_then(|i| u32::try_from(i).ok())
        .map_or(ARG_OTHER_BIT, |i| 1_u32 << i)
}

/// A call's argument shape: how many, which (by [`ARG_VOCAB`] bit), and
/// what types (bit 0 a string, bit 1 strings, bit 2 anything else).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ArgShape {
    pub count: usize,
    pub presence: u32,
    pub types: u32,
}

impl ArgShape {
    /// The shape of `arguments`.
    pub(crate) fn of(arguments: &[Argument<'_>]) -> ArgShape {
        let mut shape = ArgShape {
            count: arguments.len(),
            ..ArgShape::default()
        };
        for argument in arguments {
            shape.presence |= arg_bit(argument.name);
            shape.types |= match argument.value {
                ArgValue::Str(_) => 1,
                ArgValue::Strs(_) => 2,
                ArgValue::Other(_) | ArgValue::Structured(_) => 4,
            };
        }
        shape
    }
}

/// The closed register of v2 reason codes: the evaluator's
/// ([`VerdictReason`], `0x01xx` to `0x04xx`) and the front end's own
/// (`0x05xx`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrontReason {
    FrameMalformed = 0x0501,
    FrameBatch = 0x0502,
    FrameAmbiguous = 0x0503,
    FrameOversize = 0x0504,
    FrameNonUtf8 = 0x0505,
    IdUnmatched = 0x0506,
    IdMissing = 0x0507,
    IdDuplicate = 0x0508,
    PendingOverflow = 0x0509,
    AuditRequired = 0x050A,
    ToolNamespace = 0x050B,
    ArgumentsNotObject = 0x050C,
    InspectionFlagged = 0x050D,
    InspectionUnknown = 0x050E,
    ReplyAudience = 0x050F,
    ReplySecret = 0x0510,
    ReplyUndecided = 0x0511,
    InspectionCeiling = 0x0512,
    SessionIdMissing = 0x0513,
    PolicyRefused = 0x0514,
    StateRefused = 0x0515,
    KitMissing = 0x0516,
    PrepassRefused = 0x0517,
    HookInputInvalid = 0x0518,
    ServerRequestIdInvalid = 0x0519,
    AttentionRequired = 0x051A,
    Unspecified = 0x051B,
    InspectionClean = 0x051C,
    KitRefused = 0x051D,
    HttpFraming = 0x051E,
    UpstreamRefused = 0x051F,
    ManifestRugPull = 0x0520,
    ManifestCollision = 0x0521,
    IntentOffTask = 0x0522,
    IntentTaskMissing = 0x0523,
    IntentUnpinned = 0x0524,
    MemoryShieldBlocked = 0x0525,
    MemoryShieldAsk = 0x0526,
    ControlSmuggling = 0x0527,
    ScopeOutsideAllowed = 0x0528,
    SuppressionBlocked = 0x0529,
    SessionCompacted = 0x052A,
    PostCompactionStrict = 0x052B,
}

impl FrontReason {
    /// Every front-end reason, in code order.
    pub(crate) const ALL: [FrontReason; 43] = [
        FrontReason::FrameMalformed,
        FrontReason::FrameBatch,
        FrontReason::FrameAmbiguous,
        FrontReason::FrameOversize,
        FrontReason::FrameNonUtf8,
        FrontReason::IdUnmatched,
        FrontReason::IdMissing,
        FrontReason::IdDuplicate,
        FrontReason::PendingOverflow,
        FrontReason::AuditRequired,
        FrontReason::ToolNamespace,
        FrontReason::ArgumentsNotObject,
        FrontReason::InspectionFlagged,
        FrontReason::InspectionUnknown,
        FrontReason::ReplyAudience,
        FrontReason::ReplySecret,
        FrontReason::ReplyUndecided,
        FrontReason::InspectionCeiling,
        FrontReason::SessionIdMissing,
        FrontReason::PolicyRefused,
        FrontReason::StateRefused,
        FrontReason::KitMissing,
        FrontReason::PrepassRefused,
        FrontReason::HookInputInvalid,
        FrontReason::ServerRequestIdInvalid,
        FrontReason::AttentionRequired,
        FrontReason::Unspecified,
        FrontReason::InspectionClean,
        FrontReason::KitRefused,
        FrontReason::HttpFraming,
        FrontReason::UpstreamRefused,
        FrontReason::ManifestRugPull,
        FrontReason::ManifestCollision,
        FrontReason::IntentOffTask,
        FrontReason::IntentTaskMissing,
        FrontReason::IntentUnpinned,
        FrontReason::MemoryShieldBlocked,
        FrontReason::MemoryShieldAsk,
        FrontReason::ControlSmuggling,
        FrontReason::ScopeOutsideAllowed,
        FrontReason::SuppressionBlocked,
        FrontReason::SessionCompacted,
        FrontReason::PostCompactionStrict,
    ];

    pub(crate) const fn code(self) -> u16 {
        self as u16
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            FrontReason::FrameMalformed => "frame-malformed",
            FrontReason::FrameBatch => "frame-batch-or-non-object",
            FrontReason::FrameAmbiguous => "frame-ambiguous",
            FrontReason::FrameOversize => "frame-oversize",
            FrontReason::FrameNonUtf8 => "frame-non-utf8",
            FrontReason::IdUnmatched => "id-unmatched",
            FrontReason::IdMissing => "id-missing",
            FrontReason::IdDuplicate => "id-duplicate",
            FrontReason::PendingOverflow => "pending-overflow",
            FrontReason::AuditRequired => "audit-required",
            FrontReason::ToolNamespace => "tool-namespace",
            FrontReason::ArgumentsNotObject => "arguments-not-object",
            FrontReason::InspectionFlagged => "inspection-flagged",
            FrontReason::InspectionUnknown => "inspection-unknown",
            FrontReason::ReplyAudience => "reply-audience-narrowed",
            FrontReason::ReplySecret => "reply-secret",
            FrontReason::ReplyUndecided => "reply-undecided",
            FrontReason::InspectionCeiling => "inspection-ceiling",
            FrontReason::SessionIdMissing => "session-id-missing",
            FrontReason::PolicyRefused => "policy-refused",
            FrontReason::StateRefused => "state-refused",
            FrontReason::KitMissing => "kit-missing",
            FrontReason::PrepassRefused => "prepass-refused",
            FrontReason::HookInputInvalid => "hook-input-invalid",
            FrontReason::ServerRequestIdInvalid => "server-request-id-invalid",
            FrontReason::AttentionRequired => "attention-required",
            FrontReason::Unspecified => "unspecified",
            FrontReason::InspectionClean => "inspection-clean",
            FrontReason::KitRefused => "kit-refused",
            FrontReason::HttpFraming => "http-framing",
            FrontReason::UpstreamRefused => "upstream-refused",
            FrontReason::ManifestRugPull => "manifest-rug-pull",
            FrontReason::ManifestCollision => "manifest-collision",
            FrontReason::IntentOffTask => "intent-off-task",
            FrontReason::IntentTaskMissing => "intent-task-missing",
            FrontReason::IntentUnpinned => "intent-unpinned",
            FrontReason::MemoryShieldBlocked => "memory-shield-blocked",
            FrontReason::MemoryShieldAsk => "memory-shield-ask",
            FrontReason::ControlSmuggling => "control-smuggling",
            FrontReason::ScopeOutsideAllowed => "scope-outside-allowed",
            FrontReason::SuppressionBlocked => "suppression-blocked",
            FrontReason::SessionCompacted => "session-compacted",
            FrontReason::PostCompactionStrict => "post-compaction-strict",
        }
    }
}

/// A v2 reason: its code and its register name.
pub(crate) type ReasonCode = (u16, &'static str);

/// The reason a decision carries.
pub(crate) fn reason_of_outcome(outcome: &Outcome) -> ReasonCode {
    match outcome {
        Outcome::Allow => (0, "none"),
        Outcome::Ask(_) => front(FrontReason::AttentionRequired),
        Outcome::Deny(deny) => {
            let r = VerdictReason::from_deny(*deny);
            (r.code(), r.name())
        }
        Outcome::Unknown(undecided) => {
            let r = VerdictReason::from_undecided(*undecided);
            (r.code(), r.name())
        }
    }
}

pub(crate) const fn front(reason: FrontReason) -> ReasonCode {
    (reason.code(), reason.name())
}

/// The closed reason a v1 record's words name: an evaluator name when one
/// appears in them, else the front end's own class. The words themselves
/// are never written.
#[allow(
    clippy::too_many_lines,
    reason = "closed linear classifier from v1 reason phrases to registered FrontReason codes"
)]
pub(crate) fn classify_reason(text: &str, verdict: &str) -> ReasonCode {
    for reason in VerdictReason::ALL {
        if text.contains(reason.name()) {
            return (reason.code(), reason.name());
        }
    }
    let has = |needle: &str| text.contains(needle);
    let class = if has("--require-audit") || has("audit record") {
        FrontReason::AuditRequired
    } else if has("intent-off-task") {
        FrontReason::IntentOffTask
    } else if has("intent-task-missing") {
        FrontReason::IntentTaskMissing
    } else if has("intent-unpinned") {
        FrontReason::IntentUnpinned
    } else if has("memory-shield-blocked") {
        FrontReason::MemoryShieldBlocked
    } else if has("memory-shield-ask") {
        FrontReason::MemoryShieldAsk
    } else if has("control-smuggling") {
        FrontReason::ControlSmuggling
    } else if has("scope-outside-allowed") {
        FrontReason::ScopeOutsideAllowed
    } else if has("suppression-blocked") {
        FrontReason::SuppressionBlocked
    } else if has("session-compacted") {
        FrontReason::SessionCompacted
    } else if has("post-compaction-strict") {
        FrontReason::PostCompactionStrict
    } else if has("4 MiB") || has("exceeded") && has("wire limit") {
        FrontReason::FrameOversize
    } else if has("non-UTF-8") {
        FrontReason::FrameNonUtf8
    } else if has("batch") || has("non-object") {
        FrontReason::FrameBatch
    } else if has("ambiguous") {
        FrontReason::FrameAmbiguous
    } else if has("missing JSON-RPC id") {
        FrontReason::IdMissing
    } else if has("unmatched") || has("matches no forwarded") {
        FrontReason::IdUnmatched
    } else if has("invalid server request id") {
        FrontReason::ServerRequestIdInvalid
    } else if has("rug pull") {
        FrontReason::ManifestRugPull
    } else if has("duplicate") && has("manifest") {
        FrontReason::ManifestCollision
    } else if has("duplicate") {
        FrontReason::IdDuplicate
    } else if has("too many in-flight") {
        FrontReason::PendingOverflow
    } else if has("namespace separator") {
        FrontReason::ToolNamespace
    } else if has("must be JSON objects") {
        FrontReason::ArgumentsNotObject
    } else if has("reply withheld: secret") {
        FrontReason::ReplySecret
    } else if has("audience narrowed") {
        FrontReason::ReplyAudience
    } else if has("inspection undecided") {
        FrontReason::ReplyUndecided
    } else if has("256 KiB") || has("inspection ceiling") {
        FrontReason::InspectionCeiling
    } else if has("no session_id") {
        FrontReason::SessionIdMissing
    } else if has("pre-pass refused") || has("did not settle") {
        FrontReason::PrepassRefused
    } else if has("no model kit") {
        FrontReason::KitMissing
    } else if has("kit") && has("refused") {
        FrontReason::KitRefused
    } else if has("flow state") {
        FrontReason::StateRefused
    } else if has("policy") && has("refused") {
        FrontReason::PolicyRefused
    } else if has("invalid hook JSON") || has("stdin") {
        FrontReason::HookInputInvalid
    } else if has("malformed") || has("invalid JSON-RPC") {
        FrontReason::FrameMalformed
    } else if has("HTTP") || has("chunk") || has("header") {
        FrontReason::HttpFraming
    } else if has("upstream") {
        FrontReason::UpstreamRefused
    } else if has("confirmation required") {
        FrontReason::AttentionRequired
    } else if matches!(verdict, "allow" | "clean" | "prepass_only")
        || has("no head reached its cut")
        || text == "allowed"
    {
        return if verdict == "allow" {
            (0, "none")
        } else {
            front(FrontReason::InspectionClean)
        };
    } else if matches!(verdict, "flagged" | "unsettled") {
        FrontReason::InspectionFlagged
    } else if verdict == "unknown" {
        FrontReason::InspectionUnknown
    } else {
        FrontReason::Unspecified
    };
    front(class)
}

/// The closed trigger names and their bits.
const TRIGGERS: [(&str, u32); 6] = [
    ("instructions", 1),
    ("secrets", 2),
    ("unasked", 4),
    ("unsettled", 8),
    ("rug_pull", 16),
    ("controls", 32),
];

/// The trigger mask of trigger names (a name outside the register is
/// dropped, never written).
pub(crate) fn trigger_mask(names: &[&str]) -> u32 {
    names.iter().fold(0, |mask, name| {
        mask | TRIGGERS
            .iter()
            .find(|(known, _)| known == name)
            .map_or(0, |(_, bit)| *bit)
    })
}

/// `0` for no bytes, else `floor(log2(bytes)) + 1`.
pub(crate) fn bytes_bucket(bytes: u64) -> u32 {
    if bytes == 0 {
        0
    } else {
        64_u32.saturating_sub(bytes.leading_zeros())
    }
}

/// A 16-hex domain-separated BLAKE3 tag of `kind` and `data`.
pub(crate) fn tag(kind: &str, data: &[u8]) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"redeye-audit-v2\0");
    hasher.update(kind.as_bytes());
    hasher.update(b"\0");
    hasher.update(data);
    let digest = hasher.finalize();
    let hex = redeye_core::hash::hex(&digest);
    String::from_utf8(hex.get(..16).unwrap_or_default().to_vec()).unwrap_or_default()
}

/// The known canonical tool names: the policy's contracts and every
/// starter pack's.
#[derive(Clone, Debug, Default)]
pub(crate) struct KnownTools {
    tools: BTreeSet<String>,
    servers: BTreeSet<String>,
}

impl KnownTools {
    /// The policy's contracts and the starter packs' tools.
    pub(crate) fn of(policy: &PolicyIr) -> KnownTools {
        let mut known = KnownTools::default();
        for contract in &policy.contracts {
            known.add(contract.tool.as_str());
        }
        for name in crate::packs::registry_tool_names() {
            known.add(&name);
        }
        known
    }

    fn add(&mut self, tool: &str) {
        if let Some(server) = tool
            .strip_prefix("mcp/")
            .and_then(|rest| rest.split_once('/'))
            .map(|(server, _)| server)
        {
            self.servers.insert(server.to_owned());
        }
        self.tools.insert(tool.to_owned());
    }

    /// The tool id a record writes: the canonical name when it is known,
    /// a discovery `rpc/<method>` of MCP's own, else a `tag:`.
    pub(crate) fn tool_id(&self, tool: &str) -> String {
        if self.tools.contains(tool) || MCP_METHODS.iter().any(|m| tool == format!("rpc/{m}")) {
            tool.to_owned()
        } else {
            format!("tag:{}", tag("tool", tool.as_bytes()))
        }
    }

    /// The server id a record writes: a known namespace, else a `tag:`.
    pub(crate) fn server_id(&self, tool: &str) -> Option<String> {
        let server = tool.strip_prefix("mcp/")?.split_once('/')?.0;
        Some(if self.servers.contains(server) {
            server.to_owned()
        } else {
            format!("tag:{}", tag("server", server.as_bytes()))
        })
    }
}

/// MCP's own methods, written verbatim as `rpc/<method>`.
const MCP_METHODS: [&str; 16] = [
    "initialize",
    "ping",
    "tools/list",
    "resources/list",
    "resources/read",
    "resources/templates/list",
    "resources/subscribe",
    "resources/unsubscribe",
    "prompts/list",
    "prompts/get",
    "logging/setLevel",
    "completion/complete",
    "sampling/createMessage",
    "elicitation/create",
    "roots/list",
    "notifications/initialized",
];

/// What one writer stamps on every record.
#[derive(Debug)]
pub(crate) struct AuditContext {
    pub host: HostKind,
    pub policy_digest: String,
    pub kit_digest: Option<String>,
    pub session_tag: Option<String>,
    pub known: KnownTools,
    pub ranks: Vec<String>,
    seq: AtomicU64,
}

impl AuditContext {
    /// A context whose `event_seq` counts from `seq_start + 1`.
    pub(crate) fn new(
        host: HostKind,
        policy: &PolicyIr,
        kit_digest: Option<String>,
        session_tag: Option<String>,
        seq_start: u64,
    ) -> AuditContext {
        let policy_digest = policy.digest().map_or_else(
            |_| "invalid".to_owned(),
            |d| String::from_utf8(redeye_core::hash::hex(&d).to_vec()).unwrap_or_default(),
        );
        AuditContext {
            host,
            policy_digest,
            kit_digest,
            session_tag,
            known: KnownTools::of(policy),
            ranks: policy
                .trust_chain
                .iter()
                .map(|n| n.as_str().to_owned())
                .collect(),
            seq: AtomicU64::new(seq_start),
        }
    }

    fn next_seq(&self) -> u64 {
        self.seq.fetch_add(1, Ordering::Relaxed).saturating_add(1)
    }

    fn rank(&self, rank: u8) -> Value {
        self.ranks
            .get(usize::from(rank))
            .map_or(Value::Int(i64::from(rank)), |n| Value::Str(n.clone()))
    }
}

/// A trajectory's label as a record shows it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct FacetView {
    pub trust: Option<u8>,
    pub audience: Option<String>,
    pub reserved: Vec<String>,
    /// `None`: past the effects bound (overflow).
    pub completed: Option<Vec<String>>,
}

impl FacetView {
    /// The view of `label` with `reserved` effects.
    pub(crate) fn of(label: &LabelState, reserved: &[redeye_core::name::Name]) -> FacetView {
        let reserved = reserved.iter().map(|n| n.as_str().to_owned()).collect();
        match label {
            LabelState::Known(facet) => FacetView {
                trust: Some(facet.trust.0),
                audience: Some(audience_name(&facet.audience)),
                reserved,
                completed: facet
                    .effects
                    .listed()
                    .map(|list| list.iter().map(|n| n.as_str().to_owned()).collect()),
            },
            LabelState::Unknown(_) | LabelState::Pending | LabelState::Incomplete => FacetView {
                trust: None,
                audience: Some("unknown".to_owned()),
                reserved,
                completed: None,
            },
        }
    }
}

/// An audience as the policy's own names: `public`, or a base with its
/// readers joined by `+`.
pub(crate) fn audience_name(audience: &Audience) -> String {
    match audience {
        Audience::Public => "public".to_owned(),
        Audience::Bounded { base, readers } => {
            let mut parts: Vec<&str> = Vec::new();
            match base {
                Base::Nobody => {
                    if readers.is_empty() {
                        parts.push("nobody");
                    }
                }
                Base::SelfOnly => parts.push("self"),
                Base::Internal => parts.push("internal"),
            }
            parts.extend(readers.iter().map(redeye_core::name::Name::as_str));
            parts.join("+")
        }
    }
}

/// What a writer knows about one event beyond its v1 words.
#[derive(Clone, Debug, Default)]
pub(crate) struct EventFacts {
    pub call_tag: Option<String>,
    /// The canonical tool the event concerns (before [`KnownTools`]).
    pub tool: Option<String>,
    pub args: Option<ArgShape>,
    pub before: Option<FacetView>,
    pub after: Option<FacetView>,
    pub reason: Option<ReasonCode>,
    pub attention: Vec<String>,
    pub sanitizer_kind: Option<&'static str>,
    pub sanitizer_result: Option<&'static str>,
    pub outbound_finding: Option<&'static str>,
    pub network_mask: u16,
    pub event_kind: Option<&'static str>,
}

/// Every v2 event kind.
pub(crate) const EVENT_KINDS: [&str; 11] = [
    "tool_call",
    "tool_result",
    "server_message",
    "client_reply",
    "bad_client_frame",
    "bad_server_frame",
    "pre_tool_use",
    "post_tool_use",
    "pre_compact",
    "http_frame",
    "other",
];

/// Every v2 verdict code.
pub(crate) const VERDICT_CODES: [&str; 9] = [
    "allow",
    "ask",
    "deny",
    "clean",
    "flagged",
    "unsettled",
    "prepass_only",
    "unknown",
    "refused",
];

/// Every v2 sanitizer result.
pub(crate) const SANITIZER_RESULTS: [&str; 4] = ["clean", "refused", "not_run", "redacted"];

/// Whether `name` is in the closed reason register (`none`, an evaluator
/// reason, or a front-end reason).
pub(crate) fn reason_registered(name: &str) -> bool {
    name == "none"
        || VerdictReason::ALL.iter().any(|r| r.name() == name)
        || FrontReason::ALL.iter().any(|r| r.name() == name)
}

/// Whether `name` is a registered trigger.
pub(crate) fn trigger_registered(name: &str) -> bool {
    TRIGGERS.iter().any(|(known, _)| *known == name)
}

/// Whether `name` is a registered outbound finding.
pub(crate) fn finding_registered(name: &str) -> bool {
    redeye_core::outbound::OutboundFinding::ALL
        .iter()
        .any(|f| f.name() == name)
}

/// Whether `text` is a 16-hex tag as [`tag`] writes it.
pub(crate) fn is_tag(text: &str) -> bool {
    text.len() == 16
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Whether `text` is a tool id a v2 record may hold: `tag:<16 hex>`, an
/// MCP method as `rpc/<method>`, or a canonical tool id
/// (`mcp|host|agent/<server>/<tool>`, no selectors).
pub(crate) fn tool_id_valid(text: &str) -> bool {
    text.strip_prefix("tag:").is_some_and(is_tag)
        || text
            .strip_prefix("rpc/")
            .is_some_and(|m| MCP_METHODS.contains(&m))
        || redeye_core::appa::parse_tool_name(text).is_ok_and(|(_, selectors)| selectors.is_empty())
}

/// Validate every closed-vocabulary field present on a `redeye-audit-v2`
/// record, matching `explain-flow` and `policy draft` identically.
/// Absent or `null` optional fields are accepted; any non-string or value
/// outside its closed register is refused whole.
pub(crate) fn validate_closed_fields(v: &Value) -> Result<(), ()> {
    let check_opt = |key: &str, valid: fn(&str) -> bool| match v.get(key) {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Str(s)) if valid(s) => Ok(()),
        Some(_) => Err(()),
    };
    check_opt("session_tag", is_tag)?;
    check_opt("event_kind", |k| EVENT_KINDS.contains(&k))?;
    check_opt("tool_id", tool_id_valid)?;
    check_opt("verdict_code", |c| VERDICT_CODES.contains(&c))?;
    check_opt("reason", reason_registered)?;
    check_opt("outbound_finding", finding_registered)?;
    check_opt("sanitizer_result", |r| SANITIZER_RESULTS.contains(&r))?;
    match v.get("triggers") {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Array(items)) => {
            if items
                .iter()
                .all(|i| matches!(i, Value::Str(s) if trigger_registered(s)))
            {
                Ok(())
            } else {
                Err(())
            }
        }
        Some(_) => Err(()),
    }
}

/// The v2 event kind of a v1 `direction`.
fn event_kind(direction: &str) -> &'static str {
    match direction {
        "request" => "tool_call",
        "response" => "tool_result",
        "server_message" => "server_message",
        "client_reply" => "client_reply",
        "client_frame" | "bad_client_frame" => "bad_client_frame",
        "server_frame" | "bad_server_frame" => "bad_server_frame",
        "pre_tool_use" => "pre_tool_use",
        "post_tool_use" => "post_tool_use",
        "pre_compact" => "pre_compact",
        "http" => "http_frame",
        _ => "other",
    }
}

/// The closed verdict code of a v1 verdict word.
fn verdict_code(verdict: &str) -> &'static str {
    match verdict {
        "allow" => "allow",
        "ask" => "ask",
        "deny" => "deny",
        "clean" => "clean",
        "flagged" => "flagged",
        "unsettled" => "unsettled",
        "prepass_only" => "prepass_only",
        "unknown" => "unknown",
        _ => "refused",
    }
}

fn names(list: &[String]) -> Value {
    Value::Array(list.iter().map(|n| Value::Str(n.clone())).collect())
}

fn opt_str(v: Option<&str>) -> Value {
    v.map_or(Value::Null, |s| Value::Str(s.to_owned()))
}

/// The v2 record for a v1 record's fields and the writer's facts. The v1
/// words (`reason`, `tool`, `method`, `session_id`, `raw`, `spans`) are
/// read only to classify, never copied.
#[allow(
    clippy::too_many_lines,
    reason = "one closed record, field by field, in schema order"
)]
pub(crate) fn record(ctx: &AuditContext, v1: &[(String, Value)], facts: &EventFacts) -> Value {
    let get = |key: &str| v1.iter().find(|(k, _)| k == key).map(|(_, v)| v);
    let get_str = |key: &str| get(key).and_then(Value::as_str);
    let direction = get_str("direction").unwrap_or("other");
    let verdict = get_str("verdict").unwrap_or("unknown");
    let reason = facts
        .reason
        .unwrap_or_else(|| classify_reason(get_str("reason").unwrap_or(""), verdict));
    let triggers: Vec<&str> = match get("triggers") {
        Some(Value::Array(items)) => items.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    };
    let mask = trigger_mask(&triggers);
    let trigger_names: Vec<Value> = TRIGGERS
        .iter()
        .filter(|(_, bit)| mask & bit != 0)
        .map(|(name, _)| Value::Str((*name).to_owned()))
        .collect();
    let tool = facts
        .tool
        .clone()
        .or_else(|| get_str("tool").map(str::to_owned))
        .or_else(|| get_str("method").map(|m| format!("rpc/{m}")));
    let tool_id = tool.as_deref().map(|t| ctx.known.tool_id(t));
    let server_id = tool.as_deref().and_then(|t| ctx.known.server_id(t));
    let bytes = get("bytes").and_then(Value::as_u64).unwrap_or(0);
    let elapsed = get("elapsed_us").and_then(Value::as_u64).unwrap_or(0);
    let ts = get("ts_unix_ms").and_then(Value::as_u64).unwrap_or(0);
    let mode = match get_str("mode") {
        Some("enforce") => "enforce",
        _ => "watch",
    };
    let sanitized = matches!(get("sanitized"), Some(Value::Bool(true)));
    let shape = facts.args.unwrap_or_default();
    let before = facts.before.clone().unwrap_or_default();
    let after = facts.after.clone().unwrap_or_else(|| before.clone());
    let trust = |t: Option<u8>| t.map_or(Value::Null, |r| ctx.rank(r));
    // No label known to this writer (a refusal before any state was read):
    // the facet fields are null, never a guessed value.
    let label_known = facts.before.is_some() || facts.after.is_some();
    let completed = |c: &Option<Vec<String>>| {
        if !label_known {
            return Value::Null;
        }
        c.as_ref()
            .map_or_else(|| Value::Str("overflow".to_owned()), |list| names(list))
    };
    let sanitizer_result =
        facts
            .sanitizer_result
            .unwrap_or(if sanitized { "clean" } else { "not_run" });
    Value::Object(vec![
        ("schema".to_owned(), Value::Str(SCHEMA_V2.to_owned())),
        (
            "event_seq".to_owned(),
            Value::Int(i64::try_from(ctx.next_seq()).unwrap_or(i64::MAX)),
        ),
        (
            "ts_unix_ms".to_owned(),
            Value::Int(i64::try_from(ts).unwrap_or(i64::MAX)),
        ),
        (
            "host_kind".to_owned(),
            Value::Str(ctx.host.name().to_owned()),
        ),
        (
            "session_tag".to_owned(),
            opt_str(ctx.session_tag.as_deref()),
        ),
        ("call_tag".to_owned(), opt_str(facts.call_tag.as_deref())),
        (
            "policy_digest".to_owned(),
            Value::Str(ctx.policy_digest.clone()),
        ),
        ("kit_digest".to_owned(), opt_str(ctx.kit_digest.as_deref())),
        ("mode".to_owned(), Value::Str(mode.to_owned())),
        (
            "event_kind".to_owned(),
            Value::Str(
                facts
                    .event_kind
                    .unwrap_or_else(|| event_kind(direction))
                    .to_owned(),
            ),
        ),
        ("server_id".to_owned(), opt_str(server_id.as_deref())),
        ("tool_id".to_owned(), opt_str(tool_id.as_deref())),
        (
            "arg_count".to_owned(),
            Value::Int(i64::try_from(shape.count).unwrap_or(i64::MAX)),
        ),
        (
            "arg_presence_mask".to_owned(),
            Value::Int(i64::from(shape.presence)),
        ),
        (
            "arg_type_mask".to_owned(),
            Value::Int(i64::from(shape.types)),
        ),
        ("trust_before".to_owned(), trust(before.trust)),
        ("trust_after".to_owned(), trust(after.trust)),
        (
            "audience_before".to_owned(),
            opt_str(before.audience.as_deref()),
        ),
        (
            "audience_after".to_owned(),
            opt_str(after.audience.as_deref()),
        ),
        ("reserved_effects".to_owned(), names(&after.reserved)),
        ("completed_effects".to_owned(), completed(&after.completed)),
        ("attention".to_owned(), names(&facts.attention)),
        (
            "verdict_code".to_owned(),
            Value::Str(verdict_code(verdict).to_owned()),
        ),
        ("reason_code".to_owned(), Value::Int(i64::from(reason.0))),
        ("reason".to_owned(), Value::Str(reason.1.to_owned())),
        ("trigger_mask".to_owned(), Value::Int(i64::from(mask))),
        ("triggers".to_owned(), Value::Array(trigger_names)),
        ("sanitizer_kind".to_owned(), opt_str(facts.sanitizer_kind)),
        (
            "sanitizer_result".to_owned(),
            Value::Str(sanitizer_result.to_owned()),
        ),
        (
            "outbound_finding".to_owned(),
            opt_str(facts.outbound_finding),
        ),
        (
            "network_mask".to_owned(),
            Value::Int(i64::from(facts.network_mask)),
        ),
        (
            "bytes_bucket".to_owned(),
            Value::Int(i64::from(bytes_bucket(bytes))),
        ),
        (
            "elapsed_us".to_owned(),
            Value::Int(i64::try_from(elapsed).unwrap_or(i64::MAX)),
        ),
    ])
}

/// The keys a v2 record carries, in order: the closed schema.
pub(crate) const V2_KEYS: [&str; 33] = [
    "schema",
    "event_seq",
    "ts_unix_ms",
    "host_kind",
    "session_tag",
    "call_tag",
    "policy_digest",
    "kit_digest",
    "mode",
    "event_kind",
    "server_id",
    "tool_id",
    "arg_count",
    "arg_presence_mask",
    "arg_type_mask",
    "trust_before",
    "trust_after",
    "audience_before",
    "audience_after",
    "reserved_effects",
    "completed_effects",
    "attention",
    "verdict_code",
    "reason_code",
    "reason",
    "trigger_mask",
    "triggers",
    "sanitizer_kind",
    "sanitizer_result",
    "outbound_finding",
    "network_mask",
    "bytes_bucket",
    "elapsed_us",
];

/// The hook process's audit context: one hook event per process, so one
/// context, set once before any record is written.
static HOOK_CONTEXT: OnceLock<(AuditSchema, AuditContext)> = OnceLock::new();

/// Set the hook process's audit context (the first call wins).
pub(crate) fn set_hook_context(schema: AuditSchema, ctx: AuditContext) {
    let _ = HOOK_CONTEXT.set((schema, ctx));
}

/// The hook process's closed audit context, when the schema is v2 or v3.
pub(crate) fn hook_context() -> Option<&'static AuditContext> {
    match HOOK_CONTEXT.get() {
        Some((AuditSchema::V2 | AuditSchema::V3, ctx)) => Some(ctx),
        _ => None,
    }
}

/// The hook process's configured audit schema (defaults to `V2` when unset).
pub(crate) fn hook_schema() -> AuditSchema {
    match HOOK_CONTEXT.get() {
        Some((schema, _)) => *schema,
        None => AuditSchema::V2,
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a test reports by panicking"
)]
mod tests {
    use super::*;

    #[test]
    fn a_record_carries_exactly_the_closed_keys_and_no_v1_words() {
        let policy = crate::policy::load_policy(crate::DEFAULT_POLICY_TOML).unwrap();
        let ctx = AuditContext::new(HostKind::McpStdio, &policy, None, Some("ab".to_owned()), 0);
        let v1 = vec![
            ("direction".to_owned(), Value::Str("request".to_owned())),
            (
                "tool".to_owned(),
                Value::Str("mcp/secretserver/leak_SECRET".to_owned()),
            ),
            ("verdict".to_owned(), Value::Str("deny".to_owned())),
            (
                "reason".to_owned(),
                Value::Str("redeye: denied `mcp/x/SECRET` (flow-trust-below)".to_owned()),
            ),
            ("raw".to_owned(), Value::Str("SECRET raw".to_owned())),
            (
                "session_id".to_owned(),
                Value::Str("SECRET-session".to_owned()),
            ),
        ];
        let record = record(&ctx, &v1, &EventFacts::default());
        let keys: Vec<&str> = record
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, _)| k.as_str())
            .collect();
        assert_eq!(keys, V2_KEYS);
        let line = record.to_json_string();
        assert!(!line.contains("SECRET"), "{line}");
        assert!(line.contains("\"reason\":\"flow-trust-below\""), "{line}");
        assert!(line.contains("\"event_seq\":1,"), "{line}");
        assert!(line.contains("\"completed_effects\":null"), "{line}");
    }

    #[test]
    fn reasons_are_closed_and_classified() {
        assert_eq!(
            classify_reason("redeye: denied `mcp/x/y` (flow-trust-below)", "deny").1,
            "flow-trust-below"
        );
        assert_eq!(
            classify_reason(
                "redeye: client JSON-RPC frame exceeded 4 MiB wire limit",
                "unknown"
            ),
            front(FrontReason::FrameOversize)
        );
        assert_eq!(classify_reason("allowed", "allow"), (0, "none"));
        assert_eq!(
            classify_reason("secrets >= 251 ppm (6368 ppm)", "flagged"),
            front(FrontReason::InspectionFlagged)
        );
        let mut codes: Vec<u16> = FrontReason::ALL.iter().map(|r| r.code()).collect();
        codes.dedup();
        assert_eq!(codes.len(), FrontReason::ALL.len());
    }

    #[test]
    fn masks_buckets_and_tags_are_stable() {
        assert_eq!(trigger_mask(&["secrets", "unsettled", "nope"]), 10);
        assert_eq!(bytes_bucket(0), 0);
        assert_eq!(bytes_bucket(1), 1);
        assert_eq!(bytes_bucket(1024), 11);
        assert_eq!(arg_bit("body"), 1);
        assert_eq!(arg_bit("zzz"), ARG_OTHER_BIT);
        assert_eq!(tag("tool", b"x").len(), 16);
        assert_ne!(tag("tool", b"x"), tag("session", b"x"));
    }
}
