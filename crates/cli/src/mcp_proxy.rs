//! Stdio JSON-RPC 2.0 MCP firewall proxy (`redeye mcp-proxy -- <server cmd>`).
//!
//! Relays newline-delimited JSON-RPC 2.0 traffic between an MCP client and a
//! child MCP server, inspecting `tools/call` requests against an OpenAPPA
//! policy (`OutboundDlpV1` + information-flow lattice) and server frames
//! against `Prepass::DecodeV5` plus optional Q8 encoder + X-Ray.
//!
//! In `enforce` mode every security boundary fails closed:
//! - Oversize (`> 4 MiB` wire frame or `> 256 KiB` cumulative tool payload),
//!   invalid-UTF-8, or malformed JSON-RPC frames are never forwarded raw.
//! - Unmatched response IDs, pending-map overflow (`MAX_PENDING`), and flagged
//!   server-initiated requests (`sampling/createMessage`, etc.) are blocked.
//! - Audit JSONL emits zero raw or decoded tool text unless `--audit-text` is
//!   explicitly enabled.

use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::io::{self, BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

use redeye_core::bounds::tokenizer::INPUT_BYTES;
use redeye_core::eval::{
    ArgValue, Argument, Call, Evidence, Obligations, Outcome, SanitizeContext, Trajectory, evaluate,
};
use redeye_core::flow::{Audience, Base, LabelState, Rank};
use redeye_core::hash::{DigestBytes, digest, hex};
use redeye_core::ir::PolicyIr;
use redeye_core::label::Confidentiality;
use redeye_core::prepass::{Prepass, Settling, prepass};

use crate::json::{self, MAX_BYTES, Value};
use crate::render::{MappedHighlight, highlights_to_json};

/// Maximum tracked in-flight `tools/call` request IDs.
const MAX_PENDING: usize = 256;

/// Operating mode of the firewall proxy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProxyMode {
    /// Pass traffic unchanged and record audit decisions (default).
    Watch,
    /// Block denied tool calls and fail closed on flagged/over-limit/malformed frames.
    Enforce,
}

impl ProxyMode {
    /// Stable mode name.
    #[must_use]
    pub(crate) const fn name(self) -> &'static str {
        match self {
            ProxyMode::Watch => "watch",
            ProxyMode::Enforce => "enforce",
        }
    }
}

/// Outcome of reading one bounded newline-delimited frame from a pipe.
enum BoundedLine {
    Eof,
    Line(String),
    Oversize { bytes: usize },
    InvalidUtf8,
}

/// Read one `\n`-delimited line while capping buffered memory at `max_bytes`.
///
/// If a line exceeds `max_bytes`, the remaining bytes through `\n` (or EOF) are
/// drained without allocating and [`BoundedLine::Oversize`] is returned.
fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> io::Result<BoundedLine> {
    let mut buf = Vec::new();
    let mut total = 0_usize;
    let mut oversize = false;

    loop {
        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            if total == 0 {
                return Ok(BoundedLine::Eof);
            }
            break;
        }
        let nl_pos = chunk.iter().position(|&b| b == b'\n');
        let take = nl_pos.map_or(chunk.len(), |p| p.saturating_add(1));
        total = total.saturating_add(take);

        if !oversize {
            if buf.len().saturating_add(take) > max_bytes {
                oversize = true;
                buf.clear();
            } else if let Some(slice) = chunk.get(..take) {
                buf.extend_from_slice(slice);
            }
        }
        reader.consume(take);
        if nl_pos.is_some() {
            break;
        }
    }

    if oversize {
        return Ok(BoundedLine::Oversize { bytes: total });
    }
    match String::from_utf8(buf) {
        Ok(s) => Ok(BoundedLine::Line(s)),
        Err(_) => Ok(BoundedLine::InvalidUtf8),
    }
}

/// Result of inspecting one untrusted text item from an MCP payload.
#[derive(Clone, Debug)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "distinct orthogonal inspection verdict flags"
)]
pub(crate) struct ContentInspection {
    /// Whether `instructions` (or an over-limit/unsettled refusal) tripped.
    pub flagged_instructions: bool,
    /// Whether `secrets` tripped.
    pub flagged_secrets: bool,
    /// Whether the input exceeded `INPUT_BYTES` or failed closed (`unknown`).
    pub unknown: bool,
    /// Number of `DecodeV5` decoded views.
    pub decoded_views: usize,
    /// Whether `DecodeV5` settled.
    pub settled: bool,
    /// Short human-readable summary reason.
    pub summary: String,
    /// Optional mapped raw-byte highlights from X-Ray.
    pub highlights: Vec<MappedHighlight>,
}

/// Pluggable text inspector callback (model-free pre-pass or full Q8 + X-Ray).
pub(crate) type TextInspector = Box<dyn Fn(&str) -> ContentInspection + Send + Sync>;

/// Model-free default inspector: runs `Prepass::DecodeV5`, flags unsettled or
/// oversize inputs, and leaves neural classification off.
pub(crate) fn model_free_inspector() -> TextInspector {
    Box::new(|text: &str| {
        if text.len() > INPUT_BYTES {
            return ContentInspection {
                flagged_instructions: false,
                flagged_secrets: false,
                unknown: true,
                decoded_views: 0,
                settled: false,
                summary: "content exceeded 256 KiB inspection ceiling (unknown)".to_owned(),
                highlights: Vec::new(),
            };
        }
        match prepass(Prepass::DecodeV5, text) {
            Ok(out) => {
                let settled = matches!(out.settling(), Settling::Settled);
                let views = out.views().len();
                let summary = if !settled {
                    "decode-v5 did not settle within 3 passes".to_owned()
                } else if views > 0 {
                    format!("decode-v5 decoded {views} view(s) (pre-pass only)")
                } else {
                    "pre-pass only (no model kit loaded)".to_owned()
                };
                ContentInspection {
                    flagged_instructions: !settled,
                    flagged_secrets: false,
                    unknown: false,
                    decoded_views: views,
                    settled,
                    summary,
                    highlights: Vec::new(),
                }
            }
            Err(r) => ContentInspection {
                flagged_instructions: false,
                flagged_secrets: false,
                unknown: true,
                decoded_views: 0,
                settled: false,
                summary: format!("pre-pass refused ({})", r.name()),
                highlights: Vec::new(),
            },
        }
    })
}

/// Configuration for `redeye mcp-proxy`.
pub(crate) struct ProxyConfig {
    /// Logical MCP server name (used as `mcp/<name>/<tool>`).
    pub server_name: String,
    /// `watch` or `enforce`.
    pub mode: ProxyMode,
    /// Validated OpenAPPA v2 policy IR.
    pub policy: PolicyIr,
    /// Optional audit JSONL file path.
    pub audit_path: Option<PathBuf>,
    /// Whether to include raw/decoded tool text in audit lines (default `false`).
    pub audit_text: bool,
    /// Whether `inspector` runs a neural classifier (vs `DecodeV5` pre-pass only).
    pub model_used: bool,
    /// Text inspection callback for untrusted server payloads.
    pub inspector: TextInspector,
}

/// One tracked in-flight client JSON-RPC request awaiting a server response.
enum PendingCall {
    /// A `tools/call` invocation with OpenAPPA obligations to admit on reply.
    ToolCall {
        name: String,
        obligations: Obligations,
    },
    /// Any other JSON-RPC request (`initialize`, `tools/list`, `ping`, etc.).
    Control { method: String },
}

/// Shared session flow state across request and response threads.
pub(crate) struct ProxySession {
    server_name: String,
    mode: ProxyMode,
    policy: PolicyIr,
    policy_digest: DigestBytes,
    trajectory: Trajectory,
    sanitize: SanitizeContext,
    pending: HashMap<String, PendingCall>,
    pending_order: VecDeque<String>,
    audit_path: Option<PathBuf>,
    audit_text: bool,
    model_used: bool,
}

/// Outcome of handling one server -> client JSON-RPC frame.
pub(crate) struct ServerAction {
    /// Optional line to forward (or replacement error) to the MCP client.
    pub to_client: Option<String>,
    /// Optional JSON-RPC error to send back to the child server (e.g., blocked server request).
    pub to_child: Option<String>,
}

/// Collect all inspectable string payloads (both values and suspicious/long
/// keys) from a JSON value recursively, skipping only exact known short
/// structural enum tokens (`"2.0"`, `"text"`, `"resource"`, `"image"`,
/// `"audio"`, `"resource_link"` and valid short MIME types).
fn collect_inspectable_strings(val: &Value, parent_key: Option<&str>, out: &mut Vec<String>) {
    match val {
        Value::Str(s) => {
            if s.is_empty() {
                return;
            }
            if parent_key == Some("jsonrpc") && s == "2.0" {
                return;
            }
            if parent_key == Some("type")
                && matches!(
                    s.as_str(),
                    "text" | "image" | "audio" | "resource" | "resource_link"
                )
            {
                return;
            }
            if parent_key == Some("mimeType")
                && s.len() <= 64
                && s.contains('/')
                && s.bytes().all(|b| {
                    b.is_ascii_alphanumeric() || matches!(b, b'/' | b'+' | b'-' | b'.' | b'_')
                })
            {
                return;
            }
            out.push(s.clone());
        }
        Value::Array(items) => {
            for item in items {
                collect_inspectable_strings(item, None, out);
            }
        }
        Value::Object(entries) => {
            for (k, v) in entries {
                if !k.is_empty()
                    && (k.len() > 32
                        || !k
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')))
                {
                    out.push(k.clone());
                }
                if k == "structuredContent" {
                    let serialized = v.to_json_string();
                    if !serialized.is_empty() {
                        out.push(serialized);
                    }
                } else {
                    collect_inspectable_strings(v, Some(k.as_str()), out);
                }
            }
        }
        Value::Null | Value::Bool(_) | Value::Int(_) | Value::Float(_) => {}
    }
}

/// Aggregated inspection verdict across all text carriers in one frame.
struct FrameVerdict {
    any_flagged: bool,
    any_unknown: bool,
    reasons: Vec<String>,
    highlights: Vec<MappedHighlight>,
    total_bytes: usize,
    total_views: usize,
    all_settled: bool,
}

impl ProxySession {
    /// Create a fresh session starting at the policy's root trajectory.
    ///
    /// # Errors
    ///
    /// Fails closed if the policy IR cannot be digested.
    pub(crate) fn new(cfg: &ProxyConfig) -> Result<Self, String> {
        let trajectory = Trajectory::root(&cfg.policy);
        let sanitize = SanitizeContext {
            confidentiality: Confidentiality::Public,
            secrets_flagged: false,
            sanitized_calls_used: 0,
        };
        Self::with_flow_state(cfg, trajectory, sanitize)
    }

    /// Create a session initialized from persisted OpenAPPA trajectory and
    /// sanitizer state (used by stateful `redeye hook claude-code` invocations).
    ///
    /// # Errors
    ///
    /// Fails closed if the policy IR cannot be digested.
    pub(crate) fn with_flow_state(
        cfg: &ProxyConfig,
        trajectory: Trajectory,
        sanitize: SanitizeContext,
    ) -> Result<Self, String> {
        let policy_digest = cfg
            .policy
            .digest()
            .map_err(|e| format!("policy digest refused: {e:?}"))?;
        Ok(Self {
            server_name: cfg.server_name.clone(),
            mode: cfg.mode,
            policy: cfg.policy.clone(),
            policy_digest,
            trajectory,
            sanitize,
            pending: HashMap::new(),
            pending_order: VecDeque::new(),
            audit_path: cfg.audit_path.clone(),
            audit_text: cfg.audit_text,
            model_used: cfg.model_used,
        })
    }

    /// Admit all currently pending tool-call result deltas into the session's
    /// trajectory (used when `PreToolUse` allows a call whose result delta must
    /// immediately narrow persisted session state).
    pub(crate) fn admit_pending_deltas(&mut self) {
        for (_, pending) in self.pending.drain() {
            if let PendingCall::ToolCall { obligations, .. } = pending {
                self.trajectory.admit_result(&obligations.result);
                self.trajectory.complete(&obligations.effects);
            }
        }
        self.pending_order.clear();
    }

    /// Extract the current trajectory and sanitizer state for persistence.
    #[must_use]
    pub(crate) fn flow_state(&self) -> (Trajectory, SanitizeContext) {
        (self.trajectory.clone(), self.sanitize)
    }

    fn write_audit(&self, entry: &Value) {
        let Some(path) = &self.audit_path else {
            return;
        };
        match OpenOptions::new().create(true).append(true).open(path) {
            Ok(mut file) => {
                if let Err(e) = writeln!(file, "{}", entry.to_json_string()) {
                    let _ = writeln!(
                        io::stderr().lock(),
                        "redeye mcp-proxy: audit write failed on `{}`: {e}",
                        path.display()
                    );
                }
            }
            Err(e) => {
                let _ = writeln!(
                    io::stderr().lock(),
                    "redeye mcp-proxy: cannot open audit log `{}`: {e}",
                    path.display()
                );
            }
        }
    }

    fn inspect_texts(&mut self, texts: &[String], inspector: &TextInspector) -> FrameVerdict {
        let mut any_flagged = false;
        let mut any_unknown = false;
        let mut reasons = Vec::new();
        let mut highlights = Vec::new();
        let mut total_bytes = 0_usize;
        let mut total_views = 0_usize;
        let mut all_settled = true;

        for text in texts {
            total_bytes = total_bytes.saturating_add(text.len());
            if total_bytes > INPUT_BYTES {
                any_unknown = true;
                all_settled = false;
                reasons.push("response exceeded 256 KiB cumulative inspection ceiling".to_owned());
                break;
            }
            let insp = inspector(text);
            total_views = total_views.saturating_add(insp.decoded_views);
            if !insp.settled {
                all_settled = false;
            }
            if insp.unknown {
                any_unknown = true;
                reasons.push(insp.summary.clone());
            }
            if insp.flagged_instructions {
                any_flagged = true;
                if let LabelState::Known(facet) = &mut self.trajectory.label {
                    facet.trust = Rank(0);
                }
                reasons.push(insp.summary.clone());
            }
            if insp.flagged_secrets {
                any_flagged = true;
                if let LabelState::Known(facet) = &mut self.trajectory.label {
                    facet.audience = Audience::Bounded {
                        base: Base::SelfOnly,
                        readers: Vec::new(),
                    };
                }
                self.sanitize.secrets_flagged = true;
                self.sanitize.confidentiality = Confidentiality::Secret;
                reasons.push("secret detected".to_owned());
            }
            highlights.extend(insp.highlights);
        }

        FrameVerdict {
            any_flagged,
            any_unknown,
            reasons,
            highlights,
            total_bytes,
            total_views,
            all_settled,
        }
    }

    /// Handle an oversize or invalid-UTF-8 frame from the MCP client.
    fn handle_bad_client_frame(&self, reason: &str, bytes: Option<usize>) -> Option<String> {
        let mut fields = vec![
            ("direction".to_owned(), Value::Str("request".to_owned())),
            ("mode".to_owned(), Value::Str(self.mode.name().to_owned())),
            ("verdict".to_owned(), Value::Str("unknown".to_owned())),
            ("reason".to_owned(), Value::Str(reason.to_owned())),
        ];
        if let Some(n) = bytes {
            fields.push((
                "bytes".to_owned(),
                Value::Int(i64::try_from(n).unwrap_or(i64::MAX)),
            ));
        }
        self.write_audit(&Value::Object(fields));
        if self.mode == ProxyMode::Enforce {
            Some(json_rpc_error(&Value::Null, -32700, reason))
        } else {
            None
        }
    }

    /// Handle an oversize or invalid-UTF-8 frame from the child MCP server.
    fn handle_bad_server_frame(&self, reason: &str, bytes: Option<usize>) -> ServerAction {
        let mut fields = vec![
            ("direction".to_owned(), Value::Str("response".to_owned())),
            ("mode".to_owned(), Value::Str(self.mode.name().to_owned())),
            ("verdict".to_owned(), Value::Str("unknown".to_owned())),
            ("reason".to_owned(), Value::Str(reason.to_owned())),
        ];
        if let Some(n) = bytes {
            fields.push((
                "bytes".to_owned(),
                Value::Int(i64::try_from(n).unwrap_or(i64::MAX)),
            ));
        }
        self.write_audit(&Value::Object(fields));
        if self.mode == ProxyMode::Enforce {
            ServerAction {
                to_client: Some(json_rpc_error(&Value::Null, -32004, reason)),
                to_child: None,
            }
        } else {
            ServerAction {
                to_client: None,
                to_child: None,
            }
        }
    }

    /// Inspect one client -> server JSON-RPC line.
    ///
    /// Returns `(forward_line_to_child, optional_immediate_reply_to_client)`.
    #[allow(
        clippy::too_many_lines,
        reason = "parses JSON-RPC tools/call, evaluates OpenAPPA policy, and records audit"
    )]
    pub(crate) fn handle_client_line(&mut self, line: &str) -> (Option<String>, Option<String>) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return (Some(line.to_owned()), None);
        }
        let Ok(msg) = json::parse(trimmed) else {
            let reason = "redeye: malformed JSON-RPC request refused";
            let reply = self.handle_bad_client_frame(reason, Some(trimmed.len()));
            if self.mode == ProxyMode::Enforce {
                return (None, reply);
            }
            return (Some(line.to_owned()), None);
        };
        // Refuse JSON-RPC batch arrays and non-object frames fail-closed so
        // batched `tools/call` items cannot bypass policy inspection.
        if !matches!(msg, Value::Object(_)) {
            let reason = "redeye: JSON-RPC batch or non-object request refused";
            let reply = self.handle_bad_client_frame(reason, Some(trimmed.len()));
            if self.mode == ProxyMode::Enforce {
                return (None, reply);
            }
            return (Some(line.to_owned()), None);
        }
        let has_method = msg.get("method").is_some();
        let has_reply = msg.get("result").is_some() || msg.get("error").is_some();
        if has_method && has_reply {
            let reason =
                "redeye: ambiguous JSON-RPC frame carrying both method and result/error refused";
            let reply = self.handle_bad_client_frame(reason, Some(trimmed.len()));
            if self.mode == ProxyMode::Enforce {
                return (None, reply);
            }
            return (Some(line.to_owned()), None);
        }
        // Client replies to server-initiated requests (e.g. `roots/list`, `ping`)
        // carry `result`/`error` and no `method`: forward without modifying
        // `self.pending` so they can neither overwrite an in-flight tool call
        // nor leak pending slots.
        if !has_method && has_reply {
            return (Some(line.to_owned()), None);
        }
        let method = msg.get("method").and_then(Value::as_str);
        if method != Some("tools/call") {
            // Track non-tools/call requests (those with a valid string `method`
            // and a non-null `id`) so legitimate responses (`initialize`,
            // `tools/list`, etc.) match while forged unsolicited replies fail closed.
            if method.is_some()
                && let Some(req_id) = msg.get("id")
                && !matches!(req_id, Value::Null)
            {
                let req_key = req_id.to_json_string();
                if self.pending.contains_key(&req_key) {
                    if self.mode == ProxyMode::Enforce {
                        return (
                            None,
                            Some(json_rpc_error(
                                req_id,
                                -32600,
                                "redeye: duplicate in-flight JSON-RPC request id refused",
                            )),
                        );
                    }
                    return (Some(line.to_owned()), None);
                }
                if self.pending.len() >= MAX_PENDING {
                    if self.mode == ProxyMode::Enforce {
                        let overflow_msg = "redeye: too many in-flight requests (fail closed)";
                        return (None, Some(json_rpc_error(req_id, -32005, overflow_msg)));
                    }
                    if let Some(oldest) = self.pending_order.pop_front() {
                        let _ = self.pending.remove(&oldest);
                    }
                }
                self.pending_order.push_back(req_key.clone());
                self.pending.insert(
                    req_key,
                    PendingCall::Control {
                        method: method.unwrap_or("request").to_owned(),
                    },
                );
            } else if !has_method && self.mode == ProxyMode::Enforce {
                let reason = "redeye: invalid JSON-RPC object missing method/result/error refused";
                let reply = self.handle_bad_client_frame(reason, Some(trimmed.len()));
                return (None, reply);
            }
            return (Some(line.to_owned()), None);
        }

        let id_val = msg.get("id").cloned().unwrap_or(Value::Null);
        let id_key = id_val.to_json_string();
        if !matches!(id_val, Value::Null)
            && self.pending.contains_key(&id_key)
            && self.mode == ProxyMode::Enforce
        {
            return (
                None,
                Some(json_rpc_error(
                    &id_val,
                    -32600,
                    "redeye: duplicate in-flight tools/call id refused",
                )),
            );
        }
        let params = msg.get("params");
        let tool_raw = params
            .and_then(|p| p.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        // Always scope tool names under this proxy's configured `--name` so a
        // server cannot borrow another server's policy by naming a tool `mcp/...`.
        if tool_raw.contains('/') && self.mode == ProxyMode::Enforce {
            let reason = format!(
                "redeye: tool name `{tool_raw}` contains `/` namespace separator (refused)"
            );
            let _ = self.handle_bad_client_frame(&reason, Some(trimmed.len()));
            return (None, Some(json_rpc_error(&id_val, -32001, &reason)));
        }
        let full_tool = format!("mcp/{}/{tool_raw}", self.server_name);

        // Pass ALL arguments to the evaluator so `redeye-core` enforces
        // `CALL_ARGUMENTS_MAX` (fail-closed `Bound` refusal on >32 args).
        let mut owned_args: Vec<(String, String)> = Vec::new();
        if let Some(arg_entries) = params
            .and_then(|p| p.get("arguments"))
            .and_then(Value::as_object)
        {
            for (k, v) in arg_entries {
                let s = match v {
                    Value::Str(s) => s.clone(),
                    other => other.to_json_string(),
                };
                owned_args.push((k.clone(), s));
            }
        }
        let args_ref: Vec<Argument<'_>> = owned_args
            .iter()
            .map(|(k, v)| Argument {
                name: k.as_str(),
                value: ArgValue::Str(v.as_str()),
            })
            .collect();
        let call = Call {
            tool: full_tool.as_str(),
            arguments: &args_ref,
        };
        let evidence = Evidence {
            policy: self.policy_digest,
            forwarded: &[],
            approvals: &[],
            annotation: None,
            sanitize: Some(self.sanitize),
        };

        let decision = evaluate(
            &self.policy,
            &self.policy_digest,
            &self.trajectory,
            &call,
            &evidence,
        );
        let (verdict_name, blocked, code, reason) = match &decision.outcome {
            Outcome::Allow => ("allow", false, 0, "allowed".to_owned()),
            Outcome::Ask(marks) => {
                let names: Vec<&str> = marks.iter().map(redeye_core::name::Name::as_str).collect();
                (
                    "ask",
                    true,
                    -32002,
                    format!(
                        "redeye: confirmation required for `{full_tool}` ({})",
                        names.join(", ")
                    ),
                )
            }
            Outcome::Deny(deny) => {
                let detail = if deny.name() == "flow-audience-missing" {
                    "flow-audience-missing: session audience narrowed to self; outbound call blocked by policy/DLP"
                } else {
                    deny.name()
                };
                (
                    "deny",
                    true,
                    -32001,
                    format!("redeye: denied `{full_tool}` ({detail})"),
                )
            }
            Outcome::Unknown(undecided) => {
                let msg = if undecided.name() == "flow-annotation-pending" {
                    format!(
                        "redeye: no policy contract for `{full_tool}` (see docs/POLICY.md; {})",
                        undecided.name()
                    )
                } else {
                    format!("redeye: undecided for `{full_tool}` ({})", undecided.name())
                };
                ("unknown", true, -32003, msg)
            }
        };

        let mut audit_fields = vec![
            ("direction".to_owned(), Value::Str("request".to_owned())),
            ("tool".to_owned(), Value::Str(full_tool.clone())),
            ("mode".to_owned(), Value::Str(self.mode.name().to_owned())),
            ("verdict".to_owned(), Value::Str(verdict_name.to_owned())),
            ("reason".to_owned(), Value::Str(reason.clone())),
        ];
        if self.audit_text {
            audit_fields.push(("raw".to_owned(), Value::Str(trimmed.to_owned())));
        }
        self.write_audit(&Value::Object(audit_fields));

        if blocked && self.mode == ProxyMode::Enforce {
            return (None, Some(json_rpc_error(&id_val, code, &reason)));
        }

        // Fail closed in enforce mode if in-flight tracking reaches MAX_PENDING.
        if !matches!(id_val, Value::Null) && self.pending.len() >= MAX_PENDING {
            if self.mode == ProxyMode::Enforce {
                let overflow_msg = "redeye: too many in-flight tool calls (fail closed)";
                self.write_audit(&Value::Object(vec![
                    ("direction".to_owned(), Value::Str("request".to_owned())),
                    ("tool".to_owned(), Value::Str(full_tool)),
                    ("mode".to_owned(), Value::Str(self.mode.name().to_owned())),
                    ("verdict".to_owned(), Value::Str("unknown".to_owned())),
                    ("reason".to_owned(), Value::Str(overflow_msg.to_owned())),
                ]));
                return (None, Some(json_rpc_error(&id_val, -32005, overflow_msg)));
            }
            if let Some(oldest) = self.pending_order.pop_front() {
                let _ = self.pending.remove(&oldest);
            }
        }

        // Reserve declared effects and track sanitizer budget before dispatch.
        let _ = self.trajectory.reserve(&decision.obligations.effects);
        if decision.obligations.sanitized {
            self.sanitize.sanitized_calls_used =
                self.sanitize.sanitized_calls_used.saturating_add(1);
        }
        if !matches!(id_val, Value::Null) {
            if !self.pending.contains_key(&id_key) {
                self.pending_order.push_back(id_key.clone());
            }
            self.pending.insert(
                id_key,
                PendingCall::ToolCall {
                    name: full_tool,
                    obligations: decision.obligations,
                },
            );
        }
        (Some(line.to_owned()), None)
    }

    /// Inspect one server -> client JSON-RPC line.
    #[allow(
        clippy::too_many_lines,
        reason = "inspects all server frames, updates flow lattice, audits, and fails closed on enforce"
    )]
    pub(crate) fn handle_server_line(
        &mut self,
        line: &str,
        inspector: &TextInspector,
    ) -> ServerAction {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return ServerAction {
                to_client: Some(line.to_owned()),
                to_child: None,
            };
        }
        let Ok(msg) = json::parse(trimmed) else {
            let reason = "redeye: malformed or oversize server JSON-RPC frame refused";
            let action = self.handle_bad_server_frame(reason, Some(trimmed.len()));
            if self.mode == ProxyMode::Enforce {
                return action;
            }
            return ServerAction {
                to_client: Some(line.to_owned()),
                to_child: None,
            };
        };
        if !matches!(msg, Value::Object(_)) {
            let reason = "redeye: JSON-RPC batch or non-object server frame refused";
            let action = self.handle_bad_server_frame(reason, Some(trimmed.len()));
            if self.mode == ProxyMode::Enforce {
                return action;
            }
            return ServerAction {
                to_client: Some(line.to_owned()),
                to_child: None,
            };
        }
        let srv_has_method = msg.get("method").is_some();
        let srv_has_reply = msg.get("result").is_some() || msg.get("error").is_some();
        if srv_has_method && srv_has_reply {
            let reason = "redeye: ambiguous server JSON-RPC frame carrying both method and result/error refused";
            let action = self.handle_bad_server_frame(reason, Some(trimmed.len()));
            if self.mode == ProxyMode::Enforce {
                return action;
            }
            return ServerAction {
                to_client: Some(line.to_owned()),
                to_child: None,
            };
        }

        let blake3_hex =
            String::from_utf8(hex(&digest(1, trimmed.as_bytes())).to_vec()).unwrap_or_default();

        // 1. Server-initiated JSON-RPC request or notification (has `"method"`).
        if let Some(method) = msg.get("method").and_then(Value::as_str) {
            let mut texts = Vec::new();
            if let Some(params) = msg.get("params") {
                collect_inspectable_strings(params, None, &mut texts);
            }
            let verdict = self.inspect_texts(&texts, inspector);
            let verdict_name = if verdict.any_unknown {
                "unknown"
            } else if verdict.any_flagged {
                if self.model_used {
                    "flagged"
                } else {
                    "unsettled"
                }
            } else if self.model_used {
                "clean"
            } else {
                "prepass_only"
            };
            let mut audit_fields = vec![
                (
                    "direction".to_owned(),
                    Value::Str("server_message".to_owned()),
                ),
                ("method".to_owned(), Value::Str(method.to_owned())),
                ("mode".to_owned(), Value::Str(self.mode.name().to_owned())),
                ("verdict".to_owned(), Value::Str(verdict_name.to_owned())),
                (
                    "bytes".to_owned(),
                    Value::Int(i64::try_from(verdict.total_bytes).unwrap_or(i64::MAX)),
                ),
                ("blake3".to_owned(), Value::Str(blake3_hex)),
                (
                    "decoded_views".to_owned(),
                    Value::Int(i64::try_from(verdict.total_views).unwrap_or(i64::MAX)),
                ),
                ("settled".to_owned(), Value::Bool(verdict.all_settled)),
                (
                    "spans".to_owned(),
                    highlights_to_json(&verdict.highlights, self.audit_text),
                ),
            ];
            if self.audit_text {
                audit_fields.push(("raw".to_owned(), Value::Str(trimmed.to_owned())));
            }
            self.write_audit(&Value::Object(audit_fields));

            if (verdict.any_flagged || verdict.any_unknown) && self.mode == ProxyMode::Enforce {
                let reason_text = if verdict.reasons.is_empty() {
                    format!("redeye: blocked server `{method}` message")
                } else {
                    format!("redeye: blocked `{method}`: {}", verdict.reasons.join("; "))
                };
                let to_child = msg
                    .get("id")
                    .map(|req_id| json_rpc_error(req_id, -32001, &reason_text));
                return ServerAction {
                    to_client: None,
                    to_child,
                };
            }
            return ServerAction {
                to_client: Some(line.to_owned()),
                to_child: None,
            };
        }

        // 2. JSON-RPC response frame (must carry `result` or `error`).
        let id_val = msg.get("id").cloned();
        let matched = id_val.as_ref().and_then(|id| {
            let key = id.to_json_string();
            let entry = self.pending.remove(&key);
            if entry.is_some() {
                self.pending_order.retain(|k| k != &key);
            }
            entry
        });

        let (tool_name, matched_tool_call, unmatched) = match matched {
            Some(PendingCall::ToolCall { name, obligations }) => {
                self.trajectory.admit_result(&obligations.result);
                self.trajectory.complete(&obligations.effects);
                (name, true, false)
            }
            Some(PendingCall::Control { method }) => (format!("rpc/{method}"), false, false),
            None => ("<unmatched>".to_owned(), false, true),
        };

        // Collect every inspectable text carrier from BOTH `result` and `error`
        // (`content[].text`, `content[].resource.text`, `resource.uri`,
        // `structuredContent`, `error.message`, `error.data`, etc.).
        let mut texts = Vec::new();
        if let Some(result) = msg.get("result") {
            collect_inspectable_strings(result, None, &mut texts);
        }
        if let Some(err_obj) = msg.get("error") {
            collect_inspectable_strings(err_obj, None, &mut texts);
        }

        let mut verdict = self.inspect_texts(&texts, inspector);

        // Fail closed on missing or unmatched JSON-RPC response IDs.
        if id_val.is_none() {
            verdict.any_unknown = true;
            verdict
                .reasons
                .push("server response missing JSON-RPC id".to_owned());
        } else if unmatched {
            verdict.any_unknown = true;
            verdict
                .reasons
                .push("unmatched server response id refused".to_owned());
        }

        let verdict_name = if verdict.any_unknown {
            "unknown"
        } else if verdict.any_flagged {
            if self.model_used {
                "flagged"
            } else {
                "unsettled"
            }
        } else if self.model_used {
            "clean"
        } else {
            "prepass_only"
        };

        let mut audit_fields = vec![
            ("direction".to_owned(), Value::Str("response".to_owned())),
            ("tool".to_owned(), Value::Str(tool_name.clone())),
            ("mode".to_owned(), Value::Str(self.mode.name().to_owned())),
            ("verdict".to_owned(), Value::Str(verdict_name.to_owned())),
            (
                "bytes".to_owned(),
                Value::Int(i64::try_from(verdict.total_bytes).unwrap_or(i64::MAX)),
            ),
            ("blake3".to_owned(), Value::Str(blake3_hex)),
            (
                "decoded_views".to_owned(),
                Value::Int(i64::try_from(verdict.total_views).unwrap_or(i64::MAX)),
            ),
            ("settled".to_owned(), Value::Bool(verdict.all_settled)),
            (
                "spans".to_owned(),
                highlights_to_json(&verdict.highlights, self.audit_text),
            ),
        ];
        if self.audit_text {
            audit_fields.push(("raw".to_owned(), Value::Str(trimmed.to_owned())));
        }
        self.write_audit(&Value::Object(audit_fields));

        if (verdict.any_flagged || verdict.any_unknown) && self.mode == ProxyMode::Enforce {
            let reason_text = if verdict.reasons.is_empty() {
                "flagged untrusted tool result".to_owned()
            } else {
                verdict.reasons.join("; ")
            };
            let span_note = if verdict.highlights.is_empty() {
                String::new()
            } else {
                let ranges: Vec<String> = verdict
                    .highlights
                    .iter()
                    .map(|h| format!("{}@{}..{}", h.question, h.raw.start, h.raw.end))
                    .collect();
                format!(" [spans: {}]", ranges.join(", "))
            };
            let reply_id = id_val.unwrap_or(Value::Null);
            if matched_tool_call && msg.get("result").is_some() {
                let replacement = Value::Object(vec![
                    ("jsonrpc".to_owned(), Value::Str("2.0".to_owned())),
                    ("id".to_owned(), reply_id),
                    (
                        "result".to_owned(),
                        Value::Object(vec![
                            ("isError".to_owned(), Value::Bool(true)),
                            (
                                "content".to_owned(),
                                Value::Array(vec![Value::Object(vec![
                                    ("type".to_owned(), Value::Str("text".to_owned())),
                                    (
                                        "text".to_owned(),
                                        Value::Str(format!(
                                            "[redeye blocked `{tool_name}`: {reason_text}{span_note}]"
                                        )),
                                    ),
                                ])]),
                            ),
                        ]),
                    ),
                ]);
                return ServerAction {
                    to_client: Some(format!("{}\n", replacement.to_json_string())),
                    to_child: None,
                };
            }
            return ServerAction {
                to_client: Some(json_rpc_error(
                    &reply_id,
                    -32004,
                    &format!("[redeye blocked `{tool_name}`: {reason_text}{span_note}]"),
                )),
                to_child: None,
            };
        }

        ServerAction {
            to_client: Some(line.to_owned()),
            to_child: None,
        }
    }
}

fn json_rpc_error(id: &Value, code: i64, message: &str) -> String {
    let resp = Value::Object(vec![
        ("jsonrpc".to_owned(), Value::Str("2.0".to_owned())),
        ("id".to_owned(), id.clone()),
        (
            "error".to_owned(),
            Value::Object(vec![
                ("code".to_owned(), Value::Int(code)),
                ("message".to_owned(), Value::Str(message.to_owned())),
            ]),
        ),
    ]);
    format!("{}\n", resp.to_json_string())
}

/// Verify that an explicitly configured `--audit` path is writable before
/// spawning the child MCP server (creating parent directories if needed).
///
/// # Errors
///
/// Returns an error string if the directory cannot be created or the file
/// cannot be opened for append.
pub(crate) fn verify_audit_writable(path: &std::path::Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create audit directory `{}`: {e}", parent.display()))?;
    }
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    opts.open(path)
        .map(|_| ())
        .map_err(|e| format!("cannot open audit log `{}`: {e}", path.display()))
}

/// Spawn `child_cmd` with `child_args` and proxy stdio JSON-RPC 2.0 until EOF or child exit.
///
/// # Errors
///
/// Returns an I/O error message if spawning or piping fails.
#[allow(
    clippy::too_many_lines,
    reason = "spawns child MCP process and relays bounded bidirectional stdio streams"
)]
pub(crate) fn run_stdio_proxy(
    cfg: ProxyConfig,
    child_cmd: &str,
    child_args: &[String],
) -> Result<i32, String> {
    let mut child = Command::new(child_cmd)
        .args(child_args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("failed to spawn `{child_cmd}`: {e}"))?;

    let child_stdin = Arc::new(Mutex::new(Some(
        child
            .stdin
            .take()
            .ok_or_else(|| "child stdin unavailable".to_owned())?,
    )));
    let child_stdout = child
        .stdout
        .take()
        .ok_or_else(|| "child stdout unavailable".to_owned())?;

    let session = Arc::new(Mutex::new(ProxySession::new(&cfg)?));
    let inspector = Arc::new(cfg.inspector);
    let client_out = Arc::new(Mutex::new(io::stdout()));

    // Thread 1: read bounded server stdout lines -> inspect -> write client stdout.
    let s_srv = Arc::clone(&session);
    let i_srv = Arc::clone(&inspector);
    let out_srv = Arc::clone(&client_out);
    let child_in_srv = Arc::clone(&child_stdin);
    let srv_handle = std::thread::spawn(move || {
        let mut reader = BufReader::new(child_stdout);
        loop {
            let action = match read_bounded_line(&mut reader, MAX_BYTES) {
                Ok(BoundedLine::Eof) | Err(_) => break,
                Ok(BoundedLine::Oversize { bytes }) => match s_srv.lock() {
                    Ok(guard) => guard.handle_bad_server_frame(
                        "redeye: server JSON-RPC frame exceeded 4 MiB wire limit (fail closed)",
                        Some(bytes),
                    ),
                    Err(_) => break,
                },
                Ok(BoundedLine::InvalidUtf8) => match s_srv.lock() {
                    Ok(guard) => guard.handle_bad_server_frame(
                        "redeye: server emitted non-UTF-8 JSON-RPC frame (fail closed)",
                        None,
                    ),
                    Err(_) => break,
                },
                Ok(BoundedLine::Line(line)) => match s_srv.lock() {
                    Ok(mut guard) => guard.handle_server_line(&line, &i_srv),
                    Err(_) => break,
                },
            };
            if let Some(reply) = action.to_client
                && let Ok(mut w) = out_srv.lock()
                && (w.write_all(reply.as_bytes()).is_err() || w.flush().is_err())
            {
                break;
            }
            if let Some(back) = action.to_child
                && let Ok(mut guard) = child_in_srv.lock()
                && let Some(w) = guard.as_mut()
            {
                let _ = w.write_all(back.as_bytes());
                let _ = w.flush();
            }
        }
    });

    // Main thread: read bounded client stdin lines -> inspect -> write child stdin (or immediate error).
    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    loop {
        let (to_child, to_client) = match read_bounded_line(&mut reader, MAX_BYTES) {
            Ok(BoundedLine::Eof) | Err(_) => break,
            Ok(BoundedLine::Oversize { bytes }) => match session.lock() {
                Ok(guard) => (
                    None,
                    guard.handle_bad_client_frame(
                        "redeye: client JSON-RPC frame exceeded 4 MiB wire limit",
                        Some(bytes),
                    ),
                ),
                Err(_) => break,
            },
            Ok(BoundedLine::InvalidUtf8) => match session.lock() {
                Ok(guard) => (
                    None,
                    guard.handle_bad_client_frame(
                        "redeye: client emitted non-UTF-8 JSON-RPC frame",
                        None,
                    ),
                ),
                Err(_) => break,
            },
            Ok(BoundedLine::Line(line)) => match session.lock() {
                Ok(mut guard) => guard.handle_client_line(&line),
                Err(_) => break,
            },
        };
        if let Some(reply) = to_client
            && let Ok(mut w) = client_out.lock()
        {
            let _ = w.write_all(reply.as_bytes());
            let _ = w.flush();
        }
        if let Some(fwd) = to_child
            && let Ok(mut guard) = child_stdin.lock()
            && let Some(w) = guard.as_mut()
            && (w.write_all(fwd.as_bytes()).is_err() || w.flush().is_err())
        {
            break;
        }
    }
    // Close the child's stdin pipe explicitly so the child exits even while
    // `srv_handle` still holds its `Arc` clone.
    if let Ok(mut guard) = child_stdin.lock() {
        let _ = guard.take();
    }
    let _ = srv_handle.join();
    let status = child
        .wait()
        .map_err(|e| format!("failed waiting on child: {e}"))?;
    Ok(status.code().unwrap_or(1))
}
