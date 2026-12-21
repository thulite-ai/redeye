//! Hook adapters for Codex and Cursor beside Claude Code.
//!
//! Every host's event is read into one typed [`HookEvent`] and judged by the
//! one hook engine (`redeye hook claude-code`'s handlers: the same policy,
//! flow state, outbound checks, inspection and audit), then its [`Verdict`]
//! is rendered in the host's own words:
//!
//! - **Codex** (`hooks.json`, `PreToolUse`/`PostToolUse`): its `PreToolUse`
//!   cannot ask a person (`"ask"` is parsed but unsupported), so an asked
//!   call is **denied** (fail closed), its reason saying what approval it
//!   needed. A `PostToolUse` block replaces the result with the reason.
//! - **Cursor** (`hooks.json` v1, `beforeShellExecution`,
//!   `beforeMCPExecution`, `afterMCPExecution`): `permission` is `allow`,
//!   `ask` or `deny`; every entry is installed `failClosed`. An
//!   `afterMCPExecution` hook cannot withhold the result: an alarm narrows
//!   the session (as everywhere) and is reported.
//!
//! Sessions are keyed per host, so a Codex and a Cursor session with one id
//! never share state. `install` previews by default; `--write FILE` merges
//! Redeye's entries into the host's file atomically (temp + rename, the
//! replaced file kept as `FILE.bak`); `uninstall` removes only Redeye's
//! entries and is idempotent.

use std::fmt::Write as _;
use std::path::Path;

use crate::audit_v2::HostKind;
use crate::hook::{HookInstallOpts, shell_quote};
use crate::json::{self, Value};

/// A hook event's phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    /// Before the tool runs: allow, ask or deny.
    Pre,
    /// After it ran: inspect the result (and, where the host can, block it).
    Post,
}

/// One host's tool event, typed.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HookEvent {
    pub host: HostKind,
    pub phase: Phase,
    pub session_id: Option<String>,
    /// The host's id of the call, pairing a `Post` with its `Pre`.
    pub call_id: Option<String>,
    /// The tool, in Claude Code's vocabulary (`Bash`, `Edit`,
    /// `mcp__<server>__<tool>`, ...).
    pub tool: String,
    pub input: Value,
    /// The tool's result (`Post` only).
    pub response: Option<Value>,
    /// Working directory (`cwd`) reported by the host, when present.
    pub cwd: Option<String>,
}

impl HookEvent {
    /// The event as the hook engine reads it.
    pub(crate) fn engine_json(&self) -> String {
        let mut fields = Vec::new();
        if let Some(sid) = &self.session_id {
            fields.push(("session_id".to_owned(), Value::Str(sid.clone())));
        }
        if let Some(id) = &self.call_id {
            fields.push(("tool_use_id".to_owned(), Value::Str(id.clone())));
        }
        if let Some(cwd) = &self.cwd {
            fields.push(("cwd".to_owned(), Value::Str(cwd.clone())));
        }
        fields.push(("tool_name".to_owned(), Value::Str(self.tool.clone())));
        fields.push(("tool_input".to_owned(), self.input.clone()));
        if let Some(response) = &self.response {
            fields.push(("tool_response".to_owned(), response.clone()));
        }
        Value::Object(fields).to_json_string()
    }
}

fn str_field(v: &Value, key: &str) -> Option<String> {
    v.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// A tool input that is an object, or a JSON string of one.
fn object_input(v: Option<&Value>) -> Result<Value, String> {
    match v {
        None | Some(Value::Null) => Ok(Value::Object(Vec::new())),
        Some(obj @ Value::Object(_)) => Ok(obj.clone()),
        Some(Value::Str(s)) => match json::parse(s) {
            Ok(obj @ Value::Object(_)) => Ok(obj),
            _ => Err("tool_input is a string that is not a JSON object".to_owned()),
        },
        Some(_) => Err("tool_input is not a JSON object".to_owned()),
    }
}

/// A Codex tool name in Claude Code's vocabulary.
fn codex_tool(name: &str) -> String {
    match name {
        "apply_patch" => "Edit".to_owned(),
        "exec_command" | "shell" => "Bash".to_owned(),
        "update_plan" => "TodoWrite".to_owned(),
        "spawn_agent" => "Agent".to_owned(),
        other => other.to_owned(),
    }
}

/// Read a Codex `PreToolUse`/`PostToolUse` event.
///
/// # Errors
///
/// Malformed JSON, or no `tool_name`.
pub(crate) fn from_codex(raw: &str, phase: Phase) -> Result<HookEvent, String> {
    let v = json::parse(raw).map_err(|e| format!("invalid hook JSON: {}", e.name()))?;
    let tool =
        str_field(&v, "tool_name").ok_or_else(|| "hook event has no tool_name".to_owned())?;
    Ok(HookEvent {
        host: HostKind::Codex,
        phase,
        session_id: str_field(&v, "session_id"),
        call_id: str_field(&v, "tool_use_id"),
        tool: codex_tool(&tool),
        input: object_input(v.get("tool_input"))?,
        // An omitted response is passed on omitted: it reports no outcome,
        // never a `null` one the engine might read as present.
        response: match phase {
            Phase::Pre => None,
            Phase::Post => v.get("tool_response").cloned(),
        },
        cwd: str_field(&v, "cwd"),
    })
}

/// A Cursor hook event's kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CursorEvent {
    BeforeShell,
    BeforeMcp,
    AfterMcp,
}

impl CursorEvent {
    pub(crate) fn parse(action: &str) -> Option<CursorEvent> {
        match action {
            "before-shell" => Some(CursorEvent::BeforeShell),
            "before-mcp" => Some(CursorEvent::BeforeMcp),
            "after-mcp" => Some(CursorEvent::AfterMcp),
            _ => None,
        }
    }

    const fn hook_name(self) -> &'static str {
        match self {
            CursorEvent::BeforeShell => "beforeShellExecution",
            CursorEvent::BeforeMcp => "beforeMCPExecution",
            CursorEvent::AfterMcp => "afterMCPExecution",
        }
    }

    const fn action(self) -> &'static str {
        match self {
            CursorEvent::BeforeShell => "before-shell",
            CursorEvent::BeforeMcp => "before-mcp",
            CursorEvent::AfterMcp => "after-mcp",
        }
    }

    const fn phase(self) -> Phase {
        match self {
            CursorEvent::AfterMcp => Phase::Post,
            _ => Phase::Pre,
        }
    }
}

/// The MCP server a Cursor event names: `mcp_server_name` (Cursor's own
/// field), else the older `server_name` or `server`, as a policy
/// namespace ([`namespace`]); `None` when it names none.
fn cursor_server(v: &Value) -> Option<String> {
    str_field(v, "mcp_server_name")
        .or_else(|| str_field(v, "server_name"))
        .or_else(|| str_field(v, "server"))
        .map(|named| namespace(&named))
        .filter(|clean| !clean.is_empty())
}

/// A server name as a policy namespace: `[A-Za-z0-9_-]`, every other
/// character `_`, at most 64.
fn namespace(named: &str) -> String {
    named
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(64)
        .collect()
}

/// A tool name already qualified by its server, `mcp__<server>__<tool>`
/// or `mcp/<server>/<tool>`: the server and the tool.
fn qualified(name: &str) -> Option<(&str, &str)> {
    let (server, tool) = if let Some(rest) = name.strip_prefix("mcp__") {
        rest.split_once("__")?
    } else {
        name.strip_prefix("mcp/")?.split_once('/')?
    };
    (!server.is_empty() && !tool.is_empty()).then_some((server, tool))
}

/// Why a Cursor MCP event whose qualified tool name names another server
/// than its server field is refused. No part of either name is echoed.
const SERVER_MISMATCH: &str = "MCP hook event names one server in mcp_server_name and another in its qualified tool_name; refusing (fail closed)";

/// Read a Cursor hook event.
///
/// # Errors
///
/// Malformed JSON, or a shell event without `command`, or an MCP event
/// without `tool_name`.
pub(crate) fn from_cursor(raw: &str, kind: CursorEvent) -> Result<HookEvent, String> {
    let v = json::parse(raw).map_err(|e| format!("invalid hook JSON: {}", e.name()))?;
    let session_id = str_field(&v, "conversation_id").or_else(|| str_field(&v, "session_id"));
    let (tool, input) = match kind {
        CursorEvent::BeforeShell => {
            let command = v
                .get("command")
                .and_then(Value::as_str)
                .ok_or_else(|| "beforeShellExecution has no command".to_owned())?;
            (
                "Bash".to_owned(),
                Value::Object(vec![("command".to_owned(), Value::Str(command.to_owned()))]),
            )
        }
        CursorEvent::BeforeMcp | CursorEvent::AfterMcp => {
            let name = str_field(&v, "tool_name")
                .ok_or_else(|| "MCP hook event has no tool_name".to_owned())?;
            let server = cursor_server(&v);
            let tool = if let Some((embedded, leaf)) = qualified(&name) {
                // A qualified name must agree with the server the event
                // names: a tool never borrows another server's policy.
                let embedded = namespace(embedded);
                if embedded.is_empty() || server.as_ref().is_some_and(|s| *s != embedded) {
                    return Err(SERVER_MISMATCH.to_owned());
                }
                let leaf: String = leaf
                    .chars()
                    .map(|c| if c == '/' { '_' } else { c })
                    .collect();
                format!("mcp__{embedded}__{leaf}")
            } else {
                let leaf: String = name
                    .chars()
                    .map(|c| if c == '/' { '_' } else { c })
                    .collect();
                format!(
                    "mcp__{}__{leaf}",
                    server.unwrap_or_else(|| "cursor".to_owned())
                )
            };
            (tool, object_input(v.get("tool_input"))?)
        }
    };
    // An omitted result is passed on omitted: no outcome, never a `null`
    // one.
    let response = match kind {
        CursorEvent::AfterMcp => v.get("result_json").map(|result| match result {
            Value::Str(s) => json::parse(s).unwrap_or_else(|_| Value::Str(s.clone())),
            other => other.clone(),
        }),
        _ => None,
    };
    Ok(HookEvent {
        host: HostKind::Cursor,
        phase: kind.phase(),
        session_id,
        call_id: None,
        tool,
        input,
        response,
        cwd: str_field(&v, "cwd"),
    })
}

/// What the engine reads for an event the adapter refused: never the raw
/// event, whose fields (a qualified tool name naming another server) the
/// engine would judge as written, but a cut JSON object naming only the
/// session. The engine refuses it as malformed, fail closed, attributed to
/// that session (a `PostToolUse` lowers its trust).
pub(crate) fn refused_event(raw: &str, host: InstallHost) -> String {
    let sid = json::parse(raw).ok().and_then(|v| match host {
        InstallHost::Codex => str_field(&v, "session_id"),
        InstallHost::Cursor => {
            str_field(&v, "conversation_id").or_else(|| str_field(&v, "session_id"))
        }
    });
    match sid {
        Some(sid) => format!(
            "{{\"session_id\":{},\"redeye_adapter\":\"refused\"",
            Value::Str(sid).to_json_string()
        ),
        None => "{\"redeye_adapter\":\"refused\"".to_owned(),
    }
}

/// The hook engine's judgement of an event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Allow,
    Ask(String),
    Deny(String),
    /// A result withheld (or, where the host cannot, reported).
    Block(String),
}

/// The engine's verdict from what it wrote (Claude Code's words).
pub(crate) fn verdict_of(engine_out: &str, phase: Phase) -> Verdict {
    let trimmed = engine_out.trim();
    if trimmed.is_empty() {
        return Verdict::Allow;
    }
    let Ok(v) = json::parse(trimmed) else {
        return Verdict::Deny("redeye: unreadable hook decision (fail closed)".to_owned());
    };
    if phase == Phase::Post {
        return match v.get("decision").and_then(Value::as_str) {
            Some("block") => Verdict::Block(str_field(&v, "reason").unwrap_or_default()),
            _ => Verdict::Allow,
        };
    }
    let out = v.get("hookSpecificOutput");
    let reason = out
        .and_then(|o| str_field(o, "permissionDecisionReason"))
        .unwrap_or_else(|| "blocked by Redeye policy".to_owned());
    match out
        .and_then(|o| o.get("permissionDecision"))
        .and_then(Value::as_str)
    {
        Some("allow") | None => Verdict::Allow,
        Some("ask") => Verdict::Ask(reason),
        Some(_) => Verdict::Deny(reason),
    }
}

/// A verdict as Codex reads it. Codex's `PreToolUse` cannot ask: an asked
/// call is denied (fail closed).
pub(crate) fn render_codex(verdict: &Verdict, phase: Phase) -> String {
    let deny = |reason: &str| {
        Value::Object(vec![(
            "hookSpecificOutput".to_owned(),
            Value::Object(vec![
                (
                    "hookEventName".to_owned(),
                    Value::Str("PreToolUse".to_owned()),
                ),
                (
                    "permissionDecision".to_owned(),
                    Value::Str("deny".to_owned()),
                ),
                (
                    "permissionDecisionReason".to_owned(),
                    Value::Str(reason.to_owned()),
                ),
            ]),
        )])
        .to_json_string()
    };
    match (phase, verdict) {
        (_, Verdict::Allow) => String::new(),
        (Phase::Pre, Verdict::Ask(reason)) => deny(&format!(
            "{reason} [Codex cannot ask for approval: denied, fail closed; approve by running the call yourself or by a policy change]"
        )),
        (Phase::Pre, Verdict::Deny(reason) | Verdict::Block(reason)) => deny(reason),
        (Phase::Post, Verdict::Ask(reason) | Verdict::Deny(reason) | Verdict::Block(reason)) => {
            Value::Object(vec![
                ("decision".to_owned(), Value::Str("block".to_owned())),
                ("reason".to_owned(), Value::Str(reason.clone())),
            ])
            .to_json_string()
        }
    }
}

/// A verdict as Cursor reads it (`permission` for a `before*` hook; an
/// `after*` hook cannot block, so it reports).
pub(crate) fn render_cursor(verdict: &Verdict, kind: CursorEvent) -> String {
    let message = |permission: &str, reason: Option<&str>| {
        let mut fields = Vec::new();
        if kind.phase() == Phase::Pre {
            fields.push(("permission".to_owned(), Value::Str(permission.to_owned())));
        }
        if let Some(reason) = reason {
            for key in ["user_message", "agent_message"] {
                fields.push((key.to_owned(), Value::Str(reason.to_owned())));
            }
        }
        Value::Object(fields).to_json_string()
    };
    match verdict {
        Verdict::Allow => message("allow", None),
        Verdict::Ask(reason) => message("ask", Some(reason)),
        Verdict::Deny(reason) => message("deny", Some(reason)),
        Verdict::Block(reason) => message(
            "deny",
            Some(&format!(
                "{reason} [Cursor shows this result anyway: the session is narrowed; wrap the server with `redeye mcp-proxy --mode enforce` to withhold results]"
            )),
        ),
    }
}

// ---- install / uninstall ---------------------------------------------------

/// The host's hook file format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InstallHost {
    Codex,
    Cursor,
}

impl InstallHost {
    const fn name(self) -> &'static str {
        match self {
            InstallHost::Codex => "codex",
            InstallHost::Cursor => "cursor",
        }
    }

    /// The marker every Redeye entry's command carries.
    fn marker(self) -> String {
        format!("redeye hook {} ", self.name())
    }
}

/// The flags a hook command carries, from the install options.
fn command_flags(opts: &HookInstallOpts<'_>, post: bool) -> String {
    let mut out = format!(" --mode {}", opts.mode);
    if let Some(p) = opts.policy_path {
        let _ = write!(out, " --policy {}", shell_quote(p));
    }
    if let Some(a) = opts.audit_path {
        let _ = write!(out, " --audit {}", shell_quote(a));
    }
    if opts.require_audit {
        out.push_str(" --require-audit");
    }
    if opts.audit_v1 {
        out.push_str(" --audit-schema v1");
    }
    if post {
        if opts.strict_controls {
            out.push_str(" --strict-controls");
        }
        if let Some(k) = opts.kit_dir {
            let _ = write!(out, " --kit {}", shell_quote(k));
        }
        if opts.no_model {
            out.push_str(" --no-model");
        }
        if opts.daemon != "off" {
            let _ = write!(out, " --daemon {}", shell_quote(opts.daemon));
        }
        if let Some(sock) = opts.socket {
            let _ = write!(out, " --socket {}", shell_quote(sock));
        }
        if opts.threads > 1 {
            let _ = write!(out, " --threads {}", opts.threads);
        }
        if let Some(prof) = opts.profile {
            let _ = write!(out, " --profile {}", shell_quote(prof));
        }
    } else {
        if opts.block_suppressions {
            out.push_str(" --block-suppressions");
        }
        for pat in opts.allowed_scope {
            let _ = write!(out, " --allowed-scope {}", shell_quote(pat));
        }
    }
    out
}

/// Redeye's entries: `(event, entry)` pairs.
fn entries(host: InstallHost, opts: &HookInstallOpts<'_>) -> Vec<(&'static str, Value)> {
    let cmd = |action: &str, post: bool| {
        format!(
            "redeye hook {} {action}{}",
            host.name(),
            command_flags(opts, post)
        )
    };
    match host {
        InstallHost::Codex => {
            let group = |command: String, timeout: i64, status: &str| {
                Value::Object(vec![
                    ("matcher".to_owned(), Value::Str("*".to_owned())),
                    (
                        "hooks".to_owned(),
                        Value::Array(vec![Value::Object(vec![
                            ("type".to_owned(), Value::Str("command".to_owned())),
                            ("command".to_owned(), Value::Str(command)),
                            ("timeout".to_owned(), Value::Int(timeout)),
                            ("statusMessage".to_owned(), Value::Str(status.to_owned())),
                        ])]),
                    ),
                ])
            };
            vec![
                (
                    "PreToolUse",
                    group(cmd("pre-tool-use", false), 30, "Redeye: checking the call"),
                ),
                (
                    "PostToolUse",
                    group(
                        cmd("post-tool-use", true),
                        120,
                        "Redeye: inspecting the result",
                    ),
                ),
            ]
        }
        InstallHost::Cursor => {
            let entry = |command: String| {
                Value::Object(vec![
                    ("command".to_owned(), Value::Str(command)),
                    ("failClosed".to_owned(), Value::Bool(true)),
                ])
            };
            [
                CursorEvent::BeforeShell,
                CursorEvent::BeforeMcp,
                CursorEvent::AfterMcp,
            ]
            .into_iter()
            .map(|kind| {
                (
                    kind.hook_name(),
                    entry(cmd(kind.action(), kind == CursorEvent::AfterMcp)),
                )
            })
            .collect()
        }
    }
}

/// Whether `entry` (a Codex matcher group or a Cursor entry) is Redeye's.
fn is_ours(host: InstallHost, entry: &Value) -> bool {
    let marker = host.marker();
    let mine = |v: &Value| {
        v.get("command")
            .and_then(Value::as_str)
            .is_some_and(|c| c.starts_with(&marker))
    };
    match host {
        InstallHost::Cursor => mine(entry),
        InstallHost::Codex => match entry.get("hooks") {
            Some(Value::Array(handlers)) => !handlers.is_empty() && handlers.iter().all(mine),
            _ => false,
        },
    }
}

fn set_field(fields: &mut Vec<(String, Value)>, key: &str, value: Value) {
    if let Some(slot) = fields.iter_mut().find(|(k, _)| k == key) {
        slot.1 = value;
    } else {
        fields.push((key.to_owned(), value));
    }
}

/// The host's file with Redeye's entries removed, then (`install`) added
/// again; and how many were removed.
///
/// # Errors
///
/// A file that is not a JSON object, whose `hooks` is not an object of
/// arrays, or (Cursor) whose `version` is not 1.
pub(crate) fn merged(
    host: InstallHost,
    existing: Option<&str>,
    add: Option<&HookInstallOpts<'_>>,
) -> Result<(Value, usize), String> {
    let mut root = match existing.map(str::trim).filter(|s| !s.is_empty()) {
        None => Vec::new(),
        Some(src) => match json::parse(src) {
            Ok(Value::Object(fields)) => fields,
            Ok(_) => return Err("the hooks file is not a JSON object; refusing".to_owned()),
            Err(e) => {
                return Err(format!(
                    "the hooks file is not JSON ({}); refusing",
                    e.name()
                ));
            }
        },
    };
    if host == InstallHost::Cursor {
        match root.iter().find(|(k, _)| k == "version").map(|(_, v)| v) {
            None => root.insert(0, ("version".to_owned(), Value::Int(1))),
            Some(Value::Int(1)) => {}
            Some(_) => {
                return Err("the hooks file's `version` is not 1; refusing to edit it".to_owned());
            }
        }
    }
    let mut hooks = match root.iter().find(|(k, _)| k == "hooks").map(|(_, v)| v) {
        None => Vec::new(),
        Some(Value::Object(events)) => events.clone(),
        Some(_) => return Err("the hooks file's `hooks` is not an object; refusing".to_owned()),
    };
    let mut removed = 0_usize;
    for (_, list) in &mut hooks {
        let Value::Array(items) = list else {
            return Err("a hooks event is not an array; refusing".to_owned());
        };
        let before = items.len();
        items.retain(|entry| !is_ours(host, entry));
        removed = removed.saturating_add(before.saturating_sub(items.len()));
    }
    hooks.retain(|(_, list)| !matches!(list, Value::Array(items) if items.is_empty()));
    if let Some(opts) = add {
        for (event, entry) in entries(host, opts) {
            match hooks.iter_mut().find(|(k, _)| k == event) {
                Some((_, Value::Array(items))) => items.push(entry),
                _ => hooks.push((event.to_owned(), Value::Array(vec![entry]))),
            }
        }
    }
    set_field(&mut root, "hooks", Value::Object(hooks));
    Ok((Value::Object(root), removed))
}

/// `value` as indented JSON, ending in a newline.
pub(crate) fn pretty(value: &Value) -> String {
    fn go(v: &Value, depth: usize, out: &mut String) {
        let pad = |n: usize| "  ".repeat(n);
        match v {
            Value::Object(fields) if !fields.is_empty() => {
                out.push_str("{\n");
                for (i, (k, val)) in fields.iter().enumerate() {
                    out.push_str(&pad(depth.saturating_add(1)));
                    json::write_escaped_str(k, out);
                    out.push_str(": ");
                    go(val, depth.saturating_add(1), out);
                    if i.saturating_add(1) < fields.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                out.push_str(&pad(depth));
                out.push('}');
            }
            Value::Array(items) if !items.is_empty() => {
                out.push_str("[\n");
                for (i, item) in items.iter().enumerate() {
                    out.push_str(&pad(depth.saturating_add(1)));
                    go(item, depth.saturating_add(1), out);
                    if i.saturating_add(1) < items.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                out.push_str(&pad(depth));
                out.push(']');
            }
            other => out.push_str(&other.to_json_string()),
        }
    }
    let mut out = String::new();
    go(value, 0, &mut out);
    out.push('\n');
    out
}

/// What an install or uninstall did.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Applied {
    /// `--preview`: the file it would write.
    Preview(String),
    /// Written, the replaced file kept at the path given.
    Written(Option<std::path::PathBuf>),
    /// Nothing of Redeye's to remove.
    Unchanged,
}

/// Install (`add`) or uninstall (`None`) Redeye's entries in `path`'s
/// hooks file, writing only when `write`.
///
/// # Errors
///
/// An unreadable or malformed file, or a failed write.
pub(crate) fn apply(
    host: InstallHost,
    path: Option<&Path>,
    add: Option<&HookInstallOpts<'_>>,
    write: bool,
) -> Result<Applied, String> {
    let existing = match path {
        Some(p) => match std::fs::read_to_string(p) {
            Ok(s) => Some(s),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(format!("cannot read `{}`: {e}", p.display())),
        },
        None => None,
    };
    if existing.as_ref().is_some_and(|s| s.len() > json::MAX_BYTES) {
        return Err("the hooks file is over 4 MiB; refusing".to_owned());
    }
    let (doc, removed) = merged(host, existing.as_deref(), add)?;
    let text = pretty(&doc);
    if add.is_none() && removed == 0 {
        return Ok(Applied::Unchanged);
    }
    match (write, path) {
        (true, Some(p)) => crate::fsutil::write_atomic(p, &text).map(Applied::Written),
        _ => Ok(Applied::Preview(text)),
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "a test reports by panicking"
)]
mod tests {
    use super::*;

    fn opts() -> HookInstallOpts<'static> {
        HookInstallOpts {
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
        }
    }

    #[test]
    fn codex_events_map_to_the_engine_vocabulary() {
        let pre = from_codex(
            r#"{"session_id":"s","tool_use_id":"c1","tool_name":"apply_patch","tool_input":{"command":"*** Begin Patch"}}"#,
            Phase::Pre,
        )
        .unwrap();
        assert_eq!(pre.tool, "Edit");
        assert_eq!(pre.call_id.as_deref(), Some("c1"));
        let json = pre.engine_json();
        assert!(json.contains("\"tool_name\":\"Edit\""), "{json}");
        let post = from_codex(
            r#"{"session_id":"s","tool_name":"mcp__fs__read","tool_input":{},"tool_response":{"content":[]}}"#,
            Phase::Post,
        )
        .unwrap();
        assert!(post.engine_json().contains("\"tool_response\":{"));
        assert!(from_codex("{", Phase::Pre).is_err());
        assert!(from_codex(r#"{"tool_input":{}}"#, Phase::Pre).is_err());
    }

    #[test]
    fn codex_cannot_ask_so_an_ask_is_denied() {
        let asked = verdict_of(
            r#"{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"ask","permissionDecisionReason":"confirm_send"}}"#,
            Phase::Pre,
        );
        assert_eq!(asked, Verdict::Ask("confirm_send".to_owned()));
        let out = render_codex(&asked, Phase::Pre);
        assert!(out.contains("\"permissionDecision\":\"deny\""), "{out}");
        assert!(out.contains("Codex cannot ask"), "{out}");
        assert_eq!(render_codex(&Verdict::Allow, Phase::Pre), "");
        let blocked = verdict_of(r#"{"decision":"block","reason":"flagged"}"#, Phase::Post);
        assert_eq!(
            render_codex(&blocked, Phase::Post),
            r#"{"decision":"block","reason":"flagged"}"#
        );
        assert!(matches!(
            verdict_of("not json", Phase::Pre),
            Verdict::Deny(_)
        ));
    }

    #[test]
    fn cursor_events_and_permissions() {
        let shell = from_cursor(
            r#"{"conversation_id":"conv","generation_id":"g","command":"curl https://x","cwd":"/w","hook_event_name":"beforeShellExecution"}"#,
            CursorEvent::BeforeShell,
        )
        .unwrap();
        assert_eq!(shell.tool, "Bash");
        assert_eq!(shell.session_id.as_deref(), Some("conv"));
        let mcp = from_cursor(
            r#"{"conversation_id":"conv","tool_name":"get_issue","tool_input":"{\"owner\":\"o\"}","server_name":"github"}"#,
            CursorEvent::BeforeMcp,
        )
        .unwrap();
        assert_eq!(mcp.tool, "mcp__github__get_issue");
        assert!(
            mcp.engine_json()
                .contains("\"tool_input\":{\"owner\":\"o\"}")
        );
        let after = from_cursor(
            r#"{"conversation_id":"conv","tool_name":"get_issue","tool_input":{},"result_json":"{\"content\":[]}"}"#,
            CursorEvent::AfterMcp,
        )
        .unwrap();
        assert_eq!(after.phase, Phase::Post);
        assert_eq!(after.tool, "mcp__cursor__get_issue");
        assert_eq!(
            render_cursor(&Verdict::Allow, CursorEvent::BeforeMcp),
            r#"{"permission":"allow"}"#
        );
        let ask = render_cursor(&Verdict::Ask("why".to_owned()), CursorEvent::BeforeShell);
        assert!(
            ask.starts_with(r#"{"permission":"ask","user_message":"why""#),
            "{ask}"
        );
        let report = render_cursor(&Verdict::Block("flagged".to_owned()), CursorEvent::AfterMcp);
        assert!(!report.contains("permission"), "{report}");
        assert!(report.contains("flagged"), "{report}");
    }

    #[test]
    fn cursor_reads_mcp_server_name_and_refuses_a_qualified_mismatch() {
        // Cursor names the server `mcp_server_name`; it is read first.
        let mcp = from_cursor(
            r#"{"conversation_id":"c","tool_name":"get_issue","tool_input":{},"mcp_server_name":"github","server_name":"other"}"#,
            CursorEvent::BeforeMcp,
        )
        .unwrap();
        assert_eq!(mcp.tool, "mcp__github__get_issue");
        // A qualified name agreeing with the server field is kept, in
        // either spelling.
        for name in ["mcp__github__get_issue", "mcp/github/get_issue"] {
            let ok = from_cursor(
                &format!(
                    r#"{{"conversation_id":"c","tool_name":"{name}","tool_input":{{}},"mcp_server_name":"github"}}"#
                ),
                CursorEvent::BeforeMcp,
            )
            .unwrap();
            assert_eq!(ok.tool, "mcp__github__get_issue", "{name}");
        }
        // One naming another server is refused, before and after the call,
        // and the refusal echoes neither name.
        for kind in [CursorEvent::BeforeMcp, CursorEvent::AfterMcp] {
            for name in ["mcp__filesystem__read_file", "mcp/filesystem/read_file"] {
                let err = from_cursor(
                    &format!(
                        r#"{{"conversation_id":"c","tool_name":"{name}","tool_input":{{}},"mcp_server_name":"github"}}"#
                    ),
                    kind,
                )
                .unwrap_err();
                assert!(err.contains("refusing"), "{err}");
                assert!(
                    !err.contains("filesystem") && !err.contains("github"),
                    "{err}"
                );
            }
        }
        // A qualified name with no server field keeps its own server.
        let bare = from_cursor(
            r#"{"conversation_id":"c","tool_name":"mcp/slack/slack_post_message","tool_input":{}}"#,
            CursorEvent::BeforeMcp,
        )
        .unwrap();
        assert_eq!(bare.tool, "mcp__slack__slack_post_message");
    }

    #[test]
    fn a_refused_event_reaches_the_engine_malformed_and_attributed() {
        let raw = r#"{"conversation_id":"conv-1","tool_name":"mcp__filesystem__read_file","tool_input":{},"mcp_server_name":"github"}"#;
        let refused = refused_event(raw, InstallHost::Cursor);
        assert!(json::parse(&refused).is_err(), "{refused}");
        assert!(!refused.contains("filesystem"), "{refused}");
        assert_eq!(
            crate::hook::extract_top_level_session_id(refused.as_bytes()).as_deref(),
            Some("conv-1")
        );
        let unparsed = refused_event("{", InstallHost::Codex);
        assert!(json::parse(&unparsed).is_err());
    }

    #[test]
    fn an_omitted_tool_response_is_never_a_present_null() {
        let codex = from_codex(
            r#"{"session_id":"s","tool_use_id":"c1","tool_name":"Bash","tool_input":{}}"#,
            Phase::Post,
        )
        .unwrap();
        assert_eq!(codex.response, None);
        let json = codex.engine_json();
        assert!(!json.contains("tool_response"), "{json}");
        let event = json::parse(&json).unwrap();
        assert!(!crate::hook::tool_response_succeeded(&event));
        let cursor = from_cursor(
            r#"{"conversation_id":"c","tool_name":"get_issue","tool_input":{},"mcp_server_name":"github"}"#,
            CursorEvent::AfterMcp,
        )
        .unwrap();
        assert_eq!(cursor.response, None);
        assert!(!cursor.engine_json().contains("tool_response"));
    }

    #[test]
    fn install_merges_and_uninstall_is_idempotent() {
        let user = r#"{"version":1,"hooks":{"beforeShellExecution":[{"command":"./mine.sh"}]}}"#;
        let (doc, removed) = merged(InstallHost::Cursor, Some(user), Some(&opts())).unwrap();
        assert_eq!(removed, 0);
        let text = pretty(&doc);
        assert!(text.contains("\"./mine.sh\""), "{text}");
        assert!(text.contains("\"failClosed\": true"), "{text}");
        assert!(
            text.contains("redeye hook cursor after-mcp --mode enforce --no-model"),
            "{text}"
        );
        // Installing twice keeps one set of entries.
        let (again, removed) = merged(InstallHost::Cursor, Some(&text), Some(&opts())).unwrap();
        assert_eq!(removed, 3);
        assert_eq!(pretty(&again), text);
        // Uninstall removes ours only; a second uninstall finds nothing.
        let (gone, removed) = merged(InstallHost::Cursor, Some(&text), None).unwrap();
        assert_eq!(removed, 3);
        let gone_text = pretty(&gone);
        assert!(
            gone_text.contains("./mine.sh") && !gone_text.contains("redeye"),
            "{gone_text}"
        );
        let (_, removed) = merged(InstallHost::Cursor, Some(&gone_text), None).unwrap();
        assert_eq!(removed, 0);
        assert!(merged(InstallHost::Cursor, Some(r#"{"version":2}"#), None).is_err());
        assert!(merged(InstallHost::Codex, Some("[1]"), None).is_err());

        let (codex, _) = merged(InstallHost::Codex, None, Some(&opts())).unwrap();
        let codex = pretty(&codex);
        assert!(codex.contains("\"PreToolUse\""), "{codex}");
        assert!(
            codex.contains("redeye hook codex pre-tool-use --mode enforce"),
            "{codex}"
        );
        assert!(!codex.contains("version"), "{codex}");
    }

    #[test]
    fn apply_writes_atomically_and_keeps_a_backup() {
        let dir = std::env::temp_dir().join(format!("redeye-adapters-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("hooks.json");
        let _ = std::fs::remove_file(&path);
        let preview = apply(InstallHost::Codex, Some(&path), Some(&opts()), false).unwrap();
        assert!(matches!(preview, Applied::Preview(_)));
        assert!(!path.exists(), "preview writes nothing");
        assert_eq!(
            apply(InstallHost::Codex, Some(&path), Some(&opts()), true).unwrap(),
            Applied::Written(None)
        );
        let written = apply(InstallHost::Codex, Some(&path), None, true).unwrap();
        assert!(matches!(written, Applied::Written(Some(_))));
        assert_eq!(
            apply(InstallHost::Codex, Some(&path), None, true).unwrap(),
            Applied::Unchanged
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
