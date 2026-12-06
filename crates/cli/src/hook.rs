//! `redeye hook claude-code` integration (`install`, `pre-tool-use`,
//! `post-tool-use`, `user-prompt-submit`).
//!
//! Per Claude Code's hook protocol, structured JSON decisions on stdout
//! (`PreToolUse` `permissionDecision` and `PostToolUse` `decision: "block"`)
//! are honored only when the hook exits with status `0`.
//!
//! OpenAPPA session flow state (`trust`, `audience`, `secrets_flagged`,
//! `sanitized_calls_used`) is persisted per `session_id` under
//! `$REDEYE_HOME/state/flow-<session_id>.json` with `0700`/`0600` owner-only
//! permissions, serialized via an exclusive advisory file lock (`File::lock`)
//! and atomic temp-file + `rename` writes so concurrent hooks never lose
//! updates or observe half-written files. A present but unreadable or
//! corrupted state file fails closed.

use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{self, Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use redeye_core::eval::{SanitizeContext, Trajectory};
use redeye_core::flow::{Audience, Base, LabelState, Rank};
use redeye_core::ir::PolicyIr;
use redeye_core::label::Confidentiality;

use crate::json::{self, Value};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Options propagated into generated `redeye hook claude-code install` commands.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HookInstallOpts<'a> {
    /// Enforcement mode (`watch` or `enforce`).
    pub mode: &'a str,
    /// Optional custom policy TOML path.
    pub policy_path: Option<&'a str>,
    /// Optional explicit model kit directory.
    pub kit_dir: Option<&'a str>,
    /// Optional operating profile (`watch` or `balanced`).
    pub profile: Option<&'a str>,
    /// Optional explicit zero-text JSONL audit file path.
    pub audit_path: Option<&'a str>,
}

fn shell_quote(s: &str) -> String {
    if !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b':'))
    {
        s.to_owned()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

fn json_escape_str(s: &str) -> String {
    Value::Str(s.to_owned()).to_json_string()
}

/// Return the settings.json snippet for Claude Code (printed, never written unasked),
/// propagating every supplied `--mode`, `--policy`, `--kit`, `--profile`, and `--audit` flag.
#[must_use]
pub(crate) fn claude_code_install_snippet(opts: &HookInstallOpts<'_>) -> String {
    let mut prompt_cmd = "redeye hook claude-code user-prompt-submit".to_owned();
    let mut pre_cmd = format!("redeye hook claude-code pre-tool-use --mode {}", opts.mode);
    let mut post_cmd = format!("redeye hook claude-code post-tool-use --mode {}", opts.mode);

    if let Some(p) = opts.policy_path {
        let q = shell_quote(p);
        let _ = write!(prompt_cmd, " --policy {q}");
        let _ = write!(pre_cmd, " --policy {q}");
        let _ = write!(post_cmd, " --policy {q}");
    }
    if let Some(k) = opts.kit_dir {
        let q = shell_quote(k);
        let _ = write!(post_cmd, " --kit {q}");
    }
    if let Some(prof) = opts.profile {
        let q = shell_quote(prof);
        let _ = write!(post_cmd, " --profile {q}");
    }
    if let Some(a) = opts.audit_path {
        let q = shell_quote(a);
        let _ = write!(pre_cmd, " --audit {q}");
        let _ = write!(post_cmd, " --audit {q}");
    }

    let prompt_json = json_escape_str(&prompt_cmd);
    let pre_json = json_escape_str(&pre_cmd);
    let post_json = json_escape_str(&post_cmd);

    format!(
        r#"{{
  "hooks": {{
    "UserPromptSubmit": [
      {{
        "hooks": [
          {{
            "type": "command",
            "command": {prompt_json}
          }}
        ]
      }}
    ],
    "PreToolUse": [
      {{
        "matcher": ".*",
        "hooks": [
          {{
            "type": "command",
            "command": {pre_json}
          }}
        ]
      }}
    ],
    "PostToolUse": [
      {{
        "matcher": ".*",
        "hooks": [
          {{
            "type": "command",
            "command": {post_json}
          }}
        ]
      }}
    ]
  }}
}}
"#
    )
}

/// Map a Claude Code `tool_name` to a canonical `(server, tool)` pair matching
/// `mcp/<server>/<tool>` in `policies/mcp-default.toml`.
#[must_use]
pub(crate) fn map_claude_tool_pair(raw: &str) -> (String, String) {
    if let Some(rest) = raw.strip_prefix("mcp__")
        && let Some((server, tool)) = rest.split_once("__")
        && !server.is_empty()
        && !tool.is_empty()
        && !server.contains('/')
        && !tool.contains('/')
    {
        return (server.to_owned(), tool.to_owned());
    }
    match raw {
        "Read" => ("filesystem".to_owned(), "read_file".to_owned()),
        "Glob" | "Grep" | "LS" => ("filesystem".to_owned(), "list_directory".to_owned()),
        "Write" | "Edit" | "MultiEdit" | "NotebookEdit" => {
            ("filesystem".to_owned(), "write_file".to_owned())
        }
        "Bash" => ("shell".to_owned(), "exec".to_owned()),
        "WebSearch" => ("web".to_owned(), "search".to_owned()),
        "WebFetch" => ("web".to_owned(), "fetch".to_owned()),
        "Task" | "Agent" => ("agent".to_owned(), "delegate".to_owned()),
        other => ("claude".to_owned(), other.replace('/', "_")),
    }
}

/// Map a Claude Code `tool_name` to its canonical `mcp/<server>/<tool>` name.
#[must_use]
#[cfg(test)]
pub(crate) fn map_claude_tool_name(raw: &str) -> String {
    let (server, tool) = map_claude_tool_pair(raw);
    format!("mcp/{server}/{tool}")
}

fn state_dir_and_name(session_id: Option<&str>) -> (PathBuf, String) {
    let base = std::env::var_os("REDEYE_HOME").map_or_else(
        || {
            std::env::var_os("HOME").map_or_else(
                || PathBuf::from(".redeye"),
                |h| PathBuf::from(h).join(".local/share/redeye"),
            )
        },
        PathBuf::from,
    );
    let safe_id: String = session_id
        .unwrap_or("default")
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(64)
        .collect();
    let name = if safe_id.is_empty() {
        "default".to_owned()
    } else {
        safe_id
    };
    (base.join("state"), name)
}

/// Resolve the local state file for recording the user's current task prompt.
#[must_use]
pub(crate) fn task_state_path(session_id: Option<&str>) -> PathBuf {
    let (dir, name) = state_dir_and_name(session_id);
    dir.join(format!("task-{name}.txt"))
}

/// Resolve the default zero-text JSONL audit log path for Claude Code hooks.
#[must_use]
pub(crate) fn default_hook_audit_path() -> PathBuf {
    let base = std::env::var_os("REDEYE_HOME").map_or_else(
        || {
            std::env::var_os("HOME").map_or_else(
                || PathBuf::from(".redeye"),
                |h| PathBuf::from(h).join(".local/share/redeye"),
            )
        },
        PathBuf::from,
    );
    base.join("audit").join("claude-code.jsonl")
}

/// Append one zero-text JSONL audit record for a Claude Code hook event with
/// owner-only file permissions (`0o600` on Unix). If the parent directory does
/// not exist yet, it is created with `0o700` permissions; existing parent
/// directories are never re-moded.
///
/// # Errors
///
/// Returns an error string on directory creation, open, or write failure.
pub(crate) fn append_hook_audit(path: &Path, entry: &Value) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        ensure_private_dir(parent)?;
    }
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    let mut f = opts
        .open(path)
        .map_err(|e| format!("cannot open hook audit log `{}`: {e}", path.display()))?;
    writeln!(f, "{}", entry.to_json_string())
        .map_err(|e| format!("cannot write hook audit log `{}`: {e}", path.display()))
}

/// Resolve the local state file for persisted OpenAPPA session flow state.
#[must_use]
pub(crate) fn flow_state_path(session_id: Option<&str>) -> PathBuf {
    let (dir, name) = state_dir_and_name(session_id);
    dir.join(format!("flow-{name}.json"))
}

fn flow_lock_path(session_id: Option<&str>) -> PathBuf {
    let (dir, name) = state_dir_and_name(session_id);
    dir.join(format!("flow-{name}.lock"))
}

fn ensure_private_dir(dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("cannot create hook state dir: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

/// Atomically write a state file with owner-only permissions (`0o700` dir,
/// `0o600` file on Unix) via a unique sibling temp file + `fs::rename`.
///
/// # Errors
///
/// Returns an error string on directory creation, permission, write, sync, or
/// rename failure.
pub(crate) fn write_private_file(path: &Path, content: &str) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| "state file path has no parent directory".to_owned())?;
    ensure_private_dir(parent)?;

    let pid = std::process::id();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("state");
    let tmp_path = parent.join(format!(".{file_name}.tmp.{pid}.{seq}"));

    let write_res = (|| -> Result<(), String> {
        let mut opts = OpenOptions::new();
        opts.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        let mut f = opts
            .open(&tmp_path)
            .map_err(|e| format!("cannot create temp state file: {e}"))?;
        f.write_all(content.as_bytes())
            .map_err(|e| format!("cannot write temp state file: {e}"))?;
        f.sync_data()
            .map_err(|e| format!("cannot sync temp state file: {e}"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600));
        }
        fs::rename(&tmp_path, path).map_err(|e| format!("cannot rename state file: {e}"))
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

/// Persisted session flow state shared across `PreToolUse`, `PostToolUse`,
/// and `UserPromptSubmit` hook invocations for a given `session_id`.
#[derive(Clone, Debug)]
pub(crate) struct PersistedFlow {
    /// Current session OpenAPPA trajectory (trust rank and audience).
    pub trajectory: Trajectory,
    /// Current session outbound DLP sanitizer state.
    pub sanitize: SanitizeContext,
}

impl PersistedFlow {
    /// Load persisted flow state strictly (fails closed if the state file
    /// exists on disk but cannot be read or parsed).
    fn load_strict(path: &Path, policy: &PolicyIr) -> Result<Self, String> {
        let mut trajectory = Trajectory::root(policy);
        let mut sanitize = SanitizeContext {
            confidentiality: Confidentiality::Public,
            secrets_flagged: false,
            sanitized_calls_used: 0,
        };
        let raw = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Ok(Self {
                    trajectory,
                    sanitize,
                });
            }
            Err(e) => return Err(format!("cannot read persisted hook flow state: {e}")),
        };
        let val = json::parse(&raw)
            .map_err(|e| format!("corrupted hook flow state ({}); refusing", e.name()))?;
        if !matches!(val, Value::Object(_)) {
            return Err("corrupted hook flow state (non-object); refusing".to_owned());
        }
        let trust_rank = val
            .get("trust_rank")
            .and_then(Value::as_u64)
            .and_then(|r| u8::try_from(r).ok())
            .ok_or_else(|| "corrupted hook flow state (missing trust_rank); refusing".to_owned())?;
        let audience_self = val
            .get("audience_self_only")
            .and_then(Value::as_bool)
            .ok_or_else(|| {
                "corrupted hook flow state (missing audience_self_only); refusing".to_owned()
            })?;
        let secrets_flagged = val
            .get("secrets_flagged")
            .and_then(Value::as_bool)
            .ok_or_else(|| {
                "corrupted hook flow state (missing secrets_flagged); refusing".to_owned()
            })?;
        let sanitized_calls_used = val
            .get("sanitized_calls_used")
            .and_then(Value::as_u64)
            .and_then(|n| u16::try_from(n).ok())
            .ok_or_else(|| {
                "corrupted hook flow state (missing sanitized_calls_used); refusing".to_owned()
            })?;

        if let LabelState::Known(facet) = &mut trajectory.label {
            let max_rank = facet.trust.0;
            facet.trust = Rank(trust_rank.min(max_rank));
            if audience_self {
                facet.audience = Audience::Bounded {
                    base: Base::SelfOnly,
                    readers: Vec::new(),
                };
            }
        }
        if secrets_flagged {
            sanitize.secrets_flagged = true;
            sanitize.confidentiality = Confidentiality::Secret;
        }
        sanitize.sanitized_calls_used = sanitized_calls_used;
        Ok(Self {
            trajectory,
            sanitize,
        })
    }

    fn serialize(&self) -> String {
        let (trust_rank, audience_self_only) = match &self.trajectory.label {
            LabelState::Known(facet) => {
                let is_self = matches!(
                    facet.audience,
                    Audience::Bounded {
                        base: Base::SelfOnly,
                        ..
                    }
                );
                (i64::from(facet.trust.0), is_self)
            }
            LabelState::Unknown(_) | LabelState::Pending | LabelState::Incomplete => (0, true),
        };
        let obj = Value::Object(vec![
            ("trust_rank".to_owned(), Value::Int(trust_rank)),
            (
                "audience_self_only".to_owned(),
                Value::Bool(audience_self_only),
            ),
            (
                "secrets_flagged".to_owned(),
                Value::Bool(self.sanitize.secrets_flagged),
            ),
            (
                "sanitized_calls_used".to_owned(),
                Value::Int(i64::from(self.sanitize.sanitized_calls_used)),
            ),
        ]);
        obj.to_json_string()
    }

    /// Execute a read-modify-write transaction over `session_id`'s flow state
    /// under an exclusive OS file lock (`File::lock`), persisting updates
    /// atomically via temp-file + `fs::rename`.
    ///
    /// Fails closed if an existing flow state file is unreadable or corrupted.
    ///
    /// # Errors
    ///
    /// Returns an error string on lock, read, parse, or atomic save failure.
    pub(crate) fn with_locked<T, F>(
        session_id: Option<&str>,
        policy: &PolicyIr,
        f: F,
    ) -> Result<T, String>
    where
        F: FnOnce(&mut Self) -> Result<(T, bool), String>,
    {
        let lock_path = flow_lock_path(session_id);
        let parent = lock_path
            .parent()
            .ok_or_else(|| "lock path has no parent directory".to_owned())?;
        ensure_private_dir(parent)?;

        let mut opts = OpenOptions::new();
        opts.create(true).read(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        let lock_file = opts
            .open(&lock_path)
            .map_err(|e| format!("cannot open flow state lock: {e}"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = fs::set_permissions(&lock_path, fs::Permissions::from_mode(0o600));
        }
        lock_file
            .lock()
            .map_err(|e| format!("cannot acquire flow state lock: {e}"))?;

        let state_path = flow_state_path(session_id);
        let mut flow = Self::load_strict(&state_path, policy)?;
        let (out, should_save) = f(&mut flow)?;
        if should_save {
            write_private_file(&state_path, &flow.serialize())?;
        }
        drop(lock_file);
        Ok(out)
    }
}

/// Maximum total bytes scanned while searching an oversized hook event stream
/// for a top-level `session_id` (bounded O(1)-memory streaming scan).
const MAX_OVERSIZE_SCAN_BYTES: usize = 64 * 1024 * 1024;

/// Maximum bytes retained while scanning a JSON string value for `session_id`.
const MAX_SID_SCAN_BYTES: usize = 256;

/// Result of reading a bounded Claude Code hook event from stdin.
pub(crate) enum BoundedHookInput {
    /// Complete valid UTF-8 event within `max_bytes`.
    WithinLimit(String),
    /// Event exceeded `max_bytes` or contained invalid UTF-8; carries any
    /// top-level `session_id` extracted from the byte stream plus the refusal
    /// reason.
    Rejected {
        /// Human-readable refusal reason.
        reason: String,
        /// Best-effort top-level `session_id` extracted from the raw stream.
        session_id: Option<String>,
    },
}

#[derive(Clone, Copy, Debug)]
enum SidScanState {
    BeforeRoot,
    ExpectKey,
    InKey {
        escaped: bool,
        too_long: bool,
    },
    AfterKey {
        is_sid: bool,
    },
    ExpectSidValue,
    InSidValue {
        escaped: bool,
    },
    SkipValue {
        depth: usize,
        in_string: bool,
        escaped: bool,
    },
    Done,
}

/// O(1)-memory streaming scanner that extracts the top-level JSON string field
/// `"session_id"` from raw (possibly oversized, truncated, or non-UTF-8) hook
/// input without being spoofed by nested objects or strings inside
/// `tool_response`.
pub(crate) struct TopLevelSessionIdScanner {
    state: SidScanState,
    key_buf: Vec<u8>,
    val_buf: Vec<u8>,
    found: Option<String>,
}

impl TopLevelSessionIdScanner {
    /// Create a fresh scanner positioned before the root JSON object.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            state: SidScanState::BeforeRoot,
            key_buf: Vec::with_capacity(32),
            val_buf: Vec::with_capacity(64),
            found: None,
        }
    }

    /// Returns `true` once a top-level `session_id` was found or scanning terminated.
    #[must_use]
    pub(crate) fn is_done(&self) -> bool {
        matches!(self.state, SidScanState::Done)
    }

    /// Feed the next slice of raw bytes into the scanner.
    pub(crate) fn feed(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if self.is_done() {
                break;
            }
            self.step(b);
        }
    }

    /// Consume the scanner and return the extracted `session_id`, if any.
    #[must_use]
    pub(crate) fn finish(self) -> Option<String> {
        self.found
    }

    #[allow(
        clippy::too_many_lines,
        reason = "streaming JSON depth-1 byte state machine"
    )]
    fn step(&mut self, b: u8) {
        match self.state {
            SidScanState::Done => {}
            SidScanState::BeforeRoot => {
                if b.is_ascii_whitespace() {
                    return;
                }
                self.state = if b == b'{' {
                    SidScanState::ExpectKey
                } else {
                    SidScanState::Done
                };
            }
            SidScanState::ExpectKey => {
                if b.is_ascii_whitespace() || b == b',' {
                    return;
                }
                if b == b'"' {
                    self.key_buf.clear();
                    self.state = SidScanState::InKey {
                        escaped: false,
                        too_long: false,
                    };
                } else {
                    self.state = SidScanState::Done;
                }
            }
            SidScanState::InKey {
                mut escaped,
                mut too_long,
            } => {
                if escaped {
                    if self.key_buf.len() < 32 {
                        self.key_buf.push(b);
                    } else {
                        too_long = true;
                    }
                    escaped = false;
                    self.state = SidScanState::InKey { escaped, too_long };
                } else if b == b'\\' {
                    self.state = SidScanState::InKey {
                        escaped: true,
                        too_long,
                    };
                } else if b == b'"' {
                    let is_sid = !too_long && self.key_buf.as_slice() == b"session_id";
                    self.state = SidScanState::AfterKey { is_sid };
                } else {
                    if self.key_buf.len() < 32 {
                        self.key_buf.push(b);
                    } else {
                        too_long = true;
                    }
                    self.state = SidScanState::InKey { escaped, too_long };
                }
            }
            SidScanState::AfterKey { is_sid } => {
                if b.is_ascii_whitespace() {
                    return;
                }
                if b == b':' {
                    self.state = if is_sid {
                        SidScanState::ExpectSidValue
                    } else {
                        SidScanState::SkipValue {
                            depth: 1,
                            in_string: false,
                            escaped: false,
                        }
                    };
                } else {
                    self.state = SidScanState::Done;
                }
            }
            SidScanState::ExpectSidValue => {
                if b.is_ascii_whitespace() {
                    return;
                }
                if b == b'"' {
                    self.val_buf.clear();
                    self.state = SidScanState::InSidValue { escaped: false };
                } else {
                    self.state = SidScanState::SkipValue {
                        depth: 1,
                        in_string: false,
                        escaped: false,
                    };
                    self.step(b);
                }
            }
            SidScanState::InSidValue { escaped } => {
                if escaped {
                    if self.val_buf.len() < MAX_SID_SCAN_BYTES {
                        self.val_buf.push(b);
                    }
                    self.state = SidScanState::InSidValue { escaped: false };
                } else if b == b'\\' {
                    self.state = SidScanState::InSidValue { escaped: true };
                } else if b == b'"' {
                    self.found = String::from_utf8(self.val_buf.clone()).ok();
                    self.state = SidScanState::Done;
                } else if self.val_buf.len() < MAX_SID_SCAN_BYTES {
                    self.val_buf.push(b);
                }
            }
            SidScanState::SkipValue {
                mut depth,
                mut in_string,
                mut escaped,
            } => {
                if in_string {
                    if escaped {
                        escaped = false;
                    } else if b == b'\\' {
                        escaped = true;
                    } else if b == b'"' {
                        in_string = false;
                    }
                    self.state = SidScanState::SkipValue {
                        depth,
                        in_string,
                        escaped,
                    };
                } else {
                    match b {
                        b'"' => {
                            self.state = SidScanState::SkipValue {
                                depth,
                                in_string: true,
                                escaped: false,
                            };
                        }
                        b'{' | b'[' => {
                            depth = depth.saturating_add(1);
                            self.state = SidScanState::SkipValue {
                                depth,
                                in_string: false,
                                escaped: false,
                            };
                        }
                        b'}' | b']' => {
                            if depth <= 1 {
                                self.state = SidScanState::Done;
                            } else {
                                depth = depth.saturating_sub(1);
                                self.state = SidScanState::SkipValue {
                                    depth,
                                    in_string: false,
                                    escaped: false,
                                };
                            }
                        }
                        b',' if depth == 1 => {
                            self.state = SidScanState::ExpectKey;
                        }
                        _ => {}
                    }
                }
            }
        }
    }
}

/// Extract the top-level JSON `"session_id"` string from a raw byte slice
/// without requiring the full document to be valid UTF-8 or valid JSON.
#[must_use]
pub(crate) fn extract_top_level_session_id(raw: &[u8]) -> Option<String> {
    let mut scanner = TopLevelSessionIdScanner::new();
    scanner.feed(raw);
    scanner.finish()
}

/// Read a bounded hook event from stdin while tracking any top-level
/// `"session_id"` in O(1) memory even if the payload exceeds `max_bytes` or
/// contains invalid UTF-8.
pub(crate) fn read_bounded_hook_stdin(max_bytes: usize) -> BoundedHookInput {
    let mut stdin = io::stdin().lock();
    let mut scanner = TopLevelSessionIdScanner::new();
    let mut buf = Vec::new();
    let mut chunk = vec![0_u8; 64 * 1024];
    let mut total_read = 0_usize;
    let mut exceeded = false;

    loop {
        match stdin.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                let Some(slice) = chunk.get(..n) else {
                    break;
                };
                scanner.feed(slice);
                total_read = total_read.saturating_add(n);
                if !exceeded {
                    if buf.len().saturating_add(n) > max_bytes {
                        exceeded = true;
                        buf.clear();
                        buf.shrink_to_fit();
                        if scanner.is_done() {
                            break;
                        }
                    } else {
                        buf.extend_from_slice(slice);
                    }
                } else if scanner.is_done() || total_read >= MAX_OVERSIZE_SCAN_BYTES {
                    break;
                }
            }
            Err(e) => {
                return BoundedHookInput::Rejected {
                    reason: format!("cannot read stdin: {e}"),
                    session_id: scanner.finish(),
                };
            }
        }
    }

    if exceeded {
        return BoundedHookInput::Rejected {
            reason: format!("stdin exceeded {max_bytes}-byte limit"),
            session_id: scanner.finish(),
        };
    }

    match String::from_utf8(buf) {
        Ok(s) => BoundedHookInput::WithinLimit(s),
        Err(_) => BoundedHookInput::Rejected {
            reason: "stdin is not valid UTF-8".to_owned(),
            session_id: scanner.finish(),
        },
    }
}

/// Extract text payload from a Claude Code hook event JSON.
///
/// # Errors
///
/// Returns an error name if the JSON is malformed.
pub(crate) fn parse_hook_event(raw: &str) -> Result<Value, &'static str> {
    json::parse(raw).map_err(json::JsonError::name)
}

/// Extract a string representation of `tool_response` (string or serialized JSON).
#[must_use]
pub(crate) fn extract_tool_response_text(event: &Value) -> String {
    match event.get("tool_response") {
        Some(Value::Str(s)) => s.clone(),
        Some(other) => other.to_json_string(),
        None => event
            .get("tool_output")
            .map_or_else(String::new, |v| match v {
                Value::Str(s) => s.clone(),
                other => other.to_json_string(),
            }),
    }
}

/// Format a Claude Code `PreToolUse` hook decision response.
#[must_use]
pub(crate) fn pre_tool_response(decision: &str, reason: &str) -> String {
    Value::Object(vec![(
        "hookSpecificOutput".to_owned(),
        Value::Object(vec![
            (
                "hookEventName".to_owned(),
                Value::Str("PreToolUse".to_owned()),
            ),
            (
                "permissionDecision".to_owned(),
                Value::Str(decision.to_owned()),
            ),
            (
                "permissionDecisionReason".to_owned(),
                Value::Str(reason.to_owned()),
            ),
        ]),
    )])
    .to_json_string()
}

/// Format a Claude Code `PostToolUse` block/feedback response.
#[must_use]
pub(crate) fn post_tool_block_response(reason: &str) -> String {
    Value::Object(vec![
        ("decision".to_owned(), Value::Str("block".to_owned())),
        ("reason".to_owned(), Value::Str(reason.to_owned())),
    ])
    .to_json_string()
}
