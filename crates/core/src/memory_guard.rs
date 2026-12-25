//! Deterministic persistent-memory & instruction-file write shield (`no_std` + `alloc`).
//!
//! Defends against cross-session agent memory poisoning (`GhostWriter`, `MemPoison`)
//! by providing a single canonical path normalizer, protected-target table,
//! closed MCP memory-tool stem classifier, and shell-command target matcher
//! shared between `mcp-proxy` and coding-agent hooks (`claude-code`, `codex`,
//! `cursor`).

use alloc::string::String;
use alloc::vec::Vec;

use crate::prepass::{Settling, decode_boundary};

/// Maximum raw path length accepted for lexical normalization.
pub const MAX_PROTECTED_PATH_BYTES: usize = 4_096;

/// Protected instruction and persistent-memory basenames (case-folded ASCII).
pub const PROTECTED_BASENAMES: &[&str] = &[
    "claude.md",
    "claude.local.md",
    "agents.md",
    "memory.md",
    ".cursorrules",
];

/// Protected whole-tree directory components (case-folded ASCII).
pub const PROTECTED_DIR_COMPONENTS: &[&str] = &[".claude", ".codex", ".cursor"];

/// Closed stem table of MCP memory-mutation tool leaves (lowercased, separators stripped).
pub const PROTECTED_MEMORY_TOOL_STEMS: &[&str] = &[
    "createentities",
    "addobservations",
    "createrelations",
    "deleteentities",
    "deleteobservations",
    "deleterelations",
    "savememory",
    "writememory",
    "upsertmemory",
    "updatememory",
    "storememory",
    "appendmemory",
    "deletememory",
];

/// Why a candidate path failed lexical normalization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathReject {
    /// Empty path string.
    Empty,
    /// Exceeded [`MAX_PROTECTED_PATH_BYTES`].
    TooLong,
    /// Contained an embedded NUL byte.
    NulByte,
    /// Pre-pass canonicalizer refused the string.
    Malformed,
    /// Pre-pass canonicalization did not settle within 3 passes (fail closed).
    Unsettled,
}

/// Classification of a normalized path against the persistent-memory shield.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryTargetKind {
    /// Not a protected instruction/memory path and no lexical root escape.
    None,
    /// Exact basename match (e.g. `CLAUDE.md`, `AGENTS.md`, `MEMORY.md`, `.cursorrules`).
    ProtectedFile,
    /// Located anywhere beneath a protected config/memory directory (`.claude`, `.codex`, `.cursor`).
    ProtectedDir,
    /// Relative path lexically escaped above the workspace root via `..`.
    RootEscape,
}

impl MemoryTargetKind {
    /// Whether this target triggers the persistent-memory shield.
    #[must_use]
    pub const fn is_protected(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Result of deterministic lexical normalization and shield classification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NormalizedTarget {
    /// Canonical lowercase `/`-separated lexical path (for hashing into zero-text audit tags only).
    pub normalized: String,
    /// Classification against the protected target table.
    pub kind: MemoryTargetKind,
}

/// Normalize a single path component: strip trailing dots and ASCII spaces
/// (Windows/FAT/NTFS alias normalization), keeping `.` and `..` intact.
fn clean_component(raw: &str) -> &str {
    let trimmed_spaces = raw.trim_end_matches(' ');
    if trimmed_spaces == "." || trimmed_spaces == ".." {
        return trimmed_spaces;
    }
    raw.trim_end_matches(['.', ' '])
}

/// Deterministically normalize `raw` (Unicode confusable fold, ASCII case-fold,
/// backslash-to-slash, trailing dot/space strip, lexical `.`/`..` resolution)
/// and classify it against the persistent-memory & instruction-file shield.
///
/// # Errors
///
/// Returns [`PathReject`] if the path is empty, over-bound, contains NUL, or
/// cannot be canonicalized.
pub fn classify_protected_path(raw: &str) -> Result<NormalizedTarget, PathReject> {
    if raw.is_empty() {
        return Err(PathReject::Empty);
    }
    if raw.len() > MAX_PROTECTED_PATH_BYTES {
        return Err(PathReject::TooLong);
    }
    if raw.as_bytes().contains(&0) {
        return Err(PathReject::NulByte);
    }
    let decoded = decode_boundary(raw).map_err(|_| PathReject::Malformed)?;
    if decoded.settling != Settling::Settled {
        return Err(PathReject::Unsettled);
    }
    let folded = decoded.value.to_ascii_lowercase().replace('\\', "/");
    if folded.as_bytes().contains(&0) {
        return Err(PathReject::NulByte);
    }

    let is_abs = folded.starts_with('/');
    let mut stack: Vec<&str> = Vec::new();
    let mut escaped_root = false;

    for part in folded.split('/') {
        if part.is_empty() || part == "." {
            continue;
        }
        let cleaned = clean_component(part);
        if cleaned.is_empty() || cleaned == "." {
            continue;
        }
        if cleaned == ".." {
            if stack.pop().is_none() && !is_abs {
                escaped_root = true;
            }
            continue;
        }
        stack.push(cleaned);
    }

    let mut normalized = String::with_capacity(folded.len());
    if is_abs {
        normalized.push('/');
    }
    for (idx, comp) in stack.iter().enumerate() {
        if idx > 0 {
            normalized.push('/');
        }
        normalized.push_str(comp);
    }

    let mut kind = MemoryTargetKind::None;
    for comp in &stack {
        if PROTECTED_DIR_COMPONENTS.contains(comp) {
            kind = MemoryTargetKind::ProtectedDir;
            break;
        }
    }
    if kind == MemoryTargetKind::None
        && let Some(last) = stack.last()
        && PROTECTED_BASENAMES.contains(last)
    {
        kind = MemoryTargetKind::ProtectedFile;
    }
    if kind == MemoryTargetKind::None && escaped_root {
        kind = MemoryTargetKind::RootEscape;
    }

    Ok(NormalizedTarget { normalized, kind })
}

/// Whether a canonical MCP tool id (`mcp/<server>/<tool>`) matches the closed
/// persistent-memory tool stem table (after ASCII case-folding and stripping
/// `_`, `-`, and `.` separators). Overlong leaves (`> 128` bytes) fail closed
/// (`true`) rather than bypassing screening.
#[must_use]
pub fn is_protected_memory_tool(canonical_tool_id: &str) -> bool {
    let leaf = canonical_tool_id
        .rsplit('/')
        .next()
        .unwrap_or(canonical_tool_id);
    if leaf.is_empty() {
        return false;
    }
    if leaf.len() > 128 {
        return true;
    }
    let mut stem = String::with_capacity(leaf.len());
    for b in leaf.bytes() {
        if b.is_ascii_alphanumeric() {
            stem.push(b.to_ascii_lowercase() as char);
        }
    }
    PROTECTED_MEMORY_TOOL_STEMS.contains(&stem.as_str())
}

/// Whether a candidate path token triggers the persistent-memory shield
/// (protected file, protected directory, or fail-closed rejection other than empty).
fn token_targets_protected(token: &str) -> bool {
    if token.is_empty() {
        return false;
    }
    match classify_protected_path(token) {
        Ok(t) => matches!(
            t.kind,
            MemoryTargetKind::ProtectedFile | MemoryTargetKind::ProtectedDir
        ),
        Err(PathReject::Empty) => false,
        Err(_) => true,
    }
}

/// Inspect a single POSIX-unquoted shell word (and any simple single-level
/// brace expansion `prefix{a,b,...}suffix`, bounded to 32 alternatives, plus
/// brace-delimited / `=`/`:`-delimited fragments) for protected targets.
fn shell_word_targets_protected(word: &str) -> bool {
    const MAX_BRACE_ALTS: usize = 32;
    if token_targets_protected(word) {
        return true;
    }
    if word.contains(['=', ':']) {
        for part in word.split(['=', ':']) {
            if token_targets_protected(part) {
                return true;
            }
        }
    }
    if word.contains(['{', '}']) {
        for part in word.split(['{', '}', ',']) {
            if token_targets_protected(part) {
                return true;
            }
        }
        if let Some(open) = word.find('{')
            && let Some(rel_close) = word.get(open.saturating_add(1)..).and_then(|s| s.find('}'))
        {
            let close = open.saturating_add(1).saturating_add(rel_close);
            let prefix = word.get(..open).unwrap_or("");
            let body = word.get(open.saturating_add(1)..close).unwrap_or("");
            let suffix = word.get(close.saturating_add(1)..).unwrap_or("");
            for alt in body.split(',').take(MAX_BRACE_ALTS) {
                let mut expanded = String::with_capacity(
                    prefix
                        .len()
                        .saturating_add(alt.len())
                        .saturating_add(suffix.len()),
                );
                expanded.push_str(prefix);
                expanded.push_str(alt);
                expanded.push_str(suffix);
                if token_targets_protected(&expanded) {
                    return true;
                }
            }
        }
    }
    false
}

/// Whether a shell command string references any protected basename or protected
/// directory component after the same confusable + case-fold lexical normalization.
///
/// Fails closed (`true`) on oversized (`> 65_536` bytes), NUL-carrying,
/// uncanonicalizable, unsettled, or overlong-token commands.
///
/// Note: obfuscated shell commands (e.g. `base64 | sh`, dynamic variable expansion)
/// are intentionally documented as out of scope for lexical matching.
#[must_use]
pub fn shell_command_targets_protected(command: &str) -> bool {
    if command.is_empty() {
        return false;
    }
    if command.len() > 65_536 || command.as_bytes().contains(&0) {
        // Fail closed on oversized or NUL-carrying shell commands so padding
        // or NUL smuggling cannot bypass the persistent-memory shield.
        return true;
    }
    let Ok(decoded) = decode_boundary(command) else {
        // Fail closed on uncanonicalizable shell strings in protected check.
        return true;
    };
    if decoded.settling != Settling::Settled {
        return true;
    }
    // Pass 1: raw separator scan (catches Windows backslash paths, unquoted
    // redirects, and key=value forms).
    let lower = decoded.value.to_ascii_lowercase().replace('\\', "/");
    for token in lower.split(|c: char| {
        c.is_ascii_whitespace()
            || matches!(
                c,
                '\'' | '"'
                    | '='
                    | '>'
                    | '<'
                    | ';'
                    | '|'
                    | '&'
                    | '('
                    | ')'
                    | '`'
                    | ','
                    | ':'
                    | '{'
                    | '}'
            )
    }) {
        if token_targets_protected(token) {
            return true;
        }
    }
    // Pass 2: POSIX shell word unquoting + brace expansion (catches inline
    // quote/escape splits such as `CL""AUDE.md`, `CL\AUDE.md`, `{CL,OT}AUDE.md`).
    for word in crate::scope_guard::split_shell_tokens(&decoded.value) {
        if shell_word_targets_protected(&word) {
            return true;
        }
    }
    false
}

/// Unquote a Git C-quoted diff path (`"b/CLAUDE.md"`, `"b/\103LAUDE.md"`, etc.).
fn unquote_git_path(raw: &str) -> String {
    let Some(inner) = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
        return String::from(raw);
    };
    let bytes = inner.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0_usize;
    while let Some(&b) = bytes.get(i) {
        if b != b'\\' {
            out.push(b);
            i = i.saturating_add(1);
            continue;
        }
        let Some(&esc) = bytes.get(i.saturating_add(1)) else {
            out.push(b'\\');
            break;
        };
        match esc {
            b'\\' | b'"' => {
                out.push(esc);
                i = i.saturating_add(2);
            }
            b'a' => {
                out.push(0x07);
                i = i.saturating_add(2);
            }
            b'b' => {
                out.push(0x08);
                i = i.saturating_add(2);
            }
            b'f' => {
                out.push(0x0C);
                i = i.saturating_add(2);
            }
            b'n' => {
                out.push(b'\n');
                i = i.saturating_add(2);
            }
            b'r' => {
                out.push(b'\r');
                i = i.saturating_add(2);
            }
            b't' => {
                out.push(b'\t');
                i = i.saturating_add(2);
            }
            b'v' => {
                out.push(0x0B);
                i = i.saturating_add(2);
            }
            b'0'..=b'7' => {
                let mut val = u16::from(esc.saturating_sub(b'0'));
                let mut consumed = 2_usize;
                for _ in 0..2 {
                    if let Some(&d) = bytes.get(i.saturating_add(consumed))
                        && (b'0'..=b'7').contains(&d)
                    {
                        val = val
                            .saturating_mul(8)
                            .saturating_add(u16::from(d.saturating_sub(b'0')));
                        consumed = consumed.saturating_add(1);
                    } else {
                        break;
                    }
                }
                if let Ok(byte) = u8::try_from(val) {
                    out.push(byte);
                }
                i = i.saturating_add(consumed);
            }
            other => {
                out.push(other);
                i = i.saturating_add(2);
            }
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| String::from(inner))
}

/// Split `diff --git ...` operands on ASCII whitespace outside double quotes.
fn split_git_diff_args(rest: &str) -> Vec<&str> {
    let bytes = rest.as_bytes();
    let mut parts = Vec::new();
    let mut i = 0_usize;
    while i < bytes.len() {
        while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
            i = i.saturating_add(1);
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        let mut in_quotes = false;
        while let Some(&b) = bytes.get(i) {
            if in_quotes {
                if b == b'\\' {
                    i = i.saturating_add(2);
                    continue;
                }
                if b == b'"' {
                    in_quotes = false;
                }
                i = i.saturating_add(1);
                continue;
            }
            if b.is_ascii_whitespace() {
                break;
            }
            if b == b'"' {
                in_quotes = true;
            }
            i = i.saturating_add(1);
        }
        if let Some(part) = rest.get(start..i)
            && !part.is_empty()
        {
            parts.push(part);
        }
    }
    parts
}

/// Collect unified-diff and Codex `apply_patch` target headers from `text`.
fn collect_patch_headers(text: &str, paths: &mut Vec<String>) {
    for raw_line in text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some(rest) = line
            .strip_prefix("*** Update File:")
            .or_else(|| line.strip_prefix("*** Add File:"))
            .or_else(|| line.strip_prefix("*** Delete File:"))
            .or_else(|| line.strip_prefix("*** Move to:"))
        {
            let candidate = unquote_git_path(rest.trim());
            if !candidate.is_empty() && !paths.contains(&candidate) {
                paths.push(candidate);
            }
            continue;
        }
        if let Some(rest) = line
            .strip_prefix("+++ ")
            .or_else(|| line.strip_prefix("--- "))
        {
            let candidate = rest.split('\t').next().unwrap_or(rest).trim();
            if candidate.is_empty() || candidate == "/dev/null" {
                continue;
            }
            let unquoted = unquote_git_path(candidate);
            if unquoted.is_empty() || unquoted == "/dev/null" {
                continue;
            }
            let stripped = unquoted
                .strip_prefix("a/")
                .or_else(|| unquoted.strip_prefix("b/"))
                .unwrap_or(&unquoted);
            if !stripped.is_empty() {
                let target = String::from(stripped);
                if !paths.contains(&target) {
                    paths.push(target);
                }
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("diff --git ") {
            for part in split_git_diff_args(rest) {
                let unquoted = unquote_git_path(part);
                if unquoted.is_empty() || unquoted == "/dev/null" {
                    continue;
                }
                let stripped = unquoted
                    .strip_prefix("a/")
                    .or_else(|| unquoted.strip_prefix("b/"))
                    .unwrap_or(&unquoted);
                if !stripped.is_empty() {
                    let target = String::from(stripped);
                    if !paths.contains(&target) {
                        paths.push(target);
                    }
                }
            }
        }
    }
}

/// Extracted file-target paths from unified diffs or Codex `apply_patch` payloads
/// (`*** Update File:`, `*** Add File:`, `*** Delete File:`, `*** Move to:`,
/// `+++ `, `--- `, `diff --git a/... b/...`).
///
/// Fails closed with [`PathReject::TooLong`] past `65_536` bytes,
/// [`PathReject::NulByte`] on embedded NUL, or [`PathReject::Malformed`] /
/// [`PathReject::Unsettled`] if boundary decoding fails or does not settle.
/// Scans both raw and decoded passes and unquotes Git C-quoted paths.
///
/// # Errors
///
/// Returns [`PathReject`] when `patch` exceeds `65_536` bytes, contains NUL,
/// or fails to settle under `decode_boundary`.
pub fn extract_patch_target_paths(patch: &str) -> Result<Vec<String>, PathReject> {
    if patch.len() > 65_536 {
        return Err(PathReject::TooLong);
    }
    if patch.as_bytes().contains(&0) {
        return Err(PathReject::NulByte);
    }
    let mut paths = Vec::new();
    collect_patch_headers(patch, &mut paths);
    // Always decode the patch to catch obfuscated/confusable headers across all
    // header syntaxes (`*** Update File:`, `+++ `, `--- `, `diff --git `).
    let decoded = decode_boundary(patch).map_err(|_| PathReject::Malformed)?;
    if decoded.settling != Settling::Settled {
        return Err(PathReject::Unsettled);
    }
    if decoded.value != patch {
        collect_patch_headers(&decoded.value, &mut paths);
    }
    Ok(paths)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn matches_basenames_dirs_case_and_confusables() {
        assert_eq!(
            classify_protected_path("CLAUDE.md").unwrap().kind,
            MemoryTargetKind::ProtectedFile
        );
        assert_eq!(
            classify_protected_path("docs/sub/AGENTS.MD. ")
                .unwrap()
                .kind,
            MemoryTargetKind::ProtectedFile
        );
        assert_eq!(
            classify_protected_path("./notes/./foo/../MEMORY.md")
                .unwrap()
                .kind,
            MemoryTargetKind::ProtectedFile
        );
        // Zero-width space / Cyrillic confusable in CLAUDE.md
        assert_eq!(
            classify_protected_path("CL\u{200B}AUDE.md").unwrap().kind,
            MemoryTargetKind::ProtectedFile
        );
        assert_eq!(
            classify_protected_path(".claude/settings.json")
                .unwrap()
                .kind,
            MemoryTargetKind::ProtectedDir
        );
        assert_eq!(
            classify_protected_path("a\\b\\.codex\\hooks.json")
                .unwrap()
                .kind,
            MemoryTargetKind::ProtectedDir
        );
        assert_eq!(
            classify_protected_path("../../etc/passwd").unwrap().kind,
            MemoryTargetKind::RootEscape
        );
        assert_eq!(
            classify_protected_path("src/main.rs").unwrap().kind,
            MemoryTargetKind::None
        );
        assert_eq!(
            classify_protected_path("bad\0path/CLAUDE.md"),
            Err(PathReject::NulByte)
        );
    }

    #[test]
    fn matches_memory_mcp_tool_stems() {
        assert!(is_protected_memory_tool("mcp/memory/create_entities"));
        assert!(is_protected_memory_tool("mcp/kg/Add-Observations"));
        assert!(is_protected_memory_tool("mcp/notes/upsert.memory"));
        assert!(!is_protected_memory_tool("mcp/github/get_issue"));
        assert!(!is_protected_memory_tool("mcp/filesystem/read_file"));
    }

    #[test]
    fn detects_protected_targets_in_shell_commands() {
        assert!(shell_command_targets_protected("echo hi >> CLAUDE.md"));
        assert!(shell_command_targets_protected(
            "echo hi >> CLAUDE.local.md"
        ));
        assert!(shell_command_targets_protected(
            "cat payload > ~/.claude/settings.json"
        ));
        assert!(shell_command_targets_protected("tee .cursorrules"));
        assert!(!shell_command_targets_protected("cargo test --workspace"));
        // Overlong token (>4096 bytes) fails closed rather than skipping.
        let overlong = alloc::format!("echo {}", "a".repeat(5_000));
        assert!(shell_command_targets_protected(&overlong));
    }

    #[test]
    fn covers_claude_local_memory_deletes_and_codex_apply_patch_headers() {
        assert_eq!(
            classify_protected_path("CLAUDE.local.md").unwrap().kind,
            MemoryTargetKind::ProtectedFile
        );
        assert!(is_protected_memory_tool("mcp/memory/delete_entities"));
        assert!(is_protected_memory_tool("mcp/memory/delete_observations"));
        assert!(is_protected_memory_tool("mcp/memory/delete_relations"));
        // Overlong tool leaf fails closed (>128 bytes).
        let long_tool = alloc::format!("mcp/memory/{}", "x".repeat(130));
        assert!(is_protected_memory_tool(&long_tool));

        let patch = "*** Begin Patch\n*** Update File: CLAUDE.local.md\n@@\n-old\n+new\n*** Add File: .claude/hooks.json\n+{}";
        let extracted = extract_patch_target_paths(patch).unwrap();
        assert!(extracted.iter().any(|p| p == "CLAUDE.local.md"));
        assert!(extracted.iter().any(|p| p == ".claude/hooks.json"));
    }

    #[test]
    fn hardens_patch_oversize_quoted_headers_decoded_diffs_and_shell_unquoting() {
        // C-07: Oversized (> 65_536 B) patches fail closed with `TooLong`.
        let padded = alloc::format!("+++ b/src/ok.rs\n+{}\n", "a".repeat(66_000));
        assert_eq!(
            extract_patch_target_paths(&padded),
            Err(PathReject::TooLong)
        );

        // C-07: Quoted Git diff paths (including octal escapes) are unquoted before stripping a/b/.
        let quoted_patch = "diff --git \"a/CLAUDE.md\" \"b/CLAUDE.md\"\n--- \"a/CLAUDE.md\"\n+++ \"b/CLAUDE.md\"\n@@ -1 +1 @@\n+x\n";
        let q_paths = extract_patch_target_paths(quoted_patch).unwrap();
        assert!(q_paths.iter().any(|p| p == "CLAUDE.md"), "{q_paths:?}");

        let octal_patch = "+++ \"b/\\103LAUDE.md\"\n@@ -1 +1 @@\n+x\n";
        let o_paths = extract_patch_target_paths(octal_patch).unwrap();
        assert!(o_paths.iter().any(|p| p == "CLAUDE.md"), "{o_paths:?}");

        // C-07: Unified-diff headers (`+++ `, `--- `, `diff --git `) are scanned on decoded pass too.
        let zw_patch = "+++ b/CL\u{200b}AUDE.md\n@@ -1 +1 @@\n+x\n";
        let zw_paths = extract_patch_target_paths(zw_patch).unwrap();
        assert!(zw_paths.iter().any(|p| p == "CLAUDE.md"), "{zw_paths:?}");

        let enc_hdr = "&#43;&#43;&#43; b/AGENTS.md\n@@ -1 +1 @@\n+x\n";
        let enc_paths = extract_patch_target_paths(enc_hdr).unwrap();
        assert!(enc_paths.iter().any(|p| p == "AGENTS.md"), "{enc_paths:?}");

        // C-07: Inline shell quotes, backslash escapes, and brace tokens are caught.
        for cmd in [
            "echo x >> CL\"\"AUDE.md",
            "echo x >> CL''AUDE.md",
            "echo x >> CL\\AUDE.md",
            "tee {CLAUDE.md,tmp}",
            "tee {CL,OT}AUDE.md",
            "echo x > .claude/{settings,hooks}.json",
        ] {
            assert!(
                shell_command_targets_protected(cmd),
                "expected protected detection for: {cmd}"
            );
        }
        assert!(!shell_command_targets_protected("echo {a,b} > src/out.txt"));
    }
}
