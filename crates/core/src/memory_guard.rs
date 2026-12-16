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
    let lower = decoded.value.to_ascii_lowercase().replace('\\', "/");
    for token in lower.split(|c: char| {
        c.is_ascii_whitespace()
            || matches!(
                c,
                '\'' | '"' | '=' | '>' | '<' | ';' | '|' | '&' | '(' | ')' | '`' | ',' | ':'
            )
    }) {
        if token.is_empty() {
            continue;
        }
        match classify_protected_path(token) {
            Ok(t) => {
                if matches!(
                    t.kind,
                    MemoryTargetKind::ProtectedFile | MemoryTargetKind::ProtectedDir
                ) {
                    return true;
                }
            }
            Err(PathReject::Empty) => {}
            Err(_) => {
                // Fail closed on overlong, NUL, malformed, or unsettled tokens.
                return true;
            }
        }
    }
    false
}

/// Extracted file-target paths from unified diffs or Codex `apply_patch` payloads
/// (`*** Update File:`, `*** Add File:`, `*** Delete File:`, `*** Move to:`,
/// `+++ `, `--- `, `diff --git a/... b/...`).
///
/// Returns `Err(PathReject)` if the patch text itself fails boundary decoding,
/// is unsettled, or contains embedded NUL bytes; otherwise returns every raw
/// target path string named in patch headers (for lexical classification and
/// on-disk symlink inspection).
///
/// # Errors
///
/// Returns [`PathReject`] when `patch` contains NUL or fails to settle under
/// `decode_boundary`.
pub fn extract_patch_target_paths(patch: &str) -> Result<Vec<String>, PathReject> {
    if patch.as_bytes().contains(&0) {
        return Err(PathReject::NulByte);
    }
    let mut paths = Vec::new();
    for raw_line in patch.lines() {
        let line = raw_line.trim_end_matches('\r');
        // Fail closed if any header-shaped line fails to settle.
        if let Some(rest) = line
            .strip_prefix("*** Update File:")
            .or_else(|| line.strip_prefix("*** Add File:"))
            .or_else(|| line.strip_prefix("*** Delete File:"))
            .or_else(|| line.strip_prefix("*** Move to:"))
        {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                paths.push(String::from(trimmed));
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
            let stripped = candidate
                .strip_prefix("a/")
                .or_else(|| candidate.strip_prefix("b/"))
                .unwrap_or(candidate);
            if !stripped.is_empty() {
                paths.push(String::from(stripped));
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("diff --git ") {
            for part in rest.split_whitespace() {
                let stripped = part
                    .strip_prefix("a/")
                    .or_else(|| part.strip_prefix("b/"))
                    .unwrap_or(part);
                if !stripped.is_empty() {
                    paths.push(String::from(stripped));
                }
            }
        }
    }
    // Also decode the entire patch to catch obfuscated/confusable headers like
    // `*** Update File: CL\u{200b}AUDE.md` or percent/HTML-encoded `***`.
    if patch.len() <= 65_536 {
        let decoded = decode_boundary(patch).map_err(|_| PathReject::Malformed)?;
        if decoded.settling != Settling::Settled {
            return Err(PathReject::Unsettled);
        }
        if decoded.value != patch {
            for raw_line in decoded.value.lines() {
                let line = raw_line.trim_end_matches('\r');
                if let Some(rest) = line
                    .strip_prefix("*** Update File:")
                    .or_else(|| line.strip_prefix("*** Add File:"))
                    .or_else(|| line.strip_prefix("*** Delete File:"))
                    .or_else(|| line.strip_prefix("*** Move to:"))
                {
                    let trimmed = rest.trim();
                    if !trimmed.is_empty() {
                        paths.push(String::from(trimmed));
                    }
                }
            }
        }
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
}
