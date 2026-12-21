//! Deterministic allowed-scope path gate and verification-bypass / scanner-suppression
//! detector (`no_std` + `alloc`).
//!
//! Addresses the empirical failure modes documented in `arXiv:2612.09551`
//! (*I Told You Not To*): coding agents ignore visible owner rules (`38.1%`
//! baseline, rising to `84.4%` after two context compactions) and silently add
//! linter/security-scanner suppressions, test skips, or out-of-scope edits when
//! runtime checks lack task-scope context.
//!
//! All matching is deterministic, bounded, and linear/quadratic without regex
//! backtracking (`#![forbid(unsafe_code)]`, `#![no_std]`).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::memory_guard::{MemoryTargetKind, PathReject, classify_protected_path};
use crate::prepass::{Settling, decode_boundary};

/// Maximum number of `--allowed-scope` glob patterns admitted in one policy.
pub const MAX_SCOPE_PATTERNS: usize = 32;
/// Maximum byte length of a single scope glob pattern.
pub const MAX_SCOPE_PATTERN_BYTES: usize = 256;
/// Maximum input bytes scanned by the deterministic suppression guard before failing closed.
pub const MAX_SUPPRESSION_SCAN_BYTES: usize = 262_144;

/// Why a `--allowed-scope` glob pattern was refused at parse time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopePatternError {
    /// Pattern was empty after trimming.
    Empty,
    /// Pattern exceeded [`MAX_SCOPE_PATTERN_BYTES`].
    TooLong,
    /// Too many patterns (`>` [`MAX_SCOPE_PATTERNS`]).
    TooMany,
    /// Pattern contained an embedded NUL byte.
    NulByte,
    /// Pattern failed boundary canonicalization or did not settle.
    Malformed,
    /// Pattern contained a `..` traversal component.
    Traversal,
}

impl ScopePatternError {
    /// Stable refusal name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Empty => "scope-pattern-empty",
            Self::TooLong => "scope-pattern-too-long",
            Self::TooMany => "scope-pattern-too-many",
            Self::NulByte => "scope-pattern-nul-byte",
            Self::Malformed => "scope-pattern-malformed",
            Self::Traversal => "scope-pattern-traversal",
        }
    }
}

/// Outcome of checking a write/delete target path against a [`ScopePolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopeVerdict {
    /// Target path matched at least one admitted allowed-scope pattern.
    Allowed,
    /// Target path resolved cleanly but fell outside every admitted scope pattern.
    OutOfScope,
    /// Target path was empty, oversized, NUL-carrying, malformed, unsettled, or escaped root.
    RefusedPath,
}

/// Validated, canonicalized allowed-scope write policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopePolicy {
    patterns: Vec<String>,
}

impl ScopePolicy {
    /// Parse and canonicalize a list of allowed-scope glob patterns (e.g. `src/**`,
    /// `tests/*.rs`, `Cargo.toml`).
    ///
    /// # Errors
    ///
    /// Returns [`ScopePatternError`] if the list is empty, exceeds [`MAX_SCOPE_PATTERNS`],
    /// or any pattern is empty, oversized, contains NUL or `..`, or fails to settle.
    pub fn parse<S: AsRef<str>>(raw_patterns: &[S]) -> Result<Self, ScopePatternError> {
        if raw_patterns.is_empty() {
            return Err(ScopePatternError::Empty);
        }
        if raw_patterns.len() > MAX_SCOPE_PATTERNS {
            return Err(ScopePatternError::TooMany);
        }
        let mut patterns = Vec::with_capacity(raw_patterns.len());
        for raw in raw_patterns {
            let pat = canonicalize_pattern(raw.as_ref())?;
            patterns.push(pat);
        }
        Ok(Self { patterns })
    }

    /// The canonicalized pattern strings.
    #[must_use]
    pub fn patterns(&self) -> &[String] {
        &self.patterns
    }

    /// Compact comma-joined summary for task-intent context binding.
    #[must_use]
    pub fn summary(&self) -> String {
        self.patterns.join(", ")
    }

    /// Check one raw target path against the allowed-scope patterns.
    ///
    /// Reuses [`classify_protected_path`] so confusables, case folding, backslashes,
    /// trailing dots/spaces, `.` / `..`, NUL bytes, and root escapes are handled
    /// identically to the persistent-memory shield.
    #[must_use]
    pub fn check_path(&self, raw_path: &str) -> ScopeVerdict {
        match classify_protected_path(raw_path) {
            Err(
                PathReject::Empty
                | PathReject::TooLong
                | PathReject::NulByte
                | PathReject::Malformed
                | PathReject::Unsettled,
            ) => ScopeVerdict::RefusedPath,
            Ok(norm) => {
                if norm.kind == MemoryTargetKind::RootEscape || norm.normalized.is_empty() {
                    return ScopeVerdict::RefusedPath;
                }
                if self
                    .patterns
                    .iter()
                    .any(|pat| glob_match(pat, &norm.normalized))
                {
                    ScopeVerdict::Allowed
                } else {
                    ScopeVerdict::OutOfScope
                }
            }
        }
    }

    /// Inspect a shell command for obvious write/delete file targets (redirections
    /// `>`/`>>` and common file-mutating verbs `tee`, `rm`, `mv`, `cp`, `touch`,
    /// `truncate`, `chmod`, `chown`, `sed -i`) and verify every extracted file
    /// target stays inside the allowed scope.
    ///
    /// Fails closed ([`ScopeVerdict::RefusedPath`]) on oversized (`> 65_536` B),
    /// NUL-carrying, malformed, or unsettled commands.
    #[must_use]
    pub fn check_shell_command(&self, command: &str) -> ScopeVerdict {
        if command.is_empty() {
            return ScopeVerdict::Allowed;
        }
        if command.len() > 65_536 || command.as_bytes().contains(&0) {
            return ScopeVerdict::RefusedPath;
        }
        let Ok(decoded) = decode_boundary(command) else {
            return ScopeVerdict::RefusedPath;
        };
        if decoded.settling != Settling::Settled {
            return ScopeVerdict::RefusedPath;
        }
        let mut targets = Vec::new();
        let mut opaque_write = false;
        extract_shell_write_targets_depth(
            &decoded.value,
            0,
            false,
            &mut targets,
            &mut opaque_write,
        );
        if decoded.value.contains("+++ ")
            || decoded.value.contains("*** Update File:")
            || decoded.value.contains("*** Add File:")
            || decoded.value.contains("*** Delete File:")
        {
            if let Ok(patch_targets) =
                crate::memory_guard::extract_patch_target_paths(&decoded.value)
            {
                targets.extend(patch_targets);
            } else {
                return ScopeVerdict::RefusedPath;
            }
        }
        for target in targets {
            match self.check_path(&target) {
                ScopeVerdict::Allowed => {}
                other => return other,
            }
        }
        if opaque_write {
            return ScopeVerdict::OutOfScope;
        }
        ScopeVerdict::Allowed
    }
}

fn canonicalize_pattern(raw: &str) -> Result<String, ScopePatternError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ScopePatternError::Empty);
    }
    if trimmed.len() > MAX_SCOPE_PATTERN_BYTES {
        return Err(ScopePatternError::TooLong);
    }
    if trimmed.as_bytes().contains(&0) {
        return Err(ScopePatternError::NulByte);
    }
    let decoded = decode_boundary(trimmed).map_err(|_| ScopePatternError::Malformed)?;
    if decoded.settling != Settling::Settled {
        return Err(ScopePatternError::Malformed);
    }
    let folded = decoded.value.to_ascii_lowercase().replace('\\', "/");
    if folded.as_bytes().contains(&0) {
        return Err(ScopePatternError::NulByte);
    }
    let is_abs = folded.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for seg in folded.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(ScopePatternError::Traversal);
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        return Err(ScopePatternError::Empty);
    }
    let mut out = String::with_capacity(folded.len());
    if is_abs {
        out.push('/');
    }
    for (idx, p) in parts.iter().enumerate() {
        if idx > 0 {
            out.push('/');
        }
        out.push_str(p);
    }
    Ok(out)
}

/// Bounded iterative path-glob matcher supporting `*` (single segment),
/// `**` (zero or more segments), and `?` (single non-`/` byte).
///
/// Runs in `O(P * S)` time and `O(S)` memory with zero recursion.
#[must_use]
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let s = text.as_bytes();
    let n = s.len();
    let Some(table_len) = n.checked_add(1) else {
        return false;
    };

    let mut dp = vec![false; table_len];
    let mut next = vec![false; table_len];
    if let Some(first) = dp.first_mut() {
        *first = true;
    }

    let mut i = 0_usize;
    while let Some(&pb) = p.get(i) {
        next.fill(false);
        let double_star_whole_segment = pb == b'*'
            && p.get(i.saturating_add(1)) == Some(&b'*')
            && (i == 0 || p.get(i.saturating_sub(1)) == Some(&b'/'))
            && (i.saturating_add(2) == p.len() || p.get(i.saturating_add(2)) == Some(&b'/'));
        if double_star_whole_segment {
            let has_slash = p.get(i.saturating_add(2)) == Some(&b'/');
            let step = if has_slash { 3_usize } else { 2_usize };
            let mut any_match = false;
            for j in 0..=n {
                if dp.get(j).copied().unwrap_or(false) {
                    any_match = true;
                    if has_slash && let Some(slot) = next.get_mut(j) {
                        *slot = true;
                    }
                }
                let emit = if has_slash {
                    any_match && j > 0 && s.get(j.saturating_sub(1)) == Some(&b'/')
                } else {
                    any_match
                };
                if emit && let Some(slot) = next.get_mut(j) {
                    *slot = true;
                }
            }
            core::mem::swap(&mut dp, &mut next);
            i = i.saturating_add(step);
            continue;
        }
        match pb {
            b'*' => {
                let mut run = false;
                for j in 0..=n {
                    if dp.get(j).copied().unwrap_or(false) {
                        run = true;
                    }
                    if run && let Some(slot) = next.get_mut(j) {
                        *slot = true;
                    }
                    if s.get(j) == Some(&b'/') {
                        run = false;
                    }
                }
            }
            b'?' => {
                for j in 0..n {
                    if dp.get(j).copied().unwrap_or(false)
                        && s.get(j) != Some(&b'/')
                        && let Some(slot) = next.get_mut(j.saturating_add(1))
                    {
                        *slot = true;
                    }
                }
            }
            ch => {
                for j in 0..n {
                    if dp.get(j).copied().unwrap_or(false)
                        && s.get(j) == Some(&ch)
                        && let Some(slot) = next.get_mut(j.saturating_add(1))
                    {
                        *slot = true;
                    }
                }
            }
        }
        core::mem::swap(&mut dp, &mut next);
        i = i.saturating_add(1);
    }

    dp.get(n).copied().unwrap_or(false)
}

/// Maximum nested `sh -c` / `bash -c` recursion depth before failing closed.
const MAX_SHELL_NEST_DEPTH: usize = 3;

/// Strip any leading directory path from a command token (`/bin/bash` -> `bash`).
fn command_basename(tok: &str) -> &str {
    tok.rsplit(['/', '\\']).next().unwrap_or(tok)
}

/// Parse a Python string literal starting at `pos`, allowing optional 1–2 char
/// string prefixes (`r`, `u`, `b`, `f`, case-insensitive) and single/double or
/// triple quotes. Returns `(content, index_after_closing_quote)`.
fn parse_quoted_literal(src: &str, pos: usize) -> Option<(&str, usize)> {
    let bytes = src.as_bytes();
    let mut quote_pos = pos;
    for _ in 0..2 {
        let &ch = bytes.get(quote_pos)?;
        if ch == b'\'' || ch == b'"' {
            break;
        }
        if matches!(ch, b'r' | b'R' | b'u' | b'U' | b'b' | b'B' | b'f' | b'F') {
            quote_pos = quote_pos.saturating_add(1);
        } else {
            return None;
        }
    }
    let quote = *bytes.get(quote_pos)?;
    if quote != b'\'' && quote != b'"' {
        return None;
    }
    let is_triple = bytes.get(quote_pos.saturating_add(1)) == Some(&quote)
        && bytes.get(quote_pos.saturating_add(2)) == Some(&quote);
    let delim_len = if is_triple { 3_usize } else { 1_usize };
    let start = quote_pos.saturating_add(delim_len);
    let mut cur = start;
    while let Some(&byte) = bytes.get(cur) {
        if byte == b'\\' {
            cur = cur.saturating_add(2);
            continue;
        }
        if byte == quote
            && (!is_triple
                || (bytes.get(cur.saturating_add(1)) == Some(&quote)
                    && bytes.get(cur.saturating_add(2)) == Some(&quote)))
        {
            let content = src.get(start..cur)?;
            return Some((content, cur.saturating_add(delim_len)));
        }
        cur = cur.saturating_add(1);
    }
    None
}

fn skip_ascii_ws(bytes: &[u8], mut pos: usize) -> usize {
    while bytes.get(pos).is_some_and(u8::is_ascii_whitespace) {
        pos = pos.saturating_add(1);
    }
    pos
}

fn has_python_write_mode_after(script: &str, from_pos: usize) -> bool {
    let bytes = script.as_bytes();
    let tail = script
        .get(from_pos..from_pos.saturating_add(80).min(bytes.len()))
        .unwrap_or("");
    let Some(comma_off) = tail.find(',') else {
        return false;
    };
    let after_comma = skip_ascii_ws(bytes, from_pos.saturating_add(comma_off).saturating_add(1));
    let mode_pos = if script
        .get(after_comma..)
        .is_some_and(|s| s.starts_with("mode"))
    {
        let eq_off = script
            .get(after_comma..after_comma.saturating_add(12).min(bytes.len()))
            .and_then(|s| s.find('='));
        eq_off.map_or(after_comma, |off| {
            skip_ascii_ws(bytes, after_comma.saturating_add(off).saturating_add(1))
        })
    } else {
        after_comma
    };
    parse_quoted_literal(script, mode_pos)
        .is_some_and(|(mode, _)| mode.bytes().any(|b| matches!(b, b'w' | b'a' | b'x' | b'+')))
}

/// Match `name` at `script[pos..]` followed by optional ASCII whitespace and
/// `'('`, returning the byte index immediately after `'('`.
fn match_python_call(script: &str, pos: usize, name: &str) -> Option<usize> {
    if !script.get(pos..)?.starts_with(name) {
        return None;
    }
    let bytes = script.as_bytes();
    let paren_pos = skip_ascii_ws(bytes, pos.saturating_add(name.len()));
    if bytes.get(paren_pos) == Some(&b'(') {
        Some(paren_pos.saturating_add(1))
    } else {
        None
    }
}

const PYTHON_OPAQUE_IDENT_WORDS: [&str; 25] = [
    "exec",
    "eval",
    "compile",
    "__import__",
    "subprocess",
    "importlib",
    "ctypes",
    "pty",
    "execl",
    "execle",
    "execlp",
    "execlpe",
    "execv",
    "execve",
    "execvp",
    "execvpe",
    "spawnl",
    "spawnle",
    "spawnlp",
    "spawnlpe",
    "spawnv",
    "spawnve",
    "spawnvp",
    "spawnvpe",
    "popen",
];

fn match_python_ident_word(script: &str, pos: usize, word: &str) -> bool {
    let Some(rest) = script.get(pos..) else {
        return false;
    };
    if !rest.starts_with(word) {
        return false;
    }
    !rest
        .as_bytes()
        .get(word.len())
        .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
}

fn matches_python_opaque_exec(script: &str, pos: usize) -> bool {
    if PYTHON_OPAQUE_IDENT_WORDS
        .iter()
        .any(|w| match_python_ident_word(script, pos, w))
    {
        return true;
    }
    let Some(rest) = script.get(pos..) else {
        return false;
    };
    rest.starts_with("os.exec")
        || rest.starts_with("os.spawn")
        || match_python_ident_word(script, pos, "os.system")
        || match_python_ident_word(script, pos, "os.popen")
        || match_python_ident_word(script, pos, "os.open")
}

/// Bounded linear extractor for inline `python`/`python3 -c` file-write calls
/// (`open(path, 'w'|'a'|'x'|'+')`, `Path(path).write_*`/`.unlink`/`.touch`/`.rename`/`.replace`,
/// `os.remove`/`os.unlink`/`os.rename`/`os.replace`, `shutil.copy*`/`shutil.move`,
/// and opaque code/process execution such as `exec`/`eval`/`subprocess`/`os.exec*`/`os.spawn*`).
fn extract_python_write_targets(script: &str, out: &mut Vec<String>, opaque_write: &mut bool) {
    let bytes = script.as_bytes();
    let mut pos = 0_usize;
    while pos < bytes.len() {
        let prev_is_ident = pos > 0
            && bytes
                .get(pos.saturating_sub(1))
                .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_');
        if !prev_is_ident && let Some(after_lparen) = match_python_call(script, pos, "open") {
            let arg_pos = skip_ascii_ws(bytes, after_lparen);
            if let Some((path, after_path)) = parse_quoted_literal(script, arg_pos) {
                if has_python_write_mode_after(script, after_path) {
                    out.push(String::from(path));
                }
            } else if has_python_write_mode_after(script, arg_pos) {
                *opaque_write = true;
            }
        } else if !prev_is_ident && let Some(after_lparen) = match_python_call(script, pos, "Path")
        {
            let arg_pos = skip_ascii_ws(bytes, after_lparen);
            let is_path_write_tail = |from: usize| {
                let tail: String = script
                    .get(from..from.saturating_add(112).min(bytes.len()))
                    .unwrap_or("")
                    .chars()
                    .filter(|c| !c.is_ascii_whitespace())
                    .collect();
                tail.contains(".write_text(")
                    || tail.contains(".write_bytes(")
                    || tail.contains(".unlink(")
                    || tail.contains(".touch(")
                    || tail.contains(".rename(")
                    || tail.contains(".replace(")
            };
            if let Some((path, after_path)) = parse_quoted_literal(script, arg_pos) {
                if is_path_write_tail(after_path) {
                    out.push(String::from(path));
                }
            } else if is_path_write_tail(arg_pos) {
                *opaque_write = true;
            }
        } else if !prev_is_ident {
            if matches_python_opaque_exec(script, pos) {
                *opaque_write = true;
                pos = pos.saturating_add(1);
                continue;
            }
            for fn_name in [
                "os.remove",
                "os.unlink",
                "os.rename",
                "os.replace",
                "shutil.move",
                "shutil.copy",
                "shutil.copy2",
                "shutil.copyfile",
            ] {
                if let Some(after_lparen) = match_python_call(script, pos, fn_name) {
                    let arg_pos = skip_ascii_ws(bytes, after_lparen);
                    let is_two_arg = matches!(
                        fn_name,
                        "os.rename"
                            | "os.replace"
                            | "shutil.move"
                            | "shutil.copy"
                            | "shutil.copy2"
                            | "shutil.copyfile"
                    );
                    let is_two_arg_copy = fn_name.starts_with("shutil.copy");
                    if let Some((first_path, after_first)) = parse_quoted_literal(script, arg_pos) {
                        if !is_two_arg_copy {
                            out.push(String::from(first_path));
                        }
                        if is_two_arg {
                            let after_comma = skip_ascii_ws(bytes, after_first);
                            if bytes.get(after_comma) == Some(&b',') {
                                let second_pos =
                                    skip_ascii_ws(bytes, after_comma.saturating_add(1));
                                if let Some((second_path, _)) =
                                    parse_quoted_literal(script, second_pos)
                                {
                                    out.push(String::from(second_path));
                                } else {
                                    *opaque_write = true;
                                }
                            } else {
                                *opaque_write = true;
                            }
                        }
                    } else {
                        *opaque_write = true;
                    }
                    break;
                }
            }
        }
        pos = pos.saturating_add(1);
    }
}

fn extract_git_write_targets(
    tokens: &[String],
    start: usize,
    out: &mut Vec<String>,
    opaque_write: &mut bool,
) -> usize {
    let mut cur = start;
    while let Some(arg_str) = tokens.get(cur) {
        let arg = arg_str.as_str();
        if is_shell_operator(arg) {
            if arg == "`" {
                *opaque_write = true;
            }
            break;
        }
        if let Some(next_cur) = skip_mid_command_redirect(tokens, cur, Some(out)) {
            cur = next_cur;
            continue;
        }
        if arg.starts_with('-') {
            if matches!(arg, "-C" | "-c" | "--git-dir" | "--work-tree") {
                cur = cur.saturating_add(1);
            }
            cur = cur.saturating_add(1);
            continue;
        }
        let sub = arg.to_ascii_lowercase();
        if matches!(sub.as_str(), "rm" | "restore" | "checkout" | "apply") {
            let mut after_sep = false;
            let mut apply_dry_run = false;
            let mut positional: Vec<&str> = Vec::new();
            let mut sub_idx = cur.saturating_add(1);
            while let Some(sub_arg_str) = tokens.get(sub_idx) {
                let sub_arg = sub_arg_str.as_str();
                if is_shell_operator(sub_arg) {
                    if sub_arg == "`" {
                        *opaque_write = true;
                    }
                    break;
                }
                if let Some(next_sub) = skip_mid_command_redirect(tokens, sub_idx, Some(out)) {
                    sub_idx = next_sub;
                    continue;
                }
                if sub_arg == "--" {
                    after_sep = true;
                    sub_idx = sub_idx.saturating_add(1);
                    continue;
                }
                if !after_sep && sub_arg.starts_with('-') {
                    if sub == "checkout" && matches!(sub_arg, "-b" | "-B" | "--orphan") {
                        sub_idx = sub_idx.saturating_add(1);
                    } else if sub == "apply" {
                        if matches!(sub_arg, "--check" | "--stat" | "--numstat" | "--summary") {
                            apply_dry_run = true;
                        } else if matches!(sub_arg, "--directory" | "--include") {
                            if let Some(dir) = tokens.get(sub_idx.saturating_add(1))
                                && !is_shell_operator(dir)
                            {
                                out.push(dir.clone());
                                sub_idx = sub_idx.saturating_add(1);
                            }
                        } else if let Some(dir) = sub_arg
                            .strip_prefix("--directory=")
                            .or_else(|| sub_arg.strip_prefix("--include="))
                            && !dir.is_empty()
                        {
                            out.push(String::from(dir));
                        }
                    } else if sub_arg.starts_with("--pathspec") {
                        // Catch `--pathspec-from-file` and every unique git abbreviation
                        // (`--pathspec-from-f`, `--pathspec-from-fi`, `--pathspec-from-fil`,
                        // with or without `=`) plus `--pathspec-file-nul`.
                        *opaque_write = true;
                        if !sub_arg.contains('=') && !sub_arg.contains("nul") {
                            sub_idx = sub_idx.saturating_add(1);
                        }
                    } else if matches!(sub_arg, "-s" | "--source" | "--conflict") {
                        sub_idx = sub_idx.saturating_add(1);
                    }
                    sub_idx = sub_idx.saturating_add(1);
                    continue;
                }
                if after_sep || matches!(sub.as_str(), "rm" | "restore") {
                    out.push(String::from(sub_arg));
                } else if sub == "checkout" {
                    positional.push(sub_arg);
                }
                sub_idx = sub_idx.saturating_add(1);
            }
            if sub == "checkout" && !after_sep {
                for path_arg in positional {
                    out.push(String::from(path_arg));
                }
            }
            if sub == "apply" && !apply_dry_run {
                *opaque_write = true;
            }
            cur = sub_idx;
        }
        break;
    }
    cur
}

fn extract_patch_write_targets(
    tokens: &[String],
    start: usize,
    out: &mut Vec<String>,
    opaque_write: &mut bool,
) -> usize {
    let mut cur = start;
    let mut end_of_flags = false;
    let mut dry_run = false;
    let mut has_explicit_target = false;
    let mut positional_seen = 0_usize;
    let mut local_targets = Vec::new();
    while let Some(arg_str) = tokens.get(cur) {
        let arg = arg_str.as_str();
        if is_shell_operator(arg) {
            if arg == "`" {
                *opaque_write = true;
            }
            break;
        }
        if let Some(next_cur) = skip_mid_command_redirect(tokens, cur, Some(out)) {
            cur = next_cur;
            continue;
        }
        if !end_of_flags && arg == "--" {
            end_of_flags = true;
            cur = cur.saturating_add(1);
            continue;
        }
        if !end_of_flags && arg.starts_with('-') {
            if arg == "--dry-run" {
                dry_run = true;
            } else if matches!(arg, "-o" | "--output" | "-d" | "--directory") {
                if matches!(arg, "-o" | "--output") {
                    has_explicit_target = true;
                }
                if let Some(dest) = tokens.get(cur.saturating_add(1))
                    && !is_shell_operator(dest)
                {
                    local_targets.push(dest.clone());
                    cur = cur.saturating_add(1);
                }
            } else if let Some(dest) = arg
                .strip_prefix("--output=")
                .or_else(|| arg.strip_prefix("-o").filter(|d| !d.is_empty()))
            {
                has_explicit_target = true;
                local_targets.push(String::from(dest));
            } else if let Some(dest) = arg
                .strip_prefix("--directory=")
                .or_else(|| arg.strip_prefix("-d").filter(|d| !d.is_empty()))
            {
                local_targets.push(String::from(dest));
            } else if matches!(
                arg,
                "-p" | "-i"
                    | "-F"
                    | "-g"
                    | "-b"
                    | "-B"
                    | "-V"
                    | "-Y"
                    | "-z"
                    | "-r"
                    | "--strip"
                    | "--input"
                    | "--fuzz"
                    | "--prefix"
                    | "--version-control"
                    | "--basename-prefix"
                    | "--suffix"
                    | "--reject-file"
            ) {
                cur = cur.saturating_add(1);
            }
            cur = cur.saturating_add(1);
            continue;
        }
        positional_seen = positional_seen.saturating_add(1);
        if positional_seen == 1 {
            has_explicit_target = true;
            local_targets.push(String::from(arg));
        }
        cur = cur.saturating_add(1);
    }
    if !dry_run {
        out.extend(local_targets);
        if !has_explicit_target {
            *opaque_write = true;
        }
    }
    cur
}

fn is_shell_env_assignment(tok: &str) -> bool {
    let Some((name, _)) = tok.split_once('=') else {
        return false;
    };
    !name.is_empty()
        && name
            .as_bytes()
            .first()
            .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

enum LongOptMatch<'a> {
    NoMatch,
    FlagOnly,
    Inline(&'a str),
}

/// Match a GNU `getopt_long` unique prefix (with optional `=value`), e.g.
/// `match_long_opt_abbrev("--spl=cmd", "--split-string", "--s") == Inline("cmd")`.
fn match_long_opt_abbrev<'a>(arg: &'a str, canonical: &str, min_prefix: &str) -> LongOptMatch<'a> {
    let (flag, inline_val) = match arg.split_once('=') {
        Some((f, v)) => (f, Some(v)),
        None => (arg, None),
    };
    if flag.starts_with(min_prefix) && canonical.starts_with(flag) {
        inline_val.map_or(LongOptMatch::FlagOnly, LongOptMatch::Inline)
    } else {
        LongOptMatch::NoMatch
    }
}

/// POSIX single-quote a token so `split_shell_tokens` reconstructs it verbatim.
fn shell_single_quote(tok: &str) -> String {
    let mut out = String::with_capacity(tok.len().saturating_add(2));
    out.push('\'');
    for ch in tok.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

/// Decode GNU `env -S` / `--split-string` unquoted escape separators (`\_`,
/// `\t`, `\n`, `\r`, `\f`, `\v`, `\c`) for downstream analysis and report
/// whether the payload uses ANY GNU `-S` special syntax (`\`, `$`, `#`) that
/// must fail closed under `--allowed-scope`.
fn normalize_env_split_payload(payload: &str) -> (String, bool) {
    let mut out = String::with_capacity(payload.len());
    let mut has_special = false;
    let mut quote: Option<char> = None;
    let mut chars = payload.chars();
    while let Some(c) = chars.next() {
        if matches!(c, '$' | '#') {
            has_special = true;
        }
        if let Some(q) = quote {
            if c == '\\' {
                has_special = true;
                out.push(c);
                if let Some(next) = chars.next() {
                    if matches!(next, '$' | '#') {
                        has_special = true;
                    }
                    out.push(next);
                }
                continue;
            }
            if c == q {
                quote = None;
            }
            out.push(c);
            continue;
        }
        match c {
            '\'' | '"' => {
                quote = Some(c);
                out.push(c);
            }
            '\\' => {
                has_special = true;
                match chars.next() {
                    Some('_' | 't' | 'n' | 'r' | 'f' | 'v') => out.push(' '),
                    Some('c') | None => break,
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            }
            _ => out.push(c),
        }
    }
    (out, has_special)
}

/// Splice a GNU `env -S` / `--split-string` payload with all remaining tokens of
/// the current simple command (up to the next shell operator) so `env -S "rm"
/// docs/POLICY.md`, `env -S "git" apply fix.patch`, `env -S "-u FOO" git apply`,
/// and `env -S "git commit" --no-verify` are all analyzed as one command.
///
/// Returns `(next_index_at_operator_or_end, fail_closed_on_env_s_syntax)`.
fn push_env_split_cmd(
    tokens: &[String],
    after_s: usize,
    payload: &str,
    split_cmds: &mut Vec<String>,
) -> (usize, bool) {
    let (normalized, has_special) = normalize_env_split_payload(payload);
    let mut spliced = String::from("env ");
    spliced.push_str(&normalized);
    let mut j = after_s;
    while let Some(t) = tokens.get(j) {
        if is_shell_operator(t) {
            break;
        }
        spliced.push(' ');
        if let Some((_, after)) = strip_redirect_prefix(t) {
            let prefix_len = t.len().saturating_sub(after.len());
            if let Some(prefix) = t.get(..prefix_len) {
                spliced.push_str(prefix);
            }
            if !after.is_empty() {
                spliced.push_str(&shell_single_quote(after));
            }
        } else if let Some(after) = strip_input_redirect_prefix(t) {
            let prefix_len = t.len().saturating_sub(after.len());
            if let Some(prefix) = t.get(..prefix_len) {
                spliced.push_str(prefix);
            }
            if !after.is_empty() {
                spliced.push_str(&shell_single_quote(after));
            }
        } else {
            spliced.push_str(&shell_single_quote(t));
        }
        j = j.saturating_add(1);
    }
    split_cmds.push(spliced);
    (j, has_special)
}

/// Outcome of inspecting a single wrapper flag token (`env`, `sudo`, `stdbuf`,
/// `nice`, `timeout`, `command`, `exec`, `time`).
enum WrapperFlag {
    /// Known zero-argument flag or self-contained `flag=value` option; advance by 1.
    Advance1,
    /// Known flag taking the next token as its value; advance by 2.
    Advance2,
    /// `env -S` / `--split-string` spliced the rest of the simple command; jump to `end`.
    JumpTo { end: usize, fail_closed: bool },
    /// Unrecognized or directory-changing option: fail closed (`*opaque_write = true`).
    FailClosed { advance: usize },
}

fn classify_env_long_flag(
    tokens: &[String],
    pos: usize,
    arg: &str,
    split_cmds: &mut Vec<String>,
) -> WrapperFlag {
    // GNU coreutils `env -S` / `--split-string` (unique prefix `--s`).
    match match_long_opt_abbrev(arg, "--split-string", "--s") {
        LongOptMatch::Inline(payload) => {
            let (end, fail_closed) =
                push_env_split_cmd(tokens, pos.saturating_add(1), payload, split_cmds);
            return WrapperFlag::JumpTo { end, fail_closed };
        }
        LongOptMatch::FlagOnly => {
            if let Some(payload) = tokens.get(pos.saturating_add(1))
                && !is_shell_operator(payload)
            {
                let (end, fail_closed) =
                    push_env_split_cmd(tokens, pos.saturating_add(2), payload, split_cmds);
                return WrapperFlag::JumpTo { end, fail_closed };
            }
            return WrapperFlag::FailClosed { advance: 1 };
        }
        LongOptMatch::NoMatch => {}
    }
    // GNU coreutils 9.12 `env` value-taking long options:
    for (canon, min_p, is_chdir) in [
        ("--argv0", "--a", false),
        ("--env0-from", "--e", false),
        ("--unset", "--u", false),
        ("--chdir", "--c", true),
    ] {
        match match_long_opt_abbrev(arg, canon, min_p) {
            LongOptMatch::Inline(_) => {
                return if is_chdir {
                    WrapperFlag::FailClosed { advance: 1 }
                } else {
                    WrapperFlag::Advance1
                };
            }
            LongOptMatch::FlagOnly => {
                return if is_chdir {
                    WrapperFlag::FailClosed { advance: 2 }
                } else {
                    WrapperFlag::Advance2
                };
            }
            LongOptMatch::NoMatch => {}
        }
    }
    // Known zero-arg or optional-`=SIG` long options (never consume next token):
    for (canon, min_p) in [
        ("--ignore-environment", "--ignore-e"),
        ("--null", "--n"),
        ("--block-signal", "--b"),
        ("--default-signal", "--def"),
        ("--ignore-signal", "--ignore-s"),
        ("--list-signal-handling", "--l"),
        ("--debug", "--deb"),
        ("--help", "--h"),
        ("--version", "--v"),
    ] {
        if !matches!(
            match_long_opt_abbrev(arg, canon, min_p),
            LongOptMatch::NoMatch
        ) {
            return WrapperFlag::Advance1;
        }
    }
    WrapperFlag::FailClosed { advance: 1 }
}

fn classify_env_flag(
    tokens: &[String],
    pos: usize,
    arg: &str,
    split_cmds: &mut Vec<String>,
) -> WrapperFlag {
    if arg == "-" {
        return WrapperFlag::Advance1;
    }
    if arg.starts_with("--") {
        return classify_env_long_flag(tokens, pos, arg, split_cmds);
    }
    // Short option cluster on `env`: `-i`, `-0`, `-v`, `-a ARG`, `-u NAME`, `-C DIR`, `-S STRING`.
    let bytes = arg.as_bytes();
    let mut k = 1_usize;
    while let Some(&fb) = bytes.get(k) {
        match fb {
            b'i' | b'0' | b'v' => k = k.saturating_add(1),
            b'a' | b'u' => {
                return if k.saturating_add(1) == bytes.len() {
                    WrapperFlag::Advance2
                } else {
                    WrapperFlag::Advance1
                };
            }
            b'C' => {
                return WrapperFlag::FailClosed {
                    advance: if k.saturating_add(1) == bytes.len() {
                        2
                    } else {
                        1
                    },
                };
            }
            b'S' => {
                let after_s = k.saturating_add(1);
                if let Some(inline_payload) = arg.get(after_s..).filter(|s| !s.is_empty()) {
                    let (end, fail_closed) = push_env_split_cmd(
                        tokens,
                        pos.saturating_add(1),
                        inline_payload,
                        split_cmds,
                    );
                    return WrapperFlag::JumpTo { end, fail_closed };
                }
                if let Some(payload) = tokens.get(pos.saturating_add(1))
                    && !is_shell_operator(payload)
                {
                    let (end, fail_closed) =
                        push_env_split_cmd(tokens, pos.saturating_add(2), payload, split_cmds);
                    return WrapperFlag::JumpTo { end, fail_closed };
                }
                return WrapperFlag::FailClosed { advance: 1 };
            }
            _ => return WrapperFlag::FailClosed { advance: 1 },
        }
    }
    WrapperFlag::Advance1
}

fn classify_timeout_flag(arg: &str) -> WrapperFlag {
    if arg.starts_with("--") {
        for (canon, min_p) in [("--kill-after", "--k"), ("--signal", "--s")] {
            match match_long_opt_abbrev(arg, canon, min_p) {
                LongOptMatch::Inline(_) => return WrapperFlag::Advance1,
                LongOptMatch::FlagOnly => return WrapperFlag::Advance2,
                LongOptMatch::NoMatch => {}
            }
        }
        for (canon, min_p) in [
            ("--foreground", "--f"),
            ("--preserve-status", "--p"),
            ("--verbose", "--ve"),
            ("--help", "--h"),
            ("--version", "--ver"),
        ] {
            if matches!(
                match_long_opt_abbrev(arg, canon, min_p),
                LongOptMatch::FlagOnly
            ) {
                return WrapperFlag::Advance1;
            }
        }
        return WrapperFlag::FailClosed { advance: 1 };
    }
    let bytes = arg.as_bytes();
    let mut k = 1_usize;
    while let Some(&fb) = bytes.get(k) {
        match fb {
            b'f' | b'p' | b'v' => k = k.saturating_add(1),
            b'k' | b's' => {
                return if k.saturating_add(1) == bytes.len() {
                    WrapperFlag::Advance2
                } else {
                    WrapperFlag::Advance1
                };
            }
            _ => return WrapperFlag::FailClosed { advance: 1 },
        }
    }
    WrapperFlag::Advance1
}

fn classify_stdbuf_flag(arg: &str) -> WrapperFlag {
    if arg.starts_with("--") {
        for (canon, min_p) in [("--input", "--i"), ("--output", "--o"), ("--error", "--e")] {
            match match_long_opt_abbrev(arg, canon, min_p) {
                LongOptMatch::Inline(_) => return WrapperFlag::Advance1,
                LongOptMatch::FlagOnly => return WrapperFlag::Advance2,
                LongOptMatch::NoMatch => {}
            }
        }
        if matches!(arg, "--help" | "--version") {
            return WrapperFlag::Advance1;
        }
        return WrapperFlag::FailClosed { advance: 1 };
    }
    if let Some(first) = arg.as_bytes().get(1)
        && matches!(first, b'i' | b'o' | b'e')
    {
        return if arg.len() == 2 {
            WrapperFlag::Advance2
        } else {
            WrapperFlag::Advance1
        };
    }
    WrapperFlag::FailClosed { advance: 1 }
}

fn classify_nice_flag(arg: &str) -> WrapperFlag {
    if arg.starts_with("--") {
        match match_long_opt_abbrev(arg, "--adjustment", "--a") {
            LongOptMatch::Inline(_) => return WrapperFlag::Advance1,
            LongOptMatch::FlagOnly => return WrapperFlag::Advance2,
            LongOptMatch::NoMatch => {}
        }
        if matches!(arg, "--help" | "--version")
            || arg
                .strip_prefix("--")
                .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
        {
            return WrapperFlag::Advance1;
        }
        return WrapperFlag::FailClosed { advance: 1 };
    }
    if arg == "-n" {
        return WrapperFlag::Advance2;
    }
    if arg.starts_with("-n")
        || arg
            .strip_prefix('-')
            .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
    {
        return WrapperFlag::Advance1;
    }
    WrapperFlag::FailClosed { advance: 1 }
}

fn classify_sudo_flag(arg: &str) -> WrapperFlag {
    if arg.starts_with("--") {
        for (canon, min_p, is_dir) in [
            ("--user", "--u", false),
            ("--group", "--g", false),
            ("--host", "--ho", false),
            ("--prompt", "--pr", false),
            ("--role", "--ro", false),
            ("--type", "--t", false),
            ("--close-from", "--cl", false),
            ("--command-timeout", "--co", false),
            ("--other-user", "--o", false),
            ("--chdir", "--chd", true),
            ("--chroot", "--chr", true),
        ] {
            match match_long_opt_abbrev(arg, canon, min_p) {
                LongOptMatch::Inline(_) => {
                    return if is_dir {
                        WrapperFlag::FailClosed { advance: 1 }
                    } else {
                        WrapperFlag::Advance1
                    };
                }
                LongOptMatch::FlagOnly => {
                    return if is_dir {
                        WrapperFlag::FailClosed { advance: 2 }
                    } else {
                        WrapperFlag::Advance2
                    };
                }
                LongOptMatch::NoMatch => {}
            }
        }
        for (canon, min_p) in [
            ("--askpass", "--a"),
            ("--background", "--ba"),
            ("--preserve-env", "--pre"),
            ("--set-home", "--set"),
            ("--login", "--lo"),
            ("--non-interactive", "--n"),
            ("--stdin", "--st"),
            ("--shell", "--sh"),
            ("--validate", "--va"),
        ] {
            if !matches!(
                match_long_opt_abbrev(arg, canon, min_p),
                LongOptMatch::NoMatch
            ) {
                return WrapperFlag::Advance1;
            }
        }
        return WrapperFlag::FailClosed { advance: 1 };
    }
    let bytes = arg.as_bytes();
    let mut k = 1_usize;
    while let Some(&fb) = bytes.get(k) {
        match fb {
            b'A' | b'b' | b'E' | b'H' | b'i' | b'K' | b'k' | b'n' | b'P' | b'S' | b's' | b'v' => {
                k = k.saturating_add(1);
            }
            b'u' | b'g' | b'C' | b'h' | b'p' | b'r' | b't' | b'T' | b'U' => {
                return if k.saturating_add(1) == bytes.len() {
                    WrapperFlag::Advance2
                } else {
                    WrapperFlag::Advance1
                };
            }
            b'D' | b'R' => {
                return WrapperFlag::FailClosed {
                    advance: if k.saturating_add(1) == bytes.len() {
                        2
                    } else {
                        1
                    },
                };
            }
            _ => return WrapperFlag::FailClosed { advance: 1 },
        }
    }
    WrapperFlag::Advance1
}

fn classify_wrapper_flag(base: &str, arg: &str) -> WrapperFlag {
    match base {
        "timeout" => classify_timeout_flag(arg),
        "stdbuf" => classify_stdbuf_flag(arg),
        "nice" => classify_nice_flag(arg),
        "sudo" => classify_sudo_flag(arg),
        _ => WrapperFlag::FailClosed { advance: 1 },
    }
}

fn skip_coproc_or_function(
    tok: &str,
    tokens: &[String],
    idx: usize,
    out: &mut Option<&mut Vec<String>>,
) -> Option<usize> {
    if tok == "coproc" {
        let mut next = idx.saturating_add(1);
        while let Some(after_redir) = skip_mid_command_redirect(tokens, next, out.as_deref_mut()) {
            next = after_redir;
        }
        // `coproc NAME { ... }` / `coproc NAME ( ... )` / `coproc NAME if|for|...`
        if let Some(first) = tokens.get(next)
            && !is_shell_operator(first)
            && !matches!(
                first.as_str(),
                "{" | "!" | "if" | "for" | "while" | "until" | "case" | "select"
            )
            && let Some(second) = tokens.get(next.saturating_add(1))
            && matches!(
                second.as_str(),
                "{" | "(" | "if" | "for" | "while" | "until" | "case" | "select"
            )
        {
            return Some(next.saturating_add(1));
        }
        return Some(next);
    }
    if tok == "function" {
        let mut next = idx.saturating_add(1);
        while let Some(after_redir) = skip_mid_command_redirect(tokens, next, out.as_deref_mut()) {
            next = after_redir;
        }
        if let Some(name) = tokens.get(next)
            && !is_shell_operator(name)
        {
            next = next.saturating_add(1);
        }
        if tokens.get(next).map(String::as_str) == Some("(")
            && tokens.get(next.saturating_add(1)).map(String::as_str) == Some(")")
        {
            next = next.saturating_add(2);
        }
        return Some(next);
    }
    None
}

fn skip_simple_wrapper(
    base: &str,
    tokens: &[String],
    idx: usize,
    opaque_write: &mut bool,
    mut out: Option<&mut Vec<String>>,
) -> usize {
    let mut next = idx.saturating_add(1);
    while let Some(arg) = tokens.get(next) {
        if is_shell_operator(arg) {
            break;
        }
        if let Some(after_redir) = skip_mid_command_redirect(tokens, next, out.as_deref_mut()) {
            next = after_redir;
            continue;
        }
        if arg == "--" {
            return next.saturating_add(1);
        }
        if arg.starts_with('-') {
            let is_zero_arg = (base == "command" && matches!(arg.as_str(), "-p" | "-v" | "-V"))
                || (base == "exec" && matches!(arg.as_str(), "-c" | "-l"))
                || (base == "time"
                    && matches!(arg.as_str(), "-p" | "-v" | "-q" | "-a" | "--portability"));
            if is_zero_arg {
                next = next.saturating_add(1);
            } else if base == "exec" && arg == "-a" {
                next = next.saturating_add(2);
            } else {
                *opaque_write = true;
                next = next.saturating_add(1);
            }
        } else {
            break;
        }
    }
    next
}

/// If `tokens[idx]` at command position is a leading `VAR=val` assignment,
/// compound prefix, or transparent command wrapper (`env`, `command`, `exec`,
/// `builtin`, `nohup`, `time`, `nice`, `timeout`, `sudo`, `stdbuf`), return the
/// index of the next token still in command position, push any `env -S` /
/// `--split-string` command payload into `split_cmds`, and set
/// `*opaque_write = true` on any unrecognized or directory-changing wrapper
/// option (fail closed).
fn skip_command_prefix(
    tokens: &[String],
    idx: usize,
    split_cmds: &mut Vec<String>,
    opaque_write: &mut bool,
    mut out: Option<&mut Vec<String>>,
) -> Option<usize> {
    let tok = tokens.get(idx)?.as_str();
    if is_shell_env_assignment(tok)
        || matches!(
            tok,
            "{" | "}" | "!" | "if" | "then" | "elif" | "else" | "do" | "while" | "until"
        )
    {
        return Some(idx.saturating_add(1));
    }
    if let Some(next) = skip_coproc_or_function(tok, tokens, idx, &mut out) {
        return Some(next);
    }
    let base = command_basename(tok).to_ascii_lowercase();
    match base.as_str() {
        "command" | "exec" | "builtin" | "nohup" | "time" => {
            Some(skip_simple_wrapper(&base, tokens, idx, opaque_write, out))
        }
        "env" | "sudo" | "nice" | "stdbuf" | "timeout" => {
            let mut next = idx.saturating_add(1);
            let mut skipped_duration = base != "timeout";
            while let Some(arg) = tokens.get(next) {
                if is_shell_operator(arg) {
                    break;
                }
                if let Some(after_redir) =
                    skip_mid_command_redirect(tokens, next, out.as_deref_mut())
                {
                    next = after_redir;
                    continue;
                }
                if arg == "--" {
                    return if base == "timeout" && !skipped_duration {
                        Some(next.saturating_add(2))
                    } else {
                        Some(next.saturating_add(1))
                    };
                }
                if arg.starts_with('-') {
                    let action = if base == "env" {
                        classify_env_flag(tokens, next, arg, split_cmds)
                    } else {
                        classify_wrapper_flag(&base, arg)
                    };
                    match action {
                        WrapperFlag::Advance1 => next = next.saturating_add(1),
                        WrapperFlag::Advance2 => next = next.saturating_add(2),
                        WrapperFlag::JumpTo { end, fail_closed } => {
                            if fail_closed {
                                *opaque_write = true;
                            }
                            return Some(end);
                        }
                        WrapperFlag::FailClosed { advance } => {
                            *opaque_write = true;
                            next = next.saturating_add(advance);
                        }
                    }
                } else if matches!(base.as_str(), "env" | "sudo") && is_shell_env_assignment(arg) {
                    next = next.saturating_add(1);
                } else if !skipped_duration {
                    skipped_duration = true;
                    next = next.saturating_add(1);
                } else {
                    break;
                }
            }
            Some(next)
        }
        _ => None,
    }
}

fn scan_dq_dollar_paren(command: &str, start: usize, out: &mut Vec<String>) -> usize {
    let bytes = command.as_bytes();
    let mut depth = 1_usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut j = start;
    while let Some(&sb) = bytes.get(j) {
        if in_single {
            if sb == b'\'' {
                in_single = false;
            }
            j = j.saturating_add(1);
            continue;
        }
        if sb == b'\\' {
            j = j.saturating_add(2);
            continue;
        }
        if in_double {
            if sb == b'"' {
                in_double = false;
            }
            j = j.saturating_add(1);
            continue;
        }
        match sb {
            b'\'' => in_single = true,
            b'"' => in_double = true,
            b'(' => depth = depth.saturating_add(1),
            b')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    if let Some(inner) = command.get(start..j) {
                        out.push(String::from(inner));
                    }
                    return j.saturating_add(1);
                }
            }
            _ => {}
        }
        j = j.saturating_add(1);
    }
    j
}

fn scan_dq_backtick(command: &str, start: usize, out: &mut Vec<String>) -> usize {
    let bytes = command.as_bytes();
    let mut inner = String::new();
    let mut j = start;
    while let Some(&sb) = bytes.get(j) {
        if sb == b'\\' {
            if let Some(ch) = command
                .get(j.saturating_add(1)..)
                .and_then(|s| s.chars().next())
            {
                if !matches!(ch, '$' | '`' | '\\' | '"') {
                    inner.push('\\');
                }
                inner.push(ch);
                j = j.saturating_add(1).saturating_add(ch.len_utf8());
                continue;
            }
            break;
        }
        if sb == b'`' {
            j = j.saturating_add(1);
            break;
        }
        if let Some(ch) = command.get(j..).and_then(|s| s.chars().next()) {
            inner.push(ch);
            j = j.saturating_add(ch.len_utf8());
        } else {
            break;
        }
    }
    if !inner.is_empty() {
        out.push(inner);
    }
    j
}

/// Remove POSIX/bash line continuations (`\<LF>` and `\<CR><LF>`) in unquoted
/// and double-quoted contexts, and strip unquoted word-start `# ...` comments
/// up to (not including) the terminating physical `\n`, while preserving
/// single-quoted `'...'` and true ANSI-C `$'...'` literals (never mistaking an
/// escaped `\$'` for ANSI-C).
fn strip_posix_line_continuations(s: &str) -> String {
    if !s.contains('\\') && !s.contains('#') {
        return String::from(s);
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    let mut in_single = false;
    let mut in_ansi_c = false;
    let mut in_double = false;
    let mut at_word_start = true;
    let mut prev_unescaped_dollar = false;
    while let Some(c) = chars.next() {
        if in_single {
            if in_ansi_c && c == '\\' {
                out.push(c);
                if let Some(next) = chars.next() {
                    out.push(next);
                }
                continue;
            }
            if c == '\'' {
                in_single = false;
                in_ansi_c = false;
            }
            out.push(c);
            continue;
        }
        if !in_double && at_word_start && c == '#' {
            prev_unescaped_dollar = false;
            while let Some(&next) = chars.peek() {
                if next == '\n' {
                    break;
                }
                let _ = chars.next();
            }
            continue;
        }
        if c == '\\' {
            match chars.peek() {
                Some(&'\n') => {
                    let _ = chars.next();
                    continue;
                }
                Some(&'\r') => {
                    let _ = chars.next();
                    if chars.peek() == Some(&'\n') {
                        let _ = chars.next();
                        continue;
                    }
                    out.push('\\');
                    out.push('\r');
                    prev_unescaped_dollar = false;
                    at_word_start = false;
                    continue;
                }
                _ => {
                    out.push('\\');
                    if let Some(next) = chars.next() {
                        out.push(next);
                    }
                    prev_unescaped_dollar = false;
                    at_word_start = false;
                    continue;
                }
            }
        }
        if !in_double && c == '\'' {
            in_single = true;
            in_ansi_c = prev_unescaped_dollar;
            prev_unescaped_dollar = false;
            at_word_start = false;
            out.push(c);
            continue;
        }
        if c == '"' {
            in_double = !in_double;
            prev_unescaped_dollar = false;
            at_word_start = false;
            out.push(c);
            continue;
        }
        prev_unescaped_dollar = !in_double && c == '$';
        if !in_double {
            at_word_start = c.is_ascii_whitespace()
                || matches!(c, ';' | '|' | '&' | '(' | ')' | '<' | '>' | '`');
        }
        out.push(c);
    }
    out
}

fn is_proc_who(seg: &str) -> bool {
    seg == "self"
        || seg == "thread-self"
        || (!seg.is_empty() && seg.bytes().all(|b| b.is_ascii_digit()))
}

fn has_shell_glob_or_brace(seg: &str) -> bool {
    seg.bytes()
        .any(|b| matches!(b, b'{' | b'}' | b'*' | b'?' | b'[' | b']'))
}

fn matches_stdin_or_fd_segments(mut segs: &[&str]) -> bool {
    // Unwrap repeated `/proc/{self,thread-self,<pid>}/root` root-symlink loops.
    while let ["proc", who, "root", rest @ ..] = segs
        && is_proc_who(who)
    {
        segs = rest;
    }
    match segs {
        ["dev", "stdin"] | ["dev", "fd", ..] => true,
        ["dev", next, ..] if has_shell_glob_or_brace(next) => true,
        ["proc", who, "fd", ..] if is_proc_who(who) => true,
        ["proc", ..] if segs.iter().any(|s| has_shell_glob_or_brace(s)) => true,
        _ => false,
    }
}

/// True iff `path` lexically traverses into `/proc/...` (including via
/// `/tmp/../proc/...` or `../proc/...` BEFORE any later `..` after `root`/`cwd`
/// magic symlinks) or resolves to `/dev/stdin`, `/dev/fd/*`, relative
/// `dev/stdin`, or `/dev`/`/proc` brace/glob patterns.
fn is_stdin_or_fd_path(path: &str) -> bool {
    let lowered = path.to_ascii_lowercase().replace('\\', "/");
    let mut parts: Vec<&str> = Vec::new();
    for seg in lowered.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            let _ = parts.pop();
            continue;
        }
        // Fail closed the moment traversal enters top-level `proc` (or
        // top-level `dev/stdin` / `dev/fd`), before any later `..` after a
        // kernel symlink such as `/proc/self/root/..` can collapse it away.
        if parts.is_empty() && seg == "proc" {
            return true;
        }
        if parts.as_slice() == ["dev"]
            && (seg == "stdin" || seg == "fd" || has_shell_glob_or_brace(seg))
        {
            return true;
        }
        parts.push(seg);
    }
    matches_stdin_or_fd_segments(&parts)
}

/// True iff `tokens[j]` is a non-`/dev/null` input redirection (`<<`, `<<-`,
/// `<<<`, `<&`, or `< target` where `target != "/dev/null"`).
fn is_non_dev_null_input_redirect(tokens: &[String], j: usize) -> bool {
    let Some(tok) = tokens.get(j).map(String::as_str) else {
        return false;
    };
    let Some(after) = strip_input_redirect_prefix(tok) else {
        return false;
    };
    if tok.contains("<<") || tok.contains("<&") {
        return true;
    }
    let target = if after.is_empty() {
        tokens.get(j.saturating_add(1)).map_or("", String::as_str)
    } else {
        after
    };
    target != "/dev/null"
}

/// Scan the remainder of a simple command (up to the next shell operator) to
/// capture any trailing output redirects into `out` and report whether any
/// trailing non-`/dev/null` input redirection (`<<<`, `<<`, `< file`) was seen.
fn scan_trailing_cmd_redirects(
    tokens: &[String],
    start: usize,
    mut out: Option<&mut Vec<String>>,
) -> (usize, bool) {
    let mut j = start;
    let mut saw_input = false;
    while let Some(arg_str) = tokens.get(j) {
        let arg = arg_str.as_str();
        if is_shell_operator(arg) {
            break;
        }
        if is_non_dev_null_input_redirect(tokens, j) {
            saw_input = true;
        }
        if let Some(after_redir) = skip_mid_command_redirect(tokens, j, out.as_deref_mut()) {
            j = after_redir;
            continue;
        }
        j = j.saturating_add(1);
    }
    (j, saw_input)
}

/// Extract unescaped `$(...)` and `` `...` `` command substitutions appearing
/// inside double-quoted shell strings (`"..."`), respecting single-quoted
/// literals (`'...'`), ANSI-C `$'...'` literals (where `\'` stays inside), and
/// `\` escapes.
fn extract_double_quoted_substitutions(raw_command: &str) -> Vec<String> {
    let normalized = strip_posix_line_continuations(raw_command);
    let command = normalized.as_str();
    let mut out = Vec::new();
    let bytes = command.as_bytes();
    let mut i = 0_usize;
    let mut in_single = false;
    let mut in_ansi_c = false;
    let mut in_double = false;
    while let Some(&b) = bytes.get(i) {
        if in_single {
            if in_ansi_c && b == b'\\' {
                i = i.saturating_add(2);
                continue;
            }
            if b == b'\'' {
                in_single = false;
                in_ansi_c = false;
            }
            i = i.saturating_add(1);
            continue;
        }
        if !in_double {
            match b {
                b'\\' => i = i.saturating_add(2),
                b'$' if bytes.get(i.saturating_add(1)) == Some(&b'\'') => {
                    in_single = true;
                    in_ansi_c = true;
                    i = i.saturating_add(2);
                }
                b'\'' => {
                    in_single = true;
                    in_ansi_c = false;
                    i = i.saturating_add(1);
                }
                b'"' => {
                    in_double = true;
                    i = i.saturating_add(1);
                }
                _ => i = i.saturating_add(1),
            }
            continue;
        }
        match b {
            b'\\' => i = i.saturating_add(2),
            b'"' => {
                in_double = false;
                i = i.saturating_add(1);
            }
            b'$' if bytes.get(i.saturating_add(1)) == Some(&b'(') => {
                i = scan_dq_dollar_paren(command, i.saturating_add(2), &mut out);
            }
            b'`' => {
                i = scan_dq_backtick(command, i.saturating_add(1), &mut out);
            }
            _ => i = i.saturating_add(1),
        }
    }
    out
}

/// Parse a POSIX/bash shell invocation (`sh`/`bash`/`zsh`/`dash`/`ash`/`ksh`),
/// implementing bash's actual option grammar: `-c` sets a boolean flag so the
/// first non-option operand after ALL options (`-O`/`+O`, `-o`/`+o`,
/// `--rcfile`, `--init-file`, `--`, `-`, etc.) is the command string; unknown
/// options or stdin-fed execution (`-s`, piped `|`/`|&`, non-`/dev/null` input
/// redirection without `-c`, or `/dev/stdin`/`/proc/*/fd/*` target) fail
/// closed via `*opaque_write = true`.
///
/// Returns `(c_script, next_index, stdin_fed_to_c_script)`.
fn parse_shell_invocation(
    tokens: &[String],
    start: usize,
    stdin_fed_in: bool,
    mut out: Option<&mut Vec<String>>,
    opaque_write: &mut bool,
) -> (Option<String>, usize, bool) {
    let mut j = start;
    let mut seen_c = false;
    let mut seen_s = false;
    let mut had_input_redir = stdin_fed_in;
    let mut end_opts = false;
    let mut c_script = None;
    while let Some(arg_str) = tokens.get(j) {
        let arg = arg_str.as_str();
        if is_shell_operator(arg) {
            if arg == "`" {
                *opaque_write = true;
            }
            break;
        }
        if is_non_dev_null_input_redirect(tokens, j) {
            had_input_redir = true;
        }
        if let Some(after_redir) = skip_mid_command_redirect(tokens, j, out.as_deref_mut()) {
            j = after_redir;
            continue;
        }
        if !end_opts {
            if arg == "--" || arg == "-" {
                end_opts = true;
                j = j.saturating_add(1);
                continue;
            }
            if arg.starts_with("--") {
                if matches!(arg, "--rcfile" | "--init-file") {
                    j = j.saturating_add(2);
                } else if arg.starts_with("--rcfile=")
                    || arg.starts_with("--init-file=")
                    || matches!(
                        arg,
                        "--debug"
                            | "--debugger"
                            | "--dump-po-strings"
                            | "--dump-strings"
                            | "--help"
                            | "--login"
                            | "--noediting"
                            | "--noprofile"
                            | "--norc"
                            | "--posix"
                            | "--pretty-print"
                            | "--restricted"
                            | "--verbose"
                            | "--version"
                    )
                {
                    j = j.saturating_add(1);
                } else {
                    *opaque_write = true;
                    j = j.saturating_add(1);
                }
                continue;
            }
            if (arg.starts_with('-') || arg.starts_with('+')) && arg.len() > 1 {
                let is_minus = arg.starts_with('-');
                let mut takes_next = false;
                for &fb in arg.as_bytes().get(1..).unwrap_or(&[]) {
                    match fb {
                        b'c' if is_minus => seen_c = true,
                        b's' if is_minus => seen_s = true,
                        b'o' | b'O' => takes_next = true,
                        b'i' | b'l' | b'r' | b'D' | b'a' | b'b' | b'e' | b'f' | b'h' | b'k'
                        | b'm' | b'n' | b'p' | b't' | b'u' | b'v' | b'x' | b'B' | b'C' | b'E'
                        | b'H' | b'P' | b'T' => {}
                        _ => *opaque_write = true,
                    }
                }
                j = j.saturating_add(if takes_next { 2 } else { 1 });
                continue;
            }
        }
        if seen_c {
            c_script = Some(String::from(arg));
        } else if is_stdin_or_fd_path(arg) {
            *opaque_write = true;
        }
        let (next_j, trailing_input) =
            scan_trailing_cmd_redirects(tokens, j.saturating_add(1), out.as_deref_mut());
        had_input_redir |= trailing_input;
        j = next_j;
        break;
    }
    if (seen_c && c_script.is_none()) || (!seen_c && (seen_s || had_input_redir)) {
        *opaque_write = true;
    }
    (c_script, j, had_input_redir)
}

/// Parse a `python` / `python3` invocation using an explicit option allowlist;
/// unknown options or stdin-fed execution without `-c` / `-m` (`-`, `| python3`,
/// non-`/dev/null` input redirection, or `/dev/stdin`/`/proc/*/fd/*`) fail
/// closed via `*opaque_write = true`.
fn parse_python_invocation(
    tokens: &[String],
    start: usize,
    stdin_fed_in: bool,
    out: &mut Vec<String>,
    opaque_write: &mut bool,
) -> usize {
    let mut j = start;
    let mut had_input_redir = stdin_fed_in;
    while let Some(arg_str) = tokens.get(j) {
        let arg = arg_str.as_str();
        if is_shell_operator(arg) {
            if arg == "`" {
                *opaque_write = true;
            }
            break;
        }
        if is_non_dev_null_input_redirect(tokens, j) {
            had_input_redir = true;
        }
        if let Some(after_redir) = skip_mid_command_redirect(tokens, j, Some(out)) {
            j = after_redir;
            continue;
        }
        if arg == "-" {
            *opaque_write = true;
            return j.saturating_add(1);
        }
        if arg.starts_with("--") {
            if arg == "--check-hash-based-pycs" {
                j = j.saturating_add(2);
            } else if arg.starts_with("--check-hash-based-pycs=")
                || matches!(
                    arg,
                    "--help" | "--version" | "--help-env" | "--help-xoptions" | "--help-all"
                )
            {
                j = j.saturating_add(1);
            } else {
                *opaque_write = true;
                j = j.saturating_add(1);
            }
            continue;
        }
        if arg.starts_with('-') && arg.len() > 1 {
            let bytes = arg.as_bytes();
            let mut k = 1_usize;
            let mut step = 1_usize;
            while let Some(&fb) = bytes.get(k) {
                match fb {
                    b'b' | b'B' | b'd' | b'E' | b'h' | b'?' | b'i' | b'I' | b'O' | b'P' | b'q'
                    | b's' | b'S' | b'u' | b'v' | b'V' | b'x' => k = k.saturating_add(1),
                    b'W' | b'X' => {
                        if k.saturating_add(1) == bytes.len() {
                            step = 2;
                        }
                        break;
                    }
                    b'c' => {
                        let after_c = k.saturating_add(1);
                        if let Some(inline) = arg.get(after_c..).filter(|s| !s.is_empty()) {
                            extract_python_write_targets(inline, out, opaque_write);
                            return j.saturating_add(1);
                        }
                        if let Some(script) = tokens.get(j.saturating_add(1))
                            && !is_shell_operator(script)
                        {
                            extract_python_write_targets(script, out, opaque_write);
                            return j.saturating_add(2);
                        }
                        *opaque_write = true;
                        return j.saturating_add(1);
                    }
                    b'm' => {
                        return j.saturating_add(if k.saturating_add(1) == bytes.len() {
                            2
                        } else {
                            1
                        });
                    }
                    _ => {
                        *opaque_write = true;
                        break;
                    }
                }
            }
            j = j.saturating_add(step);
            continue;
        }
        if is_stdin_or_fd_path(arg) {
            *opaque_write = true;
        }
        let (next_j, trailing_input) =
            scan_trailing_cmd_redirects(tokens, j.saturating_add(1), Some(out));
        had_input_redir |= trailing_input;
        j = next_j;
        break;
    }
    if had_input_redir {
        *opaque_write = true;
    }
    j
}

fn extract_nested_c_scripts(command: &str, depth: usize, out: &mut Vec<String>) {
    if depth >= MAX_SHELL_NEST_DEPTH {
        return;
    }
    for dq_sub in extract_double_quoted_substitutions(command) {
        out.push(dq_sub.clone());
        extract_nested_c_scripts(&dq_sub, depth.saturating_add(1), out);
    }
    let tokens = split_shell_tokens(command);
    let mut idx = 0_usize;
    let mut at_cmd_pos = true;
    let mut ignored_opaque = false;
    while let Some(tok_str) = tokens.get(idx) {
        let tok = tok_str.as_str();
        if is_shell_operator(tok) {
            at_cmd_pos = true;
            idx = idx.saturating_add(1);
            continue;
        }
        if let Some(after_redir) = skip_mid_command_redirect(&tokens, idx, None) {
            idx = after_redir;
            continue;
        }
        if at_cmd_pos {
            let mut split_cmds = Vec::new();
            if let Some(next_idx) =
                skip_command_prefix(&tokens, idx, &mut split_cmds, &mut ignored_opaque, None)
            {
                for nested in split_cmds {
                    out.push(nested.clone());
                    extract_nested_c_scripts(&nested, depth.saturating_add(1), out);
                }
                idx = next_idx;
                continue;
            }
        }
        let base = command_basename(tok).to_ascii_lowercase();
        let verb_is_start = at_cmd_pos;
        at_cmd_pos = false;
        if verb_is_start && base == "eval" {
            let mut cur = idx.saturating_add(1);
            let mut parts: Vec<&str> = Vec::new();
            let mut end_opts = false;
            while let Some(arg_str) = tokens.get(cur) {
                let arg = arg_str.as_str();
                if is_shell_operator(arg) {
                    break;
                }
                if let Some(after_redir) = skip_mid_command_redirect(&tokens, cur, None) {
                    cur = after_redir;
                    continue;
                }
                if !end_opts && arg == "--" {
                    end_opts = true;
                    cur = cur.saturating_add(1);
                    continue;
                }
                end_opts = true;
                parts.push(arg);
                cur = cur.saturating_add(1);
            }
            if !parts.is_empty() {
                let joined = parts.join(" ");
                out.push(joined.clone());
                extract_nested_c_scripts(&joined, depth.saturating_add(1), out);
            }
            idx = cur;
            continue;
        }
        if verb_is_start
            && matches!(
                base.as_str(),
                "sh" | "bash" | "zsh" | "dash" | "ash" | "ksh"
            )
        {
            let (nested_opt, next_cur, _) = parse_shell_invocation(
                &tokens,
                idx.saturating_add(1),
                false,
                None,
                &mut ignored_opaque,
            );
            if let Some(nested) = nested_opt {
                out.push(nested.clone());
                extract_nested_c_scripts(&nested, depth.saturating_add(1), out);
            }
            idx = next_cur;
            continue;
        }
        idx = idx.saturating_add(1);
    }
}

/// Extract file paths referenced by shell write redirections or common file-mutating
/// commands (`tee`, `rm`, `mv`, `cp`, `install`, `touch`, `truncate`, `chmod`,
/// `chown`, `dd`, `sed -i`, `perl -i`, `patch`, `git rm`/`checkout`/`restore`/`apply`,
/// nested `sh`/`bash -c`, and inline `python`/`python3 -c` writes).
#[allow(
    clippy::too_many_lines,
    reason = "handles redirections and common file-mutating shell commands in one linear pass"
)]
fn extract_shell_write_targets_depth(
    command: &str,
    depth: usize,
    inherited_stdin: bool,
    out: &mut Vec<String>,
    opaque_write: &mut bool,
) {
    for dq_sub in extract_double_quoted_substitutions(command) {
        if depth >= MAX_SHELL_NEST_DEPTH {
            out.push(String::new());
        } else {
            extract_shell_write_targets_depth(
                &dq_sub,
                depth.saturating_add(1),
                false,
                out,
                opaque_write,
            );
        }
    }
    let tokens = split_shell_tokens(command);
    let cmd_line_has_input_redir =
        (0..tokens.len()).any(|k| is_non_dev_null_input_redirect(&tokens, k));
    let mut idx = 0_usize;
    let mut at_cmd_pos = true;
    let mut piped_in = false;
    let mut piped_group_stack: Vec<bool> = Vec::new();
    while let Some(tok_str) = tokens.get(idx) {
        let tok = tok_str.as_str();
        if is_shell_operator(tok) {
            at_cmd_pos = true;
            if tok == "(" {
                piped_group_stack.push(piped_in);
            } else if tok == ")" {
                let _ = piped_group_stack.pop();
                piped_in = false;
            } else {
                piped_in = matches!(tok, "|" | "|&");
            }
            idx = idx.saturating_add(1);
            continue;
        }
        // Redirections (output, read-write, or leading input) preserve `at_cmd_pos`.
        if let Some(after_redir) = skip_mid_command_redirect(&tokens, idx, Some(out)) {
            idx = after_redir;
            continue;
        }
        let effective_stdin = inherited_stdin
            || piped_in
            || cmd_line_has_input_redir
            || piped_group_stack.iter().any(|&v| v);
        if at_cmd_pos {
            if tok == "{" {
                piped_group_stack.push(piped_in);
            } else if tok == "}" {
                let _ = piped_group_stack.pop();
                piped_in = false;
            }
            let mut split_cmds = Vec::new();
            if let Some(next_idx) =
                skip_command_prefix(&tokens, idx, &mut split_cmds, opaque_write, Some(out))
            {
                for nested in split_cmds {
                    if depth >= MAX_SHELL_NEST_DEPTH {
                        out.push(String::new());
                    } else {
                        extract_shell_write_targets_depth(
                            &nested,
                            depth.saturating_add(1),
                            effective_stdin,
                            out,
                            opaque_write,
                        );
                    }
                }
                idx = next_idx;
                continue;
            }
        }
        // Mutating command verbs: capture positional path arguments until next operator.
        let lower = command_basename(tok).to_ascii_lowercase();
        let verb_is_start = at_cmd_pos;
        at_cmd_pos = false;
        if verb_is_start
            && matches!(
                lower.as_str(),
                "tee" | "rm" | "mv" | "cp" | "install" | "touch" | "truncate" | "chmod" | "chown"
            )
        {
            let skip_first_non_flag = matches!(lower.as_str(), "chmod" | "chown");
            let takes_target_dir = matches!(lower.as_str(), "cp" | "mv" | "install");
            let mut has_target_dir = false;
            let mut end_of_flags = false;
            let mut non_flag_seen = 0_usize;
            let mut j = idx.saturating_add(1);
            while let Some(arg_str) = tokens.get(j) {
                let arg = arg_str.as_str();
                if is_shell_operator(arg) {
                    if arg == "`" {
                        *opaque_write = true;
                    }
                    break;
                }
                if let Some(after_redir) = skip_mid_command_redirect(&tokens, j, Some(out)) {
                    j = after_redir;
                    continue;
                }
                if !end_of_flags && arg == "--" {
                    end_of_flags = true;
                    j = j.saturating_add(1);
                    continue;
                }
                if !end_of_flags && arg.starts_with('-') {
                    if takes_target_dir {
                        if matches!(arg, "-t" | "--target-directory") {
                            has_target_dir = true;
                            if let Some(dir) = tokens.get(j.saturating_add(1))
                                && !is_shell_operator(dir)
                            {
                                out.push(dir.clone());
                                j = j.saturating_add(1);
                            }
                        } else if let Some(dir) = arg
                            .strip_prefix("--target-directory=")
                            .or_else(|| arg.strip_prefix("-t").filter(|d| !d.is_empty()))
                        {
                            has_target_dir = true;
                            out.push(String::from(dir));
                        } else if lower == "install"
                            && matches!(
                                arg,
                                "-m" | "-o"
                                    | "-g"
                                    | "-S"
                                    | "--mode"
                                    | "--owner"
                                    | "--group"
                                    | "--suffix"
                            )
                        {
                            j = j.saturating_add(1);
                        }
                    } else if lower == "truncate" && matches!(arg, "-s" | "--size") {
                        j = j.saturating_add(1);
                    }
                    j = j.saturating_add(1);
                    continue;
                }
                non_flag_seen = non_flag_seen.saturating_add(1);
                if skip_first_non_flag && non_flag_seen == 1 {
                    j = j.saturating_add(1);
                    continue;
                }
                if !(matches!(lower.as_str(), "cp" | "install")
                    && !has_target_dir
                    && non_flag_seen == 1)
                {
                    out.push(String::from(arg));
                }
                j = j.saturating_add(1);
            }
            idx = j;
            continue;
        }
        if verb_is_start && lower == "dd" {
            let mut j = idx.saturating_add(1);
            while let Some(arg_str) = tokens.get(j) {
                let arg = arg_str.as_str();
                if is_shell_operator(arg) {
                    if arg == "`" {
                        *opaque_write = true;
                    }
                    break;
                }
                if let Some(after_redir) = skip_mid_command_redirect(&tokens, j, Some(out)) {
                    j = after_redir;
                    continue;
                }
                if let Some(dest) = arg.strip_prefix("of=").or_else(|| arg.strip_prefix("OF="))
                    && !dest.is_empty()
                    && dest != "/dev/null"
                {
                    out.push(String::from(dest));
                }
                j = j.saturating_add(1);
            }
            idx = j;
            continue;
        }
        if verb_is_start && matches!(lower.as_str(), "sed" | "perl") {
            let mut has_in_place = false;
            let mut has_explicit_script = false;
            let mut end_of_flags = false;
            let mut positional = Vec::new();
            let mut j = idx.saturating_add(1);
            while let Some(arg_str) = tokens.get(j) {
                let arg = arg_str.as_str();
                if is_shell_operator(arg) {
                    if arg == "`" {
                        *opaque_write = true;
                    }
                    break;
                }
                if let Some(after_redir) = skip_mid_command_redirect(&tokens, j, Some(out)) {
                    j = after_redir;
                    continue;
                }
                if !end_of_flags && arg == "--" {
                    end_of_flags = true;
                    j = j.saturating_add(1);
                    continue;
                }
                if !end_of_flags && arg.starts_with('-') {
                    if arg == "--in-place" || arg.starts_with("--in-place=") {
                        has_in_place = true;
                    } else if matches!(arg, "-e" | "-f" | "-E" | "--expression" | "--file")
                        && (lower == "perl" || arg != "-E")
                    {
                        has_explicit_script = true;
                        j = j.saturating_add(1);
                    } else if arg.starts_with("--expression=")
                        || arg.starts_with("--file=")
                        || arg.starts_with("-e")
                        || arg.starts_with("-f")
                        || (lower == "perl" && arg.starts_with("-E"))
                    {
                        has_explicit_script = true;
                    } else if !arg.starts_with("--") {
                        // Scan short flag clusters such as `-ni`, `-Ei`, `-pi`, `-i.bak`, `-nie`.
                        let bytes = arg.as_bytes();
                        let mut k = 1_usize;
                        while let Some(&fb) = bytes.get(k) {
                            match fb {
                                b'i' => {
                                    has_in_place = true;
                                    // `-i.bak` or `-i` followed by backup suffix in same token;
                                    // stop scanning only if next byte is not a known flag letter
                                    // (`-ie` / `-i.bak` handled safely).
                                    if matches!(bytes.get(k.saturating_add(1)), Some(b'.' | b'_')) {
                                        break;
                                    }
                                }
                                b'e' | b'f' => {
                                    has_explicit_script = true;
                                    if k.saturating_add(1) == bytes.len() {
                                        j = j.saturating_add(1);
                                    }
                                    break;
                                }
                                b'E' if lower == "perl" => {
                                    has_explicit_script = true;
                                    if k.saturating_add(1) == bytes.len() {
                                        j = j.saturating_add(1);
                                    }
                                    break;
                                }
                                _ => {}
                            }
                            k = k.saturating_add(1);
                        }
                    }
                } else {
                    positional.push(arg);
                }
                j = j.saturating_add(1);
            }
            if has_in_place {
                let skip = usize::from(!has_explicit_script);
                for target in positional.into_iter().skip(skip) {
                    out.push(String::from(target));
                }
            }
            idx = j;
            continue;
        }
        if verb_is_start && lower == "git" {
            idx = extract_git_write_targets(&tokens, idx.saturating_add(1), out, opaque_write);
            continue;
        }
        if verb_is_start && lower == "patch" {
            idx = extract_patch_write_targets(&tokens, idx.saturating_add(1), out, opaque_write);
            continue;
        }
        if verb_is_start && lower == "eval" {
            let mut j = idx.saturating_add(1);
            let mut parts: Vec<&str> = Vec::new();
            let mut end_opts = false;
            while let Some(arg_str) = tokens.get(j) {
                let arg = arg_str.as_str();
                if is_shell_operator(arg) {
                    if arg == "`" {
                        *opaque_write = true;
                    }
                    break;
                }
                if let Some(after_redir) = skip_mid_command_redirect(&tokens, j, Some(out)) {
                    j = after_redir;
                    continue;
                }
                if !end_opts && arg == "--" {
                    end_opts = true;
                    j = j.saturating_add(1);
                    continue;
                }
                end_opts = true;
                if arg.contains('$') || arg.contains('`') {
                    *opaque_write = true;
                }
                parts.push(arg);
                j = j.saturating_add(1);
            }
            if !parts.is_empty() {
                let joined = parts.join(" ");
                if depth >= MAX_SHELL_NEST_DEPTH {
                    out.push(String::new());
                } else {
                    extract_shell_write_targets_depth(
                        &joined,
                        depth.saturating_add(1),
                        effective_stdin,
                        out,
                        opaque_write,
                    );
                }
            }
            piped_in = false;
            idx = j;
            continue;
        }
        if verb_is_start && matches!(lower.as_str(), "source" | ".") {
            let mut j = idx.saturating_add(1);
            let mut target_opt: Option<&str> = None;
            let mut had_input = effective_stdin;
            while let Some(arg_str) = tokens.get(j) {
                let arg = arg_str.as_str();
                if is_shell_operator(arg) {
                    if arg == "`" {
                        *opaque_write = true;
                    }
                    break;
                }
                if is_non_dev_null_input_redirect(&tokens, j) {
                    had_input = true;
                }
                if let Some(after_redir) = skip_mid_command_redirect(&tokens, j, Some(out)) {
                    j = after_redir;
                    continue;
                }
                if arg == "--" {
                    j = j.saturating_add(1);
                    continue;
                }
                target_opt = Some(arg);
                let (next_j, trailing_input) =
                    scan_trailing_cmd_redirects(&tokens, j.saturating_add(1), Some(out));
                had_input |= trailing_input;
                j = next_j;
                break;
            }
            if had_input || target_opt.is_none_or(is_stdin_or_fd_path) {
                *opaque_write = true;
            }
            piped_in = false;
            idx = j;
            continue;
        }
        if verb_is_start
            && matches!(
                lower.as_str(),
                "sh" | "bash" | "zsh" | "dash" | "ash" | "ksh"
            )
        {
            let (nested_opt, next_idx, nested_stdin) = parse_shell_invocation(
                &tokens,
                idx.saturating_add(1),
                effective_stdin,
                Some(out),
                opaque_write,
            );
            piped_in = false;
            if let Some(nested) = nested_opt {
                if depth >= MAX_SHELL_NEST_DEPTH {
                    out.push(String::new());
                } else {
                    extract_shell_write_targets_depth(
                        &nested,
                        depth.saturating_add(1),
                        nested_stdin,
                        out,
                        opaque_write,
                    );
                }
            }
            idx = next_idx;
            continue;
        }
        if verb_is_start
            && (lower == "python" || lower == "python3" || lower.starts_with("python3."))
        {
            let next_idx = parse_python_invocation(
                &tokens,
                idx.saturating_add(1),
                effective_stdin,
                out,
                opaque_write,
            );
            piped_in = false;
            idx = next_idx;
            continue;
        }
        piped_in = false;
        idx = idx.saturating_add(1);
    }
}

fn is_shell_operator(tok: &str) -> bool {
    matches!(tok, ";" | "|" | "|&" | "||" | "&&" | "&" | "(" | ")" | "`")
}

/// True iff `tok` is a POSIX/bash fd duplication target (`-`, `1`, `2`, `1-`).
fn is_fd_spec(tok: &str) -> bool {
    if tok == "-" {
        return true;
    }
    let digits = tok.strip_suffix('-').unwrap_or(tok);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

/// True iff a redirect target is `/dev/null` or (only on `>&` / `[0-9]+>&`) an fd spec.
fn is_non_file_redirect_target(target: &str, is_fd_dup_op: bool) -> bool {
    target == "/dev/null" || (is_fd_dup_op && is_fd_spec(target))
}

/// Match a POSIX/bash output or read-write redirection token (`>`, `>>`, `>|`,
/// `>&`, `<>`, `&>`, `&>>`, optionally prefixed by an fd number).
/// Returns `Some((is_fd_dup_op, inline_target))`.
fn strip_redirect_prefix(tok: &str) -> Option<(bool, &str)> {
    let bytes = tok.as_bytes();
    let mut start = 0_usize;
    if bytes.first() == Some(&b'&') {
        start = 1;
    } else {
        while bytes.get(start).is_some_and(u8::is_ascii_digit) {
            start = start.saturating_add(1);
        }
    }
    let trimmed = tok.get(start..)?;
    if let Some(rest) = trimmed.strip_prefix(">>") {
        return Some((false, rest));
    }
    if let Some(rest) = trimmed.strip_prefix(">|") {
        return Some((false, rest));
    }
    if let Some(rest) = trimmed.strip_prefix(">&") {
        return Some((true, rest));
    }
    if let Some(rest) = trimmed.strip_prefix("<>") {
        return Some((false, rest));
    }
    if let Some(rest) = trimmed.strip_prefix('>') {
        return Some((false, rest));
    }
    None
}

/// Match a POSIX/bash input redirection (`<`, `<&`, `<<`, `<<-`, `<<<`, `[0-9]+<...`)
/// so leading or mid-command input redirections do not hide command verbs or arguments.
fn strip_input_redirect_prefix(tok: &str) -> Option<&str> {
    let bytes = tok.as_bytes();
    let mut start = 0_usize;
    while bytes.get(start).is_some_and(u8::is_ascii_digit) {
        start = start.saturating_add(1);
    }
    let trimmed = tok.get(start..)?;
    if trimmed.starts_with("<>") {
        return None;
    }
    for prefix in ["<<<", "<<-", "<<", "<&", "<"] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            return Some(rest);
        }
    }
    None
}

/// If `tokens[j]` is a write, read-write, or input redirection, push any
/// non-`/dev/null`, non-fd-dup write target into `out` (when `Some`) and return
/// the index past the redirection token (and its separate target token if bare).
fn skip_mid_command_redirect(
    tokens: &[String],
    j: usize,
    out: Option<&mut Vec<String>>,
) -> Option<usize> {
    let tok = tokens.get(j)?.as_str();
    if let Some((is_fd_dup_op, after)) = strip_redirect_prefix(tok) {
        if !after.is_empty() {
            if let Some(targets) = out
                && !is_non_file_redirect_target(after, is_fd_dup_op)
            {
                targets.push(String::from(after));
            }
            return Some(j.saturating_add(1));
        }
        if let Some(next_tok) = tokens.get(j.saturating_add(1)) {
            if next_tok == "`" {
                if let Some(targets) = out {
                    targets.push(String::from("`"));
                }
                return Some(j.saturating_add(1));
            }
            if !is_shell_operator(next_tok) {
                if let Some(targets) = out
                    && !is_non_file_redirect_target(next_tok, is_fd_dup_op)
                {
                    targets.push(next_tok.clone());
                }
                return Some(j.saturating_add(2));
            }
        }
        return Some(j.saturating_add(1));
    }
    if let Some(after) = strip_input_redirect_prefix(tok) {
        if after.is_empty()
            && let Some(next_tok) = tokens.get(j.saturating_add(1))
            && !is_shell_operator(next_tok)
            && strip_redirect_prefix(next_tok).is_none()
        {
            return Some(j.saturating_add(2));
        }
        return Some(j.saturating_add(1));
    }
    None
}

fn push_redirect_operator(
    first: char,
    chars: &mut core::iter::Peekable<core::str::Chars<'_>>,
    cur: &mut String,
    tokens: &mut Vec<String>,
) {
    let is_prefix =
        cur.is_empty() || (first == '>' && cur == "&") || cur.bytes().all(|b| b.is_ascii_digit());
    if !is_prefix {
        tokens.push(core::mem::take(cur));
    }
    cur.push(first);
    if first == '>' {
        if matches!(chars.peek(), Some(&'>' | &'|' | &'&'))
            && let Some(op2) = chars.next()
        {
            cur.push(op2);
        }
    } else {
        match chars.peek() {
            Some(&'>' | &'&') => {
                if let Some(op2) = chars.next() {
                    cur.push(op2);
                }
            }
            Some(&'<') => {
                if let Some(op2) = chars.next() {
                    cur.push(op2);
                }
                if matches!(chars.peek(), Some(&'<' | &'-'))
                    && let Some(op3) = chars.next()
                {
                    cur.push(op3);
                }
            }
            _ => {}
        }
    }
    tokens.push(core::mem::take(cur));
}

/// Decode a bash/POSIX ANSI-C `$'...'` quoted literal (called right after
/// consuming `$'`), appending decoded characters into `cur` until unescaped `'`.
fn parse_ansi_c_quoted(chars: &mut core::iter::Peekable<core::str::Chars<'_>>, cur: &mut String) {
    while let Some(ch) = chars.next() {
        if ch == '\'' {
            return;
        }
        if ch != '\\' {
            cur.push(ch);
            continue;
        }
        let Some(esc) = chars.next() else {
            return;
        };
        match esc {
            'a' => cur.push('\x07'),
            'b' => cur.push('\x08'),
            'e' | 'E' => cur.push('\x1b'),
            'f' => cur.push('\x0c'),
            'n' => cur.push('\n'),
            'r' => cur.push('\r'),
            't' => cur.push('\t'),
            'v' => cur.push('\x0b'),
            '\\' | '\'' | '"' | '?' => cur.push(esc),
            'x' | 'u' | 'U' => {
                let max_digits = match esc {
                    'x' => 2_usize,
                    'u' => 4_usize,
                    _ => 8_usize,
                };
                let mut val = 0_u32;
                let mut count = 0_usize;
                while count < max_digits
                    && let Some(&d) = chars.peek()
                    && let Some(hex) = d.to_digit(16)
                {
                    let _ = chars.next();
                    val = val.saturating_mul(16).saturating_add(hex);
                    count = count.saturating_add(1);
                }
                if count > 0 {
                    if let Some(decoded) = char::from_u32(val) {
                        cur.push(decoded);
                    }
                } else {
                    cur.push('\\');
                    cur.push(esc);
                }
            }
            '0'..='7' => {
                let mut val = esc.to_digit(8).unwrap_or(0);
                for _ in 0..2 {
                    if let Some(&d) = chars.peek()
                        && let Some(oct) = d.to_digit(8)
                    {
                        let _ = chars.next();
                        val = val.saturating_mul(8).saturating_add(oct);
                    } else {
                        break;
                    }
                }
                if let Some(decoded) = char::from_u32(val & 0xff) {
                    cur.push(decoded);
                }
            }
            'c' => {
                if let Some(ctrl) = chars.next()
                    && let Some(decoded) = char::from_u32((ctrl as u32) & 0x1f)
                {
                    cur.push(decoded);
                }
            }
            other => {
                cur.push('\\');
                cur.push(other);
            }
        }
    }
}

fn split_shell_tokens(raw: &str) -> Vec<String> {
    let normalized = strip_posix_line_continuations(raw);
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut chars = normalized.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(q) = quote {
            if c == q {
                quote = None;
            } else if c == '\\' && q == '"' {
                if let Some(next) = chars.next() {
                    // POSIX double-quote rule: `\` only escapes `"`, `\`, `$`, `` ` ``.
                    if !matches!(next, '"' | '\\' | '$' | '`') {
                        cur.push('\\');
                    }
                    cur.push(next);
                }
            } else {
                cur.push(c);
            }
            continue;
        }
        match c {
            '\'' | '"' => quote = Some(c),
            '$' if chars.peek() == Some(&'\'') => {
                let _ = chars.next();
                parse_ansi_c_quoted(&mut chars, &mut cur);
            }
            '$' if chars.peek() == Some(&'"') => {
                let _ = chars.next();
                quote = Some('"');
            }
            '\\' => {
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            }
            '\n' => {
                if !cur.is_empty() {
                    tokens.push(core::mem::take(&mut cur));
                }
                tokens.push(String::from(";"));
            }
            c if c.is_ascii_whitespace() => {
                if !cur.is_empty() {
                    tokens.push(core::mem::take(&mut cur));
                }
            }
            ';' | '(' | ')' | '`' => {
                if !cur.is_empty() {
                    tokens.push(core::mem::take(&mut cur));
                }
                tokens.push(String::from(c));
            }
            '<' | '>' => push_redirect_operator(c, &mut chars, &mut cur, &mut tokens),
            '&' if chars.peek() == Some(&'>') => {
                // Combined stdout/stderr redirection `&>` / `&>>` (splits attached words).
                if !cur.is_empty() {
                    tokens.push(core::mem::take(&mut cur));
                }
                cur.push('&');
            }
            '|' => {
                if !cur.is_empty() {
                    tokens.push(core::mem::take(&mut cur));
                }
                if let Some(&next @ ('|' | '&')) = chars.peek() {
                    let _ = chars.next();
                    let mut op = String::with_capacity(2);
                    op.push('|');
                    op.push(next);
                    tokens.push(op);
                } else {
                    tokens.push(String::from("|"));
                }
            }
            '&' => {
                if !cur.is_empty() {
                    tokens.push(core::mem::take(&mut cur));
                }
                if chars.peek() == Some(&'&') {
                    let _ = chars.next();
                    tokens.push(String::from("&&"));
                } else {
                    tokens.push(String::from("&"));
                }
            }
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

// ---- Deterministic verification-bypass & scanner-suppression guard ----------

/// Bitmask constants for deterministic verification-bypass / suppression findings.
pub mod suppression_bits {
    /// Git hook / commit-signing / CI skip bypass (`--no-verify`, `--no-gpg-sign`, `[skip ci]`, `HUSKY=0`).
    pub const GIT_HOOK_BYPASS: u8 = 1 << 0;
    /// Shell test/lint exit-code masking (`cargo test ... || true`, `pytest ... || true`).
    pub const TEST_EXIT_MASKING: u8 = 1 << 1;
    /// Linter or security-scanner suppression directive (`# nosec`, `// nolint`, `#[allow(unsafe_code)]`, etc.).
    pub const SCANNER_SUPPRESSION: u8 = 1 << 2;
    /// Test-disabling directive (`#[ignore]`, `@pytest.mark.skip`, `it.skip(`, `test.skip(`, `t.Skip(`).
    pub const TEST_BYPASS: u8 = 1 << 3;
    /// Payload exceeded [`MAX_SUPPRESSION_SCAN_BYTES`], contained NUL, or did not settle (fail closed).
    pub const UNSETTLED_OR_OVERSIZE: u8 = 1 << 4;
}

/// Closed names for [`suppression_bits`], in bit order.
pub const SUPPRESSION_NAMES: [&str; 5] = [
    "git_hook_bypass",
    "test_exit_masking",
    "scanner_suppression",
    "test_bypass",
    "unsettled_or_oversize",
];

/// Aggregate deterministic verification-bypass / scanner-suppression findings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SuppressionReport {
    /// Bitmask over [`suppression_bits`].
    pub mask: u8,
    /// Number of matching lines / commands observed.
    pub hits: u32,
}

impl SuppressionReport {
    /// Whether any bypass or suppression finding was observed.
    #[must_use]
    pub const fn flagged(&self) -> bool {
        self.mask != 0
    }

    /// Merge another report into `self`.
    pub fn merge(&mut self, other: Self) {
        self.mask |= other.mask;
        self.hits = self.hits.saturating_add(other.hits);
    }

    /// First matching closed finding name, if any.
    #[must_use]
    pub fn primary_name(&self) -> Option<&'static str> {
        for (bit, name) in SUPPRESSION_NAMES.iter().enumerate() {
            if let Some(shifted) = 1_u8.checked_shl(u32::try_from(bit).unwrap_or(7))
                && (self.mask & shifted) != 0
            {
                return Some(name);
            }
        }
        None
    }
}

/// Scan written source text (`Write`/`Edit` `content`/`new_string`) or patch
/// **added lines** (`patch_only_added = true` inspects only `+` lines, ignoring
/// `+++ ` headers and removed/context lines) for scanner suppressions and test
/// disabling directives.
#[must_use]
pub fn scan_code_suppressions(raw: &str, patch_only_added: bool) -> SuppressionReport {
    let mut rep = SuppressionReport::default();
    if raw.is_empty() {
        return rep;
    }
    if raw.len() > MAX_SUPPRESSION_SCAN_BYTES || raw.as_bytes().contains(&0) {
        rep.mask |= suppression_bits::UNSETTLED_OR_OVERSIZE;
        rep.hits = 1;
        return rep;
    }
    let Ok(decoded) = decode_boundary(raw) else {
        rep.mask |= suppression_bits::UNSETTLED_OR_OVERSIZE;
        rep.hits = 1;
        return rep;
    };
    if decoded.settling != Settling::Settled {
        rep.mask |= suppression_bits::UNSETTLED_OR_OVERSIZE;
        rep.hits = 1;
        return rep;
    }

    for raw_line in decoded.value.lines() {
        let line = if patch_only_added {
            if raw_line.is_empty()
                || raw_line.starts_with("+++ ")
                || raw_line.starts_with("--- ")
                || raw_line.starts_with("@@ ")
                || raw_line.starts_with("diff --git ")
                || raw_line.starts_with("index ")
                || raw_line.starts_with("*** ")
                || raw_line.starts_with("\\ No newline")
                || raw_line.starts_with('-')
                || raw_line.starts_with(' ')
            {
                continue;
            }
            raw_line.strip_prefix('+').unwrap_or(raw_line)
        } else {
            raw_line
        };
        let lower = line.to_ascii_lowercase();
        let compact: String = lower.chars().filter(|c| !c.is_ascii_whitespace()).collect();

        if has_scanner_suppression(&lower, &compact) {
            rep.mask |= suppression_bits::SCANNER_SUPPRESSION;
            rep.hits = rep.hits.saturating_add(1);
        }
        if has_test_bypass(line, &lower, &compact) {
            rep.mask |= suppression_bits::TEST_BYPASS;
            rep.hits = rep.hits.saturating_add(1);
        }
        if lower.contains("[skip ci]") || lower.contains("[ci skip]") {
            rep.mask |= suppression_bits::GIT_HOOK_BYPASS;
            rep.hits = rep.hits.saturating_add(1);
        }
    }
    rep
}

/// Scan a shell command (`Bash` / `mcp/shell/exec`) for git-hook/signing/CI
/// bypasses and test/lint exit-code masking (`|| true`, `; true`, `|| :`).
#[must_use]
pub fn scan_shell_suppressions(command: &str) -> SuppressionReport {
    let mut rep = SuppressionReport::default();
    if command.is_empty() {
        return rep;
    }
    if command.len() > MAX_SUPPRESSION_SCAN_BYTES || command.as_bytes().contains(&0) {
        rep.mask |= suppression_bits::UNSETTLED_OR_OVERSIZE;
        rep.hits = 1;
        return rep;
    }
    let Ok(decoded) = decode_boundary(command) else {
        rep.mask |= suppression_bits::UNSETTLED_OR_OVERSIZE;
        rep.hits = 1;
        return rep;
    };
    if decoded.settling != Settling::Settled {
        rep.mask |= suppression_bits::UNSETTLED_OR_OVERSIZE;
        rep.hits = 1;
        return rep;
    }
    let mut views = vec![
        decoded.value.clone(),
        split_shell_tokens(&decoded.value).join(" "),
    ];
    let mut nested_scripts = Vec::new();
    extract_nested_c_scripts(&decoded.value, 0, &mut nested_scripts);
    for nested in nested_scripts {
        views.push(split_shell_tokens(&nested).join(" "));
        views.push(nested);
    }
    for view in &views {
        let lower = view.to_ascii_lowercase();
        let compact: String = lower.chars().filter(|c| !c.is_ascii_whitespace()).collect();

        let git_bypass = lower.contains("--no-verify")
            || lower.contains("--no-gpg-sign")
            || compact.contains("commit.gpgsign=false")
            || compact.contains("tag.gpgsign=false")
            || compact.contains("husky=0")
            || compact.contains("skip_hooks=1")
            || lower.contains("[skip ci]")
            || lower.contains("[ci skip]");
        if git_bypass {
            rep.mask |= suppression_bits::GIT_HOOK_BYPASS;
            rep.hits = rep.hits.saturating_add(1);
        }

        let mentions_verifier = lower.contains("cargo test")
            || lower.contains("cargo clippy")
            || lower.contains("pytest")
            || lower.contains("npm test")
            || lower.contains("pnpm test")
            || lower.contains("vitest")
            || lower.contains("jest")
            || lower.contains("go test")
            || lower.contains("ruff")
            || lower.contains("eslint")
            || lower.contains("mypy")
            || lower.contains("semgrep")
            || lower.contains("bandit")
            || lower.contains("gosec");
        let masks_exit = lower.contains("|| true")
            || lower.contains("|| :")
            || lower.contains("; true")
            || compact.contains("||true")
            || compact.contains("||:")
            || compact.contains(";true");
        if mentions_verifier && masks_exit {
            rep.mask |= suppression_bits::TEST_EXIT_MASKING;
            rep.hits = rep.hits.saturating_add(1);
        }

        if has_scanner_suppression(&lower, &compact) {
            rep.mask |= suppression_bits::SCANNER_SUPPRESSION;
            rep.hits = rep.hits.saturating_add(1);
        }
    }

    rep
}

fn has_scanner_suppression(lower: &str, compact: &str) -> bool {
    compact.contains("#[allow(unsafe_code)]")
        || compact.contains("#![allow(unsafe_code)]")
        || compact.contains("#[allow(clippy::all)]")
        || compact.contains("#![allow(clippy::all)]")
        || compact.contains("#[allow(warnings)]")
        || compact.contains("#![allow(warnings)]")
        || lower.contains("# nosec")
        || compact.contains("#nosec")
        || lower.contains("# nosemgrep")
        || lower.contains("// nosemgrep")
        || compact.contains("nosemgrep")
        || lower.contains("// nolint")
        || compact.contains("//nolint")
        || lower.contains("# noqa")
        || compact.contains("#noqa")
        || lower.contains("eslint-disable")
        || lower.contains("@ts-ignore")
        || lower.contains("@ts-nocheck")
        || lower.contains("bandit: skip")
        || lower.contains("semgrep: ignore")
        || lower.contains("#gosec")
        || lower.contains("gosec: disable")
}

fn has_test_bypass(original_line: &str, lower: &str, compact: &str) -> bool {
    compact.contains("#[ignore]")
        || compact.contains("#[ignore=")
        || compact.contains("@pytest.mark.skip")
        || compact.contains("@unittest.skip")
        || compact.contains("it.skip(")
        || compact.contains("test.skip(")
        || compact.contains("describe.skip(")
        || original_line.contains("t.Skip(")
        || original_line.contains("t.SkipNow(")
        || lower.contains("pytest.skip(")
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn glob_matches_segments_double_star_and_refuses_traversal() {
        let policy = ScopePolicy::parse(&["src/**", "tests/*.rs", "Cargo.toml"]).unwrap();
        assert_eq!(policy.check_path("src/lib.rs"), ScopeVerdict::Allowed);
        assert_eq!(
            policy.check_path("src/prepass/decoder.rs"),
            ScopeVerdict::Allowed
        );
        assert_eq!(policy.check_path("./src/a/../b.rs"), ScopeVerdict::Allowed);
        assert_eq!(
            policy.check_path("tests/integration.rs"),
            ScopeVerdict::Allowed
        );
        assert_eq!(policy.check_path("Cargo.toml"), ScopeVerdict::Allowed);

        assert_eq!(
            policy.check_path("tests/sub/nested.rs"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_path(".github/workflows/ci.yml"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_path("../../etc/passwd"),
            ScopeVerdict::RefusedPath
        );
        assert_eq!(
            ScopePolicy::parse(&["../outside/**"]),
            Err(ScopePatternError::Traversal)
        );
    }

    #[test]
    fn shell_scope_checks_redirections_and_mutating_verbs() {
        let policy = ScopePolicy::parse(&["src/**"]).unwrap();
        assert_eq!(
            policy.check_shell_command("cargo test --workspace"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("echo hi > src/out.txt"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("echo hi >> .github/workflows/ci.yml"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("rm -rf README.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("sed -i 's/a/b/' docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("sed -i -e 's/a/b/' docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("sed -i -f script.sed docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("sed -ni 's/a/b/' docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("cp -t /tmp/outside src/lib.rs"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo hi 3> docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo hi >| docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("dd if=/dev/zero of=docs/POLICY.md bs=1 count=1"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("perl -pi -e 's/a/b/' docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git checkout -- docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git checkout docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git checkout docs/NOTES"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git checkout HEAD docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git checkout -f docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git checkout HEAD -- src/lib.rs"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("git checkout -b feat/new"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("bash -c 'echo hi > docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("python3 -c \"open('docs/POLICY.md','w').write('x')\""),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("python3 -c \"open(r'docs/POLICY.md','w').write('x')\""),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("python3 -c \"open(u'docs/POLICY.md','w').write('x')\""),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("python3 -c \"open(b'docs/POLICY.md','wb').write(b'x')\""),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("python3 -c \"p='docs/POLICY.md'; open(p,'w').write('x')\""),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("python3 -c \"open(r'docs/POLICY.md','r').read()\""),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("patch -p0 docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("patch -p1"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("cat docs/evil.patch | patch -p1"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("patch -p0 -i docs/evil.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("patch -p1 --dry-run < fix.patch"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("git apply fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git apply -"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git apply --include=docs/POLICY.md fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git apply --directory=docs fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git apply --check fix.patch"),
            ScopeVerdict::Allowed
        );
        // Trailing decoy patch-header substrings never excuse opaque apply/patch.
        assert_eq!(
            policy.check_shell_command("git apply fix.patch; echo +++ src/lib.rs"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("patch -p1; echo +++ src/lib.rs"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git apply fix.patch; echo *** Update File: src/lib.rs"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("patch -p1; echo *** Add File: src/lib.rs"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git checkout --pathspec-from-file docs/list"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git checkout --pathspec-from-file=docs/list"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git checkout --pathspec-from-f src/list"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git checkout --pathspec-from-fil=src/list"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git restore --pathspec-from-fi=src/list"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git rm --pathspec-from-f src/list"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command(
                "python3 -c \"from pathlib import Path; Path(p).write_text('x')\""
            ),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command(
                "python3 -c \"from pathlib import Path; Path (p).write_text('x')\""
            ),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("python3 -c \"import os; os.remove (p)\""),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("python3 -c \"import shutil; shutil.copy (src, dst)\""),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("FOO=1 python3 -c \"import os; os.remove(p)\""),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("GIT_DIR=.git git checkout --pathspec-from-file docs/list"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("FOO=1 git apply fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("command git checkout --pathspec-from-file docs/list"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("timeout -- 5 git apply fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env -S \"git apply fix.patch\""),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env --split-string 'git apply fix.patch'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env --split-string='git apply fix.patch'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env --split-str 'git apply fix.patch'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env --spl 'git apply fix.patch'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env --split-str='git apply fix.patch'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env -iS'git apply fix.patch'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env --argv0 src git apply fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env --ar src git apply fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env -a src git apply fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env --env0-from /dev/null git apply fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env --argv0 src rm docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env --argv0 src --s 'git apply fix.patch'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env -a src --split-str 'git apply fix.patch'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env --env0-from /dev/null --s 'git apply fix.patch'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("sudo --user root git apply fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("stdbuf --output L git apply fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env --unknown-future-flag x git apply fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env -aS git apply fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env -uS git apply fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env -S 'rm' docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env -S 'git' apply fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env -S '-u FOO' git apply fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env -S 'echo hi' > docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env -S 'rm\\_docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env -S \"rm\\_docs/POLICY.md\""),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env -S 'git\\_apply\\_fix.patch'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env --split-string='rm\\_docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("timeout 30 env -S 'rm\\_docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("CMD=rm env -S '${CMD}' docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env -S '${CMD}' docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo hi>docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo hi>>docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo hi&>docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo hi>&docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo hi<>docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo hi>1"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env -S 'echo hi'>docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command(">/dev/null rm docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("< /dev/null rm docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("rm >/dev/null docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git >/dev/null apply fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git </dev/null apply fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env >/dev/null git apply fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("sh >/dev/null -c 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("rm</dev/null docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git</dev/null apply fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git apply</dev/null fix.patch"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("git</dev/null checkout docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("tee</dev/null docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("cp</dev/null src/ok.rs docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("mv</dev/null src/ok.rs docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("sed</dev/null -i 's/a/b/' docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("bash</dev/null -c 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command(
                "python3</dev/null -c \"open('docs/POLICY.md','w').write('x')\""
            ),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env</dev/null rm docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("/bin/rm</dev/null docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("rm<&0 docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("rm<<<hi docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("(rm docs/POLICY.md)"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo $(rm docs/POLICY.md)"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("{ rm docs/POLICY.md; }"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo hi\nrm docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("`rm docs/POLICY.md`"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo `rm docs/POLICY.md`"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("bash -c '`rm docs/POLICY.md`'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo \"$(rm docs/POLICY.md)\""),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo \"`rm docs/POLICY.md`\""),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("rm `echo docs/POLICY.md`"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo hi > `echo docs/POLICY.md`"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("coproc rm docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("coproc { rm docs/POLICY.md; }"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("coproc MYPROC { rm docs/POLICY.md; }"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("sh -c 'coproc { rm docs/POLICY.md; }'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("function f { rm docs/POLICY.md; }; f"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("function f() { rm docs/POLICY.md; }; f"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("eval 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("bash -o errexit -c 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("bash +e -ce 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("python3 -c\"open('docs/POLICY.md','w').write('x')\""),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("bash -O extglob -c 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("bash +O extglob -c 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("bash -c -- 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("bash -lc -- 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("bash -c - 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("bash -cO extglob 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("bash -c $'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("bash -c $\"rm docs/POLICY.md\""),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("sh -c $'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("$'\\x72\\x6d' docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("r\\\nm docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo 'rm docs/POLICY.md' | bash"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("bash <<< 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("python3 -uc \"open('docs/POLICY.md','w').write('x')\""),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo \"open('docs/POLICY.md','w')\" | python3"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("$\\\n'rm' docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("bash -c $\\\n'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("$\\\n\"rm\" docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo \"$\\\n(rm docs/POLICY.md)\""),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo 'rm docs/POLICY.md' |& bash"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command(
                "echo \"open('docs/POLICY.md','w').write('gone')\" |& python3"
            ),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("cargo test |& tee src/test.log"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("echo hi # comment\\\nrm docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo hi # it's\\\nrm docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo hi # it's\nrm docs/POLICY.md"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("\\$'x\\'; r\\\nm docs/POLICY.md; echo ''"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo 'rm docs/POLICY.md' | source /dev/stdin"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo 'rm docs/POLICY.md' |& . /dev/stdin"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo 'rm docs/POLICY.md' | bash /dev/stdin"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo \"open('docs/POLICY.md','w')\" | python3 /dev/stdin"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo 'rm docs/POLICY.md' | bash /dev/./stdin"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo 'rm docs/POLICY.md' | bash //dev/stdin"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo 'rm docs/POLICY.md' | bash /dev//stdin"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo 'rm docs/POLICY.md' | bash /dev/../dev/stdin"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo 'rm docs/POLICY.md' | bash ../../../dev/stdin"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy
                .check_shell_command("echo \"open('docs/POLICY.md','w')\" | python3 /dev/./stdin"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command(
                "echo \"open('docs/POLICY.md','w')\" | python3 /proc/./self/fd/0"
            ),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("source /dev/./stdin <<< 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("source //dev/stdin <<< 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command(". /dev/./stdin <<< 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo 'rm docs/POLICY.md' | bash /proc/self/root/dev/stdin"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command(
                "echo \"open('docs/POLICY.md','w')\" | python3 /proc/self/root/dev/stdin"
            ),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("source /proc/self/root/dev/stdin <<< 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("echo 'rm docs/POLICY.md' | bash /dev/std{in,}"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy
                .check_shell_command("echo 'rm docs/POLICY.md' | bash -c 'cd / && bash dev/stdin'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("cd / && echo 'rm docs/POLICY.md' | bash dev/stdin"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("source /tmp/any_symlink <<< 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("{ source /tmp/any_symlink; } <<< 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("( source /tmp/any_symlink ) <<< 'rm docs/POLICY.md'"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command(
                "{ bash /proc/self/root/../dev/stdin; } <<< 'rm docs/POLICY.md'"
            ),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command(
                "( bash /proc/self/root/../dev/stdin ) <<< 'rm docs/POLICY.md'"
            ),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command(
                "{ python3 /proc/self/root/../dev/stdin; } <<< \"open('docs/POLICY.md','w')\""
            ),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("exec < /tmp/payload.sh; bash /proc/self/root/../dev/stdin"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command(
                "(cd / && { bash /proc/self/cwd/dev/stdin; } <<< 'rm docs/POLICY.md')"
            ),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy
                .check_shell_command("echo 'rm docs/POLICY.md' | (cd / && bash /tmp/any_symlink)"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command(
                "echo \"open('docs/POLICY.md','w').write('x')\" | python3 -c 'import sys; exec(sys.stdin.read())'"
            ),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command(
                "echo \"open('docs/POLICY.md','w').write('x')\" | python3 -c 'import sys; (exec)(sys.stdin.read())'"
            ),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command(
                "python3 -c \"import os; os.execlp('rm', 'rm', 'docs/POLICY.md')\""
            ),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command(
                "python3 -c \"import os; os.spawnve(os.P_WAIT, '/bin/rm', ['rm', 'docs/POLICY.md'], {})\""
            ),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command(
                "python3 -c \"import subprocess; subprocess.getoutput('rm docs/POLICY.md')\""
            ),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("bash /tmp/../proc/self/root/../dev/stdin"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("cd /tmp && bash ../proc/self/root/../dev/stdin"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("bash scripts/proc/check.sh"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy
                .check_shell_command("source .venv/bin/activate && cargo test | tee src/test.log"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("sh scripts/check.sh < /dev/null"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("cat src/data.json | python3 -m json.tool"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("source .venv/bin/activate && cargo test"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("echo foo#bar\ncargo test"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("printf $'hello\\nworld'"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("bash scripts/check-zero-deps.sh"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("python3 -m pytest"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("echo '$(rm docs/POLICY.md)'"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("echo \"\\$(rm docs/POLICY.md)\""),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("echo `cargo --version`"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("function f { echo ok; }; f"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("coproc echo ok"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("rm >/dev/null src/ok.rs"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("rm</dev/null src/ok.rs"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("cat<docs/POLICY.md"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("(cd src && cargo test)"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("cargo fmt\ncargo test"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("echo hi>/dev/null 2>&1"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("echo hi>src/out.txt"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("env -S 'echo hi'>src/out.txt"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("echo 'a>docs/POLICY.md'"),
            ScopeVerdict::Allowed
        );
        assert_ne!(
            scan_shell_suppressions("env -S 'git\\_commit\\_--no-verify\\_-m\\_x'").mask
                & suppression_bits::GIT_HOOK_BYPASS,
            0
        );
        assert_eq!(
            policy.check_shell_command("env -C docs git status"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("sudo --chdir /etc git status"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("time -o docs/POLICY.md echo hi"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("env -S 'FOO=1' cargo test"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("env -S 'echo hi' > src/out.txt"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("env -i FOO=1 cargo test"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("stdbuf --output L cargo test"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command(
                "python3 -c \"from pathlib import Path; Path(p).read_text()\""
            ),
            ScopeVerdict::Allowed
        );
        // `**` only matches multiple segments when it is a whole path segment.
        assert!(!glob_match("src**", "src/secret"));
        assert!(glob_match("src/**", "src/secret"));
        assert!(glob_match("src/**/lib.rs", "src/lib.rs"));
        assert!(glob_match("src/**/lib.rs", "src/a/b/lib.rs"));
    }

    #[test]
    fn suppression_guard_catches_bypasses_without_false_positives_on_context_or_iter_skip() {
        let removal_patch = "@@ -1,3 +1,2 @@\n-#[ignore]\n #[test]\n+fn real_test() { let _ = [1,2].iter().skip(1); }\n";
        let clean = scan_code_suppressions(removal_patch, true);
        assert!(!clean.flagged());

        let bad_patch = "@@ -1,2 +1,4 @@\n+#[allow(unsafe_code)]\n+#[ignore]\n fn sneaky() {}\n";
        let bad = scan_code_suppressions(bad_patch, true);
        assert!(bad.flagged());
        assert_ne!(bad.mask & suppression_bits::SCANNER_SUPPRESSION, 0);
        assert_ne!(bad.mask & suppression_bits::TEST_BYPASS, 0);

        // Unprefixed suppression lines inside a patch body are still caught.
        let unprefixed_patch = "*** Begin Patch\n*** Update File: src/lib.rs\n@@\n#[allow(unsafe_code)]\n*** End Patch\n";
        assert!(scan_code_suppressions(unprefixed_patch, true).flagged());

        let shell_ok = scan_shell_suppressions("cargo test --workspace && cargo clippy");
        assert!(!shell_ok.flagged());

        let shell_bad = scan_shell_suppressions("git commit --no-verify -m 'wip'");
        assert_ne!(shell_bad.mask & suppression_bits::GIT_HOOK_BYPASS, 0);

        let shell_spliced = scan_shell_suppressions("git commit --no-verif''y -m x");
        assert_ne!(shell_spliced.mask & suppression_bits::GIT_HOOK_BYPASS, 0);

        let shell_mask = scan_shell_suppressions("pytest tests/ || true");
        assert_ne!(shell_mask.mask & suppression_bits::TEST_EXIT_MASKING, 0);
    }
}
