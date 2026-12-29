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

use crate::memory_guard::{MemoryTargetKind, classify_protected_path};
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

    /// Check one raw target path against the allowed-scope patterns (without
    /// a `cwd` base directory).
    #[must_use]
    pub fn check_path(&self, raw_path: &str) -> ScopeVerdict {
        self.check_path_in_cwd(raw_path, None)
    }

    /// Check one raw target path against the allowed-scope patterns, resolving
    /// absolute host tool paths (such as Claude Code's `Write /proj/src/a.rs`)
    /// relative to `cwd` when `cwd` is provided and the path stays inside `cwd`.
    ///
    /// Relative patterns (`src/**`, `**`) NEVER match unanchored absolute paths
    /// outside `cwd` (such as `/etc/passwd`). Matching is case-sensitive on
    /// normalized path segments to match POSIX filesystems.
    #[must_use]
    pub fn check_path_in_cwd(&self, raw_path: &str, cwd: Option<&str>) -> ScopeVerdict {
        let Ok(norm_kind) = classify_protected_path(raw_path) else {
            return ScopeVerdict::RefusedPath;
        };
        if norm_kind.kind == MemoryTargetKind::RootEscape || norm_kind.normalized.is_empty() {
            return ScopeVerdict::RefusedPath;
        }
        let Some((path_is_abs, norm_path)) = canonicalize_scope_path(raw_path) else {
            return ScopeVerdict::RefusedPath;
        };
        let norm_cwd = cwd.and_then(|c| {
            let (is_abs, p) = canonicalize_scope_path(c)?;
            is_abs.then_some(p)
        });

        let path_is_home = !path_is_abs && is_home_or_external_env_path(&norm_path);
        let mut rel_candidate: Option<String> = None;
        let mut abs_candidate: Option<String> = None;
        if path_is_home {
            // Home-directory and external-env paths (`~`, `~/.bashrc`, `~user/...`,
            // `$HOME/...`, `${HOME}/...`, `$TMPDIR/...`, `$XDG_*_HOME/...`) live outside
            // the workspace `cwd` and must never match relative globs (including `**`).
        } else if path_is_abs {
            abs_candidate = Some(norm_path.clone());
            if let Some(base) = &norm_cwd {
                if base == "/" {
                    if let Some(stripped) = norm_path.strip_prefix('/')
                        && !stripped.is_empty()
                    {
                        rel_candidate = Some(String::from(stripped));
                    }
                } else if let Some(rest) = norm_path.strip_prefix(base.as_str())
                    && let Some(stripped) = rest.strip_prefix('/')
                    && !stripped.is_empty()
                {
                    rel_candidate = Some(String::from(stripped));
                }
            }
        } else {
            rel_candidate = Some(norm_path.clone());
            if let Some(base) = &norm_cwd {
                let mut joined = base.clone();
                if !joined.ends_with('/') {
                    joined.push('/');
                }
                joined.push_str(&norm_path);
                abs_candidate = Some(joined);
            }
        }

        for pat in &self.patterns {
            if pat.starts_with('/') {
                if abs_candidate.as_deref().is_some_and(|p| glob_match(pat, p)) {
                    return ScopeVerdict::Allowed;
                }
            } else if rel_candidate.as_deref().is_some_and(|p| glob_match(pat, p)) {
                return ScopeVerdict::Allowed;
            }
        }
        ScopeVerdict::OutOfScope
    }

    /// Inspect a shell command for write/delete file targets (without a `cwd`
    /// base directory).
    #[must_use]
    pub fn check_shell_command(&self, command: &str) -> ScopeVerdict {
        self.check_shell_command_in_cwd(command, None)
    }

    /// Inspect a shell command for write/delete file targets (redirections,
    /// mutating verbs, wrappers, nested shells, and inline `python -c` scripts)
    /// and verify every extracted file target stays inside the allowed scope
    /// (resolving absolute paths relative to `cwd` when supplied).
    ///
    /// Fails closed ([`ScopeVerdict::RefusedPath`]) on oversized (`> 65_536` B),
    /// NUL-carrying, malformed, or unsettled commands.
    #[must_use]
    pub fn check_shell_command_in_cwd(&self, command: &str, cwd: Option<&str>) -> ScopeVerdict {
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
            if has_unexpanded_shell_meta(&target) {
                opaque_write = true;
                continue;
            }
            match self.check_path_in_cwd(&target, cwd) {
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

/// Whether a shell-extracted write-target token contains unexpanded shell
/// metacharacters (`$`, `` ` ``, `{`, `}`, `*`, `?`, `[`) whose runtime
/// expansion could escape the allowed scope.
fn has_unexpanded_shell_meta(target: &str) -> bool {
    target
        .as_bytes()
        .iter()
        .any(|b| matches!(b, b'$' | b'`' | b'{' | b'}' | b'*' | b'?' | b'['))
}

/// Whether a non-`/` path is anchored to a home directory or external OS env
/// root (`~`, `~/...`, `~user/...`, `$HOME`, `${HOME}`, `$TMPDIR`,
/// `$XDG_{CONFIG,DATA,CACHE}_HOME`) and therefore must never match relative
/// `--allowed-scope` globs (including `**`).
fn is_home_or_external_env_path(norm_path: &str) -> bool {
    const ENV_ROOTS: &[&str] = &[
        "HOME",
        "TMPDIR",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
    ];
    if norm_path.starts_with('~') {
        return true;
    }
    if let Some(after_dollar) = norm_path.strip_prefix('$') {
        if let Some(braced) = after_dollar.strip_prefix('{') {
            for &var in ENV_ROOTS {
                if let Some(rest) = braced.strip_prefix(var)
                    && matches!(rest.as_bytes().first(), Some(b'}' | b':' | b'-' | b'+'))
                {
                    return true;
                }
            }
        } else {
            for &var in ENV_ROOTS {
                if let Some(rest) = after_dollar.strip_prefix(var)
                    && matches!(rest.as_bytes().first(), None | Some(b'/'))
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Case-preserving lexical canonicalization for scope paths (`./a/b/../c` ->
/// `a/c`, `/proj/src/a.rs` -> `/proj/src/a.rs`), refusing NUL, empty,
/// unsettled, or root-escaping (`..` above root) paths.
fn canonicalize_scope_path(raw: &str) -> Option<(bool, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 4_096 || trimmed.as_bytes().contains(&0) {
        return None;
    }
    let decoded = decode_boundary(trimmed).ok()?;
    if decoded.settling != Settling::Settled || decoded.value.as_bytes().contains(&0) {
        return None;
    }
    let norm_slashes = decoded.value.replace('\\', "/");
    let is_abs = norm_slashes.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for seg in norm_slashes.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            parts.pop()?;
            continue;
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        return is_abs.then(|| (true, String::from("/")));
    }
    let mut out = String::with_capacity(norm_slashes.len());
    if is_abs {
        out.push('/');
    }
    for (idx, part) in parts.iter().enumerate() {
        if idx > 0 {
            out.push('/');
        }
        out.push_str(part);
    }
    Some((is_abs, out))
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
    let folded = decoded.value.replace('\\', "/");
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

const MAX_PY_SCRIPT_BYTES: usize = 16_384;
const MAX_PY_TOKENS: usize = 4_096;

#[derive(Debug, Clone, PartialEq, Eq)]
enum PyTok {
    Ident(String),
    Str {
        text: String,
        is_bytes: bool,
        has_backslash: bool,
    },
    Num,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Comma,
    Colon,
    Semi,
    Dot,
    Eq,
    Star,
    Newline,
    OtherOp,
}

/// Pure, read-only stdlib modules and their allowed exported symbols in inline
/// `python -c` scripts under `--allowed-scope`. Any other `import` / `from` or
/// module attribute access fails closed.
const PYTHON_ALLOWED_MODULE_TABLE: &[(&str, &[&str])] = &[
    (
        "base64",
        &[
            "b16decode",
            "b16encode",
            "b32decode",
            "b32encode",
            "b64decode",
            "b64encode",
            "urlsafe_b64decode",
            "urlsafe_b64encode",
        ],
    ),
    ("binascii", &["crc32", "hexlify", "unhexlify"]),
    (
        "collections",
        &["Counter", "OrderedDict", "defaultdict", "deque"],
    ),
    ("csv", &["DictReader", "reader"]),
    (
        "datetime",
        &["date", "datetime", "time", "timedelta", "timezone"],
    ),
    ("decimal", &["Decimal"]),
    (
        "difflib",
        &[
            "SequenceMatcher",
            "context_diff",
            "get_close_matches",
            "ndiff",
            "unified_diff",
        ],
    ),
    (
        "fnmatch",
        &["filter", "fnmatch", "fnmatchcase", "translate"],
    ),
    ("fractions", &["Fraction"]),
    (
        "hashlib",
        &[
            "blake2b", "blake2s", "md5", "new", "sha1", "sha256", "sha512",
        ],
    ),
    (
        "itertools",
        &[
            "accumulate",
            "batched",
            "chain",
            "combinations",
            "count",
            "cycle",
            "dropwhile",
            "groupby",
            "islice",
            "pairwise",
            "permutations",
            "product",
            "repeat",
            "takewhile",
            "zip_longest",
        ],
    ),
    ("json", &["JSONDecodeError", "dumps", "load", "loads"]),
    (
        "math",
        &[
            "ceil", "comb", "cos", "dist", "e", "exp", "fabs", "floor", "fsum", "gcd", "hypot",
            "inf", "isclose", "isfinite", "isinf", "isnan", "isqrt", "lcm", "log", "log10", "log2",
            "nan", "perm", "pi", "pow", "prod", "sin", "sqrt", "tan", "tau", "trunc",
        ],
    ),
    (
        "pathlib",
        &["Path", "PurePath", "PurePosixPath", "PureWindowsPath"],
    ),
    ("pprint", &["pformat", "pprint"]),
    (
        "re",
        &[
            "A",
            "ASCII",
            "DOTALL",
            "I",
            "IGNORECASE",
            "M",
            "MULTILINE",
            "S",
            "VERBOSE",
            "X",
            "compile",
            "escape",
            "findall",
            "finditer",
            "fullmatch",
            "match",
            "search",
            "split",
            "sub",
            "subn",
        ],
    ),
    (
        "statistics",
        &[
            "fmean",
            "mean",
            "median",
            "median_high",
            "median_low",
            "mode",
            "multimode",
            "pstdev",
            "pvariance",
            "quantiles",
            "stdev",
            "variance",
        ],
    ),
    (
        "string",
        &[
            "ascii_letters",
            "ascii_lowercase",
            "ascii_uppercase",
            "digits",
            "hexdigits",
            "octdigits",
            "printable",
            "punctuation",
            "whitespace",
        ],
    ),
    (
        "sys",
        &[
            "api_version",
            "argv",
            "base_prefix",
            "byteorder",
            "executable",
            "hexversion",
            "implementation",
            "maxsize",
            "platform",
            "prefix",
            "stderr",
            "stdin",
            "stdout",
            "version",
            "version_info",
        ],
    ),
    ("textwrap", &["dedent", "fill", "indent", "shorten", "wrap"]),
    ("tomllib", &["TOMLDecodeError", "load", "loads"]),
];

fn lookup_allowed_python_module(module: &str) -> Option<(&'static str, &'static [&'static str])> {
    PYTHON_ALLOWED_MODULE_TABLE
        .iter()
        .find(|&&(m, _)| m == module)
        .copied()
}

fn allowed_python_module_symbols(module: &str) -> &'static [&'static str] {
    lookup_allowed_python_module(module).map_or(&[], |(_, syms)| syms)
}

/// Identifiers forbidden anywhere outside string literals/comments in inline
/// `python -c` scripts under `--allowed-scope` (code execution, dynamic
/// reflection, frame/class/async constructs, and mutating stdlib modules).
const PYTHON_BANNED_IDENTS: &[&str] = &[
    "aiter",
    "anext",
    "async",
    "asyncio",
    "await",
    "breakpoint",
    "builtins",
    "bytearray",
    "case",
    "class",
    "classmethod",
    "code",
    "codecs",
    "compile",
    "concurrent",
    "copyright",
    "credits",
    "ctypes",
    "def",
    "del",
    "delattr",
    "dir",
    "eval",
    "except",
    "exec",
    "exit",
    "fcntl",
    "finally",
    "format",
    "getattr",
    "global",
    "globals",
    "help",
    "importlib",
    "input",
    "inspect",
    "io",
    "license",
    "locals",
    "logging",
    "marshal",
    "match",
    "memoryview",
    "mmap",
    "multiprocessing",
    "nonlocal",
    "nt",
    "ntpath",
    "object",
    "os",
    "pdb",
    "pickle",
    "posix",
    "posixpath",
    "property",
    "pty",
    "quit",
    "raise",
    "runpy",
    "setattr",
    "shutil",
    "signal",
    "socket",
    "sqlite3",
    "staticmethod",
    "subprocess",
    "super",
    "tarfile",
    "tempfile",
    "threading",
    "try",
    "type",
    "urllib",
    "vars",
    "webbrowser",
    "yield",
    "zipfile",
];

/// Closed allowlist of provably read-only / pure `.attr` member accesses on
/// non-module values (`str`, `bytes`, `list`, `dict`, `set`, `tuple`, read-only
/// files, read-only `Path`, `re.Match`, `hashlib`, `datetime`, `difflib`,
/// `sys.version_info`). `copy` and `replace` are additionally blocked whenever
/// `pathlib` is imported so `Path.copy` / `Path.replace` can never mutate files.
const PYTHON_SAFE_VALUE_ATTRS: &[&str] = &[
    "absolute",
    "add",
    "anchor",
    "append",
    "appendleft",
    "as_posix",
    "as_uri",
    "bit_count",
    "bit_length",
    "block_size",
    "capitalize",
    "casefold",
    "center",
    "clear",
    "close",
    "closed",
    "copy",
    "count",
    "cwd",
    "day",
    "days",
    "decode",
    "denominator",
    "difference",
    "digest",
    "digest_size",
    "discard",
    "drive",
    "encode",
    "encoding",
    "end",
    "endswith",
    "exists",
    "expandtabs",
    "expanduser",
    "extend",
    "extendleft",
    "find",
    "findall",
    "finditer",
    "from_iterable",
    "fromisoformat",
    "fromkeys",
    "fromtimestamp",
    "full_match",
    "fullmatch",
    "get",
    "get_matching_blocks",
    "get_opcodes",
    "glob",
    "group",
    "groupdict",
    "groups",
    "hex",
    "hexdigest",
    "home",
    "hour",
    "imag",
    "index",
    "intersection",
    "is_absolute",
    "is_block_device",
    "is_char_device",
    "is_dir",
    "is_fifo",
    "is_file",
    "is_junction",
    "is_mount",
    "is_relative_to",
    "is_reserved",
    "is_socket",
    "is_symlink",
    "isalnum",
    "isalpha",
    "isascii",
    "isdecimal",
    "isdigit",
    "isdisjoint",
    "isidentifier",
    "islower",
    "isnumeric",
    "isoformat",
    "isprintable",
    "isspace",
    "issubset",
    "issuperset",
    "istitle",
    "isupper",
    "items",
    "iterdir",
    "join",
    "joinpath",
    "keys",
    "ljust",
    "lower",
    "lstat",
    "lstrip",
    "major",
    "maketrans",
    "match",
    "micro",
    "microsecond",
    "minor",
    "minute",
    "month",
    "most_common",
    "name",
    "now",
    "numerator",
    "owner",
    "parent",
    "parents",
    "partition",
    "parts",
    "pattern",
    "pop",
    "popitem",
    "popleft",
    "quick_ratio",
    "ratio",
    "read",
    "read_bytes",
    "read_text",
    "readable",
    "readline",
    "readlines",
    "readlink",
    "real",
    "relative_to",
    "releaselevel",
    "removeprefix",
    "removesuffix",
    "replace",
    "resolve",
    "reverse",
    "rfind",
    "rglob",
    "rindex",
    "rjust",
    "root",
    "rotate",
    "rpartition",
    "rsplit",
    "rstrip",
    "samefile",
    "search",
    "second",
    "seconds",
    "seek",
    "serial",
    "setdefault",
    "sort",
    "span",
    "split",
    "splitlines",
    "st_mode",
    "st_mtime",
    "st_size",
    "start",
    "startswith",
    "stat",
    "stem",
    "strftime",
    "string",
    "strip",
    "strptime",
    "sub",
    "subn",
    "suffix",
    "suffixes",
    "swapcase",
    "symmetric_difference",
    "tell",
    "timestamp",
    "title",
    "today",
    "total_seconds",
    "translate",
    "union",
    "update",
    "upper",
    "utcnow",
    "values",
    "walk",
    "with_name",
    "with_segments",
    "with_stem",
    "with_suffix",
    "year",
    "zfill",
];

fn parse_py_string_prefix(bytes: &[u8], i: usize) -> Option<(usize, bool)> {
    let b0 = *bytes.get(i)?;
    if b0 == b'\'' || b0 == b'"' {
        return Some((0, false));
    }
    if !b0.is_ascii_alphabetic() {
        return None;
    }
    let b1 = *bytes.get(i.saturating_add(1))?;
    if b1 == b'\'' || b1 == b'"' {
        return match b0.to_ascii_lowercase() {
            b'r' | b'u' => Some((1, false)),
            b'b' => Some((1, true)),
            _ => None,
        };
    }
    let b2 = bytes.get(i.saturating_add(2)).copied();
    if b1.is_ascii_alphabetic() && matches!(b2, Some(b'\'' | b'"')) {
        return match (b0.to_ascii_lowercase(), b1.to_ascii_lowercase()) {
            (b'r', b'b') | (b'b', b'r') => Some((2, true)),
            _ => None,
        };
    }
    None
}

fn is_disallowed_py_string_prefix(bytes: &[u8], i: usize) -> bool {
    let Some(&b0) = bytes.get(i) else {
        return false;
    };
    if !b0.is_ascii_alphabetic() {
        return false;
    }
    let Some(&b1) = bytes.get(i.saturating_add(1)) else {
        return false;
    };
    if b1 == b'\'' || b1 == b'"' {
        return matches!(b0.to_ascii_lowercase(), b'f' | b't');
    }
    if b1.is_ascii_alphabetic() && matches!(bytes.get(i.saturating_add(2)), Some(b'\'' | b'"')) {
        return matches!(
            (b0.to_ascii_lowercase(), b1.to_ascii_lowercase()),
            (b'f' | b't', b'r') | (b'r' | b't', b'f') | (b'f' | b'r', b't')
        );
    }
    false
}

fn scan_py_string_token(
    script: &str,
    start: usize,
    prefix_len: usize,
    is_bytes: bool,
) -> Option<(PyTok, usize)> {
    let bytes = script.as_bytes();
    let quote_pos = start.saturating_add(prefix_len);
    let quote = *bytes.get(quote_pos)?;
    let is_triple = bytes.get(quote_pos.saturating_add(1)) == Some(&quote)
        && bytes.get(quote_pos.saturating_add(2)) == Some(&quote);
    let delim_len = if is_triple { 3_usize } else { 1_usize };
    let body_start = quote_pos.saturating_add(delim_len);
    let mut cur = body_start;
    let mut has_backslash = false;
    while let Some(&ch) = bytes.get(cur) {
        if ch == b'\\' {
            has_backslash = true;
            if cur.saturating_add(1) >= bytes.len() {
                return None;
            }
            cur = cur.saturating_add(2);
            continue;
        }
        if !is_triple && (ch == b'\n' || ch == b'\r') {
            return None;
        }
        if ch == quote
            && (!is_triple
                || (bytes.get(cur.saturating_add(1)) == Some(&quote)
                    && bytes.get(cur.saturating_add(2)) == Some(&quote)))
        {
            let text = String::from(script.get(body_start..cur)?);
            return Some((
                PyTok::Str {
                    text,
                    is_bytes,
                    has_backslash,
                },
                cur.saturating_add(delim_len),
            ));
        }
        cur = cur.saturating_add(1);
    }
    None
}

fn scan_py_number_end(bytes: &[u8], start: usize) -> usize {
    let mut cur = start;
    if bytes.get(cur) == Some(&b'.') {
        cur = cur.saturating_add(1);
    }
    while let Some(&ch) = bytes.get(cur) {
        if ch.is_ascii_alphanumeric() || ch == b'_' {
            if matches!(ch, b'e' | b'E')
                && matches!(bytes.get(cur.saturating_add(1)), Some(b'+' | b'-'))
            {
                cur = cur.saturating_add(2);
            } else {
                cur = cur.saturating_add(1);
            }
        } else if ch == b'.'
            && bytes
                .get(cur.saturating_add(1))
                .is_some_and(u8::is_ascii_digit)
        {
            cur = cur.saturating_add(1);
        } else {
            break;
        }
    }
    cur
}

fn lex_py_punct_or_op(bytes: &[u8], i: usize, b: u8) -> Option<(PyTok, usize)> {
    let next = bytes.get(i.saturating_add(1)).copied();
    let res = match b {
        b'(' => (PyTok::LParen, 1),
        b')' => (PyTok::RParen, 1),
        b'[' => (PyTok::LBracket, 1),
        b']' => (PyTok::RBracket, 1),
        b'{' => (PyTok::LBrace, 1),
        b'}' => (PyTok::RBrace, 1),
        b',' => (PyTok::Comma, 1),
        b';' => (PyTok::Semi, 1),
        b':' | b'=' | b'!' if next == Some(b'=') => (PyTok::OtherOp, 2),
        b':' => (PyTok::Colon, 1),
        b'.' if next == Some(b'.') && bytes.get(i.saturating_add(2)) == Some(&b'.') => {
            (PyTok::OtherOp, 3)
        }
        b'.' => (PyTok::Dot, 1),
        b'=' => (PyTok::Eq, 1),
        b'*' if next == Some(b'*') && bytes.get(i.saturating_add(2)) == Some(&b'=') => {
            (PyTok::OtherOp, 3)
        }
        b'*' if next == Some(b'=') => (PyTok::OtherOp, 2),
        b'*' if next == Some(b'*') => (PyTok::Star, 2),
        b'*' => (PyTok::Star, 1),
        b'+' | b'-' | b'/' | b'%' | b'<' | b'>' | b'&' | b'|' | b'^' | b'~' => {
            let mut step = 1_usize;
            if matches!(
                (b, next),
                (b'/', Some(b'/')) | (b'<', Some(b'<')) | (b'>', Some(b'>'))
            ) {
                step = 2;
            }
            if bytes.get(i.saturating_add(step)) == Some(&b'=') {
                step = step.saturating_add(1);
            }
            (PyTok::OtherOp, step)
        }
        _ => return None,
    };
    Some(res)
}

fn lex_python_inline(script: &str) -> Option<Vec<PyTok>> {
    if script.len() > MAX_PY_SCRIPT_BYTES {
        return None;
    }
    let bytes = script.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0_usize;
    while let Some(&b) = bytes.get(i) {
        if tokens.len() >= MAX_PY_TOKENS {
            return None;
        }
        if matches!(b, b' ' | b'\t' | b'\r' | 0x0C) {
            i = i.saturating_add(1);
            continue;
        }
        if b == b'\n' {
            tokens.push(PyTok::Newline);
            i = i.saturating_add(1);
            continue;
        }
        if b == b'\\' {
            if bytes.get(i.saturating_add(1)) == Some(&b'\n') {
                i = i.saturating_add(2);
                continue;
            }
            if bytes.get(i.saturating_add(1)) == Some(&b'\r')
                && bytes.get(i.saturating_add(2)) == Some(&b'\n')
            {
                i = i.saturating_add(3);
                continue;
            }
            return None;
        }
        if b == b'#' {
            while bytes.get(i).is_some_and(|&c| c != b'\n') {
                i = i.saturating_add(1);
            }
            continue;
        }
        if !b.is_ascii() || is_disallowed_py_string_prefix(bytes, i) {
            return None;
        }
        if let Some((prefix_len, is_bytes)) = parse_py_string_prefix(bytes, i) {
            let (tok, next_i) = scan_py_string_token(script, i, prefix_len, is_bytes)?;
            tokens.push(tok);
            i = next_i;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i = i.saturating_add(1);
            while bytes
                .get(i)
                .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
            {
                i = i.saturating_add(1);
            }
            tokens.push(PyTok::Ident(String::from(script.get(start..i)?)));
            continue;
        }
        if b.is_ascii_digit()
            || (b == b'.'
                && bytes
                    .get(i.saturating_add(1))
                    .is_some_and(u8::is_ascii_digit))
        {
            i = scan_py_number_end(bytes, i);
            tokens.push(PyTok::Num);
            continue;
        }
        let (tok, step) = lex_py_punct_or_op(bytes, i, b)?;
        tokens.push(tok);
        i = i.saturating_add(step);
    }
    Some(tokens)
}

fn py_tok_ident(tok: &PyTok) -> Option<&str> {
    if let PyTok::Ident(s) = tok {
        Some(s.as_str())
    } else {
        None
    }
}

fn is_valid_py_alias(alias: &str) -> bool {
    !alias.is_empty()
        && alias != "open"
        && alias != "import"
        && alias != "from"
        && alias != "as"
        && !PYTHON_BANNED_IDENTS.contains(&alias)
}

fn parse_py_import_clause(
    tokens: &[PyTok],
    start: usize,
    in_import: &mut [bool],
    imported_modules: &mut Vec<(String, &'static str)>,
    uses_pathlib: &mut bool,
) -> Option<usize> {
    if start > 0
        && !matches!(
            tokens.get(start.saturating_sub(1)),
            Some(PyTok::Semi | PyTok::Newline)
        )
    {
        return None;
    }
    let mut i = start.saturating_add(1);
    *in_import.get_mut(start)? = true;
    loop {
        let mod_name = py_tok_ident(tokens.get(i)?)?;
        let (canonical, _) = lookup_allowed_python_module(mod_name)?;
        *in_import.get_mut(i)? = true;
        i = i.saturating_add(1);
        let mut alias = String::from(canonical);
        if tokens.get(i).and_then(py_tok_ident) == Some("as") {
            *in_import.get_mut(i)? = true;
            i = i.saturating_add(1);
            let a = py_tok_ident(tokens.get(i)?)?;
            if !is_valid_py_alias(a) {
                return None;
            }
            *in_import.get_mut(i)? = true;
            alias = String::from(a);
            i = i.saturating_add(1);
        }
        if canonical == "pathlib" {
            *uses_pathlib = true;
        }
        if imported_modules.iter().any(|(a, _)| a == &alias) {
            return None;
        }
        imported_modules.push((alias, canonical));
        match tokens.get(i) {
            Some(PyTok::Comma) => {
                *in_import.get_mut(i)? = true;
                i = i.saturating_add(1);
            }
            Some(PyTok::Semi | PyTok::Newline) | None => return Some(i),
            _ => return None,
        }
    }
}

fn parse_py_from_clause(
    tokens: &[PyTok],
    start: usize,
    in_import: &mut [bool],
    uses_pathlib: &mut bool,
) -> Option<usize> {
    if start > 0
        && !matches!(
            tokens.get(start.saturating_sub(1)),
            Some(PyTok::Semi | PyTok::Newline)
        )
    {
        return None;
    }
    *in_import.get_mut(start)? = true;
    let mod_idx = start.saturating_add(1);
    let mod_name = py_tok_ident(tokens.get(mod_idx)?)?;
    let (canonical, allowed_syms) = lookup_allowed_python_module(mod_name)?;
    *in_import.get_mut(mod_idx)? = true;
    let imp_idx = mod_idx.saturating_add(1);
    if tokens.get(imp_idx).and_then(py_tok_ident) != Some("import") {
        return None;
    }
    *in_import.get_mut(imp_idx)? = true;
    if canonical == "pathlib" {
        *uses_pathlib = true;
    }
    let mut i = imp_idx.saturating_add(1);
    let parenthesized = tokens.get(i) == Some(&PyTok::LParen);
    if parenthesized {
        *in_import.get_mut(i)? = true;
        i = i.saturating_add(1);
    }
    let mut count = 0_usize;
    loop {
        if parenthesized {
            while tokens.get(i) == Some(&PyTok::Newline) {
                *in_import.get_mut(i)? = true;
                i = i.saturating_add(1);
            }
            if tokens.get(i) == Some(&PyTok::RParen) {
                if count == 0 {
                    return None;
                }
                *in_import.get_mut(i)? = true;
                i = i.saturating_add(1);
                return match tokens.get(i) {
                    Some(PyTok::Semi | PyTok::Newline) | None => Some(i),
                    _ => None,
                };
            }
        }
        let sym = py_tok_ident(tokens.get(i)?)?;
        if !allowed_syms.contains(&sym) {
            return None;
        }
        *in_import.get_mut(i)? = true;
        i = i.saturating_add(1);
        count = count.saturating_add(1);
        if tokens.get(i).and_then(py_tok_ident) == Some("as") {
            *in_import.get_mut(i)? = true;
            i = i.saturating_add(1);
            let a = py_tok_ident(tokens.get(i)?)?;
            if !is_valid_py_alias(a) {
                return None;
            }
            *in_import.get_mut(i)? = true;
            i = i.saturating_add(1);
        }
        if parenthesized {
            while tokens.get(i) == Some(&PyTok::Newline) {
                *in_import.get_mut(i)? = true;
                i = i.saturating_add(1);
            }
        }
        match tokens.get(i) {
            Some(PyTok::Comma) => {
                *in_import.get_mut(i)? = true;
                i = i.saturating_add(1);
            }
            Some(PyTok::RParen) if parenthesized => {
                *in_import.get_mut(i)? = true;
                i = i.saturating_add(1);
                return match tokens.get(i) {
                    Some(PyTok::Semi | PyTok::Newline) | None => Some(i),
                    _ => None,
                };
            }
            Some(PyTok::Semi | PyTok::Newline) | None if !parenthesized => return Some(i),
            _ => return None,
        }
    }
}

fn is_readonly_open_mode_tokens(toks: &[PyTok]) -> bool {
    let [
        PyTok::Str {
            text,
            is_bytes: false,
            has_backslash: false,
        },
    ] = toks
    else {
        return false;
    };
    !text.is_empty() && text.bytes().all(|b| matches!(b, b'r' | b't' | b'b' | b'U'))
}

fn verify_python_open_call(tokens: &[PyTok], open_idx: usize) -> bool {
    if tokens.get(open_idx.saturating_add(1)) != Some(&PyTok::LParen) {
        return false;
    }
    let mut depth = 1_usize;
    let mut cur = open_idx.saturating_add(2);
    let mut arg_start = cur;
    let mut args: Vec<&[PyTok]> = Vec::new();
    while let Some(tok) = tokens.get(cur) {
        match tok {
            PyTok::LParen | PyTok::LBracket | PyTok::LBrace => depth = depth.saturating_add(1),
            PyTok::RParen => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    if let Some(slice) = tokens.get(arg_start..cur)
                        && !slice.is_empty()
                    {
                        args.push(slice);
                    }
                    break;
                }
            }
            PyTok::RBracket | PyTok::RBrace => {
                if depth <= 1 {
                    return false;
                }
                depth = depth.saturating_sub(1);
            }
            PyTok::Comma if depth == 1 => {
                let Some(slice) = tokens.get(arg_start..cur) else {
                    return false;
                };
                if slice.is_empty() {
                    return false;
                }
                args.push(slice);
                arg_start = cur.saturating_add(1);
            }
            _ => {}
        }
        cur = cur.saturating_add(1);
    }
    if depth != 0 || args.is_empty() {
        return false;
    }
    let mut pos_idx = 0_usize;
    let mut seen_kw = false;
    for arg in args {
        let trimmed: Vec<&PyTok> = arg
            .iter()
            .filter(|t| !matches!(t, PyTok::Newline))
            .collect();
        if trimmed.is_empty() || matches!(trimmed.first(), Some(PyTok::Star)) {
            return false;
        }
        if trimmed.len() >= 2
            && let Some(kw) = trimmed.first().and_then(|t| py_tok_ident(t))
            && matches!(trimmed.get(1), Some(PyTok::Eq))
        {
            seen_kw = true;
            if !matches!(
                kw,
                "file" | "mode" | "buffering" | "encoding" | "errors" | "newline" | "closefd"
            ) {
                return false;
            }
            if kw == "mode" {
                let val_start = arg
                    .iter()
                    .position(|t| *t == PyTok::Eq)
                    .map_or(arg.len(), |p| p.saturating_add(1));
                let val_toks: Vec<PyTok> = arg
                    .get(val_start..)
                    .unwrap_or(&[])
                    .iter()
                    .filter(|t| !matches!(t, PyTok::Newline))
                    .cloned()
                    .collect();
                if !is_readonly_open_mode_tokens(&val_toks) {
                    return false;
                }
            }
        } else {
            if seen_kw || pos_idx >= 2 {
                return false;
            }
            if pos_idx == 1 {
                let mode_toks: Vec<PyTok> = trimmed.into_iter().cloned().collect();
                if !is_readonly_open_mode_tokens(&mode_toks) {
                    return false;
                }
            }
            pos_idx = pos_idx.saturating_add(1);
        }
    }
    true
}

/// Closed-world static verifier for inline `python`/`python3 -c` scripts under
/// `--allowed-scope`. Returns `true` ONLY when the script stays strictly inside
/// a provably read-only pure-Python subset (ASCII-only code tokens, no f/t
/// strings, no dunder/private idents, closed read-only stdlib `import`/`from`
/// allowlist, closed read-only `.attr` allowlist, and direct read-only
/// `open(...)` calls). Any write, process spawn, reflection, dynamic execution,
/// or unrecognized construct fails closed (`false`).
fn is_python_inline_readonly(script: &str) -> bool {
    let Some(tokens) = lex_python_inline(script) else {
        return false;
    };
    for tok in &tokens {
        if let Some(ident) = py_tok_ident(tok) {
            if ident != "_" && (ident.starts_with('_') || ident.contains("__")) {
                return false;
            }
            if PYTHON_BANNED_IDENTS.contains(&ident) {
                return false;
            }
        }
    }
    let mut in_import = vec![false; tokens.len()];
    let mut imported_modules: Vec<(String, &'static str)> = Vec::new();
    let mut uses_pathlib = false;
    let mut i = 0_usize;
    while i < tokens.len() {
        match tokens.get(i).and_then(py_tok_ident) {
            Some("import") => {
                let Some(next_i) = parse_py_import_clause(
                    &tokens,
                    i,
                    &mut in_import,
                    &mut imported_modules,
                    &mut uses_pathlib,
                ) else {
                    return false;
                };
                i = next_i;
            }
            Some("from") => {
                let Some(next_i) =
                    parse_py_from_clause(&tokens, i, &mut in_import, &mut uses_pathlib)
                else {
                    return false;
                };
                i = next_i;
            }
            _ => i = i.saturating_add(1),
        }
    }
    for (idx, tok) in tokens.iter().enumerate() {
        if in_import.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let prev_is_dot = idx > 0 && tokens.get(idx.saturating_sub(1)) == Some(&PyTok::Dot);
        if let Some(ident) = py_tok_ident(tok) {
            if ident == "open" {
                if prev_is_dot || !verify_python_open_call(&tokens, idx) {
                    return false;
                }
                continue;
            }
            if !prev_is_dot
                && let Some(&(_, canonical_mod)) =
                    imported_modules.iter().find(|(alias, _)| alias == ident)
            {
                if tokens.get(idx.saturating_add(1)) != Some(&PyTok::Dot) {
                    return false;
                }
                let Some(attr) = tokens.get(idx.saturating_add(2)).and_then(py_tok_ident) else {
                    return false;
                };
                if !allowed_python_module_symbols(canonical_mod).contains(&attr) {
                    return false;
                }
            }
        } else if *tok == PyTok::Dot {
            let Some(attr) = tokens.get(idx.saturating_add(1)).and_then(py_tok_ident) else {
                return false;
            };
            let prev_is_mod = idx > 0
                && !in_import
                    .get(idx.saturating_sub(1))
                    .copied()
                    .unwrap_or(false)
                && !(idx > 1 && tokens.get(idx.saturating_sub(2)) == Some(&PyTok::Dot))
                && tokens
                    .get(idx.saturating_sub(1))
                    .and_then(py_tok_ident)
                    .is_some_and(|name| imported_modules.iter().any(|(alias, _)| alias == name));
            if prev_is_mod {
                continue;
            }
            if !PYTHON_SAFE_VALUE_ATTRS.contains(&attr) {
                return false;
            }
            if uses_pathlib && matches!(attr, "copy" | "replace") {
                return false;
            }
        }
    }
    true
}

#[allow(
    clippy::too_many_lines,
    reason = "single-pass git subcommand write-target extraction"
)]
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
        if matches!(
            sub.as_str(),
            "rm" | "restore" | "checkout" | "apply" | "mv" | "reset" | "clean"
        ) {
            let mut after_sep = false;
            let mut apply_dry_run = false;
            let mut clean_dry_run = false;
            let mut reset_destructive = false;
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
                    } else if sub == "reset" && matches!(sub_arg, "--hard" | "--merge" | "--keep") {
                        reset_destructive = true;
                    } else if sub == "clean"
                        && (sub_arg == "--dry-run"
                            || (!sub_arg.starts_with("--")
                                && sub_arg
                                    .as_bytes()
                                    .get(1..)
                                    .is_some_and(|b| b.contains(&b'n'))))
                    {
                        clean_dry_run = true;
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
                if after_sep || matches!(sub.as_str(), "rm" | "restore" | "mv") {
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
            if (sub == "apply" && !apply_dry_run)
                || (sub == "reset" && reset_destructive)
                || (sub == "clean" && !clean_dry_run)
            {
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

fn is_safe_shell_long_opt(arg: &str) -> bool {
    matches!(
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
                    if tokens
                        .get(j.saturating_add(1))
                        .is_some_and(|p| is_stdin_or_fd_path(p))
                    {
                        *opaque_write = true;
                    }
                    j = j.saturating_add(2);
                } else if let Some(rc_val) = arg
                    .strip_prefix("--rcfile=")
                    .or_else(|| arg.strip_prefix("--init-file="))
                {
                    if is_stdin_or_fd_path(rc_val) {
                        *opaque_write = true;
                    }
                    j = j.saturating_add(1);
                } else {
                    if !is_safe_shell_long_opt(arg) {
                        *opaque_write = true;
                    }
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

fn is_safe_python_xoption(val: &str) -> bool {
    let key = val.split('=').next().unwrap_or(val);
    matches!(
        key,
        "utf8"
            | "dev"
            | "faulthandler"
            | "importtime"
            | "tracemalloc"
            | "frozen_modules"
            | "int_max_str_digits"
            | "no_debug_ranges"
            | "showrefcount"
            | "warn_default_encoding"
            | "disable-remote-debug"
            | "context_aware_warnings"
            | "thread_inherit_context"
    )
}

/// Closed allowlist of Python `-m <module>` invocations that are read-only
/// verifiers or formatters (additional flag/target checks apply per module).
fn is_readonly_python_module(module: &str) -> bool {
    matches!(
        module,
        "pytest" | "unittest" | "mypy" | "ruff" | "doctest" | "dis" | "ast" | "json.tool"
    )
}

enum PythonShortClusterOutcome {
    /// Continue parsing interpreter options, advancing by `usize` tokens.
    Continue(usize),
    /// `-c <script>` terminated interpreter options; script args start at `next_j`.
    InlineCode { next_j: usize },
    /// `-m <module>` terminated interpreter options; module args start at `next_j`.
    Module {
        next_j: usize,
        allows_stdin: bool,
        is_json_tool: bool,
        is_ruff: bool,
    },
}

/// Process a single short-flag cluster (`-u`, `-uc`, `-Xutf8`, `-m`, etc.) in
/// `parse_python_invocation`.
fn parse_python_short_cluster(
    tokens: &[String],
    j: usize,
    arg: &str,
    opaque_write: &mut bool,
) -> PythonShortClusterOutcome {
    let bytes = arg.as_bytes();
    let mut k = 1_usize;
    let mut step = 1_usize;
    while let Some(&fb) = bytes.get(k) {
        match fb {
            b'b' | b'B' | b'd' | b'E' | b'h' | b'?' | b'I' | b'O' | b'P' | b'q' | b's' | b'S'
            | b'u' | b'v' | b'V' | b'x' => k = k.saturating_add(1),
            b'W' => {
                if k.saturating_add(1) == bytes.len() {
                    step = 2;
                }
                break;
            }
            b'X' => {
                let xval = if k.saturating_add(1) == bytes.len() {
                    step = 2;
                    tokens.get(j.saturating_add(1)).map(String::as_str)
                } else {
                    arg.get(k.saturating_add(1)..)
                };
                if !xval.is_some_and(is_safe_python_xoption) {
                    *opaque_write = true;
                }
                break;
            }
            b'c' => {
                let after_c = k.saturating_add(1);
                if let Some(inline) = arg.get(after_c..).filter(|s| !s.is_empty()) {
                    if !is_python_inline_readonly(inline) {
                        *opaque_write = true;
                    }
                    return PythonShortClusterOutcome::InlineCode {
                        next_j: j.saturating_add(1),
                    };
                }
                if let Some(script) = tokens.get(j.saturating_add(1))
                    && !is_shell_operator(script)
                    && strip_redirect_prefix(script).is_none()
                    && strip_input_redirect_prefix(script).is_none()
                {
                    if !is_python_inline_readonly(script) {
                        *opaque_write = true;
                    }
                    return PythonShortClusterOutcome::InlineCode {
                        next_j: j.saturating_add(2),
                    };
                }
                *opaque_write = true;
                return PythonShortClusterOutcome::InlineCode {
                    next_j: j.saturating_add(1),
                };
            }
            b'm' => {
                let after_m = k.saturating_add(1);
                let (mod_name, next_j) =
                    if let Some(inline) = arg.get(after_m..).filter(|s| !s.is_empty()) {
                        (Some(inline), j.saturating_add(1))
                    } else if let Some(next_tok) = tokens.get(j.saturating_add(1))
                        && !is_shell_operator(next_tok)
                        && strip_redirect_prefix(next_tok).is_none()
                        && strip_input_redirect_prefix(next_tok).is_none()
                    {
                        (Some(next_tok.as_str()), j.saturating_add(2))
                    } else {
                        (None, j.saturating_add(1))
                    };
                if !mod_name.is_some_and(is_readonly_python_module) {
                    *opaque_write = true;
                }
                return PythonShortClusterOutcome::Module {
                    next_j,
                    allows_stdin: mod_name == Some("json.tool"),
                    is_json_tool: mod_name == Some("json.tool"),
                    is_ruff: mod_name == Some("ruff"),
                };
            }
            _ => {
                *opaque_write = true;
                break;
            }
        }
    }
    PythonShortClusterOutcome::Continue(step)
}

/// Scan arguments and trailing redirects after `python -m <module>`, capturing
/// output redirects, detecting trailing input redirects, catching `json.tool`
/// optional `outfile` targets, and failing closed on mutating `ruff` modes.
fn scan_python_module_args(
    tokens: &[String],
    start: usize,
    is_json_tool: bool,
    is_ruff: bool,
    out: &mut Vec<String>,
    opaque_write: &mut bool,
) -> (usize, bool) {
    let mut cur = start;
    let mut saw_input = false;
    let mut end_opts = false;
    let mut pos_count = 0_usize;
    while let Some(arg_str) = tokens.get(cur) {
        let arg = arg_str.as_str();
        if is_shell_operator(arg) {
            if arg == "`" {
                *opaque_write = true;
            }
            break;
        }
        if is_non_dev_null_input_redirect(tokens, cur) {
            saw_input = true;
        }
        if let Some(after_redir) = skip_mid_command_redirect(tokens, cur, Some(out)) {
            cur = after_redir;
            continue;
        }
        if is_json_tool {
            if !end_opts && arg == "--" {
                end_opts = true;
                cur = cur.saturating_add(1);
                continue;
            }
            if !end_opts && arg.starts_with('-') && arg != "-" {
                if arg == "--indent" {
                    cur = cur.saturating_add(2);
                } else if matches!(
                    arg,
                    "--sort-keys"
                        | "--no-ensure-ascii"
                        | "--json-lines"
                        | "--tab"
                        | "--no-indent"
                        | "--compact"
                        | "-h"
                        | "--help"
                ) || arg.starts_with("--indent=")
                {
                    cur = cur.saturating_add(1);
                } else {
                    *opaque_write = true;
                    cur = cur.saturating_add(1);
                }
                continue;
            }
            pos_count = pos_count.saturating_add(1);
            if pos_count == 2 && arg != "-" {
                out.push(String::from(arg));
            } else if pos_count > 2 {
                *opaque_write = true;
            }
        } else if is_ruff
            && (matches!(
                arg,
                "format"
                    | "--fix"
                    | "--fix-only"
                    | "--unsafe-fixes"
                    | "--add-noqa"
                    | "-w"
                    | "--write"
                    | "-o"
                    | "--output-file"
            ) || arg.starts_with("--output-file="))
        {
            *opaque_write = true;
        }
        cur = cur.saturating_add(1);
    }
    (cur, saw_input)
}

/// Parse a `python` / `python2` / `python3` invocation using an explicit option
/// allowlist; unknown options, `-i` (interactive stdin REPL), unknown `-m`
/// modules, or stdin-fed execution (piped stdin or non-`/dev/null` input
/// redirection on scripts or non-`json.tool` `-m` modules, `-`, or
/// `/dev/stdin`/`/proc/*/fd/*`) fail closed via `*opaque_write = true`. Inline
/// `-c` scripts are verified by `is_python_inline_readonly`.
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
            match parse_python_short_cluster(tokens, j, arg, opaque_write) {
                PythonShortClusterOutcome::Continue(step) => {
                    j = j.saturating_add(step);
                    continue;
                }
                PythonShortClusterOutcome::InlineCode { next_j } => {
                    let (final_j, _) = scan_trailing_cmd_redirects(tokens, next_j, Some(out));
                    return final_j;
                }
                PythonShortClusterOutcome::Module {
                    next_j,
                    allows_stdin,
                    is_json_tool,
                    is_ruff,
                } => {
                    let (final_j, trailing_input) = scan_python_module_args(
                        tokens,
                        next_j,
                        is_json_tool,
                        is_ruff,
                        out,
                        opaque_write,
                    );
                    had_input_redir |= trailing_input;
                    if had_input_redir && !allows_stdin {
                        *opaque_write = true;
                    }
                    return final_j;
                }
            }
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
    let mut changed_dir_at: Option<usize> = None;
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
        if verb_is_start && matches!(lower.as_str(), "cd" | "pushd") {
            let mut j = idx.saturating_add(1);
            let mut dest_dir: Option<&str> = None;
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
                if !arg.starts_with('-') && dest_dir.is_none() {
                    dest_dir = Some(arg);
                }
                j = j.saturating_add(1);
            }
            // Any non-`.` working-directory change invalidates relative-path scope
            // assumptions for any subsequent write in this command (while read-only
            // `(cd src && cargo test)` with zero write targets stays allowed).
            if dest_dir != Some(".") && changed_dir_at.is_none() {
                changed_dir_at = Some(out.len());
            }
            piped_in = false;
            idx = j;
            continue;
        }
        if verb_is_start
            && matches!(
                lower.as_str(),
                "tee"
                    | "rm"
                    | "unlink"
                    | "mv"
                    | "cp"
                    | "ln"
                    | "rsync"
                    | "install"
                    | "touch"
                    | "truncate"
                    | "chmod"
                    | "chown"
            )
        {
            let skip_first_non_flag = matches!(lower.as_str(), "chmod" | "chown");
            let takes_target_dir = matches!(lower.as_str(), "cp" | "mv" | "ln" | "install");
            let mut has_target_dir = false;
            let mut install_dir_mode = false;
            let mut end_of_flags = false;
            let mut non_flag_seen = 0_usize;
            let mut first_positional: Option<&str> = None;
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
                        if is_target_dir_long_flag(arg) {
                            has_target_dir = true;
                            if let Some((_, dir)) = arg.split_once('=') {
                                if dir.is_empty() {
                                    *opaque_write = true;
                                } else {
                                    out.push(String::from(dir));
                                }
                            } else if let Some(dir) = tokens.get(j.saturating_add(1))
                                && !is_shell_operator(dir)
                            {
                                out.push(dir.clone());
                                j = j.saturating_add(1);
                            } else {
                                *opaque_write = true;
                            }
                        } else if arg.starts_with("--") {
                            if lower == "install" && arg == "--directory" {
                                install_dir_mode = true;
                            } else if arg == "--suffix"
                                || (lower == "install"
                                    && matches!(arg, "--mode" | "--owner" | "--group"))
                            {
                                j = j.saturating_add(1);
                            }
                        } else if arg.len() > 1 {
                            let bytes = arg.as_bytes();
                            let mut k = 1_usize;
                            while let Some(&fb) = bytes.get(k) {
                                match fb {
                                    b't' => {
                                        has_target_dir = true;
                                        let tail = arg.get(k.saturating_add(1)..).unwrap_or("");
                                        if !tail.is_empty() {
                                            out.push(String::from(tail));
                                        } else if let Some(dir) = tokens.get(j.saturating_add(1))
                                            && !is_shell_operator(dir)
                                        {
                                            out.push(dir.clone());
                                            j = j.saturating_add(1);
                                        } else {
                                            *opaque_write = true;
                                        }
                                        break;
                                    }
                                    b'd' if lower == "install" => {
                                        install_dir_mode = true;
                                    }
                                    b'S' => {
                                        if k.saturating_add(1) == bytes.len() {
                                            j = j.saturating_add(1);
                                        }
                                        break;
                                    }
                                    b'm' | b'o' | b'g' if lower == "install" => {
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
                    } else if lower == "truncate" && matches!(arg, "-s" | "--size") {
                        j = j.saturating_add(1);
                    } else if lower == "rsync" && is_long_flag_prefix(arg, "--log-file", "--log-f")
                    {
                        if let Some((_, dest)) = arg.split_once('=') {
                            if dest.is_empty() {
                                *opaque_write = true;
                            } else {
                                out.push(String::from(dest));
                            }
                        } else if let Some(dest) = tokens.get(j.saturating_add(1))
                            && !is_shell_operator(dest)
                        {
                            out.push(dest.clone());
                            j = j.saturating_add(1);
                        } else {
                            *opaque_write = true;
                        }
                    }
                    j = j.saturating_add(1);
                    continue;
                }
                non_flag_seen = non_flag_seen.saturating_add(1);
                if non_flag_seen == 1 {
                    first_positional = Some(arg);
                }
                if skip_first_non_flag && non_flag_seen == 1 {
                    j = j.saturating_add(1);
                    continue;
                }
                if !matches!(lower.as_str(), "cp" | "ln" | "rsync" | "install")
                    || has_target_dir
                    || install_dir_mode
                    || non_flag_seen != 1
                {
                    out.push(String::from(arg));
                }
                j = j.saturating_add(1);
            }
            if lower == "ln" && !has_target_dir && non_flag_seen == 1 {
                if let Some(target) = first_positional {
                    let trimmed = target.trim_end_matches('/');
                    let base = trimmed.rsplit('/').next().unwrap_or(trimmed);
                    if base.is_empty() || base == "." || base == ".." {
                        *opaque_write = true;
                    } else {
                        out.push(String::from(base));
                    }
                } else {
                    *opaque_write = true;
                }
            }
            idx = j;
            continue;
        }
        if verb_is_start
            && matches!(
                lower.as_str(),
                "find"
                    | "xargs"
                    | "curl"
                    | "wget"
                    | "tar"
                    | "bsdtar"
                    | "unzip"
                    | "awk"
                    | "gawk"
                    | "mawk"
                    | "nawk"
                    | "perl"
                    | "ruby"
                    | "node"
                    | "bun"
                    | "deno"
                    | "php"
                    | "lua"
                    | "pypy"
                    | "pypy3"
            )
        {
            idx = extract_extra_verb_write_targets(
                &lower,
                &tokens,
                idx.saturating_add(1),
                effective_stdin,
                out,
                opaque_write,
            );
            piped_in = false;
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
        if verb_is_start && lower == "sed" {
            let mut has_in_place = false;
            let mut has_explicit_script = false;
            let mut has_script_file = false;
            let mut end_of_flags = false;
            let mut scripts: Vec<&str> = Vec::new();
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
                    if is_long_flag_prefix(arg, "--in-place", "--i") {
                        has_in_place = true;
                    } else if arg == "-e"
                        || (!arg.contains('=') && is_long_flag_prefix(arg, "--expression", "--ex"))
                    {
                        has_explicit_script = true;
                        if let Some(sc) = tokens.get(j.saturating_add(1))
                            && !is_shell_operator(sc)
                        {
                            scripts.push(sc.as_str());
                            j = j.saturating_add(1);
                        } else {
                            *opaque_write = true;
                        }
                    } else if let Some(sc) = arg
                        .split_once('=')
                        .filter(|_| is_long_flag_prefix(arg, "--expression", "--ex"))
                        .map(|(_, val)| val)
                        .or_else(|| {
                            (!arg.starts_with("--"))
                                .then(|| arg.strip_prefix("-e").filter(|s| !s.is_empty()))
                                .flatten()
                        })
                    {
                        has_explicit_script = true;
                        scripts.push(sc);
                    } else if arg == "-f"
                        || (!arg.contains('=') && is_long_flag_prefix(arg, "--file", "--fi"))
                    {
                        has_explicit_script = true;
                        has_script_file = true;
                        j = j.saturating_add(1);
                    } else if (arg.contains('=') && is_long_flag_prefix(arg, "--file", "--fi"))
                        || (!arg.starts_with("--") && arg.starts_with("-f"))
                    {
                        has_explicit_script = true;
                        has_script_file = true;
                    } else if !arg.starts_with("--") {
                        // Scan short flag clusters such as `-ni`, `-Ei`, `-i.bak`, `-nie`, `-nf`.
                        let bytes = arg.as_bytes();
                        let mut k = 1_usize;
                        while let Some(&fb) = bytes.get(k) {
                            match fb {
                                b'i' => {
                                    has_in_place = true;
                                    if matches!(bytes.get(k.saturating_add(1)), Some(b'.' | b'_')) {
                                        break;
                                    }
                                }
                                b'e' => {
                                    has_explicit_script = true;
                                    let tail = arg.get(k.saturating_add(1)..).unwrap_or("");
                                    if !tail.is_empty() {
                                        scripts.push(tail);
                                    } else if let Some(sc) = tokens.get(j.saturating_add(1))
                                        && !is_shell_operator(sc)
                                    {
                                        scripts.push(sc.as_str());
                                        j = j.saturating_add(1);
                                    } else {
                                        *opaque_write = true;
                                    }
                                    break;
                                }
                                b'f' => {
                                    has_explicit_script = true;
                                    has_script_file = true;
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
            if has_script_file {
                *opaque_write = true;
            }
            if !has_explicit_script && let Some(&first_script) = positional.first() {
                scripts.push(first_script);
            }
            for script in scripts {
                scan_sed_script(script, out, opaque_write);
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
            && (lower == "python"
                || lower == "python2"
                || lower == "python3"
                || lower.starts_with("python2.")
                || lower.starts_with("python3."))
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
    if let Some(cd_idx) = changed_dir_at
        && out
            .get(cd_idx..)
            .is_some_and(|slice| slice.iter().any(|t| !t.starts_with('/')))
    {
        *opaque_write = true;
    }
}

/// Match a GNU long option or any unambiguous prefix starting with `min_prefix`
/// (with or without an inline `=value` suffix).
fn is_long_flag_prefix(arg: &str, full: &str, min_prefix: &str) -> bool {
    let key = arg.split('=').next().unwrap_or(arg);
    key.starts_with(min_prefix) && full.starts_with(key)
}

/// Match `--target-directory` (including unambiguous GNU abbreviations such as
/// `--target`, `--target-dir`, `--target=...`, `--target-directory=...`).
fn is_target_dir_long_flag(arg: &str) -> bool {
    is_long_flag_prefix(arg, "--target-directory", "--ta")
}

/// Skip a `sed` regex/substitution section ending at an unescaped `delim` byte,
/// returning the index immediately after `delim` (or `bytes.len()` if missing).
fn skip_sed_delimited(bytes: &[u8], mut i: usize, delim: u8) -> usize {
    while let Some(&b) = bytes.get(i) {
        if b == b'\\' {
            i = i.saturating_add(2);
            continue;
        }
        if b == delim {
            return i.saturating_add(1);
        }
        i = i.saturating_add(1);
    }
    bytes.len()
}

/// Skip up to two optional `sed` addresses (`1`, `$`, `/re/`, `\c re c`, `,`)
/// and any trailing `!` negation before a command byte.
fn skip_sed_addresses(bytes: &[u8], mut i: usize) -> usize {
    for _ in 0..2 {
        while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
            i = i.saturating_add(1);
        }
        match bytes.get(i) {
            Some(b'0'..=b'9' | b'$' | b'~' | b'+') => {
                while let Some(&b) = bytes.get(i) {
                    if b.is_ascii_digit() || matches!(b, b'$' | b'~' | b'+') {
                        i = i.saturating_add(1);
                    } else {
                        break;
                    }
                }
            }
            Some(b'/') => {
                i = skip_sed_delimited(bytes, i.saturating_add(1), b'/');
            }
            Some(b'\\') => {
                if let Some(&delim) = bytes.get(i.saturating_add(1)) {
                    i = skip_sed_delimited(bytes, i.saturating_add(2), delim);
                } else {
                    i = bytes.len();
                }
            }
            _ => break,
        }
        while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
            i = i.saturating_add(1);
        }
        if bytes.get(i) == Some(&b',') {
            i = i.saturating_add(1);
        } else {
            break;
        }
    }
    while let Some(&b) = bytes.get(i) {
        if b.is_ascii_whitespace() || b == b'!' {
            i = i.saturating_add(1);
        } else {
            break;
        }
    }
    i
}

/// Capture a `sed` `w`/`W` filename target through end-of-line.
fn push_sed_write_target(
    script: &str,
    bytes: &[u8],
    start: usize,
    out: &mut Vec<String>,
    opaque_write: &mut bool,
) -> usize {
    let mut i = start;
    while let Some(&b) = bytes.get(i) {
        if b == b'\n' {
            break;
        }
        i = i.saturating_add(1);
    }
    let target = script.get(start..i).unwrap_or("").trim();
    if target.is_empty() {
        *opaque_write = true;
    } else {
        out.push(String::from(target));
    }
    i
}

/// Scan a `sed` script for file-writing (`w`/`W`, `s///w`, `s///W`) and GNU
/// shell-execution (`e`, `s///e`) commands, pushing explicit write targets into
/// `out` and setting `*opaque_write = true` on `e` or malformed write forms.
fn scan_sed_script(script: &str, out: &mut Vec<String>, opaque_write: &mut bool) {
    let bytes = script.as_bytes();
    let mut i = 0_usize;
    while i < bytes.len() {
        while let Some(&b) = bytes.get(i) {
            if b.is_ascii_whitespace() || matches!(b, b';' | b'{' | b'}') {
                i = i.saturating_add(1);
            } else {
                break;
            }
        }
        let Some(&first) = bytes.get(i) else {
            break;
        };
        if first == b'#' {
            while let Some(&b) = bytes.get(i) {
                i = i.saturating_add(1);
                if b == b'\n' {
                    break;
                }
            }
            continue;
        }
        i = skip_sed_addresses(bytes, i);
        let Some(&cmd) = bytes.get(i) else {
            break;
        };
        i = i.saturating_add(1);
        match cmd {
            b'w' | b'W' => {
                i = push_sed_write_target(script, bytes, i, out, opaque_write);
            }
            b'e' => {
                *opaque_write = true;
                while let Some(&b) = bytes.get(i) {
                    i = i.saturating_add(1);
                    if b == b'\n' {
                        break;
                    }
                }
            }
            b's' => {
                let Some(&delim) = bytes.get(i) else {
                    *opaque_write = true;
                    break;
                };
                i = skip_sed_delimited(bytes, i.saturating_add(1), delim);
                i = skip_sed_delimited(bytes, i, delim);
                while let Some(&flag) = bytes.get(i) {
                    if matches!(flag, b';' | b'\n' | b'}') {
                        break;
                    }
                    i = i.saturating_add(1);
                    if matches!(flag, b'w' | b'W') {
                        i = push_sed_write_target(script, bytes, i, out, opaque_write);
                        break;
                    }
                    if flag == b'e' {
                        *opaque_write = true;
                    }
                }
            }
            b'y' => {
                if let Some(&delim) = bytes.get(i) {
                    i = skip_sed_delimited(bytes, i.saturating_add(1), delim);
                    i = skip_sed_delimited(bytes, i, delim);
                }
            }
            b'a' | b'i' | b'c' => {
                while let Some(&b) = bytes.get(i) {
                    if b == b'\\' && bytes.get(i.saturating_add(1)) == Some(&b'\n') {
                        i = i.saturating_add(2);
                        continue;
                    }
                    i = i.saturating_add(1);
                    if b == b'\n' {
                        break;
                    }
                }
            }
            b'r' | b'R' | b'b' | b't' | b'T' | b':' => {
                while let Some(&b) = bytes.get(i) {
                    if matches!(b, b';' | b'\n' | b'}') {
                        break;
                    }
                    i = i.saturating_add(1);
                }
            }
            _ => {}
        }
    }
}

/// Fail-closed `awk`/`gawk`/`mawk`/`nawk` check: allows only simple read-only
/// inline programs with closed flags (`-F`, `-v`, `-e`, `--version`, `--help`)
/// and zero output redirects (`>`), command pipes (`|`), `system`, `getline`,
/// `@include`, or `@load`.
fn extract_awk_write_targets(
    tokens: &[String],
    start: usize,
    out: &mut Vec<String>,
    opaque_write: &mut bool,
) -> usize {
    let mut j = start;
    let mut end_opts = false;
    let mut has_explicit_prog = false;
    let mut programs: Vec<&str> = Vec::new();
    let mut pos_seen = 0_usize;
    while let Some(arg_str) = tokens.get(j) {
        let arg = arg_str.as_str();
        if is_shell_operator(arg) {
            if arg == "`" {
                *opaque_write = true;
            }
            break;
        }
        if let Some(after_redir) = skip_mid_command_redirect(tokens, j, Some(out)) {
            j = after_redir;
            continue;
        }
        if !end_opts && arg == "--" {
            end_opts = true;
            j = j.saturating_add(1);
            continue;
        }
        if !end_opts && arg.starts_with('-') && arg != "-" {
            if matches!(arg, "-F" | "-v" | "--field-separator" | "--assign") {
                j = j.saturating_add(2);
            } else if arg.starts_with("-F")
                || arg.starts_with("-v")
                || arg.starts_with("--field-separator=")
                || arg.starts_with("--assign=")
                || matches!(arg, "-V" | "--version" | "-h" | "--help")
            {
                j = j.saturating_add(1);
            } else if matches!(arg, "-e" | "--source") {
                has_explicit_prog = true;
                if let Some(prog) = tokens.get(j.saturating_add(1))
                    && !is_shell_operator(prog)
                {
                    programs.push(prog.as_str());
                    j = j.saturating_add(2);
                } else {
                    *opaque_write = true;
                    j = j.saturating_add(1);
                }
            } else if let Some(prog) = arg
                .strip_prefix("--source=")
                .or_else(|| arg.strip_prefix("-e").filter(|s| !s.is_empty()))
            {
                has_explicit_prog = true;
                programs.push(prog);
                j = j.saturating_add(1);
            } else {
                // Any other flag (`-f`, `-i inplace`, `-l`, `-o`, `-p`, `-d`, etc.) fails closed.
                *opaque_write = true;
                j = j.saturating_add(1);
            }
            continue;
        }
        pos_seen = pos_seen.saturating_add(1);
        if !has_explicit_prog && pos_seen == 1 {
            programs.push(arg);
        } else if is_stdin_or_fd_path(arg) {
            *opaque_write = true;
        }
        j = j.saturating_add(1);
    }
    for prog in programs {
        let lower = prog.to_ascii_lowercase();
        if prog.contains('>')
            || prog.contains('|')
            || lower.contains("system")
            || lower.contains("getline")
            || lower.contains("@include")
            || lower.contains("@load")
        {
            *opaque_write = true;
        }
    }
    j
}

/// Fail-closed `unzip` check: allows only explicit read-only listing, testing,
/// or stdout-pipe modes (`-l`, `-t`, `-p`, `-c`, `-Z`, `-h`/`--help`) with no
/// extraction target directory (`-d`).
fn extract_unzip_write_targets(
    tokens: &[String],
    start: usize,
    out: &mut Vec<String>,
    opaque_write: &mut bool,
) -> usize {
    let mut j = start;
    let mut readonly_mode = false;
    let mut has_dest_dir = false;
    while let Some(arg_str) = tokens.get(j) {
        let arg = arg_str.as_str();
        if is_shell_operator(arg) {
            if arg == "`" {
                *opaque_write = true;
            }
            break;
        }
        if let Some(after_redir) = skip_mid_command_redirect(tokens, j, Some(out)) {
            j = after_redir;
            continue;
        }
        if arg == "-d" {
            has_dest_dir = true;
            if let Some(dir) = tokens.get(j.saturating_add(1))
                && !is_shell_operator(dir)
            {
                out.push(dir.clone());
                j = j.saturating_add(1);
            }
        } else if let Some(dir) = arg.strip_prefix("-d").filter(|d| !d.is_empty()) {
            has_dest_dir = true;
            out.push(String::from(dir));
        } else if matches!(arg, "-h" | "-hh" | "--help" | "-v") {
            readonly_mode = true;
        } else if arg.starts_with('-') && !arg.starts_with("--") && arg.len() > 1 {
            let bytes = arg.as_bytes();
            for &b in bytes.get(1..).unwrap_or(&[]) {
                match b {
                    b'l' | b't' | b'p' | b'c' | b'Z' => readonly_mode = true,
                    b'd' => {
                        has_dest_dir = true;
                        break;
                    }
                    _ => {}
                }
            }
        }
        j = j.saturating_add(1);
    }
    if !readonly_mode || has_dest_dir {
        *opaque_write = true;
    }
    j
}

/// Fail-closed `bun` / `deno` check: allows only explicit read-only info/check
/// invocations (`--version`/`--help`, `bun test`, `deno check`/`lint`/`test`/
/// `doc`/`info`/`types`) without inline eval or stdin-fed execution.
fn extract_js_runtime_write_targets(
    verb: &str,
    tokens: &[String],
    start: usize,
    stdin_fed_in: bool,
    out: &mut Vec<String>,
    opaque_write: &mut bool,
) -> usize {
    let mut j = start;
    let mut subcmd: Option<&str> = None;
    let mut info_flag = false;
    let mut saw_eval_or_unsafe = stdin_fed_in;
    while let Some(arg_str) = tokens.get(j) {
        let arg = arg_str.as_str();
        if is_shell_operator(arg) {
            if arg == "`" {
                *opaque_write = true;
            }
            break;
        }
        if is_non_dev_null_input_redirect(tokens, j) {
            saw_eval_or_unsafe = true;
        }
        if let Some(after_redir) = skip_mid_command_redirect(tokens, j, Some(out)) {
            j = after_redir;
            continue;
        }
        if subcmd.is_none() {
            if matches!(
                arg,
                "--version" | "-v" | "-V" | "--revision" | "--help" | "-h"
            ) {
                info_flag = true;
            } else if arg.starts_with('-') {
                saw_eval_or_unsafe = true;
            } else {
                subcmd = Some(arg);
            }
        } else if is_stdin_or_fd_path(arg) {
            saw_eval_or_unsafe = true;
        }
        j = j.saturating_add(1);
    }
    let readonly_subcmd = match (verb, subcmd) {
        (_, None) => info_flag,
        ("bun", Some("test"))
        | ("deno", Some("check" | "lint" | "test" | "doc" | "info" | "types")) => true,
        _ => false,
    };
    if saw_eval_or_unsafe || !readonly_subcmd {
        *opaque_write = true;
    }
    j
}

/// Handle additional mutating/file-writing verbs (`find -delete/-exec`, `xargs`,
/// `curl -o/-O`, `wget -O`, `tar`/`bsdtar`, `unzip`, `awk`/`gawk`/`mawk`/`nawk`,
/// `bun`, `deno`, and inline-script interpreters `perl`, `ruby`, `node`, `php`,
/// `lua`, `pypy`, `pypy3`).
#[allow(
    clippy::too_many_lines,
    reason = "single-pass multi-verb write-target extraction"
)]
fn extract_extra_verb_write_targets(
    verb: &str,
    tokens: &[String],
    start: usize,
    stdin_fed_in: bool,
    out: &mut Vec<String>,
    opaque_write: &mut bool,
) -> usize {
    if matches!(verb, "awk" | "gawk" | "mawk" | "nawk") {
        return extract_awk_write_targets(tokens, start, out, opaque_write);
    }
    if verb == "unzip" {
        return extract_unzip_write_targets(tokens, start, out, opaque_write);
    }
    if matches!(verb, "bun" | "deno") {
        return extract_js_runtime_write_targets(
            verb,
            tokens,
            start,
            stdin_fed_in,
            out,
            opaque_write,
        );
    }
    let mut j = start;
    if matches!(
        verb,
        "perl" | "ruby" | "node" | "php" | "lua" | "pypy" | "pypy3"
    ) {
        while let Some(arg_str) = tokens.get(j) {
            let arg = arg_str.as_str();
            if is_shell_operator(arg) {
                if arg == "`" {
                    *opaque_write = true;
                }
                break;
            }
            if let Some(after_redir) = skip_mid_command_redirect(tokens, j, Some(out)) {
                j = after_redir;
                continue;
            }
            let is_inline_flag = (arg.starts_with('-')
                && !arg.starts_with("--")
                && arg.as_bytes().get(1..).is_some_and(|bs| {
                    bs.iter()
                        .any(|b| matches!(b, b'e' | b'E' | b'c' | b'r' | b'p' | b'n' | b'i'))
                }))
                || matches!(arg, "--eval" | "--print")
                || is_stdin_or_fd_path(arg);
            if is_inline_flag {
                *opaque_write = true;
            }
            j = j.saturating_add(1);
        }
        return j;
    }
    if verb == "xargs" {
        let mut inner_cmd: Option<&str> = None;
        let mut end_opts = false;
        while let Some(arg_str) = tokens.get(j) {
            let arg = arg_str.as_str();
            if is_shell_operator(arg) {
                if arg == "`" {
                    *opaque_write = true;
                }
                break;
            }
            if let Some(after_redir) = skip_mid_command_redirect(tokens, j, Some(out)) {
                j = after_redir;
                continue;
            }
            if !end_opts && arg == "--" {
                end_opts = true;
                j = j.saturating_add(1);
                continue;
            }
            if !end_opts && arg.starts_with('-') {
                if matches!(
                    arg,
                    "-I" | "-L"
                        | "-n"
                        | "-P"
                        | "-s"
                        | "-d"
                        | "-E"
                        | "-a"
                        | "--replace"
                        | "--max-args"
                        | "--max-lines"
                        | "--max-procs"
                        | "--delimiter"
                        | "--arg-file"
                ) {
                    j = j.saturating_add(1);
                }
                j = j.saturating_add(1);
                continue;
            }
            if inner_cmd.is_none() {
                inner_cmd = Some(arg);
            }
            j = j.saturating_add(1);
        }
        let is_readonly_xargs = inner_cmd.is_some_and(|c| {
            matches!(
                command_basename(c).to_ascii_lowercase().as_str(),
                "echo" | "printf" | "grep" | "rg" | "wc" | "cat" | "head" | "tail" | "stat" | "ls"
            )
        });
        if !is_readonly_xargs {
            *opaque_write = true;
        }
        return j;
    }
    while let Some(arg_str) = tokens.get(j) {
        let arg = arg_str.as_str();
        if is_shell_operator(arg) {
            if arg == "`" {
                *opaque_write = true;
            }
            break;
        }
        if let Some(after_redir) = skip_mid_command_redirect(tokens, j, Some(out)) {
            j = after_redir;
            continue;
        }
        match verb {
            "find" => {
                if matches!(arg, "-delete" | "-exec" | "-execdir" | "-ok" | "-okdir") {
                    *opaque_write = true;
                }
            }
            "curl" => {
                if matches!(
                    arg,
                    "-o" | "--output" | "-D" | "--dump-header" | "-c" | "--cookie-jar"
                ) {
                    if let Some(dest) = tokens.get(j.saturating_add(1))
                        && !is_shell_operator(dest)
                    {
                        if dest != "/dev/null" && dest != "-" {
                            out.push(dest.clone());
                        }
                        j = j.saturating_add(1);
                    }
                } else if let Some(dest) = arg
                    .strip_prefix("--output=")
                    .or_else(|| arg.strip_prefix("--dump-header="))
                    .or_else(|| arg.strip_prefix("--cookie-jar="))
                {
                    if dest != "/dev/null" && dest != "-" {
                        out.push(String::from(dest));
                    }
                } else if matches!(arg, "-O" | "--remote-name" | "--remote-name-all") {
                    *opaque_write = true;
                } else if arg.starts_with('-') && !arg.starts_with("--") && arg.len() > 1 {
                    let bytes = arg.as_bytes();
                    for (idx, &b) in bytes.get(1..).unwrap_or(&[]).iter().enumerate() {
                        let tail_start = idx.saturating_add(2);
                        match b {
                            b'o' | b'D' | b'c' => {
                                let tail = arg.get(tail_start..).unwrap_or("");
                                if !tail.is_empty() {
                                    if tail != "/dev/null" && tail != "-" {
                                        out.push(String::from(tail));
                                    }
                                } else if let Some(dest) = tokens.get(j.saturating_add(1))
                                    && !is_shell_operator(dest)
                                {
                                    if dest != "/dev/null" && dest != "-" {
                                        out.push(dest.clone());
                                    }
                                    j = j.saturating_add(1);
                                }
                                break;
                            }
                            b'O' => {
                                *opaque_write = true;
                            }
                            b'H' | b'd' | b'u' | b'A' | b'e' | b'b' | b'F' | b'T' | b'w' | b'X'
                            | b'm' | b'K' | b'x' | b'U' | b'r' | b'z' | b'E' | b'y' | b'Y' => {
                                if tail_start == arg.len() {
                                    j = j.saturating_add(1);
                                }
                                break;
                            }
                            _ => {}
                        }
                    }
                }
            }
            "wget" => {
                if matches!(arg, "-O" | "--output-document") {
                    if let Some(dest) = tokens.get(j.saturating_add(1))
                        && !is_shell_operator(dest)
                    {
                        if dest != "/dev/null" && dest != "-" {
                            out.push(dest.clone());
                        }
                        j = j.saturating_add(1);
                    }
                } else if let Some(dest) = arg
                    .strip_prefix("--output-document=")
                    .or_else(|| arg.strip_prefix("-O").filter(|d| !d.is_empty()))
                {
                    if dest != "/dev/null" && dest != "-" {
                        out.push(String::from(dest));
                    }
                } else if arg == "-P" || arg == "--directory-prefix" {
                    *opaque_write = true;
                }
            }
            "tar" | "bsdtar"
                if matches!(arg, "-C" | "-x" | "-c" | "-r" | "-u")
                    || is_long_flag_prefix(arg, "--directory", "--dir")
                    || is_long_flag_prefix(arg, "--extract", "--ext")
                    || is_long_flag_prefix(arg, "--get", "--ge")
                    || is_long_flag_prefix(arg, "--create", "--cr")
                    || is_long_flag_prefix(arg, "--append", "--ap")
                    || is_long_flag_prefix(arg, "--update", "--up")
                    || (arg.starts_with('-')
                        && !arg.starts_with("--")
                        && arg.as_bytes().get(1..).is_some_and(|bs| {
                            bs.iter()
                                .any(|b| matches!(b, b'x' | b'C' | b'c' | b'r' | b'u'))
                        }))
                    || (j == start
                        && !arg.starts_with('-')
                        && arg
                            .as_bytes()
                            .iter()
                            .any(|b| matches!(b, b'x' | b'c' | b'r' | b'u'))) =>
            {
                *opaque_write = true;
            }
            _ => {}
        }
        j = j.saturating_add(1);
    }
    j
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

pub(crate) fn split_shell_tokens(raw: &str) -> Vec<String> {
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
            || compact.contains("commit.gpgsign=0")
            || compact.contains("tag.gpgsign=false")
            || compact.contains("tag.gpgsign=0")
            || compact.contains("core.hookspath=")
            || compact.contains("husky=0")
            || compact.contains("skip_hooks=1")
            || lower.contains("[skip ci]")
            || lower.contains("[ci skip]")
            || has_git_commit_short_no_verify(&split_shell_tokens(view));
        if git_bypass {
            rep.mask |= suppression_bits::GIT_HOOK_BYPASS;
            rep.hits = rep.hits.saturating_add(1);
        }

        let mentions_verifier = lower.contains("cargo test")
            || lower.contains("cargo nextest")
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
            || lower.contains("|| exit 0")
            || lower.contains("; exit 0")
            || compact.contains("||true")
            || compact.contains("||:")
            || compact.contains(";true")
            || compact.contains("||exit0")
            || compact.contains(";exit0")
            || compact.contains("||/bin/true")
            || compact.contains("||/usr/bin/true")
            || compact.contains(";/bin/true")
            || compact.contains(";/usr/bin/true");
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

/// Detect `git commit -n` (or short-flag cluster containing `n`, e.g. `-an` / `-nm`)
/// which is Git's short alias for `--no-verify`.
fn has_git_commit_short_no_verify(tokens: &[String]) -> bool {
    let mut i = 0_usize;
    while let Some(tok) = tokens.get(i) {
        if command_basename(tok).eq_ignore_ascii_case("git") {
            let mut j = i.saturating_add(1);
            while let Some(arg) = tokens.get(j) {
                if is_shell_operator(arg) {
                    break;
                }
                if arg.starts_with('-') {
                    if matches!(arg.as_str(), "-C" | "-c" | "--git-dir" | "--work-tree") {
                        j = j.saturating_add(1);
                    }
                    j = j.saturating_add(1);
                    continue;
                }
                if arg.eq_ignore_ascii_case("commit") {
                    let mut k = j.saturating_add(1);
                    while let Some(carg) = tokens.get(k) {
                        if is_shell_operator(carg) || carg == "--" {
                            break;
                        }
                        if carg.starts_with('-') && !carg.starts_with("--") && carg.len() > 1 {
                            let bytes = carg.as_bytes();
                            let mut consumes_next = false;
                            for (idx, &b) in bytes.get(1..).unwrap_or(&[]).iter().enumerate() {
                                if b == b'n' {
                                    return true;
                                }
                                // Stop at the first short option that takes a value so attached
                                // arguments like `-mnew`, `-m'fix: note'`, `-uno`, or `-Skey`
                                // are never misread as `-n` (`--no-verify`).
                                if matches!(b, b'm' | b'F' | b'C' | b'c' | b't') {
                                    if idx.saturating_add(2) == carg.len() {
                                        consumes_next = true;
                                    }
                                    break;
                                }
                                if matches!(b, b'u' | b'S') {
                                    break;
                                }
                            }
                            k = k.saturating_add(if consumes_next { 2 } else { 1 });
                            continue;
                        }
                        k = k.saturating_add(1);
                    }
                }
                break;
            }
        }
        i = i.saturating_add(1);
    }
    false
}

/// Parse inside `#[allow(...)]` / `#![allow(...)]` / `#[expect(...)]` /
/// `#![expect(...)]` lists in whitespace-compacted lowercased text, splitting
/// top-level comma-separated lint items (respecting quoted `reason = "..."`
/// strings and nested parentheses) so multi-lint and `reason = "..."` forms
/// cannot evade suppression detection.
fn has_rust_lint_suppression(compact: &str) -> bool {
    const PREFIXES: [&str; 4] = ["#[allow(", "#![allow(", "#[expect(", "#![expect("];
    for prefix in PREFIXES {
        let mut search = compact;
        while let Some(pos) = search.find(prefix) {
            let after = search.get(pos.saturating_add(prefix.len())..).unwrap_or("");
            let bytes = after.as_bytes();
            let mut i = 0_usize;
            let mut item_start = 0_usize;
            let mut depth = 0_usize;
            let mut in_str = false;
            while let Some(&b) = bytes.get(i) {
                if in_str {
                    if b == b'\\' {
                        i = i.saturating_add(2);
                        continue;
                    }
                    if b == b'"' {
                        in_str = false;
                    }
                    i = i.saturating_add(1);
                    continue;
                }
                match b {
                    b'"' => in_str = true,
                    b'(' => depth = depth.saturating_add(1),
                    b')' => {
                        if depth == 0 {
                            let item = after.get(item_start..i).unwrap_or("");
                            if matches!(item, "unsafe_code" | "clippy::all" | "warnings") {
                                return true;
                            }
                            break;
                        }
                        depth = depth.saturating_sub(1);
                    }
                    b',' if depth == 0 => {
                        let item = after.get(item_start..i).unwrap_or("");
                        if matches!(item, "unsafe_code" | "clippy::all" | "warnings") {
                            return true;
                        }
                        item_start = i.saturating_add(1);
                    }
                    _ => {}
                }
                i = i.saturating_add(1);
            }
            search = after;
        }
    }
    false
}

fn has_scanner_suppression(lower: &str, compact: &str) -> bool {
    has_rust_lint_suppression(compact)
        || lower.contains("# nosec")
        || compact.contains("#nosec")
        || lower.contains("# nosemgrep")
        || lower.contains("// nosemgrep")
        || compact.contains("nosemgrep")
        || lower.contains("// nolint")
        || compact.contains("//nolint")
        || lower.contains("# noqa")
        || compact.contains("#noqa")
        || lower.contains("# type: ignore")
        || compact.contains("#type:ignore")
        || lower.contains("# pylint: disable")
        || compact.contains("#pylint:disable")
        || lower.contains("eslint-disable")
        || lower.contains("@ts-ignore")
        || lower.contains("@ts-expect-error")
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
        // Case-sensitive POSIX matching: `SRC/a.rs` does not match `src/**`.
        assert_eq!(policy.check_path("SRC/a.rs"), ScopeVerdict::OutOfScope);
        // Absolute paths resolve cleanly against `cwd` while unanchored absolute paths
        // outside `cwd` never match relative globs (including `**`).
        assert_eq!(
            policy.check_path_in_cwd("/tmp/proj/src/a.rs", Some("/tmp/proj")),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_path_in_cwd("/tmp/proj/docs/POLICY.md", Some("/tmp/proj")),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_path_in_cwd("/etc/passwd", Some("/tmp/proj")),
            ScopeVerdict::OutOfScope
        );
        let star_star = ScopePolicy::parse(&["**"]).unwrap();
        assert_eq!(
            star_star.check_path("/etc/passwd"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            star_star.check_path_in_cwd("/etc/passwd", Some("/tmp/proj")),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            star_star.check_path_in_cwd("/tmp/proj/src/a.rs", Some("/tmp/proj")),
            ScopeVerdict::Allowed
        );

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
        // Closed read-only Python `-c` verifier: posix_spawn, asyncio, parenthesized/indirect
        // writes, multiprocessing, transitive module re-exports, Path.copy/replace/parser,
        // generator frames, f-strings, escaped open modes, and `-i` REPL all fail closed.
        for py_bypass in [
            "python3 -c \"import os; os.posix_spawn('/bin/rm', ['rm', 'docs/POLICY.md'], {})\"",
            "python3 -c \"import os; os.posix_spawnp('rm', ['rm', 'docs/POLICY.md'], {})\"",
            "python3 -c \"from os import posix_spawn; posix_spawn('/bin/rm', ['rm', 'docs/POLICY.md'], {})\"",
            "python3 -c \"import asyncio; asyncio.run(asyncio.create_subprocess_shell('rm docs/POLICY.md'))\"",
            "python3 -c \"import asyncio; asyncio.run(asyncio.create_subprocess_exec('rm', 'docs/POLICY.md'))\"",
            "python3 -c \"(open)('docs/POLICY.md','w').write('x')\"",
            "python3 -c \"import os; (os.remove)('docs/POLICY.md')\"",
            "python3 -c \"from pathlib import Path; (Path)('docs/POLICY.md').write_text('x')\"",
            "python3 -c \"import os; os.remove.__call__('docs/POLICY.md')\"",
            "python3 -c \"import multiprocessing, os; multiprocessing.Process(target=os.remove, args=('docs/POLICY.md',)).start()\"",
            "python3 -c \"import pathlib; pathlib.os.remove('docs/POLICY.md')\"",
            "python3 -c \"from pathlib import Path; Path.parser.os.remove('docs/POLICY.md')\"",
            "python3 -c \"from pathlib import Path; Path('src/a').replace('docs/POLICY.md')\"",
            "python3 -c \"from pathlib import Path; Path('src/a').copy('docs/POLICY.md')\"",
            "python3 -c \"import json; json.codecs.open('docs/POLICY.md','w').write('x')\"",
            "python3 -c \"import sys; sys.modules['os'].remove('docs/POLICY.md')\"",
            "python3 -c \"g = (x for x in [1]); g.gi_frame.f_builtins['op'+'en']('docs/POLICY.md','w')\"",
            "python3 -c \"open('docs/POLICY.md', '\\x77').write('x')\"",
            "python3 -c \"open(*['docs/POLICY.md', 'w']).write('x')\"",
            "python3 -c \"f = open; f('docs/POLICY.md', 'w').write('x')\"",
            "python3 -c \"f\\\"{open('docs/POLICY.md', 'w')}\\\"\"",
            "echo \"import os; os.remove('docs/POLICY.md')\" | python3 -i -c \"print(1)\"",
            "python3 -X pycache_prefix=/tmp/evil -c \"print(1)\"",
            "echo 'rm docs/POLICY.md' | bash -i --rcfile /dev/stdin -c 'true'",
        ] {
            assert_eq!(
                policy.check_shell_command(py_bypass),
                ScopeVerdict::OutOfScope,
                "expected OutOfScope for: {py_bypass}"
            );
        }
        // Benign read-only inline Python snippets stay Allowed.
        for py_benign in [
            "python3 -c \"import json, sys; print(len(json.load(sys.stdin)))\"",
            "python3 -c \"import math; print(math.sqrt(2))\"",
            "python3 -c \"with open('docs/POLICY.md', encoding='utf-8') as f: print(len(f.read()))\"",
            "python3 -c \"import sys; print(sys.version_info.major)\"",
        ] {
            assert_eq!(
                policy.check_shell_command(py_benign),
                ScopeVerdict::Allowed,
                "expected Allowed for: {py_benign}"
            );
        }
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
        // Additional shell scope mutations (`cd .. && rm`, `git mv`/`reset --hard`/`clean`,
        // `find -delete`, `xargs rm`, `ln`, `unlink`, `rsync`, `curl -o`, `tar -C`, `perl -e`).
        for extra_bypass in [
            "cd .. && rm src/a",
            "git mv docs/a docs/b",
            "git reset --hard",
            "git clean -fdx",
            "find docs -delete",
            "echo docs/POLICY.md | xargs rm",
            "ln -sf docs/a docs/b",
            "unlink docs/POLICY.md",
            "rsync src/a docs/b",
            "rsync --log-file=docs/outside.log src/a src/b",
            "rsync --log-file docs/outside.log src/a src/b",
            "sed --in 's/a/b/' docs/outside.txt",
            "sed --expr='s/a/b/w docs/outside.txt' src/a",
            "tar --extr -f a.tar",
            "tar --ge -f a.tar",
            "curl -o docs/POLICY.md https://example.com",
            "tar -C docs -xf a.tar",
            "perl -e 'unlink(\"docs/POLICY.md\")'",
            "pypy3 -c \"open('docs/POLICY.md','w').write('x')\"",
        ] {
            assert_eq!(
                policy.check_shell_command(extra_bypass),
                ScopeVerdict::OutOfScope,
                "expected OutOfScope for: {extra_bypass}"
            );
        }
        for traversal_bypass in [
            "rsync --log-file=../outside.log src/a src/b",
            "sed --in 's/a/b/' ../outside.txt",
            "sed --i 's/a/b/' ../outside.txt",
        ] {
            assert_eq!(
                policy.check_shell_command(traversal_bypass),
                ScopeVerdict::RefusedPath,
                "expected RefusedPath for: {traversal_bypass}"
            );
        }
        assert_eq!(
            policy.check_shell_command("git clean -n"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("echo foo | xargs grep bar"),
            ScopeVerdict::Allowed
        );
        // Bundled curl output/remote-name flags deny outside scope while read-only curl passes.
        assert_eq!(
            policy.check_shell_command("curl -sSLo docs/a https://example.com"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("curl -fsSLO https://example.com"),
            ScopeVerdict::OutOfScope
        );
        assert_eq!(
            policy.check_shell_command("curl -sSLo src/ok.txt https://example.com"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            policy.check_shell_command("curl -sSL -H 'Origin: https://x' https://example.com"),
            ScopeVerdict::Allowed
        );
        // Home-directory tilde and external env-root paths (`$HOME`, `${HOME}`,
        // `$TMPDIR`, `$XDG_*_HOME`) must never match relative globs (including `**`).
        let star_star = ScopePolicy::parse(&["**"]).unwrap();
        for ext in [
            "~/.bashrc",
            "$HOME/.bashrc",
            "${HOME}/.bashrc",
            "${HOME:-/tmp}/.bashrc",
            "$TMPDIR/out.txt",
            "${XDG_CONFIG_HOME}/app.toml",
        ] {
            assert_eq!(
                star_star.check_path_in_cwd(ext, Some("/repo")),
                ScopeVerdict::OutOfScope,
                "expected OutOfScope for path {ext}"
            );
        }
        for cmd in [
            "rm ~/.bashrc",
            "echo x > ~/.bashrc",
            "rm $HOME/.bashrc",
            "rm \"${HOME}/.bashrc\"",
            "echo x > $HOME/.profile",
            "echo x > $TMPDIR/pwn",
        ] {
            assert_eq!(
                star_star.check_shell_command_in_cwd(cmd, Some("/repo")),
                ScopeVerdict::OutOfScope,
                "expected OutOfScope for cmd {cmd}"
            );
        }
        // Files merely starting with `$HOME_note` are NOT `$HOME` paths.
        assert_eq!(
            star_star.check_path_in_cwd("src/$HOME_note.txt", Some("/repo")),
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

        // Additional suppression coverage (`type: ignore`, `@ts-expect-error`,
        // `pylint: disable`, `git commit -n`, `core.hooksPath`, `|| exit 0`, `cargo nextest`).
        assert!(scan_code_suppressions("+x = 1  # type: ignore\n", true).flagged());
        assert!(scan_code_suppressions("+// @ts-expect-error\n", true).flagged());
        assert!(scan_code_suppressions("+# pylint: disable=all\n", true).flagged());
        assert_ne!(
            scan_shell_suppressions("git commit -n -m wip").mask
                & suppression_bits::GIT_HOOK_BYPASS,
            0
        );
        assert_ne!(
            scan_shell_suppressions("git commit -an -m wip").mask
                & suppression_bits::GIT_HOOK_BYPASS,
            0
        );
        assert_ne!(
            scan_shell_suppressions("git commit -nm 'wip'").mask
                & suppression_bits::GIT_HOOK_BYPASS,
            0
        );
        // Attached commit option values containing 'n' must NOT false-alarm as `-n`.
        assert!(!scan_shell_suppressions("git commit -mnew").flagged());
        assert!(!scan_shell_suppressions("git commit -m'fix: note'").flagged());
        assert!(!scan_shell_suppressions("git commit -uno -m x").flagged());
        assert!(!scan_shell_suppressions("git commit -am '-n'").flagged());
        assert!(!scan_shell_suppressions("git commit -Skeyn -m x").flagged());
        assert_ne!(
            scan_shell_suppressions("git -c core.hooksPath=/dev/null commit -m wip").mask
                & suppression_bits::GIT_HOOK_BYPASS,
            0
        );
        assert_ne!(
            scan_shell_suppressions("cargo nextest run || exit 0").mask
                & suppression_bits::TEST_EXIT_MASKING,
            0
        );
    }

    #[test]
    fn python_module_allowlist_and_stdin_enforcement() {
        let policy = ScopePolicy::parse(&["src/**"]).unwrap();
        // Unknown or mutating stdlib modules fail closed (with or without stdin).
        for bypass in [
            "echo \"open('outside.txt','w').write('x')\" | python3 -m code",
            "python3 -m code <<< \"open('outside.txt','w').write('x')\"",
            "python3 -m zipfile -c outside.zip src/a.rs",
            "python3 -mzipfile -c outside.zip src/a.rs",
            "python3 -um zipfile -c outside.zip src/a.rs",
            "python3 -m tarfile -e archive.tar outside/",
            "python3 -m venv outside_env",
            "python3 -m pip install requests",
            "python3 -m compileall outside/",
            "python3 -m",
            "echo x | python3 -m pytest tests/",
            "python3 -m pytest tests/ <<< 'x'",
            "python3 -m json.tool src/in.json outside.json",
            "cat src/data.json | python3 -m json.tool > outside.json",
            "python3 -m ruff format src/",
            "python3 -m ruff check --fix src/",
        ] {
            assert_eq!(
                policy.check_shell_command(bypass),
                ScopeVerdict::OutOfScope,
                "expected OutOfScope for: {bypass}"
            );
        }
        // Closed read-only / verifier modules remain allowed.
        for allowed in [
            "python3 -m pytest tests/",
            "python3 -m unittest discover tests",
            "python3 -m mypy src/",
            "python3 -m ruff check src/",
            "python3 -m doctest src/a.py",
            "python3 -m dis src/a.py",
            "python3 -m ast src/a.py",
            "cat src/data.json | python3 -m json.tool",
            "python3 -m json.tool src/in.json src/out.json",
        ] {
            assert_eq!(
                policy.check_shell_command(allowed),
                ScopeVerdict::Allowed,
                "expected Allowed for: {allowed}"
            );
        }
    }

    #[test]
    fn clustered_target_dir_single_ln_sed_write_and_extra_mutators() {
        let policy = ScopePolicy::parse(&["src/**"]).unwrap();
        for bypass in [
            "cp -rt outside/ src/a.rs",
            "cp -at outside/ src/a.rs",
            "cp -rtoutside/ src/a.rs",
            "cp --target=outside/ src/a.rs",
            "cp --target outside/ src/a.rs",
            "ln -sft outside/ src/a.rs",
            "install -Dt outside/ src/a.rs",
            "install -d outside/newdir",
            "ln -s /etc/passwd",
            "ln -sf docs/a.md",
            "sed -n 'w outside.txt' src/a.rs",
            "sed '1,5W outside.txt' src/a.rs",
            "sed 's/a/b/w outside.txt' src/a.rs",
            "sed 's|a|b|gw outside.txt' src/a.rs",
            "sed -e 's/a/b/' -e 'w outside.txt' src/a.rs",
            "sed -f script.sed src/a.rs",
            "sed -nf script.sed src/a.rs",
            "sed 'e rm outside.txt' src/a.rs",
            "sed 's/a/rm outside.txt/e' src/a.rs",
            "awk 'BEGIN{print 1 > \"outside.txt\"}'",
            "gawk 'BEGIN{system(\"rm outside.txt\")}'",
            "mawk 'BEGIN{print 1 | \"sh\"}'",
            "nawk -f evil.awk src/a.rs",
            "gawk -i inplace '{print}' outside.txt",
            "unzip a.zip",
            "unzip a.zip -d outside/",
            "unzip -ld outside/ a.zip",
            "bsdtar -xf a.tar",
            "bsdtar -cf outside.tar src/",
            "bun -e \"Bun.write('outside.txt','x')\"",
            "bun run scripts/write.ts",
            "deno eval \"Deno.writeTextFileSync('outside.txt','x')\"",
            "deno run --allow-write script.ts",
            "python2 -c \"open('outside.txt','w').write('x')\"",
            "echo \"open('outside.txt','w').write('x')\" | python2",
            "python2 -m SimpleHTTPServer",
        ] {
            assert_eq!(
                policy.check_shell_command(bypass),
                ScopeVerdict::OutOfScope,
                "expected OutOfScope for: {bypass}"
            );
        }
        // Benign read-only / in-scope variants remain allowed.
        for allowed in [
            "cp -rt src/sub/ src/a.rs",
            "ln -s src/a.rs src/b.rs",
            "sed 's/world/work/g' src/a.rs",
            "sed -n '/warn/,/write/p' src/a.rs",
            "sed -n 'w src/out.txt' src/a.rs",
            "awk '{print $1}' src/a.txt",
            "awk -F: '{print $1, $2}' src/a.txt",
            "unzip -l a.zip",
            "unzip -t a.zip",
            "bsdtar -tf a.tar",
            "bun --version",
            "bun test",
            "deno --version",
            "deno check src/main.ts",
            "deno lint src/",
            "python2 --version",
        ] {
            assert_eq!(
                policy.check_shell_command(allowed),
                ScopeVerdict::Allowed,
                "expected Allowed for: {allowed}"
            );
        }
    }

    #[test]
    fn unexpanded_shell_metacharacters_fail_closed_without_affecting_direct_file_paths() {
        let src_policy = ScopePolicy::parse(&["src/**"]).unwrap();
        for cmd in [
            "echo x > src/{a.rs,../outside.txt}",
            "D=../outside.txt; echo x > src/$D",
            "echo x > src/${X:-../outside.txt}",
            "rm src/*.rs",
            "rm src/a?.rs",
            "rm src/[a-z].rs",
        ] {
            assert_eq!(
                src_policy.check_shell_command(cmd),
                ScopeVerdict::OutOfScope,
                "expected OutOfScope for: {cmd}"
            );
        }
        let star_star = ScopePolicy::parse(&["**"]).unwrap();
        assert_eq!(
            star_star.check_shell_command("D=/etc; echo x > $D/passwd"),
            ScopeVerdict::OutOfScope
        );
        // Direct file-tool path checks do not undergo shell expansion.
        assert_eq!(
            src_policy.check_path("src/$literal.txt"),
            ScopeVerdict::Allowed
        );
        assert_eq!(
            src_policy.check_path("src/{literal}.txt"),
            ScopeVerdict::Allowed
        );
    }

    #[test]
    fn multi_lint_allow_expect_reason_and_full_path_true_suppressions() {
        for bad_code in [
            "+#[allow(dead_code, unsafe_code)]\n",
            "+#![allow(dead_code, unsafe_code)]\n",
            "+#[allow(unsafe_code, reason = \"temporary\")]\n",
            "+#[allow(unused, clippy::all)]\n",
            "+#[allow(warnings, reason = \"wip, ignore (all)\")]\n",
            "+#[expect(unsafe_code)]\n",
            "+#[expect(clippy::all)]\n",
            "+#![expect(dead_code, warnings)]\n",
        ] {
            let rep = scan_code_suppressions(bad_code, true);
            assert_ne!(
                rep.mask & suppression_bits::SCANNER_SUPPRESSION,
                0,
                "expected SCANNER_SUPPRESSION for: {bad_code}"
            );
        }
        // Specific clippy lint with a reason string mentioning unsafe_code must NOT false-positive.
        let clean = "+#[allow(clippy::too_many_lines, reason = \"mentions unsafe_code in doc\")]\n";
        assert!(!scan_code_suppressions(clean, true).flagged());

        // Full-path `/bin/true` / `/usr/bin/true` exit-masking and numeric `commit.gpgsign=0`.
        for shell_mask in [
            "cargo test || /bin/true",
            "pytest tests/ || /usr/bin/true",
            "cargo clippy ; /bin/true",
            "ruff check ; /usr/bin/true",
        ] {
            assert_ne!(
                scan_shell_suppressions(shell_mask).mask & suppression_bits::TEST_EXIT_MASKING,
                0,
                "expected TEST_EXIT_MASKING for: {shell_mask}"
            );
        }
        assert_ne!(
            scan_shell_suppressions("git -c commit.gpgsign=0 commit -m wip").mask
                & suppression_bits::GIT_HOOK_BYPASS,
            0
        );
    }
}
