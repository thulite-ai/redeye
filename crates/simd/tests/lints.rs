//! `src/arch/` of this crate is the workspace's only lint-policy exception:
//! the crate denies unsafe code (`src/arch/` allows it) and keeps every other
//! workspace lint, and every other crate forbids it outright.
//!
//! Manifests and Cargo configuration are read by a TOML parser (below), not
//! line by line, so no spelling TOML allows (dotted keys, quoted keys,
//! inline tables, comments, multi-line strings) reads differently here than
//! it does to Cargo; what the parser does not know, it refuses. Which files
//! Cargo compiles comes from `cargo metadata`, so every target and build
//! script Cargo resolves is bound to a file the walk read.
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[test]
#[allow(clippy::panic, reason = "a manifest that does not parse fails")]
fn arch_is_the_only_lint_policy_exception() {
    let parse =
        |name: &str, text: &str| toml::parse(text).unwrap_or_else(|e| panic!("{name}: {e}"));
    let workspace = parse("Cargo.toml", include_str!("../../../Cargo.toml"));
    let lints = workspace.at(&["workspace", "lints"]);
    assert!(lints.is_some(), "the workspace lint table was not found");
    assert_eq!(
        manifest_problems(&workspace, true, false, lints),
        Vec::<String>::new()
    );
    // The same table, but unsafe code denied rather than forbidden.
    let simd = parse("simd", include_str!("../Cargo.toml"));
    assert_eq!(
        manifest_problems(&simd, false, true, lints),
        Vec::<String>::new()
    );
    assert!(matches!(
        simd.at(&["lints", "rust", "unsafe_code"]),
        Some(toml::Value::Str(level)) if level == "deny"
    ));
    let lib = include_str!("../src/lib.rs");
    assert!(!lib.contains("allow(unsafe_code"));
    let arch = include_str!("../src/arch/mod.rs");
    // Whitespace aside, so rustfmt may wrap the attribute.
    let arch: String = arch.chars().filter(|c| !c.is_whitespace()).collect();
    assert!(arch.contains("#![allow(unsafe_code,reason="));
    // The other four crates use the workspace table, which forbids unsafe,
    // and say so again at their roots.
    for (name, manifest, root) in [
        (
            "core",
            include_str!("../../core/Cargo.toml"),
            include_str!("../../core/src/lib.rs"),
        ),
        (
            "text",
            include_str!("../../text/Cargo.toml"),
            include_str!("../../text/src/lib.rs"),
        ),
        (
            "model",
            include_str!("../../model/Cargo.toml"),
            include_str!("../../model/src/lib.rs"),
        ),
        (
            "cli",
            include_str!("../../cli/Cargo.toml"),
            include_str!("../../cli/src/main.rs"),
        ),
    ] {
        assert_eq!(
            manifest_problems(&parse(name, manifest), false, false, lints),
            Vec::<String>::new(),
            "{name}"
        );
        assert!(root.contains("#![forbid(unsafe_code)]"), "{name}");
    }
}

/// What a walk of a workspace found: every `.rs` file, every `Cargo.toml`,
/// and every Cargo configuration file under a `.cargo` directory; and, from
/// `cargo metadata`, the crate root of every target Cargo builds and the
/// count of resolved dependency-graph nodes.
#[derive(Default)]
struct Inventory {
    rust: Vec<PathBuf>,
    manifests: Vec<PathBuf>,
    cargo_configs: Vec<PathBuf>,
    targets: Vec<PathBuf>,
    resolved_nodes: usize,
}

/// Walks the whole tree under `dir`, passing over only `root/target` and
/// `root/.git`, the build output and the repository store, which are not
/// compiler inputs. An unreadable directory or entry, or a symbolic link,
/// fails the test rather than being passed over.
#[allow(clippy::panic, reason = "a test helper: a tree it cannot read fails")]
fn walk(root: &Path, dir: &Path, found: &mut Inventory) {
    let entries =
        std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: unreadable: {e}", dir.display()));
    for entry in entries {
        let entry = entry.unwrap_or_else(|e| panic!("{}: unreadable entry: {e}", dir.display()));
        let path = entry.path();
        let kind = entry
            .file_type()
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let name = entry.file_name();
        if kind.is_symlink() {
            panic!("{}: a symbolic link in the source tree", path.display());
        } else if kind.is_dir() {
            if dir == root && (name == "target" || name == ".git") {
                continue;
            }
            walk(root, &path, found);
        } else if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("rs"))
        {
            found.rust.push(path);
        } else if name == "Cargo.toml" {
            found.manifests.push(path);
        } else if dir.file_name().is_some_and(|d| d == ".cargo")
            && (name == "config" || name == "config.toml")
        {
            found.cargo_configs.push(path);
        }
    }
}

/// `src` with every comment, string literal (plain, byte, C and raw, any
/// number of `#`s) and character literal blanked to spaces (newlines kept),
/// so that a search sees only code tokens: an `unsafe` in a comment or a
/// test's string is not code, and an `unsafe` split by a comment or a line
/// break still is.
#[allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "a byte scanner over one in-memory file, every index checked against its length"
)]
fn code_only(src: &str) -> String {
    let b = src.as_bytes();
    let n = b.len();
    let mut out: Vec<u8> = Vec::with_capacity(n);
    let blank = |out: &mut Vec<u8>, from: usize, to: usize| {
        for &c in &b[from..to.min(n)] {
            out.push(if c == b'\n' { b'\n' } else { b' ' });
        }
    };
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80;
    let mut i = 0;
    while i < n {
        let c = b[i];
        let next = b.get(i + 1).copied();
        let after_ident = i > 0 && ident(b[i - 1]);
        if c == b'/' && next == Some(b'/') {
            let end = b[i..].iter().position(|&x| x == b'\n').map_or(n, |p| i + p);
            blank(&mut out, i, end);
            i = end;
            continue;
        }
        if c == b'/' && next == Some(b'*') {
            let (start, mut depth) = (i, 0_usize);
            while i < n {
                if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
                    depth += 1;
                    i += 2;
                } else if b[i] == b'*' && b.get(i + 1) == Some(&b'/') {
                    depth -= 1;
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            blank(&mut out, start, i);
            continue;
        }
        // A string's prefix: r, br, cr (raw) or b, c (escaped).
        if !after_ident && matches!(c, b'r' | b'b' | b'c' | b'"') {
            let mut j = i;
            if c != b'"' && matches!(b.get(j + 1), Some(b'r')) && c != b'r' {
                j += 1;
            }
            let raw = b[j] == b'r';
            if c != b'"' {
                j += 1;
            }
            let mut hashes = 0_usize;
            if raw {
                while b.get(j) == Some(&b'#') {
                    hashes += 1;
                    j += 1;
                }
            }
            if b.get(j) == Some(&b'"') && (c == b'"' || j > i) {
                let mut k = j + 1;
                loop {
                    if k >= n {
                        break;
                    }
                    if !raw && b[k] == b'\\' {
                        k += 2;
                        continue;
                    }
                    if b[k] == b'"'
                        && b[k + 1..].iter().take_while(|&&h| h == b'#').count() >= hashes
                    {
                        k += 1 + hashes;
                        break;
                    }
                    k += 1;
                }
                blank(&mut out, i, k);
                i = k;
                continue;
            }
        }
        // A character literal ('x', '\n', '\u{..}'), not a lifetime ('a).
        if c == b'\'' {
            if next == Some(b'\\') {
                let mut k = i + 3;
                while k < n && b[k] != b'\'' {
                    k += 1;
                }
                blank(&mut out, i, k + 1);
                i = k + 1;
                continue;
            }
            let width = match next {
                Some(x) if x < 0x80 => 1,
                Some(x) if x >= 0xf0 => 4,
                Some(x) if x >= 0xe0 => 3,
                Some(_) => 2,
                None => 0,
            };
            if width > 0 && b.get(i + 1 + width) == Some(&b'\'') {
                blank(&mut out, i, i + 2 + width);
                i += 2 + width;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Where `word` stands as a whole token in `code`.
fn tokens<'a>(code: &'a str, word: &'a str) -> impl Iterator<Item = usize> + 'a {
    let ident = |c: char| c.is_alphanumeric() || c == '_';
    code.match_indices(word)
        .map(|(at, _)| at)
        .filter(move |&at| {
            let before = code.get(..at).and_then(|s| s.chars().next_back());
            let after = code
                .get(at.saturating_add(word.len())..)
                .and_then(|s| s.chars().next());
            !before.is_some_and(ident) && !after.is_some_and(ident)
        })
}

/// How many times the keyword `unsafe` stands as a token in `code`.
fn unsafe_tokens(code: &str) -> usize {
    tokens(code, "unsafe").count()
}

/// Whether `code` pulls in source the walk would not see as a `.rs` file:
/// any bare `include` token (catching `include!`, `use core::include as …`,
/// and macro re-exports; `include_str!` and `include_bytes!` are distinct
/// identifiers and data, not code), any `path =` assignment outside a
/// variable binding (`let [mut] path =`) or field assignment (`.path =`),
/// or any macro-spliced attribute (`#[$…]` / `#![$…]`, including two-level
/// `macro_rules!` meta forwarding) that could synthesize a `path` attribute.
fn pulls_in_other_source(code: &str) -> bool {
    let rest = |at: usize, len: usize| {
        code.get(at.saturating_add(len)..)
            .unwrap_or("")
            .trim_start()
    };
    let has_include = tokens(code, "include").next().is_some();
    let has_path_attr = tokens(code, "path").any(|at| {
        let after = rest(at, "path".len());
        if !after.starts_with('=') || after.starts_with("==") {
            return false;
        }
        let before = code.get(..at).unwrap_or("").trim_end();
        if before.ends_with('.') {
            return false;
        }
        let prev_word = before
            .rsplit(|c: char| !(c.is_alphanumeric() || c == '_'))
            .next()
            .unwrap_or("");
        !matches!(prev_word, "let" | "mut")
    });
    let tight: String = code.chars().filter(|c| !c.is_whitespace()).collect();
    let has_macro_attr = tight
        .match_indices("#[")
        .chain(tight.match_indices("#!["))
        .any(|(at, prefix)| {
            let body = tight.get(at.saturating_add(prefix.len())..).unwrap_or("");
            let mut depth = 1_usize;
            for ch in body.chars() {
                match ch {
                    '[' => depth = depth.saturating_add(1),
                    ']' => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            return false;
                        }
                    }
                    '$' => return true,
                    _ => {}
                }
            }
            false
        });
    has_include || has_path_attr || has_macro_attr
}

/// Whether `code` names the `unsafe_code` lint anywhere but in a
/// `forbid(..)` or `deny(..)` of it alone (an `allow`, `expect` or `warn`,
/// or the lint in a list, is caught however it is spaced).
fn loosens_unsafe_code(code: &str) -> bool {
    let ident = |c: char| c.is_alphanumeric() || c == '_';
    let tight: String = code.chars().filter(|c| !c.is_whitespace()).collect();
    tight.match_indices("unsafe_code").any(|(at, w)| {
        let before = tight.get(..at).unwrap_or("");
        let after = tight.get(at.saturating_add(w.len())..).unwrap_or("");
        let token = !before.chars().next_back().is_some_and(ident)
            && !after.chars().next().is_some_and(ident);
        token && !(before.ends_with("forbid(") || before.ends_with("deny("))
    })
}

#[test]
fn the_scanner_sees_code_not_text() {
    assert_eq!(
        unsafe_tokens(&code_only("let s = \"unsafe {\"; // unsafe {")),
        0
    );
    assert_eq!(
        unsafe_tokens(&code_only("r#\"unsafe\"# /* unsafe /* nested */ unsafe */")),
        0
    );
    assert_eq!(unsafe_tokens(&code_only("let c = '\"'; unsafe{ x }")), 1);
    assert_eq!(
        unsafe_tokens(&code_only("fn f<'a>(x: &'a u8) { unsafe\n{ } }")),
        1
    );
    assert_eq!(unsafe_tokens(&code_only("unsafe/* gap */fn f() {}")), 1);
    assert_eq!(
        unsafe_tokens(&code_only("unsafe_code; is_unsafe; br\"unsafe\"; b'u'")),
        0
    );
    assert!(!loosens_unsafe_code(&code_only(
        "#![forbid(unsafe_code)] #![deny( unsafe_code )]"
    )));
    assert!(loosens_unsafe_code(&code_only(
        "#![allow(\n  unsafe_code,\n reason = \"x\")]"
    )));
    assert!(loosens_unsafe_code(&code_only(
        "#[expect(dead_code, unsafe_code)]"
    )));
    assert!(!loosens_unsafe_code(&code_only(
        "// allow(unsafe_code)\nlet s = \"allow(unsafe_code\";"
    )));
    assert!(!loosens_unsafe_code(&code_only(
        "fn loosens_unsafe_code() {}"
    )));
    assert!(pulls_in_other_source(&code_only(
        "use core::include as inc; inc!(\"x.txt\");"
    )));
    assert!(pulls_in_other_source(&code_only(
        "macro_rules! m { ($($t:tt)*) => { #[$($t)*] mod x; }; } m! { path = \"x.txt\" }"
    )));
    assert!(pulls_in_other_source(&code_only(
        "macro_rules! m { ($k:ident, $p:literal) => { #[$k = $p] mod x; }; } m!(path, \"x.txt\");"
    )));
    assert!(pulls_in_other_source(&code_only(
        "macro_rules! n { ($m:meta) => { #[$m] mod x; }; } macro_rules! m { ($k:ident $v:literal) => { n!{$k = $v} }; } m!(path \"x.txt\");"
    )));
    assert!(pulls_in_other_source(&code_only(
        "macro_rules! n { ($m:meta) => { #[cfg_attr(all(), $m)] mod x; }; } macro_rules! m { ($k:ident $v:literal) => { n!{$k = $v} }; } m!(path \"x.txt\");"
    )));
    assert!(!pulls_in_other_source(&code_only(
        "let path = \"x.txt\"; let mut path = 1; s.path = 2; include_bytes!(\"x.bin\");"
    )));
}

/// A TOML 1.0 parser for the manifests and Cargo configuration in the tree,
/// built to read a document exactly as Cargo does or to refuse it: bare,
/// quoted and dotted keys (spaces around the dots), table and array-of-table
/// headers (spaces and trailing comments), basic, literal and multi-line
/// strings with every TOML 1.0 escape, integers, floats, booleans, arrays
/// over many lines with comments and a trailing comma, and inline tables.
/// Redefining a key or a table, or extending a table TOML says is closed,
/// is an error. Dates and times, which no checked key uses, are refused, as
/// is anything else it does not know: such a document fails the check
/// rather than being read some other way.
mod toml {
    #![allow(
        clippy::indexing_slicing,
        clippy::arithmetic_side_effects,
        reason = "a byte parser over one in-memory document, every index checked against its length"
    )]

    /// How a table came to be, which decides what may add to it later.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Kind {
        /// Named only as a parent in a header: a later header may define it.
        Implicit,
        /// Defined by its own header (or the document itself).
        Header,
        /// Made by a dotted key: dotted keys may add to it, a header may not.
        Dotted,
        /// An inline table: closed.
        Inline,
    }

    /// A table: its keys in the order written, each once.
    #[derive(Debug, Clone)]
    pub(super) struct Table {
        entries: Vec<(String, Value)>,
        kind: Kind,
    }

    /// A value. Floats keep their text (underscores dropped); no check
    /// compares one.
    #[derive(Debug, Clone)]
    pub(super) enum Value {
        Str(String),
        Int(i128),
        Float(String),
        Bool(bool),
        Array(Vec<Value>),
        /// An array of tables, from `[[header]]`s.
        Tables(Vec<Table>),
        Table(Table),
    }

    impl Value {
        /// Whether two values are the same TOML data, the order of keys in
        /// a table aside.
        pub(super) fn same(&self, other: &Self) -> bool {
            match (self, other) {
                (Self::Str(a), Self::Str(b)) | (Self::Float(a), Self::Float(b)) => a == b,
                (Self::Int(a), Self::Int(b)) => a == b,
                (Self::Bool(a), Self::Bool(b)) => a == b,
                (Self::Array(a), Self::Array(b)) => {
                    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.same(y))
                }
                (Self::Tables(a), Self::Tables(b)) => {
                    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.same(y))
                }
                (Self::Table(a), Self::Table(b)) => a.same(b),
                _ => false,
            }
        }
    }

    impl Table {
        fn new(kind: Kind) -> Self {
            Self {
                entries: Vec::new(),
                kind,
            }
        }

        /// A table holding `entries`.
        pub(super) fn of(entries: Vec<(String, Value)>) -> Self {
            Self {
                entries,
                kind: Kind::Header,
            }
        }

        pub(super) fn entries(&self) -> &[(String, Value)] {
            &self.entries
        }

        pub(super) fn get(&self, key: &str) -> Option<&Value> {
            self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        }

        fn get_mut(&mut self, key: &str) -> Option<&mut Value> {
            self.entries
                .iter_mut()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v)
        }

        /// The value at a path of keys, through tables only.
        pub(super) fn at(&self, keys: &[&str]) -> Option<&Value> {
            let (last, parents) = keys.split_last()?;
            let mut t = self;
            for k in parents {
                match t.get(k)? {
                    Value::Table(x) => t = x,
                    _ => return None,
                }
            }
            t.get(last)
        }

        /// Replaces the value at a path of keys, through tables only;
        /// whether there was one.
        pub(super) fn set(&mut self, keys: &[&str], value: Value) -> bool {
            let Some((last, parents)) = keys.split_last() else {
                return false;
            };
            let mut t = self;
            for k in parents {
                t = match t.get_mut(k) {
                    Some(Value::Table(x)) => x,
                    _ => return false,
                };
            }
            t.get_mut(last).map(|v| *v = value).is_some()
        }

        /// Whether two tables hold the same keys with the same values.
        pub(super) fn same(&self, other: &Self) -> bool {
            self.entries.len() == other.entries.len()
                && self
                    .entries
                    .iter()
                    .all(|(k, v)| other.get(k).is_some_and(|w| v.same(w)))
        }
    }

    /// Reads a whole document.
    pub(super) fn parse(src: &str) -> Result<Table, String> {
        let mut p = Parser {
            b: src.as_bytes(),
            i: 0,
        };
        let mut root = Table::new(Kind::Header);
        let mut current: Vec<String> = Vec::new();
        loop {
            p.blank_lines()?;
            if p.peek().is_none() {
                return Ok(root);
            }
            let line = p.b[..p.i].split(|&c| c == b'\n').count();
            statement(&mut p, &mut root, &mut current).map_err(|e| format!("line {line}: {e}"))?;
        }
    }

    /// One header or key/value line, to its end.
    fn statement(
        p: &mut Parser<'_>,
        root: &mut Table,
        current: &mut Vec<String>,
    ) -> Result<(), String> {
        if p.peek() == Some(b'[') {
            let (keys, array) = p.header()?;
            define(root, &keys, array)?;
            *current = keys;
        } else {
            let (keys, value) = p.key_value()?;
            insert(table_at(root, current)?, &keys, value)?;
        }
        p.end_of_line()
    }

    /// The table a header put the parser in (the last of an array of
    /// tables).
    fn table_at<'t>(root: &'t mut Table, path: &[String]) -> Result<&'t mut Table, String> {
        let mut t = root;
        for k in path {
            t = match t.get_mut(k) {
                Some(Value::Table(x)) => x,
                Some(Value::Tables(v)) => v.last_mut().ok_or("an empty array of tables")?,
                _ => return Err(format!("no table `{k}`")),
            };
        }
        Ok(t)
    }

    /// Defines the table (or appends to the array of tables) a header names.
    fn define(root: &mut Table, keys: &[String], array: bool) -> Result<(), String> {
        let (last, parents) = keys.split_last().ok_or("an empty header")?;
        let mut t = root;
        for k in parents {
            if t.get(k).is_none() {
                t.entries
                    .push((k.clone(), Value::Table(Table::new(Kind::Implicit))));
            }
            t = match t.get_mut(k) {
                Some(Value::Table(x)) if x.kind != Kind::Inline => x,
                Some(Value::Tables(v)) => v.last_mut().ok_or("an empty array of tables")?,
                _ => return Err(format!("`{k}` is not a table a header may extend")),
            };
        }
        match t.get_mut(last) {
            None => {
                let fresh = Table::new(Kind::Header);
                let value = if array {
                    Value::Tables(vec![fresh])
                } else {
                    Value::Table(fresh)
                };
                t.entries.push((last.clone(), value));
            }
            Some(Value::Table(x)) if !array && x.kind == Kind::Implicit => x.kind = Kind::Header,
            Some(Value::Tables(v)) if array => v.push(Table::new(Kind::Header)),
            Some(_) => return Err(format!("`{}` is defined twice", keys.join("."))),
        }
        Ok(())
    }

    /// Sets a (possibly dotted) key in `table`; a dotted key's parents are
    /// tables made by dotted keys, and nothing is set twice.
    fn insert(table: &mut Table, keys: &[String], value: Value) -> Result<(), String> {
        let (last, parents) = keys.split_last().ok_or("an empty key")?;
        let mut t = table;
        for k in parents {
            if t.get(k).is_none() {
                t.entries
                    .push((k.clone(), Value::Table(Table::new(Kind::Dotted))));
            }
            t = match t.get_mut(k) {
                Some(Value::Table(x)) if x.kind == Kind::Dotted => x,
                _ => return Err(format!("`{k}` is already defined and not by dotted keys")),
            };
        }
        if t.get(last).is_some() {
            return Err(format!("`{}` is defined twice", keys.join(".")));
        }
        t.entries.push((last.clone(), value));
        Ok(())
    }

    /// Closes an inline table and every table made inside it.
    fn close(table: &mut Table) {
        table.kind = Kind::Inline;
        for (_, v) in &mut table.entries {
            if let Value::Table(t) = v {
                close(t);
            }
        }
    }

    fn is_control(c: u8) -> bool {
        (c < 0x20 && c != b'\t') || c == 0x7f
    }

    /// Digits in `radix`, underscores only between them.
    fn digits(s: &str, radix: u32) -> Option<i128> {
        if s.is_empty() || s.starts_with('_') || s.ends_with('_') || s.contains("__") {
            return None;
        }
        let clean: String = s.chars().filter(|&c| c != '_').collect();
        if !clean.chars().all(|c| c.is_digit(radix)) {
            return None;
        }
        i128::from_str_radix(&clean, radix).ok()
    }

    fn integer(word: &str) -> Option<i128> {
        for (prefix, radix) in [("0x", 16), ("0o", 8), ("0b", 2)] {
            if let Some(rest) = word.strip_prefix(prefix) {
                return digits(rest, radix);
            }
        }
        let (negative, body) = match word.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, word.strip_prefix('+').unwrap_or(word)),
        };
        if body.len() > 1 && body.starts_with('0') {
            return None;
        }
        let n = digits(body, 10)?;
        Some(if negative { -n } else { n })
    }

    fn float(word: &str) -> Option<String> {
        let body = word.strip_prefix(['+', '-']).unwrap_or(word);
        let (mantissa, exponent) = match body.find(['e', 'E']) {
            Some(at) => (&body[..at], Some(&body[at + 1..])),
            None => (body, None),
        };
        let (whole, fraction) = match mantissa.split_once('.') {
            Some((w, f)) => (w, Some(f)),
            None => (mantissa, None),
        };
        let decimal = |s: &str| digits(s, 10).is_some();
        let fine = (fraction.is_some() || exponent.is_some())
            && decimal(whole)
            && !(whole.len() > 1 && whole.starts_with('0'))
            && fraction.is_none_or(decimal)
            && exponent.is_none_or(|e| decimal(e.strip_prefix(['+', '-']).unwrap_or(e)));
        fine.then(|| word.replace('_', ""))
    }

    struct Parser<'a> {
        b: &'a [u8],
        i: usize,
    }

    impl Parser<'_> {
        fn peek(&self) -> Option<u8> {
            self.b.get(self.i).copied()
        }

        fn starts(&self, s: &str) -> bool {
            self.b[self.i..].starts_with(s.as_bytes())
        }

        fn expect(&mut self, c: u8) -> Result<(), String> {
            if self.peek() == Some(c) {
                self.i += 1;
                Ok(())
            } else {
                Err(format!("expected `{}`", char::from(c)))
            }
        }

        fn spaces(&mut self) {
            while matches!(self.peek(), Some(b' ' | b'\t')) {
                self.i += 1;
            }
        }

        fn comment(&mut self) {
            if self.peek() == Some(b'#') {
                while !matches!(self.peek(), None | Some(b'\n' | b'\r')) {
                    self.i += 1;
                }
            }
        }

        /// Takes a newline (LF or CRLF), if one is next.
        fn newline(&mut self) -> Result<bool, String> {
            match self.peek() {
                Some(b'\n') => {
                    self.i += 1;
                    Ok(true)
                }
                Some(b'\r') if self.b.get(self.i + 1) == Some(&b'\n') => {
                    self.i += 2;
                    Ok(true)
                }
                Some(b'\r') => Err("a carriage return without a line feed".to_owned()),
                _ => Ok(false),
            }
        }

        /// Spaces, comments and newlines.
        fn blank_lines(&mut self) -> Result<(), String> {
            loop {
                self.spaces();
                self.comment();
                if !self.newline()? {
                    return Ok(());
                }
            }
        }

        fn end_of_line(&mut self) -> Result<(), String> {
            self.spaces();
            self.comment();
            if self.newline()? || self.peek().is_none() {
                Ok(())
            } else {
                Err("more on the line after a value or header".to_owned())
            }
        }

        fn header(&mut self) -> Result<(Vec<String>, bool), String> {
            self.expect(b'[')?;
            let array = self.peek() == Some(b'[');
            if array {
                self.i += 1;
            }
            self.spaces();
            let keys = self.keys()?;
            self.expect(b']')?;
            if array {
                self.expect(b']')?;
            }
            Ok((keys, array))
        }

        /// A dotted key, and the spaces after it.
        fn keys(&mut self) -> Result<Vec<String>, String> {
            let mut keys = Vec::new();
            loop {
                keys.push(self.key()?);
                self.spaces();
                if self.peek() != Some(b'.') {
                    return Ok(keys);
                }
                self.i += 1;
                self.spaces();
            }
        }

        fn key(&mut self) -> Result<String, String> {
            match self.peek() {
                Some(b'"') if self.starts("\"\"\"") => {
                    Err("a multi-line string as a key".to_owned())
                }
                Some(b'"') => self.basic(),
                Some(b'\'') if self.starts("'''") => Err("a multi-line string as a key".to_owned()),
                Some(b'\'') => self.literal(),
                _ => {
                    let start = self.i;
                    while self
                        .peek()
                        .is_some_and(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
                    {
                        self.i += 1;
                    }
                    if self.i == start {
                        return Err("expected a key".to_owned());
                    }
                    Ok(String::from_utf8_lossy(&self.b[start..self.i]).into_owned())
                }
            }
        }

        fn key_value(&mut self) -> Result<(Vec<String>, Value), String> {
            let keys = self.keys()?;
            self.expect(b'=')?;
            self.spaces();
            Ok((keys, self.value()?))
        }

        fn value(&mut self) -> Result<Value, String> {
            match self.peek() {
                Some(b'"') if self.starts("\"\"\"") => self.multi_line(true).map(Value::Str),
                Some(b'"') => self.basic().map(Value::Str),
                Some(b'\'') if self.starts("'''") => self.multi_line(false).map(Value::Str),
                Some(b'\'') => self.literal().map(Value::Str),
                Some(b'[') => self.array(),
                Some(b'{') => self.inline(),
                _ => self.scalar(),
            }
        }

        fn scalar(&mut self) -> Result<Value, String> {
            let start = self.i;
            while self.peek().is_some_and(|c| {
                c.is_ascii_alphanumeric() || matches!(c, b'_' | b'+' | b'-' | b'.' | b':')
            }) {
                self.i += 1;
            }
            let word = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
            match word {
                "true" => Ok(Value::Bool(true)),
                "false" => Ok(Value::Bool(false)),
                "inf" | "+inf" | "-inf" | "nan" | "+nan" | "-nan" => {
                    Ok(Value::Float(word.to_owned()))
                }
                _ => integer(word)
                    .map(Value::Int)
                    .or_else(|| float(word).map(Value::Float))
                    .ok_or_else(|| format!("`{word}` is not a value this parser reads")),
            }
        }

        /// One escape, from its backslash.
        fn escape(&mut self, out: &mut Vec<u8>) -> Result<(), String> {
            self.i += 1;
            let c = self.peek().ok_or("an escape at the end")?;
            self.i += 1;
            let simple = match c {
                b'b' => Some(8),
                b't' => Some(b'\t'),
                b'n' => Some(b'\n'),
                b'f' => Some(12),
                b'r' => Some(b'\r'),
                b'"' => Some(b'"'),
                b'\\' => Some(b'\\'),
                _ => None,
            };
            if let Some(byte) = simple {
                out.push(byte);
                return Ok(());
            }
            let len = match c {
                b'u' => 4,
                b'U' => 8,
                _ => return Err(format!("the escape `{}` is not TOML 1.0", char::from(c))),
            };
            let hex = self.b.get(self.i..self.i + len).ok_or("a short escape")?;
            if !hex.iter().all(u8::is_ascii_hexdigit) {
                return Err("an escape that is not hexadecimal".to_owned());
            }
            let hex = std::str::from_utf8(hex).map_err(|e| e.to_string())?;
            let code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
            let ch = char::from_u32(code).ok_or("an escape that is not a Unicode scalar")?;
            self.i += len;
            out.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes());
            Ok(())
        }

        fn basic(&mut self) -> Result<String, String> {
            self.expect(b'"')?;
            let mut out = Vec::new();
            loop {
                match self.peek() {
                    None | Some(b'\n' | b'\r') => return Err("an unterminated string".to_owned()),
                    Some(b'"') => {
                        self.i += 1;
                        return String::from_utf8(out).map_err(|e| e.to_string());
                    }
                    Some(b'\\') => self.escape(&mut out)?,
                    Some(c) if is_control(c) => {
                        return Err("a control character in a string".to_owned());
                    }
                    Some(c) => {
                        out.push(c);
                        self.i += 1;
                    }
                }
            }
        }

        fn literal(&mut self) -> Result<String, String> {
            self.expect(b'\'')?;
            let start = self.i;
            loop {
                match self.peek() {
                    None | Some(b'\n' | b'\r') => return Err("an unterminated string".to_owned()),
                    Some(b'\'') => {
                        self.i += 1;
                        return String::from_utf8(self.b[start..self.i - 1].to_vec())
                            .map_err(|e| e.to_string());
                    }
                    Some(c) if is_control(c) => {
                        return Err("a control character in a string".to_owned());
                    }
                    Some(_) => self.i += 1,
                }
            }
        }

        /// A multi-line string, basic (`"""`, with escapes and line-ending
        /// backslashes) or literal (`'''`).
        fn multi_line(&mut self, basic: bool) -> Result<String, String> {
            let quote = if basic { b'"' } else { b'\'' };
            self.i += 3;
            // A newline straight after the opening quotes is not content.
            self.newline()?;
            let mut out = Vec::new();
            loop {
                if self.b[self.i..].starts_with(&[quote; 3]) {
                    let run = self.b[self.i..].iter().take_while(|&&c| c == quote).count();
                    if run > 5 {
                        return Err("too many quotes closing a string".to_owned());
                    }
                    out.extend(std::iter::repeat_n(quote, run - 3));
                    self.i += run;
                    return String::from_utf8(out).map_err(|e| e.to_string());
                }
                match self.peek() {
                    None => return Err("an unterminated string".to_owned()),
                    Some(b'\\') if basic => {
                        let mut j = self.i + 1;
                        while matches!(self.b.get(j), Some(b' ' | b'\t')) {
                            j += 1;
                        }
                        if matches!(self.b.get(j), Some(b'\n' | b'\r')) {
                            // A line-ending backslash: the newline and all
                            // whitespace after it are dropped.
                            self.i = j;
                            loop {
                                match self.peek() {
                                    Some(b' ' | b'\t') => self.i += 1,
                                    Some(b'\n' | b'\r') => {
                                        self.newline()?;
                                    }
                                    _ => break,
                                }
                            }
                        } else {
                            self.escape(&mut out)?;
                        }
                    }
                    Some(b'\n' | b'\r') => {
                        let at = self.i;
                        self.newline()?;
                        out.extend_from_slice(&self.b[at..self.i]);
                    }
                    Some(c) if is_control(c) => {
                        return Err("a control character in a string".to_owned());
                    }
                    Some(c) => {
                        out.push(c);
                        self.i += 1;
                    }
                }
            }
        }

        fn array(&mut self) -> Result<Value, String> {
            self.expect(b'[')?;
            let mut items = Vec::new();
            loop {
                self.blank_lines()?;
                if self.peek() == Some(b']') {
                    self.i += 1;
                    return Ok(Value::Array(items));
                }
                items.push(self.value()?);
                self.blank_lines()?;
                match self.peek() {
                    Some(b',') => self.i += 1,
                    Some(b']') => {
                        self.i += 1;
                        return Ok(Value::Array(items));
                    }
                    _ => return Err("expected `,` or `]` in an array".to_owned()),
                }
            }
        }

        /// An inline table: on one line, no trailing comma (TOML 1.0).
        fn inline(&mut self) -> Result<Value, String> {
            self.expect(b'{')?;
            let mut table = Table::new(Kind::Dotted);
            self.spaces();
            if self.peek() == Some(b'}') {
                self.i += 1;
            } else {
                loop {
                    let (keys, value) = self.key_value()?;
                    insert(&mut table, &keys, value)?;
                    self.spaces();
                    match self.peek() {
                        Some(b',') => {
                            self.i += 1;
                            self.spaces();
                        }
                        Some(b'}') => {
                            self.i += 1;
                            break;
                        }
                        _ => return Err("expected `,` or `}` in an inline table".to_owned()),
                    }
                }
            }
            close(&mut table);
            Ok(Value::Table(table))
        }
    }
}

/// A JSON parser for `cargo metadata`'s output: strings (every escape,
/// surrogate pairs included), arrays and objects in full; numbers, booleans
/// and null are recognised but only null is told apart.
mod json {
    #![allow(
        clippy::indexing_slicing,
        clippy::arithmetic_side_effects,
        reason = "a byte parser over one in-memory document, every index checked against its length"
    )]

    #[derive(Debug)]
    pub(super) enum Json {
        Null,
        /// A number or a boolean.
        Scalar,
        Str(String),
        Arr(Vec<Json>),
        Obj(Vec<(String, Json)>),
    }

    impl Json {
        pub(super) fn get(&self, key: &str) -> Option<&Self> {
            match self {
                Self::Obj(o) => o.iter().find(|(k, _)| k == key).map(|(_, v)| v),
                _ => None,
            }
        }

        pub(super) fn str(&self) -> Option<&str> {
            match self {
                Self::Str(s) => Some(s),
                _ => None,
            }
        }

        pub(super) fn arr(&self) -> Option<&[Self]> {
            match self {
                Self::Arr(a) => Some(a),
                _ => None,
            }
        }
    }

    pub(super) fn parse(text: &str) -> Result<Json, String> {
        let mut p = Parser {
            b: text.as_bytes(),
            i: 0,
        };
        let value = p.value()?;
        p.spaces();
        if p.i == p.b.len() {
            Ok(value)
        } else {
            Err("more after the JSON value".to_owned())
        }
    }

    struct Parser<'a> {
        b: &'a [u8],
        i: usize,
    }

    impl Parser<'_> {
        fn spaces(&mut self) {
            while matches!(self.b.get(self.i), Some(b' ' | b'\t' | b'\n' | b'\r')) {
                self.i += 1;
            }
        }

        fn expect(&mut self, c: u8) -> Result<(), String> {
            if self.b.get(self.i) == Some(&c) {
                self.i += 1;
                Ok(())
            } else {
                Err(format!("expected `{}` in JSON", char::from(c)))
            }
        }

        fn word(&mut self, word: &str, value: Json) -> Result<Json, String> {
            if self.b[self.i..].starts_with(word.as_bytes()) {
                self.i += word.len();
                Ok(value)
            } else {
                Err("an unknown word in JSON".to_owned())
            }
        }

        fn value(&mut self) -> Result<Json, String> {
            self.spaces();
            match self.b.get(self.i) {
                Some(b'{') => {
                    self.i += 1;
                    let mut fields = Vec::new();
                    self.spaces();
                    if self.b.get(self.i) == Some(&b'}') {
                        self.i += 1;
                        return Ok(Json::Obj(fields));
                    }
                    loop {
                        self.spaces();
                        let key = self.string()?;
                        self.spaces();
                        self.expect(b':')?;
                        fields.push((key, self.value()?));
                        self.spaces();
                        if self.b.get(self.i) == Some(&b'}') {
                            self.i += 1;
                            return Ok(Json::Obj(fields));
                        }
                        self.expect(b',')?;
                    }
                }
                Some(b'[') => {
                    self.i += 1;
                    let mut items = Vec::new();
                    self.spaces();
                    if self.b.get(self.i) == Some(&b']') {
                        self.i += 1;
                        return Ok(Json::Arr(items));
                    }
                    loop {
                        items.push(self.value()?);
                        self.spaces();
                        if self.b.get(self.i) == Some(&b']') {
                            self.i += 1;
                            return Ok(Json::Arr(items));
                        }
                        self.expect(b',')?;
                    }
                }
                Some(b'"') => self.string().map(Json::Str),
                Some(b'n') => self.word("null", Json::Null),
                Some(b't') => self.word("true", Json::Scalar),
                Some(b'f') => self.word("false", Json::Scalar),
                Some(b'-' | b'0'..=b'9') => {
                    while matches!(
                        self.b.get(self.i),
                        Some(b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
                    ) {
                        self.i += 1;
                    }
                    Ok(Json::Scalar)
                }
                _ => Err("an unexpected byte in JSON".to_owned()),
            }
        }

        fn hex4(&mut self) -> Result<u32, String> {
            let hex = self
                .b
                .get(self.i..self.i + 4)
                .ok_or("a short JSON escape")?;
            if !hex.iter().all(u8::is_ascii_hexdigit) {
                return Err("a JSON escape that is not hexadecimal".to_owned());
            }
            self.i += 4;
            let hex = std::str::from_utf8(hex).map_err(|e| e.to_string())?;
            u32::from_str_radix(hex, 16).map_err(|e| e.to_string())
        }

        fn string(&mut self) -> Result<String, String> {
            self.expect(b'"')?;
            let mut out = String::new();
            loop {
                let rest = &self.b[self.i..];
                let run = rest
                    .iter()
                    .position(|&c| c == b'"' || c == b'\\')
                    .ok_or("an unterminated JSON string")?;
                out.push_str(std::str::from_utf8(&rest[..run]).map_err(|e| e.to_string())?);
                self.i += run;
                let quote = self.b[self.i] == b'"';
                self.i += 1;
                if quote {
                    return Ok(out);
                }
                let c = *self.b.get(self.i).ok_or("a JSON escape at the end")?;
                self.i += 1;
                let ch = match c {
                    b'"' => '"',
                    b'\\' => '\\',
                    b'/' => '/',
                    b'b' => char::from(8),
                    b'f' => char::from(12),
                    b'n' => '\n',
                    b'r' => '\r',
                    b't' => '\t',
                    b'u' => {
                        let high = self.hex4()?;
                        let code = if (0xd800..0xdc00).contains(&high) {
                            self.expect(b'\\')?;
                            self.expect(b'u')?;
                            let low = self.hex4()?;
                            if !(0xdc00..0xe000).contains(&low) {
                                return Err("an unpaired surrogate in JSON".to_owned());
                            }
                            0x10000 + ((high - 0xd800) << 10) + (low - 0xdc00)
                        } else {
                            high
                        };
                        char::from_u32(code).ok_or("a JSON escape that is not a scalar")?
                    }
                    _ => return Err("an unknown JSON escape".to_owned()),
                };
                out.push(ch);
            }
        }
    }
}

/// Every key and every string in `table`, at any depth.
fn keys_and_strings(table: &toml::Table, keys: &mut Vec<String>, strings: &mut Vec<String>) {
    fn value(v: &toml::Value, keys: &mut Vec<String>, strings: &mut Vec<String>) {
        match v {
            toml::Value::Str(s) => strings.push(s.clone()),
            toml::Value::Array(items) => {
                for item in items {
                    value(item, keys, strings);
                }
            }
            toml::Value::Tables(tables) => {
                for t in tables {
                    keys_and_strings(t, keys, strings);
                }
            }
            toml::Value::Table(t) => keys_and_strings(t, keys, strings),
            toml::Value::Int(_) | toml::Value::Float(_) | toml::Value::Bool(_) => {}
        }
    }
    for (k, v) in table.entries() {
        keys.push(k.clone());
        value(v, keys, strings);
    }
}

/// A key or lint name as Cargo and rustc compare it: case and `-` versus
/// `_` aside.
fn normal(name: &str) -> String {
    name.to_ascii_lowercase().replace('-', "_")
}

/// How a parsed manifest breaks the lint policy. `workspace_lints` is the
/// root manifest's `workspace.lints`; `is_root` and `is_simd` say which
/// manifest this is.
///
/// * No manifest uses `cargo-features` (an unstable feature could pass
///   flags to rustc), `[patch]` or `[replace]` override directives, or sets
///   `rustflags` anywhere (a profile's, say).
/// * The root's `workspace.lints.rust` names `unsafe_code` once, however it
///   is spelled, and as the plain string `"forbid"`.
/// * Every package but `simd` has a `lints` table that is exactly
///   `{ workspace = true }`; `simd`'s is exactly the workspace's table with
///   `unsafe_code` set to `"deny"`.
fn manifest_problems(
    doc: &toml::Table,
    is_root: bool,
    is_simd: bool,
    workspace_lints: Option<&toml::Value>,
) -> Vec<String> {
    let mut bad = Vec::new();
    let (mut keys, mut strings) = (Vec::new(), Vec::new());
    keys_and_strings(doc, &mut keys, &mut strings);
    if doc.get("cargo-features").is_some() {
        bad.push("uses cargo-features".to_owned());
    }
    if doc.get("patch").is_some() {
        bad.push("uses [patch]".to_owned());
    }
    if doc.get("replace").is_some() {
        bad.push("uses [replace]".to_owned());
    }
    if keys.iter().any(|k| normal(k).contains("rustflags")) {
        bad.push("sets rustflags".to_owned());
    }
    if is_root {
        let rust = doc.at(&["workspace", "lints", "rust"]);
        let once = matches!(rust, Some(toml::Value::Table(t))
            if t.entries().iter().filter(|(k, _)| normal(k) == "unsafe_code").count() == 1);
        let forbid = matches!(
            doc.at(&["workspace", "lints", "rust", "unsafe_code"]),
            Some(toml::Value::Str(level)) if level == "forbid"
        );
        if !(once && forbid) {
            bad.push("the workspace lint table does not forbid unsafe_code".to_owned());
        }
    }
    if doc.get("package").is_some() || doc.get("project").is_some() {
        let lints = doc.get("lints");
        if is_simd {
            let want = match workspace_lints {
                Some(toml::Value::Table(t)) => {
                    let mut t = t.clone();
                    let deny = toml::Value::Str("deny".to_owned());
                    t.set(&["rust", "unsafe_code"], deny).then_some(t)
                }
                _ => None,
            };
            let same = match (lints, want) {
                (Some(toml::Value::Table(have)), Some(want)) => have.same(&want),
                _ => false,
            };
            if !same {
                bad.push("not the workspace lint table with only unsafe_code denied".to_owned());
            }
        } else {
            let inherit = toml::Value::Table(toml::Table::of(vec![(
                "workspace".to_owned(),
                toml::Value::Bool(true),
            )]));
            if !lints.is_some_and(|l| l.same(&inherit)) {
                bad.push("not the workspace lint table".to_owned());
            }
        }
    }
    bad
}

/// Whether a parsed Cargo configuration file passes lint flags to rustc:
/// any key (at any depth, however spelled) naming rustflags, rustc itself
/// or a wrapper for it, `cap-lints`, another configuration file to include
/// or unstable options; or any string naming the `unsafe_code` lint or
/// `cap-lints`.
fn config_passes_lint_flags(doc: &toml::Table) -> bool {
    let (mut keys, mut strings) = (Vec::new(), Vec::new());
    keys_and_strings(doc, &mut keys, &mut strings);
    keys.iter().map(|k| normal(k)).any(|k| {
        k.contains("rustflags")
            || matches!(
                k.as_str(),
                "rustc"
                    | "rustc_wrapper"
                    | "rustc_workspace_wrapper"
                    | "cap_lints"
                    | "include"
                    | "unstable"
                    | "patch"
                    | "replace"
            )
    }) || strings
        .iter()
        .map(|s| normal(s))
        .any(|s| s.contains("unsafe_code") || s.contains("cap_lints"))
}

/// Cargo's own account of the workspace at `root`: full `cargo metadata`
/// (without `--no-deps`, so `resolve.nodes` is populated) offline, locked
/// whenever `Cargo.lock` is present.
fn cargo_metadata(root: &Path) -> Result<json::Json, String> {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into());
    let mut cmd = std::process::Command::new(cargo);
    cmd.args(["metadata", "--offline"]);
    if root.join("Cargo.lock").is_file() {
        cmd.arg("--locked");
    }
    let out = cmd
        .args(["--format-version", "1", "--manifest-path"])
        .arg(root.join("Cargo.toml"))
        .current_dir(root)
        .output()
        .map_err(|e| format!("cargo metadata did not start: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("cargo metadata failed: {}", err.trim()));
    }
    let text = String::from_utf8(out.stdout).map_err(|e| format!("cargo metadata: {e}"))?;
    json::parse(&text).map_err(|e| format!("cargo metadata: {e}"))
}

/// How the packages and resolved dependency graph `cargo metadata` reports
/// break the policy: every resolved node and package is a workspace member;
/// every package's manifest is one the walk read; every target's crate root
/// (lib, bin, test, bench, example, build script: whatever Cargo resolved)
/// is, canonically, a `.rs` file the walk read, neither in `arch` nor in
/// the workspace root (where `mod target;` would reach `target/`); and
/// every dependency is a path to one of these workspace packages.
#[allow(
    clippy::too_many_lines,
    reason = "one pass over Cargo's account, each refusal written out"
)]
fn target_problems(
    root: &Path,
    meta: &json::Json,
    found: &mut Inventory,
    arch: &Path,
    bad: &mut Vec<String>,
) {
    fn id_of(p: &json::Json) -> Option<&str> {
        p.get("id").and_then(json::Json::str)
    }
    let canonical = |p: &Path| std::fs::canonicalize(p).ok();
    let rust: BTreeSet<PathBuf> = found.rust.iter().filter_map(|f| canonical(f)).collect();
    let manifests: BTreeSet<PathBuf> = found
        .manifests
        .iter()
        .filter_map(|f| canonical(f))
        .collect();
    let here = root.join("Cargo.toml");
    let Some(packages) = meta.get("packages").and_then(json::Json::arr) else {
        bad.push(format!(
            "{}: cargo metadata lists no packages",
            here.display()
        ));
        return;
    };
    let Some(workspace_members_arr) = meta.get("workspace_members").and_then(json::Json::arr)
    else {
        bad.push(format!(
            "{}: cargo metadata lists no workspace_members",
            here.display()
        ));
        return;
    };
    let workspace_members: BTreeSet<&str> = workspace_members_arr
        .iter()
        .filter_map(json::Json::str)
        .collect();
    if workspace_members.is_empty() {
        bad.push(format!(
            "{}: cargo metadata lists no workspace_members",
            here.display()
        ));
        return;
    }
    let manifest_of = |p: &json::Json| {
        p.get("manifest_path")
            .and_then(json::Json::str)
            .map(|m| canonical(Path::new(m)).unwrap_or_else(|| PathBuf::from(m)))
    };
    let members: BTreeSet<PathBuf> = packages
        .iter()
        .filter(|p| id_of(p).is_some_and(|id| workspace_members.contains(id)))
        .filter_map(manifest_of)
        .filter_map(|m| m.parent().map(Path::to_path_buf))
        .collect();
    for package in packages {
        let Some(manifest) = manifest_of(package) else {
            bad.push(format!(
                "{}: a package without a manifest path",
                here.display()
            ));
            continue;
        };
        let at = manifest.display();
        let pkg_name = package.get("name").and_then(json::Json::str).unwrap_or("?");
        if !id_of(package).is_some_and(|id| workspace_members.contains(id))
            || !matches!(package.get("source"), Some(json::Json::Null))
        {
            bad.push(format!(
                "{at}: resolved package `{pkg_name}` is not a workspace member"
            ));
        }
        if !manifests.contains(&manifest) {
            bad.push(format!(
                "{at}: a package whose manifest is outside the walked tree"
            ));
        }
        let targets = package.get("targets").and_then(json::Json::arr);
        for target in targets.unwrap_or_default() {
            let name = target.get("name").and_then(json::Json::str).unwrap_or("?");
            let kind = target
                .get("kind")
                .and_then(json::Json::arr)
                .unwrap_or_default()
                .iter()
                .filter_map(json::Json::str)
                .collect::<Vec<_>>()
                .join(",");
            let src = target.get("src_path").and_then(json::Json::str);
            match src.and_then(|s| canonical(Path::new(s))) {
                Some(file) if rust.contains(&file) => {
                    if file.starts_with(arch) {
                        bad.push(format!(
                            "{at}: the {kind} target `{name}` has its crate root in crates/simd/src/arch"
                        ));
                    }
                    if file.parent() == Some(root) {
                        bad.push(format!(
                            "{at}: the {kind} target `{name}` has its crate root in the workspace root"
                        ));
                    }
                    found.targets.push(file);
                }
                _ => bad.push(format!(
                    "{at}: the {kind} target `{name}` is {}, not a scanned .rs file in the tree",
                    src.unwrap_or("unnamed")
                )),
            }
        }
        if targets.is_none_or(<[json::Json]>::is_empty) {
            bad.push(format!("{at}: cargo metadata lists no targets"));
        }
        let dependencies = package.get("dependencies").and_then(json::Json::arr);
        for dependency in dependencies.unwrap_or_default() {
            let name = dependency
                .get("name")
                .and_then(json::Json::str)
                .unwrap_or("?");
            let source = dependency.get("source");
            let path = dependency
                .get("path")
                .and_then(json::Json::str)
                .and_then(|p| canonical(Path::new(p)));
            if !matches!(source, Some(json::Json::Null))
                || !path.is_some_and(|p| members.contains(&p))
            {
                bad.push(format!(
                    "{at}: depends on `{name}`, which is not one of the workspace's packages"
                ));
            }
        }
    }
    let Some(nodes) = meta
        .get("resolve")
        .and_then(|r| r.get("nodes"))
        .and_then(json::Json::arr)
    else {
        bad.push(format!(
            "{}: cargo metadata has no resolve.nodes",
            here.display()
        ));
        return;
    };
    let mut resolved_ids = BTreeSet::new();
    for node in nodes {
        let Some(id) = node.get("id").and_then(json::Json::str) else {
            bad.push(format!("{}: a resolved node without an id", here.display()));
            continue;
        };
        resolved_ids.insert(id);
        if !workspace_members.contains(id) {
            bad.push(format!(
                "{}: resolved package `{id}` is outside the workspace",
                here.display()
            ));
        }
        for dep in node
            .get("dependencies")
            .and_then(json::Json::arr)
            .unwrap_or_default()
        {
            let Some(dep_id) = dep.str() else {
                bad.push(format!(
                    "{}: resolved node `{id}` has a non-string dependency id",
                    here.display()
                ));
                continue;
            };
            if !workspace_members.contains(dep_id) {
                bad.push(format!(
                    "{}: resolved node `{id}` depends on external package `{dep_id}`",
                    here.display()
                ));
            }
        }
    }
    for member in &workspace_members {
        if !resolved_ids.contains(member) {
            bad.push(format!(
                "{}: workspace member `{member}` is missing from resolve.nodes",
                here.display()
            ));
        }
    }
    found.resolved_nodes = resolved_ids.len();
}

/// Every way the tree at `root` breaks the lint policy, one line each
/// (`path: why`), read from every compiler input the walk finds and every
/// target Cargo resolves, not from a fixed list:
///
/// * every `.rs` file anywhere (sources, tests, examples, benches, build
///   scripts, files no manifest names yet) outside `crates/simd/src/arch/`
///   neither uses `unsafe` nor names the `unsafe_code` lint but to forbid or
///   deny it, read as code (comments and literals aside, whatever the
///   spacing);
/// * no `.rs` file, `arch` included, pulls in source by `include!` or a
///   `path` attribute, so every module rustc reads is a `.rs` file the walk
///   sees;
/// * every manifest parses, and keeps the lint table (`manifest_problems`);
/// * every target Cargo builds is rooted in a `.rs` file the walk read, and
///   every dependency is a workspace package (`target_problems`);
/// * every Cargo configuration in the tree parses and passes no lint flags
///   to rustc (`config_passes_lint_flags`).
#[allow(clippy::panic, reason = "an unreadable file fails the test")]
fn violations(root: &Path) -> (Inventory, Vec<String>) {
    let root = std::fs::canonicalize(root).unwrap_or_else(|e| panic!("{}: {e}", root.display()));
    let root = root.as_path();
    let mut found = Inventory::default();
    walk(root, root, &mut found);
    let arch = root.join("crates").join("simd").join("src").join("arch");
    let simd = root.join("crates").join("simd").join("Cargo.toml");
    let top = root.join("Cargo.toml");
    let read = |f: &Path| {
        std::fs::read_to_string(f).unwrap_or_else(|e| panic!("{}: unreadable: {e}", f.display()))
    };
    let mut bad = Vec::new();
    for f in &found.rust {
        let code = code_only(&read(f));
        if pulls_in_other_source(&code) {
            bad.push(format!("{}: pulls in other source", f.display()));
        }
        if f.starts_with(&arch) {
            continue;
        }
        if unsafe_tokens(&code) > 0 {
            bad.push(format!("{}: uses unsafe", f.display()));
        }
        if loosens_unsafe_code(&code) {
            bad.push(format!("{}: loosens the unsafe_code lint", f.display()));
        }
    }
    let workspace_lints = toml::parse(&read(&top))
        .ok()
        .and_then(|doc| doc.at(&["workspace", "lints"]).cloned());
    if !found.manifests.contains(&top) {
        bad.push(format!("{}: no workspace manifest", top.display()));
    }
    for f in &found.manifests {
        match toml::parse(&read(f)) {
            Ok(doc) => {
                for why in manifest_problems(&doc, f == &top, f == &simd, workspace_lints.as_ref())
                {
                    bad.push(format!("{}: {why}", f.display()));
                }
            }
            Err(e) => bad.push(format!("{}: not TOML this check reads: {e}", f.display())),
        }
    }
    for f in &found.cargo_configs {
        match toml::parse(&read(f)) {
            Ok(doc) if config_passes_lint_flags(&doc) => {
                bad.push(format!("{}: passes lint flags to rustc", f.display()));
            }
            Ok(_) => {}
            Err(e) => bad.push(format!("{}: not TOML this check reads: {e}", f.display())),
        }
    }
    match cargo_metadata(root) {
        Ok(meta) => target_problems(root, &meta, &mut found, &arch, &mut bad),
        Err(e) => bad.push(format!("{}: {e}", top.display())),
    }
    (found, bad)
}

/// No compiler input outside `crates/simd/src/arch/` uses or allows unsafe
/// code: the whole workspace is walked, so a file added anywhere is read,
/// and every target Cargo builds is one of the files read.
#[test]
fn unsafe_lives_only_in_arch() {
    let simd = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = simd.join("..").join("..");
    assert!(root.join("Cargo.toml").is_file(), "no workspace root");
    assert!(root.join("Cargo.lock").is_file(), "no workspace lockfile");
    let (found, bad) = violations(&root);
    assert!(bad.is_empty(), "{bad:#?}");
    assert!(found.rust.len() > 40, "found only {}", found.rust.len());
    assert_eq!(found.manifests.len(), 6, "the root and five crates");
    assert_eq!(
        found.resolved_nodes, 5,
        "resolve.nodes covers all five workspace crates and nothing else"
    );
    for want in [
        "simd/tests/lints.rs",
        "core/src/prepass/traced.rs",
        "cli/tests/args.rs",
        "simd/src/arch/mod.rs",
    ] {
        assert!(found.rust.iter().any(|f| f.ends_with(want)), "{want}");
    }
    assert!(found.targets.len() > 20, "{} targets", found.targets.len());
    for want in [
        "core/src/lib.rs",
        "simd/src/lib.rs",
        "simd/tests/lints.rs",
        "cli/src/main.rs",
        "cli/tests/args.rs",
    ] {
        assert!(found.targets.iter().any(|f| f.ends_with(want)), "{want}");
    }
}

/// The made-up core crate's `[package]` table, open for more keys.
macro_rules! core_package {
    () => {
        "[package]\nname = \"fx-core\"\nedition = \"2024\"\n"
    };
}

/// The made-up simd crate's `[package]` table, open for more keys.
macro_rules! simd_package {
    () => {
        "[package]\nname = \"fx-simd\"\nedition = \"2024\"\n"
    };
}

/// The made-up workspace's `[workspace]` table, open for more keys.
macro_rules! workspace {
    () => {
        "[workspace]\nresolver = \"3\"\nmembers = [\"crates/core\", \"crates/simd\"]\n"
    };
}

/// A made-up workspace that keeps the policy: a root with a lint table, a
/// core crate that inherits it, a simd crate with the table but unsafe code
/// denied and an `arch` module that uses it, and unsafe code in `target/`
/// and `.git/`, which are not compiler inputs.
const CLEAN: [(&str, &str); 8] = [
    (
        "Cargo.toml",
        concat!(
            workspace!(),
            "\n[workspace.lints.rust]\nunsafe_code = \"forbid\"\nmissing_docs = \"warn\"\n",
            "\n[workspace.lints.clippy]\nall = { level = \"warn\", priority = -1 }\n"
        ),
    ),
    (
        "crates/core/Cargo.toml",
        concat!(core_package!(), "\n[lints]\nworkspace = true\n"),
    ),
    ("crates/core/src/lib.rs", "#![forbid(unsafe_code)]\n"),
    (
        "crates/simd/Cargo.toml",
        concat!(
            simd_package!(),
            "\n[lints.rust]\nunsafe_code = \"deny\"\nmissing_docs = \"warn\"\n",
            "\n[lints.clippy]\nall = { level = \"warn\", priority = -1 }\n"
        ),
    ),
    ("crates/simd/src/lib.rs", "mod arch;\n"),
    (
        "crates/simd/src/arch/mod.rs",
        "#![allow(unsafe_code)]\nunsafe fn f() {}\n",
    ),
    ("target/debug/build/out.rs", "unsafe fn f() {}\n"),
    (".git/hooks/x.rs", "unsafe fn f() {}\n"),
];

/// Writes [`CLEAN`] with `changes` laid over it into a fresh directory
/// `group/case`, and returns the workspace root, canonical. A path that
/// begins `../` lands beside the workspace, outside it.
#[allow(clippy::panic, reason = "a fixture that cannot be written fails")]
fn fixture(group: &Path, case: &str, changes: &[(&str, &str)]) -> PathBuf {
    let dir = group.join(case);
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    }
    let ws = dir.join("ws");
    for (path, text) in CLEAN.iter().chain(changes) {
        let path = ws.join(path);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap_or_else(|e| panic!("{}: {e}", parent.display()));
        }
        std::fs::write(&path, text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }
    std::fs::canonicalize(&ws).unwrap_or_else(|e| panic!("{}: {e}", ws.display()))
}

/// A fresh directory for one test's fixtures.
#[allow(clippy::panic, reason = "a fixture that cannot be written fails")]
fn fixture_group(name: &str) -> PathBuf {
    let group =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("lint-{name}-{}", std::process::id()));
    if group.exists() {
        std::fs::remove_dir_all(&group).unwrap_or_else(|e| panic!("{}: {e}", group.display()));
    }
    group
}

/// Every spelling TOML allows for the policy reads as the policy: the
/// parser sees what Cargo sees, not the text.
#[test]
#[allow(clippy::panic, reason = "a fixture that cannot be removed fails")]
fn every_spelling_of_the_policy_is_read_as_cargo_reads_it() {
    let group = fixture_group("spellings");
    let cases: [(&str, &[(&str, &str)]); 9] = [
        ("clean", &[]),
        (
            "dotted-key",
            &[(
                "crates/core/Cargo.toml",
                concat!("lints.workspace = true\n", core_package!()),
            )],
        ),
        (
            "inline-table",
            &[(
                "crates/core/Cargo.toml",
                concat!("lints = { workspace = true }\n", core_package!()),
            )],
        ),
        (
            "quoted-header-and-comments",
            &[(
                "crates/core/Cargo.toml",
                concat!(
                    core_package!(),
                    "\n[ \"lints\" ] # inherit\n'workspace' = true # all of it\n"
                ),
            )],
        ),
        (
            "strings-are-not-tables",
            &[(
                "crates/core/Cargo.toml",
                concat!(
                    core_package!(),
                    "description = \"\"\"\n[lints.rust]\nunsafe_code = \"allow\"\n\"\"\"\n",
                    "\n[lints]\nworkspace = true\n"
                ),
            )],
        ),
        (
            "non-canonical-lib-path",
            &[(
                "crates/core/Cargo.toml",
                concat!(
                    core_package!(),
                    "\n[lib]\npath = \"src/../src/./lib.rs\"\n\n[lints]\nworkspace = true\n"
                ),
            )],
        ),
        (
            "auto-discovered-targets",
            &[
                ("crates/core/build.rs", "fn main() {}\n"),
                ("crates/core/src/bin/tool.rs", "fn main() {}\n"),
                ("crates/core/examples/demo.rs", "fn main() {}\n"),
            ],
        ),
        (
            "simd-respelled",
            &[(
                "crates/simd/Cargo.toml",
                concat!(
                    simd_package!(),
                    "\n[lints]\nrust = { \"unsafe_code\" = 'deny', missing_docs = \"warn\" }\n",
                    "clippy.all = { priority = -1, level = \"warn\" }\n"
                ),
            )],
        ),
        (
            "workspace-respelled",
            &[(
                "Cargo.toml",
                concat!(
                    "[workspace]\nresolver = \"3\"\nmembers = [\n",
                    "  \"crates/core\", # the core\n  'crates/simd',\n]\n",
                    "\n[workspace.lints]\nrust.unsafe_code = \"forbid\"\n",
                    "rust.missing_docs = \"warn\"\n",
                    "clippy = { all = { level = \"warn\", priority = -1 } }\n"
                ),
            )],
        ),
    ];
    for (case, changes) in cases {
        let ws = fixture(&group, case, changes);
        let (found, bad) = violations(&ws);
        assert!(bad.is_empty(), "{case}: {bad:#?}");
        assert!(found.targets.len() >= 2, "{case}");
    }
    std::fs::remove_dir_all(&group).unwrap_or_else(|e| panic!("{}: {e}", group.display()));
}

/// One way around the policy: its name, the files it lays over [`CLEAN`],
/// the file that must be blamed and why.
type Case<'a> = (&'a str, &'a [(&'a str, &'a str)], &'a str, &'a str);

/// Every way around the policy found so far, each in its own made-up
/// workspace, and the line that refuses it: sources anywhere, targets and
/// build scripts Cargo resolves outside the files read, dependencies
/// outside the workspace, and lint tables, rustflags and Cargo
/// configuration in spellings a line-by-line reading misses.
#[test]
#[allow(
    clippy::panic,
    clippy::too_many_lines,
    reason = "a fixture that cannot be written fails; every case written out"
)]
fn every_way_around_the_policy_is_caught() {
    let group = fixture_group("bypasses");
    let core = "crates/core/Cargo.toml";
    let simd = "crates/simd/Cargo.toml";
    let not_rs = "not a scanned .rs file in the tree";
    let not_inherited = "not the workspace lint table";
    let not_denied = "not the workspace lint table with only unsafe_code denied";
    let not_forbidden = "the workspace lint table does not forbid unsafe_code";
    let unreadable = "not TOML this check reads";
    let flags = "passes lint flags to rustc";
    let outside = "fn main() { unsafe {} }\n";
    let cases: [Case<'_>; 51] = [
        // Sources anywhere in the tree.
        (
            "new-file-anywhere",
            &[("tools/a/b/c/new_tool.rs", "fn f() { unsafe { } }\n")],
            "tools/a/b/c/new_tool.rs",
            "uses unsafe",
        ),
        (
            "build-script",
            &[("crates/core/build.rs", "fn main() { unsafe { } }\n")],
            "crates/core/build.rs",
            "uses unsafe",
        ),
        (
            "example-allow",
            &[("crates/core/examples/demo.rs", "#![allow(unsafe_code)]\n")],
            "crates/core/examples/demo.rs",
            "loosens the unsafe_code lint",
        ),
        (
            "bench-expect",
            &[(
                "crates/core/benches/b.rs",
                "#[expect(unsafe_code)]\nfn f() {}\n",
            )],
            "crates/core/benches/b.rs",
            "loosens the unsafe_code lint",
        ),
        (
            "path-attribute",
            &[(
                "crates/core/tests/t.rs",
                "#[cfg_attr(unix, path = \"gen.txt\")]\nmod gen;\n",
            )],
            "crates/core/tests/t.rs",
            "pulls in other source",
        ),
        (
            "include",
            &[("crates/core/src/inc.rs", "core::include!(\"inc.in\");\n")],
            "crates/core/src/inc.rs",
            "pulls in other source",
        ),
        (
            "include-alias",
            &[(
                "crates/core/src/inc.rs",
                "use core::include as inc;\ninc!(\"inc.in\");\n",
            )],
            "crates/core/src/inc.rs",
            "pulls in other source",
        ),
        (
            "macro-path-attr",
            &[(
                "crates/core/src/mac.rs",
                "macro_rules! m { ($($t:tt)*) => { #[$($t)*] mod x; }; }\nm! { path = \"x.txt\" }\n",
            )],
            "crates/core/src/mac.rs",
            "pulls in other source",
        ),
        (
            "macro-kv-attr",
            &[(
                "crates/core/src/mac_kv.rs",
                "macro_rules! m { ($k:ident, $p:literal) => { #[$k = $p] mod x; }; }\nm!(path, \"x.txt\");\n",
            )],
            "crates/core/src/mac_kv.rs",
            "pulls in other source",
        ),
        (
            "macro-two-level-meta",
            &[(
                "crates/simd/src/mac_meta.rs",
                "macro_rules! n { ($m:meta) => { #[$m] mod x; }; }\nmacro_rules! m { ($k:ident $v:literal) => { n!{$k = $v} }; }\nm!(path \"x.txt\");\n",
            )],
            "crates/simd/src/mac_meta.rs",
            "pulls in other source",
        ),
        (
            "macro-cfg-attr-meta",
            &[(
                "crates/simd/src/mac_cfg_meta.rs",
                "macro_rules! n { ($m:meta) => { #[cfg_attr(all(), $m)] mod x; }; }\nmacro_rules! m { ($k:ident $v:literal) => { n!{$k = $v} }; }\nm!(path \"x.txt\");\n",
            )],
            "crates/simd/src/mac_cfg_meta.rs",
            "pulls in other source",
        ),
        (
            "arch-path-attribute",
            &[(
                "crates/simd/src/arch/x86.rs",
                "#[path = \"../../../x.txt\"] mod x;\n",
            )],
            "crates/simd/src/arch/x86.rs",
            "pulls in other source",
        ),
        // Targets and build scripts Cargo resolves outside the files read.
        (
            "bin-outside-the-workspace",
            &[
                (
                    core,
                    concat!(
                        core_package!(),
                        "\n[lints]\nworkspace = true\n",
                        "\n[[bin]]\nname = \"esc\"\npath = \"../../../escape.rs\"\n"
                    ),
                ),
                ("../escape.rs", outside),
            ],
            core,
            not_rs,
        ),
        (
            "bin-in-target",
            &[
                (
                    core,
                    concat!(
                        core_package!(),
                        "\n[lints]\nworkspace = true\n",
                        "\n[[bin]]\nname = \"gen\"\npath = \"../../target/gen.rs\"\n"
                    ),
                ),
                ("target/gen.rs", outside),
            ],
            core,
            not_rs,
        ),
        (
            "test-in-git",
            &[(
                core,
                concat!(
                    core_package!(),
                    "\n[lints]\nworkspace = true\n",
                    "\n[[test]]\nname = \"hook\"\npath = \"../../.git/hooks/x.rs\"\n"
                ),
            )],
            core,
            not_rs,
        ),
        (
            "example-missing",
            &[(
                core,
                concat!(
                    core_package!(),
                    "\n[lints]\nworkspace = true\n",
                    "\n[[example]]\nname = \"none\"\npath = \"examples/none.rs\"\n"
                ),
            )],
            core,
            not_rs,
        ),
        (
            "build-script-outside",
            &[
                (
                    core,
                    concat!(
                        core_package!(),
                        "build = \"../../../escape.rs\"\n\n[lints]\nworkspace = true\n"
                    ),
                ),
                ("../escape.rs", outside),
            ],
            core,
            not_rs,
        ),
        (
            "build-script-not-rs",
            &[
                (
                    core,
                    concat!(
                        core_package!(),
                        "build = \"build.txt\"\n\n[lints]\nworkspace = true\n"
                    ),
                ),
                ("crates/core/build.txt", outside),
            ],
            core,
            not_rs,
        ),
        (
            "lib-not-rs",
            &[
                (
                    core,
                    concat!(
                        core_package!(),
                        "\n[lib]\npath = \"src/lib.txt\"\n\n[lints]\nworkspace = true\n"
                    ),
                ),
                ("crates/core/src/lib.txt", "pub fn f() { unsafe {} }\n"),
            ],
            core,
            not_rs,
        ),
        (
            "bench-rooted-in-arch",
            &[(
                core,
                concat!(
                    core_package!(),
                    "\n[lints]\nworkspace = true\n",
                    "\n[[bench]]\nname = \"a\"\npath = \"../simd/src/arch/mod.rs\"\n"
                ),
            )],
            core,
            "has its crate root in crates/simd/src/arch",
        ),
        (
            "example-rooted-in-the-workspace-root",
            &[
                (
                    core,
                    concat!(
                        core_package!(),
                        "\n[lints]\nworkspace = true\n",
                        "\n[[example]]\nname = \"ex\"\npath = \"../../ex.rs\"\n"
                    ),
                ),
                ("ex.rs", "fn main() {}\n"),
            ],
            core,
            "has its crate root in the workspace root",
        ),
        (
            "dependency-outside-the-workspace",
            &[
                (
                    core,
                    concat!(
                        core_package!(),
                        "\n[lints]\nworkspace = true\n",
                        "\n[dependencies]\next = { path = \"../../../ext\" }\n"
                    ),
                ),
                (
                    "../ext/Cargo.toml",
                    "[package]\nname = \"ext\"\nedition = \"2024\"\n\n[lib]\npath = \"lib.rs\"\n",
                ),
                ("../ext/lib.rs", "pub fn f() { unsafe {} }\n"),
            ],
            core,
            "not one of the workspace's packages",
        ),
        (
            "member-outside-the-workspace",
            &[
                (
                    "Cargo.toml",
                    concat!(
                        "[workspace]\nresolver = \"3\"\n",
                        "members = [\"crates/core\", \"crates/simd\", \"../outer\"]\n",
                        "\n[workspace.lints.rust]\nunsafe_code = \"forbid\"\nmissing_docs = \"warn\"\n",
                        "\n[workspace.lints.clippy]\nall = { level = \"warn\", priority = -1 }\n"
                    ),
                ),
                (
                    "../outer/Cargo.toml",
                    concat!(
                        "[package]\nname = \"outer\"\nedition = \"2024\"\nworkspace = \"../ws\"\n",
                        "\n[lints]\nworkspace = true\n"
                    ),
                ),
                ("../outer/src/lib.rs", "pub fn f() { unsafe {} }\n"),
            ],
            "../outer/Cargo.toml",
            "a package whose manifest is outside the walked tree",
        ),
        // Lint tables a line-by-line reading misses: the text
        // "[lints]\nworkspace = true" in a string, the real table spelled
        // with quoted keys, spaces, dotted keys or inline tables.
        (
            "quoted-header-override",
            &[(
                core,
                concat!(
                    core_package!(),
                    "description = \"\"\"\n[lints]\nworkspace = true\n\"\"\"\n",
                    "\n[ \"lints\" . rust ] # the crate's own\nunsafe_code = \"allow\"\n"
                ),
            )],
            core,
            not_inherited,
        ),
        (
            "spaced-header-override",
            &[(
                core,
                concat!(
                    core_package!(),
                    "description = '''\n[lints]\nworkspace = true\n'''\n",
                    "\n[ lints.rust ]\nunsafe_code = \"allow\"\n"
                ),
            )],
            core,
            not_inherited,
        ),
        (
            "dotted-key-override",
            &[(
                core,
                concat!(
                    "lints.rust.unsafe_code = \"allow\"\n",
                    core_package!(),
                    "description = '''\n[lints]\nworkspace = true\n'''\n"
                ),
            )],
            core,
            not_inherited,
        ),
        (
            "inline-table-override",
            &[(
                core,
                concat!(
                    "lints = { rust = { unsafe_code = \"allow\" } }\n",
                    core_package!(),
                    "description = '''\n[lints]\nworkspace = true\n'''\n"
                ),
            )],
            core,
            not_inherited,
        ),
        (
            "dotted-key-under-package",
            &[(core, concat!(core_package!(), "lints.workspace = true\n"))],
            core,
            not_inherited,
        ),
        (
            "workspace-false",
            &[(
                core,
                concat!(core_package!(), "\n[lints]\nworkspace = false\n"),
            )],
            core,
            not_inherited,
        ),
        (
            "lint-table-only-in-a-string",
            &[(
                core,
                concat!(
                    core_package!(),
                    "description = '''\n[lints]\nworkspace = true\n'''\n"
                ),
            )],
            core,
            not_inherited,
        ),
        (
            "simd-quoted-allow",
            &[(
                simd,
                concat!(
                    simd_package!(),
                    "\n[lints.rust]\n\"unsafe_code\" = \"allow\"\nmissing_docs = \"warn\"\n",
                    "\n[lints.clippy]\nall = { level = \"warn\", priority = -1 }\n"
                ),
            )],
            simd,
            not_denied,
        ),
        (
            "simd-level-table",
            &[(
                simd,
                concat!(
                    simd_package!(),
                    "\n[lints.rust]\nunsafe_code = { level = \"allow\", priority = 9 }\n",
                    "missing_docs = \"warn\"\n",
                    "\n[lints.clippy]\nall = { level = \"warn\", priority = -1 }\n"
                ),
            )],
            simd,
            not_denied,
        ),
        (
            "simd-dashed-second-name",
            &[(
                simd,
                concat!(
                    simd_package!(),
                    "\n[lints.rust]\nunsafe_code = \"deny\"\nunsafe-code = \"allow\"\n",
                    "missing_docs = \"warn\"\n",
                    "\n[lints.clippy]\nall = { level = \"warn\", priority = -1 }\n"
                ),
            )],
            simd,
            not_denied,
        ),
        (
            "workspace-quoted-allow",
            &[(
                "Cargo.toml",
                concat!(
                    workspace!(),
                    "\n[workspace.lints.rust]\n\"unsafe_code\" = \"allow\"\nmissing_docs = \"warn\"\n",
                    "\n[workspace.lints.clippy]\nall = { level = \"warn\", priority = -1 }\n"
                ),
            )],
            "Cargo.toml",
            not_forbidden,
        ),
        (
            "workspace-dashed-second-name",
            &[(
                "Cargo.toml",
                concat!(
                    workspace!(),
                    "\n[workspace.lints.rust]\nunsafe_code = \"forbid\"\n",
                    "\"unsafe-code\" = \"allow\"\nmissing_docs = \"warn\"\n",
                    "\n[workspace.lints.clippy]\nall = { level = \"warn\", priority = -1 }\n"
                ),
            )],
            "Cargo.toml",
            not_forbidden,
        ),
        (
            "profile-rustflags",
            &[(
                "Cargo.toml",
                concat!(
                    "cargo-features = [\"profile-rustflags\"]\n\n",
                    workspace!(),
                    "\n[workspace.lints.rust]\nunsafe_code = \"forbid\"\nmissing_docs = \"warn\"\n",
                    "\n[workspace.lints.clippy]\nall = { level = \"warn\", priority = -1 }\n",
                    "\n[profile.dev]\n\"rust\x5cu0066lags\" = [\"-A\", \"unsafe_code\"]\n"
                ),
            )],
            "Cargo.toml",
            "sets rustflags",
        ),
        // What the parser does not know, it refuses.
        (
            "unknown-toml",
            &[(
                core,
                concat!(
                    core_package!(),
                    "\n[lints]\nworkspace = true\n",
                    "\n[package.metadata]\nwhen = 1979-05-27\n"
                ),
            )],
            core,
            unreadable,
        ),
        (
            "broken-toml",
            &[(core, "[package\nname = \"fx-core\"\n")],
            core,
            unreadable,
        ),
        // Cargo configuration in any spelling.
        (
            "config-rustflags",
            &[(
                ".cargo/config.toml",
                "[build]\nrustflags = [\"-A\", \"unsafe_code\"]\n",
            )],
            ".cargo/config.toml",
            flags,
        ),
        (
            "config-escaped-key",
            &[(
                ".cargo/config.toml",
                "[target.'cfg(all())']\n\"rust\x5cu0066lags\" = [\"-A\", \"unsafe\x5cu005fcode\"]\n",
            )],
            ".cargo/config.toml",
            flags,
        ),
        (
            "config-dotted-cap-lints",
            &[(
                "crates/core/.cargo/config.toml",
                "build . 'rustflags' = [ # many lines\n  \"--cap-lints=allow\",\n]\n",
            )],
            "crates/core/.cargo/config.toml",
            flags,
        ),
        (
            "config-wrapper",
            &[(".cargo/config.toml", "build = { rustc-wrapper = \"w\" }\n")],
            ".cargo/config.toml",
            flags,
        ),
        (
            "config-include",
            &[(".cargo/config.toml", "include = \"more.toml\"\n")],
            ".cargo/config.toml",
            flags,
        ),
        (
            "config-without-extension",
            &[(".cargo/config", "[build]\nrustflags = []\n")],
            ".cargo/config",
            flags,
        ),
        (
            "config-unreadable",
            &[(".cargo/config.toml", "[build\nrustflags = []\n")],
            ".cargo/config.toml",
            unreadable,
        ),
        // Dependency override directives (`[patch]` and `[replace]`) and
        // external nodes in `resolve.nodes`.
        (
            "workspace-patch-header",
            &[
                (
                    "Cargo.toml",
                    concat!(
                        workspace!(),
                        "\n[workspace.lints.rust]\nunsafe_code = \"forbid\"\nmissing_docs = \"warn\"\n",
                        "\n[workspace.lints.clippy]\nall = { level = \"warn\", priority = -1 }\n",
                        "\n[patch.crates-io]\next = { path = \"../ext\" }\n"
                    ),
                ),
                (
                    "../ext/Cargo.toml",
                    "[package]\nname = \"ext\"\nedition = \"2024\"\n\n[lib]\npath = \"lib.rs\"\n",
                ),
                ("../ext/lib.rs", "pub fn f() {}\n"),
            ],
            "Cargo.toml",
            "uses [patch]",
        ),
        (
            "crate-patch-dotted",
            &[
                (
                    core,
                    concat!(
                        "patch.crates-io.ext = { path = \"../../../ext\" }\n\n",
                        core_package!(),
                        "\n[lints]\nworkspace = true\n"
                    ),
                ),
                (
                    "../ext/Cargo.toml",
                    "[package]\nname = \"ext\"\nedition = \"2024\"\n\n[lib]\npath = \"lib.rs\"\n",
                ),
                ("../ext/lib.rs", "pub fn f() {}\n"),
            ],
            core,
            "uses [patch]",
        ),
        (
            "workspace-patch-escaped-key",
            &[(
                "Cargo.toml",
                concat!(
                    workspace!(),
                    "\n[workspace.lints.rust]\nunsafe_code = \"forbid\"\nmissing_docs = \"warn\"\n",
                    "\n[workspace.lints.clippy]\nall = { level = \"warn\", priority = -1 }\n",
                    "\n[\"p\x5cu0061tch\".crates-io]\next = { path = \"../ext\" }\n"
                ),
            )],
            "Cargo.toml",
            "uses [patch]",
        ),
        (
            "workspace-replace-header",
            &[(
                "Cargo.toml",
                concat!(
                    workspace!(),
                    "\n[workspace.lints.rust]\nunsafe_code = \"forbid\"\nmissing_docs = \"warn\"\n",
                    "\n[workspace.lints.clippy]\nall = { level = \"warn\", priority = -1 }\n",
                    "\n[replace]\n\"ext:0.1.0\" = { path = \"../ext\" }\n"
                ),
            )],
            "Cargo.toml",
            "uses [replace]",
        ),
        (
            "crate-replace-inline",
            &[(
                core,
                concat!(
                    "replace = { \"ext:0.1.0\" = { path = \"../../../ext\" } }\n\n",
                    core_package!(),
                    "\n[lints]\nworkspace = true\n"
                ),
            )],
            core,
            "uses [replace]",
        ),
        (
            "resolved-node-outside-the-workspace",
            &[
                (
                    core,
                    concat!(
                        core_package!(),
                        "\n[lints]\nworkspace = true\n",
                        "\n[dependencies]\next = { path = \"../../../ext\" }\n"
                    ),
                ),
                (
                    "../ext/Cargo.toml",
                    "[package]\nname = \"ext\"\nedition = \"2024\"\n\n[lib]\npath = \"lib.rs\"\n",
                ),
                ("../ext/lib.rs", "pub fn f() {}\n"),
            ],
            "Cargo.toml",
            "is outside the workspace",
        ),
    ];
    let mut missed = Vec::new();
    for (case, changes, file, why) in cases {
        let ws = fixture(&group, case, changes);
        let (found, bad) = violations(&ws);
        assert!(
            found.rust.iter().all(|f| !f.starts_with(ws.join("target"))),
            "{case}"
        );
        let at =
            std::fs::canonicalize(ws.join(file)).unwrap_or_else(|e| panic!("{case}: {file}: {e}"));
        if !bad
            .iter()
            .any(|b| b.starts_with(&format!("{}:", at.display())) && b.contains(why))
        {
            missed.push(format!("{case}: {file} ({why}) was not caught: {bad:#?}"));
        }
    }
    assert!(missed.is_empty(), "{missed:#?}");
    std::fs::remove_dir_all(&group).unwrap_or_else(|e| panic!("{}: {e}", group.display()));
}

/// The parser on its own: what it reads, and what it refuses.
#[test]
fn the_toml_parser_reads_toml_exactly() {
    let doc = toml::parse(concat!(
        "a.\"b\" . 'c' = 1 # comment\n",
        "s = \"\x5ct\x5cu00e9\x5cU0001F600\"\n",
        "m = \"\"\"\nx\x5c\n   y\"\"\"\"\n",
        "l = '''\n\x5cn'''\n",
        "n = [ 0x1f, 0o7, -1_000, +2, 1.5e3, inf, true, ]\n",
        "[[t]]\nk = 1\n[[t]]\nk = 2\n[t.u]\nv = 3\n",
    ));
    assert!(doc.is_ok(), "{doc:?}");
    let at = |keys: &[&str]| doc.as_ref().ok().and_then(|d| d.at(keys)).cloned();
    assert!(matches!(at(&["a", "b", "c"]), Some(toml::Value::Int(1))));
    assert!(matches!(at(&["s"]), Some(toml::Value::Str(s)) if s == "\t\u{e9}\u{1f600}"));
    assert!(matches!(at(&["m"]), Some(toml::Value::Str(s)) if s == "xy\""));
    assert!(matches!(at(&["l"]), Some(toml::Value::Str(s)) if s == "\x5cn"));
    assert!(matches!(at(&["n"]), Some(toml::Value::Array(v)) if v.len() == 7));
    assert!(matches!(at(&["t"]), Some(toml::Value::Tables(v)) if v.len() == 2));
    for bad in [
        "a = 1\na = 2\n",
        "a.b = 1\na = 2\n",
        "[a]\n[a]\n",
        "a = { b = 1 }\na.c = 2\n",
        "[a]\nb.c = 1\n[a.b]\n",
        "a = [1]\n[[a]]\n",
        "a = 1 b = 2\n",
        "a = \"x\n",
        "a = \"\x5cq\"\n",
        "a = 1979-05-27T07:32:00Z\n",
        "a = 07\n",
        "a = -0o7\n",
        "a = 1__0\n",
        "a = { b = 1, }\n",
        "a = { b = 1,\n c = 2 }\n",
        "a = 1\r\n\rb = 2\n",
        "[[a] ]\n",
        "\"\"\"a\"\"\" = 1\n",
    ] {
        assert!(toml::parse(bad).is_err(), "{bad:?} was read");
    }
}
