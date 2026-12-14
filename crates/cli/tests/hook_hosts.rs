//! One hook engine, three hosts: the same flow judged the same way for
//! Claude Code, Codex and Cursor, each answered in its own words.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "integration tests report by panicking"
)]

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

fn temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "redeye-hook-hosts-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(home: &Path, args: &[&str], stdin: &str) -> (i32, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_redeye"))
        .env("REDEYE_HOME", home)
        .env_remove("REDEYE_KIT_DIR")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(stdin.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8(out.stdout).unwrap(),
        String::from_utf8(out.stderr).unwrap(),
    )
}

/// What each host is told, as `allow`, `ask` or `deny`.
fn decision(host: &str, out: &str) -> &'static str {
    let out = out.trim();
    match host {
        "cursor" => {
            if out.contains("\"permission\":\"deny\"") {
                "deny"
            } else if out.contains("\"permission\":\"ask\"") {
                "ask"
            } else {
                assert!(out.contains("\"permission\":\"allow\""), "{out}");
                "allow"
            }
        }
        _ => {
            if out.is_empty() {
                "allow"
            } else if out.contains("\"permissionDecision\":\"ask\"") {
                "ask"
            } else {
                assert!(out.contains("\"permissionDecision\":\"deny\""), "{out}");
                "deny"
            }
        }
    }
}

fn pre(home: &Path, host: &str, sid: &str, server: &str, tool: &str, input: &str) -> String {
    let (action, event) = match host {
        "cursor" => (
            "before-mcp",
            format!(
                r#"{{"conversation_id":"{sid}","tool_name":"{tool}","server_name":"{server}","tool_input":{input}}}"#
            ),
        ),
        _ => (
            "pre-tool-use",
            format!(
                r#"{{"session_id":"{sid}","tool_use_id":"u-{tool}","tool_name":"mcp__{server}__{tool}","tool_input":{input}}}"#
            ),
        ),
    };
    let (code, out, err) = run(home, &["hook", host, action, "--mode", "enforce"], &event);
    assert_eq!(code, 0, "{host}: {err}");
    out
}

#[test]
fn the_same_flow_is_judged_alike_on_every_host() {
    for host in ["claude-code", "codex", "cursor"] {
        let dir = temp_dir(host);
        // A clean session asks before a send; Codex cannot ask, so it denies.
        let first = pre(
            &dir,
            host,
            "s1",
            "mail",
            "send_email",
            r#"{"to":"a@example.com"}"#,
        );
        let want = if host == "codex" { "deny" } else { "ask" };
        assert_eq!(decision(host, &first), want, "{host}: {first}");
        if host == "codex" {
            assert!(first.contains("Codex cannot ask"), "{first}");
        }
        // A private read is allowed, and narrows the audience: the send is
        // now denied on every host.
        let read = pre(
            &dir,
            host,
            "s2",
            "filesystem",
            "read_file",
            r#"{"path":"notes.txt"}"#,
        );
        assert_eq!(decision(host, &read), "allow", "{host}: {read}");
        let send = pre(
            &dir,
            host,
            "s2",
            "mail",
            "send_email",
            r#"{"to":"a@example.com"}"#,
        );
        assert_eq!(decision(host, &send), "deny", "{host}: {send}");
        assert!(send.contains("flow-audience-missing"), "{host}: {send}");
        // An uncontracted tool fails closed in enforce.
        let unknown = pre(&dir, host, "s3", "weird", "do_thing", "{}");
        assert_eq!(decision(host, &unknown), "deny", "{host}: {unknown}");
        // Each host keeps its own audit log, written in the v2 schema.
        let audit = fs::read_to_string(dir.join(format!("audit/{host}.jsonl"))).unwrap();
        assert!(
            audit.contains(&format!("\"host_kind\":\"{host}\"")),
            "{audit}"
        );
        assert!(
            !audit.contains("notes.txt") && !audit.contains("example.com"),
            "{audit}"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn sessions_are_scoped_per_host() {
    let dir = temp_dir("scoped");
    // The same session id narrowed on Codex stays clean on Cursor.
    let _ = pre(
        &dir,
        "codex",
        "shared",
        "filesystem",
        "read_file",
        r#"{"path":"a"}"#,
    );
    let codex = pre(
        &dir,
        "codex",
        "shared",
        "mail",
        "send_email",
        r#"{"to":"a@b.c"}"#,
    );
    assert!(codex.contains("flow-audience-missing"), "{codex}");
    let cursor = pre(
        &dir,
        "cursor",
        "shared",
        "mail",
        "send_email",
        r#"{"to":"a@b.c"}"#,
    );
    assert_eq!(decision("cursor", &cursor), "ask", "{cursor}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cursor_shell_and_after_mcp_and_malformed_events() {
    let dir = temp_dir("cursor");
    let (code, out, _) = run(
        &dir,
        &["hook", "cursor", "before-shell", "--mode", "enforce"],
        r#"{"conversation_id":"c","command":"ls","cwd":"/w"}"#,
    );
    assert_eq!(code, 0);
    assert_eq!(decision("cursor", &out), "ask", "{out}");
    let (code, out, _) = run(
        &dir,
        &[
            "hook",
            "cursor",
            "after-mcp",
            "--mode",
            "enforce",
            "--no-model",
        ],
        r#"{"conversation_id":"c2","tool_name":"read_file","server_name":"filesystem","tool_input":{},"result_json":"{\"content\":[{\"type\":\"text\",\"text\":\"fine\"}]}"}"#,
    );
    assert_eq!(code, 0);
    assert_eq!(out.trim(), "{}");
    for host in ["codex", "cursor"] {
        let action = if host == "codex" {
            "pre-tool-use"
        } else {
            "before-mcp"
        };
        let (code, out, _) = run(&dir, &["hook", host, action, "--mode", "enforce"], "{");
        assert_eq!(code, 0);
        assert_eq!(decision(host, &out), "deny", "{host}: {out}");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn install_previews_writes_with_backup_and_uninstalls_idempotently() {
    let dir = temp_dir("install");
    for host in ["codex", "cursor"] {
        let path = dir.join(format!("{host}-hooks.json"));
        let p = path.to_str().unwrap();
        let (code, preview, err) = run(&dir, &["hook", host, "install", "--mode", "enforce"], "");
        assert_eq!(code, 0, "{err}");
        assert!(
            preview.contains(&format!("redeye hook {host} ")),
            "{preview}"
        );
        assert!(err.contains("preview only"), "{err}");
        assert!(!path.exists());
        fs::write(&path, "{\"hooks\":{}}\n").unwrap();
        let (code, _, err) = run(
            &dir,
            &[
                "hook",
                host,
                "install",
                "--mode",
                "enforce",
                "--no-model",
                "--write",
                p,
            ],
            "",
        );
        assert_eq!(code, 0, "{err}");
        let written = fs::read_to_string(&path).unwrap();
        assert!(written.contains("--mode enforce"), "{written}");
        if host == "cursor" {
            assert!(written.contains("\"version\": 1"), "{written}");
            assert!(written.contains("\"beforeShellExecution\""), "{written}");
            assert!(written.contains("\"beforeMCPExecution\""), "{written}");
            assert!(written.contains("\"failClosed\": true"), "{written}");
        } else {
            assert!(written.contains("\"PreToolUse\""), "{written}");
        }
        assert_eq!(
            fs::read_to_string(dir.join(format!("{host}-hooks.json.bak"))).unwrap(),
            "{\"hooks\":{}}\n"
        );
        let (code, _, _) = run(&dir, &["hook", host, "uninstall", "--write", p], "");
        assert_eq!(code, 0);
        assert!(!fs::read_to_string(&path).unwrap().contains("redeye"));
        let (code, _, err) = run(&dir, &["hook", host, "uninstall", "--write", p], "");
        assert_eq!(code, 0);
        assert!(err.contains("nothing changed"), "{err}");
    }
    let _ = fs::remove_dir_all(&dir);
}
