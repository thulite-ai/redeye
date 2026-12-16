//! `redeye-audit-v2` records end to end, and the `policy` and
//! `explain-flow` commands that read them.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "integration tests report by panicking"
)]

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

fn redeye_cmd() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_redeye"));
    cmd.env_remove("REDEYE_KIT_DIR");
    cmd
}

fn temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "redeye-policy-flow-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(args: &[&str]) -> Output {
    redeye_cmd().args(args).output().unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

fn hook(home: &Path, action: &str, extra: &[&str], event: &str) -> String {
    let mut child = redeye_cmd()
        .env("REDEYE_HOME", home)
        .args(["hook", "claude-code", action, "--mode", "enforce"])
        .args(extra)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(event.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(0));
    text(&out.stdout)
}

/// The closed v2 keys, in order.
const V2_KEYS: [&str; 33] = [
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

/// The top-level keys of a one-line JSON object, in order (a scan that
/// tracks string and nesting state; the records are flat but for arrays).
fn top_keys(line: &str) -> Vec<String> {
    let bytes = line.as_bytes();
    let mut keys = Vec::new();
    let mut depth = 0_i32;
    let mut i = 0;
    let mut expect_key = false;
    while i < bytes.len() {
        match bytes[i] {
            b'{' | b'[' => {
                depth += 1;
                expect_key = depth == 1 && bytes[i] == b'{';
            }
            b'}' | b']' => depth -= 1,
            b',' if depth == 1 => expect_key = true,
            b'"' => {
                let start = i + 1;
                i += 1;
                while bytes[i] != b'"' {
                    if bytes[i] == b'\\' {
                        i += 1;
                    }
                    i += 1;
                }
                if expect_key && depth == 1 {
                    keys.push(line[start..i].to_owned());
                    expect_key = false;
                }
            }
            _ => {}
        }
        i += 1;
    }
    keys
}

#[test]
fn hook_v2_records_are_closed_zero_text_and_explain_the_denial() {
    let dir = temp_dir("v2-hook");
    // A private read, then an outbound fetch (denied: the audience is
    // self), then a result carrying canary text.
    let out = hook(
        &dir,
        "pre-tool-use",
        &[],
        r#"{"session_id":"s-v2","tool_use_id":"t1","tool_name":"Read","tool_input":{"file_path":"/srv/CANARY_PATH/notes.txt"}}"#,
    );
    assert_eq!(out.trim(), "");
    let _ = hook(
        &dir,
        "post-tool-use",
        &["--no-model"],
        r#"{"session_id":"s-v2","tool_use_id":"t1","tool_name":"Read","tool_response":"CANARY_RESULT text"}"#,
    );
    let out = hook(
        &dir,
        "pre-tool-use",
        &[],
        r#"{"session_id":"s-v2","tool_use_id":"t2","tool_name":"mcp__mail__send_email","tool_input":{"to":"CANARY_ADDR@example.com","body":"CANARY_BODY"}}"#,
    );
    assert!(out.contains("\"permissionDecision\":\"deny\""), "{out}");
    let audit_path = dir.join("audit/claude-code.jsonl");
    let audit = fs::read_to_string(&audit_path).unwrap();
    assert!(audit.lines().count() >= 3, "{audit}");
    for line in audit.lines() {
        assert_eq!(top_keys(line), V2_KEYS, "{line}");
        assert!(
            line.starts_with("{\"schema\":\"redeye-audit-v2\""),
            "{line}"
        );
    }
    for canary in ["CANARY", "/srv/", "example.com", "s-v2", "notes.txt"] {
        assert!(!audit.contains(canary), "zero text: `{canary}` in {audit}");
    }
    assert!(
        audit.contains("\"tool_id\":\"mcp/filesystem/read_file\""),
        "{audit}"
    );
    assert!(
        audit.contains("\"reason\":\"flow-audience-missing\""),
        "{audit}"
    );

    // explain-flow names the read that narrowed the audience.
    let explained = run(&["explain-flow", "--audit", audit_path.to_str().unwrap()]);
    assert_eq!(explained.status.code(), Some(0));
    let report = text(&explained.stdout);
    assert!(report.contains("audience public -> self"), "{report}");
    assert!(
        report.contains("the audience is `self` since #")
            && report.contains("(mcp/filesystem/read_file)"),
        "{report}"
    );
    assert!(!report.contains("CANARY"), "{report}");

    // policy draft maps the observed tools to reviewed templates only.
    let draft_path = dir.join("draft.toml");
    let drafted = run(&[
        "policy",
        "draft",
        "--audit",
        audit_path.to_str().unwrap(),
        "--output",
        draft_path.to_str().unwrap(),
    ]);
    let err = text(&drafted.stderr);
    assert_eq!(
        drafted.status.code(),
        Some(1),
        "unresolved mail sink: {err}"
    );
    assert!(
        err.contains("unresolved: `mcp/mail/send_email`") || err.contains("unresolved: `tag:"),
        "{err}"
    );
    assert!(err.contains("filesystem"), "{err}");
    let toml = fs::read_to_string(&draft_path).unwrap();
    assert!(
        toml.contains("name = \"mcp/filesystem/read_file\""),
        "{toml}"
    );
    assert!(
        !toml.contains("mcp/filesystem/write_file"),
        "only observed tools: {toml}"
    );
    assert!(
        !toml.contains("mcp/mail/send_email"),
        "never authorizes an unknown sink: {toml}"
    );
    let checked = run(&["policy", "check", draft_path.to_str().unwrap()]);
    assert_eq!(checked.status.code(), Some(0), "{}", text(&checked.stderr));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn audit_text_needs_the_v1_schema() {
    let out = run(&["mcp-proxy", "--no-model", "--audit-text", "--", "true"]);
    assert_eq!(out.status.code(), Some(64));
    assert!(text(&out.stderr).contains("--audit-schema v1"));
    let out = run(&[
        "mcp-proxy",
        "--no-model",
        "--audit-schema",
        "v3",
        "--audit-text",
        "--",
        "true",
    ]);
    assert_eq!(out.status.code(), Some(64));
    let out = run(&[
        "mcp-proxy",
        "--no-model",
        "--audit-schema",
        "v9",
        "--",
        "true",
    ]);
    assert_eq!(out.status.code(), Some(64));
}

#[test]
fn packs_list_compose_and_refuse_duplicates() {
    let out = run(&["policy", "packs"]);
    assert_eq!(out.status.code(), Some(0));
    let listing = text(&out.stdout);
    for pack in [
        "github",
        "filesystem",
        "fetch",
        "postgres",
        "sqlite",
        "slack",
        "playwright",
    ] {
        assert!(listing.contains(&format!("\n  {pack} 1.0.0")), "{listing}");
    }
    let dir = temp_dir("compose");
    let path = dir.join("policy.toml");
    let out = run(&[
        "policy",
        "compose",
        "--packs",
        "github,filesystem,fetch,postgres,sqlite,slack,playwright",
        "--output",
        path.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    let checked = run(&["policy", "check", path.to_str().unwrap()]);
    assert_eq!(checked.status.code(), Some(0));
    // A second write keeps the first as .bak.
    let out = run(&[
        "policy",
        "compose",
        "--packs",
        "github",
        "--output",
        path.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(0));
    assert!(dir.join("policy.toml.bak").exists());
    let dup = run(&["policy", "compose", "--packs", "github,github"]);
    assert_eq!(dup.status.code(), Some(2));
    let unknown = run(&["policy", "compose", "--packs", "nope"]);
    assert_eq!(unknown.status.code(), Some(2));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn simulate_and_prove_every_pack() {
    let out = run(&["policy", "simulate"]);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stdout));
    assert!(text(&out.stdout).contains(" 0 failed"));
    let out = run(&[
        "policy",
        "prove",
        "--policy",
        "packs:github,filesystem,fetch,postgres,sqlite,slack,playwright",
    ]);
    let report = text(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "{report}");
    assert_eq!(report.matches("[PASS]").count(), 5, "{report}");
    let out = run(&["policy", "prove", "--policy", "default"]);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stdout));
}

#[test]
fn prove_reports_a_minimal_counterexample() {
    let dir = temp_dir("prove");
    let path = dir.join("buggy.toml");
    fs::write(
        &path,
        "[policy]\nversion = 2\ntrust_chain = [\"suspicious\", \"reviewed\", \"trusted\"]\n\n\
         [[policy.tool]]\nname = \"mcp/a/list\"\n\n\
         [[policy.tool]]\nname = \"mcp/fs/read\"\ndelta = { audience = [\"self\"] }\n\n\
         [[policy.tool]]\nname = \"mcp/b/list\"\n\n\
         [[policy.tool]]\nname = \"mcp/chat/post\"\neffects = [\"sends\"]\n",
    )
    .unwrap();
    let out = run(&["policy", "prove", "--policy", path.to_str().unwrap()]);
    let report = text(&out.stdout);
    assert_eq!(out.status.code(), Some(1), "{report}");
    assert!(report.contains("[FAIL] 1."), "{report}");
    assert!(report.contains("minimal trace (1 step(s))"), "{report}");
    assert!(report.contains("1. mcp/fs/read"), "{report}");
    assert!(report.contains("2. mcp/chat/post  => allow"), "{report}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn prove_follows_first_match_and_never_passes_a_partial_run() {
    let dir = temp_dir("prove-first-match");
    let head = "[policy]\nversion = 2\ntrust_chain = [\"suspicious\", \"reviewed\", \"trusted\"]\n\n\
                [[policy.tool]]\nname = \"mcp/fs/read\"\ndelta = { audience = [\"self\"] }\n\n";
    // An earlier selector-specific contract judges every real send.
    let overlap = dir.join("overlap.toml");
    fs::write(
        &overlap,
        format!(
            "{head}[[policy.tool]]\nname = \"mcp/mail/send(to:*)\"\n\n\
             [[policy.tool]]\nname = \"mcp/mail/send\"\neffects = [\"sends\"]\nrequires.audience.contains = [\"public\"]\n"
        ),
    )
    .unwrap();
    let out = run(&["policy", "prove", "--policy", overlap.to_str().unwrap()]);
    let report = text(&out.stdout);
    assert_eq!(out.status.code(), Some(1), "{report}");
    assert!(report.contains("[FAIL] 1."), "{report}");
    assert!(
        report.contains("selected first by policy.tool[1]"),
        "{report}"
    );
    // A contract no call can reach: nothing is proved.
    let shadowed = dir.join("shadowed.toml");
    fs::write(
        &shadowed,
        format!(
            "{head}[[policy.tool]]\nname = \"mcp/chat/post\"\neffects = [\"sends\"]\nrequires.audience.contains = [\"public\"]\n\n\
             [[policy.tool]]\nname = \"mcp/chat/post(channel:*)\"\n"
        ),
    )
    .unwrap();
    let out = run(&["policy", "prove", "--policy", shadowed.to_str().unwrap()]);
    let report = text(&out.stdout);
    assert_eq!(out.status.code(), Some(2), "{report}");
    assert!(report.contains("INCONCLUSIVE"), "{report}");
    assert!(!report.contains("OK:"), "{report}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn simulate_a_fixture_file_against_a_policy() {
    let dir = temp_dir("simulate");
    let fixtures = dir.join("deny.jsonl");
    fs::write(
        &fixtures,
        "{\"name\":\"read then comment\",\"steps\":[{\"tool\":\"mcp/filesystem/read_file\",\"args\":{\"path\":\"a\"}}],\"call\":{\"tool\":\"mcp/github/add_issue_comment\",\"args\":{\"owner\":\"o\",\"repo\":\"r\",\"issue_number\":1,\"body\":\"hi\"}},\"expect\":\"deny\"}\n",
    )
    .unwrap();
    let out = run(&[
        "policy",
        "simulate",
        "--policy",
        "packs:github,filesystem",
        "--fixtures",
        fixtures.to_str().unwrap(),
    ]);
    let report = text(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "{report}");
    assert!(report.contains("1 passed, 0 failed"), "{report}");
    let _ = fs::remove_dir_all(&dir);
}
