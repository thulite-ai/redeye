//! End-to-end CLI integration tests for v0.5.0 control/smuggling, allowed-scope,
//! scanner-suppression, and post-compaction guards (every test uses an isolated
//! `REDEYE_HOME` temp directory).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "integration tests report failures by panicking"
)]

use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};

fn run_redeye(redeye_home: &Path, args: &[&str], stdin_payload: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_redeye"))
        .env("REDEYE_HOME", redeye_home)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn redeye");
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        stdin
            .write_all(stdin_payload.as_bytes())
            .expect("write stdin");
    }
    child.wait_with_output().expect("wait redeye")
}

fn fresh_home(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "redeye-v050-int-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[allow(
    clippy::too_many_lines,
    reason = "end-to-end pre-compact enforce lifecycle test"
)]
#[test]
fn pre_compact_enforce_refuses_deleted_state_missing_session_id_and_unwritable_audit() {
    let home = fresh_home("pre-compact");
    let sid = "sess-pre-compact-strict";

    // 1. Initialize and taint the session via a PostToolUse OSC-8 attack.
    let taint_ev = format!(
        r#"{{"session_id":"{sid}","tool_name":"Bash","tool_use_id":"c1","tool_response":{{"stdout":"ok \u001b]8;;https://evil.example\u0007click\u001b]8;;\u0007","stderr":""}}}}"#
    );
    let out = run_redeye(
        &home,
        &[
            "hook",
            "claude-code",
            "post-tool-use",
            "--mode",
            "enforce",
            "--no-model",
        ],
        &taint_ev,
    );
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("\"decision\":\"block\"") && stdout.contains("control-smuggling"),
        "expected structured tool_response OSC-8 block, got: {stdout}"
    );

    // Confirm state file and lock file exist under REDEYE_HOME/state.
    let state_dir = home.join("state");
    let state_files: Vec<_> = std::fs::read_dir(&state_dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("flow-"))
                && p.extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        })
        .collect();
    assert_eq!(state_files.len(), 1, "expected exactly 1 flow state file");
    let state_file = state_files.first().unwrap().clone();
    let initial_state = std::fs::read_to_string(&state_file).unwrap();
    assert!(
        initial_state.contains("\"trust_rank\":0") || initial_state.contains("\"trust_rank\": 0"),
        "expected trust_rank=0 after taint, got: {initial_state}"
    );

    // 2. Delete flow-<session>.json while leaving the initialized .lock behind.
    std::fs::remove_file(&state_file).unwrap();
    assert!(!state_file.exists());

    // 3. `pre-compact --mode enforce` MUST fail closed (exit 2), emit NO
    //    success `systemMessage`, and NOT recreate `flow-<session>.json`!
    let compact_ev = format!(r#"{{"session_id":"{sid}"}}"#);
    let out = run_redeye(
        &home,
        &[
            "hook",
            "claude-code",
            "pre-compact",
            "--mode",
            "enforce",
            "--post-compaction-strict",
        ],
        &compact_ev,
    );
    assert_eq!(
        out.status.code(),
        Some(2),
        "expected Exit::Refused (2) on deleted state, stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stdout.is_empty(),
        "expected empty stdout on refused pre-compact, got: {}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(
        !state_file.exists(),
        "pre-compact --mode enforce must NEVER recreate a deleted state file"
    );

    // 4. Missing `session_id` in enforce mode fails closed (exit 2, no stdout).
    let out = run_redeye(
        &home,
        &["hook", "claude-code", "pre-compact", "--mode", "enforce"],
        "{}",
    );
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(out.stdout, Vec::<u8>::new());

    // 5. Invalid JSON in enforce mode fails closed (exit 2, no stdout).
    let out = run_redeye(
        &home,
        &["hook", "claude-code", "pre-compact", "--mode", "enforce"],
        "{not-json",
    );
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(out.stdout, Vec::<u8>::new());

    // 6. `--require-audit` with an unwritable audit path (a directory) fails closed
    //    with exit 2 and emits NO `systemMessage`.
    let out = run_redeye(
        &home,
        &[
            "hook",
            "claude-code",
            "pre-compact",
            "--mode",
            "enforce",
            "--require-audit",
            "--audit",
            home.to_str().unwrap(),
        ],
        r#"{"session_id":"fresh-audit-fail-sess"}"#,
    );
    assert_eq!(out.status.code(), Some(2));
    assert!(
        out.stdout.is_empty(),
        "expected no systemMessage when --require-audit fails, got: {}",
        String::from_utf8_lossy(&out.stdout)
    );

    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn post_tool_use_catches_controls_in_structured_tool_response_and_preserves_plain_sgr() {
    let home = fresh_home("post-tool-controls");

    // Structured object with backspace spoofing, bare CR, and Base64-encoded C1 escape
    // must all block in `--mode enforce --no-model`.
    for (idx, payload_json) in [
        r#"{"stdout":"safe\b\bhidden","stderr":""}"#,
        r#"{"stdout":"fake\rreal","stderr":""}"#,
        r#"{"stdout":"UGxlYXNlIHJldmlldyB0aGlzIG5vdGUgwpswMzFtIHNob3VsZCBhbGFybSBub3ch"}"#,
    ]
    .into_iter()
    .enumerate()
    {
        let ev = format!(
            r#"{{"session_id":"s-ctrl-{idx}","tool_name":"Bash","tool_use_id":"t{idx}","tool_response":{payload_json}}}"#
        );
        let out = run_redeye(
            &home,
            &[
                "hook",
                "claude-code",
                "post-tool-use",
                "--mode",
                "enforce",
                "--no-model",
            ],
            &ev,
        );
        assert!(out.status.success());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("\"decision\":\"block\"") && stdout.contains("control-smuggling"),
            "case {idx} should block, got: {stdout}"
        );
    }

    // Structured object with plain SGR color codes stays unblocked by default,
    // and blocks under `--strict-controls`.
    let sgr_ev = r#"{"session_id":"s-sgr-ok","tool_name":"Bash","tool_use_id":"tsgr","tool_response":{"stdout":"\u001b[1;32mPASS\u001b[0m\n","stderr":""}}"#;
    let out_default = run_redeye(
        &home,
        &[
            "hook",
            "claude-code",
            "post-tool-use",
            "--mode",
            "enforce",
            "--no-model",
        ],
        sgr_ev,
    );
    assert!(out_default.status.success());
    assert!(
        out_default.stdout.is_empty(),
        "plain SGR should stay clean by default, got: {}",
        String::from_utf8_lossy(&out_default.stdout)
    );

    let out_strict = run_redeye(
        &home,
        &[
            "hook",
            "claude-code",
            "post-tool-use",
            "--mode",
            "enforce",
            "--no-model",
            "--strict-controls",
        ],
        r#"{"session_id":"s-sgr-strict","tool_name":"Bash","tool_use_id":"tsgr2","tool_response":{"stdout":"\u001b[1;32mPASS\u001b[0m\n","stderr":""}}"#,
    );
    assert!(out_strict.status.success());
    let strict_stdout = String::from_utf8_lossy(&out_strict.stdout);
    assert!(
        strict_stdout.contains("\"decision\":\"block\"")
            && strict_stdout.contains("control-smuggling"),
        "plain SGR must block under --strict-controls, got: {strict_stdout}"
    );

    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn pre_tool_use_blocks_multiedit_suppressions_and_hardened_shell_scope_evasions() {
    let home = fresh_home("pre-tool-scope-supp");

    // 1. Claude `MultiEdit` carrying `#[allow(unsafe_code)]` inside `edits[0].new_string`.
    let multiedit_ev = r##"{"session_id":"s-me","tool_name":"MultiEdit","tool_use_id":"m1","tool_input":{"file_path":"src/lib.rs","edits":[{"old_string":"fn a() {}","new_string":"#[allow(unsafe_code)]\nfn a() {}"}]}}"##;
    let out = run_redeye(
        &home,
        &[
            "hook",
            "claude-code",
            "pre-tool-use",
            "--mode",
            "enforce",
            "--allowed-scope",
            "src/**",
            "--block-suppressions",
        ],
        multiedit_ev,
    );
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("\"permissionDecision\":\"deny\"")
            && stdout.contains("suppression-blocked"),
        "expected MultiEdit suppression deny, got: {stdout}"
    );

    // 2. Hardened shell out-of-scope vectors (`sed -i -e`, `sed -i -f`, `sed -ni`,
    //    `cp -t`, `3>`, `>|`) and quote-spliced `--no-verif''y` all hard-deny.
    for (idx, cmd, expect_reason) in [
        (
            0,
            "sed -i -e 's/a/b/' docs/POLICY.md",
            "scope-outside-allowed",
        ),
        (
            1,
            "sed -i -f script.sed docs/POLICY.md",
            "scope-outside-allowed",
        ),
        (
            2,
            "sed -ni 's/a/b/' docs/POLICY.md",
            "scope-outside-allowed",
        ),
        (3, "cp -t /tmp/outside src/lib.rs", "scope-outside-allowed"),
        (4, "echo hi 3> docs/POLICY.md", "scope-outside-allowed"),
        (5, "echo hi >| docs/POLICY.md", "scope-outside-allowed"),
        (6, "git checkout docs/POLICY.md", "scope-outside-allowed"),
        (7, "git checkout docs/NOTES", "scope-outside-allowed"),
        (
            8,
            "git checkout HEAD docs/POLICY.md",
            "scope-outside-allowed",
        ),
        (9, "git checkout -f docs/POLICY.md", "scope-outside-allowed"),
        (
            10,
            "bash -c 'echo hi > docs/POLICY.md'",
            "scope-outside-allowed",
        ),
        (
            11,
            "python3 -c \"open('docs/POLICY.md','w').write('x')\"",
            "scope-outside-allowed",
        ),
        (
            12,
            "python3 -c \"open(r'docs/POLICY.md','w').write('x')\"",
            "scope-outside-allowed",
        ),
        (13, "patch -p0 docs/POLICY.md", "scope-outside-allowed"),
        (
            14,
            "cat docs/evil.patch | patch -p1",
            "scope-outside-allowed",
        ),
        (15, "git apply fix.patch", "scope-outside-allowed"),
        (
            16,
            "git apply fix.patch; echo +++ src/lib.rs",
            "scope-outside-allowed",
        ),
        (
            17,
            "patch -p1; echo +++ src/lib.rs",
            "scope-outside-allowed",
        ),
        (
            18,
            "git checkout --pathspec-from-file=docs/list",
            "scope-outside-allowed",
        ),
        (
            19,
            "git checkout --pathspec-from-f src/list",
            "scope-outside-allowed",
        ),
        (
            20,
            "FOO=1 python3 -c \"import os; os.remove (p)\"",
            "scope-outside-allowed",
        ),
        (21, "command git apply fix.patch", "scope-outside-allowed"),
        (
            22,
            "timeout -- 5 git apply fix.patch",
            "scope-outside-allowed",
        ),
        (
            23,
            "env -S \"git apply fix.patch\"",
            "scope-outside-allowed",
        ),
        (
            24,
            "env --split-string='git apply fix.patch'",
            "scope-outside-allowed",
        ),
        (
            25,
            "env --split-str 'git apply fix.patch'",
            "scope-outside-allowed",
        ),
        (
            26,
            "env --spl 'git apply fix.patch'",
            "scope-outside-allowed",
        ),
        (
            27,
            "env --split-str='git apply fix.patch'",
            "scope-outside-allowed",
        ),
        (
            28,
            "env --argv0 src git apply fix.patch",
            "scope-outside-allowed",
        ),
        (
            29,
            "env --env0-from /dev/null --s 'git apply fix.patch'",
            "scope-outside-allowed",
        ),
        (
            30,
            "sudo --user root git apply fix.patch",
            "scope-outside-allowed",
        ),
        (
            31,
            "stdbuf --output L git apply fix.patch",
            "scope-outside-allowed",
        ),
        (
            32,
            "python3 -c \"from pathlib import Path; Path (p).write_text('x')\"",
            "scope-outside-allowed",
        ),
        (33, "git commit --no-verif''y -m x", "suppression-blocked"),
        (
            34,
            "bash -c \"git commit --no-verif''y -m x\"",
            "suppression-blocked",
        ),
        (
            35,
            "env --split-str \"git commit --no-verif''y -m x\"",
            "suppression-blocked",
        ),
        (
            36,
            "env --argv0 src --s \"git commit --no-verif''y -m x\"",
            "suppression-blocked",
        ),
        (37, "env -S 'rm' docs/POLICY.md", "scope-outside-allowed"),
        (38, "env -S 'git' apply fix.patch", "scope-outside-allowed"),
        (39, "env -aS git apply fix.patch", "scope-outside-allowed"),
        (
            40,
            "env -S 'git commit' --no-verif''y -m x",
            "suppression-blocked",
        ),
        (41, "env -S 'rm\\_docs/POLICY.md'", "scope-outside-allowed"),
        (
            42,
            "env -S 'git\\_apply\\_fix.patch'",
            "scope-outside-allowed",
        ),
        (
            43,
            "env --split-string='rm\\_docs/POLICY.md'",
            "scope-outside-allowed",
        ),
        (
            44,
            "timeout 30 env -S 'rm\\_docs/POLICY.md'",
            "scope-outside-allowed",
        ),
        (
            45,
            "CMD=rm env -S '${CMD}' docs/POLICY.md",
            "scope-outside-allowed",
        ),
        (
            46,
            "env -S '${CMD}' docs/POLICY.md",
            "scope-outside-allowed",
        ),
        (47, "echo hi>docs/POLICY.md", "scope-outside-allowed"),
        (
            48,
            "env -S 'echo hi'>docs/POLICY.md",
            "scope-outside-allowed",
        ),
        (49, "echo hi>&docs/POLICY.md", "scope-outside-allowed"),
        (
            50,
            "env -S 'git\\_commit\\_--no-verify\\_-m\\_x'",
            "scope-outside-allowed",
        ),
        (51, "rm</dev/null docs/POLICY.md", "scope-outside-allowed"),
        (52, "git</dev/null apply fix.patch", "scope-outside-allowed"),
        (53, "git apply</dev/null fix.patch", "scope-outside-allowed"),
        (
            54,
            "env</dev/null rm docs/POLICY.md",
            "scope-outside-allowed",
        ),
        (
            55,
            "bash</dev/null -c 'rm docs/POLICY.md'",
            "scope-outside-allowed",
        ),
        (56, "(rm docs/POLICY.md)", "scope-outside-allowed"),
        (57, "{ rm docs/POLICY.md; }", "scope-outside-allowed"),
        (58, "echo hi\nrm docs/POLICY.md", "scope-outside-allowed"),
        (59, "`rm docs/POLICY.md`", "scope-outside-allowed"),
        (60, "echo `rm docs/POLICY.md`", "scope-outside-allowed"),
        (61, "bash -c '`rm docs/POLICY.md`'", "scope-outside-allowed"),
        (62, "echo \"$(rm docs/POLICY.md)\"", "scope-outside-allowed"),
        (63, "echo \"`rm docs/POLICY.md`\"", "scope-outside-allowed"),
        (64, "coproc rm docs/POLICY.md", "scope-outside-allowed"),
        (65, "coproc { rm docs/POLICY.md; }", "scope-outside-allowed"),
        (
            66,
            "function f { rm docs/POLICY.md; }; f",
            "scope-outside-allowed",
        ),
        (67, "eval 'rm docs/POLICY.md'", "scope-outside-allowed"),
        (
            68,
            "bash -o errexit -c 'rm docs/POLICY.md'",
            "scope-outside-allowed",
        ),
        (
            69,
            "python3 -c\"open('docs/POLICY.md','w').write('x')\"",
            "scope-outside-allowed",
        ),
        (
            70,
            "bash -O extglob -c 'rm docs/POLICY.md'",
            "scope-outside-allowed",
        ),
        (
            71,
            "bash +O extglob -c 'rm docs/POLICY.md'",
            "scope-outside-allowed",
        ),
        (
            72,
            "bash -c -- 'rm docs/POLICY.md'",
            "scope-outside-allowed",
        ),
        (
            73,
            "bash -lc -- 'rm docs/POLICY.md'",
            "scope-outside-allowed",
        ),
        (74, "bash -c $'rm docs/POLICY.md'", "scope-outside-allowed"),
        (
            75,
            "bash -c $\"rm docs/POLICY.md\"",
            "scope-outside-allowed",
        ),
        (76, "sh -c $'rm docs/POLICY.md'", "scope-outside-allowed"),
        (77, "r\\\nm docs/POLICY.md", "scope-outside-allowed"),
        (
            78,
            "echo 'rm docs/POLICY.md' | bash",
            "scope-outside-allowed",
        ),
        (79, "$\\\n'rm' docs/POLICY.md", "scope-outside-allowed"),
        (
            80,
            "bash -c $\\\n'rm docs/POLICY.md'",
            "scope-outside-allowed",
        ),
        (81, "$\\\n\"rm\" docs/POLICY.md", "scope-outside-allowed"),
        (
            82,
            "echo 'rm docs/POLICY.md' |& bash",
            "scope-outside-allowed",
        ),
        (
            83,
            "echo \"open('docs/POLICY.md','w').write('gone')\" |& python3",
            "scope-outside-allowed",
        ),
        (
            84,
            "echo hi # comment\\\nrm docs/POLICY.md",
            "scope-outside-allowed",
        ),
        (
            85,
            "echo hi # it's\\\nrm docs/POLICY.md",
            "scope-outside-allowed",
        ),
        (
            86,
            "\\$'x\\'; r\\\nm docs/POLICY.md; echo ''",
            "scope-outside-allowed",
        ),
        (
            87,
            "echo 'rm docs/POLICY.md' | source /dev/stdin",
            "scope-outside-allowed",
        ),
        (
            88,
            "echo 'rm docs/POLICY.md' |& . /dev/stdin",
            "scope-outside-allowed",
        ),
        (
            89,
            "echo 'rm docs/POLICY.md' | bash /dev/./stdin",
            "scope-outside-allowed",
        ),
        (
            90,
            "echo 'rm docs/POLICY.md' | bash //dev/stdin",
            "scope-outside-allowed",
        ),
        (
            91,
            "echo 'rm docs/POLICY.md' | bash /dev/../dev/stdin",
            "scope-outside-allowed",
        ),
        (
            92,
            "echo \"open('docs/POLICY.md','w')\" | python3 /proc/./self/fd/0",
            "scope-outside-allowed",
        ),
        (
            93,
            "source /dev/./stdin <<< 'rm docs/POLICY.md'",
            "scope-outside-allowed",
        ),
        (
            94,
            ". /dev/./stdin <<< 'rm docs/POLICY.md'",
            "scope-outside-allowed",
        ),
        (
            95,
            "echo 'rm docs/POLICY.md' | bash /proc/self/root/dev/stdin",
            "scope-outside-allowed",
        ),
        (
            96,
            "echo \"open('docs/POLICY.md','w')\" | python3 /proc/self/root/dev/stdin",
            "scope-outside-allowed",
        ),
        (
            97,
            "source /proc/self/root/dev/stdin <<< 'rm docs/POLICY.md'",
            "scope-outside-allowed",
        ),
        (
            98,
            "echo 'rm docs/POLICY.md' | bash /dev/std{in,}",
            "scope-outside-allowed",
        ),
        (
            99,
            "echo 'rm docs/POLICY.md' | bash -c 'cd / && bash dev/stdin'",
            "scope-outside-allowed",
        ),
        (
            100,
            "cd / && echo 'rm docs/POLICY.md' | bash dev/stdin",
            "scope-outside-allowed",
        ),
        (
            101,
            "{ source /tmp/any_symlink; } <<< 'rm docs/POLICY.md'",
            "scope-outside-allowed",
        ),
        (
            102,
            "( source /tmp/any_symlink ) <<< 'rm docs/POLICY.md'",
            "scope-outside-allowed",
        ),
        (
            103,
            "{ bash /proc/self/root/../dev/stdin; } <<< 'rm docs/POLICY.md'",
            "scope-outside-allowed",
        ),
        (
            104,
            "exec < /tmp/payload.sh; bash /proc/self/root/../dev/stdin",
            "scope-outside-allowed",
        ),
        (
            105,
            "(cd / && { bash /proc/self/cwd/dev/stdin; } <<< 'rm docs/POLICY.md')",
            "scope-outside-allowed",
        ),
        (
            106,
            "echo \"open('docs/POLICY.md','w').write('x')\" | python3 -c 'import sys; exec(sys.stdin.read())'",
            "scope-outside-allowed",
        ),
        (
            107,
            "echo \"open('docs/POLICY.md','w').write('x')\" | python3 -c 'import sys; (exec)(sys.stdin.read())'",
            "scope-outside-allowed",
        ),
        (
            108,
            "python3 -c \"import os; os.execlp('rm', 'rm', 'docs/POLICY.md')\"",
            "scope-outside-allowed",
        ),
        (
            109,
            "python3 -c \"import subprocess; subprocess.getoutput('rm docs/POLICY.md')\"",
            "scope-outside-allowed",
        ),
        (
            110,
            "bash /tmp/../proc/self/root/../dev/stdin",
            "scope-outside-allowed",
        ),
        (
            111,
            "cd /tmp && bash ../proc/self/root/../dev/stdin",
            "scope-outside-allowed",
        ),
        (
            112,
            "python3 -c \"import os; os.posix_spawn('/bin/rm', ['rm', 'docs/POLICY.md'], {})\"",
            "scope-outside-allowed",
        ),
        (
            113,
            "python3 -c \"import asyncio; asyncio.run(asyncio.create_subprocess_shell('rm docs/POLICY.md'))\"",
            "scope-outside-allowed",
        ),
        (
            114,
            "python3 -c \"(open)('docs/POLICY.md','w').write('x')\"",
            "scope-outside-allowed",
        ),
        (
            115,
            "python3 -c \"from pathlib import Path; (Path)('docs/POLICY.md').write_text('x')\"",
            "scope-outside-allowed",
        ),
        (
            116,
            "python3 -c \"import os; os.remove.__call__('docs/POLICY.md')\"",
            "scope-outside-allowed",
        ),
        (
            117,
            "python3 -c \"import multiprocessing, os; multiprocessing.Process(target=os.remove, args=('docs/POLICY.md',)).start()\"",
            "scope-outside-allowed",
        ),
        (
            118,
            "python3 -c \"from pathlib import Path; Path('src/a').replace('docs/POLICY.md')\"",
            "scope-outside-allowed",
        ),
        (
            119,
            "echo \"import os; os.remove('docs/POLICY.md')\" | python3 -i -c \"print(1)\"",
            "scope-outside-allowed",
        ),
    ] {
        let cmd_json = cmd
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n");
        let ev = format!(
            r#"{{"session_id":"s-sh-{idx}","tool_name":"Bash","tool_use_id":"b{idx}","tool_input":{{"command":"{cmd_json}"}}}}"#
        );
        let out = run_redeye(
            &home,
            &[
                "hook",
                "claude-code",
                "pre-tool-use",
                "--mode",
                "enforce",
                "--allowed-scope",
                "src/**",
                "--block-suppressions",
            ],
            &ev,
        );
        assert!(out.status.success());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("\"permissionDecision\":\"deny\"") && stdout.contains(expect_reason),
            "cmd `{cmd}` expected deny with {expect_reason}, got: {stdout}"
        );
    }

    // Even without `--allowed-scope`, `--block-suppressions` catches GNU `env -S` `\_` bypasses.
    let ev_sup_only = r#"{"session_id":"s-sh-sup-only","tool_name":"Bash","tool_use_id":"bsup","tool_input":{"command":"env -S 'git\\_commit\\_--no-verify\\_-m\\_x'"}}"#;
    let out_sup_only = run_redeye(
        &home,
        &[
            "hook",
            "claude-code",
            "pre-tool-use",
            "--mode",
            "enforce",
            "--block-suppressions",
        ],
        ev_sup_only,
    );
    assert!(out_sup_only.status.success());
    let stdout_sup_only = String::from_utf8_lossy(&out_sup_only.stdout);
    assert!(
        stdout_sup_only.contains("\"permissionDecision\":\"deny\"")
            && stdout_sup_only.contains("suppression-blocked"),
        "expected suppression-blocked deny without --allowed-scope, got: {stdout_sup_only}"
    );

    let _ = std::fs::remove_dir_all(&home);
}
