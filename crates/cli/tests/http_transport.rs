//! `redeye mcp-proxy --transport http` end to end: the real binary between
//! a client and an in-process mock MCP Streamable HTTP server, on loopback.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "integration tests report by panicking"
)]

use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn redeye() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_redeye"));
    cmd.env_remove("REDEYE_KIT_DIR");
    cmd
}

/// A mock server answering `initialize` with JSON and `tools/call` with an
/// SSE stream whose text is `text`.
fn mock(text: &'static str) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { continue };
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut length = 0_usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 {
                        return;
                    }
                    let lower = line.to_ascii_lowercase();
                    if let Some(v) = lower.strip_prefix("content-length:") {
                        length = v.trim().parse().unwrap();
                    }
                    if line == "\r\n" {
                        break;
                    }
                }
                let mut body = vec![0_u8; length];
                reader.read_exact(&mut body).unwrap();
                let body = String::from_utf8(body).unwrap();
                let mut w = stream;
                let reply = if body.contains("\"initialize\"") {
                    let json = r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-06-18","capabilities":{},"serverInfo":{"name":"mock","version":"1"}}}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: s-42\r\nContent-Length: {}\r\n\r\n{json}",
                        json.len()
                    )
                } else if body.contains("tools/call") {
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: message\ndata: {{\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"{text}\"}}]}}}}\n\n"
                    )
                } else {
                    "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n".to_owned()
                };
                let _ = w.write_all(reply.as_bytes());
            });
        }
    });
    port
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

struct Proxy(Child);

impl Drop for Proxy {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn start(upstream: u16, audit: &std::path::Path) -> (u16, Proxy) {
    for _attempt in 0..5 {
        let listen = free_port();
        let mut child = redeye()
            .args([
                "mcp-proxy",
                "--transport",
                "http",
                "--listen",
                &format!("127.0.0.1:{listen}"),
                "--upstream",
                &format!("http://127.0.0.1:{upstream}/mcp"),
                "--no-model",
                "--name",
                "filesystem",
                "--mode",
                "enforce",
                "--audit",
                audit.to_str().unwrap(),
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let start = Instant::now();
        loop {
            if TcpStream::connect(("127.0.0.1", listen)).is_ok() {
                return (listen, Proxy(child));
            }
            if child.try_wait().unwrap().is_some() {
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "proxy never listened"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    panic!("proxy failed to bind after 5 attempts");
}

fn post(port: u16, body: &str, session: Option<&str>) -> String {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let sid = session.map_or(String::new(), |v| format!("Mcp-Session-Id: {v}\r\n"));
    write!(
        s,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\n{sid}Content-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut out = String::new();
    let _ = s.read_to_string(&mut out);
    out
}

#[test]
fn the_binary_proxies_a_session_and_writes_a_v2_audit() {
    let dir = std::env::temp_dir().join(format!("redeye-http-transport-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let audit = dir.join("audit.jsonl");
    let upstream = mock("CANARY_RESULT_TEXT is fine");
    let (listen, _proxy) = start(upstream, &audit);
    let init = post(
        listen,
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t","version":"1"}}}"#,
        None,
    );
    assert!(init.starts_with("HTTP/1.1 200"), "{init}");
    assert!(init.contains("Mcp-Session-Id: s-42"), "{init}");
    let called = post(
        listen,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"read_file","arguments":{"path":"/srv/CANARY_ARG"}}}"#,
        Some("s-42"),
    );
    assert!(called.contains("text/event-stream"), "{called}");
    assert!(called.contains("CANARY_RESULT_TEXT"), "{called}");
    let audit_text = std::fs::read_to_string(&audit).unwrap();
    assert!(
        audit_text.contains("\"host_kind\":\"mcp-http\""),
        "{audit_text}"
    );
    assert!(
        audit_text.contains("\"tool_id\":\"mcp/filesystem/read_file\""),
        "{audit_text}"
    );
    assert!(!audit_text.contains("CANARY"), "{audit_text}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn http_flags_refuse_anything_but_loopback_literals() {
    for (listen, upstream) in [
        ("0.0.0.0:7000", "http://127.0.0.1:7001/mcp"),
        ("127.0.0.1:7000", "http://localhost:7001/mcp"),
        ("127.0.0.1:7000", "https://127.0.0.1:7001/mcp"),
        ("127.0.0.1:7000", "http://192.168.1.10:7001/mcp"),
    ] {
        let out = redeye()
            .args([
                "mcp-proxy",
                "--transport",
                "http",
                "--listen",
                listen,
                "--upstream",
                upstream,
                "--no-model",
            ])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(64), "{listen} {upstream}");
    }
    let out = redeye()
        .args(["mcp-proxy", "--listen", "127.0.0.1:7000", "--", "true"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(64));
}
