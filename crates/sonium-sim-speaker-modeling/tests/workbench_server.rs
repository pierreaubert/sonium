//! Transport-level checks for the `workbench-server` binary.
//!
//! Spawns the real server against a temporary job store and speaks raw
//! HTTP/1.1: health, bearer enforcement, capabilities relay, execution-limit
//! round trip, empty history, allowlisted stateless invocation, and
//! rejection of non-allowlisted worker commands.

// Rust guideline compliant 2026-10-09

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

struct ServerGuard {
    child: Child,
    port: u16,
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .expect("bind ephemeral port")
        .local_addr()
        .expect("local address")
        .port()
}

fn start_server() -> (ServerGuard, tempfile::TempDir) {
    let store = tempfile::tempdir().expect("job store dir");
    let port = free_port();
    let child = Command::new(env!("CARGO_BIN_EXE_workbench-server"))
        .arg("--jobs-root")
        .arg(store.path())
        .arg("--bind")
        .arg(format!("127.0.0.1:{port}"))
        .arg("--modeling-worker")
        .arg(env!("CARGO_BIN_EXE_workbench-worker"))
        .env("SONIUM_WORKBENCH_SERVER_TOKEN", "test-token")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn workbench-server");
    let guard = ServerGuard { child, port };
    // Wait for the listener + supervisor to come up.
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    loop {
        if let Ok((200, _)) = request(port, "GET", "/v1/health", None, None) {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "server did not start listening"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
    (guard, store)
}

fn request(
    port: u16,
    method: &str,
    path: &str,
    token: Option<&str>,
    body: Option<&str>,
) -> std::io::Result<(u16, String)> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    let body = body.unwrap_or_default();
    let auth = token
        .map(|value| format!("Authorization: Bearer {value}\r\n"))
        .unwrap_or_default();
    let content_type = if body.is_empty() {
        String::new()
    } else {
        "Content-Type: application/json\r\n".to_owned()
    };
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{auth}{content_type}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw)?;
    let status: u16 = raw
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    let payload = raw
        .split_once("\r\n\r\n")
        .map(|(_, body)| body.to_owned())
        .unwrap_or_default();
    Ok((status, payload))
}

#[test]
fn server_enforces_auth_and_relays_worker_operations() {
    let (server, _store) = start_server();
    let port = server.port;

    let (status, body) = request(port, "GET", "/v1/health", None, None).expect("health");
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("\"protocol_version\":2"), "{body}");

    let (status, _) = request(port, "GET", "/v1/jobs", None, None).expect("unauthorized");
    assert_eq!(status, 401);
    let (status, _) =
        request(port, "GET", "/v1/jobs", Some("wrong-token"), None).expect("wrong token");
    assert_eq!(status, 401);

    let (status, body) = request(port, "GET", "/v1/jobs", Some("test-token"), None).expect("list");
    assert_eq!(status, 200);
    assert_eq!(body.trim(), "[]");

    let (status, body) = request(
        port,
        "GET",
        "/v1/capabilities?kind=modeling",
        Some("test-token"),
        None,
    )
    .expect("capabilities");
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("\"worker\":\"modeling\""), "{body}");
    assert!(body.contains("\"supports_supervision\":true"), "{body}");

    let (status, body) = request(
        port,
        "POST",
        "/v1/execution-limits",
        Some("test-token"),
        Some("{\"max_address_space_bytes\": 1073741824}"),
    )
    .expect("set limits");
    assert_eq!(status, 200, "{body}");
    let (status, body) = request(
        port,
        "GET",
        "/v1/execution-limits",
        Some("test-token"),
        None,
    )
    .expect("get limits");
    assert_eq!(status, 200);
    assert!(body.contains("1073741824"), "{body}");
    let (status, _) = request(
        port,
        "POST",
        "/v1/execution-limits",
        Some("test-token"),
        Some("{\"clear\": true}"),
    )
    .expect("clear limits");
    assert_eq!(status, 200);

    // Allowlisted stateless invocation returns the worker handshake.
    let (status, body) = request(
        port,
        "POST",
        "/v1/stateless",
        Some("test-token"),
        Some("{\"kind\":\"modeling\",\"args\":[\"capabilities\"],\"files\":{}}"),
    )
    .expect("stateless capabilities");
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("\"exit_code\":0"), "{body}");

    // Non-allowlisted commands and path-bearing arguments are refused.
    let (status, _) = request(
        port,
        "POST",
        "/v1/stateless",
        Some("test-token"),
        Some("{\"kind\":\"modeling\",\"args\":[\"run\"],\"files\":{}}"),
    )
    .expect("stateless run");
    assert_eq!(status, 400);
    let (status, _) = request(
        port,
        "POST",
        "/v1/stateless",
        Some("test-token"),
        Some("{\"kind\":\"product\",\"args\":[\"preview\",\"--project\",\"/etc/passwd\"],\"files\":{}}"),
    )
    .expect("stateless path arg");
    assert_eq!(status, 400);

    let (status, _) = request(
        port,
        "GET",
        "/v1/jobs/missing/manifest",
        Some("test-token"),
        None,
    )
    .expect("missing manifest");
    assert_eq!(status, 404);

    let (status, body) = request(
        port,
        "POST",
        "/v1/jobs",
        Some("test-token"),
        Some("{\"project_json\":\"{}\",\"study_id\":\"x\"}"),
    )
    .expect("invalid submit");
    assert_eq!(status, 400, "{body}");
}
