//! Remote Workbench job service: HTTP transport over the native job store.
//!
//! The server owns one job store and its queue supervisor, and exposes the
//! same operations the front end performs through the local worker CLI:
//! capabilities, execution-limit defaults, submit/list/load/cancel/resume,
//! job-file mirroring, and allowlisted stateless worker invocations
//! (preview, imports, guide tools). It speaks plain HTTP; terminate TLS at a
//! reverse proxy or tunnel and require the bearer token from
//! `SONIUM_WORKBENCH_SERVER_TOKEN` on every route except `/v1/health`.

// Rust guideline compliant 2026-10-09

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use base64::{Engine, engine::general_purpose::STANDARD as BASE64};
use clap::Parser;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use sonium_sim_speaker_modeling::job_service::JobStore;
use sonium_sim_speaker_modeling::job_supervisor::{
    LocalSupervisor, SupervisorConfig, request_service_stop, service_status,
};
use sonium_speaker_contract::document::ProjectDocument;
use sonium_speaker_contract::job::{
    ExecutionDefaults, ExecutionLimits, JOB_PROTOCOL_VERSION, MODELING_WORKER_BINARY_NAME,
    PRODUCT_WORKER_BINARY_NAME, supports_execution_limits,
};
use tiny_http::{Header, Method, Response, Server, StatusCode};

/// Largest JSON request body accepted outside stateless worker uploads.
const MAX_JSON_BODY: u64 = 128 * 1024 * 1024;
/// Largest stateless request body (base64 file uploads) accepted.
const MAX_STATELESS_BODY: u64 = 512 * 1024 * 1024;
/// Hard cap on one mirrored job file download.
const MAX_FILE_BYTES: u64 = 1024 * 1024 * 1024;
/// Hard cap on manifest entries for one job directory.
const MAX_MANIFEST_ENTRIES: usize = 20_000;

#[derive(Parser)]
#[command(
    name = "workbench-server",
    about = "Serve the Workbench job store and stateless workers over HTTP"
)]
struct Cli {
    /// Root directory of the job store.
    #[arg(long, default_value = "workbench-jobs")]
    jobs_root: PathBuf,
    /// Bind address for the plain-HTTP listener (terminate TLS upstream).
    #[arg(long, default_value = "127.0.0.1:8731")]
    bind: String,
    /// Native modeling worker executable (queue executor and stateless ops).
    #[arg(long)]
    modeling_worker: Option<PathBuf>,
    /// Native product worker executable (queue executor and stateless ops).
    #[arg(long)]
    product_worker: Option<PathBuf>,
    /// Zero keeps the queue supervisor alive; finite values stop it when idle.
    #[arg(long, default_value_t = 0)]
    idle_timeout_seconds: u64,
    /// Permit running without SONIUM_WORKBENCH_SERVER_TOKEN (loopback only).
    #[arg(long)]
    allow_unauthenticated: bool,
}

struct State {
    jobs_root: PathBuf,
    modeling_worker: PathBuf,
    product_worker: PathBuf,
    token: Option<String>,
}

fn main() {
    if let Err(error) = run(Cli::parse()) {
        eprintln!("workbench-server failed: {error}");
        std::process::exit(1);
    }
}

fn sibling(override_path: Option<PathBuf>, binary_name: &str) -> PathBuf {
    override_path.unwrap_or_else(|| {
        std::env::current_exe()
            .map(|exe| exe.with_file_name(binary_name))
            .unwrap_or_else(|_| PathBuf::from(binary_name))
    })
}

fn is_loopback_bind(bind: &str) -> bool {
    let host = bind.rsplit(':').nth(1).unwrap_or(bind);
    let host = host.trim_matches(['[', ']']);
    host == "localhost" || host == "::1" || host.starts_with("127.")
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    let token = std::env::var("SONIUM_WORKBENCH_SERVER_TOKEN")
        .ok()
        .filter(|value| !value.is_empty());
    if token.is_none() && !(cli.allow_unauthenticated && is_loopback_bind(&cli.bind)) {
        return Err(
            "set SONIUM_WORKBENCH_SERVER_TOKEN, or pass --allow-unauthenticated with a loopback bind"
                .into(),
        );
    }
    if token.is_none() {
        eprintln!("warning: serving without bearer authentication on loopback");
    }
    let modeling_worker = sibling(cli.modeling_worker, MODELING_WORKER_BINARY_NAME);
    let product_worker = sibling(cli.product_worker, PRODUCT_WORKER_BINARY_NAME);
    let store = JobStore::open(&cli.jobs_root)?;
    let server =
        Server::http(&cli.bind).map_err(|error| format!("cannot bind {}: {error}", cli.bind))?;
    let state = Arc::new(State {
        jobs_root: cli.jobs_root.clone(),
        modeling_worker: modeling_worker.clone(),
        product_worker: product_worker.clone(),
        token,
    });
    let server = Arc::new(server);
    {
        let server = Arc::clone(&server);
        let state = Arc::clone(&state);
        std::thread::spawn(move || {
            for request in server.incoming_requests() {
                let state = Arc::clone(&state);
                std::thread::spawn(move || handle(request, &state));
            }
        });
    }
    eprintln!(
        "workbench-server listening on http://{} (jobs root {})",
        cli.bind,
        cli.jobs_root.display()
    );
    // The supervisor owns queue dispatch until it exits; HTTP threads only
    // proxy store operations, matching concurrent CLI clients.
    LocalSupervisor::start(
        store,
        SupervisorConfig {
            modeling_worker,
            product_worker,
            idle_timeout: (cli.idle_timeout_seconds > 0)
                .then(|| Duration::from_secs(cli.idle_timeout_seconds)),
        },
    )?
    .serve()?;
    Ok(())
}

fn authorized(request: &tiny_http::Request, state: &State) -> bool {
    let Some(token) = &state.token else {
        return true;
    };
    let expected = format!("Bearer {token}");
    request
        .headers()
        .iter()
        .filter(|header| header.field.as_str().to_ascii_lowercase() == "authorization")
        .any(|header| {
            let presented = header.value.as_str().as_bytes();
            let expected = expected.as_bytes();
            presented.len() == expected.len()
                && presented
                    .iter()
                    .zip(expected)
                    .fold(0u8, |acc, (a, b)| acc | (a ^ b))
                    == 0
        })
}

fn header(name: &'static str, value: &str) -> Header {
    Header::from_bytes(name.as_bytes(), value.as_bytes())
        .unwrap_or_else(|_| Header::from_bytes(b"content-type", b"text/plain").unwrap())
}

fn respond_json(request: tiny_http::Request, status: u16, value: &serde_json::Value) {
    let body = serde_json::to_vec(value).unwrap_or_else(|_| b"{\"error\":\"encode\"}".to_vec());
    let response = Response::from_data(body)
        .with_status_code(StatusCode(status))
        .with_header(header("content-type", "application/json"));
    let _ = request.respond(response);
}

fn respond_error(request: tiny_http::Request, status: u16, message: impl Into<String>) {
    respond_json(
        request,
        status,
        &serde_json::json!({"error": message.into(), "protocol_version": JOB_PROTOCOL_VERSION}),
    );
}

fn respond_bytes(request: tiny_http::Request, status: u16, body: Vec<u8>) {
    let response = Response::from_data(body)
        .with_status_code(StatusCode(status))
        .with_header(header("content-type", "application/octet-stream"));
    let _ = request.respond(response);
}

fn read_body(request: &mut tiny_http::Request, cap: u64) -> Result<Vec<u8>, String> {
    let mut body = Vec::new();
    request
        .as_reader()
        .take(cap + 1)
        .read_to_end(&mut body)
        .map_err(|e| e.to_string())?;
    if body.len() as u64 > cap {
        return Err(format!("request body exceeds {cap} bytes"));
    }
    Ok(body)
}

fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && index + 2 < bytes.len()
            && let Ok(value) = u8::from_str_radix(&text[index + 1..index + 3], 16)
        {
            out.push(value);
            index += 3;
        } else if bytes[index] == b'+' {
            out.push(b' ');
            index += 1;
        } else {
            out.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn query_param(query: &str, name: &str) -> Option<String> {
    query.split('&').find_map(|pair| {
        let (key, value) = pair.split_once('=')?;
        (key == name).then(|| percent_decode(value))
    })
}

fn handle(request: tiny_http::Request, state: &State) {
    let url = request.url().to_owned();
    let (path, query) = match url.split_once('?') {
        Some((path, query)) => (path.to_owned(), query.to_owned()),
        None => (url, String::new()),
    };
    let segments: Vec<String> = path
        .split('/')
        .filter(|part| !part.is_empty())
        .map(percent_decode)
        .collect();
    let method = request.method().clone();
    if segments.as_slice() == ["v1", "health"] && method == Method::Get {
        return respond_json(
            request,
            200,
            &serde_json::json!({"ok": true, "protocol_version": JOB_PROTOCOL_VERSION}),
        );
    }
    if !authorized(&request, state) {
        return respond_error(request, 401, "missing or invalid bearer token");
    }
    let seg: Vec<&str> = segments.iter().map(String::as_str).collect();
    match (method, seg.as_slice()) {
        (Method::Get, ["v1", "capabilities"]) => {
            capabilities(request, state, query_param(&query, "kind").as_deref())
        }
        (Method::Get, ["v1", "execution-limits"]) => execution_limits(request, state),
        (Method::Post, ["v1", "execution-limits"]) => set_execution_limits(request, state),
        (Method::Get, ["v1", "service-status"]) => service_status_route(request, state),
        (Method::Post, ["v1", "service-stop"]) => service_stop(request, state),
        (Method::Post, ["v1", "jobs"]) => submit(request, state),
        (Method::Get, ["v1", "jobs"]) => list(request, state),
        (Method::Get, ["v1", "jobs", id]) => load(request, state, id),
        (Method::Post, ["v1", "jobs", id, "cancel"]) => cancel(request, state, id),
        (Method::Post, ["v1", "jobs", id, "resume"]) => resume(request, state, id),
        (Method::Get, ["v1", "jobs", id, "manifest"]) => manifest(request, state, id),
        (Method::Get, ["v1", "jobs", id, "file"]) => download(request, state, id, &query),
        (Method::Post, ["v1", "stateless"]) => stateless(request, state),
        _ => respond_error(request, 404, "unknown route"),
    }
}

fn open_store(state: &State) -> Result<JobStore, String> {
    JobStore::open(&state.jobs_root).map_err(|e| e.to_string())
}

fn run_capped(
    program: &Path,
    args: &[String],
    timeout: Duration,
    max_stdout: u64,
) -> Result<(Option<i32>, Vec<u8>, String), String> {
    use std::io::{Seek, SeekFrom};
    let mut out_file = tempfile::NamedTempFile::new().map_err(|e| e.to_string())?;
    let mut err_file = tempfile::NamedTempFile::new().map_err(|e| e.to_string())?;
    let mut child = std::process::Command::new(program)
        .args(args)
        .stdout(out_file.as_file().try_clone().map_err(|e| e.to_string())?)
        .stderr(err_file.as_file().try_clone().map_err(|e| e.to_string())?)
        .spawn()
        .map_err(|e| format!("cannot start {}: {e}", program.display()))?;
    let started = std::time::Instant::now();
    let status = loop {
        let out_len = out_file
            .as_file()
            .metadata()
            .map_err(|e| e.to_string())?
            .len();
        if out_len > max_stdout {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("worker output exceeds {max_stdout} bytes"));
        }
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            break status;
        }
        if started.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            return Err("worker invocation timed out".into());
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    out_file
        .seek(SeekFrom::Start(0))
        .map_err(|e| e.to_string())?;
    let mut stdout = Vec::new();
    out_file
        .take(max_stdout + 1)
        .read_to_end(&mut stdout)
        .map_err(|e| e.to_string())?;
    if stdout.len() as u64 > max_stdout {
        return Err(format!("worker output exceeds {max_stdout} bytes"));
    }
    err_file
        .seek(SeekFrom::Start(0))
        .map_err(|e| e.to_string())?;
    let mut stderr = Vec::new();
    err_file
        .take(64 * 1024)
        .read_to_end(&mut stderr)
        .map_err(|e| e.to_string())?;
    Ok((
        status.code(),
        stdout,
        String::from_utf8_lossy(&stderr).into_owned(),
    ))
}

fn capabilities(request: tiny_http::Request, state: &State, kind: Option<&str>) {
    let program = match kind {
        Some("modeling") => &state.modeling_worker,
        Some("product") => &state.product_worker,
        _ => return respond_error(request, 400, "kind must be modeling or product"),
    };
    let args = vec![
        "--jobs-root".to_owned(),
        state.jobs_root.display().to_string(),
        "capabilities".to_owned(),
    ];
    match run_capped(program, &args, Duration::from_secs(30), 1024 * 1024) {
        Ok((Some(0), stdout, _)) => match serde_json::from_slice::<serde_json::Value>(&stdout) {
            Ok(value) => respond_json(request, 200, &value),
            Err(e) => respond_error(request, 502, format!("worker capabilities: {e}")),
        },
        Ok((_, _, stderr)) => respond_error(request, 502, format!("worker failed: {stderr}")),
        Err(e) => respond_error(request, 502, e),
    }
}

fn limits_payload(store: &JobStore) -> Result<serde_json::Value, String> {
    serde_json::to_value(ExecutionDefaults {
        protocol_version: JOB_PROTOCOL_VERSION,
        supported: supports_execution_limits(),
        limits: store.execution_defaults().map_err(|e| e.to_string())?,
    })
    .map_err(|e| e.to_string())
}

fn execution_limits(request: tiny_http::Request, state: &State) {
    match open_store(state).and_then(|store| limits_payload(&store)) {
        Ok(value) => respond_json(request, 200, &value),
        Err(e) => respond_error(request, 400, e),
    }
}

fn set_execution_limits(mut request: tiny_http::Request, state: &State) {
    let body = match read_body(&mut request, MAX_JSON_BODY) {
        Ok(body) => body,
        Err(e) => return respond_error(request, 413, e),
    };
    #[derive(Deserialize)]
    struct Body {
        max_address_space_bytes: Option<u64>,
        #[serde(default)]
        clear: bool,
    }
    let parsed: Body = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(e) => return respond_error(request, 400, e.to_string()),
    };
    let limits = match (parsed.max_address_space_bytes, parsed.clear) {
        (Some(bytes), false) => Some(ExecutionLimits {
            max_address_space_bytes: bytes,
        }),
        (None, true) => None,
        _ => {
            return respond_error(
                request,
                400,
                "Set a positive address-space byte limit or explicitly clear it",
            );
        }
    };
    match open_store(state).and_then(|store| {
        store
            .set_execution_defaults(limits)
            .map_err(|e| e.to_string())?;
        limits_payload(&store)
    }) {
        Ok(value) => respond_json(request, 200, &value),
        Err(e) => respond_error(request, 400, e),
    }
}

fn service_status_route(request: tiny_http::Request, state: &State) {
    match open_store(state)
        .and_then(|store| service_status(&store).map_err(|e| e.to_string()))
        .and_then(|status| serde_json::to_value(status).map_err(|e| e.to_string()))
    {
        Ok(value) => respond_json(request, 200, &value),
        Err(e) => respond_error(request, 400, e),
    }
}

fn service_stop(request: tiny_http::Request, state: &State) {
    match open_store(state)
        .and_then(|store| request_service_stop(&store).map_err(|e| e.to_string()))
    {
        Ok(stop_requested) => respond_json(
            request,
            200,
            &serde_json::json!({"protocol_version": JOB_PROTOCOL_VERSION, "stop_requested": stop_requested}),
        ),
        Err(e) => respond_error(request, 400, e),
    }
}

#[derive(Deserialize)]
struct SubmitBody {
    project_json: String,
    study_id: String,
    job_id: Option<String>,
    max_address_space_bytes: Option<u64>,
    #[serde(default)]
    unlimited_address_space: bool,
}

fn submit(mut request: tiny_http::Request, state: &State) {
    let body = match read_body(&mut request, MAX_JSON_BODY) {
        Ok(body) => body,
        Err(e) => return respond_error(request, 413, e),
    };
    let parsed: SubmitBody = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(e) => return respond_error(request, 400, e.to_string()),
    };
    if parsed.max_address_space_bytes.is_some() && parsed.unlimited_address_space {
        return respond_error(
            request,
            400,
            "max_address_space_bytes conflicts with unlimited_address_space",
        );
    }
    let snapshot = parsed.project_json.as_bytes();
    let outcome = (|| -> Result<serde_json::Value, String> {
        let document = ProjectDocument::decode(&parsed.project_json).map_err(|e| e.to_string())?;
        document
            .execution_worker(&parsed.study_id)
            .map_err(|e| e.to_string())?;
        let hash = format!("{:x}", Sha256::digest(snapshot));
        let id = parsed
            .job_id
            .clone()
            .unwrap_or_else(|| format!("{}-{}", parsed.study_id, &hash[..12]));
        let store = open_store(state)?;
        let record =
            if parsed.max_address_space_bytes.is_some() || parsed.unlimited_address_space {
                store.submit_with_limits(
                    &id,
                    &document.name,
                    &parsed.study_id,
                    snapshot,
                    parsed.max_address_space_bytes.map(|bytes| ExecutionLimits {
                        max_address_space_bytes: bytes,
                    }),
                )
            } else {
                store.submit_configured(&id, &document.name, &parsed.study_id, snapshot)
            }
            .map_err(|e| e.to_string())?;
        serde_json::to_value(record).map_err(|e| e.to_string())
    })();
    match outcome {
        Ok(value) => respond_json(request, 200, &value),
        Err(e) => respond_error(request, 400, e),
    }
}

fn list(request: tiny_http::Request, state: &State) {
    match open_store(state)
        .and_then(|store| store.list().map_err(|e| e.to_string()))
        .and_then(|records| serde_json::to_value(records).map_err(|e| e.to_string()))
    {
        Ok(value) => respond_json(request, 200, &value),
        Err(e) => respond_error(request, 400, e),
    }
}

fn load(request: tiny_http::Request, state: &State, id: &str) {
    match open_store(state)
        .and_then(|store| store.load(id).map_err(|e| e.to_string()))
        .and_then(|record| serde_json::to_value(record).map_err(|e| e.to_string()))
    {
        Ok(value) => respond_json(request, 200, &value),
        Err(e) => respond_error(request, 404, e),
    }
}

fn cancel(request: tiny_http::Request, state: &State, id: &str) {
    match open_store(state)
        .and_then(|store| store.request_cancel(id).map_err(|e| e.to_string()))
        .and_then(|record| serde_json::to_value(record).map_err(|e| e.to_string()))
    {
        Ok(value) => respond_json(request, 200, &value),
        Err(e) => respond_error(request, 400, e),
    }
}

fn resume(mut request: tiny_http::Request, state: &State, id: &str) {
    let body = match read_body(&mut request, MAX_JSON_BODY) {
        Ok(body) => body,
        Err(e) => return respond_error(request, 413, e),
    };
    #[derive(Deserialize)]
    struct Body {
        new_job_id: String,
    }
    let parsed: Body = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(e) => return respond_error(request, 400, e.to_string()),
    };
    match open_store(state)
        .and_then(|store| {
            store
                .submit_resume(id, &parsed.new_job_id)
                .map_err(|e| e.to_string())
        })
        .and_then(|record| serde_json::to_value(record).map_err(|e| e.to_string()))
    {
        Ok(value) => respond_json(request, 200, &value),
        Err(e) => respond_error(request, 400, e),
    }
}

/// Canonical job directory after proving the record exists in the store.
fn job_dir(state: &State, id: &str) -> Result<PathBuf, String> {
    if id.is_empty() || id.contains(['/', '\\']) || id.split('.').any(|part| part.is_empty()) {
        return Err("invalid job id".into());
    }
    open_store(state)?.load(id).map_err(|e| e.to_string())?;
    let dir = state.jobs_root.join(id);
    let canonical = dir.canonicalize().map_err(|e| e.to_string())?;
    let root = state.jobs_root.canonicalize().map_err(|e| e.to_string())?;
    if !canonical.starts_with(&root) || canonical == root {
        return Err("job directory escapes the store".into());
    }
    Ok(canonical)
}

fn collect_manifest(
    base: &Path,
    dir: &Path,
    out: &mut Vec<serde_json::Value>,
) -> Result<(), String> {
    for entry in std::fs::read_dir(dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        let file_type = entry.file_type().map_err(|e| e.to_string())?;
        if file_type.is_dir() {
            collect_manifest(base, &path, out)?;
        } else if file_type.is_file() {
            if out.len() >= MAX_MANIFEST_ENTRIES {
                return Err("job directory exceeds the mirror entry budget".into());
            }
            let metadata = entry.metadata().map_err(|e| e.to_string())?;
            let modified_unix_ms = metadata
                .modified()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|duration| duration.as_millis() as u64)
                .unwrap_or(0);
            let relative = path
                .strip_prefix(base)
                .map_err(|e| e.to_string())?
                .to_string_lossy()
                .replace('\\', "/");
            out.push(serde_json::json!({
                "path": relative,
                "size": metadata.len(),
                "modified_unix_ms": modified_unix_ms,
            }));
        }
    }
    Ok(())
}

fn manifest(request: tiny_http::Request, state: &State, id: &str) {
    let outcome = job_dir(state, id).and_then(|dir| {
        let mut files = Vec::new();
        collect_manifest(&dir, &dir, &mut files)?;
        files.sort_by(|a, b| a["path"].as_str().cmp(&b["path"].as_str()));
        Ok(serde_json::json!({"job_id": id, "files": files}))
    });
    match outcome {
        Ok(value) => respond_json(request, 200, &value),
        Err(e) => respond_error(request, 404, e),
    }
}

fn download(request: tiny_http::Request, state: &State, id: &str, query: &str) {
    let outcome = (|| -> Result<Vec<u8>, (u16, String)> {
        let relative = query_param(query, "path").ok_or((400, "missing path".to_owned()))?;
        if relative.is_empty()
            || relative.starts_with('/')
            || relative
                .split('/')
                .any(|part| part.is_empty() || part == "." || part == "..")
        {
            return Err((400, "invalid file path".to_owned()));
        }
        let dir = job_dir(state, id).map_err(|e| (404, e))?;
        let mut candidate = dir.clone();
        for part in relative.split('/') {
            candidate.push(part);
        }
        let canonical = candidate.canonicalize().map_err(|e| (404, e.to_string()))?;
        if !canonical.starts_with(&dir) || !canonical.is_file() {
            return Err((404, "file escapes the job directory".to_owned()));
        }
        let metadata = std::fs::metadata(&canonical).map_err(|e| (404, e.to_string()))?;
        if metadata.len() > MAX_FILE_BYTES {
            return Err((413, "file exceeds the mirror budget".to_owned()));
        }
        std::fs::read(&canonical).map_err(|e| (500, e.to_string()))
    })();
    match outcome {
        Ok(bytes) => respond_bytes(request, 200, bytes),
        Err((status, message)) => respond_error(request, status, message),
    }
}

const MODELING_STATELESS: &[&str] = &["import-studio-whole", "import-driver", "capabilities"];
const PRODUCT_STATELESS: &[&str] = &[
    "preview",
    "guide-driver",
    "guide-design-voltage",
    "import-studio-bem",
    "import-speaker-lab",
    "capabilities",
];

#[derive(Deserialize)]
struct StatelessBody {
    kind: String,
    args: Vec<String>,
    #[serde(default)]
    files: std::collections::BTreeMap<String, String>,
    #[serde(default = "default_timeout_seconds")]
    timeout_seconds: u64,
    #[serde(default = "default_max_stdout")]
    max_stdout_bytes: u64,
}

fn default_timeout_seconds() -> u64 {
    120
}

fn default_max_stdout() -> u64 {
    32 * 1024 * 1024
}

/// Uploaded names are store-relative paths whose every component is a
/// plain file name, so referenced asset layouts survive the round trip.
fn valid_file_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 256
        && name.split('/').all(|part| {
            !part.is_empty()
                && part.len() <= 128
                && part
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
                && !part.starts_with('.')
        })
}

fn stateless(mut request: tiny_http::Request, state: &State) {
    let body = match read_body(&mut request, MAX_STATELESS_BODY) {
        Ok(body) => body,
        Err(e) => return respond_error(request, 413, e),
    };
    let parsed: StatelessBody = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(e) => return respond_error(request, 400, e.to_string()),
    };
    let outcome = (|| -> Result<serde_json::Value, (u16, String)> {
        let bad_request = |message: &str| (400, message.to_owned());
        let (program, allowed): (&PathBuf, &[&str]) = match parsed.kind.as_str() {
            "modeling" => (&state.modeling_worker, MODELING_STATELESS),
            "product" => (&state.product_worker, PRODUCT_STATELESS),
            _ => return Err(bad_request("kind must be modeling or product")),
        };
        let Some(subcommand) = parsed.args.first() else {
            return Err(bad_request("args must start with a subcommand"));
        };
        if !allowed.contains(&subcommand.as_str()) {
            return Err(bad_request("subcommand is not allowlisted for remote use"));
        }
        if parsed.args.len() > 32 {
            return Err(bad_request("too many worker arguments"));
        }
        if parsed.timeout_seconds == 0 || parsed.timeout_seconds > 3600 {
            return Err(bad_request("timeout_seconds out of range"));
        }
        if parsed.max_stdout_bytes == 0 || parsed.max_stdout_bytes > 512 * 1024 * 1024 {
            return Err(bad_request("max_stdout_bytes out of range"));
        }
        let incoming = state.jobs_root.join("incoming");
        std::fs::create_dir_all(&incoming).map_err(|e| (500, e.to_string()))?;
        let scratch = tempfile::tempdir_in(&incoming).map_err(|e| (500, e.to_string()))?;
        let mut written: std::collections::BTreeMap<String, PathBuf> =
            std::collections::BTreeMap::new();
        for (name, encoded) in &parsed.files {
            if !valid_file_name(name) {
                return Err(bad_request("invalid uploaded file name"));
            }
            let bytes = BASE64
                .decode(encoded)
                .map_err(|e| bad_request(&format!("invalid base64 for {name}: {e}")))?;
            let mut path = scratch.path().to_path_buf();
            for part in name.split('/') {
                path.push(part);
            }
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| (500, e.to_string()))?;
            }
            std::fs::write(&path, bytes).map_err(|e| (500, e.to_string()))?;
            written.insert(name.clone(), path);
        }
        let mut args: Vec<String> = vec![
            "--jobs-root".to_owned(),
            scratch.path().join("absent-store").display().to_string(),
        ];
        for arg in &parsed.args {
            if let Some(name) = arg
                .strip_prefix("{file:")
                .and_then(|rest| rest.strip_suffix('}'))
            {
                let path = written
                    .get(name)
                    .ok_or_else(|| bad_request("placeholder references an unknown file"))?;
                args.push(path.display().to_string());
            } else if arg.contains(['/', '\\']) || arg == "--jobs-root" {
                return Err(bad_request(
                    "arguments must not contain paths; use {file:name} placeholders",
                ));
            } else {
                args.push(arg.clone());
            }
        }
        run_capped(
            program,
            &args,
            Duration::from_secs(parsed.timeout_seconds),
            parsed.max_stdout_bytes,
        )
        .map(|(exit_code, stdout, stderr)| {
            serde_json::json!({
                "exit_code": exit_code,
                "stdout_base64": BASE64.encode(&stdout),
                "stderr_tail": stderr,
            })
        })
        .map_err(|e| (502, e))
    })();
    match outcome {
        Ok(value) => respond_json(request, 200, &value),
        Err((status, message)) => respond_error(request, status, message),
    }
}
