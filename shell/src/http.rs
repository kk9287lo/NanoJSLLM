//! Zero-dependency multi-threaded HTTP/1.1 Keep-Alive server with COOP/COEP/CORP isolation
//! (unlocking SharedArrayBuffer + 12-thread WASM SIMD128), parallel NVMe streaming, native Strata SSD cache,
//! AVX2+FMA compute endpoints, and atomic NanoJSLLM hot-updater APIs.

use crate::gpu_probe::{global_telemetry, EndpointRegistryGuard};
use crate::nvme::{self, NvmeHub};
use crate::simd;
use crate::ssd_cache::SsdCacheStore;
use crate::updater::{RuntimeUpdater, UpdateOutcome};
use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

static PROFILE_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

const MAX_STD_BODY_BYTES: usize = 32 * 1024 * 1024;
const MAX_UPLOAD_BODY_BYTES: usize = 512 * 1024 * 1024;
const MAX_HEADER_LINE_BYTES: usize = 16 * 1024;
const HEADER_READ_DEADLINE_SECS: u64 = 10;
const MAX_HTTP_CONNS: usize = 64;

/// OS-native socket readability poll (`WSAPoll` on Windows / `poll` on Unix) to avoid busy-sleep polling.
/// Returns `> 0` readable, `0` timeout, `< 0` error (caller backs off).
#[cfg(windows)]
fn wait_listener_readable(listener: &TcpListener, timeout_ms: i32) -> i32 {
    use std::os::windows::io::AsRawSocket;
    #[repr(C)]
    struct WsaPollFd {
        fd: usize,
        events: i16,
        revents: i16,
    }
    const POLLRDNORM: i16 = 0x0100;
    #[link(name = "ws2_32")]
    extern "system" {
        fn WSAPoll(fd_array: *mut WsaPollFd, fds: u32, timeout: i32) -> i32;
    }
    let mut pfd = WsaPollFd {
        fd: listener.as_raw_socket() as usize,
        events: POLLRDNORM,
        revents: 0,
    };
    unsafe { WSAPoll(&mut pfd, 1, timeout_ms) }
}

#[cfg(unix)]
fn wait_listener_readable(listener: &TcpListener, timeout_ms: i32) -> i32 {
    use std::os::unix::io::AsRawFd;
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
    type NfdsT = u32;
    #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "freebsd")))]
    type NfdsT = usize;
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    const POLLIN: i16 = 0x0001;
    extern "C" {
        fn poll(fds: *mut PollFd, nfds: NfdsT, timeout: i32) -> i32;
    }
    let mut pfd = PollFd {
        fd: listener.as_raw_fd(),
        events: POLLIN,
        revents: 0,
    };
    unsafe { poll(&mut pfd, 1, timeout_ms) }
}

/// Bounded HTTP line reader enforcing BOTH max line byte cap AND cumulative wall-clock Slowloris deadline!
fn read_line_bounded_deadline(
    reader: &mut BufReader<TcpStream>,
    max_len: usize,
    deadline: Instant,
) -> io::Result<Option<String>> {
    let mut out = Vec::with_capacity(256);
    loop {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "header deadline exceeded"));
        }
        let _ = reader.get_ref().set_read_timeout(Some(rem));
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            return if out.is_empty() {
                Ok(None)
            } else {
                Ok(Some(String::from_utf8_lossy(&out).into_owned()))
            };
        }
        if let Some(nl) = buf.iter().position(|&b| b == b'\n') {
            let take = nl + 1;
            if out.len() + take > max_len {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "line too long"));
            }
            out.extend_from_slice(&buf[..take]);
            reader.consume(take);
            return Ok(Some(String::from_utf8_lossy(&out).into_owned()));
        }
        let avail = buf.len();
        if out.len() + avail > max_len {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "line too long"));
        }
        out.extend_from_slice(buf);
        reader.consume(avail);
    }
}

const SHELL_UI_HTML: &str = include_str!("shell_ui.html");

pub struct AppState {
    pub token: String,
    pub port: u16,
    pub initial_model_id: Option<String>,
    pub initial_page: String,
    pub nvme: NvmeHub,
    pub ssd: SsdCacheStore,
    pub updater: RuntimeUpdater,
    pub shutdown: AtomicBool,
}

pub fn spawn_server(
    listener: TcpListener,
    state: Arc<AppState>,
) -> thread::JoinHandle<()> {
    let actual_port = listener.local_addr().map(|a| a.port()).unwrap_or(state.port);
    global_telemetry().set_server_port(actual_port);
    let endpoint_guard = EndpointRegistryGuard::register(actual_port).ok();
    let _ = listener.set_nonblocking(true);
    let active_conns = Arc::new(AtomicUsize::new(0));
    thread::spawn(move || {
        let _endpoint_guard = endpoint_guard;
        while !state.shutdown.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _addr)) => {
                    let prev = active_conns.fetch_add(1, Ordering::AcqRel);
                    if prev >= MAX_HTTP_CONNS {
                        active_conns.fetch_sub(1, Ordering::AcqRel);
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
                        let mut w = BufWriter::new(stream);
                        let _ = write_resp(&mut w, 503, "text/plain", b"Too Many Connections", false);
                        continue;
                    }
                    let st = Arc::clone(&state);
                    let ac = Arc::clone(&active_conns);
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_nodelay(true);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
                    if thread::Builder::new()
                        .name("nano-http".into())
                        .spawn(move || {
                        struct DropCnt(Arc<AtomicUsize>);
                        impl Drop for DropCnt {
                            fn drop(&mut self) {
                                self.0.fetch_sub(1, Ordering::AcqRel);
                            }
                        }
                        let _g = DropCnt(ac);
                        let _ = handle_connection(stream, st);
                    })
                    .is_err()
                    {
                        active_conns.fetch_sub(1, Ordering::AcqRel);
                    }
                }
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                    if wait_listener_readable(&listener, 50) < 0 {
                        thread::sleep(Duration::from_millis(10));
                    }
                }
                Err(_) => {
                    thread::sleep(Duration::from_millis(16));
                }
            }
        }
    })
}

fn handle_connection(stream: TcpStream, state: Arc<AppState>) -> io::Result<()> {
    let mut writer = BufWriter::with_capacity(65536, stream.try_clone()?);
    let mut reader = BufReader::with_capacity(65536, stream);

    // Keep-Alive loop: avoids TCP handshake latency across hundreds of NVMe expert slice reads
    let mut empty_lines = 0usize;
    let mut req_i = 0usize;
    let mut first_deadline = Some(Instant::now() + Duration::from_secs(HEADER_READ_DEADLINE_SECS));
    while req_i < 4096 {
        let req_deadline = first_deadline
            .unwrap_or_else(|| Instant::now() + Duration::from_secs(30));
        let req_line = match read_line_bounded_deadline(&mut reader, MAX_HEADER_LINE_BYTES, req_deadline) {
            Ok(Some(v)) => v,
            Ok(None) => return Ok(()),
            Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                write_resp(&mut writer, 400, "text/plain", b"Request Line Too Long", false)?;
                return Ok(());
            }
            Err(e) if e.kind() == io::ErrorKind::TimedOut || e.kind() == io::ErrorKind::WouldBlock => {
                if req_i == 0 {
                    let _ = write_resp(&mut writer, 408, "text/plain", b"Request Header Timeout", false);
                }
                return Ok(());
            }
            Err(_) => return Ok(()),
        };
        let trimmed = req_line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            empty_lines += 1;
            if empty_lines > 2 {
                return Ok(());
            }
            continue;
        }
        empty_lines = 0;
        let hdr_deadline = first_deadline
            .take()
            .unwrap_or_else(|| Instant::now() + Duration::from_secs(HEADER_READ_DEADLINE_SECS));
        req_i += 1;
        let mut parts = trimmed.split_whitespace();
        let method = parts.next().unwrap_or("GET").to_string();
        let target = parts.next().unwrap_or("/").to_string();

        let mut headers: HashMap<String, String> = HashMap::new();
        let mut cl_conflict = false;
        let mut hdr_count = 0usize;
        loop {
            let line = match read_line_bounded_deadline(&mut reader, MAX_HEADER_LINE_BYTES, hdr_deadline) {
                Ok(Some(l)) => l,
                Ok(None) => return Ok(()),
                Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                    write_resp(&mut writer, 400, "text/plain", b"Headers Too Large", false)?;
                    return Ok(());
                }
                Err(e) if e.kind() == io::ErrorKind::TimedOut || e.kind() == io::ErrorKind::WouldBlock => {
                    write_resp(&mut writer, 408, "text/plain", b"Request Header Timeout", false)?;
                    return Ok(());
                }
                Err(_) => return Ok(()),
            };
            let lt = line.trim_end_matches(&['\r', '\n'][..]);
            if lt.is_empty() {
                break;
            }
            hdr_count += 1;
            if hdr_count > 64 {
                write_resp(&mut writer, 400, "text/plain", b"Headers Too Large", false)?;
                return Ok(());
            }
            if let Some((k, v)) = lt.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                let val = v.trim().to_string();
                if kl == "content-length" {
                    if let Some(prev) = headers.get(&kl) {
                        if prev != &val {
                            cl_conflict = true;
                        }
                    }
                }
                headers.insert(kl, val);
            }
        }
        // Restore standard body read timeout once headers are complete
        let _ = reader.get_ref().set_read_timeout(Some(Duration::from_secs(30)));

        // Block RFC 9112 Transfer-Encoding / duplicate Content-Length request smuggling on Keep-Alive
        if cl_conflict || headers.contains_key("transfer-encoding") {
            write_resp(&mut writer, 400, "text/plain", b"Unsupported or conflicting framing headers", false)?;
            return Ok(());
        }

        let (path_raw, query_raw) = target.split_once('?').unwrap_or((&target, ""));
        let query = parse_query(query_raw);

        let content_len: usize = match headers.get("content-length") {
            Some(s) => match s.parse::<usize>() {
                Ok(v) => v,
                Err(_) => {
                    write_resp(&mut writer, 400, "text/plain", b"Bad Content-Length", false)?;
                    return Ok(());
                }
            },
            None => 0,
        };
        // Authenticate BEFORE allocating/reading large bodies for ALL protected endpoints!
        let needs_token_early = matches!(
            (method.as_str(), path_raw),
            ("POST", "/__nano/update/upload")
                | ("POST", "/__nano/update/dir")
                | ("POST", "/__nano/update/url")
                | ("POST", "/__nano/update/rebuild")
                | ("POST", "/__nano/update/rollback")
                | ("PUT", "/__nano/ssd/put")
                | ("POST", "/__nano/ssd/put")
                | ("DELETE", "/__nano/ssd/del")
                | ("POST", "/__nano/ssd/del")
                | ("DELETE", "/__nano/ssd/clear")
                | ("POST", "/__nano/ssd/clear")
                | ("POST", "/__nano/model/register")
                | ("POST", "/__nano/model/pick")
                | ("POST", "/__nano/model/pick-folder")
                | ("POST", "/__nano/cache/clear")
                | ("POST", "/__nano/simd/bench")
                | ("GET", "/__nano/simd/bench")
                | ("POST", "/__nano/simd/q8_0")
                | ("POST", "/v1/telemetry/profile")
                | ("POST", "/betelgeuse/telemetry/profile")
        );
        if needs_token_early && !check_token(&state, &headers, &query) {
            write_resp(&mut writer, 403, "application/json", b"{\"ok\":false,\"why\":\"forbidden\"}", false)?;
            return Ok(());
        }
        // Enforce 32 MiB cap for standard endpoints and 512 MiB only for authenticated upload/SSD-put routes
        let max_body = if matches!(
            (method.as_str(), path_raw),
            ("POST", "/__nano/update/upload") | ("PUT", "/__nano/ssd/put") | ("POST", "/__nano/ssd/put")
        ) {
            MAX_UPLOAD_BODY_BYTES
        } else {
            MAX_STD_BODY_BYTES
        };
        if content_len > max_body {
            write_resp(&mut writer, 413, "text/plain", b"Payload Too Large", false)?;
            return Ok(());
        }
        let mut body = vec![0u8; content_len];
        if content_len > 0 {
            reader.read_exact(&mut body)?;
        }

        let keep_alive = headers
            .get("connection")
            .map(|c| !c.eq_ignore_ascii_case("close"))
            .unwrap_or(true);

        dispatch(
            &mut writer,
            &state,
            &method,
            path_raw,
            &query,
            &headers,
            &body,
            keep_alive,
        )?;

        if !keep_alive || state.shutdown.load(Ordering::Relaxed) {
            return Ok(());
        }
    }
    Ok(())
}

fn check_token(state: &AppState, headers: &HashMap<String, String>, _query: &HashMap<String, String>) -> bool {
    if state.token.is_empty() {
        return false;
    }
    if let Some(h) = headers.get("x-nano-token") {
        if crate::supervisor::constant_time_eq(h.as_bytes(), state.token.as_bytes()) {
            return true;
        }
    }
    if let Some(auth) = headers.get("authorization") {
        let a = auth.trim();
        let tok = if a.len() >= 7 && a[..7].eq_ignore_ascii_case("bearer ") {
            a[7..].trim()
        } else {
            a
        };
        if crate::supervisor::constant_time_eq(tok.as_bytes(), state.token.as_bytes()) {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn dispatch(
    w: &mut BufWriter<TcpStream>,
    state: &Arc<AppState>,
    method: &str,
    path: &str,
    query: &HashMap<String, String>,
    headers: &HashMap<String, String>,
    body: &[u8],
    keep_alive: bool,
) -> io::Result<()> {
    if method == "OPTIONS" {
        return write_resp(w, 204, "text/plain", &[], keep_alive);
    }

    match (method, path) {
        ("GET", "/") | ("GET", "/__shell") | ("GET", "/__shell/") => {
            let init_model = state
                .initial_model_id
                .as_deref()
                .unwrap_or("");
            let safe_js_lit = |s: &str| json_str(s).replace("</", "<\\/");
            let html = SHELL_UI_HTML
                .replace("__NANO_TOKEN_JSON__", &safe_js_lit(&state.token))
                .replace("__NANO_INIT_PAGE_JSON__", &safe_js_lit(&state.initial_page))
                .replace("__NANO_INIT_MODEL_JSON__", &safe_js_lit(init_model));
            write_resp(w, 200, "text/html; charset=utf-8", html.as_bytes(), keep_alive)
        }
        ("GET", "/__nano/bridge.js") => {
            let js = build_bridge_js(&state.token, state.port);
            write_resp(
                w,
                200,
                "application/javascript; charset=utf-8",
                js.as_bytes(),
                keep_alive,
            )
        }
        ("GET", "/__nano/info") => {
            let cpu = simd::detect_cpu();
            let (c_used, c_cap, c_items, b_read, c_hits, c_miss, b_calls) = state.nvme.cache_stats();
            let (ssd_cnt, ssd_bytes) = state.ssd.stats();
            let up = state.updater.status();
            let tot = c_hits + c_miss;
            let hit_pct = if tot > 0 {
                ((c_hits as f64) * 100.0 / (tot as f64) * 10.0).round() / 10.0
            } else {
                0.0
            };
            let exe_bytes = std::env::current_exe()
                .ok()
                .and_then(|p| fs::metadata(p).ok())
                .map(|m| m.len())
                .unwrap_or(0);
            let json = format!(
                "{{\"ok\":true,\"shellVersion\":\"{}\",\"port\":{},\"exeBytes\":{},\"cpu\":{{\"arch\":{},\"isa\":{},\"threads\":{},\"avx2Fma\":{}}},\"nvme\":{{\"cacheUsedBytes\":{},\"cacheCapBytes\":{},\"cacheItems\":{},\"bytesRead\":{},\"cacheHits\":{},\"cacheMisses\":{},\"hitPct\":{},\"batchCalls\":{}}},\"ssd\":{{\"count\":{},\"totalBytes\":{},\"dir\":{}}},\"runtime\":{{\"dir\":{},\"version\":{},\"buildId\":{},\"srcDirty\":{},\"hasNodeSrc\":{},\"backups\":{}}}}}",
                env!("CARGO_PKG_VERSION"),
                state.port,
                exe_bytes,
                json_str(cpu.arch),
                json_str(cpu.isa),
                cpu.threads,
                cpu.avx2_fma,
                c_used,
                c_cap,
                c_items,
                b_read,
                c_hits,
                c_miss,
                hit_pct,
                b_calls,
                ssd_cnt,
                ssd_bytes,
                json_str(&state.ssd.root_dir().to_string_lossy()),
                json_str(&up.runtime_dir),
                json_str(&up.version),
                json_str(&up.build_id),
                up.src_dirty,
                up.has_node_src,
                up.backups.len()
            );
            write_resp(w, 200, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
        }
        ("GET", "/__nano/models") => {
            // Re-scan default model/ directory dynamically so newly dropped files appear immediately
            let def_models = state.updater.runtime_dir().join("model");
            if def_models.is_dir() {
                state.nvme.scan_dir(&def_models);
            }
            let list = state.nvme.list();
            let mut items = String::from("[");
            for (i, m) in list.iter().enumerate() {
                if i > 0 {
                    items.push(',');
                }
                items.push_str(&format!(
                    "{{\"id\":{},\"name\":{},\"byteLength\":{},\"path\":{}}}",
                    json_str(&m.id),
                    json_str(&m.name),
                    m.byte_length,
                    json_str(&m.path.to_string_lossy())
                ));
            }
            items.push(']');
            let json = format!("{{\"ok\":true,\"models\":{}}}", items);
            write_resp(w, 200, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
        }
        ("POST", "/__nano/model/pick") => {
            if !check_token(state, headers, query) {
                return write_resp(w, 403, "application/json", b"{\"ok\":false,\"why\":\"forbidden\"}", keep_alive);
            }
            let init_dir = state.updater.runtime_dir().join("model");
            let init_opt = if init_dir.is_dir() { Some(init_dir.as_path()) } else { None };
            match nvme::pick_local_model_dialog(init_opt) {
                Some(p) => match state.nvme.register_path(&p) {
                    Ok(m) => {
                        let json = format!(
                            "{{\"ok\":true,\"model\":{{\"id\":{},\"name\":{},\"byteLength\":{},\"path\":{}}}}}",
                            json_str(&m.id),
                            json_str(&m.name),
                            m.byte_length,
                            json_str(&m.path.to_string_lossy())
                        );
                        write_resp(w, 200, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
                    }
                    Err(e) => {
                        let json = format!("{{\"ok\":false,\"why\":{}}}", json_str(&e.to_string()));
                        write_resp(w, 400, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
                    }
                },
                None => write_resp(
                    w,
                    200,
                    "application/json; charset=utf-8",
                    b"{\"ok\":false,\"cancelled\":true}",
                    keep_alive,
                ),
            }
        }
        ("POST", "/__nano/model/pick-folder") => {
            if !check_token(state, headers, query) {
                return write_resp(w, 403, "application/json", b"{\"ok\":false,\"why\":\"forbidden\"}", keep_alive);
            }
            match nvme::pick_folder_dialog(std::ptr::null_mut(), "Select NanoJSLLM Models Folder") {
                Some(dir) => {
                    let added = state.nvme.scan_dir(&dir);
                    let json = format!(
                        "{{\"ok\":true,\"path\":{},\"added\":{}}}",
                        json_str(&dir.to_string_lossy()),
                        added
                    );
                    write_resp(w, 200, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
                }
                None => write_resp(
                    w,
                    200,
                    "application/json; charset=utf-8",
                    b"{\"ok\":false,\"cancelled\":true}",
                    keep_alive,
                ),
            }
        }
        ("POST", "/__nano/model/register") => {
            if !check_token(state, headers, query) {
                return write_resp(w, 403, "application/json", b"{\"ok\":false,\"why\":\"forbidden\"}", keep_alive);
            }
            let txt = String::from_utf8_lossy(body);
            let p_str = extract_json_str(&txt, "path").unwrap_or_default();
            let p = Path::new(&p_str);
            if p.is_dir() {
                let added = state.nvme.scan_dir(p);
                let json = format!("{{\"ok\":true,\"added\":{}}}", added);
                return write_resp(w, 200, "application/json; charset=utf-8", json.as_bytes(), keep_alive);
            }
            match state.nvme.register_path(p) {
                Ok(m) => {
                    let json = format!(
                        "{{\"ok\":true,\"model\":{{\"id\":{},\"name\":{},\"byteLength\":{},\"path\":{}}}}}",
                        json_str(&m.id),
                        json_str(&m.name),
                        m.byte_length,
                        json_str(&m.path.to_string_lossy())
                    );
                    write_resp(w, 200, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
                }
                Err(e) => {
                    let json = format!("{{\"ok\":false,\"why\":{}}}", json_str(&e.to_string()));
                    write_resp(w, 400, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
                }
            }
        }
        ("GET", "/__nano/model/read") => {
            let id = query.get("id").map(|s| s.as_str()).unwrap_or("");
            let off: u64 = query.get("off").and_then(|s| s.parse().ok()).unwrap_or(0);
            let len: usize = query.get("len").and_then(|s| s.parse().ok()).unwrap_or(0);
            match state.nvme.read_slice(id, off, len) {
                Ok(arc) => write_resp(w, 200, "application/octet-stream", &arc, keep_alive),
                Err(e) => write_resp(w, 404, "text/plain", e.to_string().as_bytes(), keep_alive),
            }
        }
        ("POST", "/__nano/model/batch") => {
            let id = query.get("id").map(|s| s.as_str()).unwrap_or("");
            if body.len() < 4 {
                return write_resp(w, 400, "text/plain", b"short batch header", keep_alive);
            }
            let count = u32::from_le_bytes([body[0], body[1], body[2], body[3]]) as usize;
            if count > 4096 || body.len() < 4 + count * 12 {
                return write_resp(w, 400, "text/plain", b"invalid batch body", keep_alive);
            }
            let mut ranges = Vec::with_capacity(count);
            for i in 0..count {
                let p = 4 + i * 12;
                let off = u64::from_le_bytes([
                    body[p],
                    body[p + 1],
                    body[p + 2],
                    body[p + 3],
                    body[p + 4],
                    body[p + 5],
                    body[p + 6],
                    body[p + 7],
                ]);
                let len = u32::from_le_bytes([body[p + 8], body[p + 9], body[p + 10], body[p + 11]])
                    as usize;
                ranges.push((off, len));
            }
            match state.nvme.read_batch(id, &ranges) {
                Ok(parts) => {
                    let mut total = 4 + parts.len() * 4;
                    for pt in &parts {
                        total += pt.len();
                    }
                    let mut meta = Vec::with_capacity(4 + parts.len() * 4);
                    meta.extend_from_slice(&(parts.len() as u32).to_le_bytes());
                    for pt in &parts {
                        meta.extend_from_slice(&(pt.len() as u32).to_le_bytes());
                    }
                    write_resp_parts(w, 200, "application/octet-stream", total, &meta, &parts, keep_alive)
                }
                Err(e) => write_resp(w, 404, "text/plain", e.to_string().as_bytes(), keep_alive),
            }
        }
        ("POST", "/__nano/cache/clear") => {
            if !check_token(state, headers, query) {
                return write_resp(w, 403, "application/json", b"{\"ok\":false,\"why\":\"forbidden\"}", keep_alive);
            }
            let freed = state.nvme.clear_cache();
            let json = format!("{{\"ok\":true,\"freedBytes\":{}}}", freed);
            write_resp(w, 200, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
        }
        // Native NVMe Strata 3-Tier SSD Cache Endpoints (`rust-nvme` backend for createSsdTierCache)
        ("GET", "/__nano/ssd/stats") => {
            let (cnt, tot) = state.ssd.stats();
            let json = format!(
                "{{\"ok\":true,\"backend\":\"rust-nvme\",\"count\":{},\"totalBytes\":{},\"dir\":{}}}",
                cnt,
                tot,
                json_str(&state.ssd.root_dir().to_string_lossy())
            );
            write_resp(w, 200, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
        }
        ("GET", "/__nano/ssd/stat") => {
            let key = query.get("key").map(|s| s.as_str()).unwrap_or("");
            match state.ssd.stat_len(key) {
                Some(len) => {
                    let json = format!("{{\"ok\":true,\"exists\":true,\"byteLength\":{}}}", len);
                    write_resp(w, 200, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
                }
                None => write_resp(
                    w,
                    200,
                    "application/json; charset=utf-8",
                    b"{\"ok\":true,\"exists\":false,\"byteLength\":0}",
                    keep_alive,
                ),
            }
        }
        ("GET", "/__nano/ssd/get") => {
            let key = query.get("key").map(|s| s.as_str()).unwrap_or("");
            match state.ssd.get(key) {
                Ok(data) => write_resp(w, 200, "application/octet-stream", &data, keep_alive),
                Err(_) => write_resp(w, 404, "text/plain", b"not_found", keep_alive),
            }
        }
        ("GET", "/__nano/ssd/range") => {
            let key = query.get("key").map(|s| s.as_str()).unwrap_or("");
            let off: u64 = query.get("off").and_then(|s| s.parse().ok()).unwrap_or(0);
            let len: usize = query.get("len").and_then(|s| s.parse().ok()).unwrap_or(0);
            match state.ssd.read_range(key, off, len) {
                Ok(data) => write_resp(w, 200, "application/octet-stream", &data, keep_alive),
                Err(_) => write_resp(w, 404, "text/plain", b"not_found", keep_alive),
            }
        }
        ("PUT", "/__nano/ssd/put") | ("POST", "/__nano/ssd/put") => {
            if !check_token(state, headers, query) {
                return write_resp(w, 403, "application/json", b"{\"ok\":false,\"why\":\"forbidden\"}", keep_alive);
            }
            let key = query.get("key").map(|s| s.as_str()).unwrap_or("");
            match state.ssd.put(key, body) {
                Ok(n) => {
                    let json = format!("{{\"ok\":true,\"bytes\":{}}}", n);
                    write_resp(w, 200, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
                }
                Err(e) => {
                    let json = format!("{{\"ok\":false,\"why\":{}}}", json_str(&e.to_string()));
                    write_resp(w, 400, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
                }
            }
        }
        ("DELETE", "/__nano/ssd/del") | ("POST", "/__nano/ssd/del") => {
            if !check_token(state, headers, query) {
                return write_resp(w, 403, "application/json", b"{\"ok\":false,\"why\":\"forbidden\"}", keep_alive);
            }
            let key = query.get("key").map(|s| s.as_str()).unwrap_or("");
            match state.ssd.delete(key) {
                Ok(removed) => {
                    let json = format!("{{\"ok\":true,\"removed\":{}}}", removed);
                    write_resp(w, 200, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
                }
                Err(e) => {
                    let json = format!("{{\"ok\":false,\"why\":{}}}", json_str(&e.to_string()));
                    write_resp(w, 400, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
                }
            }
        }
        ("GET", "/__nano/ssd/list") => {
            let prefix = query.get("prefix").map(|s| s.as_str()).unwrap_or("");
            let items = state.ssd.list_keys(prefix);
            let mut json = String::from("{\"ok\":true,\"files\":[");
            for (i, (nm, sz)) in items.iter().enumerate() {
                if i > 0 {
                    json.push(',');
                }
                json.push_str(&format!("{{\"name\":{},\"bytes\":{}}}", json_str(nm), sz));
            }
            json.push_str("]}");
            write_resp(w, 200, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
        }
        ("DELETE", "/__nano/ssd/clear") | ("POST", "/__nano/ssd/clear") => {
            if !check_token(state, headers, query) {
                return write_resp(w, 403, "application/json", b"{\"ok\":false,\"why\":\"forbidden\"}", keep_alive);
            }
            match state.ssd.clear() {
                Ok(n) => {
                    let json = format!("{{\"ok\":true,\"removed\":{}}}", n);
                    write_resp(w, 200, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
                }
                Err(e) => {
                    let json = format!("{{\"ok\":false,\"why\":{}}}", json_str(&e.to_string()));
                    write_resp(w, 500, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
                }
            }
        }
        // Native Rust AVX2+FMA Multi-Threaded SIMD Compute Benchmark & Q8_0 GEMV Offload
        ("POST", "/__nano/simd/bench") | ("GET", "/__nano/simd/bench") => {
            if !check_token(state, headers, query) {
                return write_resp(w, 403, "application/json", b"{\"ok\":false,\"why\":\"forbidden\"}", keep_alive);
            }
            let rows: usize = query.get("rows").and_then(|s| s.parse().ok()).unwrap_or(2560).clamp(1, 16384);
            let cols: usize = query.get("cols").and_then(|s| s.parse().ok()).unwrap_or(2560).clamp(1, 16384);
            let iters: usize = query.get("iters").and_then(|s| s.parse().ok()).unwrap_or(8).clamp(1, 64);
            let r = simd::run_micro_bench(rows, cols, iters);
            let json = format!(
                "{{\"ok\":true,\"isa\":{},\"threads\":{},\"rows\":{},\"cols\":{},\"iters\":{},\"ms\":{:.2},\"gflops\":{:.2},\"gbps\":{:.2},\"checksum\":{:.4}}}",
                json_str(r.isa),
                r.threads,
                r.rows,
                r.cols,
                r.iters,
                r.ms,
                r.gflops,
                r.gbps,
                r.checksum
            );
            write_resp(w, 200, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
        }
        ("POST", "/__nano/simd/q8_0") => {
            if !check_token(state, headers, query) {
                return write_resp(w, 403, "application/json", b"{\"ok\":false,\"why\":\"forbidden\"}", keep_alive);
            }
            let rows: usize = query.get("rows").and_then(|s| s.parse().ok()).unwrap_or(0);
            let cols: usize = query.get("cols").and_then(|s| s.parse().ok()).unwrap_or(0);
            let nb = cols / 32;
            let raw_bytes = rows.checked_mul(nb).and_then(|v| v.checked_mul(34));
            let x_bytes = cols.checked_mul(4);
            let total_need = raw_bytes.and_then(|r| x_bytes.and_then(|x| r.checked_add(x)));
            let Some(raw_bytes) = raw_bytes else {
                return write_resp(w, 400, "text/plain", b"invalid q8_0 payload", keep_alive);
            };
            if rows == 0 || cols == 0 || cols % 32 != 0 || total_need.map_or(true, |n| body.len() < n) {
                return write_resp(w, 400, "text/plain", b"invalid q8_0 payload", keep_alive);
            }
            let raw = &body[..raw_bytes];
            let mut x = Vec::with_capacity(cols);
            for i in 0..cols {
                let p = raw_bytes + i * 4;
                x.push(f32::from_le_bytes([body[p], body[p + 1], body[p + 2], body[p + 3]]));
            }
            let mut y = vec![0.0f32; rows];
            crate::simd_q8::matvec_quant_q8_into(8, raw, &x, rows, cols, &mut y);
            let mut out = Vec::with_capacity(y.len() * 4);
            for v in y {
                out.extend_from_slice(&v.to_le_bytes());
            }
            write_resp(w, 200, "application/octet-stream", &out, keep_alive)
        }
        // Zero-Rebuild Atomic NanoJSLLM Hot-Updater & Rollback Endpoints
        ("GET", "/__nano/update/status") => {
            let st = state.updater.status();
            let mut f_arr = String::from("[");
            for (i, f) in st.files.iter().enumerate() {
                if i > 0 {
                    f_arr.push(',');
                }
                f_arr.push_str(&format!(
                    "{{\"name\":{},\"bytes\":{},\"sha256\":{}}}",
                    json_str(&f.name),
                    f.bytes,
                    json_str(&f.sha256)
                ));
            }
            f_arr.push(']');
            let mut b_arr = String::from("[");
            for (i, b) in st.backups.iter().enumerate() {
                if i > 0 {
                    b_arr.push(',');
                }
                b_arr.push_str(&json_str(b));
            }
            b_arr.push(']');
            let json = format!(
                "{{\"ok\":true,\"runtimeDir\":{},\"version\":{},\"buildId\":{},\"srcDirty\":{},\"hasNodeSrc\":{},\"files\":{},\"backups\":{}}}",
                json_str(&st.runtime_dir),
                json_str(&st.version),
                json_str(&st.build_id),
                st.src_dirty,
                st.has_node_src,
                f_arr,
                b_arr
            );
            write_resp(w, 200, "application/json; charset=utf-8", json.as_bytes(), keep_alive)
        }
        ("POST", "/__nano/update/upload") => {
            if !check_token(state, headers, query) {
                return write_resp(w, 403, "application/json", b"{\"ok\":false,\"why\":\"forbidden\"}", keep_alive);
            }
            let fname = query.get("file").map(|s| s.as_str()).unwrap_or("");
            let exp_sha = query.get("sha256").map(|s| s.as_str());
            let out = state.updater.apply_single_file(fname, body, exp_sha);
            write_update_outcome(w, &out, keep_alive)
        }
        ("POST", "/__nano/update/dir") => {
            if !check_token(state, headers, query) {
                return write_resp(w, 403, "application/json", b"{\"ok\":false,\"why\":\"forbidden\"}", keep_alive);
            }
            let txt = String::from_utf8_lossy(body);
            let dir = extract_json_str(&txt, "sourceDir").unwrap_or_default();
            let out = state.updater.apply_from_dir(Path::new(&dir));
            write_update_outcome(w, &out, keep_alive)
        }
        ("POST", "/__nano/update/url") => {
            if !check_token(state, headers, query) {
                return write_resp(w, 403, "application/json", b"{\"ok\":false,\"why\":\"forbidden\"}", keep_alive);
            }
            let txt = String::from_utf8_lossy(body);
            let url = extract_json_str(&txt, "baseUrl").unwrap_or_default();
            let out = state.updater.apply_from_url(&url);
            write_update_outcome(w, &out, keep_alive)
        }
        ("POST", "/__nano/update/rebuild") => {
            if !check_token(state, headers, query) {
                return write_resp(w, 403, "application/json", b"{\"ok\":false,\"why\":\"forbidden\"}", keep_alive);
            }
            let out = state.updater.rebuild_from_src();
            write_update_outcome(w, &out, keep_alive)
        }
        ("POST", "/__nano/update/rollback") => {
            if !check_token(state, headers, query) {
                return write_resp(w, 403, "application/json", b"{\"ok\":false,\"why\":\"forbidden\"}", keep_alive);
            }
            let txt = String::from_utf8_lossy(body);
            let snap = extract_json_str(&txt, "backupId");
            let out = state.updater.rollback(snap.as_deref());
            write_update_outcome(w, &out, keep_alive)
        }
        ("GET", "/v1/telemetry")
        | ("GET", "/betelgeuse/telemetry")
        | ("GET", "/v1/betelgeuse/telemetry") => {
            let json = global_telemetry().to_betelgeuse_json();
            write_resp(
                w,
                200,
                "application/json; charset=utf-8",
                json.as_bytes(),
                keep_alive,
            )
        }
        ("POST", "/v1/telemetry/profile") | ("POST", "/betelgeuse/telemetry/profile") => {
            if !check_token(state, headers, query) {
                return write_resp(w, 403, "application/json", b"{\"ok\":false,\"why\":\"forbidden\"}", keep_alive);
            }
            handle_telemetry_profile(w, body, keep_alive)
        }
        ("GET", p) => serve_static(w, state, p, keep_alive),
        _ => write_resp(w, 404, "text/plain", b"Not Found", keep_alive),
    }
}

pub(crate) fn normalize_speculative_method(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" => Some("none"),
        "ngram-mod" => Some("ngram-mod"),
        "ngram-k4v" => Some("ngram-k4v"),
        "dflash2" => Some("dflash2"),
        "dspark" => Some("dspark"),
        "solospec" => Some("solospec"),
        "mtp" => Some("mtp"),
        _ => None,
    }
}

pub(crate) fn resolve_app_data_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("NANOJSLLM_APP_DATA") {
        let t = custom.trim();
        if !t.is_empty() {
            return PathBuf::from(t);
        }
    }
    #[cfg(windows)]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.trim().is_empty() {
                return PathBuf::from(appdata).join("NanoJSLLM");
            }
        }
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.trim().is_empty() {
                return PathBuf::from(local).join("NanoJSLLM");
            }
        }
        if let Ok(home) = std::env::var("USERPROFILE") {
            if !home.trim().is_empty() {
                return PathBuf::from(home).join(".nanojsllm");
            }
        }
        std::env::temp_dir().join("nanojsllm")
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join("Library")
                    .join("Application Support")
                    .join("NanoJSLLM");
            }
        }
        std::env::temp_dir().join("nanojsllm")
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("nanojsllm");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home).join(".config").join("nanojsllm");
            }
        }
        std::env::temp_dir().join("nanojsllm")
    }
}

pub(crate) fn persist_telemetry_profile_in(dir: &Path, method: &str) -> Result<PathBuf, String> {
    let norm = normalize_speculative_method(method).ok_or_else(|| {
        "invalid speculative_method; expected one of none, ngram-mod, ngram-k4v, dflash2, dspark, solospec, mtp".to_string()
    })?;
    fs::create_dir_all(dir).map_err(|e| format!("create app_data dir failed: {}", e))?;
    let target = dir.join("nanojsllm-profile.json");
    let seq = PROFILE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(
        ".nanojsllm-profile.{}.{}.tmp",
        std::process::id(),
        seq
    ));
    let payload = format!(
        "{{\"speculative_method\":{},\"updated_at\":{}}}\n",
        json_str(norm),
        json_str(&crate::supervisor::utc_timestamp_iso())
    );
    fs::write(&tmp, payload.as_bytes()).map_err(|e| format!("write profile tmp failed: {}", e))?;
    if let Err(e) = crate::supervisor::atomic_replace(&tmp, &target) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    global_telemetry().set_spec_method(norm);
    Ok(target)
}

fn handle_telemetry_profile(
    w: &mut BufWriter<TcpStream>,
    body: &[u8],
    keep_alive: bool,
) -> io::Result<()> {
    let txt = String::from_utf8_lossy(body);
    let raw_method = extract_json_str(&txt, "speculative_method")
        .or_else(|| extract_json_str(&txt, "method"))
        .unwrap_or_default();
    let Some(norm) = normalize_speculative_method(&raw_method) else {
        let err_json = "{\"saved\":false,\"error\":\"invalid speculative_method; expected one of none, ngram-mod, ngram-k4v, dflash2, dspark, solospec, mtp\"}";
        return write_resp(
            w,
            400,
            "application/json; charset=utf-8",
            err_json.as_bytes(),
            keep_alive,
        );
    };
    let dir = resolve_app_data_dir();
    match persist_telemetry_profile_in(&dir, norm) {
        Ok(_) => {
            let ok_json = format!(
                "{{\"saved\":true,\"speculative_method\":{},\"restart_required\":false}}",
                json_str(norm)
            );
            write_resp(
                w,
                200,
                "application/json; charset=utf-8",
                ok_json.as_bytes(),
                keep_alive,
            )
        }
        Err(e) => {
            let err_json = format!("{{\"saved\":false,\"error\":{}}}", json_str(&e));
            write_resp(
                w,
                500,
                "application/json; charset=utf-8",
                err_json.as_bytes(),
                keep_alive,
            )
        }
    }
}

fn write_update_outcome(w: &mut BufWriter<TcpStream>, out: &UpdateOutcome, keep_alive: bool) -> io::Result<()> {
    let mut upd = String::from("[");
    for (i, u) in out.updated.iter().enumerate() {
        if i > 0 {
            upd.push(',');
        }
        upd.push_str(&json_str(u));
    }
    upd.push(']');
    let json = format!(
        "{{\"ok\":{},\"message\":{},\"backupId\":{},\"updated\":{},\"version\":{},\"buildId\":{}}}",
        out.ok,
        json_str(&out.message),
        json_str(&out.backup_id),
        upd,
        json_str(&out.version),
        json_str(&out.build_id)
    );
    write_resp(
        w,
        if out.ok { 200 } else { 400 },
        "application/json; charset=utf-8",
        json.as_bytes(),
        keep_alive,
    )
}

pub(crate) fn resolve_safe_static_path(root: &Path, req_path: &str) -> Option<std::path::PathBuf> {
    let rel = req_path.trim_start_matches('/');
    if rel.is_empty()
        || rel.contains("..")
        || rel.contains('\\')
        || rel.contains(':')
        || rel.contains('%')
        || rel.contains('\0')
    {
        return None;
    }
    let rel_p = Path::new(rel);
    for comp in rel_p.components() {
        if !matches!(comp, std::path::Component::Normal(_)) {
            return None;
        }
    }
    let canon_root = fs::canonicalize(root).ok()?;
    let full = canon_root.join(rel_p);
    let canon_full = fs::canonicalize(&full).ok()?;
    if !canon_full.starts_with(&canon_root) || !canon_full.is_file() {
        return None;
    }
    Some(canon_full)
}

fn serve_static(w: &mut BufWriter<TcpStream>, state: &Arc<AppState>, req_path: &str, keep_alive: bool) -> io::Result<()> {
    let rel = req_path.trim_start_matches('/');
    if rel.is_empty()
        || rel.contains("..")
        || rel.contains('\\')
        || rel.contains(':')
        || rel.contains('%')
        || rel.contains('\0')
    {
        return write_resp(w, 403, "text/plain", b"Forbidden", keep_alive);
    }
    let Some(full) = resolve_safe_static_path(state.updater.runtime_dir(), req_path) else {
        return write_resp(w, 404, "text/plain", b"Not Found", keep_alive);
    };
    let mime = guess_mime(&full);
    let bytes = match fs::read(&full) {
        Ok(b) => b,
        Err(_) => return write_resp(w, 500, "text/plain", b"Read Error", keep_alive),
    };
    // Auto-inject `/__nano/bridge.js` into NanoJSLLM HTML pages (leaving files on disk untouched!)
    if mime.starts_with("text/html") {
        let html = String::from_utf8_lossy(&bytes);
        let tag = "<script src=\"/__nano/bridge.js\"></script>\n</head>";
        let injected = if let Some(idx) = html.find("</head>") {
            let mut s = String::with_capacity(html.len() + tag.len());
            s.push_str(&html[..idx]);
            s.push_str(tag);
            s.push_str(&html[idx + 7..]);
            s
        } else {
            format!("<script src=\"/__nano/bridge.js\"></script>\n{}", html)
        };
        return write_resp(w, 200, mime, injected.as_bytes(), keep_alive);
    }
    write_resp(w, 200, mime, &bytes, keep_alive)
}

fn write_resp(
    w: &mut BufWriter<TcpStream>,
    code: u16,
    content_type: &str,
    body: &[u8],
    keep_alive: bool,
) -> io::Result<()> {
    let reason = match code {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let hdr = format!(
        "HTTP/1.1 {} {}\r\n\
         Content-Type: {}\r\n\
         Content-Length: {}\r\n\
         Connection: {}\r\n\
         Cache-Control: no-store\r\n\
         Cross-Origin-Opener-Policy: same-origin\r\n\
         Cross-Origin-Embedder-Policy: require-corp\r\n\
         Cross-Origin-Resource-Policy: same-origin\r\n\r\n",
        code,
        reason,
        content_type,
        body.len(),
        conn
    );
    w.write_all(hdr.as_bytes())?;
    if !body.is_empty() {
        w.write_all(body)?;
    }
    w.flush()
}

fn write_resp_parts(
    w: &mut BufWriter<TcpStream>,
    code: u16,
    content_type: &str,
    total_len: usize,
    meta: &[u8],
    parts: &[Arc<Vec<u8>>],
    keep_alive: bool,
) -> io::Result<()> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let hdr = format!(
        "HTTP/1.1 {} OK\r\n\
         Content-Type: {}\r\n\
         Content-Length: {}\r\n\
         Connection: {}\r\n\
         Cache-Control: no-store\r\n\
         Cross-Origin-Opener-Policy: same-origin\r\n\
         Cross-Origin-Embedder-Policy: require-corp\r\n\
         Cross-Origin-Resource-Policy: same-origin\r\n\r\n",
        code, content_type, total_len, conn
    );
    w.write_all(hdr.as_bytes())?;
    w.write_all(meta)?;
    for pt in parts {
        if !pt.is_empty() {
            w.write_all(pt)?;
        }
    }
    w.flush()
}

fn guess_mime(p: &Path) -> &'static str {
    match p.extension().and_then(|s| s.to_str()).map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("html") | Some("htm") => "text/html; charset=utf-8",
        Some("js") | Some("mjs") => "application/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("json") => "application/json; charset=utf-8",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("ico") => "image/x-icon",
        Some("wasm") => "application/wasm",
        Some("md") | Some("txt") => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

fn parse_query(q: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in q.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        map.insert(url_decode(k), url_decode(v));
    }
    map
}

fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h), Some(l)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((h << 4) | l);
                i += 3;
                continue;
            }
            out.push(bytes[i]);
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).to_string()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn extract_json_str(json: &str, key: &str) -> Option<String> {
    let bytes = json.as_bytes();
    let n = bytes.len();
    let skip_ws = |i: &mut usize| {
        while *i < n && matches!(bytes[*i], b' ' | b'\t' | b'\r' | b'\n') {
            *i += 1;
        }
    };
    let parse_string = |i: &mut usize| -> Option<String> {
        if *i >= n || bytes[*i] != b'"' {
            return None;
        }
        *i += 1;
        let mut out = String::new();
        let mut chars = json[*i..].char_indices();
        while let Some((off, ch)) = chars.next() {
            if ch == '\\' {
                let (_, esc) = chars.next()?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'b' => out.push('\x08'),
                    'f' => out.push('\x0c'),
                    'u' => {
                        let mut hex = String::with_capacity(4);
                        for _ in 0..4 {
                            hex.push(chars.next()?.1);
                        }
                        if let Ok(cp) = u32::from_str_radix(&hex, 16) {
                            if let Some(c) = char::from_u32(cp) {
                                out.push(c);
                            }
                        }
                    }
                    other => out.push(other),
                }
            } else if ch == '"' {
                *i += off + 1;
                return Some(out);
            } else {
                out.push(ch);
            }
        }
        None
    };
    let skip_string = |i: &mut usize| -> bool {
        if *i >= n || bytes[*i] != b'"' {
            return false;
        }
        *i += 1;
        while *i < n {
            let b = bytes[*i];
            if b == b'\\' {
                *i += 2;
                if *i > n {
                    return false;
                }
            } else if b == b'"' {
                *i += 1;
                return true;
            } else {
                *i += 1;
            }
        }
        false
    };
    let skip_value = |i: &mut usize| -> bool {
        skip_ws(i);
        if *i >= n {
            return false;
        }
        match bytes[*i] {
            b'"' => skip_string(i),
            b'{' | b'[' => {
                let mut depth = 0usize;
                while *i < n {
                    match bytes[*i] {
                        b'"' => {
                            if !skip_string(i) {
                                return false;
                            }
                        }
                        b'{' | b'[' => {
                            depth += 1;
                            *i += 1;
                        }
                        b'}' | b']' => {
                            depth = depth.saturating_sub(1);
                            *i += 1;
                            if depth == 0 {
                                return true;
                            }
                        }
                        _ => *i += 1,
                    }
                }
                false
            }
            _ => {
                let start = *i;
                while *i < n && !matches!(bytes[*i], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                    *i += 1;
                }
                *i > start
            }
        }
    };

    let mut i = 0usize;
    skip_ws(&mut i);
    if i >= n || bytes[i] != b'{' {
        return None;
    }
    i += 1;
    loop {
        skip_ws(&mut i);
        if i >= n || bytes[i] == b'}' {
            return None;
        }
        let parsed_key = parse_string(&mut i)?;
        skip_ws(&mut i);
        if i >= n || bytes[i] != b':' {
            return None;
        }
        i += 1;
        skip_ws(&mut i);
        if parsed_key == key {
            if i < n && bytes[i] == b'"' {
                return parse_string(&mut i);
            }
            return None;
        }
        if !skip_value(&mut i) {
            return None;
        }
        skip_ws(&mut i);
        if i >= n {
            return None;
        }
        if bytes[i] == b',' {
            i += 1;
        } else if bytes[i] == b'}' {
            return None;
        } else {
            return None;
        }
    }
}

fn build_bridge_js(token: &str, port: u16) -> String {
    format!(
        r#"(function(){{
  const TOK = {tok};
  const HDR = {{ 'X-Nano-Token': TOK }};
  const JSON_HDR = {{ 'X-Nano-Token': TOK, 'Content-Type': 'application/json' }};
  const openStreamSource = (id, name, byteLength) => ({{
    name: name || id,
    byteLength: Number(byteLength) || 0,
    isRustNvme: true,
    readSlice: async (off, len) => {{
      const r = await fetch('/__nano/model/read?id=' + encodeURIComponent(id) + '&off=' + Math.max(0, Math.floor(off)) + '&len=' + Math.max(0, Math.floor(len)));
      if (!r.ok) throw new Error('rust-nvme read failed: ' + r.status);
      return new Uint8Array(await r.arrayBuffer());
    }},
    readRangesBatch: async (ranges) => {{
      const n = ranges.length;
      const req = new ArrayBuffer(4 + n * 12);
      const dv = new DataView(req);
      dv.setUint32(0, n, true);
      for (let i = 0; i < n; i++) {{
        const off = BigInt(Math.max(0, Math.floor(ranges[i][0])));
        dv.setBigUint64(4 + i * 12, off, true);
        dv.setUint32(12 + i * 12, Math.max(0, Math.floor(ranges[i][1])), true);
      }}
      const r = await fetch('/__nano/model/batch?id=' + encodeURIComponent(id), {{ method: 'POST', body: req }});
      if (!r.ok) throw new Error('rust-nvme batch failed: ' + r.status);
      const ab = await r.arrayBuffer();
      const odv = new DataView(ab);
      const cnt = odv.getUint32(0, true);
      let cursor = 4 + cnt * 4;
      const out = new Array(cnt);
      for (let i = 0; i < cnt; i++) {{
        const ln = odv.getUint32(4 + i * 4, true);
        out[i] = new Uint8Array(ab, cursor, ln);
        cursor += ln;
      }}
      return out;
    }}
  }});
  const bridge = {{
    version: '{ver}',
    port: {port},
    token: TOK,
    crossOriginIsolated: typeof crossOriginIsolated !== 'undefined' && !!crossOriginIsolated,
    hasSharedArrayBuffer: typeof SharedArrayBuffer === 'function',
    info: async () => (await fetch('/__nano/info')).json(),
    listModels: async () => (await fetch('/__nano/models')).json(),
    pickModel: async () => (await fetch('/__nano/model/pick', {{ method: 'POST', headers: HDR }})).json(),
    registerPath: async (p) => (await fetch('/__nano/model/register', {{ method: 'POST', headers: JSON_HDR, body: JSON.stringify({{ path: p }}) }})).json(),
    openStreamSource,
    clearNvmeCache: async () => (await fetch('/__nano/cache/clear', {{ method: 'POST', headers: HDR }})).json(),
    benchSimd: async (rows, cols, iters) => (await fetch('/__nano/simd/bench?rows=' + (rows||2560) + '&cols=' + (cols||2560) + '&iters=' + (iters||8), {{ method: 'POST', headers: HDR }})).json(),
    ssd: {{
      stats: async () => (await fetch('/__nano/ssd/stats')).json(),
      stat: async (key) => (await fetch('/__nano/ssd/stat?key=' + encodeURIComponent(key))).json(),
      get: async (key) => {{
        const r = await fetch('/__nano/ssd/get?key=' + encodeURIComponent(key));
        if (!r.ok) return null;
        return new Uint8Array(await r.arrayBuffer());
      }},
      range: async (key, off, len) => {{
        const r = await fetch('/__nano/ssd/range?key=' + encodeURIComponent(key) + '&off=' + Math.max(0, Math.floor(off)) + '&len=' + Math.max(0, Math.floor(len)));
        if (!r.ok) return new Uint8Array(0);
        return new Uint8Array(await r.arrayBuffer());
      }},
      put: async (key, u8) => {{
        const r = await fetch('/__nano/ssd/put?key=' + encodeURIComponent(key), {{ method: 'PUT', headers: HDR, body: u8 }});
        return r.ok;
      }},
      del: async (key) => {{
        const r = await fetch('/__nano/ssd/del?key=' + encodeURIComponent(key), {{ method: 'DELETE', headers: HDR }});
        if (!r.ok) return false;
        const j = await r.json().catch(() => null);
        return !!(j && j.ok);
      }},
      list: async (prefix) => {{
        const r = await fetch('/__nano/ssd/list?prefix=' + encodeURIComponent(prefix || ''));
        if (!r.ok) return [];
        const j = await r.json().catch(() => null);
        return (j && Array.isArray(j.files)) ? j.files : [];
      }},
      clear: async () => (await fetch('/__nano/ssd/clear', {{ method: 'DELETE', headers: HDR }})).json()
    }},
    updater: {{
      status: async () => (await fetch('/__nano/update/status')).json(),
      upload: async (file, u8) => (await fetch('/__nano/update/upload?file=' + encodeURIComponent(file), {{ method: 'POST', headers: HDR, body: u8 }})).json(),
      fromDir: async (sourceDir) => (await fetch('/__nano/update/dir', {{ method: 'POST', headers: JSON_HDR, body: JSON.stringify({{ sourceDir }}) }})).json(),
      fromUrl: async (baseUrl) => (await fetch('/__nano/update/url', {{ method: 'POST', headers: JSON_HDR, body: JSON.stringify({{ baseUrl }}) }})).json(),
      rebuild: async () => (await fetch('/__nano/update/rebuild', {{ method: 'POST', headers: HDR }})).json(),
      rollback: async (backupId) => (await fetch('/__nano/update/rollback', {{ method: 'POST', headers: JSON_HDR, body: JSON.stringify({{ backupId: backupId || '' }}) }})).json()
    }}
  }};
  window.__NANO_RUST_SHELL__ = bridge;
  window.addEventListener('message', (ev) => {{
    if (ev.origin !== window.location.origin) return;
    const d = ev.data;
    if (d && d.type === 'nano-shell-load-model' && typeof window.__nanoLoadRustModel === 'function') {{
      window.__nanoLoadRustModel(d);
    }}
  }});
}})();
"#,
        tok = json_str(token),
        port = port,
        ver = env!("CARGO_PKG_VERSION")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_safe_static_path_blocks_traversal_and_drive_paths() {
        let base = std::env::temp_dir().join(format!("nano_http_safe_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let sub = base.join("assets");
        fs::create_dir_all(&sub).unwrap();
        let ok_file = sub.join("hello.txt");
        fs::write(&ok_file, b"ok").unwrap();

        assert!(resolve_safe_static_path(&base, "/assets/hello.txt").is_some());
        assert!(resolve_safe_static_path(&base, "/C:/Windows/win.ini").is_none());
        assert!(resolve_safe_static_path(&base, "/c:/Windows/System32/cmd.exe").is_none());
        assert!(resolve_safe_static_path(&base, "/../secret.txt").is_none());
        assert!(resolve_safe_static_path(&base, "/assets/%2e%2e/secret.txt").is_none());
        assert!(resolve_safe_static_path(&base, "/assets\\hello.txt").is_none());
        assert!(resolve_safe_static_path(&base, "/assets/hello.txt\0.png").is_none());
        let _ = fs::remove_dir_all(&base);
    }

    fn send_http_req(port: u16, req: &str) -> String {
        let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect test server");
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        let mut buf = String::new();
        s.read_to_string(&mut buf).unwrap();
        buf
    }

    #[test]
    fn telemetry_routes_profile_and_endpoint_guard_lifecycle() {
        for m in [
            "none",
            "ngram-mod",
            "ngram-k4v",
            "dflash2",
            "dspark",
            "solospec",
            "mtp",
        ] {
            assert_eq!(normalize_speculative_method(m), Some(m));
            assert_eq!(normalize_speculative_method(&m.to_uppercase()), Some(m));
        }
        assert_eq!(normalize_speculative_method("unknown"), None);

        let base = std::env::temp_dir().join(format!(
            "nano_http_tel_test_{}_{}",
            std::process::id(),
            PROFILE_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&base);
        let rt_dir = base.join("runtime");
        let ssd_dir = base.join("ssd");
        let bak_dir = base.join("backups");
        let prof_dir = base.join("app_data");
        fs::create_dir_all(&rt_dir).unwrap();

        // Isolated profile persistence check
        let saved_path = persist_telemetry_profile_in(&prof_dir, "dflash2").unwrap();
        assert!(saved_path.ends_with("nanojsllm-profile.json"));
        let saved_txt = fs::read_to_string(&saved_path).unwrap();
        assert!(saved_txt.contains("\"speculative_method\":\"dflash2\""));
        assert_eq!(global_telemetry().spec_method(), "dflash2");

        // Preserve any pre-existing user profile file before testing the live HTTP POST route
        let real_profile = resolve_app_data_dir().join("nanojsllm-profile.json");
        let prev_profile = fs::read(&real_profile).ok();
        struct ProfileRestoreGuard {
            path: PathBuf,
            prev: Option<Vec<u8>>,
        }
        impl Drop for ProfileRestoreGuard {
            fn drop(&mut self) {
                if let Some(ref bytes) = self.prev {
                    let _ = fs::write(&self.path, bytes);
                } else {
                    let _ = fs::remove_file(&self.path);
                }
            }
        }
        let _restore_guard = ProfileRestoreGuard {
            path: real_profile,
            prev: prev_profile,
        };

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let state = Arc::new(AppState {
            token: "test-tok".to_string(),
            port,
            initial_model_id: None,
            initial_page: "studio".to_string(),
            nvme: NvmeHub::new(4),
            ssd: SsdCacheStore::new(ssd_dir).unwrap(),
            updater: RuntimeUpdater::new(rt_dir, bak_dir).unwrap(),
            shutdown: AtomicBool::new(false),
        });

        let handle = spawn_server(listener, Arc::clone(&state));
        let expected_url = format!("http://127.0.0.1:{}", port);
        assert!(
            crate::gpu_probe::discover_local_endpoints().contains(&expected_url),
            "spawn_server should register endpoint file via EndpointRegistryGuard"
        );

        for route in [
            "/v1/telemetry",
            "/betelgeuse/telemetry",
            "/v1/betelgeuse/telemetry",
        ] {
            let req = format!(
                "GET {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
                route, port
            );
            let resp = send_http_req(port, &req);
            assert!(
                resp.starts_with("HTTP/1.1 200 OK\r\n"),
                "unexpected status for {}: {}",
                route,
                resp
            );
            assert!(resp.contains("Content-Type: application/json"));
            assert!(resp.contains("\"schema_version\":1"));
            assert!(resp.contains("\"pcie_tx_kib_s\":"));
            assert!(resp.contains("\"acceptance_rate\":"));
            assert!(resp.contains("\"speedup_over_ordinary\":"));
            assert!(resp.contains("\"kv_cache\":"));
            assert!(resp.contains("\"experts\":"));
        }

        // Unauthenticated POST /v1/telemetry/profile & /betelgeuse/telemetry/profile MUST return 403 Forbidden
        let body_ok = "{\"speculative_method\":\"ngram-k4v\"}";
        for route in ["/v1/telemetry/profile", "/betelgeuse/telemetry/profile"] {
            let req_unauth = format!(
                "POST {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                route,
                port,
                body_ok.len(),
                body_ok
            );
            let resp_unauth = send_http_req(port, &req_unauth);
            assert!(
                resp_unauth.starts_with("HTTP/1.1 403 Forbidden\r\n"),
                "expected 403 on unauthenticated POST {}, got {}",
                route,
                resp_unauth
            );
        }

        // Valid authenticated POST /v1/telemetry/profile
        let req_ok = format!(
            "POST /v1/telemetry/profile HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nX-Nano-Token: test-tok\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            port,
            body_ok.len(),
            body_ok
        );
        let resp_ok = send_http_req(port, &req_ok);
        assert!(resp_ok.starts_with("HTTP/1.1 200 OK\r\n"), "{}", resp_ok);
        assert!(resp_ok.contains(
            "{\"saved\":true,\"speculative_method\":\"ngram-k4v\",\"restart_required\":false}"
        ));
        assert_eq!(global_telemetry().spec_method(), "ngram-k4v");

        // Invalid authenticated POST /betelgeuse/telemetry/profile
        let body_bad = "{\"speculative_method\":\"bogus\"}";
        let req_bad = format!(
            "POST /betelgeuse/telemetry/profile HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nX-Nano-Token: test-tok\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            port,
            body_bad.len(),
            body_bad
        );
        let resp_bad = send_http_req(port, &req_bad);
        assert!(
            resp_bad.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "{}",
            resp_bad
        );
        assert!(resp_bad.contains("\"saved\":false"));

        // Shutdown server and verify EndpointRegistryGuard unlinks on Drop
        state.shutdown.store(true, Ordering::Relaxed);
        handle.join().unwrap();
        assert!(
            !crate::gpu_probe::discover_local_endpoints().contains(&expected_url),
            "EndpointRegistryGuard should unlink endpoint file when server stops"
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn extract_json_str_immune_to_key_in_value_and_nested_traps() {
        // Key name appearing inside an earlier string value must NOT be matched
        let trap1 = r#"{"note":"\"speculative_method\":\"dflash2\"","speculative_method":"ngram-mod"}"#;
        assert_eq!(
            extract_json_str(trap1, "speculative_method").as_deref(),
            Some("ngram-mod")
        );
        // Key inside nested object must NOT leak to top level
        let trap2 = r#"{"nested":{"speculative_method":"dflash2"},"other":"x"}"#;
        assert_eq!(extract_json_str(trap2, "speculative_method"), None);
        // Non-string value for target key must NOT skip colons into a later field
        let trap3 = r#"{"speculative_method":123,"other":"dflash2"}"#;
        assert_eq!(extract_json_str(trap3, "speculative_method"), None);
        // Key word as value followed by another key-value pair
        let trap4 = r#"{"msg":"method","other":"dflash2"}"#;
        assert_eq!(extract_json_str(trap4, "method"), None);
    }
}
