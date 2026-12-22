//! Zero-dependency multi-threaded HTTP/1.1 Keep-Alive server with COOP/COEP/CORP isolation
//! (unlocking SharedArrayBuffer + 12-thread WASM SIMD128), parallel NVMe streaming, native Strata SSD cache,
//! AVX2+FMA compute endpoints, and atomic NanoJSLLM hot-updater APIs.

use crate::nvme::{self, NvmeHub};
use crate::simd;
use crate::ssd_cache::SsdCacheStore;
use crate::updater::{RuntimeUpdater, UpdateOutcome};
use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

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
    let _ = listener.set_nonblocking(true);
    let active_conns = Arc::new(AtomicUsize::new(0));
    thread::spawn(move || {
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
        ("GET", p) => serve_static(w, state, p, keep_alive),
        _ => write_resp(w, 404, "text/plain", b"Not Found", keep_alive),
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
    let pat = format!("\"{}\"", key);
    let idx = json.find(&pat)?;
    let rest = &json[idx + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = after[1..].chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next()? {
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
                        hex.push(chars.next()?);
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
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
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
}
