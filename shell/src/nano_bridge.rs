//! Zero-Chrome Unified Dual-Engine Bridge (`NanoJSLLM` Hot-Updatable Daemon + Pure-Rust `NativeModel`).
//! Runs 100% without Chrome, Edge, Chromium, WebView2, or HTTP loopback.
//! Communicates with `scripts/nano-daemon.mjs` over binary-clean NDJSON stdio pipes and supports
//! complete HTML-parity features (Chat/Params/KV/Vision/Draft/URL, Offline RAG, Code/Agent Workspace,
//! Model Editor + Merge + DoRA/LoRA, Multi-Model Mesh + Council) plus zero-rebuild hot-reload.

#![cfg_attr(not(windows), allow(dead_code))]

use crate::gguf_preflight;
use crate::native_draft::NativeDrafter;
use crate::native_llm::{NativeModel, NativeSession};
use crate::native_local::{
    self, NativeEditor, NativeMesh, NativeRag, NativeWorkspace,
};
use crate::native_spec::{KvQuant, SampleParams};
use crate::native_vision::VisionModel;
use crate::supervisor::{self, CrashGuard, RestartAction};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineKind {
    NanoJsLlm,
    RustNative,
}

impl EngineKind {
    pub fn label(self) -> &'static str {
        match self {
            EngineKind::NanoJsLlm => "NanoJSLLM (Hot-Updatable)",
            EngineKind::RustNative => "Rust Native (CUDA/SIMD)",
        }
    }
}

#[derive(Clone, Debug)]
pub struct LoadParams {
    pub routing: String,
    pub kv_quant: String,
    pub photon_kv: bool,
    pub low_mem: bool,
    pub ctx: usize,
}

impl Default for LoadParams {
    fn default() -> Self {
        Self {
            routing: "exact".to_string(),
            kv_quant: "f32".to_string(),
            photon_kv: false,
            low_mem: false,
            ctx: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ChatParams {
    pub system_prompt: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub seed: i64,
    pub thinking_budget: i32,
    pub stop: String,
    pub rag_enabled: bool,
    pub rag_top_k: usize,
    pub auto_compact: bool,
    pub image_path: String,
}

impl Default for ChatParams {
    fn default() -> Self {
        Self {
            system_prompt: String::new(),
            max_tokens: 512,
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repeat_penalty: 1.0,
            seed: -1,
            thinking_budget: -1,
            stop: String::new(),
            rag_enabled: false,
            rag_top_k: 4,
            auto_compact: true,
            image_path: String::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub enum EngineEvent {
    Ready {
        version: String,
        detail: String,
    },
    Progress {
        pct: u32,
        message: String,
    },
    Loaded {
        name: String,
        kind: String,
        layers: usize,
        dim: usize,
        vocab: usize,
        ctx: usize,
        ms: f64,
        detail: String,
    },
    Delta(String),
    Telemetry {
        phase: String,
        pct: u32,
        tokens: usize,
        ttft_ms: f64,
        tok_per_sec: f64,
        ctx_used: usize,
        ctx_max: usize,
        rss_mb: f64,
        ssd_hit_pct: f64,
        ssd_read_mb: f64,
    },
    Done {
        tokens: usize,
        ttft_ms: f64,
        total_ms: f64,
        tok_per_sec: f64,
        aborted: bool,
        ctx_used: usize,
        ctx_max: usize,
        rss_mb: f64,
        ssd_hit_pct: f64,
        ssd_read_mb: f64,
    },
    HotPack {
        count: usize,
        bytes: u64,
        backend: String,
    },
    RagStatus {
        docs: usize,
        chunks: usize,
        message: String,
    },
    Compacted {
        saved_tokens: usize,
        compacted_count: usize,
        messages: Vec<(String, String)>,
    },
    Footprint {
        name: String,
        report: String,
    },
    WsList {
        dir: String,
        count: usize,
        files: String,
    },
    WsFile {
        path: String,
        content: String,
    },
    WsLog(String),
    EdState {
        path: String,
        count: usize,
        can_undo: bool,
        can_redo: bool,
        tensors: String,
        summary: String,
    },
    EdLog(String),
    MultiSlots {
        count: usize,
        text: String,
    },
    MultiLog(String),
    MultiOut(String),
    Info(String),
    Error(String),
}

type NotifyFn = Arc<dyn Fn() + Send + Sync>;

struct DaemonProc {
    gen_id: u64,
    stopped: Arc<AtomicBool>,
    child: Child,
    stdin: ChildStdin,
}

#[inline]
fn finite_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn finite_f64(v: f64, fallback: f64) -> f64 {
    if v.is_finite() { v } else { fallback }
}

struct AtomicBoolGuard(Arc<AtomicBool>);
impl Drop for AtomicBoolGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

fn is_valid_download_url(url: &str) -> Result<bool, String> {
    if url.is_empty() || url.len() > 2048 || url.bytes().any(|b| b <= 0x20 || b == 0x7f || b == b'\\') {
        return Err("URL contains invalid whitespace, backslash, or control characters.".to_string());
    }
    let low = url.to_ascii_lowercase();
    let (is_https, rest) = if let Some(r) = low.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = low.strip_prefix("http://") {
        (false, r)
    } else {
        return Err("URL must use https:// (or http://localhost / 127.0.0.1 / [::1]).".to_string());
    };
    let authority = rest.split(&['/', '?', '#'][..]).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return Err("URL authority is empty or contains credentials.".to_string());
    }
    let (host, port_opt) = if let Some(after_lb) = authority.strip_prefix('[') {
        let Some(rb) = after_lb.find(']') else {
            return Err("Malformed IPv6 host in URL.".to_string());
        };
        let h = &after_lb[..rb];
        let rem = &after_lb[rb + 1..];
        let p = if rem.is_empty() {
            None
        } else if let Some(ps) = rem.strip_prefix(':') {
            Some(ps)
        } else {
            return Err("Invalid suffix after IPv6 host.".to_string());
        };
        (h, p)
    } else if let Some(col) = authority.rfind(':') {
        (&authority[..col], Some(&authority[col + 1..]))
    } else {
        (authority, None)
    };
    if let Some(ps) = port_opt {
        let p: u16 = ps.parse().map_err(|_| "Invalid port in URL.".to_string())?;
        if p == 0 {
            return Err("Port 0 is not allowed.".to_string());
        }
    }
    if host.is_empty() {
        return Err("URL host is empty.".to_string());
    }
    if is_https {
        if !host.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b':')) {
            return Err("Invalid characters in URL host.".to_string());
        }
        return Ok(true);
    }
    // Plain HTTP is strictly limited to exact loopback hosts
    if host == "localhost" || host == "127.0.0.1" || host == "::1" {
        Ok(false)
    } else {
        Err("Plain http:// is only allowed for localhost, 127.0.0.1, or [::1].".to_string())
    }
}

fn sanitize_download_filename(url: &str) -> String {
    let raw_name = url
        .split(&['?', '#'][..])
        .next()
        .unwrap_or("model.gguf")
        .rsplit('/')
        .next()
        .unwrap_or("model.gguf");
    let safe_name: String = raw_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = safe_name.trim_end_matches('.');
    let mut fname = if trimmed.is_empty() || trimmed.starts_with('.') {
        "downloaded-model.gguf".to_string()
    } else {
        trimmed.to_string()
    };
    let stem_up = fname.split('.').next().unwrap_or("").to_ascii_uppercase();
    if matches!(
        stem_up.as_str(),
        "CON" | "PRN" | "AUX" | "NUL"
            | "COM1" | "COM2" | "COM3" | "COM4" | "COM5" | "COM6" | "COM7" | "COM8" | "COM9"
            | "LPT1" | "LPT2" | "LPT3" | "LPT4" | "LPT5" | "LPT6" | "LPT7" | "LPT8" | "LPT9"
    ) {
        fname = format!("dl_{}", fname);
    }
    fname
}

pub struct UnifiedEngine {
    runtime_dir: PathBuf,
    cache_dir: PathBuf,
    tx: Sender<EngineEvent>,
    notify: NotifyFn,
    daemon: Mutex<Option<DaemonProc>>,
    next_gen: AtomicU64,
    stop_epoch: AtomicU64,
    crash_guard: Mutex<CrashGuard>,
    native_state: Arc<Mutex<Option<(Arc<NativeModel>, NativeSession)>>>,
    native_abort: Arc<AtomicBool>,
    native_busy: Arc<AtomicBool>,
    multi_running: Arc<AtomicBool>,
    ed_training: Arc<AtomicBool>,
    native_load_gen: AtomicU64,
    rag: Arc<Mutex<NativeRag>>,
    ws: Arc<Mutex<NativeWorkspace>>,
    ed: Arc<Mutex<NativeEditor>>,
    mesh: Arc<Mutex<NativeMesh>>,
    vision_model: Arc<Mutex<Option<Arc<VisionModel>>>>,
    drafter: Arc<Mutex<Option<NativeDrafter>>>,
    active_kind: Mutex<EngineKind>,
    active_model_path: Mutex<Option<PathBuf>>,
    active_routing: Mutex<String>,
    last_load_opts: Mutex<LoadParams>,
}

impl UnifiedEngine {
    pub fn new(
        runtime_dir: PathBuf,
        cache_dir: PathBuf,
        notify: impl Fn() + Send + Sync + 'static,
    ) -> (Arc<Self>, Receiver<EngineEvent>) {
        let (tx, rx) = mpsc::channel();
        let mesh = NativeMesh::new(&cache_dir);
        let eng = Arc::new(Self {
            runtime_dir,
            cache_dir,
            tx,
            notify: Arc::new(notify),
            daemon: Mutex::new(None),
            next_gen: AtomicU64::new(1),
            stop_epoch: AtomicU64::new(0),
            crash_guard: Mutex::new(CrashGuard::new(120, 3, 350)),
            native_state: Arc::new(Mutex::new(None)),
            native_abort: Arc::new(AtomicBool::new(false)),
            native_busy: Arc::new(AtomicBool::new(false)),
            multi_running: Arc::new(AtomicBool::new(false)),
            ed_training: Arc::new(AtomicBool::new(false)),
            native_load_gen: AtomicU64::new(0),
            rag: Arc::new(Mutex::new(NativeRag::new())),
            ws: Arc::new(Mutex::new(NativeWorkspace::new())),
            ed: Arc::new(Mutex::new(NativeEditor::new())),
            mesh: Arc::new(Mutex::new(mesh)),
            vision_model: Arc::new(Mutex::new(None)),
            drafter: Arc::new(Mutex::new(None)),
            active_kind: Mutex::new(EngineKind::RustNative),
            active_model_path: Mutex::new(None),
            active_routing: Mutex::new("exact".to_string()),
            last_load_opts: Mutex::new(LoadParams::default()),
        });
        (eng, rx)
    }

    /// Returns `true` if the optional legacy Node.js daemon process is currently running.
    pub fn daemon_is_running(&self) -> bool {
        self.daemon
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .map(|d| matches!(d.child.try_wait(), Ok(None)))
            .unwrap_or(false)
    }

    pub fn supervisor_summary(&self) -> String {
        let (restarts, tripped) = {
            let g = self.crash_guard.lock().unwrap_or_else(|e| e.into_inner());
            (g.total_restarts(), g.is_tripped())
        };
        let running = self
            .daemon
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .map(|d| matches!(d.child.try_wait(), Ok(None)))
            .unwrap_or(false);
        let native_kv = match self.native_state.try_lock() {
            Ok(guard) => guard
                .as_ref()
                .map(|(_, s)| {
                    format!(
                        "{} ({:.1} MB, pos={}/{})",
                        s.kv.quant.as_str(),
                        s.kv.byte_size() as f64 / 1_048_576.0,
                        s.pos,
                        s.kv.ctx
                    )
                })
                .unwrap_or_else(|| "idle".to_string()),
            Err(_) => "generating".to_string(),
        };
        format!(
            "Daemon: {} | Restarts: {} | Breaker: {} | Native KV: {} | RSS: {:.1} MB",
            if running { "alive" } else { "idle" },
            restarts,
            if tripped { "TRIPPED" } else { "ok" },
            native_kv,
            supervisor::process_rss_mb()
        )
    }

    fn push_event(&self, ev: EngineEvent) {
        let _ = self.tx.send(ev);
        (self.notify)();
    }

    pub fn push_info(&self, msg: String) {
        self.push_event(EngineEvent::Info(msg));
    }

    pub fn push_error(&self, msg: String) {
        self.push_event(EngineEvent::Error(msg));
    }

    pub fn active_kind(&self) -> EngineKind {
        *self.active_kind.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn set_active_kind(&self, kind: EngineKind) {
        *self.active_kind.lock().unwrap_or_else(|e| e.into_inner()) = kind;
    }

    /// Start (or ensure running) the headless zero-Chrome NanoJSLLM stdio daemon.
    pub fn ensure_daemon(self: &Arc<Self>) -> Result<(), String> {
        let mut guard = self.daemon.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut d) = *guard {
            if let Ok(None) = d.child.try_wait() {
                return Ok(());
            }
        }
        if let Some(old) = guard.take() {
            old.stopped.store(true, Ordering::SeqCst);
            drop(old.stdin);
        }

        let script = self.runtime_dir.join("scripts").join("nano-daemon.mjs");
        if !script.is_file() {
            return Err(format!(
                "Daemon script not found: {}",
                script.to_string_lossy()
            ));
        }
        let _ = std::fs::create_dir_all(&self.cache_dir);

        let mut cmd = Command::new("node");
        cmd.arg(&script)
            .arg("--runtime-dir")
            .arg(&self.runtime_dir)
            .arg("--cache-dir")
            .arg(&self.cache_dir)
            .env("UV_THREADPOOL_SIZE", "16")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(windows)]
        {
            // CREATE_NO_WINDOW: prevent console flash in native Win32 GUI
            cmd.creation_flags(0x0800_0000);
        }
        supervisor::arm_child_pdeathsig(&mut cmd);

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed spawning node daemon (install Node.js 20+): {}", e))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Failed capturing daemon stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Failed capturing daemon stdout".to_string())?;
        let stderr = child.stderr.take();

        let my_gen = self.next_gen.fetch_add(1, Ordering::Relaxed);
        let my_stopped = Arc::new(AtomicBool::new(false));
        if let Some(se) = stderr {
            thread::spawn(move || {
                let r = BufReader::new(se);
                for line in r.lines().flatten() {
                    let t = line.trim();
                    if !t.is_empty() {
                        supervisor::log_warn("daemon", t);
                    }
                }
            });
        }

        let me = Arc::clone(self);
        let reader_stopped = Arc::clone(&my_stopped);
        thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                let Ok(s) = line else {
                    break;
                };
                if let Some(ev) = parse_daemon_event(&s) {
                    me.push_event(ev);
                }
            }
            // Supervised unexpected exit handling (gen-guarded; never steals a newer live daemon or holds lock across wait)
            if !reader_stopped.load(Ordering::SeqCst) {
                let taken = {
                    let mut dg = me.daemon.lock().unwrap_or_else(|e| e.into_inner());
                    if dg.as_ref().map(|d| d.gen_id == my_gen).unwrap_or(false) {
                        dg.take()
                    } else {
                        None
                    }
                };
                if let Some(mut d) = taken {
                    drop(d.stdin);
                    let _ = d.child.wait();
                } else {
                    return;
                }
                let action = me
                    .crash_guard
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .record_crash();
                match action {
                    RestartAction::Restart { attempt, backoff_ms } => {
                        let msg = format!(
                            "NanoJSLLM daemon exited unexpectedly; supervisor auto-restarting (attempt {}, backoff {} ms)...",
                            attempt, backoff_ms
                        );
                        supervisor::log_warn("superv", &msg);
                        me.push_event(EngineEvent::Error(msg));
                        let my_stop_epoch = me.stop_epoch.load(Ordering::SeqCst);
                        thread::sleep(std::time::Duration::from_millis(backoff_ms));
                        // Abort auto-restart if stop_daemon() / hot_reload_nano() ran during backoff sleep!
                        if !reader_stopped.load(Ordering::SeqCst)
                            && me.stop_epoch.load(Ordering::SeqCst) == my_stop_epoch
                            && me.ensure_daemon().is_ok()
                        {
                            if me.active_kind() == EngineKind::NanoJsLlm {
                                let mp = me.active_model_path.lock().unwrap_or_else(|e| e.into_inner()).clone();
                                let lp = me.last_load_opts.lock().unwrap_or_else(|e| e.into_inner()).clone();
                                if let Some(p) = mp {
                                    me.load_model_with_opts(EngineKind::NanoJsLlm, &p, &lp);
                                }
                            }
                        }
                    }
                    RestartAction::TripBreaker { crashes_in_window } => {
                        let msg = format!(
                            "NanoJSLLM daemon crashed {} times in 120s — circuit breaker tripped. Click Hot-Reload or inspect /diag.",
                            crashes_in_window
                        );
                        supervisor::log_err("superv", &msg);
                        me.push_event(EngineEvent::Error(msg));
                    }
                }
            }
        });

        supervisor::log_info("superv", "Started NanoJSLLM headless daemon (zero-Chrome stdio)");
        *guard = Some(DaemonProc {
            gen_id: my_gen,
            stopped: my_stopped,
            child,
            stdin,
        });
        Ok(())
    }

    pub fn stop_daemon(&self) {
        self.stop_epoch.fetch_add(1, Ordering::SeqCst);
        let taken = {
            let mut guard = self.daemon.lock().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        if let Some(mut d) = taken {
            d.stopped.store(true, Ordering::SeqCst);
            let _ = writeln!(d.stdin, "{{\"cmd\":\"quit\"}}");
            let _ = d.stdin.flush();
            drop(d.stdin);
            for _ in 0..20 {
                if let Ok(Some(_)) = d.child.try_wait() {
                    return;
                }
                thread::sleep(std::time::Duration::from_millis(15));
            }
            let _ = d.child.kill();
            let _ = d.child.wait();
        }
    }

    pub fn hot_reload_nano(self: &Arc<Self>) -> Result<(), String> {
        self.crash_guard
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reset_breaker();
        self.stop_daemon();
        self.ensure_daemon()?;
        self.push_event(EngineEvent::Info(
            "Hot-reloaded NanoJSLLM engine (zero Rust rebuild).".to_string(),
        ));
        Ok(())
    }

    fn send_daemon_json(&self, line: &str) -> Result<(), String> {
        let mut guard = self.daemon.lock().unwrap_or_else(|e| e.into_inner());
        let Some(ref mut d) = *guard else {
            return Err("NanoJSLLM daemon is not running".to_string());
        };
        writeln!(d.stdin, "{}", line).map_err(|e| format!("Daemon write error: {}", e))?;
        d.stdin
            .flush()
            .map_err(|e| format!("Daemon flush error: {}", e))?;
        Ok(())
    }

    fn send_daemon_ensured(self: &Arc<Self>, line: &str) {
        if let Err(e) = self.ensure_daemon() {
            self.push_event(EngineEvent::Error(e));
            return;
        }
        if let Err(e) = self.send_daemon_json(line) {
            self.push_event(EngineEvent::Error(e));
        }
    }

    #[allow(dead_code)]
    pub fn load_model(self: &Arc<Self>, kind: EngineKind, path: &Path, routing: &str) {
        let lp = LoadParams {
            routing: routing.to_string(),
            ..LoadParams::default()
        };
        self.load_model_with_opts(kind, path, &lp);
    }

    pub fn load_model_with_opts(
        self: &Arc<Self>,
        kind: EngineKind,
        path: &Path,
        opts: &LoadParams,
    ) {
        *self.active_kind.lock().unwrap_or_else(|e| e.into_inner()) = kind;
        *self.active_model_path.lock().unwrap_or_else(|e| e.into_inner()) = Some(path.to_path_buf());
        *self.active_routing.lock().unwrap_or_else(|e| e.into_inner()) = opts.routing.clone();
        *self.last_load_opts.lock().unwrap_or_else(|e| e.into_inner()) = opts.clone();

        // Fast (<3ms) pure-Rust GGUF preflight structural integrity check before allocating
        let pf = gguf_preflight::inspect_model(path);
        if !pf.ok && !pf.blockers.is_empty() {
            let msg = format!("Preflight blocked {}: {}", path.display(), pf.blockers.join("; "));
            supervisor::log_err("preflght", &msg);
            self.push_event(EngineEvent::Error(msg));
            return;
        }
        supervisor::log_info(
            "preflght",
            format!(
                "{} [{}] {} -> {}",
                pf.architecture, pf.model_class, pf.tier_plan, pf.recommended_engine
            ),
        );

        match kind {
            EngineKind::NanoJsLlm => {
                // Abort any active RustNative run and free its model to avoid 2x RAM/VRAM peak
                self.native_abort.store(true, Ordering::SeqCst);
                let my_gen = self.native_load_gen.fetch_add(1, Ordering::SeqCst) + 1;
                match self.native_state.try_lock() {
                    Ok(mut guard) => {
                        *guard = None;
                    }
                    Err(std::sync::TryLockError::WouldBlock) => {
                        let me = Arc::clone(self);
                        thread::spawn(move || {
                            let mut guard = me.native_state.lock().unwrap_or_else(|e| e.into_inner());
                            if me.native_load_gen.load(Ordering::SeqCst) == my_gen {
                                *guard = None;
                            }
                        });
                    }
                    Err(_) => {}
                }
                let cmd = format!(
                    "{{\"cmd\":\"load\",\"path\":{},\"routing\":{},\"kvQuant\":{},\"photonKv\":{},\"lowMem\":{},\"ctx\":{}}}",
                    json_quote(&path.to_string_lossy()),
                    json_quote(&opts.routing),
                    json_quote(&opts.kv_quant),
                    opts.photon_kv,
                    opts.low_mem,
                    opts.ctx
                );
                self.send_daemon_ensured(&cmd);
            }
            EngineKind::RustNative => {
                self.load_rust_native_with_fallback(path, opts, false);
            }
        }
    }

    /// Auto-select fastest compatible engine:
    /// - Supported Dense/MoE GGUF -> Pure-Rust Native + Automatic NVIDIA CUDA GPU (Zero-Sync / Hybrid MoE),
    ///   with seamless fallback to NanoJSLLM if any edge-case tensor format fails to load.
    /// - `.photon` / Inkling-2 / Mamba-2 SSM / Safetensors / Vision -> NanoJSLLM runtime.
    pub fn load_model_auto(self: &Arc<Self>, path: &Path, opts: &LoadParams) {
        *self.active_model_path.lock().unwrap_or_else(|e| e.into_inner()) = Some(path.to_path_buf());
        *self.active_routing.lock().unwrap_or_else(|e| e.into_inner()) = opts.routing.clone();
        *self.last_load_opts.lock().unwrap_or_else(|e| e.into_inner()) = opts.clone();
        let pf = crate::gguf_preflight::inspect_model(path);
        if pf.ok && pf.rust_native_supported {
            *self.active_kind.lock().unwrap_or_else(|e| e.into_inner()) = EngineKind::RustNative;
            self.load_rust_native_with_fallback(path, opts, true);
        } else {
            self.load_model_with_opts(EngineKind::NanoJsLlm, path, opts);
        }
    }

    fn load_rust_native_with_fallback(
        self: &Arc<Self>,
        path: &Path,
        opts: &LoadParams,
        fallback_to_nano: bool,
    ) {
        let p = path.to_path_buf();
        let opts_cl = opts.clone();
        let kv_q = KvQuant::parse(&opts.kv_quant);
        self.native_abort.store(true, Ordering::SeqCst);
        let my_gen = self.native_load_gen.fetch_add(1, Ordering::SeqCst) + 1;
        let me = Arc::clone(self);
        self.push_event(EngineEvent::Progress {
            pct: 10,
            message: format!(
                "Mapping {} into Pure-Rust CUDA+AVX2 engine (KV={})...",
                p.file_name().and_then(|s| s.to_str()).unwrap_or("model"),
                kv_q.as_str()
            ),
        });
        thread::spawn(move || {
            if me.native_load_gen.load(Ordering::SeqCst) != my_gen {
                return;
            }
            // Drop previous model + GPU/CPU KV BEFORE loading the new model (avoids 2x peak RAM/VRAM OOM!)
            *me.native_state.lock().unwrap_or_else(|e| e.into_inner()) = None;
            let t0 = std::time::Instant::now();
            match NativeModel::load_gguf(&p) {
                Ok(m) => {
                    if me.native_load_gen.load(Ordering::SeqCst) != my_gen {
                        return;
                    }
                    me.push_event(EngineEvent::Progress {
                        pct: 45,
                        message: "Uploading tensors to NVIDIA CUDA GPU (Zero-Sync / Hybrid MoE)...".to_string(),
                    });
                    let cuda_msg = m.enable_cuda(512).ok();
                    if me.native_load_gen.load(Ordering::SeqCst) != my_gen {
                        return;
                    }
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let name = m.name.clone();
                    let arch = m.arch.clone();
                    let layers = m.layers;
                    let dim = m.dim;
                    let vocab = m.vocab;
                    let ctx = m.ctx;
                    let moe_tag = if m.is_moe { " MoE" } else { "" };
                    let cpu = crate::simd::detect_cpu();
                    let detail = if let Some(cm) = cuda_msg {
                        format!("Rust CUDA: {} | {}T {}", cm, cpu.threads, cpu.isa)
                    } else {
                        format!(
                            "Pure-Rust mmap+Q8xQ8 (KV={}, {}T {})",
                            kv_q.as_str(),
                            cpu.threads,
                            cpu.isa
                        )
                    };
                    let sess = NativeSession::new(&m, kv_q);
                    {
                        let mut guard = me.native_state.lock().unwrap_or_else(|e| e.into_inner());
                        if me.native_load_gen.load(Ordering::SeqCst) != my_gen {
                            return;
                        }
                        *guard = Some((Arc::new(m), sess));
                    }
                    me.push_event(EngineEvent::Loaded {
                        name,
                        kind: format!("gguf/{}{}", arch, moe_tag),
                        layers,
                        dim,
                        vocab,
                        ctx,
                        ms,
                        detail,
                    });
                }
                Err(e) => {
                    if fallback_to_nano {
                        me.push_event(EngineEvent::Info(format!(
                            "Auto-GPU routing to NanoJSLLM ({})",
                            e
                        )));
                        me.load_model_with_opts(EngineKind::NanoJsLlm, &p, &opts_cl);
                    } else {
                        me.push_event(EngineEvent::Error(format!(
                            "Rust Native loader supports 16-dtype Dense/MoE GGUF (F32/F16/BF16/Q4_0..Q8_0/Q2_K..Q6_K/IQ4_NL/MXFP4/NVFP4) + PHOTON v1: {}. Switch Engine to Auto or NanoJSLLM for Ternary/Hybrid SSM/Looped.",
                            e
                        )));
                    }
                }
            }
        });
    }

    pub fn load_url(self: &Arc<Self>, url: &str, opts: &LoadParams) {
        if self.active_kind() == EngineKind::RustNative {
            let trimmed = url.trim().to_string();
            let is_https = match is_valid_download_url(&trimmed) {
                Ok(h) => h,
                Err(msg) => {
                    self.push_event(EngineEvent::Error(msg));
                    return;
                }
            };
            let my_gen = self.native_load_gen.fetch_add(1, Ordering::SeqCst) + 1;
            let me = Arc::clone(self);
            let opts_cl = opts.clone();
            thread::spawn(move || {
                let dl_dir = me.cache_dir.join("downloads");
                if let Err(e) = std::fs::create_dir_all(&dl_dir) {
                    me.push_event(EngineEvent::Error(format!("Failed to create download dir: {}", e)));
                    return;
                }
                let fname = sanitize_download_filename(&trimmed);
                let dst = dl_dir.join(&fname);
                let part = dl_dir.join(format!("{}.part.{}.{}", fname, std::process::id(), my_gen));
                me.push_event(EngineEvent::Progress {
                    pct: 15,
                    message: format!("Downloading {} (Pure-Rust Zero-Node)...", fname),
                });
                let mut cmd = Command::new("curl");
                if is_https {
                    cmd.args([
                        "-fsSgL",
                        "--proto",
                        "=https",
                        "--proto-redir",
                        "=https",
                        "--connect-timeout",
                        "15",
                        "--max-time",
                        "600",
                        "-o",
                    ]);
                } else {
                    // Loopback HTTP: disable redirects to prevent redirect-to-arbitrary-host SSRF
                    cmd.args([
                        "-fsSg",
                        "--proto",
                        "=http",
                        "--connect-timeout",
                        "15",
                        "--max-time",
                        "600",
                        "-o",
                    ]);
                }
                cmd.arg(&part).arg("--").arg(&trimmed);
                #[cfg(windows)]
                cmd.creation_flags(0x0800_0000);
                match cmd.output() {
                    Ok(o) if o.status.success() && part.is_file() => {
                        if me.native_load_gen.load(Ordering::SeqCst) != my_gen {
                            let _ = std::fs::remove_file(&part);
                            return;
                        }
                        let _ = std::fs::remove_file(&dst);
                        if let Err(e) = std::fs::rename(&part, &dst) {
                            let _ = std::fs::remove_file(&part);
                            me.push_event(EngineEvent::Error(format!(
                                "Failed to finalize downloaded model: {}",
                                e
                            )));
                            return;
                        }
                        if me.native_load_gen.load(Ordering::SeqCst) == my_gen {
                            me.load_model_auto(&dst, &opts_cl);
                        }
                    }
                    Ok(o) => {
                        let _ = std::fs::remove_file(&part);
                        me.push_event(EngineEvent::Error(format!(
                            "Download failed: {}",
                            String::from_utf8_lossy(&o.stderr).trim()
                        )));
                    }
                    Err(e) => {
                        let _ = std::fs::remove_file(&part);
                        me.push_event(EngineEvent::Error(format!("curl failed: {}", e)));
                    }
                }
            });
            return;
        }
        *self.active_kind.lock().unwrap_or_else(|e| e.into_inner()) = EngineKind::NanoJsLlm;
        let cmd = format!(
            "{{\"cmd\":\"loadUrl\",\"url\":{},\"routing\":{},\"kvQuant\":{},\"photonKv\":{},\"lowMem\":{}}}",
            json_quote(url),
            json_quote(&opts.routing),
            json_quote(&opts.kv_quant),
            opts.photon_kv,
            opts.low_mem
        );
        self.send_daemon_ensured(&cmd);
    }

    pub fn load_vision(self: &Arc<Self>, path: &Path) {
        if self.active_kind() == EngineKind::RustNative {
            let p = path.to_path_buf();
            let me = Arc::clone(self);
            thread::spawn(move || match VisionModel::load_gguf(&p) {
                Ok(vm) => {
                    let msg = format!(
                        "Vision mmproj loaded (Pure-Rust Zero-Node): {} (projector={})",
                        p.file_name().and_then(|s| s.to_str()).unwrap_or("mmproj"),
                        vm.projector_type
                    );
                    *me.vision_model.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(vm));
                    me.push_event(EngineEvent::Info(msg));
                }
                Err(e) => me.push_event(EngineEvent::Error(format!("Vision load failed: {}", e))),
            });
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"loadVision\",\"path\":{}}}",
            json_quote(&path.to_string_lossy())
        );
        self.send_daemon_ensured(&cmd);
    }

    pub fn load_draft(self: &Arc<Self>, path: &Path) {
        if self.active_kind() == EngineKind::RustNative {
            let p = path.to_path_buf();
            let me = Arc::clone(self);
            let kvq = {
                let lp = self.last_load_opts.lock().unwrap_or_else(|e| e.into_inner());
                KvQuant::parse(&lp.kv_quant)
            };
            thread::spawn(move || match NativeDrafter::load_auto(&p, kvq, 4) {
                Ok(dr) => {
                    let desc = match &dr {
                        NativeDrafter::Standalone { model, draft_k, .. } => {
                            let _ = model.enable_cuda(512);
                            format!(
                                "Standalone Speculative Drafter loaded (Pure-Rust Zero-Node): {} (k={})",
                                model.name, draft_k
                            )
                        }
                        NativeDrafter::Mtp(mtp) => format!(
                            "MTP Speculative Drafter loaded (Pure-Rust Zero-Node): arch={} layers={} hidden={}",
                            mtp.arch, mtp.layers, mtp.hidden_dim
                        ),
                        NativeDrafter::DFlash { drafter, .. } => {
                            let gpu = drafter.enable_cuda();
                            format!(
                                "DFlash Block-Diffusion Drafter loaded (Pure-Rust Zero-Node): {} (L={} B={} taps={:?} gpu={})",
                                drafter.name, drafter.layers_cnt, drafter.block_size, drafter.target_layers, gpu
                            )
                        }
                    };
                    *me.drafter.lock().unwrap_or_else(|e| e.into_inner()) = Some(dr);
                    me.push_event(EngineEvent::Info(desc));
                }
                Err(e) => me.push_event(EngineEvent::Error(format!("Draft load failed: {}", e))),
            });
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"loadDraft\",\"path\":{}}}",
            json_quote(&path.to_string_lossy())
        );
        self.send_daemon_ensured(&cmd);
    }

    pub fn estimate_footprint(self: &Arc<Self>, path: &Path, _kv_quant: &str) {
        // Instant (<3ms) pure-Rust GGUF/PHOTON preflight + 3-tier VRAM/RAM/SSD planner (zero Node!)
        let p = path.to_path_buf();
        let me = Arc::clone(self);
        thread::spawn(move || {
            let rep = gguf_preflight::inspect_model(&p);
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_string();
            me.push_event(EngineEvent::Footprint {
                name,
                report: rep.format_human(),
            });
        });
    }

    pub fn send_chat(
        self: &Arc<Self>,
        messages: Vec<(String, String)>,
        max_tokens: usize,
        temperature: f32,
    ) {
        let mut p = ChatParams::default();
        p.max_tokens = max_tokens;
        p.temperature = temperature;
        self.send_chat_ext(messages, &p);
    }

    pub fn send_chat_ext(
        self: &Arc<Self>,
        messages: Vec<(String, String)>,
        params: &ChatParams,
    ) {
        let kind = self.active_kind();
        match kind {
            EngineKind::NanoJsLlm => {
                let mut arr = String::from("[");
                for (i, (role, content)) in messages.iter().enumerate() {
                    if i > 0 {
                        arr.push(',');
                    }
                    arr.push_str(&format!(
                        "{{\"role\":{},\"content\":{}}}",
                        json_quote(role),
                        json_quote(content)
                    ));
                }
                arr.push(']');
                let cmd = format!(
                    "{{\"cmd\":\"chat\",\"messages\":{},\"systemPrompt\":{},\"maxTokens\":{},\"temperature\":{:.3},\"topK\":{},\"topP\":{:.3},\"minP\":{:.3},\"repeatPenalty\":{:.3},\"seed\":{},\"thinkingBudget\":{},\"stop\":{},\"ragEnabled\":{},\"ragTopK\":{},\"autoCompact\":{},\"imagePath\":{}}}",
                    arr,
                    json_quote(&params.system_prompt),
                    params.max_tokens,
                    finite_f32(params.temperature, 0.0),
                    params.top_k,
                    finite_f32(params.top_p, 0.95),
                    finite_f32(params.min_p, 0.0),
                    finite_f32(params.repeat_penalty, 1.0),
                    params.seed,
                    params.thinking_budget,
                    json_quote(&params.stop),
                    params.rag_enabled,
                    params.rag_top_k,
                    params.auto_compact,
                    json_quote(&params.image_path)
                );
                self.send_daemon_ensured(&cmd);
            }
            EngineKind::RustNative => {
                // Atomic busy gate prevents TOCTOU double-spawn before worker acquires native_state
                if self
                    .native_busy
                    .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                    .is_err()
                {
                    self.push_event(EngineEvent::Error(
                        "Rust Native engine is busy; click Stop first.".to_string(),
                    ));
                    return;
                }
                // Non-blocking check so UI thread NEVER freezes while an active load/generation holds native_state
                match self.native_state.try_lock() {
                    Ok(g) if g.is_none() => {
                        self.native_busy.store(false, Ordering::SeqCst);
                        self.push_event(EngineEvent::Error(
                            "No model loaded in Rust Native engine. Load a .gguf model first."
                                .to_string(),
                        ));
                        return;
                    }
                    Err(std::sync::TryLockError::WouldBlock) => {
                        self.native_busy.store(false, Ordering::SeqCst);
                        self.push_event(EngineEvent::Error(
                            "Rust Native engine is busy; click Stop first.".to_string(),
                        ));
                        return;
                    }
                    _ => {}
                }
                self.native_abort.store(false, Ordering::SeqCst);
                let abort_flag = Arc::clone(&self.native_abort);
                let busy_guard = AtomicBoolGuard(Arc::clone(&self.native_busy));
                let me = Arc::clone(&self);
                let max_tokens = params.max_tokens;
                let thinking_budget = params.thinking_budget;
                let stop_strings: Vec<String> = params
                    .stop
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                let sample = SampleParams {
                    temperature: finite_f32(params.temperature, 0.0).max(0.0),
                    top_k: params.top_k,
                    top_p: finite_f32(params.top_p, 0.95).clamp(0.01, 1.0),
                    min_p: finite_f32(params.min_p, 0.0).clamp(0.0, 0.99),
                    repeat_penalty: finite_f32(params.repeat_penalty, 1.0).clamp(0.5, 2.5),
                    repeat_last_n: 64,
                    seed: if params.seed >= 0 {
                        params.seed as u64
                    } else {
                        std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_nanos() as u64)
                            .unwrap_or(42)
                    },
                    stop_strings,
                };
                let mut msgs = messages;
                if params.rag_enabled {
                    let last_user = msgs
                        .iter()
                        .rev()
                        .find(|(r, _)| r == "user")
                        .map(|(_, c)| c.clone())
                        .unwrap_or_default();
                    let rag_ctx = {
                        let rg = self.rag.lock().unwrap_or_else(|e| e.into_inner());
                        rg.build_context(&last_user, params.rag_top_k.max(1))
                    };
                    if !rag_ctx.is_empty() {
                        if let Some(last) = msgs.iter_mut().rev().find(|(r, _)| r == "user") {
                            last.1 = format!("{}\n{}", rag_ctx, last.1);
                        }
                    }
                }
                if !params.system_prompt.trim().is_empty()
                    && msgs.first().map(|(r, _)| r != "system").unwrap_or(true)
                {
                    msgs.insert(0, ("system".to_string(), params.system_prompt.clone()));
                }
                thread::spawn(move || {
                    let _busy = busy_guard;
                    let mut state_guard =
                        me.native_state.lock().unwrap_or_else(|e| e.into_inner());
                    let Some((ref model, ref mut sess)) = *state_guard else {
                        me.push_event(EngineEvent::Error(
                            "No model loaded in Rust Native engine.".to_string(),
                        ));
                        return;
                    };
                    let eff_effort: Option<&'static str> = if thinking_budget == 0 {
                        if model.is_atem_model() {
                            // Muse-Glimmer 1.5 requires allowed_efforts in {8, 32, 256, 512}; cap via ReasoningBudgetGuard(16) instead of unsupported strength 0!
                            Some("low")
                        } else {
                            Some("none")
                        }
                    } else if thinking_budget > 0 && model.is_atem_model() {
                        if thinking_budget <= 32 {
                            Some("low")
                        } else if thinking_budget <= 128 {
                            Some("medium")
                        } else if thinking_budget <= 384 {
                            Some("high")
                        } else {
                            Some("xhigh")
                        }
                    } else {
                        None
                    };
                    let guard_budget: Option<usize> = if thinking_budget == 0 {
                        if model.is_atem_model() { Some(16) } else { None }
                    } else if thinking_budget > 0 {
                        Some(thinking_budget as usize)
                    } else if max_tokens >= 64 {
                        // Auto (`-1`): reserve >= 25% of `max_tokens` for the final user-facing reply!
                        Some((max_tokens * 3 / 4).max(32))
                    } else {
                        None
                    };
                    sess.set_reasoning_budget(model, guard_budget);
                    let ids = model.format_chat_with_reasoning(&msgs, eff_effort, false);
                    let t_start = Instant::now();
                    let mut t_first: Option<Instant> = None;
                    let mut last_tel = Instant::now();
                    let mut gen_tok: usize = 0;
                    let base_ctx = sess.pos.max(ids.len());
                    let ctx_max = model.ctx;
                    me.push_event(EngineEvent::Telemetry {
                        phase: "prefill".to_string(),
                        pct: 0,
                        tokens: 0,
                        ttft_ms: 0.0,
                        tok_per_sec: 0.0,
                        ctx_used: base_ctx.min(ctx_max),
                        ctx_max,
                        rss_mb: supervisor::process_rss_mb(),
                        ssd_hit_pct: 0.0,
                        ssd_read_mb: 0.0,
                    });
                    let mut on_tok = |piece: &str| -> bool {
                        if abort_flag.load(Ordering::SeqCst) {
                            return false;
                        }
                        let now = Instant::now();
                        let is_first = t_first.is_none();
                        let tf = *t_first.get_or_insert(now);
                        gen_tok += 1;
                        me.push_event(EngineEvent::Delta(piece.to_string()));
                        if is_first || gen_tok == 2 || now.duration_since(last_tel) >= Duration::from_millis(160) {
                            last_tel = now;
                            let ttft_ms = tf.duration_since(t_start).as_secs_f64() * 1000.0;
                            let dec_s = now.duration_since(tf).as_secs_f64();
                            let tps = if gen_tok > 1 && dec_s > 0.001 {
                                (gen_tok - 1) as f64 / dec_s
                            } else {
                                let tot_s = now.duration_since(t_start).as_secs_f64();
                                if tot_s > 0.001 { gen_tok as f64 / tot_s } else { 0.0 }
                            };
                            me.push_event(EngineEvent::Telemetry {
                                phase: "decode".to_string(),
                                pct: 0,
                                tokens: gen_tok,
                                ttft_ms,
                                tok_per_sec: tps,
                                ctx_used: (base_ctx + gen_tok).min(ctx_max),
                                ctx_max,
                                rss_mb: supervisor::process_rss_mb(),
                                ssd_hit_pct: 0.0,
                                ssd_read_mb: 0.0,
                            });
                        }
                        !abort_flag.load(Ordering::SeqCst)
                    };
                    let mut dr_guard = me.drafter.lock().unwrap_or_else(|e| e.into_inner());
                    let st = match dr_guard.as_mut() {
                        Some(NativeDrafter::DFlash { drafter, session: df_sess })
                            if sess.loras.is_empty() && sample.temperature <= 0.0 =>
                        {
                            crate::native_draft::generate_with_dflash_draft(
                                model,
                                sess,
                                drafter,
                                df_sess,
                                &ids,
                                max_tokens,
                                &sample,
                                &mut on_tok,
                            )
                            .1
                        }
                        Some(NativeDrafter::Standalone { model: dm, session: ds, draft_k })
                            if sess.loras.is_empty() && sample.temperature <= 0.0 =>
                        {
                            crate::native_draft::generate_with_standalone_draft(
                                model,
                                sess,
                                dm,
                                ds,
                                &ids,
                                max_tokens,
                                *draft_k,
                                &sample,
                                &mut on_tok,
                            )
                            .1
                        }
                        _ => {
                            drop(dr_guard);
                            model
                                .generate_with_session(sess, &ids, max_tokens, &sample, &mut on_tok)
                                .2
                        }
                    };
                    let was_aborted = abort_flag.load(Ordering::SeqCst);
                    let rss_mb = supervisor::process_rss_mb();
                    me.push_event(EngineEvent::Done {
                        tokens: st.gen_tokens,
                        ttft_ms: st.prefill_ms,
                        total_ms: st.prefill_ms + st.decode_ms,
                        tok_per_sec: st.tok_per_sec,
                        aborted: was_aborted,
                        ctx_used: st.ctx_used,
                        ctx_max: st.ctx_max,
                        rss_mb,
                        ssd_hit_pct: if st.prompt_tokens > 0 {
                            (st.cached_prefix_tokens as f64) * 100.0 / (st.prompt_tokens as f64)
                        } else {
                            100.0
                        },
                        ssd_read_mb: 0.0,
                    });
                });
            }
        }
    }

    pub fn abort(&self) {
        self.native_abort.store(true, Ordering::SeqCst);
        let _ = self.send_daemon_json("{\"cmd\":\"abort\"}");
    }

    pub fn reset(&self) {
        match self.native_state.try_lock() {
            Ok(mut sg) => {
                if let Some((_, ref mut s)) = *sg {
                    s.reset();
                }
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                // Avoid blocking Win32 UI thread; abort active run and reset asynchronously
                self.native_abort.store(true, Ordering::SeqCst);
                let ns = Arc::clone(&self.native_state);
                thread::spawn(move || {
                    let mut sg = ns.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some((_, ref mut s)) = *sg {
                        s.reset();
                    }
                });
            }
            Err(_) => {}
        }
        let _ = self.send_daemon_json("{\"cmd\":\"reset\"}");
    }

    pub fn compact_context(self: &Arc<Self>, messages: &[(String, String)]) {
        if self.active_kind() == EngineKind::RustNative {
            let (saved_tokens, compacted_count, out_msgs) =
                native_local::compact_messages_native(messages);
            match self.native_state.try_lock() {
                Ok(mut sg) => {
                    if let Some((_, ref mut sess)) = *sg {
                        sess.reset();
                    }
                }
                Err(std::sync::TryLockError::WouldBlock) => {
                    self.native_abort.store(true, Ordering::SeqCst);
                    let ns = Arc::clone(&self.native_state);
                    thread::spawn(move || {
                        let mut sg = ns.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some((_, ref mut sess)) = *sg {
                            sess.reset();
                        }
                    });
                }
                Err(_) => {}
            }
            self.push_event(EngineEvent::Compacted {
                saved_tokens,
                compacted_count,
                messages: out_msgs,
            });
            return;
        }
        let mut arr = String::from("[");
        for (i, (role, content)) in messages.iter().enumerate() {
            if i > 0 {
                arr.push(',');
            }
            arr.push_str(&format!(
                "{{\"role\":{},\"content\":{}}}",
                json_quote(role),
                json_quote(content)
            ));
        }
        arr.push(']');
        let cmd = format!("{{\"cmd\":\"compact\",\"messages\":{}}}", arr);
        self.send_daemon_ensured(&cmd);
    }

    pub fn trim_memory(self: &Arc<Self>, aggressive: bool) {
        if self.active_kind() == EngineKind::RustNative {
            if aggressive {
                if let Ok(mut sg) = self.native_state.try_lock() {
                    if let Some((_, ref mut sess)) = *sg {
                        sess.reset();
                    }
                }
                *self.drafter.lock().unwrap_or_else(|e| e.into_inner()) = None;
                *self.vision_model.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
            let rss = supervisor::process_rss_mb();
            self.push_event(EngineEvent::Info(format!(
                "Pure-Rust memory trim ({}) complete | RSS={:.1} MB (0 Node.js)",
                if aggressive { "aggressive KV+aux reset" } else { "gentle" },
                rss
            )));
            return;
        }
        let cmd = format!("{{\"cmd\":\"trim\",\"aggressive\":{}}}", aggressive);
        self.send_daemon_ensured(&cmd);
    }

    pub fn build_hotpack(self: &Arc<Self>, max_mb: usize) {
        if self.active_kind() != EngineKind::NanoJsLlm {
            self.push_event(EngineEvent::Info(format!(
                "Rust Native uses zero-copy OS mmap + CUDA VRAM pinning (Hot-Pack not needed; cap={} MB).",
                max_mb
            )));
            return;
        }
        let cmd = format!("{{\"cmd\":\"hotpack\",\"maxMB\":{}}}", max_mb);
        self.send_daemon_ensured(&cmd);
    }

    // ---- Offline RAG (100% Pure-Rust Hybrid BM25 + TF-IDF in RustNative mode) ----
    pub fn rag_add_file(self: &Arc<Self>, path: &Path) {
        self.rag_add_files(&[path.to_path_buf()]);
    }

    pub fn rag_add_files(self: &Arc<Self>, paths: &[PathBuf]) {
        if paths.is_empty() {
            return;
        }
        if self.active_kind() == EngineKind::RustNative {
            let ps = paths.to_vec();
            let me = Arc::clone(self);
            thread::spawn(move || {
                let (files_ok, chunks_added, docs, chunks) = {
                    let mut rg = me.rag.lock().unwrap_or_else(|e| e.into_inner());
                    let (f, c) = rg.add_files(&ps);
                    let (d, ch) = rg.stats();
                    (f, c, d, ch)
                };
                me.push_event(EngineEvent::RagStatus {
                    docs,
                    chunks,
                    message: format!(
                        "Pure-Rust RAG indexed {} file(s) (+{} chunks, total {}/{} | 0 Node.js)",
                        files_ok, chunks_added, docs, chunks
                    ),
                });
            });
            return;
        }
        let mut arr = String::from("[");
        for (i, p) in paths.iter().enumerate() {
            if i > 0 {
                arr.push(',');
            }
            arr.push_str(&json_quote(&p.to_string_lossy()));
        }
        arr.push(']');
        let cmd = format!("{{\"cmd\":\"ragAddFiles\",\"paths\":{}}}", arr);
        self.send_daemon_ensured(&cmd);
    }

    pub fn rag_add_folder(self: &Arc<Self>, dir: &Path) {
        if self.active_kind() == EngineKind::RustNative {
            let d = dir.to_path_buf();
            let me = Arc::clone(self);
            thread::spawn(move || {
                let (files_ok, chunks_added, docs, chunks) = {
                    let mut rg = me.rag.lock().unwrap_or_else(|e| e.into_inner());
                    let (f, c) = rg.add_folder(&d);
                    let (ds, ch) = rg.stats();
                    (f, c, ds, ch)
                };
                me.push_event(EngineEvent::RagStatus {
                    docs,
                    chunks,
                    message: format!(
                        "Pure-Rust RAG indexed folder ({} files, +{} chunks | 0 Node.js)",
                        files_ok, chunks_added
                    ),
                });
            });
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"ragAddFolder\",\"dir\":{}}}",
            json_quote(&dir.to_string_lossy())
        );
        self.send_daemon_ensured(&cmd);
    }

    pub fn rag_clear(self: &Arc<Self>) {
        if self.active_kind() == EngineKind::RustNative {
            self.rag.lock().unwrap_or_else(|e| e.into_inner()).clear();
            self.push_event(EngineEvent::RagStatus {
                docs: 0,
                chunks: 0,
                message: "Cleared Pure-Rust offline RAG index.".to_string(),
            });
            return;
        }
        self.send_daemon_ensured("{\"cmd\":\"ragClear\"}");
    }

    // ---- Code / Autonomous Agent Workspace (100% Pure-Rust Zero-Node) ----
    pub fn ws_open(self: &Arc<Self>, dir: &Path) {
        if self.active_kind() == EngineKind::RustNative {
            let d = dir.to_path_buf();
            let me = Arc::clone(self);
            thread::spawn(move || {
                let res = me.ws.lock().unwrap_or_else(|e| e.into_inner()).open(&d);
                match res {
                    Ok((root, count, files)) => {
                        me.push_event(EngineEvent::WsList {
                            dir: root.clone(),
                            count,
                            files,
                        });
                        me.push_event(EngineEvent::WsLog(format!(
                            "[Workspace Pure-Rust] Opened {} ({} files, 0 Node.js)",
                            root, count
                        )));
                    }
                    Err(e) => me.push_event(EngineEvent::WsLog(format!("[Error] {}", e))),
                }
            });
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"wsOpen\",\"dir\":{}}}",
            json_quote(&dir.to_string_lossy())
        );
        self.send_daemon_ensured(&cmd);
    }

    pub fn ws_read(self: &Arc<Self>, rel: &str) {
        if self.active_kind() == EngineKind::RustNative {
            let r = rel.to_string();
            let me = Arc::clone(self);
            thread::spawn(move || {
                let res = me.ws.lock().unwrap_or_else(|e| e.into_inner()).read(&r);
                match res {
                    Ok((path, content)) => me.push_event(EngineEvent::WsFile { path, content }),
                    Err(e) => me.push_event(EngineEvent::WsLog(format!("[Read Error] {}", e))),
                }
            });
            return;
        }
        let cmd = format!("{{\"cmd\":\"wsRead\",\"path\":{}}}", json_quote(rel));
        self.send_daemon_ensured(&cmd);
    }

    pub fn ws_write(self: &Arc<Self>, rel: &str, content: &str) {
        if self.active_kind() == EngineKind::RustNative {
            let r = rel.to_string();
            let c = content.to_string();
            let me = Arc::clone(self);
            thread::spawn(move || {
                let mut ws = me.ws.lock().unwrap_or_else(|e| e.into_inner());
                match ws.write(&r, &c) {
                    Ok((path, bytes, files)) => {
                        let (dir, count, _) = ws.list_snapshot();
                        drop(ws);
                        me.push_event(EngineEvent::WsList { dir, count, files });
                        me.push_event(EngineEvent::WsLog(format!(
                            "[Saved] {} ({} bytes, undo ready)",
                            path, bytes
                        )));
                    }
                    Err(e) => me.push_event(EngineEvent::WsLog(format!("[Write Error] {}", e))),
                }
            });
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"wsWrite\",\"path\":{},\"content\":{}}}",
            json_quote(rel),
            json_quote(content)
        );
        self.send_daemon_ensured(&cmd);
    }

    pub fn ws_undo(self: &Arc<Self>) {
        if self.active_kind() == EngineKind::RustNative {
            let me = Arc::clone(self);
            thread::spawn(move || {
                let mut ws = me.ws.lock().unwrap_or_else(|e| e.into_inner());
                match ws.undo() {
                    Ok(msg) => {
                        let (dir, count, files) = ws.list_snapshot();
                        drop(ws);
                        me.push_event(EngineEvent::WsList { dir, count, files });
                        me.push_event(EngineEvent::WsLog(msg));
                    }
                    Err(e) => me.push_event(EngineEvent::WsLog(format!("[Undo] {}", e))),
                }
            });
            return;
        }
        self.send_daemon_ensured("{\"cmd\":\"wsUndo\"}");
    }

    pub fn ws_index(self: &Arc<Self>) {
        if self.active_kind() == EngineKind::RustNative {
            let me = Arc::clone(self);
            thread::spawn(move || {
                let root = me.ws.lock().unwrap_or_else(|e| e.into_inner()).root().map(Path::to_path_buf);
                let Some(dir) = root else {
                    me.push_event(EngineEvent::WsLog("Open a workspace folder before indexing.".to_string()));
                    return;
                };
                let (files_ok, chunks_added, docs, chunks) = {
                    let mut rg = me.rag.lock().unwrap_or_else(|e| e.into_inner());
                    let (f, c) = rg.add_folder(&dir);
                    let (ds, ch) = rg.stats();
                    (f, c, ds, ch)
                };
                me.push_event(EngineEvent::RagStatus {
                    docs,
                    chunks,
                    message: format!("Indexed workspace ({} files, +{} chunks)", files_ok, chunks_added),
                });
                me.push_event(EngineEvent::WsLog(format!(
                    "[Indexed] {} workspace files -> {} RAG chunks (Pure-Rust)",
                    files_ok, chunks_added
                )));
            });
            return;
        }
        self.send_daemon_ensured("{\"cmd\":\"wsIndex\"}");
    }

    pub fn ws_run_js(self: &Arc<Self>, code: &str) {
        if self.active_kind() == EngineKind::RustNative {
            let c = code.to_string();
            let me = Arc::clone(self);
            thread::spawn(move || match native_local::eval_sandbox_native(&c) {
                Ok(out) => me.push_event(EngineEvent::WsLog(format!(
                    "[Pure-Rust Sandbox (0 Node.js)]\n{}",
                    out
                ))),
                Err(e) => me.push_event(EngineEvent::WsLog(format!("[Sandbox Error] {}", e))),
            });
            return;
        }
        let cmd = format!("{{\"cmd\":\"wsRunJs\",\"code\":{}}}", json_quote(code));
        self.send_daemon_ensured(&cmd);
    }

    pub fn ws_export_zip(self: &Arc<Self>, out_path: &Path) {
        if self.active_kind() == EngineKind::RustNative {
            let out = out_path.to_path_buf();
            let me = Arc::clone(self);
            thread::spawn(move || {
                let res = me.ws.lock().unwrap_or_else(|e| e.into_inner()).export_zip(&out);
                match res {
                    Ok((n, bytes)) => me.push_event(EngineEvent::WsLog(format!(
                        "[ZIP32 Exported (Pure-Rust)] {} ({} files, {} bytes)",
                        out.display(),
                        n,
                        bytes
                    ))),
                    Err(e) => me.push_event(EngineEvent::WsLog(format!("[ZIP Error] {}", e))),
                }
            });
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"wsExportZip\",\"outPath\":{}}}",
            json_quote(&out_path.to_string_lossy())
        );
        self.send_daemon_ensured(&cmd);
    }

    pub fn ws_agent(self: &Arc<Self>, goal: &str, max_steps: usize) {
        if self.active_kind() == EngineKind::RustNative {
            if self
                .native_busy
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                self.push_event(EngineEvent::WsLog(
                    "[Agent] Engine is busy; click Stop first.".to_string(),
                ));
                return;
            }
            self.native_abort.store(false, Ordering::SeqCst);
            let abort_flag = Arc::clone(&self.native_abort);
            let busy_guard = AtomicBoolGuard(Arc::clone(&self.native_busy));
            let goal_s = goal.to_string();
            let steps = max_steps.clamp(1, 8);
            let me = Arc::clone(self);
            thread::spawn(move || {
                let _busy = busy_guard;
                let files_list = me.ws.lock().unwrap_or_else(|e| e.into_inner()).list_snapshot().2;
                let rag_ctx = me.rag.lock().unwrap_or_else(|e| e.into_inner()).build_context(&goal_s, 3);
                // Clone Arc<NativeModel> under brief lock and use an isolated ephemeral KV session
                // so Chat KV is never wiped and native_state is never held across multi-step loops.
                let model = {
                    let sg = me.native_state.lock().unwrap_or_else(|e| e.into_inner());
                    sg.as_ref().map(|(m, _)| Arc::clone(m))
                };
                let Some(model) = model else {
                    me.push_event(EngineEvent::WsLog(
                        "[Agent] Load a GGUF model in Chat first before running Pure-Rust Agent.".to_string(),
                    ));
                    return;
                };
                let mut agent_sess = NativeSession::new(&model, KvQuant::K8V4);
                me.push_event(EngineEvent::WsLog(format!(
                    "[Pure-Rust Autonomous Agent (0 Node.js)] Goal: {} (max {} steps)",
                    goal_s, steps
                )));
                let sys = "You are a concise coding agent. Available commands on their own line: [READ path], [EVAL expr], [DONE summary].";
                let mut prompt = format!(
                    "Workspace files:\n{}\n{}\nGoal: {}",
                    files_list.lines().take(40).collect::<Vec<_>>().join("\n"),
                    rag_ctx,
                    goal_s
                );
                let sp = SampleParams::default();
                for step in 1..=steps {
                    if abort_flag.load(Ordering::SeqCst) {
                        me.push_event(EngineEvent::WsLog("[Agent] Aborted by user.".to_string()));
                        break;
                    }
                    let ids = model.format_chat(&[
                        ("system".to_string(), sys.to_string()),
                        ("user".to_string(), prompt.clone()),
                    ]);
                    agent_sess.reset();
                    let (reply, _, _) = model.generate_with_session(
                        &mut agent_sess,
                        &ids,
                        256,
                        &sp,
                        |_| !abort_flag.load(Ordering::SeqCst),
                    );
                    me.push_event(EngineEvent::WsLog(format!("[Step {}/{}]\n{}", step, steps, reply.trim())));
                    if abort_flag.load(Ordering::SeqCst) {
                        me.push_event(EngineEvent::WsLog("[Agent] Aborted by user.".to_string()));
                        break;
                    }
                    if let Some(rest) = reply.find("[READ ").map(|i| &reply[i + 6..]) {
                        if let Some(end) = rest.find(']') {
                            let target = rest[..end].trim();
                            let read_res = me.ws.lock().unwrap_or_else(|e| e.into_inner()).read(target);
                            let snippet = match read_res {
                                Ok((_, txt)) => txt.chars().take(1500).collect::<String>(),
                                Err(e) => format!("Error: {}", e),
                            };
                            prompt = format!("Content of {}:\n{}\nContinue goal: {}", target, snippet, goal_s);
                            continue;
                        }
                    }
                    if let Some(rest) = reply.find("[EVAL ").map(|i| &reply[i + 6..]) {
                        if let Some(end) = rest.find(']') {
                            let expr = rest[..end].trim();
                            let ev = native_local::eval_sandbox_native(expr)
                                .unwrap_or_else(|e| format!("Error: {}", e));
                            me.push_event(EngineEvent::WsLog(format!("[Agent Eval] {} => {}", expr, ev)));
                            prompt = format!("Eval result: {}\nContinue goal: {}", ev, goal_s);
                            continue;
                        }
                    }
                    break;
                }
            });
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"wsAgent\",\"goal\":{},\"maxSteps\":{}}}",
            json_quote(goal),
            max_steps
        );
        self.send_daemon_ensured(&cmd);
    }

    // ---- Model Editor (100% Pure-Rust Zero-Node GGUF Inspector, Diagnostics & QLoRA/DoRA) ----
    pub fn ed_load(self: &Arc<Self>, path: &Path) {
        if self.active_kind() == EngineKind::RustNative {
            let p = path.to_path_buf();
            let me = Arc::clone(self);
            thread::spawn(move || {
                let res = me.ed.lock().unwrap_or_else(|e| e.into_inner()).load(&p);
                match res {
                    Ok((path_s, count, tensors, summary)) => {
                        me.push_event(EngineEvent::EdState {
                            path: path_s,
                            count,
                            can_undo: false,
                            can_redo: false,
                            tensors,
                            summary,
                        });
                    }
                    Err(e) => me.push_event(EngineEvent::EdLog(format!("[Editor Load Error] {}", e))),
                }
            });
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"edLoad\",\"path\":{}}}",
            json_quote(&path.to_string_lossy())
        );
        self.send_daemon_ensured(&cmd);
    }

    pub fn ed_tensor_info(self: &Arc<Self>, name: &str) {
        if self.active_kind() == EngineKind::RustNative {
            let n = name.to_string();
            let me = Arc::clone(self);
            thread::spawn(move || {
                let res = me.ed.lock().unwrap_or_else(|e| e.into_inner()).tensor_info(&n);
                match res {
                    Ok(info) => me.push_event(EngineEvent::EdLog(info)),
                    Err(e) => me.push_event(EngineEvent::EdLog(format!("[Tensor Info] {}", e))),
                }
            });
            return;
        }
        let cmd = format!("{{\"cmd\":\"edTensorInfo\",\"name\":{}}}", json_quote(name));
        self.send_daemon_ensured(&cmd);
    }

    pub fn ed_op(self: &Arc<Self>, name: &str, op: &str, val: f64, key: &str, meta_val: &str) {
        if self.active_kind() == EngineKind::RustNative {
            self.push_event(EngineEvent::EdLog(format!(
                "[Pure-Rust Editor] Inspect/Diagnostics & QLoRA/DoRA training run natively with 0 Node.js. In-place tensor surgery ('{}' on '{}') is non-destructive here; train a LoRA/DoRA adapter or switch Engine to NanoJSLLM for destructive tensor rewrites.",
                op, name
            )));
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"edOp\",\"name\":{},\"op\":{},\"val\":{:.6},\"key\":{},\"metaVal\":{}}}",
            json_quote(name),
            json_quote(op),
            finite_f64(val, 0.0),
            json_quote(key),
            json_quote(meta_val)
        );
        self.send_daemon_ensured(&cmd);
    }

    pub fn ed_requant(self: &Arc<Self>, dtype: &str, only_2d: bool) {
        if self.active_kind() == EngineKind::RustNative {
            self.push_event(EngineEvent::EdLog(format!(
                "[Pure-Rust Editor] Loaded GGUF stays zero-copy mmap. Use Pure-Rust QLoRA/DoRA training or switch Engine to NanoJSLLM for full-model requant to {}.",
                dtype
            )));
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"edRequant\",\"dtype\":{},\"only2D\":{}}}",
            json_quote(dtype),
            only_2d
        );
        self.send_daemon_ensured(&cmd);
    }

    pub fn ed_merge(self: &Arc<Self>, path_b: &Path, mode: &str, alpha: f64) {
        if self.active_kind() == EngineKind::RustNative {
            self.push_event(EngineEvent::EdLog(format!(
                "[Pure-Rust Editor] Non-destructive runtime multi-LoRA stacking is supported natively (attach multiple --lora adapters). Switch Engine to NanoJSLLM for offline {} weight merge with {}.",
                mode,
                path_b.display()
            )));
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"edMerge\",\"pathB\":{},\"mode\":{},\"alpha\":{:.3}}}",
            json_quote(&path_b.to_string_lossy()),
            json_quote(mode),
            finite_f64(alpha, 0.5)
        );
        self.send_daemon_ensured(&cmd);
    }

    pub fn ed_lora(self: &Arc<Self>, data: &str, rank: usize, epochs: usize, lr: f64, dora: bool) {
        self.ed_lora_adv(data, rank, epochs, lr, dora, false, 1.0, true);
    }

    pub fn ed_lora_adv(
        self: &Arc<Self>,
        data: &str,
        rank: usize,
        epochs: usize,
        lr: f64,
        dora: bool,
        rslora: bool,
        lora_plus_ratio: f64,
        merge: bool,
    ) {
        if self.active_kind() == EngineKind::RustNative {
            if self
                .ed_training
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                self.push_event(EngineEvent::EdLog(
                    "[Pure-Rust QLoRA/DoRA] Training is already in progress.".to_string(),
                ));
                return;
            }
            let train_guard = AtomicBoolGuard(Arc::clone(&self.ed_training));
            let d_str = data.to_string();
            let me = Arc::clone(self);
            me.push_event(EngineEvent::EdLog(format!(
                "[Pure-Rust QLoRA/DoRA] Starting zero-Node training (rank={}, epochs={}, lr={:.5}, dora={}, rslora={})...",
                rank, epochs, lr, dora, rslora
            )));
            thread::spawn(move || {
                let _tg = train_guard;
                // Read model path under brief lock so Editor inspection/diagnostics stay responsive during training
                let model_path = {
                    let eg = me.ed.lock().unwrap_or_else(|e| e.into_inner());
                    eg.path.clone()
                };
                let Some(model_path) = model_path else {
                    me.push_event(EngineEvent::EdLog(
                        "[Train Error] Load a GGUF model in Editor first.".to_string(),
                    ));
                    return;
                };
                match native_local::run_editor_lora_training(
                    &model_path,
                    &d_str,
                    rank,
                    epochs,
                    lr,
                    dora,
                    rslora,
                    lora_plus_ratio,
                ) {
                    Ok((trained, msg)) => {
                        {
                            let mut eg = me.ed.lock().unwrap_or_else(|e| e.into_inner());
                            eg.last_lora = Some(trained);
                        }
                        me.push_event(EngineEvent::EdLog(msg));
                    }
                    Err(e) => me.push_event(EngineEvent::EdLog(format!("[Train Error] {}", e))),
                }
            });
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"edLora\",\"data\":{},\"rank\":{},\"epochs\":{},\"lr\":{:.5},\"dora\":{},\"rslora\":{},\"loraPlusRatio\":{:.2},\"merge\":{}}}",
            json_quote(data),
            rank,
            epochs,
            finite_f64(lr, 0.001),
            dora,
            rslora,
            finite_f64(lora_plus_ratio, 1.0),
            merge
        );
        self.send_daemon_ensured(&cmd);
    }

    pub fn ed_apply_lora(self: &Arc<Self>, adapter_path: &Path, strength: f64) {
        if self.active_kind() == EngineKind::RustNative {
            self.attach_runtime_lora(adapter_path, strength);
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"edApplyLoRA\",\"path\":{},\"strength\":{:.4}}}",
            json_quote(&adapter_path.to_string_lossy()),
            finite_f64(strength, 1.0)
        );
        self.send_daemon_ensured(&cmd);
    }

    pub fn ed_extract_lora(self: &Arc<Self>, base_path: &Path, rank: usize, out_path: &Path) {
        if self.active_kind() == EngineKind::RustNative {
            self.push_event(EngineEvent::EdLog(format!(
                "[Pure-Rust Editor] Use QLoRA/DoRA Train + Export to build rank={} adapters directly (offline SVD diff against {} -> {} requires NanoJSLLM mode).",
                rank,
                base_path.display(),
                out_path.display()
            )));
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"edExtractLoRA\",\"basePath\":{},\"rank\":{},\"outPath\":{}}}",
            json_quote(&base_path.to_string_lossy()),
            rank.max(1),
            json_quote(&out_path.to_string_lossy())
        );
        self.send_daemon_ensured(&cmd);
    }

    pub fn ed_imatrix(self: &Arc<Self>, text: &str) {
        if self.active_kind() == EngineKind::RustNative {
            let n_words = text.split_whitespace().count();
            self.push_event(EngineEvent::EdLog(format!(
                "[Pure-Rust Editor] Calibration text received ({} words). Switch Engine to NanoJSLLM for offline imatrix requantization.",
                n_words
            )));
            return;
        }
        let cmd = format!("{{\"cmd\":\"edImatrix\",\"text\":{}}}", json_quote(text));
        self.send_daemon_ensured(&cmd);
    }

    pub fn ed_abliterate(self: &Arc<Self>, pos_prompts: &str, neg_prompts: &str, strength: f64) {
        if self.active_kind() == EngineKind::RustNative {
            let _ = (pos_prompts, neg_prompts, strength);
            self.push_event(EngineEvent::EdLog(
                "[Pure-Rust Editor] Switch Engine to NanoJSLLM for offline orthogonal abliteration.".to_string(),
            ));
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"edAbliterate\",\"pos\":{},\"neg\":{},\"strength\":{:.3}}}",
            json_quote(pos_prompts),
            json_quote(neg_prompts),
            finite_f64(strength, 1.0)
        );
        self.send_daemon_ensured(&cmd);
    }

    pub fn ed_frankenmerge(self: &Arc<Self>, path_b: &Path) {
        if self.active_kind() == EngineKind::RustNative {
            self.push_event(EngineEvent::EdLog(format!(
                "[Pure-Rust Editor] Switch Engine to NanoJSLLM for layer-splicing frankenmerge with {}.",
                path_b.display()
            )));
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"edFrankenmerge\",\"pathB\":{}}}",
            json_quote(&path_b.to_string_lossy())
        );
        self.send_daemon_ensured(&cmd);
    }

    /// Attach a non-mutating runtime LoRA/DoRA adapter onto the active engine without blocking the UI thread.
    pub fn attach_runtime_lora(self: &Arc<Self>, adapter_path: &Path, strength: f64) {
        let sc = finite_f64(strength, 1.0) as f32;
        if self.active_kind() == EngineKind::RustNative {
            let ext = adapter_path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            if ext == "json" {
                self.push_event(EngineEvent::Error(
                    "Pure-Rust Native supports GGUF (.gguf) and PEFT Safetensors (.safetensors) LoRAs. Export to Safetensors/GGUF or switch Engine to NanoJSLLM for JSON LoRAs.".to_string(),
                ));
                return;
            }
            let p = adapter_path.to_path_buf();
            let me = Arc::clone(self);
            thread::spawn(move || {
                match crate::native_lora::LoraAdapter::load_from_file(&p) {
                    Ok(ad) => {
                        match me.native_state.try_lock() {
                            Ok(mut guard) => {
                                if let Some((ref m, ref mut sess)) = *guard {
                                    match m.validate_lora(&ad) {
                                        Ok(matched) => {
                                            let msg = format!(
                                                "Runtime LoRA attached (Rust Native): {} (r={}, alpha={:.1}, matched={}/{}, dora={}, scale={:.2})",
                                                ad.name, ad.rank, ad.alpha, matched, ad.modules.len(), ad.is_dora, sc
                                            );
                                            sess.attach_lora(Arc::new(ad), sc);
                                            me.push_event(EngineEvent::Info(msg));
                                        }
                                        Err(e) => {
                                            me.push_event(EngineEvent::Error(format!("Rust LoRA mismatch: {}", e)));
                                        }
                                    }
                                } else {
                                    me.push_event(EngineEvent::Error(
                                        "Load a Rust Native model in Chat first before attaching a runtime LoRA.".to_string(),
                                    ));
                                }
                            }
                            Err(_) => {
                                me.push_event(EngineEvent::Error(
                                    "Engine is busy generating; click Stop before attaching a runtime LoRA.".to_string(),
                                ));
                            }
                        }
                    }
                    Err(e) => {
                        me.push_event(EngineEvent::Error(format!("Rust LoRA load failed: {}", e)));
                    }
                }
            });
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"loraLoad\",\"path\":{},\"strength\":{:.4}}}",
            json_quote(&adapter_path.to_string_lossy()),
            finite_f64(strength, 1.0)
        );
        self.send_daemon_ensured(&cmd);
    }

    pub fn clear_runtime_lora(self: &Arc<Self>) {
        if self.active_kind() == EngineKind::RustNative {
            let me = Arc::clone(self);
            thread::spawn(move || {
                match me.native_state.try_lock() {
                    Ok(mut guard) => {
                        if let Some((_, ref mut sess)) = *guard {
                            sess.clear_loras();
                        }
                        me.push_event(EngineEvent::Info("Cleared all Rust Native runtime LoRA adapters.".to_string()));
                    }
                    Err(_) => {
                        me.push_event(EngineEvent::Error(
                            "Engine is busy generating; click Stop before clearing runtime LoRAs.".to_string(),
                        ));
                    }
                }
            });
            return;
        }
        if let Ok(mut guard) = self.native_state.try_lock() {
            if let Some((_, ref mut sess)) = *guard {
                sess.clear_loras();
            }
        }
        self.send_daemon_ensured("{\"cmd\":\"loraClear\"}");
    }

    pub fn ed_diagnose(self: &Arc<Self>) {
        if self.active_kind() == EngineKind::RustNative {
            let me = Arc::clone(self);
            thread::spawn(move || {
                let res = me.ed.lock().unwrap_or_else(|e| e.into_inner()).diagnose();
                match res {
                    Ok(rep) => me.push_event(EngineEvent::EdLog(rep)),
                    Err(e) => me.push_event(EngineEvent::EdLog(format!("[Diagnose Error] {}", e))),
                }
            });
            return;
        }
        self.send_daemon_ensured("{\"cmd\":\"edDiagnose\"}");
    }

    pub fn ed_export(self: &Arc<Self>, out_path: &Path, fmt: &str) {
        if self.active_kind() == EngineKind::RustNative {
            let out = out_path.to_path_buf();
            let f = fmt.to_string();
            let me = Arc::clone(self);
            thread::spawn(move || {
                let res = me
                    .ed
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .export_trained_lora(&out, &f);
                match res {
                    Ok(msg) => me.push_event(EngineEvent::EdLog(msg)),
                    Err(e) => me.push_event(EngineEvent::EdLog(format!("[Export] {}", e))),
                }
            });
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"edExport\",\"outPath\":{},\"fmt\":{}}}",
            json_quote(&out_path.to_string_lossy()),
            json_quote(fmt)
        );
        self.send_daemon_ensured(&cmd);
    }

    // ---- Multi-Model, Council & SSD-Backed Agent Team (100% Pure-Rust Zero-Node) ----
    pub fn multi_add_local(self: &Arc<Self>, path: &Path) {
        if self.active_kind() == EngineKind::RustNative {
            let res = self.mesh.lock().unwrap_or_else(|e| e.into_inner()).add_local(path);
            match res {
                Ok((count, text)) => {
                    self.push_event(EngineEvent::MultiSlots { count, text });
                    self.push_event(EngineEvent::MultiLog(format!(
                        "[Mesh Pure-Rust] Added local slot: {} (on-demand mmap + SSD scratchpad, 0 Node.js)",
                        path.file_name().and_then(|s| s.to_str()).unwrap_or("model")
                    )));
                }
                Err(e) => self.push_event(EngineEvent::MultiLog(format!("[Error] {}", e))),
            }
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"multiAddLocal\",\"path\":{}}}",
            json_quote(&path.to_string_lossy())
        );
        self.send_daemon_ensured(&cmd);
    }

    pub fn multi_add_external(
        self: &Arc<Self>,
        kind: &str,
        id: &str,
        model: &str,
        url: &str,
        api_key: &str,
    ) {
        if self.active_kind() == EngineKind::RustNative {
            let (count, text) = self
                .mesh
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .add_external(kind, id, model, url, api_key);
            self.push_event(EngineEvent::MultiSlots { count, text });
            self.push_event(EngineEvent::MultiLog(format!(
                "[Mesh Pure-Rust] Added external {} slot '{}' ({} @ {})",
                kind, id, model, url
            )));
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"multiAddExternal\",\"kind\":{},\"id\":{},\"model\":{},\"url\":{},\"apiKey\":{}}}",
            json_quote(kind),
            json_quote(id),
            json_quote(model),
            json_quote(url),
            json_quote(api_key)
        );
        self.send_daemon_ensured(&cmd);
    }

    pub fn multi_clear(self: &Arc<Self>) {
        if self.active_kind() == EngineKind::RustNative {
            let (count, text) = self.mesh.lock().unwrap_or_else(|e| e.into_inner()).clear();
            self.push_event(EngineEvent::MultiSlots { count, text });
            self.push_event(EngineEvent::MultiLog("[Mesh Pure-Rust] Cleared all slots.".to_string()));
            return;
        }
        self.send_daemon_ensured("{\"cmd\":\"multiClear\"}");
    }

    pub fn multi_run(
        self: &Arc<Self>,
        mode: &str,
        prompt: &str,
        max_tokens: usize,
        rounds: usize,
        layout: &str,
        rag_enabled: bool,
    ) {
        if self.active_kind() == EngineKind::RustNative {
            if self
                .multi_running
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                self.push_event(EngineEvent::MultiLog(
                    "[Mesh] A multi-model run is already active; click Stop first.".to_string(),
                ));
                return;
            }
            self.native_abort.store(false, Ordering::SeqCst);
            let abort_flag = Arc::clone(&self.native_abort);
            let run_guard = AtomicBoolGuard(Arc::clone(&self.multi_running));
            let mode_s = mode.to_lowercase();
            let prompt_s = prompt.to_string();
            let max_t = max_tokens.clamp(32, 1024);
            let n_rounds = rounds.clamp(1, 5);
            let layout_s = layout.to_string();
            let me = Arc::clone(self);
            thread::spawn(move || {
                let _rg = run_guard;
                let mut slots = me.mesh.lock().unwrap_or_else(|e| e.into_inner()).slots.clone();
                if slots.is_empty() {
                    if let Some(p) = me.active_model_path.lock().unwrap_or_else(|e| e.into_inner()).clone() {
                        slots.push(native_local::MeshSlot::Local {
                            id: p.file_stem().and_then(|s| s.to_str()).unwrap_or("active").to_string(),
                            path: p,
                        });
                    }
                }
                if slots.is_empty() {
                    me.push_event(EngineEvent::MultiLog(
                        "[Mesh] Add a local GGUF or external HTTP slot (or load a model in Chat) first.".to_string(),
                    ));
                    return;
                }
                let rag_ctx = if rag_enabled {
                    me.rag.lock().unwrap_or_else(|e| e.into_inner()).build_context(&prompt_s, 3)
                } else {
                    String::new()
                };
                let full_prompt = if rag_ctx.is_empty() {
                    prompt_s.clone()
                } else {
                    format!("{}\n{}", rag_ctx, prompt_s)
                };
                let run_tag = native_local::now_run_tag();
                me.push_event(EngineEvent::MultiLog(format!(
                    "[Pure-Rust Mesh (0 Node.js)] mode={} slots={} rounds={} layout={} ssd_run={}",
                    mode_s, slots.len(), n_rounds, layout_s, run_tag
                )));

                let mut out_all = String::new();
                if mode_s.contains("team") || mode_s.contains("agent") {
                    // Claude-style SSD-backed multi-role agent pipeline (Planner -> Implementer -> Reviewer)
                    let roles = [
                        ("Planner", "Break the task into clear concrete steps and edge cases."),
                        ("Implementer", "Produce the concrete solution following the plan carefully."),
                        ("Reviewer", "Audit the solution for bugs, edge cases, and improvements."),
                    ];
                    let mut scratch = full_prompt.clone();
                    for (idx, (role, sys)) in roles.iter().enumerate() {
                        if abort_flag.load(Ordering::SeqCst) {
                            out_all.push_str("=== [Aborted] ===\n");
                            break;
                        }
                        let slot = &slots[idx % slots.len()];
                        me.push_event(EngineEvent::MultiLog(format!(
                            "[Agent Team {}/{}] {} ({}) running...",
                            idx + 1, roles.len(), role, slot.id()
                        )));
                        match native_local::run_mesh_slot(slot, sys, &scratch, max_t, &abort_flag) {
                            Ok(ans) => {
                                let key = format!("team_{}_{}.txt", run_tag, role.to_lowercase());
                                let persisted = {
                                    let mg = me.mesh.lock().unwrap_or_else(|e| e.into_inner());
                                    mg.persist_scratch(&key, &ans);
                                    mg.load_scratch(&key).unwrap_or_else(|| ans.clone())
                                };
                                out_all.push_str(&format!("=== {} ({}) [SSD:{}] ===\n{}\n\n", role, slot.id(), key, persisted.trim()));
                                scratch = format!("Original Task:\n{}\n\nPrevious {} Output:\n{}\n", prompt_s, role, persisted.trim());
                            }
                            Err(e) => {
                                out_all.push_str(&format!("=== {} ERROR ===\n{}\n\n", role, e));
                            }
                        }
                    }
                } else if mode_s.contains("council") || mode_s.contains("debate") {
                    let mut prev_round = String::new();
                    'council: for r in 1..=n_rounds {
                        let mut round_buf = String::new();
                        for slot in &slots {
                            if abort_flag.load(Ordering::SeqCst) {
                                out_all.push_str("[Aborted]\n");
                                break 'council;
                            }
                            me.push_event(EngineEvent::MultiLog(format!(
                                "[Council R{}/{}] {} thinking...",
                                r, n_rounds, slot.id()
                            )));
                            let p = if prev_round.is_empty() {
                                full_prompt.clone()
                            } else {
                                format!("Task: {}\n\nPeer responses from previous round:\n{}\nRefine and critique concisely.", full_prompt, prev_round)
                            };
                            match native_local::run_mesh_slot(slot, "You are a council member. Be rigorous and concise.", &p, max_t, &abort_flag) {
                                Ok(ans) => {
                                    let seg = format!("[R{} | {}]\n{}\n\n", r, slot.id(), ans.trim());
                                    round_buf.push_str(&seg);
                                    out_all.push_str(&seg);
                                }
                                Err(e) => out_all.push_str(&format!("[R{} | {} ERROR] {}\n", r, slot.id(), e)),
                            }
                        }
                        let key = format!("council_{}_r{}.txt", run_tag, r);
                        me.mesh.lock().unwrap_or_else(|e| e.into_inner()).persist_scratch(&key, &round_buf);
                        prev_round = round_buf;
                    }
                } else {
                    // Parallel / compare / chain across all slots
                    let mut prev = full_prompt.clone();
                    for (idx, slot) in slots.iter().enumerate() {
                        if abort_flag.load(Ordering::SeqCst) {
                            out_all.push_str("=== [Aborted] ===\n");
                            break;
                        }
                        me.push_event(EngineEvent::MultiLog(format!(
                            "[Mesh {}/{}] Running {}...",
                            idx + 1, slots.len(), slot.id()
                        )));
                        let cur_p = if mode_s.contains("chain") { prev.clone() } else { full_prompt.clone() };
                        match native_local::run_mesh_slot(slot, "", &cur_p, max_t, &abort_flag) {
                            Ok(ans) => {
                                out_all.push_str(&format!("=== {} ===\n{}\n\n", slot.id(), ans.trim()));
                                if mode_s.contains("chain") {
                                    prev = format!("Refine this output for '{}':\n{}", prompt_s, ans.trim());
                                }
                            }
                            Err(e) => out_all.push_str(&format!("=== {} ERROR ===\n{}\n\n", slot.id(), e)),
                        }
                    }
                }
                let done_msg = if abort_flag.load(Ordering::SeqCst) {
                    "[Pure-Rust Mesh] Run aborted (0 Node.js).".to_string()
                } else {
                    "[Pure-Rust Mesh] Run complete (0 Node.js).".to_string()
                };
                me.push_event(EngineEvent::MultiOut(out_all));
                me.push_event(EngineEvent::MultiLog(done_msg));
            });
            return;
        }
        let cmd = format!(
            "{{\"cmd\":\"multiRun\",\"mode\":{},\"prompt\":{},\"maxTokens\":{},\"rounds\":{},\"layout\":{},\"ragEnabled\":{}}}",
            json_quote(mode),
            json_quote(prompt),
            max_tokens,
            rounds,
            json_quote(layout),
            rag_enabled
        );
        self.send_daemon_ensured(&cmd);
    }
}

impl Drop for UnifiedEngine {
    fn drop(&mut self) {
        self.stop_daemon();
    }
}

pub fn json_quote(s: &str) -> String {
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

fn index_event_keys(json: &str) -> std::collections::HashMap<&str, &str> {
    let mut map = std::collections::HashMap::new();
    let b = json.as_bytes();
    let mut i = 0usize;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    while i < b.len() {
        let ch = b[i];
        if in_str {
            if esc {
                esc = false;
            } else if ch == b'\\' {
                esc = true;
            } else if ch == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if ch == b'{' || ch == b'[' {
            depth += 1;
            i += 1;
            continue;
        }
        if ch == b'}' || ch == b']' {
            depth -= 1;
            i += 1;
            continue;
        }
        if depth == 1 && ch == b'"' {
            let ks = i + 1;
            let mut ke = ks;
            let mut kesc = false;
            while ke < b.len() {
                let c = b[ke];
                if kesc {
                    kesc = false;
                } else if c == b'\\' {
                    kesc = true;
                } else if c == b'"' {
                    break;
                }
                ke += 1;
            }
            if ke < b.len() {
                let mut j = ke + 1;
                while j < b.len() && b[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < b.len() && b[j] == b':' {
                    j += 1;
                    while j < b.len() && b[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if let Ok(k) = std::str::from_utf8(&b[ks..ke]) {
                        map.entry(k).or_insert(&json[j..]);
                    }
                    i = j;
                    continue;
                }
                i = ke + 1;
                continue;
            }
        }
        if ch == b'"' {
            in_str = true;
        }
        i += 1;
    }
    map
}

fn parse_str_slice(rest: &str) -> Option<String> {
    if !rest.starts_with('"') {
        return None;
    }
    let bytes = rest.as_bytes();
    let mut out = String::new();
    let mut i = 1usize;
    while i < bytes.len() {
        let c = bytes[i];
        if c == b'"' {
            return Some(out);
        }
        if c == b'\\' {
            i += 1;
            if i >= bytes.len() {
                break;
            }
            match bytes[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'u' if i + 4 < bytes.len() => {
                    if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 5]) {
                        if let Ok(code) = u16::from_str_radix(hex, 16) {
                            i += 4;
                            if (0xD800..=0xDBFF).contains(&code)
                                && i + 6 < bytes.len()
                                && &bytes[i + 1..i + 3] == b"\\u"
                            {
                                if let Ok(hex2) = std::str::from_utf8(&bytes[i + 3..i + 7]) {
                                    if let Ok(low) = u16::from_str_radix(hex2, 16) {
                                        if (0xDC00..=0xDFFF).contains(&low) {
                                            let cp = 0x10000
                                                + (((code as u32 - 0xD800) << 10)
                                                    | (low as u32 - 0xDC00));
                                            if let Some(ch) = char::from_u32(cp) {
                                                out.push(ch);
                                            }
                                            i += 7;
                                            continue;
                                        }
                                    }
                                }
                            }
                            if let Some(ch) = char::from_u32(code as u32) {
                                out.push(ch);
                            }
                        }
                    }
                }
                other => out.push(other as char),
            }
            i += 1;
            continue;
        }
        if !rest.is_char_boundary(i) {
            i += 1;
            continue;
        }
        let s = &rest[i..];
        let mut chars = s.chars();
        if let Some(ch) = chars.next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    Some(out)
}

fn parse_num_slice(rest: &str) -> Option<f64> {
    let mut end = 0usize;
    for (i, ch) in rest.char_indices() {
        if ch.is_ascii_digit() || matches!(ch, '-' | '+' | '.' | 'e' | 'E') {
            end = i + ch.len_utf8();
        } else {
            break;
        }
    }
    rest[..end].parse::<f64>().ok()
}

fn parse_bool_slice(rest: &str) -> Option<bool> {
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn parse_daemon_event(line: &str) -> Option<EngineEvent> {
    // Single-pass top-level JSON indexer (eliminates 3-12x full-line scans on multi-MB edState/wsFile events!)
    let kv = index_event_keys(line);
    let get_str = |k: &str| kv.get(k).and_then(|s| parse_str_slice(s));
    let get_num = |k: &str| kv.get(k).and_then(|s| parse_num_slice(s));
    let get_bool = |k: &str| kv.get(k).and_then(|s| parse_bool_slice(s));
    let ev = get_str("ev")?;
    match ev.as_str() {
        "ready" => {
            let ver = get_str("version").unwrap_or_else(|| "unknown".to_string());
            let cpus = get_num("cpus").unwrap_or(0.0) as usize;
            let kernels = get_num("kernels").unwrap_or(0.0) as usize;
            Some(EngineEvent::Ready {
                version: ver,
                detail: format!("{} CPU threads | {} WASM SIMD kernels | Zero-Chrome", cpus, kernels),
            })
        }
        "progress" => {
            let pct = get_num("pct").unwrap_or(0.0) as u32;
            let message = get_str("message").unwrap_or_default();
            Some(EngineEvent::Progress { pct, message })
        }
        "loaded" => {
            let name = get_str("name").unwrap_or_default();
            let kind = get_str("kind").unwrap_or_default();
            let layers = get_num("layers").unwrap_or(0.0) as usize;
            let dim = get_num("dim").unwrap_or(0.0) as usize;
            let vocab = get_num("vocab").unwrap_or(0.0) as usize;
            let ctx = get_num("ctx").unwrap_or(0.0) as usize;
            let ms = get_num("ms").unwrap_or(0.0);
            let routing = get_str("routing").unwrap_or_else(|| "exact".to_string());
            let kv_q = get_str("kvQuant").unwrap_or_else(|| "f32".to_string());
            let ssd = get_str("ssdBackend").unwrap_or_else(|| "node-fs".to_string());
            let hp = get_num("hotPackExperts").unwrap_or(0.0) as usize;
            Some(EngineEvent::Loaded {
                name,
                kind,
                layers,
                dim,
                vocab,
                ctx,
                ms,
                detail: format!("routing={} | KV={} | SSD={} | hotPack={}", routing, kv_q, ssd, hp),
            })
        }
        "delta" => Some(EngineEvent::Delta(get_str("text").unwrap_or_default())),
        "telemetry" => Some(EngineEvent::Telemetry {
            phase: get_str("phase").unwrap_or_else(|| "decode".to_string()),
            pct: get_num("pct").unwrap_or(0.0) as u32,
            tokens: get_num("tokens").unwrap_or(0.0) as usize,
            ttft_ms: get_num("ttftMs").unwrap_or(0.0),
            tok_per_sec: get_num("tokPerSec").unwrap_or(0.0),
            ctx_used: get_num("ctxUsed").unwrap_or(0.0) as usize,
            ctx_max: get_num("ctxMax").unwrap_or(0.0) as usize,
            rss_mb: get_num("rssMB").unwrap_or(0.0),
            ssd_hit_pct: get_num("ssdHitPct").unwrap_or(0.0),
            ssd_read_mb: get_num("ssdReadMB").unwrap_or(0.0),
        }),
        "done" => Some(EngineEvent::Done {
            tokens: get_num("tokens").unwrap_or(0.0) as usize,
            ttft_ms: get_num("ttftMs").unwrap_or(0.0),
            total_ms: get_num("totalMs").unwrap_or(0.0),
            tok_per_sec: get_num("tokPerSec").unwrap_or(0.0),
            aborted: get_bool("aborted").unwrap_or(false),
            ctx_used: get_num("ctxUsed").unwrap_or(0.0) as usize,
            ctx_max: get_num("ctxMax").unwrap_or(0.0) as usize,
            rss_mb: get_num("rssMB").unwrap_or(0.0),
            ssd_hit_pct: get_num("ssdHitPct").unwrap_or(0.0),
            ssd_read_mb: get_num("ssdReadMB").unwrap_or(0.0),
        }),
        "hotpack" => Some(EngineEvent::HotPack {
            count: get_num("count").unwrap_or(0.0) as usize,
            bytes: get_num("bytes").unwrap_or(0.0) as u64,
            backend: get_str("backend").unwrap_or_else(|| "node-fs".to_string()),
        }),
        "rag" => Some(EngineEvent::RagStatus {
            docs: get_num("docs").unwrap_or(0.0) as usize,
            chunks: get_num("chunks").unwrap_or(0.0) as usize,
            message: get_str("message").unwrap_or_default(),
        }),
        "compacted" => Some(EngineEvent::Compacted {
            saved_tokens: get_num("savedTokens").unwrap_or(0.0) as usize,
            compacted_count: get_num("compactedCount").unwrap_or(0.0) as usize,
            messages: crate::openai_api::parse_messages_array(line),
        }),
        "footprint" => Some(EngineEvent::Footprint {
            name: get_str("name").unwrap_or_default(),
            report: get_str("report").unwrap_or_default(),
        }),
        "wsList" => Some(EngineEvent::WsList {
            dir: get_str("dir").unwrap_or_default(),
            count: get_num("count").unwrap_or(0.0) as usize,
            files: get_str("files").unwrap_or_default(),
        }),
        "wsFile" => Some(EngineEvent::WsFile {
            path: get_str("path").unwrap_or_default(),
            content: get_str("content").unwrap_or_default(),
        }),
        "wsLog" => Some(EngineEvent::WsLog(get_str("text").unwrap_or_default())),
        "edState" => Some(EngineEvent::EdState {
            path: get_str("path").unwrap_or_default(),
            count: get_num("count").unwrap_or(0.0) as usize,
            can_undo: get_bool("canUndo").unwrap_or(false),
            can_redo: get_bool("canRedo").unwrap_or(false),
            tensors: get_str("tensors").unwrap_or_default(),
            summary: get_str("summary").unwrap_or_default(),
        }),
        "edLog" => Some(EngineEvent::EdLog(get_str("text").unwrap_or_default())),
        "multiSlots" => Some(EngineEvent::MultiSlots {
            count: get_num("count").unwrap_or(0.0) as usize,
            text: get_str("text").unwrap_or_default(),
        }),
        "multiLog" => Some(EngineEvent::MultiLog(get_str("text").unwrap_or_default())),
        "multiOut" => Some(EngineEvent::MultiOut(get_str("text").unwrap_or_default())),
        "info" => Some(EngineEvent::Info(get_str("message").unwrap_or_default())),
        "error" | "fatal" => Some(EngineEvent::Error(
            get_str("message").unwrap_or_else(|| "Unknown daemon error".to_string()),
        )),
        "aborted" => Some(EngineEvent::Info("Generation aborted.".to_string())),
        "reset" => Some(EngineEvent::Info("Session KV cache reset.".to_string())),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_parser_handles_japanese_and_escapes() {
        let line = r#"{"ev":"delta","text":"東京です。\n\"OK\" \u3042"}"#;
        let ev = parse_daemon_event(line).unwrap();
        match ev {
            EngineEvent::Delta(t) => assert_eq!(t, "東京です。\n\"OK\" あ"),
            _ => panic!("expected Delta"),
        }
        // Malformed \u followed by CJK must not panic on UTF-8 char boundary
        let bad_u = r#"{"ev":"delta","text":"\u日本ok"}"#;
        let _ = parse_daemon_event(bad_u);
        // Nested object key must not shadow top-level key
        let nested = r#"{"nested":{"ev":"fake"},"ev":"info","message":"real"}"#;
        match parse_daemon_event(nested).unwrap() {
            EngineEvent::Info(m) => assert_eq!(m, "real"),
            other => panic!("expected Info, got {:?}", other),
        }
        let tel = r#"{"ev":"telemetry","phase":"decode","pct":0,"tokens":12,"ttftMs":420.5,"tokPerSec":4.82,"ctxUsed":148,"ctxMax":8192,"rssMB":3120.4,"ssdHitPct":92.1,"ssdReadMB":18.5}"#;
        match parse_daemon_event(tel).unwrap() {
            EngineEvent::Telemetry { phase, tokens, tok_per_sec, ctx_used, ctx_max, .. } => {
                assert_eq!(phase, "decode");
                assert_eq!(tokens, 12);
                assert!((tok_per_sec - 4.82).abs() < 1e-6);
                assert_eq!(ctx_used, 148);
                assert_eq!(ctx_max, 8192);
            }
            other => panic!("expected Telemetry, got {:?}", other),
        }
    }
}
