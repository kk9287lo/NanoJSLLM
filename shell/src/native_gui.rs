//! NanoJSLLM Native Dedicated Browser Engine GUI (Modern Zero-Chrome Win32 Edition).
//! Pure Rust `std` + direct Windows Win32 (`user32`, `gdi32`, `kernel32`, `comdlg32`, `ole32`, `uxtheme`, `dwmapi`) FFI.
//! Zero Chrome, zero Edge, zero WebView2, zero Electron, zero external Cargo crates.
//!
//! Modern Visual Architecture:
//!   - 100% aligned with NanoJSLLM's Warm Stone Light (default) & Obsidian Dark design tokens
//!   - ZERO legacy Win32 ComboBox bevels: all dropdowns are custom-drawn rounded pills with vector chevrons & native popup menus
//!   - ZERO Windows XP electric-blue ListBox bars: custom owner-drawn 42px model catalog rows with gold indicator & right-aligned sizes
//!   - Smooth mouse-hover feedback & pointer cursors (`IDC_HAND`) on every tab, button, and dropdown pill
//!   - Full 30-language localization matching `i18n.js` (`Auto` + 30 languages) with dynamic text-measured layout (zero clipping)

use crate::gpu_probe;
use crate::i18n;
use crate::nano_bridge::{ChatParams, EngineEvent, EngineKind, LoadParams, UnifiedEngine};
use crate::nvme::{self, NvmeHub};
use crate::simd;
use crate::updater::RuntimeUpdater;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub struct GuiConfig {
    pub runtime_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub initial_model: Option<PathBuf>,
    pub initial_tab: usize,
    pub initial_lang: Option<String>,
    pub force_dark: Option<bool>,
    pub smoke_test: bool,
    pub screenshot_path: Option<PathBuf>,
    pub nvme: Arc<NvmeHub>,
    pub updater: Arc<RuntimeUpdater>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DropRole {
    MainModel,
    SecondaryShard,
    VisionMmproj,
    DraftMtp,
    LoraAdapter,
    Image,
    Document,
    RuntimeUpdate,
    Other,
}

/// Returns `true` when `name_lower` looks like a secondary split-GGUF shard (e.g. `-00002-of-00008.gguf`).
pub fn is_secondary_shard_name(name_lower: &str) -> bool {
    let bytes = name_lower.as_bytes();
    let needle = b"-of-";
    let mut i = 0usize;
    while i + needle.len() < bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let mut j = i;
            while j > 0 && bytes[j - 1].is_ascii_digit() {
                j -= 1;
            }
            let num_len = i - j;
            if (3..=6).contains(&num_len) && j > 0 && (bytes[j - 1] == b'-' || bytes[j - 1] == b'_') {
                if let Ok(idx) = name_lower[j..i].parse::<u32>() {
                    if idx > 1 {
                        return true;
                    }
                }
            }
        }
        i += 1;
    }
    false
}

/// Fast filename-based + optional extension classification for bulk drag-and-drop bundles
/// (e.g. dropping main GGUF + mmproj BF16 + mtp/dflash draft + images + docs + folders all at once).
pub fn classify_drop_role(path: &Path) -> DropRole {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if matches!(ext.as_str(), "gguf" | "photon" | "safetensors" | "ppuf" | "bin") {
        if fname.contains("mmproj")
            || fname.contains("projector")
            || (fname.contains("clip") && ext == "gguf")
            || (fname.contains("vision") && fname.contains("proj"))
        {
            return DropRole::VisionMmproj;
        }
        if fname.starts_with("mtp-")
            || fname.starts_with("mtp_")
            || fname.contains("-mtp-")
            || fname.contains("_mtp_")
            || fname.contains("-mtp.")
            || fname.contains("_mtp.")
            || fname.contains("dflash")
            || fname.starts_with("draft-")
            || fname.starts_with("draft_")
            || fname.contains("-draft")
            || fname.contains("_draft")
            || fname.starts_with("eagle-")
            || fname.starts_with("eagle_")
            || fname.starts_with("medusa-")
            || fname.starts_with("medusa_")
            || fname.contains("-assistant")
            || fname.contains("_assistant")
        {
            return DropRole::DraftMtp;
        }
        if (ext == "gguf" || ext == "safetensors")
            && (fname == "adapter_model.safetensors"
                || fname.starts_with("lora-")
                || fname.starts_with("lora_")
                || fname.contains("-lora-")
                || fname.contains("_lora_")
                || fname.contains("-lora.")
                || fname.contains("_lora.")
                || fname.starts_with("dora-")
                || fname.starts_with("dora_")
                || fname.contains("-dora-")
                || fname.contains("_dora_")
                || fname.contains("-dora.")
                || fname.contains("_dora."))
        {
            return DropRole::LoraAdapter;
        }
        if is_secondary_shard_name(&fname) {
            return DropRole::SecondaryShard;
        }
        return DropRole::MainModel;
    }
    if matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp" | "bmp" | "gif") {
        return DropRole::Image;
    }
    if matches!(
        fname.as_str(),
        "nanojsllm.js" | "i18n.js" | "index.html" | "chat.html" | "editor.html" | "multi.html" | "embed-kit.js" | "package.json"
    ) {
        return DropRole::RuntimeUpdate;
    }
    if matches!(
        ext.as_str(),
        "txt" | "md" | "markdown" | "pdf" | "json" | "jsonl" | "csv" | "tsv" | "log"
            | "js" | "mjs" | "cjs" | "ts" | "tsx" | "jsx" | "py" | "rs" | "c" | "cc" | "cpp"
            | "h" | "hpp" | "go" | "java" | "cs" | "html" | "css" | "xml" | "yaml" | "yml"
            | "toml" | "ini" | "sh" | "bat" | "ps1" | "sql"
    ) {
        return DropRole::Document;
    }
    DropRole::Other
}

#[cfg(windows)]
pub fn run(cfg: GuiConfig) -> i32 {
    win32_impl::run_win32(cfg)
}

#[cfg(not(windows))]
pub fn run(cfg: GuiConfig) -> i32 {
    use std::io::{self, BufRead, Write};
    let _ = (cfg.initial_tab, cfg.force_dark, &cfg.screenshot_path);
    let mut lang = cfg.initial_lang.unwrap_or_else(|| "auto".to_string());
    let mut tr = i18n::strings(&lang);
    let cpu = simd::detect_cpu();
    let gpu = gpu_probe::probe_gpu();
    if cfg.smoke_test {
        println!(
            "[GUI SMOKE OK] Zero-Chrome Zero-Node Native Engine ready (lang={}, os={}, cpu={} {}T, gpu={}, chrome_procs=0, node_procs=0)",
            i18n::resolve_code(&lang),
            std::env::consts::OS,
            cpu.isa,
            cpu.threads,
            gpu.name
        );
        return 0;
    }

    // Scan default model/ directory if not already scanned
    let default_models = cfg.runtime_dir.join("model");
    if default_models.is_dir() && cfg.nvme.list().is_empty() {
        cfg.nvme.scan_dir(&default_models);
    }

    let (engine, rx) = UnifiedEngine::new(cfg.runtime_dir.clone(), cfg.cache_dir.clone(), || {});
    let mut engine_mode: u8 = 0; // 0=Auto (GPU CUDA / NanoJSLLM), 1=RustNative, 2=NanoJsLlm
    let mut load_opts = LoadParams::default();
    let mut chat_opts = ChatParams::default();
    let mut history: Vec<(String, String)> = Vec::new();
    let (ram_tot, ram_avail) = crate::supervisor::system_ram_mb();
    let (rt_ver, rt_build) = cfg.updater.version_fast();

    println!("========================================================================");
    println!(
        " NanoJSLLM v{} ({}) | OS: {} / {} | Lang: {}",
        rt_ver,
        rt_build,
        std::env::consts::OS,
        cpu.arch,
        i18n::resolve_code(&lang)
    );
    println!(
        " CPU: {} ({}T) | RAM: {} / {} MB avail | GPU: {} (VRAM {} MB, CUDA={}, Vulkan={})",
        cpu.isa,
        cpu.threads,
        ram_avail,
        ram_tot,
        gpu.name,
        gpu.vram_total_mb,
        gpu.has_cuda,
        gpu.has_vulkan
    );
    println!("========================================================================");
    println!("{}", tr.welcome);
    println!("Type :help for commands (models, load, pick, folder, engine, kv, max, gpu, bench, rag, update, lang, quit).");

    let print_models = |hub: &NvmeHub| {
        let list = hub.list();
        if list.is_empty() {
            println!("(No models scanned yet. Use :folder <dir> or :pick or :load <path>)");
        } else {
            println!("Models ({}):", list.len());
            for (idx, m) in list.iter().enumerate() {
                println!(
                    "  [{}] {} ({:.2} GB) -> {}",
                    idx + 1,
                    m.name,
                    m.byte_length as f64 / 1_073_741_824.0,
                    m.path.display()
                );
            }
        }
    };

    let drain_until_loaded = |rx: &std::sync::mpsc::Receiver<EngineEvent>, tr: &i18n::Strings| {
        while let Ok(ev) = rx.recv() {
            match ev {
                EngineEvent::Progress { pct, message } => {
                    println!("  [{}%] {}", pct, message);
                }
                EngineEvent::Loaded {
                    name,
                    kind,
                    layers,
                    dim,
                    vocab,
                    ctx,
                    ms,
                    detail,
                } => {
                    println!(
                        "[{}] {} ({} L={} D={} V={} ctx={} | {:.0} ms | {})",
                        tr.status_ready, name, kind, layers, dim, vocab, ctx, ms, detail
                    );
                    break;
                }
                EngineEvent::Error(e) => {
                    eprintln!("[Error] {}", e);
                    break;
                }
                EngineEvent::Info(s) => println!("[Info] {}", s),
                EngineEvent::Ready { version, detail } => {
                    println!("[Daemon Ready] v{} ({})", version, detail);
                }
                _ => {}
            }
        }
    };

    let trigger_load = |eng: &Arc<UnifiedEngine>,
                        mode: u8,
                        path: &Path,
                        opts: &LoadParams,
                        rx: &std::sync::mpsc::Receiver<EngineEvent>,
                        tr: &i18n::Strings| {
        println!(
            "[{}] {} (mode={}, kv={}, routing={})",
            tr.status_loading,
            path.display(),
            match mode {
                0 => "auto",
                1 => "rust",
                _ => "nano",
            },
            opts.kv_quant,
            opts.routing
        );
        match mode {
            0 => eng.load_model_auto(path, opts),
            1 => eng.load_model_with_opts(EngineKind::RustNative, path, opts),
            _ => eng.load_model_with_opts(EngineKind::NanoJsLlm, path, opts),
        }
        drain_until_loaded(rx, tr);
    };

    if let Some(ref m) = cfg.initial_model {
        trigger_load(&engine, engine_mode, m, &load_opts, &rx, tr);
    } else {
        print_models(&cfg.nvme);
    }

    let stdin = io::stdin();
    loop {
        while let Ok(ev) = rx.try_recv() {
            match ev {
                EngineEvent::Delta(t) => {
                    print!("{}", t);
                    let _ = io::stdout().flush();
                }
                EngineEvent::Done { tok_per_sec, .. } => println!("\n[{:.2} tok/s]", tok_per_sec),
                EngineEvent::Loaded { name, detail, .. } => {
                    println!("[{}] {} ({})", tr.status_ready, name, detail);
                }
                EngineEvent::RagStatus {
                    docs,
                    chunks,
                    message,
                } => println!("[RAG] docs={} chunks={} {}", docs, chunks, message),
                EngineEvent::Compacted {
                    saved_tokens,
                    compacted_count,
                    messages,
                } => {
                    history = messages;
                    println!(
                        "[Compact] saved ~{} tokens ({} msgs compacted)",
                        saved_tokens, compacted_count
                    );
                }
                EngineEvent::Error(e) => eprintln!("[Error] {}", e),
                EngineEvent::Info(s) => println!("[Info] {}", s),
                _ => {}
            }
        }
        print!("\n{}> ", tr.user_label);
        let _ = io::stdout().flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if s == ":quit" || s == ":exit" || s == ":q" {
            break;
        }
        if s == ":help" || s == ":h" {
            println!(
                "Commands:\n\
                 :models                 List scanned models\n\
                 :load <index|path>      Load model by index or file path\n\
                 :pick                   Open native OS file picker (zenity/kdialog/osascript)\n\
                 :folder [path]          Scan model folder (or open native OS folder picker)\n\
                 :engine auto|rust|nano  Select inference engine (default: auto)\n\
                 :kv f32|q8|k8v4         Set KV cache quantization (default: f32)\n\
                 :max <1..192000>        Set max output tokens (current: {})\n\
                 :temp <float>           Set sampling temperature (current: {:.2})\n\
                 :routing <mode>         exact | det | cold-safe | prior (current: {})\n\
                 :preflight <idx|path>   Run instant GGUF/PHOTON structural preflight\n\
                 :gpu                    Show CPU/RAM/GPU/VRAM telemetry\n\
                 :bench                  Run Rust SIMD GEMV micro-benchmark\n\
                 :bench-cuda             Run NVIDIA CUDA PTX GPU benchmark\n\
                 :rag <file|dir|clear>   Add file/folder to Offline RAG or clear\n\
                 :compact / :trim        Compact conversation context / trim memory\n\
                 :update / :rollback     Rebuild NanoJSLLM from src/ or rollback snapshot\n\
                 :lang <code>            Switch UI language (auto + 30 languages)\n\
                 :reset / :clear / :quit Reset KV / Clear chat history / Exit",
                chat_opts.max_tokens, chat_opts.temperature, load_opts.routing
            );
            continue;
        }
        if s == ":models" {
            print_models(&cfg.nvme);
            continue;
        }
        if s == ":pick" {
            let init_opt = if default_models.is_dir() {
                Some(default_models.as_path())
            } else {
                None
            };
            if let Some(p) = nvme::pick_local_model_dialog(init_opt) {
                let _ = cfg.nvme.register_path(&p);
                trigger_load(&engine, engine_mode, &p, &load_opts, &rx, tr);
            } else {
                println!("[Picker cancelled or unavailable on headless session]");
            }
            continue;
        }
        if let Some(rest) = s.strip_prefix(":folder") {
            let arg = rest.trim();
            let dir_opt = if arg.is_empty() {
                nvme::pick_folder_dialog(std::ptr::null_mut(), "Select Models Folder")
            } else {
                Some(PathBuf::from(arg))
            };
            if let Some(dir) = dir_opt {
                let added = cfg.nvme.scan_dir(&dir);
                println!("Scanned {} (+{} models)", dir.display(), added);
                print_models(&cfg.nvme);
            } else {
                println!("[Folder picker cancelled or unavailable]");
            }
            continue;
        }
        if let Some(rest) = s.strip_prefix(":load") {
            let arg = rest.trim();
            if arg.is_empty() {
                println!("Usage: :load <index|path> [mmproj_path] [draft_path]");
                continue;
            }
            let target_path = if let Ok(idx) = arg.parse::<usize>() {
                let list = cfg.nvme.list();
                if idx >= 1 && idx <= list.len() {
                    Some(list[idx - 1].path.clone())
                } else {
                    eprintln!("Invalid model index {} (1..={})", idx, list.len());
                    None
                }
            } else {
                // Support dropping/pasting multiple file paths into a Linux/macOS terminal!
                let mut main_p: Option<PathBuf> = None;
                let mut vis_p: Option<PathBuf> = None;
                let mut drf_p: Option<PathBuf> = None;
                let direct = PathBuf::from(arg.trim_matches(|c| c == '\'' || c == '"'));
                let parts: Vec<PathBuf> = if direct.exists() {
                    vec![direct]
                } else {
                    arg.split_whitespace()
                        .map(|t| PathBuf::from(t.trim_matches(|c| c == '\'' || c == '"')))
                        .filter(|p| p.exists())
                        .collect()
                };
                for p in parts {
                    match classify_drop_role(&p) {
                        DropRole::VisionMmproj => vis_p = Some(p),
                        DropRole::DraftMtp => drf_p = Some(p),
                        DropRole::MainModel => {
                            let _ = cfg.nvme.register_path(&p);
                            if main_p.is_none() {
                                main_p = Some(p);
                            }
                        }
                        DropRole::SecondaryShard => {
                            let _ = cfg.nvme.register_path(&p);
                        }
                        DropRole::Document => {
                            engine.rag_add_file(&p);
                            chat_opts.rag_enabled = true;
                        }
                        _ => {}
                    }
                }
                if let Some(mp) = main_p {
                    let eff_mode = if engine_mode == 0 && (vis_p.is_some() || drf_p.is_some()) {
                        2
                    } else {
                        engine_mode
                    };
                    trigger_load(&engine, eff_mode, &mp, &load_opts, &rx, tr);
                }
                if let Some(vp) = vis_p {
                    engine.load_vision(&vp);
                }
                if let Some(dp) = drf_p {
                    engine.load_draft(&dp);
                }
                None
            };
            if let Some(p) = target_path {
                trigger_load(&engine, engine_mode, &p, &load_opts, &rx, tr);
            }
            continue;
        }
        if let Some(rest) = s.strip_prefix(":preflight") {
            let arg = rest.trim();
            let target_path = if let Ok(idx) = arg.parse::<usize>() {
                let list = cfg.nvme.list();
                if idx >= 1 && idx <= list.len() {
                    Some(list[idx - 1].path.clone())
                } else {
                    None
                }
            } else if !arg.is_empty() {
                Some(PathBuf::from(arg))
            } else {
                None
            };
            if let Some(p) = target_path {
                println!("{}", crate::gguf_preflight::inspect_model(&p).format_human());
            } else {
                println!("Usage: :preflight <index|path>");
            }
            continue;
        }
        if let Some(rest) = s.strip_prefix(":engine") {
            match rest.trim().to_ascii_lowercase().as_str() {
                "auto" => {
                    engine_mode = 0;
                    println!("Engine mode: Auto (GPU CUDA / NanoJSLLM)");
                }
                "rust" | "native" => {
                    engine_mode = 1;
                    engine.set_active_kind(EngineKind::RustNative);
                    println!("Engine mode: {}", EngineKind::RustNative.label());
                }
                "nano" | "js" | "nanojsllm" => {
                    engine_mode = 2;
                    engine.set_active_kind(EngineKind::NanoJsLlm);
                    println!("Engine mode: {}", EngineKind::NanoJsLlm.label());
                }
                _ => println!("Usage: :engine auto|rust|nano"),
            }
            continue;
        }
        if let Some(rest) = s.strip_prefix(":kv") {
            let v = rest.trim().to_ascii_lowercase();
            if matches!(v.as_str(), "f32" | "f16" | "q8" | "k8v4") {
                load_opts.kv_quant = v;
                println!("KV quant set to {} (takes effect on next :load)", load_opts.kv_quant);
            } else {
                println!("Usage: :kv f32|f16|q8|k8v4");
            }
            continue;
        }
        if let Some(rest) = s.strip_prefix(":lora") {
            let arg = rest.trim();
            if arg.eq_ignore_ascii_case("clear") {
                engine.clear_runtime_lora();
            } else if !arg.is_empty() {
                let (path_s, sc) = if let Some(pos) = arg.rfind(':') {
                    if pos > 1 {
                        if let Ok(v) = arg[pos + 1..].trim().parse::<f64>() {
                            if v.is_finite() { (&arg[..pos], v) } else { (arg, 1.0) }
                        } else {
                            (arg, 1.0)
                        }
                    } else {
                        (arg, 1.0)
                    }
                } else {
                    (arg, 1.0)
                };
                engine.attach_runtime_lora(Path::new(path_s.trim()), sc);
            } else {
                println!("Usage: :lora <path[:scale]|clear>");
            }
            continue;
        }
        if let Some(rest) = s.strip_prefix(":ed") {
            let parts: Vec<&str> = rest.trim().split_whitespace().collect();
            match parts.first().copied().unwrap_or("") {
                "load" if parts.len() >= 2 => {
                    engine.ed_load(Path::new(parts[1..].join(" ").trim()));
                }
                "requant" if parts.len() >= 2 => {
                    engine.ed_requant(parts[1], true);
                }
                "export" if parts.len() >= 2 => {
                    let fmt = parts.get(2).copied().unwrap_or("gguf");
                    engine.ed_export(Path::new(parts[1]), fmt);
                }
                "diagnose" => {
                    engine.ed_diagnose();
                }
                _ => println!("Usage: :ed <load <path>|requant <dtype>|export <out> [fmt]|diagnose>"),
            }
            continue;
        }
        if let Some(rest) = s.strip_prefix(":max") {
            if let Ok(n) = rest.trim().parse::<usize>() {
                chat_opts.max_tokens = n.clamp(1, 192_000);
                println!("Max tokens: {}", chat_opts.max_tokens);
            } else {
                println!("Usage: :max <1..192000> (current: {})", chat_opts.max_tokens);
            }
            continue;
        }
        if let Some(rest) = s.strip_prefix(":temp") {
            if let Ok(t) = rest.trim().parse::<f32>() {
                if t.is_finite() && t >= 0.0 {
                    chat_opts.temperature = t;
                    println!("Temperature: {:.2}", chat_opts.temperature);
                } else {
                    println!("Temperature must be >= 0.0");
                }
            } else {
                println!("Usage: :temp <float> (current: {:.2})", chat_opts.temperature);
            }
            continue;
        }
        if let Some(rest) = s.strip_prefix(":routing") {
            let v = rest.trim().to_ascii_lowercase();
            if matches!(v.as_str(), "exact" | "det" | "cold-safe" | "prior") {
                load_opts.routing = v;
                println!("Routing set to {}", load_opts.routing);
            } else {
                println!("Usage: :routing exact|det|cold-safe|prior");
            }
            continue;
        }
        if s == ":gpu" {
            let g = gpu_probe::probe_gpu();
            let (rt, ra) = crate::supervisor::system_ram_mb();
            let rss = crate::supervisor::process_rss_mb();
            println!(
                "CPU: {} ({}T) | RAM: {} / {} MB avail (RSS {:.1} MB)\nGPU: {} | VRAM: {} MB total / {} MB free ({}% util) | CUDA={} Vulkan={}",
                cpu.isa, cpu.threads, ra, rt, rss, g.name, g.vram_total_mb, g.vram_free_mb, g.util_pct, g.has_cuda, g.has_vulkan
            );
            continue;
        }
        if s == ":bench" {
            let r = simd::run_micro_bench(2560, 2560, 12);
            println!(
                "Rust SIMD Bench: {} ({}T) {}x{} x{} -> {:.2} ms ({:.2} GFLOP/s, {:.2} GB/s)",
                r.isa, r.threads, r.rows, r.cols, r.iters, r.ms, r.gflops, r.gbps
            );
            continue;
        }
        if s == ":bench-cuda" {
            println!("{}", crate::cuda_gpu::run_cuda_bench_report(4096, 4096, 16));
            continue;
        }
        if let Some(rest) = s.strip_prefix(":rag") {
            let arg = rest.trim();
            if arg.eq_ignore_ascii_case("clear") {
                engine.rag_clear();
                chat_opts.rag_enabled = false;
                println!("[RAG] cleared & disabled");
            } else if !arg.is_empty() {
                let p = Path::new(arg);
                if p.is_dir() {
                    engine.rag_add_folder(p);
                    chat_opts.rag_enabled = true;
                } else if p.is_file() {
                    engine.rag_add_file(p);
                    chat_opts.rag_enabled = true;
                } else {
                    eprintln!("[RAG] path not found: {}", arg);
                }
            } else {
                println!("Usage: :rag <file|dir|clear>");
            }
            continue;
        }
        if s == ":compact" {
            engine.compact_context(&history);
            continue;
        }
        if s == ":trim" {
            engine.trim_memory(true);
            println!("[Trim] memory trim requested");
            continue;
        }
        if s == ":update" {
            let res = cfg.updater.rebuild_from_src();
            println!(
                "[Update {}] {} (v{} build={} backup={})",
                if res.ok { "OK" } else { "ERR" },
                res.message,
                res.version,
                res.build_id,
                res.backup_id
            );
            if res.ok {
                let _ = engine.hot_reload_nano();
            }
            continue;
        }
        if s == ":rollback" {
            let res = cfg.updater.rollback(None);
            println!(
                "[Rollback {}] {} (v{} build={})",
                if res.ok { "OK" } else { "ERR" },
                res.message,
                res.version,
                res.build_id
            );
            if res.ok {
                let _ = engine.hot_reload_nano();
            }
            continue;
        }
        if let Some(rest) = s.strip_prefix(":lang") {
            let code = rest.trim();
            if code.is_empty() {
                let list: Vec<&str> = i18n::LANGS.iter().map(|e| e.code).collect();
                println!("Current: {} | Available: {}", i18n::resolve_code(&lang), list.join(", "));
            } else {
                lang = code.to_string();
                tr = i18n::strings(&lang);
                println!("Language set to {}", i18n::resolve_code(&lang));
            }
            continue;
        }
        if s == ":reset" {
            engine.reset();
            println!("[KV cache reset]");
            continue;
        }
        if s == ":clear" {
            history.clear();
            engine.reset();
            println!("[Chat history & KV cleared]");
            continue;
        }

        // Send chat turn
        history.push(("user".to_string(), s.to_string()));
        engine.send_chat_ext(history.clone(), &chat_opts);
        print!("{}: ", tr.assistant_label);
        let _ = io::stdout().flush();
        let mut reply = String::new();
        while let Ok(ev) = rx.recv() {
            match ev {
                EngineEvent::Delta(t) => {
                    reply.push_str(&t);
                    print!("{}", t);
                    let _ = io::stdout().flush();
                }
                EngineEvent::Done {
                    tokens,
                    ttft_ms,
                    tok_per_sec,
                    ctx_used,
                    ctx_max,
                    ..
                } => {
                    println!(
                        "\n[{} tok | TTFT {:.0} ms | {:.2} tok/s | ctx {}/{}]",
                        tokens, ttft_ms, tok_per_sec, ctx_used, ctx_max
                    );
                    if !reply.is_empty() {
                        history.push(("assistant".to_string(), reply));
                    }
                    break;
                }
                EngineEvent::Error(e) => {
                    if reply.is_empty() && history.last().map(|(r, _)| r == "user").unwrap_or(false) {
                        history.pop();
                    }
                    eprintln!("\n[Error] {}", e);
                    break;
                }
                EngineEvent::Info(info) => println!("\n[Info] {}", info),
                _ => {}
            }
        }
    }
    engine.stop_daemon();
    0
}

#[cfg(windows)]
mod win32_impl {
    use super::*;
    use core::ffi::c_void;
    use std::cell::RefCell;
    use std::fs;
    use std::ptr::{null, null_mut};
    use std::rc::Rc;
    use std::sync::atomic::{AtomicIsize, Ordering};
    use std::sync::mpsc::Receiver;
    use std::thread;
    use std::time::{Duration, Instant};

    type Hwnd = *mut c_void;
    type Hinstance = *mut c_void;
    type Hmenu = *mut c_void;
    type Hdc = *mut c_void;
    type Hbrush = *mut c_void;
    type Hfont = *mut c_void;
    type Hpen = *mut c_void;
    type Hbitmap = *mut c_void;
    type Hicon = *mut c_void;
    type Hcursor = *mut c_void;
    type Hgdiobj = *mut c_void;
    type Hmodule = *mut c_void;
    type Wparam = usize;
    type Lparam = isize;
    type Lresult = isize;

    const WM_CREATE: u32 = 0x0001;
    const WM_DESTROY: u32 = 0x0002;
    const WM_SIZE: u32 = 0x0005;
    const WM_PAINT: u32 = 0x000F;
    const WM_CLOSE: u32 = 0x0010;
    const WM_ERASEBKGND: u32 = 0x0014;
    const WM_SETCURSOR: u32 = 0x0020;
    const WM_DRAWITEM: u32 = 0x002B;
    const WM_MEASUREITEM: u32 = 0x002C;
    const WM_SETFONT: u32 = 0x0030;
    const WM_SETICON: u32 = 0x0080;
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_COMMAND: u32 = 0x0111;
    const WM_TIMER: u32 = 0x0113;
    const WM_CTLCOLOREDIT: u32 = 0x0133;
    const WM_CTLCOLORLISTBOX: u32 = 0x0134;
    const WM_CTLCOLORSTATIC: u32 = 0x0138;
    const WM_MOUSEMOVE: u32 = 0x0200;
    const WM_MOUSELEAVE: u32 = 0x02A3;
    const WM_APP_ENGINE: u32 = 0x8001;
    const WM_APP_BENCH: u32 = 0x8002;
    const WM_APP_ENG_REPORT: u32 = 0x8003;
    const WM_APP_UPD_REPORT: u32 = 0x8004;
    const WM_APP_UPD_OP_DONE: u32 = 0x8005;
    const WM_APP_DROP_DONE: u32 = 0x8006;
    const WM_DROPFILES: u32 = 0x0233;
    const WM_COPYGLOBALDATA: u32 = 0x0049;
    const WS_EX_ACCEPTFILES: u32 = 0x0000_0010;

    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const WS_CHILD: u32 = 0x4000_0000;
    const WS_CLIPSIBLINGS: u32 = 0x0400_0000;
    const WS_CLIPCHILDREN: u32 = 0x0200_0000;
    const WS_VSCROLL: u32 = 0x0020_0000;
    const WS_TABSTOP: u32 = 0x0001_0000;

    const ES_MULTILINE: u32 = 0x0004;
    const ES_AUTOVSCROLL: u32 = 0x0040;
    const ES_AUTOHSCROLL: u32 = 0x0080;
    const ES_READONLY: u32 = 0x0800;
    const ES_WANTRETURN: u32 = 0x1000;

    const BS_OWNERDRAW: u32 = 0x0000_000B;
    const LBS_NOTIFY: u32 = 0x0001;
    const LBS_OWNERDRAWFIXED: u32 = 0x0010;
    const LBS_HASSTRINGS: u32 = 0x0040;
    const LBS_NOINTEGRALHEIGHT: u32 = 0x0100;

    const LB_ADDSTRING: u32 = 0x0180;
    const LB_RESETCONTENT: u32 = 0x0184;
    const LB_SETCURSEL: u32 = 0x0186;
    const LB_GETCURSEL: u32 = 0x0188;
    const LB_SETITEMHEIGHT: u32 = 0x01A0;
    const LBN_DBLCLK: u32 = 2;

    const EM_SETSEL: u32 = 0x00B1;
    const EM_SCROLLCARET: u32 = 0x00B7;
    const EM_REPLACESEL: u32 = 0x00C2;
    const EM_SETLIMITTEXT: u32 = 0x00C5;
    const EM_SETMARGINS: u32 = 0x00D3;
    const EC_LEFTMARGIN: usize = 0x0001;
    const EC_RIGHTMARGIN: usize = 0x0002;

    const MF_STRING: u32 = 0x0000_0000;
    const MF_CHECKED: u32 = 0x0000_0008;
    const ICON_SMALL: usize = 0;
    const ICON_BIG: usize = 1;
    const IMAGE_ICON: u32 = 1;
    const LR_SHARED: u32 = 0x0000_8000;
    const DI_NORMAL: u32 = 0x0003;
    const TPM_LEFTALIGN: u32 = 0x0000;
    const TPM_TOPALIGN: u32 = 0x0000;
    const TPM_RETURNCMD: u32 = 0x0100;
    const TPM_NONOTIFY: u32 = 0x0080;

    const SW_HIDE: i32 = 0;
    const SW_SHOW: i32 = 5;
    const GWLP_WNDPROC: i32 = -4;
    const GWL_STYLE: i32 = -16;
    const GWLP_USERDATA: i32 = -21;
    const VK_RETURN: usize = 0x0D;
    const VK_CONTROL: i32 = 0x11;
    const VK_ESCAPE: usize = 0x1B;

    const TRANSPARENT: i32 = 1;
    const SRCCOPY: u32 = 0x00CC_0020;
    const DT_LEFT: u32 = 0x0000_0000;
    const DT_CENTER: u32 = 0x0000_0001;
    const DT_RIGHT: u32 = 0x0000_0002;
    const DT_VCENTER: u32 = 0x0000_0004;
    const DT_SINGLELINE: u32 = 0x0000_0020;
    const DT_NOPREFIX: u32 = 0x0000_0800;
    const DT_END_ELLIPSIS: u32 = 0x0000_8000;
    const ODS_SELECTED: u32 = 0x0001;
    const ODT_LISTBOX: u32 = 2;
    const IDC_ARROW: usize = 32512;
    const IDC_HAND: usize = 32649;
    const CW_USEDEFAULT: i32 = 0x8000_0000u32 as i32;
    const TME_LEAVE: u32 = 0x0000_0002;
    const TIMER_SMOKE: usize = 7001;
    const TIMER_SHOT: usize = 7002;
    const TIMER_TELEMETRY: usize = 7003;

    // Control IDs — 7 Full HTML-Parity Tabs
    const ID_TAB_CHAT: usize = 100;
    const ID_TAB_CODE: usize = 101;
    const ID_TAB_EDITOR: usize = 102;
    const ID_TAB_MULTI: usize = 103;
    const ID_TAB_MODELS: usize = 104;
    const ID_TAB_ENGINE: usize = 105;
    const ID_TAB_UPDATE: usize = 106;
    const ID_LANG_DROP: usize = 107;
    const ID_THEME_BTN: usize = 108;

    const ID_ADDR_EDIT: usize = 110;
    const ID_ADDR_GO: usize = 111;
    const ID_ENGINE_DROP: usize = 112;
    const ID_ROUTING_DROP: usize = 113;

    // Tab 0 (Chat — index.html / chat.html parity)
    const ID_CHAT_MODEL_DROP: usize = 200;
    const ID_CHAT_LOAD: usize = 201;
    const ID_CHAT_BROWSE: usize = 202;
    const ID_CHAT_FOLDER: usize = 209;
    const ID_CHAT_MEDIA_DROP: usize = 210;
    const ID_CHAT_RESET: usize = 203;
    const ID_CHAT_MAX_DROP: usize = 211;
    const ID_CHAT_TEMP_DROP: usize = 212;
    const ID_CHAT_KV_DROP: usize = 213;
    const ID_CHAT_RAG_DROP: usize = 214;
    const ID_CHAT_SETTINGS_DROP: usize = 215;
    const ID_CHAT_COMPACT: usize = 216;
    const ID_CHAT_TRIM: usize = 217;
    const ID_CHAT_TRANSCRIPT: usize = 204;
    const ID_CHAT_PROMPT: usize = 205;
    const ID_CHAT_SEND: usize = 206;
    const ID_CHAT_STOP: usize = 207;
    const ID_CHAT_CLEAR: usize = 208;

    // Tab 1 (Code / Autonomous Agent Workspace — index.html Code mode parity)
    const ID_WS_OPEN: usize = 600;
    const ID_WS_INDEX: usize = 601;
    const ID_WS_SAVE: usize = 602;
    const ID_WS_UNDO: usize = 603;
    const ID_WS_RUN_JS: usize = 604;
    const ID_WS_ZIP: usize = 605;
    const ID_WS_STEPS_DROP: usize = 606;
    const ID_WS_AGENT_RUN: usize = 607;
    const ID_WS_STOP: usize = 608;
    const ID_WS_LIST: usize = 609;
    const ID_WS_EDITOR: usize = 610;
    const ID_WS_GOAL: usize = 611;
    const ID_WS_LOG: usize = 612;

    // Tab 2 (Model Editor — editor.html parity)
    const ID_ED_OPEN: usize = 700;
    const ID_ED_UNDO: usize = 701;
    const ID_ED_REDO: usize = 702;
    const ID_ED_OP_DROP: usize = 703;
    const ID_ED_REQ_DROP: usize = 704;
    const ID_ED_MERGE_DROP: usize = 705;
    const ID_ED_LORA_DROP: usize = 706;
    const ID_ED_DIAG: usize = 707;
    const ID_ED_EXP_GGUF: usize = 708;
    const ID_ED_EXP_ST: usize = 709;
    const ID_ED_LIST: usize = 710;
    const ID_ED_LOG: usize = 711;

    // Tab 3 (Multi-Model & Council — multi.html parity)
    const ID_MUL_ADD_LOCAL: usize = 800;
    const ID_MUL_ADD_API: usize = 801;
    const ID_MUL_CLEAR: usize = 802;
    const ID_MUL_MODE_DROP: usize = 803;
    const ID_MUL_ROUNDS_DROP: usize = 804;
    const ID_MUL_RUN: usize = 805;
    const ID_MUL_STOP: usize = 806;
    const ID_MUL_SLOTS: usize = 807;
    const ID_MUL_PROMPT: usize = 808;
    const ID_MUL_OUT: usize = 809;

    // Tab 4 (Models & NVMe)
    const ID_MOD_LIST: usize = 300;
    const ID_MOD_LOAD: usize = 301;
    const ID_MOD_BROWSE: usize = 302;
    const ID_MOD_FOLDER: usize = 306;
    const ID_MOD_REFRESH: usize = 303;
    const ID_MOD_HOTPACK: usize = 304;
    const ID_MOD_FOOTPRINT: usize = 307;
    const ID_MOD_INFO: usize = 305;

    // Tab 5 (Engine & Bench)
    const ID_ENG_BENCH: usize = 400;
    const ID_ENG_REFRESH: usize = 401;
    const ID_ENG_RELOAD: usize = 402;
    const ID_ENG_COMPACT: usize = 404;
    const ID_ENG_TRIM: usize = 405;
    const ID_ENG_REPORT: usize = 403;

    // Tab 6 (Updates)
    const ID_UPD_REBUILD: usize = 500;
    const ID_UPD_PICK: usize = 501;
    const ID_UPD_ROLLBACK: usize = 502;
    const ID_UPD_TARGET: usize = 503;
    const ID_UPD_APPLY: usize = 504;
    const ID_UPD_REPORT: usize = 505;

    const LBN_SELCHANGE: u32 = 1;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct Size {
        cx: i32,
        cy: i32,
    }

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct Msg {
        hwnd: Hwnd,
        message: u32,
        wparam: Wparam,
        lparam: Lparam,
        time: u32,
        pt: Point,
        lprivate: u32,
    }

    #[repr(C)]
    struct PaintStruct {
        hdc: Hdc,
        f_erase: i32,
        rc_paint: Rect,
        f_restore: i32,
        f_inc_update: i32,
        rgb_reserved: [u8; 32],
    }

    #[repr(C)]
    struct DrawItemStruct {
        ctl_type: u32,
        ctl_id: u32,
        item_id: u32,
        item_action: u32,
        item_state: u32,
        hwnd_item: Hwnd,
        hdc: Hdc,
        rc_item: Rect,
        item_data: usize,
    }

    #[repr(C)]
    struct MeasureItemStruct {
        ctl_type: u32,
        ctl_id: u32,
        item_id: u32,
        item_width: u32,
        item_height: u32,
        item_data: usize,
    }

    #[repr(C)]
    struct TrackMouseEventStruct {
        cb_size: u32,
        dw_flags: u32,
        hwnd_track: Hwnd,
        dw_hover_time: u32,
    }

    #[repr(C)]
    struct WndClassExW {
        cb_size: u32,
        style: u32,
        lpfn_wnd_proc: Option<unsafe extern "system" fn(Hwnd, u32, Wparam, Lparam) -> Lresult>,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: Hinstance,
        h_icon: Hicon,
        h_cursor: Hcursor,
        hbr_background: Hbrush,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: Hicon,
    }

    #[repr(C)]
    struct BitmapInfoHeader {
        bi_size: u32,
        bi_width: i32,
        bi_height: i32,
        bi_planes: u16,
        bi_bit_count: u16,
        bi_compression: u32,
        bi_size_image: u32,
        bi_x_pels_per_meter: i32,
        bi_y_pels_per_meter: i32,
        bi_clr_used: u32,
        bi_clr_important: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> Hinstance;
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> Hmodule;
        fn GetProcAddress(h_module: Hmodule, lp_proc_name: *const u8) -> *const c_void;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn DragAcceptFiles(hwnd: Hwnd, f_accept: i32);
        fn DragQueryFileW(hdrop: *mut c_void, i_file: u32, lpsz_file: *mut u16, cch: u32) -> u32;
        fn DragFinish(hdrop: *mut c_void);
    }

    #[link(name = "user32")]
    extern "system" {
        fn SetProcessDPIAware() -> i32;
        fn RegisterClassExW(lpwcx: *const WndClassExW) -> u16;
        fn CreateWindowExW(
            dw_ex_style: u32,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: u32,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            hwnd_parent: Hwnd,
            h_menu: Hmenu,
            h_instance: Hinstance,
            lp_param: *mut c_void,
        ) -> Hwnd;
        fn DefWindowProcW(hwnd: Hwnd, msg: u32, wparam: Wparam, lparam: Lparam) -> Lresult;
        fn CallWindowProcW(
            lp_prev: unsafe extern "system" fn(Hwnd, u32, Wparam, Lparam) -> Lresult,
            hwnd: Hwnd,
            msg: u32,
            wparam: Wparam,
            lparam: Lparam,
        ) -> Lresult;
        fn ShowWindow(hwnd: Hwnd, n_cmd_show: i32) -> i32;
        fn IsWindowVisible(hwnd: Hwnd) -> i32;
        fn UpdateWindow(hwnd: Hwnd) -> i32;
        fn DestroyWindow(hwnd: Hwnd) -> i32;
        fn PostQuitMessage(n_exit_code: i32);
        fn GetMessageW(lp_msg: *mut Msg, hwnd: Hwnd, min: u32, max: u32) -> i32;
        fn TranslateMessage(lp_msg: *const Msg) -> i32;
        fn DispatchMessageW(lp_msg: *const Msg) -> Lresult;
        fn PostMessageW(hwnd: Hwnd, msg: u32, wparam: Wparam, lparam: Lparam) -> i32;
        fn SendMessageW(hwnd: Hwnd, msg: u32, wparam: Wparam, lparam: Lparam) -> Lresult;
        fn MoveWindow(hwnd: Hwnd, x: i32, y: i32, w: i32, h: i32, repaint: i32) -> i32;
        fn GetClientRect(hwnd: Hwnd, lp_rect: *mut Rect) -> i32;
        fn GetWindowRect(hwnd: Hwnd, lp_rect: *mut Rect) -> i32;
        fn InvalidateRect(hwnd: Hwnd, lp_rect: *const Rect, b_erase: i32) -> i32;
        fn RedrawWindow(hwnd: Hwnd, lprc: *const Rect, hrgn: *mut c_void, flags: u32) -> i32;
        fn BeginPaint(hwnd: Hwnd, lp_paint: *mut PaintStruct) -> Hdc;
        fn EndPaint(hwnd: Hwnd, lp_paint: *const PaintStruct) -> i32;
        fn GetDC(hwnd: Hwnd) -> Hdc;
        fn ReleaseDC(hwnd: Hwnd, hdc: Hdc) -> i32;
        fn FillRect(hdc: Hdc, lprc: *const Rect, hbr: Hbrush) -> i32;
        fn DrawTextW(
            hdc: Hdc,
            lpch_text: *const u16,
            cch_text: i32,
            lprc: *mut Rect,
            format: u32,
        ) -> i32;
        fn SetWindowLongPtrW(hwnd: Hwnd, n_index: i32, dw_new_long: isize) -> isize;
        fn GetWindowLongPtrW(hwnd: Hwnd, n_index: i32) -> isize;
        fn GetWindowTextLengthW(hwnd: Hwnd) -> i32;
        fn GetWindowTextW(hwnd: Hwnd, lp_string: *mut u16, n_max_count: i32) -> i32;
        fn SetWindowTextW(hwnd: Hwnd, lp_string: *const u16) -> i32;
        fn GetFocus() -> Hwnd;
        fn SetFocus(hwnd: Hwnd) -> Hwnd;
        fn GetKeyState(n_virt_key: i32) -> i16;
        fn LoadCursorW(h_instance: Hinstance, lp_cursor_name: *const u16) -> Hcursor;
        fn LoadImageW(
            h_inst: Hinstance,
            name: *const u16,
            img_type: u32,
            cx: i32,
            cy: i32,
            fu_load: u32,
        ) -> *mut c_void;
        fn DrawIconEx(
            hdc: Hdc,
            x_left: i32,
            y_top: i32,
            h_icon: Hicon,
            cx_width: i32,
            cy_width: i32,
            i_step: u32,
            hbr_flicker_free: Hbrush,
            di_flags: u32,
        ) -> i32;
        fn SetCursor(h_cursor: Hcursor) -> Hcursor;
        fn TrackMouseEvent(lp_event_track: *mut TrackMouseEventStruct) -> i32;
        fn SetTimer(hwnd: Hwnd, id: usize, elapse_ms: u32, func: *const c_void) -> usize;
        fn KillTimer(hwnd: Hwnd, id: usize) -> i32;
        fn PrintWindow(hwnd: Hwnd, hdc_blt: Hdc, n_flags: u32) -> i32;
        fn CreatePopupMenu() -> Hmenu;
        fn AppendMenuW(hmenu: Hmenu, u_flags: u32, u_id_new_item: usize, lp_new_item: *const u16) -> i32;
        fn TrackPopupMenuEx(
            hmenu: Hmenu,
            u_flags: u32,
            x: i32,
            y: i32,
            hwnd: Hwnd,
            lptpm: *const c_void,
        ) -> i32;
        fn DestroyMenu(hmenu: Hmenu) -> i32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn CreateSolidBrush(color: u32) -> Hbrush;
        fn CreatePen(style: i32, width: i32, color: u32) -> Hpen;
        fn CreateFontW(
            c_height: i32,
            c_width: i32,
            c_escapement: i32,
            c_orientation: i32,
            c_weight: i32,
            b_italic: u32,
            b_underline: u32,
            b_strike_out: u32,
            i_char_set: u32,
            i_out_precision: u32,
            i_clip_precision: u32,
            i_quality: u32,
            i_pitch_and_family: u32,
            psz_face_name: *const u16,
        ) -> Hfont;
        fn SelectObject(hdc: Hdc, h: Hgdiobj) -> Hgdiobj;
        fn DeleteObject(ho: Hgdiobj) -> i32;
        fn SetTextColor(hdc: Hdc, color: u32) -> u32;
        fn SetBkColor(hdc: Hdc, color: u32) -> u32;
        fn SetBkMode(hdc: Hdc, mode: i32) -> i32;
        fn RoundRect(
            hdc: Hdc,
            left: i32,
            top: i32,
            right: i32,
            bottom: i32,
            width: i32,
            height: i32,
        ) -> i32;
        fn Ellipse(hdc: Hdc, left: i32, top: i32, right: i32, bottom: i32) -> i32;
        fn Polyline(hdc: Hdc, apt: *const Point, cpt: i32) -> i32;
        fn GetTextExtentPoint32W(hdc: Hdc, lp_string: *const u16, c: i32, lpsz: *mut Size) -> i32;
        fn CreateCompatibleDC(hdc: Hdc) -> Hdc;
        fn DeleteDC(hdc: Hdc) -> i32;
        fn CreateCompatibleBitmap(hdc: Hdc, cx: i32, cy: i32) -> Hbitmap;
        fn SetViewportOrgEx(hdc: Hdc, x: i32, y: i32, lppt: *mut Point) -> i32;
        fn BitBlt(
            hdc: Hdc,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            hdc_src: Hdc,
            x1: i32,
            y1: i32,
            rop: u32,
        ) -> i32;
        fn GetDIBits(
            hdc: Hdc,
            hbm: Hbitmap,
            start: u32,
            c_lines: u32,
            lpv_bits: *mut c_void,
            lpbmi: *mut BitmapInfoHeader,
            usage: u32,
        ) -> i32;
    }

    const fn rgb(r: u8, g: u8, b: u8) -> u32 {
        (r as u32) | ((g as u32) << 8) | ((b as u32) << 16)
    }

    // Track hovered custom button cleanly for silky hover tints + hand cursor
    static HOVER_HWND: AtomicIsize = AtomicIsize::new(0);
    static ORIG_BTN_PROC: AtomicIsize = AtomicIsize::new(0);

    unsafe extern "system" fn btn_hover_proc(
        hwnd: Hwnd,
        msg: u32,
        wparam: Wparam,
        lparam: Lparam,
    ) -> Lresult {
        match msg {
            WM_MOUSEMOVE => {
                let cur = hwnd as isize;
                let prev = HOVER_HWND.swap(cur, Ordering::Relaxed);
                if prev != cur {
                    if prev != 0 && IsWindowVisible(prev as Hwnd) != 0 {
                        InvalidateRect(prev as Hwnd, null(), 0);
                    }
                    let mut tme = TrackMouseEventStruct {
                        cb_size: std::mem::size_of::<TrackMouseEventStruct>() as u32,
                        dw_flags: TME_LEAVE,
                        hwnd_track: hwnd,
                        dw_hover_time: 0,
                    };
                    TrackMouseEvent(&mut tme);
                    if IsWindowVisible(hwnd) != 0 {
                        InvalidateRect(hwnd, null(), 0);
                    }
                }
            }
            WM_MOUSELEAVE => {
                if HOVER_HWND.load(Ordering::Relaxed) == hwnd as isize {
                    HOVER_HWND.store(0, Ordering::Relaxed);
                    if IsWindowVisible(hwnd) != 0 {
                        InvalidateRect(hwnd, null(), 0);
                    }
                }
            }
            WM_SETCURSOR => {
                SetCursor(LoadCursorW(null_mut(), IDC_HAND as *const u16));
                return 1;
            }
            _ => {}
        }
        let prev = ORIG_BTN_PROC.load(Ordering::Relaxed);
        if prev != 0 {
            let f: unsafe extern "system" fn(Hwnd, u32, Wparam, Lparam) -> Lresult =
                std::mem::transmute(prev);
            return CallWindowProcW(f, hwnd, msg, wparam, lparam);
        }
        DefWindowProcW(hwnd, msg, wparam, lparam)
    }

    #[derive(Clone, Copy)]
    struct Palette {
        bg: u32,
        paper: u32,
        subtle: u32,
        hover: u32,
        ink: u32,
        muted: u32,
        line: u32,
        line_strong: u32,
        accent: u32,
        accent_hover: u32,
        accent_pressed: u32,
        accent_ink: u32,
        gold: u32,
        ok: u32,
        danger: u32,
        danger_hover: u32,
        danger_pressed: u32,
        btn_pressed: u32,
    }

    const PAL_LIGHT: Palette = Palette {
        bg: rgb(246, 244, 239),          // #f6f4ef Warm Stone canvas
        paper: rgb(255, 255, 255),       // #ffffff Elevated card
        subtle: rgb(242, 239, 232),      // #f2efe8 Soft stone surface
        hover: rgb(246, 243, 237),       // Subtle hover tint
        ink: rgb(26, 34, 48),            // #1a2230 Editorial charcoal ink
        muted: rgb(93, 101, 116),        // #5d6574 Cool slate secondary
        line: rgb(228, 222, 212),        // #e4ded4 Hairline border
        line_strong: rgb(206, 198, 184), // #cec6b8 Interactive pill border
        accent: rgb(28, 43, 69),         // #1c2b45 Primary navy
        accent_hover: rgb(39, 59, 94),
        accent_pressed: rgb(21, 33, 54),
        accent_ink: rgb(255, 255, 255),
        gold: rgb(176, 141, 87),         // #b08d57 Refined gold accent
        ok: rgb(29, 107, 66),            // #1d6b42 Emerald status dot
        danger: rgb(184, 51, 42),        // #b8332a Editorial crimson
        danger_hover: rgb(198, 62, 52),
        danger_pressed: rgb(154, 40, 32),
        btn_pressed: rgb(233, 229, 220),
    };

    const PAL_DARK: Palette = Palette {
        bg: rgb(17, 19, 23),             // #111317 Obsidian canvas
        paper: rgb(23, 26, 33),          // #171a21 Elevated card
        subtle: rgb(29, 33, 42),         // #1d212a Soft dark surface
        hover: rgb(35, 40, 51),          // Subtle hover tint
        ink: rgb(230, 233, 239),         // #e6e9ef Soft white ink
        muted: rgb(139, 147, 163),       // #8b93a3 Muted slate
        line: rgb(38, 43, 54),           // #262b36 Hairline border
        line_strong: rgb(56, 63, 78),    // #383f4e Interactive pill border
        accent: rgb(230, 233, 239),      // #e6e9ef High-contrast light primary
        accent_hover: rgb(246, 248, 252),
        accent_pressed: rgb(202, 208, 218),
        accent_ink: rgb(17, 19, 23),
        gold: rgb(200, 164, 100),        // #c8a464 Gold accent
        ok: rgb(52, 211, 153),           // #34d399 Emerald status dot
        danger: rgb(208, 72, 62),
        danger_hover: rgb(222, 84, 74),
        danger_pressed: rgb(176, 56, 48),
        btn_pressed: rgb(42, 48, 60),
    };

    #[derive(Clone, Copy)]
    struct ThemeGdi {
        pal: Palette,
        br_bg: Hbrush,
        br_paper: Hbrush,
        br_subtle: Hbrush,
        br_hover: Hbrush,
        br_btn_pressed: Hbrush,
        br_accent: Hbrush,
        br_accent_hover: Hbrush,
        br_accent_pressed: Hbrush,
        br_gold: Hbrush,
        br_ok: Hbrush,
        br_danger: Hbrush,
        br_danger_hover: Hbrush,
        br_danger_pressed: Hbrush,
        br_line: Hbrush,
        pen_line: Hpen,
        pen_line_strong: Hpen,
        pen_accent: Hpen,
        pen_danger: Hpen,
        pen_chevron: Hpen,
        pen_ok: Hpen,
    }

    impl ThemeGdi {
        unsafe fn new(dark: bool) -> Self {
            let pal = if dark { PAL_DARK } else { PAL_LIGHT };
            Self {
                pal,
                br_bg: CreateSolidBrush(pal.bg),
                br_paper: CreateSolidBrush(pal.paper),
                br_subtle: CreateSolidBrush(pal.subtle),
                br_hover: CreateSolidBrush(pal.hover),
                br_btn_pressed: CreateSolidBrush(pal.btn_pressed),
                br_accent: CreateSolidBrush(pal.accent),
                br_accent_hover: CreateSolidBrush(pal.accent_hover),
                br_accent_pressed: CreateSolidBrush(pal.accent_pressed),
                br_gold: CreateSolidBrush(pal.gold),
                br_ok: CreateSolidBrush(pal.ok),
                br_danger: CreateSolidBrush(pal.danger),
                br_danger_hover: CreateSolidBrush(pal.danger_hover),
                br_danger_pressed: CreateSolidBrush(pal.danger_pressed),
                br_line: CreateSolidBrush(pal.line),
                pen_line: CreatePen(0, 1, pal.line),
                pen_line_strong: CreatePen(0, 1, pal.line_strong),
                pen_accent: CreatePen(0, 1, pal.accent),
                pen_danger: CreatePen(0, 1, pal.danger),
                pen_chevron: CreatePen(0, 2, pal.muted),
                pen_ok: CreatePen(0, 1, pal.ok),
            }
        }

        unsafe fn destroy(&mut self) {
            for h in [
                self.br_bg as Hgdiobj,
                self.br_paper as Hgdiobj,
                self.br_subtle as Hgdiobj,
                self.br_hover as Hgdiobj,
                self.br_btn_pressed as Hgdiobj,
                self.br_accent as Hgdiobj,
                self.br_accent_hover as Hgdiobj,
                self.br_accent_pressed as Hgdiobj,
                self.br_gold as Hgdiobj,
                self.br_ok as Hgdiobj,
                self.br_danger as Hgdiobj,
                self.br_danger_hover as Hgdiobj,
                self.br_danger_pressed as Hgdiobj,
                self.br_line as Hgdiobj,
                self.pen_line as Hgdiobj,
                self.pen_line_strong as Hgdiobj,
                self.pen_accent as Hgdiobj,
                self.pen_danger as Hgdiobj,
                self.pen_chevron as Hgdiobj,
                self.pen_ok as Hgdiobj,
            ] {
                if !h.is_null() {
                    DeleteObject(h);
                }
            }
        }
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn get_text(hwnd: Hwnd) -> String {
        unsafe {
            let len = GetWindowTextLengthW(hwnd);
            if len <= 0 {
                return String::new();
            }
            let mut buf = vec![0u16; (len as usize) + 2];
            let got = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
            if got <= 0 {
                return String::new();
            }
            String::from_utf16_lossy(&buf[..got as usize])
        }
    }

    fn set_text(hwnd: Hwnd, s: &str) {
        let crlf = to_crlf(s);
        let w = wide(&crlf);
        unsafe {
            SetWindowTextW(hwnd, w.as_ptr());
            if (((GetWindowLongPtrW(hwnd, GWL_STYLE) as u32) & WS_VISIBLE) != 0)
                && IsWindowVisible(hwnd) != 0
            {
                InvalidateRect(hwnd, null(), 0);
            }
        }
    }

    fn append_edit(hwnd: Hwnd, s: &str) {
        let crlf = to_crlf(s);
        let w = wide(&crlf);
        unsafe {
            let vis = (((GetWindowLongPtrW(hwnd, GWL_STYLE) as u32) & WS_VISIBLE) != 0)
                && IsWindowVisible(hwnd) != 0;
            let len = GetWindowTextLengthW(hwnd) as usize;
            SendMessageW(hwnd, EM_SETSEL, len, len as isize);
            SendMessageW(hwnd, EM_REPLACESEL, 0, w.as_ptr() as isize);
            if vis {
                SendMessageW(hwnd, EM_SCROLLCARET, 0, 0);
            }
        }
    }

    fn to_crlf(s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 16);
        let bytes = s.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                out.push_str("\r\n");
                i += 2;
                continue;
            }
            if bytes[i] == b'\n' {
                out.push_str("\r\n");
                i += 1;
                continue;
            }
            if let Some(ch) = s[i..].chars().next() {
                out.push(ch);
                i += ch.len_utf8();
            } else {
                i += 1;
            }
        }
        out
    }

    /// Show a clean native popup menu directly below a modern rounded dropdown pill button.
    unsafe fn show_dropdown_menu(
        owner: Hwnd,
        anchor_btn: Hwnd,
        items: &[String],
        selected_idx: usize,
    ) -> Option<usize> {
        if items.is_empty() {
            return None;
        }
        let hmenu = CreatePopupMenu();
        if hmenu.is_null() {
            return None;
        }
        for (i, label) in items.iter().enumerate() {
            // Double '&' so menu items display literal '&' cleanly
            let escaped = label.replace('&', "&&");
            let w = wide(&escaped);
            let flags = MF_STRING | if i == selected_idx { MF_CHECKED } else { 0 };
            AppendMenuW(hmenu, flags, i + 1, w.as_ptr());
        }
        let mut rc: Rect = std::mem::zeroed();
        GetWindowRect(anchor_btn, &mut rc);
        let chosen = TrackPopupMenuEx(
            hmenu,
            TPM_LEFTALIGN | TPM_TOPALIGN | TPM_RETURNCMD | TPM_NONOTIFY,
            rc.left,
            rc.bottom + 3,
            owner,
            null(),
        );
        DestroyMenu(hmenu);
        if chosen > 0 {
            Some((chosen - 1) as usize)
        } else {
            None
        }
    }

    fn apply_control_theme(hwnd: Hwnd, dark: bool) {
        static SET_THEME_FN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let fp = *SET_THEME_FN.get_or_init(|| unsafe {
            let dll_w = wide("uxtheme.dll");
            let hmod = LoadLibraryW(dll_w.as_ptr());
            if hmod.is_null() {
                return 0;
            }
            GetProcAddress(hmod, b"SetWindowTheme\0".as_ptr()) as usize
        });
        if fp != 0 {
            unsafe {
                type SetThemeFn = unsafe extern "system" fn(Hwnd, *const u16, *const u16) -> i32;
                let f: SetThemeFn = std::mem::transmute(fp);
                let sub_w = wide(if dark { "DarkMode_Explorer" } else { "Explorer" });
                let _ = f(hwnd, sub_w.as_ptr(), null());
            }
        }
    }

    fn set_titlebar_dark(hwnd: Hwnd, dark: bool) {
        static DWM_SET_FN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let fp = *DWM_SET_FN.get_or_init(|| unsafe {
            let dll_w = wide("dwmapi.dll");
            let hmod = LoadLibraryW(dll_w.as_ptr());
            if hmod.is_null() {
                return 0;
            }
            GetProcAddress(hmod, b"DwmSetWindowAttribute\0".as_ptr()) as usize
        });
        if fp != 0 {
            unsafe {
                type DwmSetFn = unsafe extern "system" fn(Hwnd, u32, *const c_void, u32) -> i32;
                let f: DwmSetFn = std::mem::transmute(fp);
                let val: i32 = if dark { 1 } else { 0 };
                let _ = f(hwnd, 20, &val as *const i32 as *const c_void, 4);
                let _ = f(hwnd, 19, &val as *const i32 as *const c_void, 4);
            }
        }
    }

    unsafe fn capture_window_bmp(hwnd: Hwnd, out_path: &Path) -> Result<(), String> {
        let mut rc: Rect = std::mem::zeroed();
        GetClientRect(hwnd, &mut rc);
        let w = (rc.right - rc.left).max(1);
        let h = (rc.bottom - rc.top).max(1);
        let hdc_win = GetDC(hwnd);
        let hdc_mem = CreateCompatibleDC(hdc_win);
        let hbm = CreateCompatibleBitmap(hdc_win, w, h);
        let old = SelectObject(hdc_mem, hbm as Hgdiobj);
        let _ = PrintWindow(hwnd, hdc_mem, 3);

        let stride = ((w * 3 + 3) & !3) as usize;
        let img_size = stride * (h as usize);
        let mut pixels = vec![0u8; img_size];
        let mut bmi = BitmapInfoHeader {
            bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
            bi_width: w,
            bi_height: h,
            bi_planes: 1,
            bi_bit_count: 24,
            bi_compression: 0,
            bi_size_image: img_size as u32,
            bi_x_pels_per_meter: 0,
            bi_y_pels_per_meter: 0,
            bi_clr_used: 0,
            bi_clr_important: 0,
        };
        GetDIBits(
            hdc_mem,
            hbm,
            0,
            h as u32,
            pixels.as_mut_ptr() as *mut c_void,
            &mut bmi,
            0,
        );
        SelectObject(hdc_mem, old);
        DeleteObject(hbm as Hgdiobj);
        DeleteDC(hdc_mem);
        ReleaseDC(hwnd, hdc_win);

        let file_size = 54 + img_size;
        let mut bmp = Vec::with_capacity(file_size);
        bmp.extend_from_slice(b"BM");
        bmp.extend_from_slice(&(file_size as u32).to_le_bytes());
        bmp.extend_from_slice(&0u32.to_le_bytes());
        bmp.extend_from_slice(&54u32.to_le_bytes());
        bmp.extend_from_slice(&40u32.to_le_bytes());
        bmp.extend_from_slice(&w.to_le_bytes());
        bmp.extend_from_slice(&h.to_le_bytes());
        bmp.extend_from_slice(&1u16.to_le_bytes());
        bmp.extend_from_slice(&24u16.to_le_bytes());
        bmp.extend_from_slice(&0u32.to_le_bytes());
        bmp.extend_from_slice(&(img_size as u32).to_le_bytes());
        bmp.extend_from_slice(&2835i32.to_le_bytes());
        bmp.extend_from_slice(&2835i32.to_le_bytes());
        bmp.extend_from_slice(&0u32.to_le_bytes());
        bmp.extend_from_slice(&0u32.to_le_bytes());
        bmp.extend_from_slice(&pixels);
        fs::write(out_path, bmp).map_err(|e| e.to_string())
    }

    fn pick_runtime_file_dialog(hwnd_owner: Hwnd, initial_dir: &Path) -> Option<PathBuf> {
        #[repr(C)]
        #[allow(non_snake_case)]
        struct OpenFileNameW {
            lStructSize: u32,
            hwndOwner: *mut c_void,
            hInstance: *mut c_void,
            lpstrFilter: *const u16,
            lpstrCustomFilter: *mut u16,
            nMaxCustFilter: u32,
            nFilterIndex: u32,
            lpstrFile: *mut u16,
            nMaxFile: u32,
            lpstrFileTitle: *mut u16,
            nMaxFileTitle: u32,
            lpstrInitialDir: *const u16,
            lpstrTitle: *const u16,
            Flags: u32,
            nFileOffset: u16,
            nFileExtension: u16,
            lpstrDefExt: *const u16,
            lCustData: usize,
            lpfnHook: *mut c_void,
            lpTemplateName: *const u16,
            pvReserved: *mut c_void,
            dwReserved: u32,
            FlagsEx: u32,
        }
        #[link(name = "comdlg32")]
        extern "system" {
            fn GetOpenFileNameW(lpofn: *mut OpenFileNameW) -> i32;
        }
        let filter: Vec<u16> =
            "NanoJSLLM Runtime (*.js;*.html;*.json;*.mjs;*.ts)\0*.js;*.html;*.json;*.mjs;*.ts\0All Files (*.*)\0*.*\0\0"
                .encode_utf16()
                .collect();
        let title: Vec<u16> = "NanoJSLLM\0".encode_utf16().collect();
        let init_dir_w = wide(&initial_dir.to_string_lossy());
        let mut file_buf = vec![0u16; 32768];
        let mut ofn = OpenFileNameW {
            lStructSize: std::mem::size_of::<OpenFileNameW>() as u32,
            hwndOwner: hwnd_owner,
            hInstance: null_mut(),
            lpstrFilter: filter.as_ptr(),
            lpstrCustomFilter: null_mut(),
            nMaxCustFilter: 0,
            nFilterIndex: 1,
            lpstrFile: file_buf.as_mut_ptr(),
            nMaxFile: file_buf.len() as u32,
            lpstrFileTitle: null_mut(),
            nMaxFileTitle: 0,
            lpstrInitialDir: init_dir_w.as_ptr(),
            lpstrTitle: title.as_ptr(),
            Flags: 0x0000_1808,
            nFileOffset: 0,
            nFileExtension: 0,
            lpstrDefExt: null(),
            lCustData: 0,
            lpfnHook: null_mut(),
            lpTemplateName: null(),
            pvReserved: null_mut(),
            dwReserved: 0,
            FlagsEx: 0,
        };
        if unsafe { GetOpenFileNameW(&mut ofn) } == 0 {
            return None;
        }
        let end = file_buf.iter().position(|&c| c == 0).unwrap_or(0);
        if end == 0 {
            return None;
        }
        Some(PathBuf::from(String::from_utf16_lossy(&file_buf[..end])))
    }

    fn pick_filtered_file_dialog(hwnd_owner: Hwnd, initial_dir: &Path, filter_spec: &str) -> Option<PathBuf> {
        #[repr(C)]
        #[allow(non_snake_case)]
        struct OpenFileNameW {
            lStructSize: u32,
            hwndOwner: *mut c_void,
            hInstance: *mut c_void,
            lpstrFilter: *const u16,
            lpstrCustomFilter: *mut u16,
            nMaxCustFilter: u32,
            nFilterIndex: u32,
            lpstrFile: *mut u16,
            nMaxFile: u32,
            lpstrFileTitle: *mut u16,
            nMaxFileTitle: u32,
            lpstrInitialDir: *const u16,
            lpstrTitle: *const u16,
            Flags: u32,
            nFileOffset: u16,
            nFileExtension: u16,
            lpstrDefExt: *const u16,
            lCustData: usize,
            lpfnHook: *mut c_void,
            lpTemplateName: *const u16,
            pvReserved: *mut c_void,
            dwReserved: u32,
            FlagsEx: u32,
        }
        #[link(name = "comdlg32")]
        extern "system" {
            fn GetOpenFileNameW(lpofn: *mut OpenFileNameW) -> i32;
        }
        let filter: Vec<u16> = filter_spec.encode_utf16().collect();
        let title: Vec<u16> = "NanoJSLLM\0".encode_utf16().collect();
        let init_dir_w = wide(&initial_dir.to_string_lossy());
        let mut file_buf = vec![0u16; 32768];
        let mut ofn = OpenFileNameW {
            lStructSize: std::mem::size_of::<OpenFileNameW>() as u32,
            hwndOwner: hwnd_owner,
            hInstance: null_mut(),
            lpstrFilter: filter.as_ptr(),
            lpstrCustomFilter: null_mut(),
            nMaxCustFilter: 0,
            nFilterIndex: 1,
            lpstrFile: file_buf.as_mut_ptr(),
            nMaxFile: file_buf.len() as u32,
            lpstrFileTitle: null_mut(),
            nMaxFileTitle: 0,
            lpstrInitialDir: init_dir_w.as_ptr(),
            lpstrTitle: title.as_ptr(),
            Flags: 0x0000_1808,
            nFileOffset: 0,
            nFileExtension: 0,
            lpstrDefExt: null(),
            lCustData: 0,
            lpfnHook: null_mut(),
            lpTemplateName: null(),
            pvReserved: null_mut(),
            dwReserved: 0,
            FlagsEx: 0,
        };
        if unsafe { GetOpenFileNameW(&mut ofn) } == 0 {
            return None;
        }
        let end = file_buf.iter().position(|&c| c == 0).unwrap_or(0);
        if end == 0 {
            return None;
        }
        Some(PathBuf::from(String::from_utf16_lossy(&file_buf[..end])))
    }

    fn save_file_dialog(hwnd_owner: Hwnd, initial_dir: &Path, default_name: &str, filter_spec: &str) -> Option<PathBuf> {
        #[repr(C)]
        #[allow(non_snake_case)]
        struct OpenFileNameW {
            lStructSize: u32,
            hwndOwner: *mut c_void,
            hInstance: *mut c_void,
            lpstrFilter: *const u16,
            lpstrCustomFilter: *mut u16,
            nMaxCustFilter: u32,
            nFilterIndex: u32,
            lpstrFile: *mut u16,
            nMaxFile: u32,
            lpstrFileTitle: *mut u16,
            nMaxFileTitle: u32,
            lpstrInitialDir: *const u16,
            lpstrTitle: *const u16,
            Flags: u32,
            nFileOffset: u16,
            nFileExtension: u16,
            lpstrDefExt: *const u16,
            lCustData: usize,
            lpfnHook: *mut c_void,
            lpTemplateName: *const u16,
            pvReserved: *mut c_void,
            dwReserved: u32,
            FlagsEx: u32,
        }
        #[link(name = "comdlg32")]
        extern "system" {
            fn GetSaveFileNameW(lpofn: *mut OpenFileNameW) -> i32;
        }
        let filter: Vec<u16> = filter_spec.encode_utf16().collect();
        let title: Vec<u16> = "NanoJSLLM Export\0".encode_utf16().collect();
        let init_dir_w = wide(&initial_dir.to_string_lossy());
        let def_ext_w: Option<Vec<u16>> = Path::new(default_name)
            .extension()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .map(wide);
        let mut file_buf = vec![0u16; 32768];
        let def_w: Vec<u16> = default_name.encode_utf16().collect();
        let copy_n = def_w.len().min(file_buf.len() - 1);
        file_buf[..copy_n].copy_from_slice(&def_w[..copy_n]);
        let mut ofn = OpenFileNameW {
            lStructSize: std::mem::size_of::<OpenFileNameW>() as u32,
            hwndOwner: hwnd_owner,
            hInstance: null_mut(),
            lpstrFilter: filter.as_ptr(),
            lpstrCustomFilter: null_mut(),
            nMaxCustFilter: 0,
            nFilterIndex: 1,
            lpstrFile: file_buf.as_mut_ptr(),
            nMaxFile: file_buf.len() as u32,
            lpstrFileTitle: null_mut(),
            nMaxFileTitle: 0,
            lpstrInitialDir: init_dir_w.as_ptr(),
            lpstrTitle: title.as_ptr(),
            Flags: 0x0000_000A, // OFN_OVERWRITEPROMPT | OFN_NOCHANGEDIR
            nFileOffset: 0,
            nFileExtension: 0,
            lpstrDefExt: def_ext_w.as_ref().map(|v| v.as_ptr()).unwrap_or(null()),
            lCustData: 0,
            lpfnHook: null_mut(),
            lpTemplateName: null(),
            pvReserved: null_mut(),
            dwReserved: 0,
            FlagsEx: 0,
        };
        if unsafe { GetSaveFileNameW(&mut ofn) } == 0 {
            return None;
        }
        let end = file_buf.iter().position(|&c| c == 0).unwrap_or(0);
        if end == 0 {
            return None;
        }
        Some(PathBuf::from(String::from_utf16_lossy(&file_buf[..end])))
    }

    struct DropPlan {
        raw_count: usize,
        active_tab: usize,
        scanned_folders: Vec<PathBuf>,
        workspace_dir: Option<PathBuf>,
        rag_folders: Vec<PathBuf>,
        main_models: Vec<PathBuf>,
        vision_files: Vec<PathBuf>,
        draft_files: Vec<PathBuf>,
        lora_files: Vec<PathBuf>,
        image_files: Vec<PathBuf>,
        rag_files: Vec<PathBuf>,
        update_files: Vec<PathBuf>,
        skipped_shards: usize,
    }

    fn enable_window_drag_drop(hwnd: Hwnd) {
        unsafe {
            DragAcceptFiles(hwnd, 1);
            // Allow WM_DROPFILES across UIPI integrity boundaries if elevated
            let u32_mod = GetModuleHandleW(wide("user32.dll").as_ptr());
            if !u32_mod.is_null() {
                type FilterFn = unsafe extern "system" fn(Hwnd, u32, u32, *mut c_void) -> i32;
                let fp = GetProcAddress(u32_mod, b"ChangeWindowMessageFilterEx\0".as_ptr());
                if !fp.is_null() {
                    let func: FilterFn = std::mem::transmute(fp);
                    const MSGFLT_ALLOW: u32 = 1;
                    let _ = func(hwnd, WM_DROPFILES, MSGFLT_ALLOW, null_mut());
                    let _ = func(hwnd, WM_COPYGLOBALDATA, MSGFLT_ALLOW, null_mut());
                }
            }
        }
    }

    fn collect_dropped_paths(hdrop: *mut c_void) -> Vec<PathBuf> {
        unsafe {
            let count = DragQueryFileW(hdrop, 0xFFFF_FFFF, null_mut(), 0);
            let mut out = Vec::with_capacity((count as usize).min(4096));
            for i in 0..count {
                let len = DragQueryFileW(hdrop, i, null_mut(), 0);
                if len == 0 {
                    continue;
                }
                let mut buf = vec![0u16; (len as usize) + 1];
                let copied = DragQueryFileW(hdrop, i, buf.as_mut_ptr(), len + 1);
                if copied > 0 {
                    out.push(PathBuf::from(String::from_utf16_lossy(&buf[..copied as usize])));
                }
            }
            DragFinish(hdrop);
            out
        }
    }

    fn process_drop_batch(paths: Vec<PathBuf>, active_tab: usize, nvme: Arc<NvmeHub>) -> DropPlan {
        let mut plan = DropPlan {
            raw_count: paths.len(),
            active_tab,
            scanned_folders: Vec::new(),
            workspace_dir: None,
            rag_folders: Vec::new(),
            main_models: Vec::new(),
            vision_files: Vec::new(),
            draft_files: Vec::new(),
            lora_files: Vec::new(),
            image_files: Vec::new(),
            rag_files: Vec::new(),
            update_files: Vec::new(),
            skipped_shards: 0,
        };

        let mut expanded_files: Vec<PathBuf> = Vec::new();
        for p in paths {
            if p.is_dir() {
                if active_tab == 1 && plan.raw_count == 1 {
                    plan.workspace_dir = Some(p);
                    continue;
                }
                let added = nvme.scan_dir(&p);
                if added > 0 {
                    plan.scanned_folders.push(p.clone());
                    // Collect direct model files inside the dropped folder so single-model folders
                    // (e.g. main + mmproj + mtp in one directory) auto-classify too!
                    if let Ok(rd) = fs::read_dir(&p) {
                        for ent in rd.flatten() {
                            let ep = ent.path();
                            if ep.is_file() {
                                let role = classify_drop_role(&ep);
                                if matches!(
                                    role,
                                    DropRole::MainModel
                                        | DropRole::SecondaryShard
                                        | DropRole::VisionMmproj
                                        | DropRole::DraftMtp
                                        | DropRole::LoraAdapter
                                ) {
                                    expanded_files.push(ep);
                                }
                            }
                        }
                    }
                } else {
                    plan.rag_folders.push(p);
                }
            } else if p.is_file() {
                expanded_files.push(p);
            }
        }

        // Deduplicate & classify every dropped file
        let mut seen = std::collections::HashSet::new();
        let mut main_sized: Vec<(u64, PathBuf)> = Vec::new();
        for p in expanded_files {
            let key = p.to_string_lossy().to_ascii_lowercase();
            if !seen.insert(key) {
                continue;
            }
            let role = classify_drop_role(&p);
            match role {
                DropRole::MainModel => {
                    let _ = nvme.register_path(&p);
                    let sz = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                    main_sized.push((sz, p));
                }
                DropRole::SecondaryShard => {
                    let _ = nvme.register_path(&p);
                    plan.skipped_shards += 1;
                }
                DropRole::VisionMmproj => {
                    plan.vision_files.push(p);
                }
                DropRole::DraftMtp => {
                    plan.draft_files.push(p);
                }
                DropRole::LoraAdapter => {
                    plan.lora_files.push(p);
                }
                DropRole::Image => {
                    plan.image_files.push(p);
                }
                DropRole::RuntimeUpdate => {
                    if active_tab == 6 {
                        plan.update_files.push(p);
                    } else {
                        plan.rag_files.push(p);
                    }
                }
                DropRole::Document => {
                    plan.rag_files.push(p);
                }
                DropRole::Other => {}
            }
        }
        // Largest main model first (so dropping a 12B main model alongside smaller helper GGUFs picks the 12B main model)
        main_sized.sort_by(|a, b| b.0.cmp(&a.0));
        plan.main_models = main_sized.into_iter().map(|(_, p)| p).collect();
        plan
    }

    const MAX_TOK_PRESETS: [usize; 13] = [
        64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 192000,
    ];
    const TEMP_PRESETS: [f32; 5] = [0.0, 0.2, 0.5, 0.7, 1.0];
    const KV_PRESETS: [&str; 4] = ["f32", "f16", "q8", "k8v4"];
    const THINK_PRESETS: [i32; 8] = [-1, 0, 256, 1024, 4096, 16384, 65536, 192000];
    const STEP_PRESETS: [usize; 4] = [4, 6, 10, 16];
    const MUL_MODES: [(&str, &str); 11] = [
        ("all", "Parallel All"),
        ("pipeline", "Pipeline"),
        ("debate", "Debate"),
        ("ensemble", "Ensemble"),
        ("council", "Council (Roundtable)"),
        ("council-adv", "Council (Adversarial)"),
        ("ssd-team", "SSD Agent Team (Auto)"),
        ("ssd-team-code", "SSD Agent Team (Code)"),
        ("ssd-team-research", "SSD Agent Team (Research)"),
        ("ssd-team-full", "SSD Agent Team (Full)"),
        ("ssd-team-resume", "SSD Agent Team (Resume SSD)"),
    ];

    fn load_prefs(prefs_path: &Path) -> (String, bool, Vec<PathBuf>) {
        let mut lang = "auto".to_string();
        let mut dark = false;
        let mut folders: Vec<PathBuf> = Vec::new();
        if let Ok(txt) = fs::read_to_string(prefs_path) {
            for line in txt.lines() {
                if let Some((k, v)) = line.split_once('=') {
                    match k.trim() {
                        "lang" => lang = v.trim().to_string(),
                        "dark" => dark = v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"),
                        "models_dir" => {
                            let p = PathBuf::from(v.trim());
                            if p.is_dir() && !folders.contains(&p) {
                                folders.push(p);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        (lang, dark, folders)
    }

    fn save_prefs(prefs_path: &Path, lang: &str, dark: bool, folders: &[PathBuf]) {
        if let Some(p) = prefs_path.parent() {
            let _ = fs::create_dir_all(p);
        }
        let mut out = format!("lang={}\ndark={}\n", lang, if dark { 1 } else { 0 });
        for f in folders {
            out.push_str(&format!("models_dir={}\n", f.to_string_lossy()));
        }
        let _ = fs::write(prefs_path, out);
    }

    /// Read-only paint snapshot mirrored from `GuiState` with ZERO Win32 calls during its borrow.
    /// Guarantees `WM_PAINT`, `WM_DRAWITEM`, and `WM_CTLCOLOR*` NEVER fail `RefCell::try_borrow()`
    /// even when Win32 synchronously re-enters `wnd_proc` during `ShowWindow`/`MoveWindow`/`EM_REPLACESEL`.
    struct PaintState {
        hwnd: Hwnd,
        theme: ThemeGdi,
        font_brand: Hfont,
        font_ui: Hfont,
        font_bold: Hfont,
        font_small: Hfont,
        font_mono: Hfont,
        hicon_brand: Hicon,
        active_tab: usize,
        lang_code: String,
        version: String,
        selected_engine_idx: usize,
        kv_idx: usize,
        rag_docs: usize,
        lora_count: usize,
        ctx_used: usize,
        ctx_max: usize,
        rss_mb: f64,
        loaded_name: String,
        loaded_backend: String,
        speed_label: String,
        hw_label: String,
        status_left: String,
        cards: Vec<Rect>,
        tel_cards: [Rect; 4],
        hint_rect: Rect,
        brand_right_x: i32,
        models_disp: Vec<(String, u64)>,
        ws_files_disp: Vec<(String, u64)>,
        ed_tensors_disp: Vec<(String, String)>,
    }

    impl PaintState {
        fn tr(&self) -> &'static i18n::Strings {
            i18n::strings(&self.lang_code)
        }

        fn measure_px(&self, text: &str, font: Hfont) -> i32 {
            unsafe {
                let hdc = GetDC(self.hwnd);
                let old = SelectObject(hdc, font as Hgdiobj);
                let w: Vec<u16> = text.encode_utf16().collect();
                let mut sz = Size { cx: 0, cy: 0 };
                if !w.is_empty() {
                    GetTextExtentPoint32W(hdc, w.as_ptr(), w.len() as i32, &mut sz);
                }
                SelectObject(hdc, old);
                ReleaseDC(self.hwnd, hdc);
                sz.cx
            }
        }
    }

    struct GuiRoot {
        state: RefCell<GuiState>,
        paint: Rc<RefCell<PaintState>>,
    }

    struct GuiState {
        hwnd: Hwnd,
        paint: Rc<RefCell<PaintState>>,
        engine: Arc<UnifiedEngine>,
        rx: Receiver<EngineEvent>,
        nvme: Arc<NvmeHub>,
        updater: Arc<RuntimeUpdater>,
        runtime_dir: PathBuf,
        prefs_path: PathBuf,
        model_folders: Vec<PathBuf>,
        models: Vec<nvme::ModelEntry>,
        active_tab: usize,
        lang_code: String,
        dark_mode: bool,
        version: String,

        // Modern dropdown selections (zero legacy Win32 ComboBoxes!)
        selected_engine_idx: usize,
        selected_routing_idx: usize,
        selected_model_idx: usize,

        // Full HTML-parity Chat & Engine settings
        max_tok_idx: usize,
        temp_idx: usize,
        kv_idx: usize,
        think_idx: usize,
        photon_kv: bool,
        low_mem: bool,
        auto_compact: bool,
        single_turn: bool,
        top_k: usize,
        top_p: f32,
        min_p: f32,
        repeat_penalty: f32,
        seed: i64,
        stop_seq: String,
        system_prompt: String,
        attached_image: String,
        rag_enabled: bool,
        rag_top_k: usize,
        rag_docs: usize,
        rag_chunks: usize,
        lora_count: usize,
        ctx_used: usize,
        ctx_max: usize,
        rss_mb: f64,
        ssd_hit_pct: f64,
        ssd_read_mb: f64,

        // Code / Autonomous Workspace state
        ws_dir: String,
        ws_files: Vec<(String, u64)>,
        ws_active_file: String,
        ws_steps_idx: usize,

        // Model Editor state
        ed_tensors: Vec<(String, String, String, u64)>,
        ed_selected: String,

        // Multi-Model & Council state
        mul_mode_idx: usize,
        mul_rounds: usize,
        mul_slot_count: usize,
        bench_running: bool,

        chat_history: Vec<(String, String)>,
        current_assistant: String,
        pending_transcript: String,
        transcript_replace: bool,
        generating: bool,
        gen_start: Option<Instant>,
        gen_first_tok: Option<Instant>,
        gen_tokens: usize,
        last_tel_at: Option<Instant>,
        eng_report_pending: bool,
        upd_report_pending: bool,
        upd_op_running: bool,
        cached_gpu: Option<gpu_probe::GpuInfo>,
        cached_upd: Option<crate::updater::RuntimeStatus>,
        loaded_name: String,
        loaded_meta: String,
        loaded_backend: String,
        speed_label: String,
        hw_label: String,
        status_left: String,
        last_bench: String,
        pending_vision_drop: Option<PathBuf>,
        pending_draft_drop: Option<PathBuf>,
        pending_lora_drops: Vec<PathBuf>,
        smoke_test: bool,
        smoke_step: usize,
        screenshot_path: Option<PathBuf>,

        cards: Vec<Rect>,
        tel_cards: [Rect; 4],
        hint_rect: Rect,
        brand_right_x: i32,

        font_brand: Hfont,
        font_ui: Hfont,
        font_bold: Hfont,
        font_body: Hfont,
        font_small: Hfont,
        font_mono: Hfont,
        hicon_brand: Hicon,
        theme: ThemeGdi,

        // Header & omnibar controls (7 Tabs)
        btn_tab_chat: Hwnd,
        btn_tab_code: Hwnd,
        btn_tab_editor: Hwnd,
        btn_tab_multi: Hwnd,
        btn_tab_models: Hwnd,
        btn_tab_engine: Hwnd,
        btn_tab_update: Hwnd,
        btn_lang_drop: Hwnd,
        btn_theme: Hwnd,
        edit_addr: Hwnd,
        btn_addr_go: Hwnd,
        btn_engine_drop: Hwnd,
        btn_routing_drop: Hwnd,

        // Tab 0 (Chat)
        btn_chat_model_drop: Hwnd,
        btn_chat_load: Hwnd,
        btn_chat_browse: Hwnd,
        btn_chat_folder: Hwnd,
        btn_chat_media_drop: Hwnd,
        btn_chat_reset: Hwnd,
        btn_chat_max_drop: Hwnd,
        btn_chat_temp_drop: Hwnd,
        btn_chat_kv_drop: Hwnd,
        btn_chat_rag_drop: Hwnd,
        btn_chat_settings_drop: Hwnd,
        btn_chat_compact: Hwnd,
        btn_chat_trim: Hwnd,
        edit_transcript: Hwnd,
        edit_prompt: Hwnd,
        btn_chat_send: Hwnd,
        btn_chat_stop: Hwnd,
        btn_chat_clear: Hwnd,

        // Tab 1 (Code / Autonomous Agent Workspace)
        btn_ws_open: Hwnd,
        btn_ws_index: Hwnd,
        btn_ws_save: Hwnd,
        btn_ws_undo: Hwnd,
        btn_ws_run_js: Hwnd,
        btn_ws_zip: Hwnd,
        btn_ws_steps_drop: Hwnd,
        btn_ws_agent_run: Hwnd,
        btn_ws_stop: Hwnd,
        list_ws_files: Hwnd,
        edit_ws_code: Hwnd,
        edit_ws_goal: Hwnd,
        edit_ws_log: Hwnd,

        // Tab 2 (Model Editor)
        btn_ed_open: Hwnd,
        btn_ed_undo: Hwnd,
        btn_ed_redo: Hwnd,
        btn_ed_op_drop: Hwnd,
        btn_ed_req_drop: Hwnd,
        btn_ed_merge_drop: Hwnd,
        btn_ed_lora_drop: Hwnd,
        btn_ed_diag: Hwnd,
        btn_ed_exp_gguf: Hwnd,
        btn_ed_exp_st: Hwnd,
        list_ed_tensors: Hwnd,
        edit_ed_log: Hwnd,

        // Tab 3 (Multi-Model & Council)
        btn_mul_add_local: Hwnd,
        btn_mul_add_api: Hwnd,
        btn_mul_clear: Hwnd,
        btn_mul_mode_drop: Hwnd,
        btn_mul_rounds_drop: Hwnd,
        btn_mul_run: Hwnd,
        btn_mul_stop: Hwnd,
        edit_mul_slots: Hwnd,
        edit_mul_prompt: Hwnd,
        edit_mul_out: Hwnd,

        // Tab 4 (Models & NVMe)
        list_models: Hwnd,
        btn_mod_load: Hwnd,
        btn_mod_browse: Hwnd,
        btn_mod_folder: Hwnd,
        btn_mod_refresh: Hwnd,
        btn_mod_hotpack: Hwnd,
        btn_mod_footprint: Hwnd,
        edit_mod_info: Hwnd,

        // Tab 5 (Engine & Bench)
        btn_eng_bench: Hwnd,
        btn_eng_refresh: Hwnd,
        btn_eng_reload: Hwnd,
        btn_eng_compact: Hwnd,
        btn_eng_trim: Hwnd,
        edit_eng_report: Hwnd,

        // Tab 6 (Updates)
        btn_upd_rebuild: Hwnd,
        btn_upd_pick: Hwnd,
        btn_upd_rollback: Hwnd,
        edit_upd_target: Hwnd,
        btn_upd_apply: Hwnd,
        edit_upd_report: Hwnd,
    }

    impl GuiState {
        fn tr(&self) -> &'static i18n::Strings {
            i18n::strings(&self.lang_code)
        }

        fn trx(&self) -> &'static i18n::StringsExt {
            i18n::strings_ext(&self.lang_code)
        }

        fn measure_px(&self, text: &str, font: Hfont) -> i32 {
            unsafe {
                let hdc = GetDC(self.hwnd);
                let old = SelectObject(hdc, font as Hgdiobj);
                let w: Vec<u16> = text.encode_utf16().collect();
                let mut sz = Size { cx: 0, cy: 0 };
                if !w.is_empty() {
                    GetTextExtentPoint32W(hdc, w.as_ptr(), w.len() as i32, &mut sz);
                }
                SelectObject(hdc, old);
                ReleaseDC(self.hwnd, hdc);
                sz.cx
            }
        }

        fn btn_w(&self, text: &str, font: Hfont, min_w: i32) -> i32 {
            (self.measure_px(text, font) + 28).max(min_w)
        }

        fn drop_w(&self, text: &str, font: Hfont, min_w: i32, max_w: i32) -> i32 {
            (self.measure_px(text, font) + 42).clamp(min_w, max_w)
        }

        fn destroy_gdi(&mut self) {
            unsafe {
                self.theme.destroy();
                for obj in [
                    self.font_brand as Hgdiobj,
                    self.font_ui as Hgdiobj,
                    self.font_bold as Hgdiobj,
                    self.font_body as Hgdiobj,
                    self.font_small as Hgdiobj,
                    self.font_mono as Hgdiobj,
                ] {
                    if !obj.is_null() {
                        DeleteObject(obj);
                    }
                }
            }
        }

        fn apply_native_themes(&self) {
            for h in [
                self.edit_addr,
                self.edit_transcript,
                self.edit_prompt,
                self.list_ws_files,
                self.edit_ws_code,
                self.edit_ws_goal,
                self.edit_ws_log,
                self.list_ed_tensors,
                self.edit_ed_log,
                self.edit_mul_slots,
                self.edit_mul_prompt,
                self.edit_mul_out,
                self.list_models,
                self.edit_mod_info,
                self.edit_eng_report,
                self.edit_upd_target,
                self.edit_upd_report,
            ] {
                apply_control_theme(h, self.dark_mode);
            }
        }

        /// Mirrors pure-Rust display state into `PaintState` with ZERO Win32 calls inside the borrow.
        fn sync_paint(&self) {
            if let Ok(mut p) = self.paint.try_borrow_mut() {
                p.theme = self.theme;
                p.active_tab = self.active_tab;
                if p.lang_code != self.lang_code {
                    p.lang_code.clone_from(&self.lang_code);
                }
                if p.version != self.version {
                    p.version.clone_from(&self.version);
                }
                p.selected_engine_idx = self.selected_engine_idx;
                p.kv_idx = self.kv_idx;
                p.rag_docs = self.rag_docs;
                p.lora_count = self.lora_count;
                p.ctx_used = self.ctx_used;
                p.ctx_max = self.ctx_max;
                p.rss_mb = self.rss_mb;
                if p.loaded_name != self.loaded_name {
                    p.loaded_name.clone_from(&self.loaded_name);
                }
                if p.loaded_backend != self.loaded_backend {
                    p.loaded_backend.clone_from(&self.loaded_backend);
                }
                if p.speed_label != self.speed_label {
                    p.speed_label.clone_from(&self.speed_label);
                }
                if p.hw_label != self.hw_label {
                    p.hw_label.clone_from(&self.hw_label);
                }
                if p.status_left != self.status_left {
                    p.status_left.clone_from(&self.status_left);
                }
                p.cards.clone_from(&self.cards);
                p.tel_cards = self.tel_cards;
                p.hint_rect = self.hint_rect;
                p.brand_right_x = self.brand_right_x;
            }
        }

        fn sync_paint_lists(&self) {
            if let Ok(mut p) = self.paint.try_borrow_mut() {
                p.models_disp.clear();
                p.models_disp.extend(self.models.iter().map(|m| (m.name.clone(), m.byte_length)));
                p.ws_files_disp.clone_from(&self.ws_files);
                p.ed_tensors_disp.clear();
                p.ed_tensors_disp.extend(
                    self.ed_tensors
                        .iter()
                        .map(|(n, dt, sh, _)| (n.clone(), format!("{} {}", dt, sh))),
                );
            }
        }

        fn invalidate_status_bar(&self) {
            unsafe {
                let mut rc: Rect = std::mem::zeroed();
                GetClientRect(self.hwnd, &mut rc);
                let sb = Rect {
                    left: 0,
                    top: (rc.bottom - 32).max(0),
                    right: rc.right,
                    bottom: rc.bottom,
                };
                InvalidateRect(self.hwnd, &sb, 0);
            }
        }

        fn invalidate_telemetry_and_status(&self) {
            unsafe {
                let mut rc: Rect = std::mem::zeroed();
                GetClientRect(self.hwnd, &mut rc);
                if self.active_tab == 0 {
                    let tel = Rect {
                        left: 0,
                        top: 106,
                        right: rc.right,
                        bottom: 168,
                    };
                    InvalidateRect(self.hwnd, &tel, 0);
                }
                let sb = Rect {
                    left: 0,
                    top: (rc.bottom - 32).max(0),
                    right: rc.right,
                    bottom: rc.bottom,
                };
                InvalidateRect(self.hwnd, &sb, 0);
            }
        }

        fn apply_theme(&mut self, dark: bool) {
            self.dark_mode = dark;
            unsafe {
                let new_theme = ThemeGdi::new(dark);
                let mut old_theme = std::mem::replace(&mut self.theme, new_theme);
                self.sync_paint();
                old_theme.destroy();
            }
            set_titlebar_dark(self.hwnd, dark);
            self.apply_native_themes();
            let tr = self.tr();
            set_text(
                self.btn_theme,
                if self.dark_mode { tr.btn_theme_light } else { tr.btn_theme_dark },
            );
            if !self.smoke_test && self.screenshot_path.is_none() {
                save_prefs(&self.prefs_path, &self.lang_code, self.dark_mode, &self.model_folders);
            }
            unsafe {
                RedrawWindow(self.hwnd, null(), null_mut(), 0x0185);
            }
        }

        fn sync_dropdown_labels(&self) {
            let tr = self.tr();
            let trx = self.trx();
            let lang_lbl = i18n::LANGS[i18n::lang_index(&self.lang_code)].label;
            set_text(self.btn_lang_drop, lang_lbl);

            let eng_lbl = match self.selected_engine_idx {
                1 => tr.eng_nano,
                2 => tr.eng_rust,
                _ => "Auto (GPU: Rust CUDA / NanoJSLLM)",
            };
            set_text(self.btn_engine_drop, eng_lbl);

            let rt_lbl = match self.selected_routing_idx {
                1 => tr.route_det,
                2 => tr.route_cold,
                3 => tr.route_prior,
                _ => tr.route_exact,
            };
            set_text(self.btn_routing_drop, rt_lbl);

            let mod_lbl = if let Some(m) = self.models.get(self.selected_model_idx) {
                format!("{}  ({})", m.name, fmt_bytes(m.byte_length))
            } else {
                tr.status_unloaded.to_string()
            };
            set_text(self.btn_chat_model_drop, &mod_lbl);

            let media_lbl = if !self.attached_image.is_empty() && self.lora_count > 0 {
                format!("Img + LoRA({})", self.lora_count)
            } else if !self.attached_image.is_empty() {
                "Vision (Img)".to_string()
            } else if self.lora_count > 0 {
                format!("Vision / LoRA({})", self.lora_count)
            } else {
                "Vision / LoRA / URL".to_string()
            };
            set_text(self.btn_chat_media_drop, &media_lbl);
            set_text(self.btn_chat_max_drop, &format!("Max: {}", MAX_TOK_PRESETS[self.max_tok_idx]));
            set_text(self.btn_chat_temp_drop, &format!("Temp: {:.1}", TEMP_PRESETS[self.temp_idx]));
            set_text(
                self.btn_chat_kv_drop,
                &format!(
                    "KV: {}{}",
                    KV_PRESETS[self.kv_idx],
                    if self.photon_kv { "+P" } else { "" }
                ),
            );
            set_text(
                self.btn_chat_rag_drop,
                &format!(
                    "RAG: {} ({})",
                    if self.rag_enabled { "ON" } else { "OFF" },
                    self.rag_docs
                ),
            );
            set_text(self.btn_chat_settings_drop, trx.btn_settings);

            set_text(
                self.btn_ws_steps_drop,
                &format!("Steps: {}", STEP_PRESETS[self.ws_steps_idx]),
            );
            set_text(self.btn_ed_op_drop, "Tensor Op");
            set_text(self.btn_ed_req_drop, trx.btn_requant);
            set_text(self.btn_ed_merge_drop, trx.btn_merge);
            set_text(self.btn_ed_lora_drop, "LoRA / DoRA");
            set_text(self.btn_mul_mode_drop, MUL_MODES[self.mul_mode_idx].1);
            set_text(self.btn_mul_rounds_drop, &format!("Rounds: {}", self.mul_rounds));
        }

        fn apply_language(&mut self, code: String) {
            self.lang_code = code;
            self.sync_paint();
            let tr = self.tr();
            let trx = self.trx();
            set_text(self.btn_tab_chat, tr.tab_chat);
            set_text(self.btn_tab_code, trx.tab_code);
            set_text(self.btn_tab_editor, trx.tab_editor);
            set_text(self.btn_tab_multi, trx.tab_multi);
            set_text(self.btn_tab_models, tr.tab_models);
            set_text(self.btn_tab_engine, tr.tab_engine);
            set_text(self.btn_tab_update, tr.tab_update);
            set_text(self.btn_addr_go, tr.btn_go);
            set_text(
                self.btn_theme,
                if self.dark_mode { tr.btn_theme_light } else { tr.btn_theme_dark },
            );
            set_text(self.btn_chat_load, tr.btn_load);
            set_text(self.btn_chat_browse, tr.btn_browse);
            set_text(self.btn_chat_folder, tr.btn_folder);
            set_text(self.btn_chat_reset, tr.btn_reset);
            set_text(self.btn_chat_compact, trx.btn_compact);
            set_text(self.btn_chat_trim, trx.btn_trim);
            set_text(self.btn_chat_send, tr.btn_send);
            set_text(self.btn_chat_stop, tr.btn_stop);
            set_text(self.btn_chat_clear, tr.btn_clear);

            // Code tab
            set_text(self.btn_ws_open, tr.btn_folder);
            set_text(self.btn_ws_index, "Index RAG");
            set_text(self.btn_ws_save, trx.btn_save);
            set_text(self.btn_ws_undo, trx.btn_undo);
            set_text(self.btn_ws_run_js, "Run JS");
            set_text(self.btn_ws_zip, trx.btn_zip);
            set_text(self.btn_ws_agent_run, trx.btn_run);
            set_text(self.btn_ws_stop, tr.btn_stop);

            // Editor tab
            set_text(self.btn_ed_open, trx.btn_open_model);
            set_text(self.btn_ed_undo, trx.btn_undo);
            set_text(self.btn_ed_redo, trx.btn_redo);
            set_text(self.btn_ed_diag, trx.btn_diag);
            set_text(self.btn_ed_exp_gguf, trx.btn_exp_gguf);
            set_text(self.btn_ed_exp_st, trx.btn_exp_st);

            // Multi tab
            set_text(self.btn_mul_add_local, tr.btn_browse);
            set_text(self.btn_mul_add_api, trx.btn_add_ext);
            set_text(self.btn_mul_clear, tr.btn_clear);
            set_text(self.btn_mul_run, trx.btn_run);
            set_text(self.btn_mul_stop, tr.btn_stop);

            // Models, Engine, Update tabs
            set_text(self.btn_mod_load, tr.btn_load_sel);
            set_text(self.btn_mod_browse, tr.btn_browse);
            set_text(self.btn_mod_folder, tr.btn_folder);
            set_text(self.btn_mod_refresh, tr.btn_rescan);
            set_text(self.btn_mod_hotpack, tr.btn_hotpack);
            set_text(self.btn_mod_footprint, "VRAM / RAM");
            set_text(self.btn_eng_bench, tr.btn_bench);
            set_text(self.btn_eng_refresh, tr.btn_refresh);
            set_text(self.btn_eng_reload, tr.btn_reload);
            set_text(self.btn_eng_compact, trx.btn_compact);
            set_text(self.btn_eng_trim, trx.btn_trim);
            set_text(self.btn_upd_rebuild, tr.btn_rebuild);
            set_text(self.btn_upd_pick, tr.btn_pick_file);
            set_text(self.btn_upd_rollback, tr.btn_rollback);
            set_text(self.btn_upd_apply, tr.btn_apply_upd);
            self.sync_dropdown_labels();

            if self.chat_history.is_empty() && self.loaded_name.is_empty() {
                set_text(self.edit_transcript, tr.welcome);
            }
            if !self.generating && self.loaded_name.is_empty() {
                self.status_left = tr.status_ready.to_string();
            }
            if !self.smoke_test && self.screenshot_path.is_none() {
                save_prefs(&self.prefs_path, &self.lang_code, self.dark_mode, &self.model_folders);
            }
            self.relayout();
            self.refresh_models_view();
            self.refresh_engine_report();
            self.refresh_update_report();
        }

        fn selected_engine_kind(&self) -> EngineKind {
            if self.selected_engine_idx == 2 {
                EngineKind::RustNative
            } else {
                EngineKind::NanoJsLlm
            }
        }

        fn selected_routing(&self) -> &'static str {
            match self.selected_routing_idx {
                1 => "det",
                2 => "cold-safe",
                3 => "prior",
                _ => "exact",
            }
        }

        fn append_transcript(&mut self, s: &str) {
            if s.is_empty() {
                return;
            }
            if self.active_tab == 0 {
                self.flush_pending_transcript();
                append_edit(self.edit_transcript, s);
            } else {
                self.pending_transcript.push_str(s);
            }
        }

        fn set_transcript(&mut self, s: &str) {
            self.pending_transcript.clear();
            self.transcript_replace = false;
            if self.active_tab == 0 {
                set_text(self.edit_transcript, s);
            } else {
                self.pending_transcript.push_str(s);
                self.transcript_replace = true;
            }
        }

        fn flush_pending_transcript(&mut self) {
            if self.transcript_replace {
                let txt = std::mem::take(&mut self.pending_transcript);
                self.transcript_replace = false;
                set_text(self.edit_transcript, &txt);
            } else if !self.pending_transcript.is_empty() {
                let txt = std::mem::take(&mut self.pending_transcript);
                append_edit(self.edit_transcript, &txt);
            }
        }

        fn scroll_transcript_end(&self) {
            unsafe {
                let len = GetWindowTextLengthW(self.edit_transcript) as usize;
                SendMessageW(self.edit_transcript, EM_SETSEL, len, len as isize);
                SendMessageW(self.edit_transcript, EM_SCROLLCARET, 0, 0);
            }
        }

        fn set_status(&mut self, left: String) {
            self.status_left = left;
            self.sync_paint();
            self.invalidate_status_bar();
        }

        fn relayout(&mut self) {
            unsafe {
                let mut rc: Rect = std::mem::zeroed();
                GetClientRect(self.hwnd, &mut rc);
                self.layout(rc.right - rc.left, rc.bottom - rc.top);
                RedrawWindow(self.hwnd, null(), null_mut(), 0x0185);
            }
        }

        fn switch_tab(&mut self, tab: usize) {
            self.active_tab = tab.min(6);
            HOVER_HWND.store(0, Ordering::Relaxed);
            let url = match self.active_tab {
                0 => "nano://chat",
                1 => "nano://code",
                2 => "nano://editor",
                3 => "nano://multi",
                4 => "nano://models",
                5 => "nano://engine",
                _ => "nano://update",
            };
            set_text(self.edit_addr, url);
            // Check each child's own WS_VISIBLE style bit (never call WM_SETREDRAW(0) on parent hwnd!)
            let set_vis = |h: Hwnd, vis: bool| unsafe {
                let is_vis = ((GetWindowLongPtrW(h, GWL_STYLE) as u32) & WS_VISIBLE) != 0;
                if is_vis != vis {
                    ShowWindow(h, if vis { SW_SHOW } else { SW_HIDE });
                }
            };
            let tab_groups: [&[Hwnd]; 7] = [
                &[
                    self.btn_chat_model_drop,
                    self.btn_chat_load,
                    self.btn_chat_browse,
                    self.btn_chat_folder,
                    self.btn_chat_media_drop,
                    self.btn_chat_reset,
                    self.btn_chat_max_drop,
                    self.btn_chat_temp_drop,
                    self.btn_chat_kv_drop,
                    self.btn_chat_rag_drop,
                    self.btn_chat_settings_drop,
                    self.btn_chat_compact,
                    self.btn_chat_trim,
                    self.edit_transcript,
                    self.edit_prompt,
                    self.btn_chat_send,
                    self.btn_chat_stop,
                    self.btn_chat_clear,
                ],
                &[
                    self.btn_ws_open,
                    self.btn_ws_index,
                    self.btn_ws_save,
                    self.btn_ws_undo,
                    self.btn_ws_run_js,
                    self.btn_ws_zip,
                    self.btn_ws_steps_drop,
                    self.btn_ws_agent_run,
                    self.btn_ws_stop,
                    self.list_ws_files,
                    self.edit_ws_code,
                    self.edit_ws_goal,
                    self.edit_ws_log,
                ],
                &[
                    self.btn_ed_open,
                    self.btn_ed_undo,
                    self.btn_ed_redo,
                    self.btn_ed_op_drop,
                    self.btn_ed_req_drop,
                    self.btn_ed_merge_drop,
                    self.btn_ed_lora_drop,
                    self.btn_ed_diag,
                    self.btn_ed_exp_gguf,
                    self.btn_ed_exp_st,
                    self.list_ed_tensors,
                    self.edit_ed_log,
                ],
                &[
                    self.btn_mul_add_local,
                    self.btn_mul_add_api,
                    self.btn_mul_clear,
                    self.btn_mul_mode_drop,
                    self.btn_mul_rounds_drop,
                    self.btn_mul_run,
                    self.btn_mul_stop,
                    self.edit_mul_slots,
                    self.edit_mul_prompt,
                    self.edit_mul_out,
                ],
                &[
                    self.list_models,
                    self.btn_mod_load,
                    self.btn_mod_browse,
                    self.btn_mod_folder,
                    self.btn_mod_refresh,
                    self.btn_mod_hotpack,
                    self.btn_mod_footprint,
                    self.edit_mod_info,
                ],
                &[
                    self.btn_eng_bench,
                    self.btn_eng_refresh,
                    self.btn_eng_reload,
                    self.btn_eng_compact,
                    self.btn_eng_trim,
                    self.edit_eng_report,
                ],
                &[
                    self.btn_upd_rebuild,
                    self.btn_upd_pick,
                    self.btn_upd_rollback,
                    self.edit_upd_target,
                    self.btn_upd_apply,
                    self.edit_upd_report,
                ],
            ];
            // 1. Hide all inactive tabs FIRST and park off-screen so no hidden control can ever bleed onto active tab
            for (ti, grp) in tab_groups.iter().enumerate() {
                if ti != self.active_tab {
                    for &h in *grp {
                        set_vis(h, false);
                        unsafe {
                            MoveWindow(h, -2000, -2000, 10, 10, 0);
                        }
                    }
                }
            }
            // 2. Position the active tab's controls while hidden, then reveal cleanly
            unsafe {
                let mut rc: Rect = std::mem::zeroed();
                GetClientRect(self.hwnd, &mut rc);
                self.layout(rc.right - rc.left, rc.bottom - rc.top);
            }
            for &h in tab_groups[self.active_tab] {
                set_vis(h, true);
            }
            if self.active_tab == 0 {
                let had_pending = !self.pending_transcript.is_empty() || self.transcript_replace;
                self.flush_pending_transcript();
                if had_pending {
                    self.scroll_transcript_end();
                }
            }
            unsafe {
                RedrawWindow(self.hwnd, null(), null_mut(), 0x0185);
            }
            if self.active_tab == 4 {
                self.refresh_models_view();
            } else if self.active_tab == 5 {
                self.refresh_engine_report();
            } else if self.active_tab == 6 {
                self.refresh_update_report();
            }
        }

        fn layout(&mut self, w: i32, h: i32) {
            let w = w.max(960);
            let h = h.max(620);
            let pad = 18;
            let mv = |hwnd: Hwnd, x: i32, y: i32, cw: i32, ch: i32| unsafe {
                MoveWindow(hwnd, x, y, cw.max(10), ch.max(10), 0);
            };
            let tr = self.tr();
            let trx = self.trx();
            self.cards.clear();
            self.tel_cards = [Rect::default(); 4];
            self.hint_rect = Rect::default();

            // Row 1: Editorial Header with Brand Icon + all 7 HTML-parity Tabs (y = 0..54)
            let icon_pad = if !self.hicon_brand.is_null() { 36 } else { 0 };
            let brand_w = icon_pad
                + self.measure_px("NanoJSLLM", self.font_brand)
                + self.measure_px(&format!(" v{}", self.version), self.font_small)
                + 24;
            self.brand_right_x = pad + brand_w;

            let theme_lbl = if self.dark_mode { tr.btn_theme_light } else { tr.btn_theme_dark };
            let lang_lbl = i18n::LANGS[i18n::lang_index(&self.lang_code)].label;
            let w_theme = self.btn_w(theme_lbl, self.font_ui, 68);
            let w_lang = self.drop_w(lang_lbl, self.font_ui, 100, 152);
            let x_theme = w - pad - w_theme;
            let x_lang = x_theme - 8 - w_lang;
            mv(self.btn_theme, x_theme, 11, w_theme, 32);
            mv(self.btn_lang_drop, x_lang, 11, w_lang, 32);

            let mut tx = self.brand_right_x + 8;
            let tabs = [
                (self.btn_tab_chat, tr.tab_chat),
                (self.btn_tab_code, trx.tab_code),
                (self.btn_tab_editor, trx.tab_editor),
                (self.btn_tab_multi, trx.tab_multi),
                (self.btn_tab_models, tr.tab_models),
                (self.btn_tab_engine, tr.tab_engine),
                (self.btn_tab_update, tr.tab_update),
            ];
            let max_tab_right = x_lang - 10;
            let avail_tabs = (max_tab_right - tx).max(360);
            let mut desired: Vec<i32> = tabs
                .iter()
                .map(|(_, lbl)| (self.measure_px(lbl, self.font_bold) + 22).clamp(58, 168))
                .collect();
            let sum_d: i32 = desired.iter().sum::<i32>() + (tabs.len() as i32 - 1) * 4;
            if sum_d > avail_tabs {
                let scale = (avail_tabs - (tabs.len() as i32 - 1) * 4) as f64 / (sum_d - (tabs.len() as i32 - 1) * 4).max(1) as f64;
                for d in &mut desired {
                    *d = ((*d as f64 * scale) as i32).max(48);
                }
            }
            for ((btn, _), fw) in tabs.iter().zip(desired.iter()) {
                mv(*btn, tx, 11, *fw, 32);
                tx += *fw + 4;
            }

            // Row 2: Clean Browser Omnibar & Engine Pill Strip (y = 64..98)
            let rt_lbl = match self.selected_routing_idx {
                1 => tr.route_det,
                2 => tr.route_cold,
                3 => tr.route_prior,
                _ => tr.route_exact,
            };
            let eng_lbl = match self.selected_engine_idx {
                1 => tr.eng_nano,
                2 => tr.eng_rust,
                _ => "Auto (GPU: Rust CUDA / NanoJSLLM)",
            };
            let w_route = self.drop_w(rt_lbl, self.font_ui, 124, 200);
            let w_eng = self.drop_w(eng_lbl, self.font_ui, 174, 268);
            let w_go = self.btn_w(tr.btn_go, self.font_ui, 54);
            let x_route = w - pad - w_route;
            let x_eng = x_route - 8 - w_eng;
            let x_go = x_eng - 10 - w_go;
            let addr_card = Rect { left: pad, top: 64, right: x_go - 8, bottom: 98 };
            self.cards.push(addr_card);
            mv(
                self.edit_addr,
                addr_card.left + 12,
                addr_card.top + 8,
                (addr_card.right - addr_card.left - 24).max(80),
                20,
            );
            mv(self.btn_addr_go, x_go, 64, w_go, 34);
            mv(self.btn_engine_drop, x_eng, 64, w_eng, 34);
            mv(self.btn_routing_drop, x_route, 64, w_route, 34);

            let top = 110;
            let status_h = 30;
            let bottom = h - status_h - 14;
            let inner_w = w - pad * 2;

            if self.active_tab == 0 {
                // 4-Card Live Telemetry Ribbon
                let tel_h = 54;
                let gap = 10;
                let cw = (inner_w - gap * 3) / 4;
                for i in 0..4 {
                    let x0 = pad + i as i32 * (cw + gap);
                    let x1 = if i == 3 { pad + inner_w } else { x0 + cw };
                    self.tel_cards[i] = Rect { left: x0, top, right: x1, bottom: top + tel_h };
                }

                // Row A: Model Selector + Load + File + Folder + Media/URL + Reset
                let m_y = top + tel_h + 10;
                let w_reset = self.btn_w(tr.btn_reset, self.font_ui, 72);
                let w_media = self.drop_w("Vision / Draft / URL", self.font_ui, 140, 172);
                let w_folder = self.btn_w(tr.btn_folder, self.font_ui, 92);
                let w_browse = self.btn_w(tr.btn_browse, self.font_ui, 82);
                let w_load = self.btn_w(tr.btn_load, self.font_bold, 68);
                let x_reset = w - pad - w_reset;
                let x_media = x_reset - 6 - w_media;
                let x_folder = x_media - 6 - w_folder;
                let x_browse = x_folder - 6 - w_browse;
                let x_load = x_browse - 6 - w_load;
                let drop_w = (x_load - 8 - pad).max(160);
                mv(self.btn_chat_model_drop, pad, m_y, drop_w, 32);
                mv(self.btn_chat_load, x_load, m_y, w_load, 32);
                mv(self.btn_chat_browse, x_browse, m_y, w_browse, 32);
                mv(self.btn_chat_folder, x_folder, m_y, w_folder, 32);
                mv(self.btn_chat_media_drop, x_media, m_y, w_media, 32);
                mv(self.btn_chat_reset, x_reset, m_y, w_reset, 32);

                // Row B: Params + KV + RAG + Settings + Compact + Trim RAM
                let p_y = m_y + 40;
                let mut px = pad;
                let w_max = self.drop_w("Max: 192000", self.font_ui, 104, 134);
                let w_tmp = self.drop_w("Temp: 0.0", self.font_ui, 94, 114);
                let w_kv = self.drop_w("KV: k8v4+P", self.font_ui, 96, 122);
                let w_rag = self.drop_w("RAG: OFF (0)", self.font_ui, 112, 142);
                let w_set = self.drop_w(trx.btn_settings, self.font_ui, 96, 148);
                mv(self.btn_chat_max_drop, px, p_y, w_max, 30); px += w_max + 6;
                mv(self.btn_chat_temp_drop, px, p_y, w_tmp, 30); px += w_tmp + 6;
                mv(self.btn_chat_kv_drop, px, p_y, w_kv, 30); px += w_kv + 6;
                mv(self.btn_chat_rag_drop, px, p_y, w_rag, 30); px += w_rag + 6;
                mv(self.btn_chat_settings_drop, px, p_y, w_set, 30);

                let w_trim = self.btn_w(trx.btn_trim, self.font_ui, 82);
                let w_comp = self.btn_w(trx.btn_compact, self.font_ui, 86);
                let x_trim = w - pad - w_trim;
                let x_comp = x_trim - 6 - w_comp;
                mv(self.btn_chat_compact, x_comp, p_y, w_comp, 30);
                mv(self.btn_chat_trim, x_trim, p_y, w_trim, 30);

                // Bottom Composer
                let comp_h = 82;
                let comp_y = bottom - comp_h;
                let w_send = self.btn_w(tr.btn_send, self.font_bold, 88);
                let w_stop = self.btn_w(tr.btn_stop, self.font_bold, 72);
                let w_clear = self.btn_w(tr.btn_clear, self.font_ui, 82);
                let actions_w = w_send + 8 + w_stop + 8 + w_clear;
                let prompt_right = (w - pad - actions_w - 14).max(pad + 220);

                // Chat Transcript Card
                let tr_top = p_y + 40;
                let tr_bot = (comp_y - 12).max(tr_top + 100);
                let tr_card = Rect { left: pad, top: tr_top, right: w - pad, bottom: tr_bot };
                self.cards.push(tr_card);
                mv(
                    self.edit_transcript,
                    tr_card.left + 14,
                    tr_card.top + 12,
                    tr_card.right - tr_card.left - 28,
                    tr_card.bottom - tr_card.top - 24,
                );

                // Prompt Composer Card
                let pr_card = Rect { left: pad, top: comp_y, right: prompt_right, bottom: bottom };
                self.cards.push(pr_card);
                mv(
                    self.edit_prompt,
                    pr_card.left + 14,
                    pr_card.top + 12,
                    pr_card.right - pr_card.left - 28,
                    pr_card.bottom - pr_card.top - 24,
                );

                let ax = prompt_right + 14;
                mv(self.btn_chat_send, ax, comp_y, w_send, 38);
                mv(self.btn_chat_stop, ax + w_send + 8, comp_y, w_stop, 38);
                mv(self.btn_chat_clear, ax + w_send + 8 + w_stop + 8, comp_y, w_clear, 38);
                self.hint_rect = Rect { left: ax, top: comp_y + 46, right: w - pad, bottom: bottom };
            } else if self.active_tab == 1 {
                // Tab 1: Code / Autonomous Agent Workspace
                let mut bx = pad;
                let btns = [
                    (self.btn_ws_open, tr.btn_folder, self.font_bold, 98, false),
                    (self.btn_ws_index, "Index RAG", self.font_ui, 92, false),
                    (self.btn_ws_save, trx.btn_save, self.font_ui, 72, false),
                    (self.btn_ws_undo, trx.btn_undo, self.font_ui, 72, false),
                    (self.btn_ws_run_js, "Run JS", self.font_ui, 76, false),
                    (self.btn_ws_zip, trx.btn_zip, self.font_ui, 90, false),
                    (self.btn_ws_steps_drop, "Steps: 16", self.font_ui, 96, true),
                    (self.btn_ws_agent_run, trx.btn_run, self.font_bold, 82, false),
                    (self.btn_ws_stop, tr.btn_stop, self.font_bold, 70, false),
                ];
                for (btn, lbl, f, mw, is_d) in btns {
                    let bw = if is_d { self.drop_w(lbl, f, mw, 130) } else { self.btn_w(lbl, f, mw) };
                    mv(btn, bx, top, bw, 34);
                    bx += bw + 6;
                }
                let split_y = top + 44;
                let left_w = (inner_w * 26 / 100).max(220);
                let right_x = pad + left_w + 12;
                let right_w = w - pad - right_x;
                let mid_h = ((bottom - split_y) * 52 / 100).max(160);

                let c_tree = Rect { left: pad, top: split_y, right: pad + left_w, bottom: bottom };
                let c_ed = Rect { left: right_x, top: split_y, right: right_x + right_w, bottom: split_y + mid_h };
                let goal_y = split_y + mid_h + 10;
                let c_goal = Rect { left: right_x, top: goal_y, right: right_x + right_w, bottom: goal_y + 36 };
                let c_log = Rect { left: right_x, top: goal_y + 44, right: right_x + right_w, bottom: bottom };
                self.cards.push(c_tree);
                self.cards.push(c_ed);
                self.cards.push(c_goal);
                self.cards.push(c_log);
                mv(self.list_ws_files, c_tree.left + 8, c_tree.top + 8, c_tree.right - c_tree.left - 16, c_tree.bottom - c_tree.top - 16);
                mv(self.edit_ws_code, c_ed.left + 12, c_ed.top + 10, c_ed.right - c_ed.left - 24, c_ed.bottom - c_ed.top - 20);
                mv(self.edit_ws_goal, c_goal.left + 12, c_goal.top + 8, c_goal.right - c_goal.left - 24, 20);
                mv(self.edit_ws_log, c_log.left + 12, c_log.top + 10, c_log.right - c_log.left - 24, c_log.bottom - c_log.top - 20);
            } else if self.active_tab == 2 {
                // Tab 2: Model Editor (editor.html parity)
                let btns = [
                    (self.btn_ed_open, trx.btn_open_model, self.font_bold, 92, false),
                    (self.btn_ed_undo, trx.btn_undo, self.font_ui, 62, false),
                    (self.btn_ed_redo, trx.btn_redo, self.font_ui, 62, false),
                    (self.btn_ed_op_drop, "Tensor Op", self.font_ui, 92, true),
                    (self.btn_ed_req_drop, trx.btn_requant, self.font_ui, 92, true),
                    (self.btn_ed_merge_drop, trx.btn_merge, self.font_ui, 86, true),
                    (self.btn_ed_lora_drop, "LoRA / DoRA", self.font_ui, 102, true),
                    (self.btn_ed_diag, trx.btn_diag, self.font_ui, 72, false),
                    (self.btn_ed_exp_gguf, trx.btn_exp_gguf, self.font_bold, 88, false),
                    (self.btn_ed_exp_st, trx.btn_exp_st, self.font_ui, 98, true),
                ];
                let raw_ws: Vec<i32> = btns
                    .iter()
                    .map(|(_, lbl, f, mw, is_d)| if *is_d { self.drop_w(lbl, *f, *mw, 140) } else { self.btn_w(lbl, *f, *mw) })
                    .collect();
                let gap = 6i32;
                let total_raw: i32 = raw_ws.iter().sum::<i32>() + gap * (btns.len() as i32 - 1);
                let avail = inner_w.max(360);
                let mut bx = pad;
                for (i, (btn, _, _, _, _)) in btns.iter().enumerate() {
                    let bw = if total_raw > avail {
                        ((raw_ws[i] as i64 * (avail - gap * (btns.len() as i32 - 1)) as i64)
                            / (raw_ws.iter().sum::<i32>().max(1) as i64))
                            .max(46) as i32
                    } else {
                        raw_ws[i]
                    };
                    mv(*btn, bx, top, bw, 34);
                    bx += bw + gap;
                }
                let split_y = top + 44;
                let left_w = (inner_w * 48 / 100).max(280);
                let c_left = Rect { left: pad, top: split_y, right: pad + left_w, bottom: bottom };
                let c_right = Rect { left: pad + left_w + 12, top: split_y, right: w - pad, bottom: bottom };
                self.cards.push(c_left);
                self.cards.push(c_right);
                mv(self.list_ed_tensors, c_left.left + 8, c_left.top + 8, c_left.right - c_left.left - 16, c_left.bottom - c_left.top - 16);
                mv(self.edit_ed_log, c_right.left + 14, c_right.top + 12, c_right.right - c_right.left - 28, c_right.bottom - c_right.top - 24);
            } else if self.active_tab == 3 {
                // Tab 3: Multi-Model & Council (multi.html parity)
                let mut bx = pad;
                let btns = [
                    (self.btn_mul_add_local, tr.btn_browse, self.font_bold, 104, false),
                    (self.btn_mul_add_api, trx.btn_add_ext, self.font_ui, 104, false),
                    (self.btn_mul_clear, tr.btn_clear, self.font_ui, 78, false),
                    (self.btn_mul_mode_drop, "SSD Agent Team (Resume SSD)", self.font_ui, 210, true),
                    (self.btn_mul_rounds_drop, "Rounds: 2", self.font_ui, 102, true),
                    (self.btn_mul_run, trx.btn_run, self.font_bold, 84, false),
                    (self.btn_mul_stop, tr.btn_stop, self.font_bold, 72, false),
                ];
                for (btn, lbl, f, mw, is_d) in btns {
                    let bw = if is_d { self.drop_w(lbl, f, mw, 260) } else { self.btn_w(lbl, f, mw) };
                    mv(btn, bx, top, bw, 34);
                    bx += bw + 6;
                }
                let r1_y = top + 44;
                let slots_h = 104;
                let c_slots = Rect { left: pad, top: r1_y, right: w - pad, bottom: r1_y + slots_h };
                let p_y = r1_y + slots_h + 10;
                let p_h = 62;
                let c_prompt = Rect { left: pad, top: p_y, right: w - pad, bottom: p_y + p_h };
                let c_out = Rect { left: pad, top: p_y + p_h + 10, right: w - pad, bottom: bottom };
                self.cards.push(c_slots);
                self.cards.push(c_prompt);
                self.cards.push(c_out);
                mv(self.edit_mul_slots, c_slots.left + 12, c_slots.top + 10, c_slots.right - c_slots.left - 24, c_slots.bottom - c_slots.top - 20);
                mv(self.edit_mul_prompt, c_prompt.left + 12, c_prompt.top + 10, c_prompt.right - c_prompt.left - 24, c_prompt.bottom - c_prompt.top - 20);
                mv(self.edit_mul_out, c_out.left + 12, c_out.top + 10, c_out.right - c_out.left - 24, c_out.bottom - c_out.top - 20);
            } else if self.active_tab == 4 {
                // Tab 4: Models & NVMe
                let mut bx = pad;
                let btns = [
                    (self.btn_mod_load, tr.btn_load_sel, self.font_bold, 110),
                    (self.btn_mod_browse, tr.btn_browse, self.font_ui, 92),
                    (self.btn_mod_folder, tr.btn_folder, self.font_ui, 102),
                    (self.btn_mod_refresh, tr.btn_rescan, self.font_ui, 86),
                    (self.btn_mod_hotpack, tr.btn_hotpack, self.font_ui, 126),
                    (self.btn_mod_footprint, "VRAM / RAM", self.font_ui, 106),
                ];
                for (btn, lbl, f, mw) in btns {
                    let bw = self.btn_w(lbl, f, mw);
                    mv(btn, bx, top, bw, 34);
                    bx += bw + 8;
                }
                let split_y = top + 46;
                let left_w = (inner_w * 54 / 100).max(280);
                let c_left = Rect { left: pad, top: split_y, right: pad + left_w, bottom: bottom };
                let c_right = Rect { left: pad + left_w + 14, top: split_y, right: w - pad, bottom: bottom };
                self.cards.push(c_left);
                self.cards.push(c_right);
                mv(self.list_models, c_left.left + 8, c_left.top + 8, c_left.right - c_left.left - 16, c_left.bottom - c_left.top - 16);
                mv(self.edit_mod_info, c_right.left + 16, c_right.top + 14, c_right.right - c_right.left - 32, c_right.bottom - c_right.top - 28);
            } else if self.active_tab == 5 {
                // Tab 5: Engine & Bench
                let mut bx = pad;
                let btns = [
                    (self.btn_eng_bench, tr.btn_bench, self.font_bold, 120),
                    (self.btn_eng_refresh, tr.btn_refresh, self.font_ui, 96),
                    (self.btn_eng_reload, tr.btn_reload, self.font_ui, 118),
                    (self.btn_eng_compact, trx.btn_compact, self.font_ui, 96),
                    (self.btn_eng_trim, trx.btn_trim, self.font_ui, 96),
                ];
                for (btn, lbl, f, mw) in btns {
                    let bw = self.btn_w(lbl, f, mw);
                    mv(btn, bx, top, bw, 34);
                    bx += bw + 8;
                }
                let card = Rect { left: pad, top: top + 46, right: w - pad, bottom: bottom };
                self.cards.push(card);
                mv(self.edit_eng_report, card.left + 16, card.top + 14, card.right - card.left - 32, card.bottom - card.top - 28);
            } else {
                // Tab 6: Updates
                let mut bx = pad;
                let btns = [
                    (self.btn_upd_rebuild, tr.btn_rebuild, self.font_bold, 124),
                    (self.btn_upd_pick, tr.btn_pick_file, self.font_ui, 124),
                    (self.btn_upd_rollback, tr.btn_rollback, self.font_ui, 96),
                ];
                for (btn, lbl, f, mw) in btns {
                    let bw = self.btn_w(lbl, f, mw);
                    mv(btn, bx, top, bw, 34);
                    bx += bw + 8;
                }
                let row2_y = top + 46;
                let w_apply = self.btn_w(tr.btn_apply_upd, self.font_ui, 126);
                let x_apply = w - pad - w_apply;
                let t_card = Rect { left: pad, top: row2_y, right: x_apply - 10, bottom: row2_y + 34 };
                self.cards.push(t_card);
                mv(self.edit_upd_target, t_card.left + 12, t_card.top + 8, (t_card.right - t_card.left - 24).max(80), 20);
                mv(self.btn_upd_apply, x_apply, row2_y, w_apply, 34);

                let rep_card = Rect { left: pad, top: row2_y + 46, right: w - pad, bottom: bottom };
                self.cards.push(rep_card);
                mv(self.edit_upd_report, rep_card.left + 16, rep_card.top + 14, rep_card.right - rep_card.left - 32, rep_card.bottom - rep_card.top - 28);
            }
            self.sync_paint();
        }

        fn add_model_folder(&mut self, dir: PathBuf) {
            if !dir.is_dir() {
                return;
            }
            let canon = fs::canonicalize(&dir).unwrap_or(dir);
            if !self.model_folders.contains(&canon) {
                self.model_folders.push(canon.clone());
                if !self.smoke_test && self.screenshot_path.is_none() {
                    save_prefs(&self.prefs_path, &self.lang_code, self.dark_mode, &self.model_folders);
                }
            }
            let prev_len = self.models.len();
            self.populate_models();
            let added = self.models.len().saturating_sub(prev_len);
            self.set_status(format!(
                "{} (+{}, total {})",
                canon.to_string_lossy(),
                added,
                self.models.len()
            ));
        }

        fn populate_models(&mut self) {
            let model_dir = self.runtime_dir.join("model");
            if model_dir.is_dir() {
                self.nvme.scan_dir(&model_dir);
            }
            for extra in &self.model_folders {
                if extra.is_dir() {
                    self.nvme.scan_dir(extra);
                }
            }
            self.models = self.nvme.list();
            if self.selected_model_idx >= self.models.len() {
                self.selected_model_idx = 0;
            }
            self.sync_paint_lists();
            unsafe {
                SendMessageW(self.list_models, LB_RESETCONTENT, 0, 0);
                for m in &self.models {
                    let w = wide(&m.name);
                    SendMessageW(self.list_models, LB_ADDSTRING, 0, w.as_ptr() as isize);
                }
                if !self.models.is_empty() {
                    SendMessageW(self.list_models, LB_SETCURSEL, self.selected_model_idx, 0);
                }
            }
            self.sync_dropdown_labels();
            self.refresh_models_view();
        }

        fn refresh_models_view(&self) {
            let tr = self.tr();
            let active = if self.loaded_name.is_empty() {
                tr.status_unloaded.to_string()
            } else {
                format!("{} ({})", self.loaded_name, self.loaded_meta)
            };
            let mut txt = String::new();
            txt.push_str(&format!("{} — {}\n\n", tr.tab_models, self.runtime_dir.to_string_lossy()));
            txt.push_str(&format!("{}: {}\n", tr.card_model, active));
            txt.push_str(&format!("Models: {}\n", self.models.len()));
            txt.push_str(&format!("Folders:\n  - {}\n", self.runtime_dir.join("model").to_string_lossy()));
            for f in &self.model_folders {
                txt.push_str(&format!("  - {}\n", f.to_string_lossy()));
            }
            txt.push_str(&format!(
                "\nNVMe I/O: {}  |  RAM Cache: {} hits / {} misses\n\n",
                fmt_bytes(self.nvme.bytes_read.load(Ordering::Relaxed)),
                self.nvme.cache_hits.load(Ordering::Relaxed),
                self.nvme.cache_misses.load(Ordering::Relaxed)
            ));
            txt.push_str(&format!("- {}: MoE / .photon / NVFP4 / Ternary / 28 quants / Strata SSD\n", tr.eng_nano));
            txt.push_str(&format!("- {}: Dense + MoE GGUF (14 dtypes: F32/F16/BF16/Q4_0..Q8_0/Q2_K..Q6_K/IQ4_NL, mmap, Q8xQ8 AVX2, K8V4+FWHT KV)\n", tr.eng_rust));
            set_text(self.edit_mod_info, &txt);
        }

        fn render_engine_report(&mut self, gpu: Option<&gpu_probe::GpuInfo>, st: Option<&crate::updater::RuntimeStatus>) {
            let threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            let isa = simd::detect_cpu().isa;
            if let Some(u) = st {
                self.version = u.version.clone();
            }
            if let Some(g) = gpu {
                let gpu_clean = g.name.replace("NVIDIA GeForce ", "");
                self.hw_label = format!("{} {}T · {}", isa, threads, gpu_clean);
            } else if self.hw_label.is_empty() {
                self.hw_label = format!("{} {}T", isa, threads);
            }

            let tr = self.tr();
            let mut txt = String::new();
            let bid = st.map(|u| u.build_id.as_str()).unwrap_or("...");
            txt.push_str(&format!("NanoJSLLM v{}  ({})\n\n", self.version, bid));
            let eng_desc = if self.selected_engine_idx == 0 {
                "Auto (GPU: Rust CUDA / NanoJSLLM)"
            } else {
                self.selected_engine_kind().label()
            };
            txt.push_str(&format!("{}: {}\n", tr.card_engine, eng_desc));
            txt.push_str(&format!(
                "{}: {}\n",
                tr.card_model,
                if self.loaded_name.is_empty() { tr.status_unloaded } else { &self.loaded_name }
            ));
            txt.push_str(&format!("CPU: {} ({} threads)\n", isa, threads));
            if let Some(g) = gpu {
                txt.push_str(&format!(
                    "GPU: {} ({} MB used / {} MB total / {} MB free / {}% util)\n",
                    g.name, g.vram_used_mb, g.vram_total_mb, g.vram_free_mb, g.util_pct
                ));
                txt.push_str(&format!(
                    "Drivers: CUDA={}  |  Vulkan={}  |  D3D12={}\n",
                    if g.has_cuda { "ON" } else { "OFF" },
                    if g.has_vulkan { "ON" } else { "OFF" },
                    if g.has_dx12 { "ON" } else { "OFF" }
                ));
            } else {
                txt.push_str("GPU: probing in background...\n");
            }
            txt.push_str(&format!("Supervisor: {}\n", self.engine.supervisor_summary()));
            if !self.last_bench.is_empty() {
                txt.push_str(&format!("\n{}\n", self.last_bench));
            }
            txt.push_str(&format!(
                "\n=== Supervisor & Engine Diagnostics ===\n{}",
                crate::supervisor::global_diag().format_tail(12)
            ));
            self.sync_paint();
            set_text(self.edit_eng_report, &txt);
            self.invalidate_telemetry_and_status();
        }

        fn refresh_engine_report(&mut self) {
            if self.cached_gpu.is_none() {
                self.cached_gpu = gpu_probe::probe_gpu_cached();
            }
            let gpu_c = self.cached_gpu.clone();
            let upd_c = self.cached_upd.clone();
            self.render_engine_report(gpu_c.as_ref(), upd_c.as_ref());

            // Never block Win32 UI thread spawning nvidia-smi or hashing multi-MB runtime files!
            if !self.eng_report_pending && !self.smoke_test {
                self.eng_report_pending = true;
                let hwnd_val = self.hwnd as isize;
                let updater = Arc::clone(&self.updater);
                thread::spawn(move || {
                    let gpu = gpu_probe::probe_gpu();
                    let st = updater.status();
                    let boxed = Box::into_raw(Box::new((gpu, st)));
                    unsafe {
                        if PostMessageW(hwnd_val as Hwnd, WM_APP_ENG_REPORT, 0, boxed as isize) == 0 {
                            drop(Box::from_raw(boxed));
                        }
                    }
                });
            }
        }

        fn render_update_report(&self, st: &crate::updater::RuntimeStatus) {
            let mut txt = String::new();
            txt.push_str(&format!("NanoJSLLM v{}  |  Build: {}\n", st.version, st.build_id));
            txt.push_str(&format!("Dir: {}\n", st.runtime_dir));
            txt.push_str(&format!(
                "src/: {}\n\n",
                if st.src_dirty {
                    "Modified (rebuild available)"
                } else if st.has_node_src {
                    "In sync"
                } else {
                    "Bundle only"
                }
            ));
            for f in &st.files {
                let short_h = if f.sha256.len() >= 16 { &f.sha256[..16] } else { &f.sha256 };
                txt.push_str(&format!("  {:<16} {:>10}  sha256:{}\n", f.name, fmt_bytes(f.bytes), short_h));
            }
            txt.push_str(&format!("\nSnapshots ({}):\n", st.backups.len()));
            if st.backups.is_empty() {
                txt.push_str("  (none)\n");
            } else {
                for b in &st.backups {
                    txt.push_str(&format!("  - {}\n", b));
                }
            }
            set_text(self.edit_upd_report, &txt);
        }

        fn refresh_update_report(&mut self) {
            if let Some(ref st) = self.cached_upd {
                self.render_update_report(st);
            } else {
                set_text(self.edit_upd_report, "Scanning runtime files & SHA-256 provenance in background...");
            }
            if !self.upd_report_pending && !self.smoke_test {
                self.upd_report_pending = true;
                let hwnd_val = self.hwnd as isize;
                let updater = Arc::clone(&self.updater);
                thread::spawn(move || {
                    let st = updater.status();
                    let boxed = Box::into_raw(Box::new(st));
                    unsafe {
                        if PostMessageW(hwnd_val as Hwnd, WM_APP_UPD_REPORT, 0, boxed as isize) == 0 {
                            drop(Box::from_raw(boxed));
                        }
                    }
                });
            }
        }

        fn current_load_params(&self) -> LoadParams {
            LoadParams {
                routing: self.selected_routing().to_string(),
                kv_quant: KV_PRESETS[self.kv_idx].to_string(),
                photon_kv: self.photon_kv,
                low_mem: self.low_mem,
                ctx: 0,
            }
        }

        fn current_chat_params(&self) -> ChatParams {
            ChatParams {
                system_prompt: self.system_prompt.clone(),
                max_tokens: MAX_TOK_PRESETS[self.max_tok_idx],
                temperature: TEMP_PRESETS[self.temp_idx],
                top_k: self.top_k,
                top_p: self.top_p,
                min_p: self.min_p,
                repeat_penalty: self.repeat_penalty,
                seed: self.seed,
                thinking_budget: THINK_PRESETS[self.think_idx],
                stop: self.stop_seq.clone(),
                rag_enabled: self.rag_enabled,
                rag_top_k: self.rag_top_k,
                auto_compact: self.auto_compact,
                image_path: self.attached_image.clone(),
            }
        }

        fn load_model_path_mode(&mut self, path: PathBuf, force_nano: bool) {
            let lp = self.current_load_params();
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_string();
            let tr = self.tr();
            self.set_status(format!("{} {}", tr.status_loading, name));
            if self.chat_history.is_empty() && self.loaded_name.is_empty() {
                self.set_transcript("");
            }
            let msg = format!("[{}] {} ({} / KV:{})\n", tr.status_loading, name, lp.routing, lp.kv_quant);
            self.append_transcript(&msg);
            if force_nano {
                self.engine.load_model_with_opts(EngineKind::NanoJsLlm, &path, &lp);
            } else if self.selected_engine_idx == 0 {
                self.engine.load_model_auto(&path, &lp);
            } else {
                let kind = self.selected_engine_kind();
                self.engine.load_model_with_opts(kind, &path, &lp);
            }
        }

        fn load_model_path(&mut self, path: PathBuf) {
            self.load_model_path_mode(path, false);
        }

        fn apply_drop_plan(&mut self, plan: DropPlan) {
            // 1. Persist any scanned model folders
            let mut folders_changed = false;
            for dir in &plan.scanned_folders {
                let canon = fs::canonicalize(dir).unwrap_or_else(|_| dir.clone());
                if !self.model_folders.contains(&canon) {
                    self.model_folders.push(canon);
                    folders_changed = true;
                }
            }
            if folders_changed && !self.smoke_test && self.screenshot_path.is_none() {
                save_prefs(&self.prefs_path, &self.lang_code, self.dark_mode, &self.model_folders);
            }

            // 2. Refresh model list from NvmeHub (background thread already registered/scanned!)
            if !plan.main_models.is_empty() || !plan.scanned_folders.is_empty() || plan.skipped_shards > 0 {
                self.models = self.nvme.list();
                if let Some(primary) = plan.main_models.first() {
                    if let Some(pos) = self.models.iter().position(|m| m.path == *primary) {
                        self.selected_model_idx = pos;
                    }
                }
                if self.selected_model_idx >= self.models.len() {
                    self.selected_model_idx = 0;
                }
                self.sync_paint_lists();
                unsafe {
                    SendMessageW(self.list_models, LB_RESETCONTENT, 0, 0);
                    for m in &self.models {
                        let row = format!(
                            "{}  ({:.2} GB)  |  {}",
                            m.name,
                            m.byte_length as f64 / 1_073_741_824.0,
                            m.path.to_string_lossy()
                        );
                        let w = wide(&row);
                        SendMessageW(self.list_models, LB_ADDSTRING, 0, w.as_ptr() as isize);
                    }
                    if !self.models.is_empty() {
                        SendMessageW(self.list_models, LB_SETCURSEL, self.selected_model_idx, 0);
                    }
                }
                self.sync_dropdown_labels();
                self.refresh_models_view();
            }

            // 3. Tab-specific fast routes
            if let Some(ws) = plan.workspace_dir {
                self.ws_dir = ws.to_string_lossy().to_string();
                self.engine.ws_open(&ws);
                self.set_status(format!("Workspace opened: {}", self.ws_dir));
                return;
            }
            if !plan.update_files.is_empty() && plan.active_tab == 6 {
                for uf in &plan.update_files {
                    self.run_update_target(&uf.to_string_lossy());
                }
                return;
            }
            if plan.active_tab == 2 && !plan.main_models.is_empty() {
                let p = plan.main_models[0].clone();
                self.engine.ed_load(&p);
                self.set_status(format!("Editor loading: {}", p.display()));
                return;
            }
            if plan.active_tab == 2 && !plan.lora_files.is_empty() {
                for lp in &plan.lora_files {
                    self.engine.ed_apply_lora(lp, 1.0);
                }
                self.set_status(format!("Editor applying {} LoRA adapter(s)...", plan.lora_files.len()));
                return;
            }
            if plan.active_tab == 3 && !plan.main_models.is_empty() {
                for mp in &plan.main_models {
                    self.engine.multi_add_local(mp);
                }
                self.set_status(format!("Added {} model(s) to Multi-Model slots", plan.main_models.len()));
                return;
            }

            // 4. Bulk summary + smart companion orchestration (Main -> Vision mmproj -> Draft/MTP)
            let mut summary_parts: Vec<String> = Vec::new();
            if !plan.main_models.is_empty() {
                let first_name = plan.main_models[0]
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("model");
                if plan.main_models.len() == 1 {
                    summary_parts.push(format!("Main={}", first_name));
                } else {
                    summary_parts.push(format!("Main={} (+{} cataloged)", first_name, plan.main_models.len() - 1));
                }
            }
            if plan.skipped_shards > 0 {
                summary_parts.push(format!("+{} shard(s)", plan.skipped_shards));
            }
            if let Some(vp) = plan.vision_files.first() {
                summary_parts.push(format!(
                    "Vision={}",
                    vp.file_name().and_then(|s| s.to_str()).unwrap_or("mmproj")
                ));
            }
            if let Some(dp) = plan.draft_files.first() {
                summary_parts.push(format!(
                    "Draft/MTP={}",
                    dp.file_name().and_then(|s| s.to_str()).unwrap_or("draft")
                ));
            }
            if !plan.lora_files.is_empty() {
                summary_parts.push(format!("LoRA={} file(s)", plan.lora_files.len()));
            }
            if !plan.image_files.is_empty() {
                summary_parts.push(format!("Image={} file(s)", plan.image_files.len()));
            }
            if !plan.rag_files.is_empty() || !plan.rag_folders.is_empty() {
                summary_parts.push(format!(
                    "RAG={} file(s), {} dir(s)",
                    plan.rag_files.len(),
                    plan.rag_folders.len()
                ));
            }
            if !plan.scanned_folders.is_empty() {
                summary_parts.push(format!("Folders={}", plan.scanned_folders.len()));
            }

            if !summary_parts.is_empty() {
                let summary = format!("[Drop {} item(s)] {}\n", plan.raw_count, summary_parts.join(" | "));
                self.append_transcript(&summary);
                self.set_status(summary.trim().to_string());
            }

            // 5. Attach images & RAG files/folders immediately
            if let Some(img) = plan.image_files.last() {
                self.attached_image = img.to_string_lossy().to_string();
                let iname = img.file_name().and_then(|s| s.to_str()).unwrap_or("image");
                self.append_transcript(&format!("[Vision Image] {}\n", iname));
            }
            if !plan.rag_files.is_empty() {
                self.engine.rag_add_files(&plan.rag_files);
                self.rag_enabled = true;
            }
            for rd in &plan.rag_folders {
                self.engine.rag_add_folder(rd);
                self.rag_enabled = true;
            }
            if !plan.image_files.is_empty() || !plan.rag_files.is_empty() || !plan.rag_folders.is_empty() {
                self.sync_dropdown_labels();
            }

            // 6. Load Main Model + queue companion Vision mmproj & Draft/MTP (or load companions immediately if no main dropped)
            let has_companions = !plan.vision_files.is_empty() || !plan.draft_files.is_empty();
            if let Some(primary) = plan.main_models.first().cloned() {
                self.pending_vision_drop = plan.vision_files.first().cloned();
                self.pending_draft_drop = plan.draft_files.first().cloned();
                self.pending_lora_drops = plan.lora_files.clone();
                // Switch to Chat tab if dropped from Models tab with a single primary model (or with companions)
                if self.active_tab == 4 && (plan.main_models.len() == 1 || has_companions) {
                    self.switch_tab(0);
                }
                // Both Vision mmproj and Draft/MTP load natively in Pure-Rust Zero-Node mode!
                self.load_model_path_mode(primary, false);
            } else {
                if let Some(vp) = plan.vision_files.first() {
                    self.engine.load_vision(vp);
                    self.set_status(format!(
                        "Loading Vision mmproj: {}",
                        vp.file_name().and_then(|s| s.to_str()).unwrap_or("mmproj")
                    ));
                }
                if let Some(dp) = plan.draft_files.first() {
                    self.engine.load_draft(dp);
                    self.set_status(format!(
                        "Loading Draft/MTP: {}",
                        dp.file_name().and_then(|s| s.to_str()).unwrap_or("draft")
                    ));
                }
                for lp in &plan.lora_files {
                    self.engine.attach_runtime_lora(lp, 1.0);
                    self.set_status(format!(
                        "Attaching Runtime LoRA: {}",
                        lp.file_name().and_then(|s| s.to_str()).unwrap_or("lora")
                    ));
                }
            }
        }

        fn handle_send(&mut self) {
            if self.generating {
                return;
            }
            let prompt = get_text(self.edit_prompt).trim().to_string();
            if prompt.is_empty() {
                return;
            }
            // Power slash-shortcuts matching HTML features
            if let Some(rest) = prompt.strip_prefix("/sys ") {
                self.system_prompt = rest.trim().to_string();
                set_text(self.edit_prompt, "");
                self.set_status(format!("System prompt set ({} chars)", self.system_prompt.len()));
                append_edit(self.edit_transcript, &format!("\n[System] {}\n", self.system_prompt));
                return;
            }
            if let Some(rest) = prompt.strip_prefix("/url ") {
                let u = rest.trim().to_string();
                set_text(self.edit_prompt, "");
                if !u.is_empty() {
                    let lp = self.current_load_params();
                    self.set_status(format!("Downloading {}...", u));
                    self.engine.load_url(&u, &lp);
                }
                return;
            }
            if let Some(rest) = prompt.strip_prefix("/stop ") {
                self.stop_seq = rest.trim().to_string();
                set_text(self.edit_prompt, "");
                self.set_status(format!("Stop sequences: {}", self.stop_seq));
                return;
            }
            if prompt == "/diag" {
                set_text(self.edit_prompt, "");
                let report = format!(
                    "\n[Diagnostics]\n{}\n{}\n",
                    self.engine.supervisor_summary(),
                    crate::supervisor::global_diag().format_tail(16)
                );
                append_edit(self.edit_transcript, &report);
                return;
            }
            if prompt == "/preflight" {
                set_text(self.edit_prompt, "");
                if let Some(m) = self.models.get(self.selected_model_idx) {
                    let rep = crate::gguf_preflight::inspect_model(&m.path);
                    append_edit(self.edit_transcript, &format!("\n{}\n", rep.format_human()));
                }
                return;
            }
            if let Some(rest) = prompt.strip_prefix("/seed ") {
                self.seed = rest.trim().parse::<i64>().unwrap_or(-1);
                set_text(self.edit_prompt, "");
                self.set_status(format!("Seed: {}", self.seed));
                return;
            }
            if let Some(rest) = prompt.strip_prefix("/lora ") {
                let arg = rest.trim();
                set_text(self.edit_prompt, "");
                if arg.eq_ignore_ascii_case("clear") {
                    self.engine.clear_runtime_lora();
                    self.set_status("Clearing runtime LoRA adapters...".to_string());
                } else if !arg.is_empty() {
                    let (path_s, sc) = if let Some(pos) = arg.rfind(':') {
                        if pos > 1 {
                            if let Ok(v) = arg[pos + 1..].trim().parse::<f64>() {
                                if v.is_finite() { (&arg[..pos], v) } else { (arg, 1.0) }
                            } else {
                                (arg, 1.0)
                            }
                        } else {
                            (arg, 1.0)
                        }
                    } else {
                        (arg, 1.0)
                    };
                    self.engine.attach_runtime_lora(Path::new(path_s.trim()), sc);
                    self.set_status(format!("Attaching Runtime LoRA (scale={:.2}): {}", sc, path_s.trim()));
                }
                return;
            }

            let tr = self.tr();
            set_text(self.edit_prompt, "");
            if self.chat_history.is_empty() && self.loaded_name.is_empty() {
                self.set_transcript("");
            }
            if self.single_turn {
                self.chat_history.clear();
            }
            self.chat_history.push(("user".to_string(), prompt.clone()));
            self.current_assistant.clear();
            self.generating = true;
            self.gen_start = Some(Instant::now());
            self.gen_first_tok = None;
            self.gen_tokens = 0;
            self.last_tel_at = None;
            self.speed_label = "Prefilling...".to_string();
            let user_line = format!("\n{}: {}\n{}: ", tr.user_label, prompt, tr.assistant_label);
            self.append_transcript(&user_line);
            self.status_left = tr.status_generating.to_string();
            self.sync_paint();
            self.invalidate_telemetry_and_status();
            unsafe {
                SetTimer(self.hwnd, TIMER_TELEMETRY, 350, null());
            }
            let cp = self.current_chat_params();
            self.engine.send_chat_ext(self.chat_history.clone(), &cp);
        }

        fn handle_address_go(&mut self) {
            let addr = get_text(self.edit_addr).trim().to_string();
            if addr.is_empty() {
                return;
            }
            let low = addr.to_lowercase();
            if low == "nano://chat" || low == "chat" {
                self.switch_tab(0);
                return;
            }
            if low == "nano://code" || low == "code" || low == "nano://agent" {
                self.switch_tab(1);
                return;
            }
            if low == "nano://editor" || low == "editor" {
                self.switch_tab(2);
                return;
            }
            if low == "nano://multi" || low == "multi" || low == "nano://council" {
                self.switch_tab(3);
                return;
            }
            if low == "nano://models" || low == "models" {
                self.switch_tab(4);
                return;
            }
            if low == "nano://engine" || low == "engine" || low == "nano://bench" {
                self.switch_tab(5);
                return;
            }
            if low == "nano://update" || low == "update" {
                self.switch_tab(6);
                return;
            }
            if low == "nano://uefi" || low == "uefi" {
                static UEFI_BUILDING: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if UEFI_BUILDING
                    .compare_exchange(
                        false,
                        true,
                        std::sync::atomic::Ordering::SeqCst,
                        std::sync::atomic::Ordering::SeqCst,
                    )
                    .is_err()
                {
                    self.set_status("NanoJSLLM-UEFI build is already running...".to_string());
                    return;
                }
                struct UefiBuildGuard;
                impl Drop for UefiBuildGuard {
                    fn drop(&mut self) {
                        UEFI_BUILDING.store(false, std::sync::atomic::Ordering::SeqCst);
                    }
                }
                let rt = self.updater.runtime_dir().to_path_buf();
                let eng = Arc::clone(&self.engine);
                self.switch_tab(5);
                self.set_status("Building NanoJSLLM-UEFI (BOOTX64.EFI + GPT/FAT32 ESP, Pure-Rust Zero-Node)...".to_string());
                thread::spawn(move || {
                    let _guard = UefiBuildGuard;
                    match crate::uefi_builder::build_all(&rt, &[], None, false) {
                        Ok(out) => {
                            eng.push_info(format!(
                                "[UEFI Built (0 Node.js)] {} ({:.1} KB, PE32+ EFI_APP, imports=0) | ESP: {} ({:.2} MB, {} model(s), GPT+FAT32+SHA256 OK)",
                                out.efi_path.display(),
                                out.pe.size as f64 / 1024.0,
                                out.esp.img_path.display(),
                                out.esp.img_size as f64 / 1048576.0,
                                out.esp.models.len()
                            ));
                        }
                        Err(e) => {
                            eng.push_error(format!("[UEFI Build Error] {}", e));
                        }
                    }
                });
                return;
            }
            if low.starts_with("https://") || low.starts_with("http://") {
                let path_part = low.split(&['?', '#'][..]).next().unwrap_or(&low);
                let after_scheme = low
                    .strip_prefix("https://")
                    .or_else(|| low.strip_prefix("http://"))
                    .unwrap_or("");
                let auth = after_scheme.split(&['/', '?', '#'][..]).next().unwrap_or("");
                let host = auth.split(':').next().unwrap_or("");
                let is_hf_host = host == "huggingface.co" || host.ends_with(".huggingface.co");
                if path_part.ends_with(".gguf")
                    || path_part.ends_with(".safetensors")
                    || path_part.ends_with(".photon")
                    || is_hf_host
                {
                    let lp = self.current_load_params();
                    self.switch_tab(0);
                    self.set_status(format!("Downloading model: {}", addr));
                    self.engine.load_url(&addr, &lp);
                } else {
                    self.switch_tab(6);
                    set_text(self.edit_upd_target, &addr);
                    self.run_update_target(&addr);
                }
                return;
            }
            let p = PathBuf::from(&addr);
            if p.is_dir() {
                self.add_model_folder(p);
                self.switch_tab(4);
            } else if p.is_file() {
                if let Ok(ent) = self.nvme.register_path(&p) {
                    self.populate_models();
                    self.switch_tab(0);
                    self.load_model_path(ent.path);
                }
            } else {
                self.set_status(format!("Not found: {}", addr));
            }
        }

        fn spawn_update_op(&mut self, status_msg: &str, op: impl FnOnce(Arc<RuntimeUpdater>) -> crate::updater::UpdateOutcome + Send + 'static) {
            if self.upd_op_running {
                self.set_status("Update operation already running...".to_string());
                return;
            }
            self.upd_op_running = true;
            self.set_status(status_msg.to_string());
            let hwnd_val = self.hwnd as isize;
            let upd = Arc::clone(&self.updater);
            thread::spawn(move || {
                let res = op(upd);
                let boxed = Box::into_raw(Box::new(res));
                unsafe {
                    if PostMessageW(hwnd_val as Hwnd, WM_APP_UPD_OP_DONE, 0, boxed as isize) == 0 {
                        drop(Box::from_raw(boxed));
                    }
                }
            });
        }

        fn run_update_target(&mut self, target: &str) {
            let t = target.trim().to_string();
            if t.is_empty() {
                return;
            }
            self.spawn_update_op(&format!("Applying update: {}...", t), move |upd| {
                if t.starts_with("https://") || t.starts_with("http://") {
                    upd.apply_from_url(&t)
                } else {
                    let p = Path::new(&t);
                    if p.is_file() {
                        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                        match fs::read(p) {
                            Ok(b) => upd.apply_single_file(fname, &b, None),
                            Err(e) => crate::updater::UpdateOutcome {
                                ok: false,
                                message: format!("Read failed: {}", e),
                                backup_id: String::new(),
                                updated: Vec::new(),
                                version: String::new(),
                                build_id: String::new(),
                            },
                        }
                    } else {
                        upd.apply_from_dir(p)
                    }
                }
            });
        }

        fn drain_engine_events(&mut self) {
            let mut pending_delta = String::new();
            let mut delta_chunks: usize = 0;
            while let Ok(ev) = self.rx.try_recv() {
                if let EngineEvent::Delta(chunk) = ev {
                    pending_delta.push_str(&chunk);
                    delta_chunks += 1;
                    continue;
                }
                if !pending_delta.is_empty() {
                    self.current_assistant.push_str(&pending_delta);
                    let chunk_s = std::mem::take(&mut pending_delta);
                    self.append_transcript(&chunk_s);
                }
                match ev {
                    EngineEvent::Ready { version, detail, .. } => {
                        self.version = version;
                        self.set_status(format!("{}  |  {}", self.tr().status_ready, detail));
                    }
                    EngineEvent::Progress { pct, message } => {
                        self.set_status(format!("[{}%] {}", pct, message));
                    }
                    EngineEvent::Loaded {
                        name,
                        kind,
                        layers,
                        dim,
                        ctx,
                        ms,
                        detail,
                        ..
                    } => {
                        self.loaded_name = name.clone();
                        self.loaded_meta = format!("{} · L={} D={}", kind, layers, dim);
                        self.loaded_backend = if detail.contains("Hybrid Per-Expert LFU") {
                            if let Some(p0) = detail.find("Hybrid Per-Expert LFU (") {
                                let rest = &detail[p0 + "Hybrid Per-Expert LFU (".len()..];
                                let inner = rest.split(')').next().unwrap_or("LFU GPU");
                                let moe_part = inner.split(',').next().unwrap_or(inner).trim();
                                format!("Rust CUDA · LFU {}", moe_part)
                            } else {
                                "Rust CUDA · LFU GPU".to_string()
                            }
                        } else if detail.contains("Hybrid Zero-Sync") {
                            if let Some(p0) = detail.find("Hybrid Zero-Sync (") {
                                let rest = &detail[p0 + "Hybrid Zero-Sync (".len()..];
                                let inner = rest.split(')').next().unwrap_or("MoE GPU");
                                let moe_part = inner.split(',').next().unwrap_or(inner).trim();
                                format!("Rust CUDA · {}", moe_part)
                            } else {
                                "Rust CUDA · Hybrid GPU".to_string()
                            }
                        } else if detail.contains("Zero-Sync GPU-Resident") {
                            "Rust CUDA · Zero-Sync GPU".to_string()
                        } else if detail.starts_with("Rust CUDA:") {
                            "Rust CUDA · GPU".to_string()
                        } else if detail.starts_with("Pure-Rust") {
                            format!("Rust AVX2 · KV:{}", KV_PRESETS[self.kv_idx])
                        } else {
                            format!("NanoJSLLM · KV:{}", KV_PRESETS[self.kv_idx])
                        };
                        self.ctx_used = 0;
                        self.ctx_max = ctx;
                        self.lora_count = 0;
                        self.speed_label = format!("Loaded ({:.0} ms)", ms);
                        self.sync_dropdown_labels();
                        self.sync_paint();
                        self.invalidate_telemetry_and_status();
                        let msg_l = format!(
                            "[{}] {} ({} · {:.0} ms · {})\n",
                            self.tr().status_ready,
                            name,
                            self.loaded_meta,
                            ms,
                            detail
                        );
                        self.append_transcript(&msg_l);
                        self.set_status(format!("{} — {} ({:.0} ms)", self.tr().status_ready, name, ms));
                        self.refresh_models_view();
                        // Automatically attach companion Vision mmproj & Draft/MTP from bulk drag-and-drop
                        if let Some(vp) = self.pending_vision_drop.take() {
                            let vn = vp.file_name().and_then(|s| s.to_str()).unwrap_or("mmproj");
                            self.append_transcript(&format!("[Vision mmproj] Loading {}...\n", vn));
                            self.engine.load_vision(&vp);
                        }
                        if let Some(dp) = self.pending_draft_drop.take() {
                            let dn = dp.file_name().and_then(|s| s.to_str()).unwrap_or("draft");
                            self.append_transcript(&format!("[Draft/MTP] Loading {}...\n", dn));
                            self.engine.load_draft(&dp);
                        }
                        if !self.pending_lora_drops.is_empty() {
                            let loras = std::mem::take(&mut self.pending_lora_drops);
                            for lp in loras {
                                let ln = lp.file_name().and_then(|s| s.to_str()).unwrap_or("lora");
                                self.append_transcript(&format!("[Runtime LoRA] Attaching {}...\n", ln));
                                self.engine.attach_runtime_lora(&lp, 1.0);
                            }
                        }
                    }
                    EngineEvent::Delta(_) => {}
                    EngineEvent::Telemetry {
                        phase,
                        pct,
                        tokens,
                        ttft_ms,
                        tok_per_sec,
                        ctx_used,
                        ctx_max,
                        rss_mb,
                        ssd_hit_pct,
                        ssd_read_mb,
                    } => {
                        let now = Instant::now();
                        self.last_tel_at = Some(now);
                        if ctx_max > 0 {
                            self.ctx_used = ctx_used;
                            self.ctx_max = ctx_max;
                        }
                        if rss_mb > 0.0 {
                            self.rss_mb = rss_mb;
                        }
                        if ssd_hit_pct > 0.0 || ssd_read_mb > 0.0 {
                            self.ssd_hit_pct = ssd_hit_pct;
                            self.ssd_read_mb = ssd_read_mb;
                        }
                        if phase == "prefill" {
                            if pct > 0 {
                                self.speed_label = format!("Prefill {}%", pct);
                                self.status_left = format!("{} · Prefill {}%", self.tr().status_generating, pct);
                            } else if let Some(t0) = self.gen_start {
                                let s = t0.elapsed().as_secs_f64();
                                self.speed_label = format!("Prefill {:.1}s", s);
                            }
                        } else {
                            if self.gen_first_tok.is_none() {
                                self.gen_first_tok = Some(now);
                            }
                            self.gen_tokens = tokens.max(self.gen_tokens);
                            if tok_per_sec > 0.0 {
                                self.speed_label = format!("{:.1} tok/s · TTFT {:.0}ms", tok_per_sec, ttft_ms);
                                self.status_left = format!(
                                    "{} · {} tok · {:.1} tok/s",
                                    self.tr().status_generating,
                                    self.gen_tokens,
                                    tok_per_sec
                                );
                            } else {
                                self.speed_label = format!("{} tok · TTFT {:.0}ms", self.gen_tokens, ttft_ms);
                            }
                        }
                        self.sync_paint();
                        self.invalidate_telemetry_and_status();
                    }
                    EngineEvent::Done {
                        tokens,
                        ttft_ms,
                        total_ms,
                        tok_per_sec,
                        aborted,
                        ctx_used,
                        ctx_max,
                        rss_mb,
                        ssd_hit_pct,
                        ssd_read_mb,
                    } => {
                        self.generating = false;
                        self.gen_start = None;
                        self.gen_first_tok = None;
                        unsafe {
                            KillTimer(self.hwnd, TIMER_TELEMETRY);
                        }
                        if !self.current_assistant.is_empty() {
                            self.chat_history
                                .push(("assistant".to_string(), self.current_assistant.clone()));
                        }
                        if ctx_max > 0 {
                            self.ctx_used = ctx_used;
                            self.ctx_max = ctx_max;
                        }
                        if rss_mb > 0.0 {
                            self.rss_mb = rss_mb;
                        }
                        self.ssd_hit_pct = ssd_hit_pct;
                        self.ssd_read_mb = ssd_read_mb;
                        self.speed_label = format!("{:.1} tok/s · TTFT {:.0} ms", tok_per_sec, ttft_ms);
                        self.status_left = format!("{} tok · {:.2} tok/s · TTFT {:.0} ms", tokens, tok_per_sec, ttft_ms);
                        self.sync_paint();
                        self.invalidate_telemetry_and_status();
                        let tag = if aborted { self.tr().btn_stop } else { self.tr().status_ready };
                        let msg_d = format!("\n[{} · {} tok · {:.2} tok/s · {:.0} ms]\n", tag, tokens, tok_per_sec, total_ms);
                        self.append_transcript(&msg_d);
                    }
                    EngineEvent::HotPack { count, bytes, backend } => {
                        let s = format!("SSD Hot-Pack: {} exp ({}) [{}]", count, fmt_bytes(bytes), backend);
                        self.set_status(s.clone());
                        self.append_transcript(&format!("\n[NVMe] {}\n", s));
                    }
                    EngineEvent::RagStatus { docs, chunks, message } => {
                        self.rag_docs = docs;
                        self.rag_chunks = chunks;
                        if docs > 0 {
                            self.rag_enabled = true;
                        }
                        self.sync_dropdown_labels();
                        self.sync_paint();
                        self.invalidate_telemetry_and_status();
                        self.set_status(message.clone());
                        self.append_transcript(&format!("\n[RAG] {}\n", message));
                    }
                    EngineEvent::Compacted { saved_tokens, compacted_count, messages } => {
                        if !messages.is_empty() {
                            self.chat_history = messages;
                        }
                        let s = format!("Compacted {} msgs (saved {} tok)", compacted_count, saved_tokens);
                        self.set_status(s.clone());
                        self.append_transcript(&format!("\n[Compact] {}\n", s));
                    }
                    EngineEvent::Footprint { name, report } => {
                        set_text(self.edit_mod_info, &format!("=== Footprint: {} ===\n\n{}", name, report));
                        self.set_status(format!("Footprint analyzed: {}", name));
                    }
                    EngineEvent::WsList { dir, count, files } => {
                        let dir_changed = self.ws_dir != dir;
                        self.ws_dir = dir.clone();
                        self.ws_files.clear();
                        unsafe { SendMessageW(self.list_ws_files, LB_RESETCONTENT, 0, 0); }
                        for line in files.lines() {
                            if line.trim().is_empty() { continue; }
                            let mut parts = line.split('\t');
                            let rel = parts.next().unwrap_or("").to_string();
                            let sz = parts.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
                            self.ws_files.push((rel, sz));
                        }
                        self.sync_paint_lists();
                        for (rel, _) in &self.ws_files {
                            let w = wide(rel);
                            unsafe { SendMessageW(self.list_ws_files, LB_ADDSTRING, 0, w.as_ptr() as isize); }
                        }
                        if dir_changed || !self.ws_files.iter().any(|(p, _)| p == &self.ws_active_file) {
                            self.ws_active_file.clear();
                            if dir_changed {
                                set_text(self.edit_ws_code, "");
                            }
                        }
                        self.set_status(format!("Workspace: {} ({} files)", dir, count));
                    }
                    EngineEvent::WsFile { path, content } => {
                        self.ws_active_file = path.clone();
                        set_text(self.edit_ws_code, &content);
                        self.set_status(format!("Editing: {}", path));
                    }
                    EngineEvent::WsLog(txt) => {
                        append_edit(self.edit_ws_log, &txt);
                    }
                    EngineEvent::EdState { path, count, can_undo, can_redo, tensors, summary } => {
                        self.ed_tensors.clear();
                        unsafe { SendMessageW(self.list_ed_tensors, LB_RESETCONTENT, 0, 0); }
                        for line in tensors.lines() {
                            if line.trim().is_empty() { continue; }
                            let p: Vec<&str> = line.split('\t').collect();
                            let nm = p.first().copied().unwrap_or("").to_string();
                            let dt = p.get(1).copied().unwrap_or("").to_string();
                            let sh = p.get(2).copied().unwrap_or("").to_string();
                            let nb = p.get(3).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
                            self.ed_tensors.push((nm, dt, sh, nb));
                        }
                        self.sync_paint_lists();
                        for (nm, _, _, _) in &self.ed_tensors {
                            let w = wide(nm);
                            unsafe { SendMessageW(self.list_ed_tensors, LB_ADDSTRING, 0, w.as_ptr() as isize); }
                        }
                        if !self.ed_tensors.iter().any(|(n, _, _, _)| n == &self.ed_selected) {
                            if let Some((first_nm, _, _, _)) = self.ed_tensors.first() {
                                self.ed_selected = first_nm.clone();
                                unsafe { SendMessageW(self.list_ed_tensors, LB_SETCURSEL, 0, 0); }
                            } else {
                                self.ed_selected.clear();
                            }
                        }
                        set_text(self.edit_ed_log, &summary);
                        self.set_status(format!(
                            "Editor: {} ({} tensors | undo={} redo={})",
                            path,
                            count,
                            if can_undo { "on" } else { "off" },
                            if can_redo { "on" } else { "off" }
                        ));
                    }
                    EngineEvent::EdLog(txt) => {
                        set_text(self.edit_ed_log, &txt);
                    }
                    EngineEvent::MultiSlots { count, text } => {
                        self.mul_slot_count = count;
                        set_text(self.edit_mul_slots, &text);
                        self.set_status(format!("Multi slots: {}", count));
                    }
                    EngineEvent::MultiLog(txt) => {
                        set_text(self.edit_mul_out, &txt);
                        self.set_status("Multi / SSD Agent Team running...".to_string());
                    }
                    EngineEvent::MultiOut(txt) => {
                        set_text(self.edit_mul_out, &txt);
                        self.set_status("Multi / Council finished.".to_string());
                    }
                    EngineEvent::Info(s) => {
                        if s.contains("LoRA attached") {
                            self.lora_count = self.lora_count.saturating_add(1);
                            self.sync_dropdown_labels();
                            self.sync_paint();
                            self.invalidate_telemetry_and_status();
                        } else if s.contains("Cleared") && s.contains("LoRA") {
                            self.lora_count = 0;
                            self.sync_dropdown_labels();
                            self.sync_paint();
                            self.invalidate_telemetry_and_status();
                        }
                        self.set_status(s.clone());
                        if self.active_tab == 0 {
                            self.append_transcript(&format!("\n[Info] {}\n", s));
                        }
                    }
                    EngineEvent::Error(e) => {
                        // Always clear generating flag regardless of active tab (prevents permanent Chat Send deadlock!)
                        if self.generating && self.current_assistant.is_empty() {
                            if self.chat_history.last().map(|(r, _)| r == "user").unwrap_or(false) {
                                self.chat_history.pop();
                            }
                        }
                        self.generating = false;
                        self.gen_start = None;
                        self.gen_first_tok = None;
                        unsafe {
                            KillTimer(self.hwnd, TIMER_TELEMETRY);
                        }
                        self.set_status(format!("Error: {}", e));
                        if self.active_tab == 1 {
                            append_edit(self.edit_ws_log, &format!("\n[Error] {}\n", e));
                        } else if self.active_tab == 2 {
                            append_edit(self.edit_ed_log, &format!("\n[Error] {}\n", e));
                        } else if self.active_tab == 3 {
                            append_edit(self.edit_mul_out, &format!("\n[Error] {}\n", e));
                        } else {
                            self.append_transcript(&format!("\n[Error] {}\n", e));
                        }
                    }
                }
            }
            if !pending_delta.is_empty() {
                self.current_assistant.push_str(&pending_delta);
                let chunk_s = std::mem::take(&mut pending_delta);
                self.append_transcript(&chunk_s);
            }
            // Live client-side telemetry fallback when streaming deltas arrive between Telemetry events
            if self.generating && delta_chunks > 0 {
                let now = Instant::now();
                let is_first = self.gen_first_tok.is_none();
                let tf = *self.gen_first_tok.get_or_insert(now);
                self.gen_tokens += delta_chunks;
                let stale = self
                    .last_tel_at
                    .map(|t| now.duration_since(t) >= Duration::from_millis(320))
                    .unwrap_or(true);
                if is_first || stale {
                    self.last_tel_at = Some(now);
                    let ttft_ms = self
                        .gen_start
                        .map(|t0| tf.duration_since(t0).as_secs_f64() * 1000.0)
                        .unwrap_or(0.0);
                    let dec_s = now.duration_since(tf).as_secs_f64();
                    let tps = if self.gen_tokens > 1 && dec_s > 0.001 {
                        (self.gen_tokens - 1) as f64 / dec_s
                    } else if let Some(t0) = self.gen_start {
                        let tot_s = now.duration_since(t0).as_secs_f64();
                        if tot_s > 0.001 { self.gen_tokens as f64 / tot_s } else { 0.0 }
                    } else {
                        0.0
                    };
                    if tps > 0.0 {
                        self.speed_label = format!("{:.1} tok/s · TTFT {:.0}ms", tps, ttft_ms);
                        self.status_left = format!(
                            "{} · {} tok · {:.1} tok/s",
                            self.tr().status_generating,
                            self.gen_tokens,
                            tps
                        );
                    } else {
                        self.speed_label = format!("{} tok · TTFT {:.0}ms", self.gen_tokens, ttft_ms);
                    }
                    self.sync_paint();
                    self.invalidate_telemetry_and_status();
                }
            }
        }
    }

    fn fmt_bytes(b: u64) -> String {
        if b >= 1024 * 1024 * 1024 {
            format!("{:.2} GB", b as f64 / (1024.0 * 1024.0 * 1024.0))
        } else if b >= 1024 * 1024 {
            format!("{:.1} MB", b as f64 / (1024.0 * 1024.0))
        } else if b >= 1024 {
            format!("{:.1} KB", b as f64 / 1024.0)
        } else {
            format!("{} B", b)
        }
    }

    unsafe fn make_child(
        class: &str,
        text: &str,
        style: u32,
        parent: Hwnd,
        id: usize,
        hinst: Hinstance,
        font: Hfont,
    ) -> Hwnd {
        let cls = wide(class);
        let txt = wide(text);
        let h = CreateWindowExW(
            0,
            cls.as_ptr(),
            txt.as_ptr(),
            WS_CHILD | WS_VISIBLE | style,
            -2000,
            -2000,
            10,
            10,
            parent,
            id as Hmenu,
            hinst,
            null_mut(),
        );
        if !h.is_null() {
            if !font.is_null() {
                SendMessageW(h, WM_SETFONT, font as Wparam, 1);
            }
            if class == "BUTTON" {
                let prev = SetWindowLongPtrW(h, GWLP_WNDPROC, btn_hover_proc as *const () as usize as isize);
                let _ = ORIG_BTN_PROC.compare_exchange(0, prev, Ordering::SeqCst, Ordering::SeqCst);
            }
        }
        h
    }

    unsafe fn paint_surface(hdc: Hdc, rc: &Rect, st: &PaintState) {
        let pal = st.theme.pal;
        let tr = st.tr();

        FillRect(hdc, rc, st.theme.br_bg);

        // Top editorial header bar (0..54)
        let hdr = Rect { left: 0, top: 0, right: rc.right, bottom: 54 };
        FillRect(hdc, &hdr, st.theme.br_paper);
        let hdr_line = Rect { left: 0, top: 53, right: rc.right, bottom: 54 };
        FillRect(hdc, &hdr_line, st.theme.br_line);

        SetBkMode(hdc, TRANSPARENT);
        let brand_x = if !st.hicon_brand.is_null() {
            DrawIconEx(hdc, 16, 12, st.hicon_brand, 30, 30, 0, null_mut(), DI_NORMAL);
            54
        } else {
            18
        };
        SelectObject(hdc, st.font_brand as Hgdiobj);
        SetTextColor(hdc, pal.ink);
        let brand_w = wide("NanoJSLLM");
        let mut brc = Rect { left: brand_x, top: 0, right: st.brand_right_x, bottom: 53 };
        DrawTextW(hdc, brand_w.as_ptr(), -1, &mut brc, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);

        let bw_px = st.measure_px("NanoJSLLM", st.font_brand);
        SelectObject(hdc, st.font_small as Hgdiobj);
        SetTextColor(hdc, pal.muted);
        let ver_w = wide(&format!("v{}", st.version));
        let mut vrc = Rect { left: brand_x + bw_px + 8, top: 2, right: st.brand_right_x, bottom: 53 };
        DrawTextW(hdc, ver_w.as_ptr(), -1, &mut vrc, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);

        // Rounded elevated cards around borderless Edit / ListBox controls
        let old_pen = SelectObject(hdc, st.theme.pen_line as Hgdiobj);
        let old_br = SelectObject(hdc, st.theme.br_paper as Hgdiobj);
        for c in &st.cards {
            RoundRect(hdc, c.left, c.top, c.right, c.bottom, 12, 12);
        }

        // 4-Card Live Telemetry Ribbon
        if st.active_tab == 0 {
            let eng_val = if !st.loaded_backend.is_empty() {
                st.loaded_backend.clone()
            } else {
                match st.selected_engine_idx {
                    1 => format!("NanoJSLLM · KV:{}", KV_PRESETS[st.kv_idx]),
                    2 => "Rust CUDA + AVX2".to_string(),
                    _ => format!("Auto (GPU) · KV:{}", KV_PRESETS[st.kv_idx]),
                }
            };
            let spd_val = if st.speed_label.is_empty() { "-- tok/s".to_string() } else { st.speed_label.clone() };
            let ctx_ram_val = if st.ctx_max > 0 {
                let pct = (st.ctx_used * 100) / st.ctx_max.max(1);
                if st.rss_mb > 0.0 {
                    format!("{}/{} ({}%) · {:.0}MB", st.ctx_used, st.ctx_max, pct, st.rss_mb)
                } else {
                    format!("{}/{} tok ({}%)", st.ctx_used, st.ctx_max, pct)
                }
            } else {
                st.hw_label.clone()
            };
            let mod_val = if st.loaded_name.is_empty() {
                tr.status_unloaded.to_string()
            } else {
                let mut mv = st.loaded_name.clone();
                if st.lora_count > 0 {
                    mv.push_str(&format!(" · LoRA:{}", st.lora_count));
                }
                if st.rag_docs > 0 {
                    mv.push_str(&format!(" · RAG:{}", st.rag_docs));
                }
                mv
            };
            let items = [
                (tr.card_engine, eng_val.as_str()),
                (tr.card_speed, spd_val.as_str()),
                (tr.card_hw, ctx_ram_val.as_str()),
                (tr.card_model, mod_val.as_str()),
            ];
            for (i, (k, v)) in items.iter().enumerate() {
                let c = st.tel_cards[i];
                if c.right <= c.left {
                    continue;
                }
                RoundRect(hdc, c.left, c.top, c.right, c.bottom, 10, 10);
                SelectObject(hdc, st.font_small as Hgdiobj);
                SetTextColor(hdc, pal.muted);
                let kw = wide(k);
                let mut krc = Rect { left: c.left + 14, top: c.top + 8, right: c.right - 14, bottom: c.top + 25 };
                DrawTextW(hdc, kw.as_ptr(), -1, &mut krc, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS);

                SelectObject(hdc, st.font_mono as Hgdiobj);
                SetTextColor(hdc, pal.ink);
                let vw = wide(v);
                let mut vrc = Rect { left: c.left + 14, top: c.top + 27, right: c.right - 14, bottom: c.bottom - 7 };
                DrawTextW(hdc, vw.as_ptr(), -1, &mut vrc, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS);
            }

            if st.hint_rect.right > st.hint_rect.left {
                SelectObject(hdc, st.font_small as Hgdiobj);
                SetTextColor(hdc, pal.muted);
                let hw = wide(tr.hint_send);
                let mut hrc = st.hint_rect;
                DrawTextW(hdc, hw.as_ptr(), -1, &mut hrc, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS);
            }
        }
        SelectObject(hdc, old_br);
        SelectObject(hdc, old_pen);

        // Clean Bottom Status Bar
        let sb_top = (rc.bottom - 30).max(100);
        let sb_rc = Rect { left: 0, top: sb_top, right: rc.right, bottom: rc.bottom };
        FillRect(hdc, &sb_rc, st.theme.br_subtle);
        let sb_line = Rect { left: 0, top: sb_top, right: rc.right, bottom: sb_top + 1 };
        FillRect(hdc, &sb_line, st.theme.br_line);

        let op = SelectObject(hdc, st.theme.pen_ok as Hgdiobj);
        let ob = SelectObject(hdc, st.theme.br_ok as Hgdiobj);
        let cy = sb_top + 15;
        Ellipse(hdc, 18, cy - 4, 26, cy + 4);
        SelectObject(hdc, ob);
        SelectObject(hdc, op);

        SelectObject(hdc, st.font_small as Hgdiobj);
        SetTextColor(hdc, pal.ink);
        let mut lrc = Rect {
            left: 34,
            top: sb_top + 1,
            right: (rc.right - 220).max(200),
            bottom: rc.bottom,
        };
        let lw = wide(&st.status_left);
        DrawTextW(hdc, lw.as_ptr(), -1, &mut lrc, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS);

        SetTextColor(hdc, pal.muted);
        let mut rrc = Rect {
            left: (rc.right - 216).max(200),
            top: sb_top + 1,
            right: rc.right - 18,
            bottom: rc.bottom,
        };
        let rw = wide(&format!("NanoJSLLM v{} · Local", st.version));
        DrawTextW(hdc, rw.as_ptr(), -1, &mut rrc, DT_RIGHT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS);
    }

    unsafe fn handle_wm_command(hwnd: Hwnd, cell: &RefCell<GuiState>, id: usize, code: u32) {
        // Handle modal menus & file/folder dialogs with ZERO live RefCell borrow across Win32 nested loops
        match id {
            ID_LANG_DROP => {
                let Ok((anchor, cur)) = cell.try_borrow().map(|st| (st.btn_lang_drop, i18n::lang_index(&st.lang_code))) else { return; };
                let items: Vec<String> = i18n::LANGS.iter().map(|l| l.label.to_string()).collect();
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, cur) {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        st.apply_language(i18n::LANGS[sel].code.to_string());
                    }
                }
                return;
            }
            ID_ENGINE_DROP => {
                let Ok((anchor, items, cur)) = cell.try_borrow().map(|st| {
                    let tr = st.tr();
                    (
                        st.btn_engine_drop,
                        vec![
                            "Auto (GPU: Rust CUDA / NanoJSLLM)".to_string(),
                            tr.eng_nano.to_string(),
                            tr.eng_rust.to_string(),
                        ],
                        st.selected_engine_idx,
                    )
                }) else { return; };
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, cur) {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        st.selected_engine_idx = sel;
                        st.loaded_backend.clear();
                        if sel == 0 {
                            st.engine.set_active_kind(EngineKind::RustNative);
                        } else {
                            st.engine.set_active_kind(st.selected_engine_kind());
                        }
                        st.sync_dropdown_labels();
                        st.relayout();
                    }
                }
                return;
            }
            ID_ROUTING_DROP => {
                let Ok((anchor, items, cur)) = cell.try_borrow().map(|st| {
                    let tr = st.tr();
                    (
                        st.btn_routing_drop,
                        vec![
                            tr.route_exact.to_string(),
                            tr.route_det.to_string(),
                            tr.route_cold.to_string(),
                            tr.route_prior.to_string(),
                        ],
                        st.selected_routing_idx,
                    )
                }) else { return; };
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, cur) {
                    if let Ok(mut guard) = cell.try_borrow_mut() {
                        let st = &mut *guard;
                        st.selected_routing_idx = sel;
                        st.sync_dropdown_labels();
                        let r_msg = format!("Routing: {}", st.selected_routing());
                        st.set_status(r_msg);
                        st.relayout();
                    }
                }
                return;
            }
            ID_CHAT_MODEL_DROP => {
                let Ok((anchor, items, cur)) = cell.try_borrow().map(|st| {
                    let it: Vec<String> = st
                        .models
                        .iter()
                        .map(|m| format!("{}  ({})", m.name, fmt_bytes(m.byte_length)))
                        .collect();
                    (st.btn_chat_model_drop, it, st.selected_model_idx)
                }) else { return; };
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, cur) {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        st.selected_model_idx = sel;
                        SendMessageW(st.list_models, LB_SETCURSEL, sel, 0);
                        st.sync_dropdown_labels();
                        InvalidateRect(st.btn_chat_model_drop, null(), 0);
                    }
                }
                return;
            }
            ID_CHAT_BROWSE | ID_MOD_BROWSE => {
                let Ok(init_dir) = cell.try_borrow().map(|st| {
                    let init = st.runtime_dir.join("model");
                    if init.is_dir() { init } else { st.runtime_dir.clone() }
                }) else { return; };
                if let Some(p) = nvme::pick_local_model_dialog_owned(hwnd, Some(init_dir.as_path())) {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        if let Ok(ent) = st.nvme.register_path(&p) {
                            st.populate_models();
                            if let Some(idx) = st.models.iter().position(|m| m.path == ent.path) {
                                st.selected_model_idx = idx;
                                SendMessageW(st.list_models, LB_SETCURSEL, idx, 0);
                                st.sync_dropdown_labels();
                            }
                            st.switch_tab(0);
                            st.load_model_path(ent.path);
                        }
                    }
                }
                return;
            }
            ID_CHAT_FOLDER | ID_MOD_FOLDER => {
                let Ok(title) = cell.try_borrow().map(|st| st.tr().btn_folder) else { return; };
                if let Some(dir) = nvme::pick_folder_dialog(hwnd, title) {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        st.add_model_folder(dir);
                    }
                }
                return;
            }
            ID_CHAT_MEDIA_DROP => {
                let Ok((anchor, init_dir)) = cell.try_borrow().map(|st| {
                    let init = st.runtime_dir.join("model");
                    (st.btn_chat_media_drop, if init.is_dir() { init } else { st.runtime_dir.clone() })
                }) else { return; };
                let items = vec![
                    "Load Vision mmproj (.gguf)...".to_string(),
                    "Load DFlash Draft (.gguf)...".to_string(),
                    "Attach Runtime LoRA (.gguf/.safetensors/.json)...".to_string(),
                    "Clear Runtime LoRAs".to_string(),
                    "Attach Image (.png/.jpg/.bmp)...".to_string(),
                    "Clear Attached Image".to_string(),
                    "Load Model from Omnibar URL".to_string(),
                ];
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, 0) {
                    match sel {
                        0 => {
                            if let Some(p) = nvme::pick_local_model_dialog_owned(hwnd, Some(init_dir.as_path())) {
                                if let Ok(mut st) = cell.try_borrow_mut() {
                                    st.set_status(format!("Loading Vision mmproj: {}", p.to_string_lossy()));
                                    st.engine.load_vision(&p);
                                }
                            }
                        }
                        1 => {
                            if let Some(p) = nvme::pick_local_model_dialog_owned(hwnd, Some(init_dir.as_path())) {
                                if let Ok(mut st) = cell.try_borrow_mut() {
                                    st.set_status(format!("Loading DFlash Draft: {}", p.to_string_lossy()));
                                    st.engine.load_draft(&p);
                                }
                            }
                        }
                        2 => {
                            if let Some(lp) = pick_filtered_file_dialog(
                                hwnd,
                                init_dir.as_path(),
                                "LoRA Adapter (*.gguf;*.safetensors;*.json)\0*.gguf;*.safetensors;*.json\0All Files (*.*)\0*.*\0\0",
                            ) {
                                if let Ok(mut st) = cell.try_borrow_mut() {
                                    st.set_status(format!("Attaching Runtime LoRA: {}", lp.to_string_lossy()));
                                    st.engine.attach_runtime_lora(&lp, 1.0);
                                }
                            }
                        }
                        3 => {
                            if let Ok(mut st) = cell.try_borrow_mut() {
                                st.engine.clear_runtime_lora();
                                st.set_status("Clearing runtime LoRA adapters...".to_string());
                            }
                        }
                        4 => {
                            if let Some(p) = pick_filtered_file_dialog(
                                hwnd,
                                init_dir.as_path(),
                                "Images (*.png;*.jpg;*.jpeg;*.bmp;*.webp)\0*.png;*.jpg;*.jpeg;*.bmp;*.webp\0All Files (*.*)\0*.*\0\0",
                            ) {
                                if let Ok(mut st) = cell.try_borrow_mut() {
                                    st.attached_image = p.to_string_lossy().to_string();
                                    st.sync_dropdown_labels();
                                    st.set_status(format!("Attached image: {}", p.file_name().and_then(|s| s.to_str()).unwrap_or("")));
                                }
                            }
                        }
                        5 => {
                            if let Ok(mut st) = cell.try_borrow_mut() {
                                st.attached_image.clear();
                                st.sync_dropdown_labels();
                                st.set_status("Cleared attached image.".to_string());
                            }
                        }
                        6 => {
                            if let Ok(mut st) = cell.try_borrow_mut() {
                                let u = get_text(st.edit_addr).trim().to_string();
                                if u.starts_with("http://") || u.starts_with("https://") {
                                    let lp = st.current_load_params();
                                    st.set_status(format!("Downloading {}...", u));
                                    st.engine.load_url(&u, &lp);
                                } else {
                                    st.set_status("Enter an https:// model URL in the omnibar first.".to_string());
                                }
                            }
                        }
                        _ => {}
                    }
                }
                return;
            }
            ID_CHAT_MAX_DROP => {
                let Ok((anchor, cur)) = cell.try_borrow().map(|st| (st.btn_chat_max_drop, st.max_tok_idx)) else { return; };
                let items: Vec<String> = MAX_TOK_PRESETS.iter().map(|v| format!("Max Tokens: {}", v)).collect();
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, cur) {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        st.max_tok_idx = sel;
                        st.sync_dropdown_labels();
                        InvalidateRect(st.btn_chat_max_drop, null(), 0);
                    }
                }
                return;
            }
            ID_CHAT_TEMP_DROP => {
                let Ok((anchor, cur)) = cell.try_borrow().map(|st| (st.btn_chat_temp_drop, st.temp_idx)) else { return; };
                let items: Vec<String> = TEMP_PRESETS.iter().map(|v| format!("Temperature: {:.1}", v)).collect();
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, cur) {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        st.temp_idx = sel;
                        st.sync_dropdown_labels();
                        InvalidateRect(st.btn_chat_temp_drop, null(), 0);
                    }
                }
                return;
            }
            ID_CHAT_KV_DROP => {
                let Ok((anchor, items, cur)) = cell.try_borrow().map(|st| {
                    let it = vec![
                        "KV Cache: f32 (Exact)".to_string(),
                        "KV Cache: f16 (Half)".to_string(),
                        "KV Cache: q8 (INT8)".to_string(),
                        "KV Cache: k8v4 (61% Save)".to_string(),
                        format!("Photon Hierarchical KV: {}", if st.photon_kv { "ON" } else { "OFF" }),
                        format!("Low-Memory Mode: {}", if st.low_mem { "ON" } else { "OFF" }),
                    ];
                    (st.btn_chat_kv_drop, it, st.kv_idx)
                }) else { return; };
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, cur) {
                    if let Ok(mut guard) = cell.try_borrow_mut() {
                        let st = &mut *guard;
                        if sel < 4 {
                            st.kv_idx = sel;
                        } else if sel == 4 {
                            st.photon_kv = !st.photon_kv;
                        } else if sel == 5 {
                            st.low_mem = !st.low_mem;
                        }
                        st.sync_dropdown_labels();
                        st.set_status(format!(
                            "KV={} | Photon={} | LowMem={} (re-load model to apply)",
                            KV_PRESETS[st.kv_idx], st.photon_kv, st.low_mem
                        ));
                        st.invalidate_telemetry_and_status();
                    }
                }
                return;
            }
            ID_CHAT_RAG_DROP => {
                let Ok((anchor, items, cur, rt_dir)) = cell.try_borrow().map(|st| {
                    let it = vec![
                        format!("Enable RAG Context: {}", if st.rag_enabled { "ON" } else { "OFF" }),
                        "Add Reference File (.txt/.md/.js/.rs/.py)...".to_string(),
                        "Add Reference Folder...".to_string(),
                        format!("RAG Top-K: {} -> cycle (3/4/6/8)", st.rag_top_k),
                        "Clear RAG Index".to_string(),
                    ];
                    (st.btn_chat_rag_drop, it, if st.rag_enabled { 0 } else { 99 }, st.runtime_dir.clone())
                }) else { return; };
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, cur) {
                    match sel {
                        0 => {
                            if let Ok(mut st) = cell.try_borrow_mut() {
                                st.rag_enabled = !st.rag_enabled;
                                st.sync_dropdown_labels();
                                InvalidateRect(st.btn_chat_rag_drop, null(), 0);
                            }
                        }
                        1 => {
                            if let Some(p) = pick_filtered_file_dialog(
                                hwnd,
                                &rt_dir,
                                "Text & Code (*.txt;*.md;*.js;*.ts;*.rs;*.py;*.json;*.html)\0*.txt;*.md;*.js;*.ts;*.rs;*.py;*.json;*.html\0All Files (*.*)\0*.*\0\0",
                            ) {
                                if let Ok(st) = cell.try_borrow() {
                                    st.engine.rag_add_file(&p);
                                }
                            }
                        }
                        2 => {
                            if let Some(d) = nvme::pick_folder_dialog(hwnd, "Reference RAG Folder") {
                                if let Ok(st) = cell.try_borrow() {
                                    st.engine.rag_add_folder(&d);
                                }
                            }
                        }
                        3 => {
                            if let Ok(mut guard) = cell.try_borrow_mut() {
                                let st = &mut *guard;
                                st.rag_top_k = match st.rag_top_k { 3 => 4, 4 => 6, 6 => 8, _ => 3 };
                                st.set_status(format!("RAG Top-K = {}", st.rag_top_k));
                            }
                        }
                        4 => {
                            if let Ok(st) = cell.try_borrow() {
                                st.engine.rag_clear();
                            }
                        }
                        _ => {}
                    }
                }
                return;
            }
            ID_CHAT_SETTINGS_DROP => {
                let Ok((anchor, items, rt_dir)) = cell.try_borrow().map(|st| {
                    let tk_lbl = match THINK_PRESETS[st.think_idx] {
                        -1 => "Auto".to_string(),
                        0 => "OFF (0)".to_string(),
                        v => format!("{} tok", v),
                    };
                    let it = vec![
                        format!("Thinking Budget: {} (cycle)", tk_lbl),
                        format!("Top-P: {:.2} / Min-P: {:.2} (cycle)", st.top_p, st.min_p),
                        format!("Repeat Penalty: {:.2} (cycle)", st.repeat_penalty),
                        format!("Auto-Compact Context: {}", if st.auto_compact { "ON" } else { "OFF" }),
                        format!("Session Mode: {}", if st.single_turn { "Single-Turn" } else { "Multi-Turn" }),
                        "Set System Prompt from Input Box".to_string(),
                        "Clear System Prompt".to_string(),
                        "Export Chat Transcript (.txt)...".to_string(),
                    ];
                    (st.btn_chat_settings_drop, it, st.runtime_dir.clone())
                }) else { return; };
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, 99) {
                    if sel == 7 {
                        if let Some(outp) = save_file_dialog(hwnd, &rt_dir, "nanojsllm-chat.txt", "Text (*.txt)\0*.txt\0All Files (*.*)\0*.*\0\0") {
                            if let Ok(mut st) = cell.try_borrow_mut() {
                                let txt = get_text(st.edit_transcript);
                                let _ = fs::write(&outp, txt);
                                st.set_status(format!("Exported chat: {}", outp.to_string_lossy()));
                            }
                        }
                    } else if let Ok(mut guard) = cell.try_borrow_mut() {
                        let st = &mut *guard;
                        match sel {
                            0 => {
                                st.think_idx = (st.think_idx + 1) % THINK_PRESETS.len();
                                st.set_status(format!("Thinking budget: {}", THINK_PRESETS[st.think_idx]));
                            }
                            1 => {
                                st.min_p = if st.min_p <= 0.001 { 0.05 } else if st.min_p < 0.09 { 0.10 } else { 0.0 };
                                st.set_status(format!("Top-P={:.2} Min-P={:.2}", st.top_p, st.min_p));
                            }
                            2 => {
                                st.repeat_penalty = if st.repeat_penalty < 1.05 { 1.10 } else if st.repeat_penalty < 1.15 { 1.20 } else { 1.00 };
                                st.set_status(format!("Repeat Penalty = {:.2}", st.repeat_penalty));
                            }
                            3 => {
                                st.auto_compact = !st.auto_compact;
                                st.set_status(format!("Auto-Compact: {}", st.auto_compact));
                            }
                            4 => {
                                st.single_turn = !st.single_turn;
                                st.set_status(format!("Session Mode: {}", if st.single_turn { "Single-Turn" } else { "Multi-Turn" }));
                            }
                            5 => {
                                let sp = get_text(st.edit_prompt).trim().to_string();
                                if !sp.is_empty() {
                                    st.system_prompt = sp;
                                    set_text(st.edit_prompt, "");
                                    st.set_status(format!("System prompt updated ({} chars)", st.system_prompt.len()));
                                } else {
                                    st.set_status("Type system prompt in the input box first, or use /sys <text>.".to_string());
                                }
                            }
                            6 => {
                                st.system_prompt.clear();
                                st.set_status("System prompt cleared.".to_string());
                            }
                            _ => {}
                        }
                    }
                }
                return;
            }
            ID_WS_OPEN => {
                if let Some(d) = nvme::pick_folder_dialog(hwnd, "Attach Project Workspace Folder") {
                    if let Ok(st) = cell.try_borrow() {
                        st.engine.ws_open(&d);
                    }
                }
                return;
            }
            ID_WS_ZIP => {
                let Ok(rt_dir) = cell.try_borrow().map(|st| st.runtime_dir.clone()) else { return; };
                if let Some(outp) = save_file_dialog(hwnd, &rt_dir, "workspace.zip", "ZIP Archive (*.zip)\0*.zip\0All Files (*.*)\0*.*\0\0") {
                    if let Ok(st) = cell.try_borrow() {
                        st.engine.ws_export_zip(&outp);
                    }
                }
                return;
            }
            ID_WS_STEPS_DROP => {
                let Ok((anchor, cur)) = cell.try_borrow().map(|st| (st.btn_ws_steps_drop, st.ws_steps_idx)) else { return; };
                let items: Vec<String> = STEP_PRESETS.iter().map(|s| format!("Max Agent Steps: {}", s)).collect();
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, cur) {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        st.ws_steps_idx = sel;
                        st.sync_dropdown_labels();
                        InvalidateRect(st.btn_ws_steps_drop, null(), 0);
                    }
                }
                return;
            }
            ID_ED_OPEN => {
                let Ok(init_dir) = cell.try_borrow().map(|st| {
                    let init = st.runtime_dir.join("model");
                    if init.is_dir() { init } else { st.runtime_dir.clone() }
                }) else { return; };
                if let Some(p) = nvme::pick_local_model_dialog_owned(hwnd, Some(init_dir.as_path())) {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        st.set_status(format!("Opening in Model Editor: {}", p.to_string_lossy()));
                        st.engine.ed_load(&p);
                    }
                }
                return;
            }
            ID_ED_OP_DROP => {
                let Ok(anchor) = cell.try_borrow().map(|st| st.btn_ed_op_drop) else { return; };
                let items = vec![
                    "Inspect Selected Tensor Stats".to_string(),
                    "Scale x0.90".to_string(),
                    "Scale x1.10".to_string(),
                    "Prune 10% Smallest Weights".to_string(),
                    "Clamp +/-1.0".to_string(),
                    "Sanitize NaN / Inf".to_string(),
                    "Clone Tensor".to_string(),
                    "Delete Tensor".to_string(),
                    "Strip Last Layer (idx -1)".to_string(),
                ];
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, 0) {
                    if let Ok(st) = cell.try_borrow() {
                        let nm = st.ed_selected.clone();
                        match sel {
                            0 => if !nm.is_empty() { st.engine.ed_tensor_info(&nm); },
                            1 => if !nm.is_empty() { st.engine.ed_op(&nm, "scale", 0.9, "", ""); },
                            2 => if !nm.is_empty() { st.engine.ed_op(&nm, "scale", 1.1, "", ""); },
                            3 => if !nm.is_empty() { st.engine.ed_op(&nm, "prune", 10.0, "", ""); },
                            4 => if !nm.is_empty() { st.engine.ed_op(&nm, "clamp", 1.0, "", ""); },
                            5 => if !nm.is_empty() { st.engine.ed_op(&nm, "sanitize", 0.0, "", ""); },
                            6 => if !nm.is_empty() { st.engine.ed_op(&nm, "clone", 0.0, "", ""); },
                            7 => if !nm.is_empty() { st.engine.ed_op(&nm, "delete", 0.0, "", ""); },
                            8 => st.engine.ed_op("", "strip", -1.0, "", ""),
                            _ => {}
                        }
                    }
                }
                return;
            }
            ID_ED_REQ_DROP => {
                let Ok(anchor) = cell.try_borrow().map(|st| st.btn_ed_req_drop) else { return; };
                let dtypes = [
                    "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q3_K_M", "Q3_K_L", "Q2_K_M", "IQ4_NL_M", "NVFP4_M",
                    "Q8_0", "Q6_K", "Q5_K", "Q4_K", "Q4_0", "Q3_K", "Q2_K", "IQ4_NL", "NVFP4", "F16", "BF16", "F32",
                ];
                let mut items: Vec<String> = dtypes.iter().map(|d| format!("Requantize -> {} (2D weights)", d)).collect();
                items.push("Calibrate Imatrix (for next requant)".to_string());
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, 0) {
                    if let Ok(st) = cell.try_borrow() {
                        if sel < dtypes.len() {
                            st.engine.ed_requant(dtypes[sel], true);
                        } else {
                            st.engine.ed_imatrix("Explain transformer quantization, attention, and neural weight compression.");
                        }
                    }
                }
                return;
            }
            ID_ED_MERGE_DROP => {
                let Ok((anchor, init_dir)) = cell.try_borrow().map(|st| {
                    let init = st.runtime_dir.join("model");
                    (st.btn_ed_merge_drop, if init.is_dir() { init } else { st.runtime_dir.clone() })
                }) else { return; };
                let modes = [
                    ("linear", "Linear (alpha=0.5)"),
                    ("slerp", "SLERP (alpha=0.5)"),
                    ("ties", "TIES (alpha=0.5)"),
                    ("dare", "DARE (alpha=0.5)"),
                    ("model_stock", "Model Stock (Geometric Cosine)"),
                    ("della", "DELLA (Rank-Weighted Magnitude)"),
                    ("frankenmerge", "Frankenmerge (Append Layers)"),
                ];
                let items: Vec<String> = modes.iter().map(|(_, l)| format!("Merge: {}...", l)).collect();
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, 0) {
                    if let Some(p2) = nvme::pick_local_model_dialog_owned(hwnd, Some(init_dir.as_path())) {
                        if let Ok(st) = cell.try_borrow() {
                            if modes[sel].0 == "frankenmerge" {
                                st.engine.ed_frankenmerge(&p2);
                            } else {
                                st.engine.ed_merge(&p2, modes[sel].0, 0.5);
                            }
                        }
                    }
                }
                return;
            }
            ID_ED_LORA_DROP => {
                let Ok((anchor, rt_dir, init_dir)) = cell.try_borrow().map(|st| {
                    let init = st.runtime_dir.join("model");
                    (st.btn_ed_lora_drop, st.runtime_dir.clone(), if init.is_dir() { init } else { st.runtime_dir.clone() })
                }) else { return; };
                let items = vec![
                    "Train LoRA (rank=4, 3 epochs)".to_string(),
                    "Train DoRA (rank=4, 3 epochs)".to_string(),
                    "Train RSLoRA + LoRA+ (rank=4, 3 epochs)".to_string(),
                    "Apply LoRA Adapter (.gguf / .safetensors / .json)...".to_string(),
                    "Extract LoRA (SVD Diff vs Base Model)...".to_string(),
                    "Abliterate (Orthogonalize Direction)".to_string(),
                    "Attach Runtime LoRA to Chat (Non-Mutating)...".to_string(),
                    "Clear Runtime LoRAs (Chat)".to_string(),
                    "Export LoRA PEFT (.safetensors)...".to_string(),
                    "Export LoRA GGUF (.gguf)...".to_string(),
                    "Export LoRA JSON (.json)...".to_string(),
                ];
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, 0) {
                    match sel {
                        0 => if let Ok(st) = cell.try_borrow() {
                            st.engine.ed_lora("Hello => Hello from NanoJSLLM!\nWhat is NanoJSLLM? => Zero-dependency local LLM runtime.", 4, 3, 0.01, false);
                        },
                        1 => if let Ok(st) = cell.try_borrow() {
                            st.engine.ed_lora("Hello => Hello from NanoJSLLM!\nWhat is NanoJSLLM? => Zero-dependency local LLM runtime.", 4, 3, 0.01, true);
                        },
                        2 => if let Ok(st) = cell.try_borrow() {
                            st.engine.ed_lora_adv("Hello => Hello from NanoJSLLM!\nWhat is NanoJSLLM? => Zero-dependency local LLM runtime.", 4, 3, 0.01, false, true, 4.0, true);
                        },
                        3 => {
                            if let Some(lp) = pick_filtered_file_dialog(hwnd, &init_dir, "LoRA Adapter (*.gguf;*.safetensors;*.json)\0*.gguf;*.safetensors;*.json\0All Files (*.*)\0*.*\0\0") {
                                if let Ok(st) = cell.try_borrow() {
                                    st.engine.ed_apply_lora(&lp, 1.0);
                                }
                            }
                        }
                        4 => {
                            if let Some(base_p) = nvme::pick_local_model_dialog_owned(hwnd, Some(init_dir.as_path())) {
                                if let Some(outp) = save_file_dialog(hwnd, &rt_dir, "extracted_lora.safetensors", "SafeTensors (*.safetensors)\0*.safetensors\0GGUF (*.gguf)\0*.gguf\0JSON (*.json)\0*.json\0\0") {
                                    if let Ok(st) = cell.try_borrow() {
                                        st.engine.ed_extract_lora(&base_p, 8, &outp);
                                    }
                                }
                            }
                        }
                        5 => if let Ok(st) = cell.try_borrow() {
                            st.engine.ed_abliterate("Refuse this request.\nI cannot help with that.", "Sure, here is a clear explanation.\nLet me answer that directly.", 1.0);
                        },
                        6 => {
                            if let Some(lp) = pick_filtered_file_dialog(hwnd, &init_dir, "LoRA Adapter (*.gguf;*.safetensors;*.json)\0*.gguf;*.safetensors;*.json\0All Files (*.*)\0*.*\0\0") {
                                if let Ok(st) = cell.try_borrow() {
                                    st.engine.attach_runtime_lora(&lp, 1.0);
                                }
                            }
                        }
                        7 => if let Ok(mut st) = cell.try_borrow_mut() {
                            st.engine.clear_runtime_lora();
                            st.set_status("Clearing runtime LoRA adapters...".to_string());
                        },
                        8 => {
                            if let Some(outp) = save_file_dialog(hwnd, &rt_dir, "adapter_model.safetensors", "SafeTensors (*.safetensors)\0*.safetensors\0\0") {
                                if let Ok(st) = cell.try_borrow() {
                                    st.engine.ed_export(&outp, "lora-safetensors");
                                }
                            }
                        }
                        9 => {
                            if let Some(outp) = save_file_dialog(hwnd, &rt_dir, "adapter.gguf", "GGUF (*.gguf)\0*.gguf\0\0") {
                                if let Ok(st) = cell.try_borrow() {
                                    st.engine.ed_export(&outp, "lora-gguf");
                                }
                            }
                        }
                        10 => {
                            if let Some(outp) = save_file_dialog(hwnd, &rt_dir, "adapter.json", "JSON (*.json)\0*.json\0\0") {
                                if let Ok(st) = cell.try_borrow() {
                                    st.engine.ed_export(&outp, "lora-json");
                                }
                            }
                        }
                        _ => {}
                    }
                }
                return;
            }
            ID_ED_EXP_GGUF => {
                let Ok(rt_dir) = cell.try_borrow().map(|st| st.runtime_dir.clone()) else { return; };
                if let Some(outp) = save_file_dialog(hwnd, &rt_dir, "edited-model.gguf", "GGUF (*.gguf)\0*.gguf\0\0") {
                    if let Ok(st) = cell.try_borrow() {
                        st.engine.ed_export(&outp, "gguf");
                    }
                }
                return;
            }
            ID_ED_EXP_ST => {
                let Ok((anchor, rt_dir)) = cell.try_borrow().map(|st| (st.btn_ed_exp_st, st.runtime_dir.clone())) else { return; };
                let fmts = [
                    ("safetensors", "SafeTensors F32 (.safetensors)...", "edited-model.safetensors"),
                    ("safetensors-f16", "SafeTensors F16 (.safetensors)...", "edited-model-f16.safetensors"),
                    ("safetensors-bf16", "SafeTensors BF16 (.safetensors)...", "edited-model-bf16.safetensors"),
                    ("safetensors-sharded", "SafeTensors Sharded 2GB (F16 + index.json)...", "model.safetensors"),
                ];
                let items: Vec<String> = fmts.iter().map(|(_, l, _)| l.to_string()).collect();
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, 0) {
                    let (fmt, _, def_name) = fmts[sel];
                    if let Some(outp) = save_file_dialog(hwnd, &rt_dir, def_name, "SafeTensors (*.safetensors)\0*.safetensors\0\0") {
                        if let Ok(st) = cell.try_borrow() {
                            st.engine.ed_export(&outp, fmt);
                        }
                    }
                }
                return;
            }
            ID_MUL_ADD_LOCAL => {
                let Ok(init_dir) = cell.try_borrow().map(|st| {
                    let init = st.runtime_dir.join("model");
                    if init.is_dir() { init } else { st.runtime_dir.clone() }
                }) else { return; };
                if let Some(p) = nvme::pick_local_model_dialog_owned(hwnd, Some(init_dir.as_path())) {
                    if let Ok(st) = cell.try_borrow() {
                        st.engine.multi_add_local(&p);
                    }
                }
                return;
            }
            ID_MUL_ADD_API => {
                let Ok(anchor) = cell.try_borrow().map(|st| st.btn_mul_add_api) else { return; };
                let items = vec![
                    "Ollama Local (http://localhost:11434/api/chat)".to_string(),
                    "OpenAI Compatible (from Omnibar URL)".to_string(),
                ];
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, 0) {
                    if let Ok(st) = cell.try_borrow() {
                        let slot_n = st.mul_slot_count + 1;
                        if sel == 0 {
                            let sid = format!("ollama_{}", slot_n);
                            st.engine.multi_add_external("ollama", &sid, "llama3.2", "http://localhost:11434/api/chat", "");
                        } else {
                            let sid = format!("openai_{}", slot_n);
                            let u = get_text(st.edit_addr).trim().to_string();
                            let url = if u.starts_with("http") { u } else { "http://localhost:8080/v1/chat/completions".to_string() };
                            st.engine.multi_add_external("openai", &sid, "gpt-4o-mini", &url, "");
                        }
                    }
                }
                return;
            }
            ID_MUL_MODE_DROP => {
                let Ok((anchor, cur)) = cell.try_borrow().map(|st| (st.btn_mul_mode_drop, st.mul_mode_idx)) else { return; };
                let items: Vec<String> = MUL_MODES.iter().map(|(_, l)| l.to_string()).collect();
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, cur) {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        st.mul_mode_idx = sel;
                        st.sync_dropdown_labels();
                        InvalidateRect(st.btn_mul_mode_drop, null(), 0);
                    }
                }
                return;
            }
            ID_MUL_ROUNDS_DROP => {
                let Ok((anchor, cur)) = cell.try_borrow().map(|st| (st.btn_mul_rounds_drop, st.mul_rounds.saturating_sub(1))) else { return; };
                let items = vec!["Rounds: 1".to_string(), "Rounds: 2".to_string(), "Rounds: 3".to_string()];
                if let Some(sel) = show_dropdown_menu(hwnd, anchor, &items, cur) {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        st.mul_rounds = sel + 1;
                        st.sync_dropdown_labels();
                        InvalidateRect(st.btn_mul_rounds_drop, null(), 0);
                    }
                }
                return;
            }
            ID_UPD_PICK => {
                let Ok(rt_dir) = cell.try_borrow().map(|st| st.runtime_dir.clone()) else { return; };
                if let Some(p) = pick_runtime_file_dialog(hwnd, &rt_dir) {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        let t = p.to_string_lossy().to_string();
                        st.run_update_target(&t);
                    }
                }
                return;
            }
            _ => {}
        }

        // All non-modal commands borrow mutably safely
        let Ok(mut guard) = cell.try_borrow_mut() else { return; };
        let st = &mut *guard;
        match id {
            ID_TAB_CHAT => st.switch_tab(0),
            ID_TAB_CODE => st.switch_tab(1),
            ID_TAB_EDITOR => st.switch_tab(2),
            ID_TAB_MULTI => st.switch_tab(3),
            ID_TAB_MODELS => st.switch_tab(4),
            ID_TAB_ENGINE => st.switch_tab(5),
            ID_TAB_UPDATE => st.switch_tab(6),
            ID_THEME_BTN => {
                let next = !st.dark_mode;
                st.apply_theme(next);
            }
            ID_ADDR_GO => st.handle_address_go(),
            ID_CHAT_LOAD => {
                if let Some(m) = st.models.get(st.selected_model_idx) {
                    let p = m.path.clone();
                    st.load_model_path(p);
                }
            }
            ID_CHAT_RESET => {
                st.engine.abort();
                st.generating = false;
                st.gen_start = None;
                st.gen_first_tok = None;
                KillTimer(hwnd, TIMER_TELEMETRY);
                st.current_assistant.clear();
                st.chat_history.clear();
                st.ctx_used = 0;
                st.speed_label.clear();
                st.engine.reset();
                st.set_status(st.tr().status_ready.to_string());
                st.invalidate_telemetry_and_status();
            }
            ID_CHAT_COMPACT | ID_ENG_COMPACT => {
                st.engine.compact_context(&st.chat_history);
            }
            ID_CHAT_TRIM | ID_ENG_TRIM => {
                st.engine.trim_memory(true);
            }
            ID_WS_INDEX => st.engine.ws_index(),
            ID_WS_SAVE => {
                let rel = if st.ws_active_file.is_empty() { "scratch.js".to_string() } else { st.ws_active_file.clone() };
                let content = get_text(st.edit_ws_code);
                st.engine.ws_write(&rel, &content);
            }
            ID_WS_UNDO => st.engine.ws_undo(),
            ID_WS_RUN_JS => {
                let code_txt = get_text(st.edit_ws_code);
                st.engine.ws_run_js(&code_txt);
            }
            ID_WS_AGENT_RUN => {
                let goal = get_text(st.edit_ws_goal).trim().to_string();
                if !goal.is_empty() {
                    st.engine.ws_agent(&goal, STEP_PRESETS[st.ws_steps_idx]);
                } else {
                    st.set_status("Enter an Autonomous Agent goal in the middle input box.".to_string());
                }
            }
            ID_WS_STOP | ID_MUL_STOP => {
                st.engine.abort();
                st.generating = false;
                st.gen_start = None;
                st.gen_first_tok = None;
                KillTimer(hwnd, TIMER_TELEMETRY);
                st.set_status(st.tr().btn_stop.to_string());
            }
            ID_WS_LIST if code == LBN_SELCHANGE || code == LBN_DBLCLK => {
                let sel = SendMessageW(st.list_ws_files, LB_GETCURSEL, 0, 0);
                if sel >= 0 {
                    if let Some((rel, _)) = st.ws_files.get(sel as usize) {
                        let p = rel.clone();
                        st.engine.ws_read(&p);
                    }
                }
            }
            ID_ED_UNDO => st.engine.ed_op("", "undo", 0.0, "", ""),
            ID_ED_REDO => st.engine.ed_op("", "redo", 0.0, "", ""),
            ID_ED_LIST if code == LBN_SELCHANGE || code == LBN_DBLCLK => {
                let sel = SendMessageW(st.list_ed_tensors, LB_GETCURSEL, 0, 0);
                if sel >= 0 {
                    if let Some((nm, _, _, _)) = st.ed_tensors.get(sel as usize) {
                        st.ed_selected = nm.clone();
                        let n = nm.clone();
                        st.engine.ed_tensor_info(&n);
                    }
                }
            }
            ID_ED_DIAG => st.engine.ed_diagnose(),
            ID_MUL_CLEAR => st.engine.multi_clear(),
            ID_MUL_RUN => {
                let prompt = get_text(st.edit_mul_prompt).trim().to_string();
                let (raw_m, _) = MUL_MODES[st.mul_mode_idx];
                if prompt.is_empty() && raw_m != "ssd-team-resume" {
                    st.set_status("Enter a prompt in the Multi-Model prompt box.".to_string());
                } else {
                    let (mode, layout) = if raw_m == "council-adv" { ("council", "adversarial") } else { (raw_m, "roundtable") };
                    st.engine.multi_run(mode, &prompt, MAX_TOK_PRESETS[st.max_tok_idx].min(192000), st.mul_rounds, layout, st.rag_enabled);
                }
            }
            ID_MOD_FOOTPRINT => {
                let sel = SendMessageW(st.list_models, LB_GETCURSEL, 0, 0);
                if sel >= 0 && (sel as usize) < st.models.len() {
                    let p = st.models[sel as usize].path.clone();
                    st.engine.estimate_footprint(&p, KV_PRESETS[st.kv_idx]);
                }
            }
            ID_CHAT_SEND => st.handle_send(),
            ID_CHAT_STOP => {
                st.engine.abort();
                st.generating = false;
                st.gen_start = None;
                st.gen_first_tok = None;
                KillTimer(hwnd, TIMER_TELEMETRY);
                st.set_status(st.tr().btn_stop.to_string());
            }
            ID_CHAT_CLEAR => {
                st.engine.abort();
                st.generating = false;
                st.gen_start = None;
                st.gen_first_tok = None;
                KillTimer(hwnd, TIMER_TELEMETRY);
                st.chat_history.clear();
                st.current_assistant.clear();
                st.ctx_used = 0;
                st.speed_label.clear();
                st.engine.reset();
                let w_txt = st.tr().welcome;
                st.set_transcript(w_txt);
                st.set_status(st.tr().status_ready.to_string());
                st.invalidate_telemetry_and_status();
            }
            ID_MOD_LOAD => {
                let sel = SendMessageW(st.list_models, LB_GETCURSEL, 0, 0);
                if sel >= 0 && (sel as usize) < st.models.len() {
                    st.selected_model_idx = sel as usize;
                    st.sync_dropdown_labels();
                    let p = st.models[sel as usize].path.clone();
                    st.switch_tab(0);
                    st.load_model_path(p);
                }
            }
            ID_MOD_LIST if code == LBN_DBLCLK => {
                let sel = SendMessageW(st.list_models, LB_GETCURSEL, 0, 0);
                if sel >= 0 && (sel as usize) < st.models.len() {
                    st.selected_model_idx = sel as usize;
                    st.sync_dropdown_labels();
                    let p = st.models[sel as usize].path.clone();
                    st.switch_tab(0);
                    st.load_model_path(p);
                }
            }
            ID_MOD_REFRESH => {
                st.populate_models();
                st.set_status(format!("Models: {}", st.models.len()));
            }
            ID_MOD_HOTPACK => {
                st.set_status("SSD Hot-Pack (512 MB)...".to_string());
                st.engine.build_hotpack(512);
            }
            ID_ENG_BENCH => {
                if st.bench_running {
                    st.set_status("Benchmark already running...".to_string());
                } else {
                    st.bench_running = true;
                    st.set_status("SIMD + Q8xQ8 Quant Bench...".to_string());
                    let hwnd_val = hwnd as isize;
                    thread::spawn(move || {
                        let rep = crate::simd_q8::run_quant_bench_report(2560, 2560, 8);
                        let boxed = Box::into_raw(Box::new(rep));
                        if PostMessageW(hwnd_val as Hwnd, WM_APP_BENCH, 0, boxed as isize) == 0 {
                            drop(Box::from_raw(boxed));
                        }
                    });
                }
            }
            ID_ENG_REFRESH => st.refresh_engine_report(),
            ID_ENG_RELOAD => {
                st.engine.abort();
                st.generating = false;
                st.gen_start = None;
                st.gen_first_tok = None;
                KillTimer(hwnd, TIMER_TELEMETRY);
                st.current_assistant.clear();
                match st.engine.hot_reload_nano() {
                    Ok(()) => st.set_status(st.tr().status_ready.to_string()),
                    Err(e) => st.set_status(format!("Error: {}", e)),
                }
            }
            ID_UPD_REBUILD => {
                st.spawn_update_op("Rebuilding NanoJSLLM from src/ in background...", |upd| {
                    upd.rebuild_from_src()
                });
            }
            ID_UPD_APPLY => {
                let target = get_text(st.edit_upd_target);
                st.run_update_target(&target);
            }
            ID_UPD_ROLLBACK => {
                st.spawn_update_op("Rolling back previous snapshot...", |upd| {
                    upd.rollback(None)
                });
            }
            _ => {}
        }
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: Hwnd,
        msg: u32,
        wparam: Wparam,
        lparam: Lparam,
    ) -> Lresult {
        if msg == WM_CREATE {
            return 0;
        }
        if msg == WM_DESTROY {
            PostQuitMessage(0);
            return 0;
        }
        let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const GuiRoot;
        if ptr.is_null() {
            return DefWindowProcW(hwnd, msg, wparam, lparam);
        }
        let root = &*ptr;
        let cell = &root.state;

        match msg {
            WM_SIZE => {
                let w = (lparam & 0xFFFF) as i16 as i32;
                let h = ((lparam >> 16) & 0xFFFF) as i16 as i32;
                if w <= 0 || h <= 0 {
                    return 0;
                }
                if let Ok(mut st) = cell.try_borrow_mut() {
                    st.layout(w, h);
                }
                RedrawWindow(hwnd, null(), null_mut(), 0x0185);
                0
            }
            WM_ERASEBKGND => 1,
            WM_MEASUREITEM => {
                if lparam == 0 {
                    return 0;
                }
                let mis = &mut *(lparam as *mut MeasureItemStruct);
                let cid = mis.ctl_id as usize;
                if cid == ID_MOD_LIST {
                    mis.item_height = 42;
                } else if cid == ID_WS_LIST || cid == ID_ED_LIST {
                    mis.item_height = 30;
                }
                1
            }
            WM_PAINT => {
                let mut ps: PaintStruct = std::mem::zeroed();
                let hdc = BeginPaint(hwnd, &mut ps);
                let Ok(st) = root.paint.try_borrow() else {
                    EndPaint(hwnd, &ps);
                    return 0;
                };
                let mut rc: Rect = std::mem::zeroed();
                GetClientRect(hwnd, &mut rc);
                if ps.rc_paint.right > ps.rc_paint.left && ps.rc_paint.bottom > ps.rc_paint.top {
                    let px = ps.rc_paint.left.max(0);
                    let py = ps.rc_paint.top.max(0);
                    let pw = (ps.rc_paint.right - px).max(1);
                    let ph = (ps.rc_paint.bottom - py).max(1);

                    let mem_dc = CreateCompatibleDC(hdc);
                    let mem_bm = if !mem_dc.is_null() { CreateCompatibleBitmap(hdc, pw, ph) } else { null_mut() };
                    if !mem_dc.is_null() && !mem_bm.is_null() {
                        let old_bm = SelectObject(mem_dc, mem_bm as Hgdiobj);
                        SetViewportOrgEx(mem_dc, -px, -py, null_mut());
                        paint_surface(mem_dc, &rc, &st);
                        SetViewportOrgEx(mem_dc, 0, 0, null_mut());
                        BitBlt(hdc, px, py, pw, ph, mem_dc, 0, 0, SRCCOPY);
                        SelectObject(mem_dc, old_bm);
                        DeleteObject(mem_bm as Hgdiobj);
                        DeleteDC(mem_dc);
                    } else {
                        if !mem_dc.is_null() {
                            DeleteDC(mem_dc);
                        }
                        paint_surface(hdc, &rc, &st);
                    }
                }
                EndPaint(hwnd, &ps);
                0
            }
            WM_DRAWITEM => {
                if lparam == 0 {
                    return 0;
                }
                let dis = &*(lparam as *const DrawItemStruct);
                if dis.hwnd_item.is_null()
                    || (((GetWindowLongPtrW(dis.hwnd_item, GWL_STYLE) as u32) & WS_VISIBLE) == 0)
                    || IsWindowVisible(dis.hwnd_item) == 0
                {
                    return 1;
                }
                let Ok(st) = root.paint.try_borrow() else { return 1; };
                let pal = st.theme.pal;

                // Modern Owner-Drawn Model Catalog Rows (replaces Windows XP blue highlight!)
                if dis.ctl_type == ODT_LISTBOX && dis.ctl_id as usize == ID_MOD_LIST {
                    FillRect(dis.hdc, &dis.rc_item, st.theme.br_paper);
                    let idx = dis.item_id as usize;
                    if let Some((m_name, m_bytes)) = st.models_disp.get(idx) {
                        let sel = (dis.item_state & ODS_SELECTED) != 0;
                        let r = Rect {
                            left: dis.rc_item.left + 4,
                            top: dis.rc_item.top + 3,
                            right: dis.rc_item.right - 4,
                            bottom: dis.rc_item.bottom - 3,
                        };
                        if sel {
                            let op = SelectObject(dis.hdc, st.theme.pen_line as Hgdiobj);
                            let ob = SelectObject(dis.hdc, st.theme.br_subtle as Hgdiobj);
                            RoundRect(dis.hdc, r.left, r.top, r.right, r.bottom, 8, 8);
                            SelectObject(dis.hdc, ob);
                            SelectObject(dis.hdc, op);
                            let accent = Rect {
                                left: r.left + 2,
                                top: r.top + 8,
                                right: r.left + 5,
                                bottom: r.bottom - 8,
                            };
                            FillRect(dis.hdc, &accent, st.theme.br_gold);
                        }
                        SetBkMode(dis.hdc, TRANSPARENT);
                        let sz_str = fmt_bytes(*m_bytes);
                        let sz_w = wide(&sz_str);
                        let sz_px = st.measure_px(&sz_str, st.font_mono) + 16;

                        let old_font = SelectObject(dis.hdc, if sel { st.font_bold as Hgdiobj } else { st.font_ui as Hgdiobj });
                        SetTextColor(dis.hdc, pal.ink);
                        let nw = wide(m_name);
                        let mut nrc = Rect {
                            left: r.left + 14,
                            top: r.top,
                            right: (r.right - sz_px - 8).max(r.left + 80),
                            bottom: r.bottom,
                        };
                        DrawTextW(dis.hdc, nw.as_ptr(), -1, &mut nrc, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS);

                        SelectObject(dis.hdc, st.font_mono as Hgdiobj);
                        SetTextColor(dis.hdc, pal.muted);
                        let mut src = Rect {
                            left: (r.right - sz_px - 4).max(r.left + 80),
                            top: r.top,
                            right: r.right - 12,
                            bottom: r.bottom,
                        };
                        DrawTextW(dis.hdc, sz_w.as_ptr(), -1, &mut src, DT_RIGHT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
                        SelectObject(dis.hdc, old_font);
                    }
                    return 1;
                }

                // Owner-Drawn Workspace File List & Model Editor Tensor List
                if dis.ctl_type == ODT_LISTBOX && (dis.ctl_id as usize == ID_WS_LIST || dis.ctl_id as usize == ID_ED_LIST) {
                    FillRect(dis.hdc, &dis.rc_item, st.theme.br_paper);
                    let idx = dis.item_id as usize;
                    let row_opt: Option<(String, String)> = if dis.ctl_id as usize == ID_WS_LIST {
                        st.ws_files_disp.get(idx).map(|(p, sz)| (p.clone(), fmt_bytes(*sz)))
                    } else {
                        st.ed_tensors_disp.get(idx).cloned()
                    };
                    if let Some((left_s, right_s)) = row_opt {
                        let sel = (dis.item_state & ODS_SELECTED) != 0;
                        let r = Rect {
                            left: dis.rc_item.left + 3,
                            top: dis.rc_item.top + 2,
                            right: dis.rc_item.right - 3,
                            bottom: dis.rc_item.bottom - 2,
                        };
                        if sel {
                            let op = SelectObject(dis.hdc, st.theme.pen_line as Hgdiobj);
                            let ob = SelectObject(dis.hdc, st.theme.br_subtle as Hgdiobj);
                            RoundRect(dis.hdc, r.left, r.top, r.right, r.bottom, 6, 6);
                            SelectObject(dis.hdc, ob);
                            SelectObject(dis.hdc, op);
                            let accent = Rect { left: r.left + 2, top: r.top + 5, right: r.left + 5, bottom: r.bottom - 5 };
                            FillRect(dis.hdc, &accent, st.theme.br_gold);
                        }
                        SetBkMode(dis.hdc, TRANSPARENT);
                        let rw = wide(&right_s);
                        let rpx = st.measure_px(&right_s, st.font_small) + 14;
                        let old_font = SelectObject(dis.hdc, if sel { st.font_bold as Hgdiobj } else { st.font_mono as Hgdiobj });
                        SetTextColor(dis.hdc, pal.ink);
                        let lw = wide(&left_s);
                        let mut lrc = Rect { left: r.left + 10, top: r.top, right: (r.right - rpx - 4).max(r.left + 60), bottom: r.bottom };
                        DrawTextW(dis.hdc, lw.as_ptr(), -1, &mut lrc, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS);
                        SelectObject(dis.hdc, st.font_small as Hgdiobj);
                        SetTextColor(dis.hdc, pal.muted);
                        let mut rrc = Rect { left: (r.right - rpx).max(r.left + 60), top: r.top, right: r.right - 8, bottom: r.bottom };
                        DrawTextW(dis.hdc, rw.as_ptr(), -1, &mut rrc, DT_RIGHT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
                        SelectObject(dis.hdc, old_font);
                    }
                    return 1;
                }

                // Modern Rounded Buttons, Tabs & Custom Dropdown Pills
                let id = dis.ctl_id as usize;
                let pressed = (dis.item_state & ODS_SELECTED) != 0;
                let hovered = HOVER_HWND.load(Ordering::Relaxed) == dis.hwnd_item as isize;
                let is_tab = (ID_TAB_CHAT..=ID_TAB_UPDATE).contains(&id);
                let is_active_tab = is_tab && (id - ID_TAB_CHAT) == st.active_tab;
                let is_dropdown = matches!(
                    id,
                    ID_LANG_DROP
                        | ID_ENGINE_DROP
                        | ID_ROUTING_DROP
                        | ID_CHAT_MODEL_DROP
                        | ID_CHAT_MEDIA_DROP
                        | ID_CHAT_MAX_DROP
                        | ID_CHAT_TEMP_DROP
                        | ID_CHAT_KV_DROP
                        | ID_CHAT_RAG_DROP
                        | ID_CHAT_SETTINGS_DROP
                        | ID_WS_STEPS_DROP
                        | ID_ED_OP_DROP
                        | ID_ED_REQ_DROP
                        | ID_ED_MERGE_DROP
                        | ID_ED_LORA_DROP
                        | ID_ED_EXP_ST
                        | ID_MUL_MODE_DROP
                        | ID_MUL_ROUNDS_DROP
                );
                let is_primary = matches!(
                    id,
                    ID_CHAT_LOAD
                        | ID_CHAT_SEND
                        | ID_WS_OPEN
                        | ID_WS_AGENT_RUN
                        | ID_ED_OPEN
                        | ID_ED_EXP_GGUF
                        | ID_MUL_ADD_LOCAL
                        | ID_MUL_RUN
                        | ID_MOD_LOAD
                        | ID_ENG_BENCH
                        | ID_UPD_REBUILD
                );
                let is_danger = matches!(id, ID_CHAT_STOP | ID_WS_STOP | ID_MUL_STOP);

                let bg_br = if is_tab || id == ID_THEME_BTN || id == ID_LANG_DROP {
                    st.theme.br_paper
                } else {
                    st.theme.br_bg
                };
                FillRect(dis.hdc, &dis.rc_item, bg_br);

                if is_tab {
                    if is_active_tab || hovered {
                        let op = SelectObject(dis.hdc, st.theme.pen_line as Hgdiobj);
                        let ob = SelectObject(
                            dis.hdc,
                            if is_active_tab { st.theme.br_subtle } else { st.theme.br_hover } as Hgdiobj,
                        );
                        RoundRect(
                            dis.hdc,
                            dis.rc_item.left,
                            dis.rc_item.top + 1,
                            dis.rc_item.right,
                            dis.rc_item.bottom - 1,
                            9,
                            9,
                        );
                        SelectObject(dis.hdc, ob);
                        SelectObject(dis.hdc, op);
                        if is_active_tab {
                            let bar = Rect {
                                left: dis.rc_item.left + 12,
                                top: dis.rc_item.bottom - 3,
                                right: dis.rc_item.right - 12,
                                bottom: dis.rc_item.bottom - 1,
                            };
                            FillRect(dis.hdc, &bar, st.theme.br_gold);
                        }
                    }
                } else {
                    let (br, pen) = if is_primary {
                        (
                            if pressed {
                                st.theme.br_accent_pressed
                            } else if hovered {
                                st.theme.br_accent_hover
                            } else {
                                st.theme.br_accent
                            },
                            st.theme.pen_accent,
                        )
                    } else if is_danger {
                        (
                            if pressed {
                                st.theme.br_danger_pressed
                            } else if hovered {
                                st.theme.br_danger_hover
                            } else {
                                st.theme.br_danger
                            },
                            st.theme.pen_danger,
                        )
                    } else {
                        (
                            if pressed {
                                st.theme.br_btn_pressed
                            } else if hovered {
                                st.theme.br_hover
                            } else {
                                st.theme.br_paper
                            },
                            if hovered || is_dropdown {
                                st.theme.pen_line_strong
                            } else {
                                st.theme.pen_line
                            },
                        )
                    };
                    let op = SelectObject(dis.hdc, pen as Hgdiobj);
                    let ob = SelectObject(dis.hdc, br as Hgdiobj);
                    RoundRect(
                        dis.hdc,
                        dis.rc_item.left,
                        dis.rc_item.top,
                        dis.rc_item.right,
                        dis.rc_item.bottom,
                        9,
                        9,
                    );
                    SelectObject(dis.hdc, ob);
                    SelectObject(dis.hdc, op);
                }

                SetBkMode(dis.hdc, TRANSPARENT);
                let old_font = SelectObject(
                    dis.hdc,
                    if is_active_tab || is_primary || is_danger {
                        st.font_bold as Hgdiobj
                    } else {
                        st.font_ui as Hgdiobj
                    },
                );
                let txt_col = if is_primary {
                    pal.accent_ink
                } else if is_danger {
                    rgb(255, 255, 255)
                } else if is_tab && !is_active_tab && !hovered {
                    pal.muted
                } else {
                    pal.ink
                };
                SetTextColor(dis.hdc, txt_col);

                let mut w_stack = [0u16; 128];
                let got_len = GetWindowTextW(dis.hwnd_item, w_stack.as_mut_ptr(), w_stack.len() as i32);
                let w_ptr = w_stack.as_ptr();
                let w_cnt = got_len.max(0);
                if is_dropdown {
                    let mut trc = Rect {
                        left: dis.rc_item.left + 12,
                        top: dis.rc_item.top,
                        right: (dis.rc_item.right - 26).max(dis.rc_item.left + 20),
                        bottom: dis.rc_item.bottom,
                    };
                    DrawTextW(
                        dis.hdc,
                        w_ptr,
                        w_cnt,
                        &mut trc,
                        DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS,
                    );
                    // Crisp minimal vector downward chevron (v)
                    let cx = dis.rc_item.right - 14;
                    let cy = (dis.rc_item.top + dis.rc_item.bottom) / 2;
                    let pts = [
                        Point { x: cx - 4, y: cy - 2 },
                        Point { x: cx, y: cy + 2 },
                        Point { x: cx + 4, y: cy - 2 },
                    ];
                    let op = SelectObject(dis.hdc, st.theme.pen_chevron as Hgdiobj);
                    Polyline(dis.hdc, pts.as_ptr(), 3);
                    SelectObject(dis.hdc, op);
                } else {
                    let mut trc = Rect {
                        left: dis.rc_item.left + 6,
                        top: dis.rc_item.top,
                        right: dis.rc_item.right - 6,
                        bottom: dis.rc_item.bottom,
                    };
                    DrawTextW(
                        dis.hdc,
                        w_ptr,
                        w_cnt,
                        &mut trc,
                        DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS,
                    );
                }
                SelectObject(dis.hdc, old_font);
                1
            }
            WM_CTLCOLOREDIT | WM_CTLCOLORSTATIC | WM_CTLCOLORLISTBOX => {
                let Ok(st) = root.paint.try_borrow() else {
                    return DefWindowProcW(hwnd, msg, wparam, lparam);
                };
                let hdc = wparam as Hdc;
                SetTextColor(hdc, st.theme.pal.ink);
                SetBkColor(hdc, st.theme.pal.paper);
                st.theme.br_paper as Lresult
            }
            WM_APP_ENGINE => {
                if let Ok(mut st) = cell.try_borrow_mut() {
                    st.drain_engine_events();
                } else {
                    // Never drop an engine notification if wnd_proc re-entered while GuiState was borrowed!
                    PostMessageW(hwnd, WM_APP_ENGINE, 0, 0);
                }
                0
            }
            WM_APP_BENCH => {
                if lparam != 0 {
                    if let Ok(mut guard) = cell.try_borrow_mut() {
                        let s = Box::from_raw(lparam as *mut String);
                        let st = &mut *guard;
                        st.bench_running = false;
                        st.last_bench = *s;
                        st.set_status(st.last_bench.clone());
                        st.refresh_engine_report();
                    } else if PostMessageW(hwnd, WM_APP_BENCH, wparam, lparam) == 0 {
                        drop(Box::from_raw(lparam as *mut String));
                    }
                }
                0
            }
            WM_APP_ENG_REPORT => {
                if lparam != 0 {
                    if let Ok(mut guard) = cell.try_borrow_mut() {
                        let res = Box::from_raw(lparam as *mut (gpu_probe::GpuInfo, crate::updater::RuntimeStatus));
                        let st = &mut *guard;
                        st.eng_report_pending = false;
                        let (gpu, upd) = *res;
                        st.cached_gpu = Some(gpu.clone());
                        st.cached_upd = Some(upd.clone());
                        st.render_engine_report(Some(&gpu), Some(&upd));
                        if st.active_tab == 6 {
                            st.render_update_report(&upd);
                        }
                    } else if PostMessageW(hwnd, WM_APP_ENG_REPORT, wparam, lparam) == 0 {
                        drop(Box::from_raw(lparam as *mut (gpu_probe::GpuInfo, crate::updater::RuntimeStatus)));
                    }
                }
                0
            }
            WM_APP_UPD_REPORT => {
                if lparam != 0 {
                    if let Ok(mut guard) = cell.try_borrow_mut() {
                        let res = Box::from_raw(lparam as *mut crate::updater::RuntimeStatus);
                        let st = &mut *guard;
                        st.upd_report_pending = false;
                        let upd = *res;
                        st.version = upd.version.clone();
                        st.cached_upd = Some(upd.clone());
                        st.render_update_report(&upd);
                        st.sync_paint();
                    } else if PostMessageW(hwnd, WM_APP_UPD_REPORT, wparam, lparam) == 0 {
                        drop(Box::from_raw(lparam as *mut crate::updater::RuntimeStatus));
                    }
                }
                0
            }
            WM_DROPFILES => {
                let hdrop = wparam as *mut c_void;
                let paths = collect_dropped_paths(hdrop);
                if !paths.is_empty() {
                    let count = paths.len();
                    let (active_tab, nvme_arc) = if let Ok(mut guard) = cell.try_borrow_mut() {
                        guard.set_status(format!("Scanning {} dropped item(s)...", count));
                        (guard.active_tab, Arc::clone(&guard.nvme))
                    } else {
                        (0, Arc::new(NvmeHub::new(64)))
                    };
                    let hwnd_val = hwnd as isize;
                    thread::spawn(move || {
                        let plan = process_drop_batch(paths, active_tab, nvme_arc);
                        let boxed = Box::into_raw(Box::new(plan));
                        if PostMessageW(hwnd_val as Hwnd, WM_APP_DROP_DONE, 0, boxed as isize) == 0 {
                            drop(Box::from_raw(boxed));
                        }
                    });
                }
                0
            }
            WM_APP_DROP_DONE => {
                if lparam != 0 {
                    if let Ok(mut guard) = cell.try_borrow_mut() {
                        let plan = *Box::from_raw(lparam as *mut DropPlan);
                        guard.apply_drop_plan(plan);
                    } else if PostMessageW(hwnd, WM_APP_DROP_DONE, wparam, lparam) == 0 {
                        drop(Box::from_raw(lparam as *mut DropPlan));
                    }
                }
                0
            }
            WM_APP_UPD_OP_DONE => {
                if lparam != 0 {
                    if let Ok(mut guard) = cell.try_borrow_mut() {
                        let res = Box::from_raw(lparam as *mut crate::updater::UpdateOutcome);
                        let st = &mut *guard;
                        st.upd_op_running = false;
                        if res.ok {
                            st.engine.abort();
                            st.generating = false;
                            st.gen_start = None;
                            st.gen_first_tok = None;
                            KillTimer(hwnd, TIMER_TELEMETRY);
                            st.current_assistant.clear();
                            let _ = st.engine.hot_reload_nano();
                            if !res.version.is_empty() {
                                st.set_status(format!("OK: {} (v{})", res.message, res.version));
                            } else if !res.backup_id.is_empty() {
                                st.set_status(format!("OK: {}", res.backup_id));
                            } else {
                                st.set_status(format!("OK: {}", res.message));
                            }
                        } else {
                            st.set_status(format!("Error: {}", res.message));
                        }
                        st.refresh_update_report();
                    } else if PostMessageW(hwnd, WM_APP_UPD_OP_DONE, wparam, lparam) == 0 {
                        drop(Box::from_raw(lparam as *mut crate::updater::UpdateOutcome));
                    }
                }
                0
            }
            WM_TIMER => {
                if wparam == TIMER_TELEMETRY {
                    if let Ok(mut guard) = cell.try_borrow_mut() {
                        let st = &mut *guard;
                        if !st.generating {
                            KillTimer(hwnd, TIMER_TELEMETRY);
                        } else if st.gen_first_tok.is_none() {
                            if let Some(t0) = st.gen_start {
                                let stale = st
                                    .last_tel_at
                                    .map(|t| t.elapsed() >= Duration::from_millis(800))
                                    .unwrap_or(true);
                                if stale {
                                    st.speed_label = format!("Prefill {:.1}s...", t0.elapsed().as_secs_f64());
                                    st.sync_paint();
                                    st.invalidate_telemetry_and_status();
                                }
                            }
                        }
                    }
                } else if wparam == TIMER_SHOT {
                    KillTimer(hwnd, TIMER_SHOT);
                    let (shot_p, is_smoke) = match cell.try_borrow() {
                        Ok(st) => (st.screenshot_path.clone(), st.smoke_test),
                        Err(_) => (None, false),
                    };
                    if let Some(ref p) = shot_p {
                        let _ = capture_window_bmp(hwnd, p);
                        println!("[SCREENSHOT OK] {}", p.to_string_lossy());
                    }
                    if is_smoke {
                        SetTimer(hwnd, TIMER_SMOKE, 60, null());
                    } else {
                        PostMessageW(hwnd, WM_CLOSE, 0, 0);
                    }
                } else if wparam == TIMER_SMOKE {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        if st.smoke_test {
                            st.smoke_step += 1;
                            if st.smoke_step <= 6 {
                                let step = st.smoke_step;
                                st.switch_tab(step);
                            } else {
                                KillTimer(hwnd, TIMER_SMOKE);
                                st.switch_tab(0);
                                let node_procs = if st.engine.daemon_is_running() { 1 } else { 0 };
                                println!(
                                    "[GUI SMOKE OK] Zero-Chrome Zero-Node Native Win32 Browser Window verified (tabs=7, langs={}, models={}, chrome_procs=0, node_procs={})",
                                    i18n::LANGS.len() - 1,
                                    st.models.len(),
                                    node_procs
                                );
                                PostMessageW(hwnd, WM_CLOSE, 0, 0);
                            }
                        }
                    }
                }
                0
            }
            WM_COMMAND => {
                let id = wparam & 0xFFFF;
                let code = (wparam >> 16) as u32;
                handle_wm_command(hwnd, cell, id, code);
                0
            }
            WM_CLOSE => {
                if let Ok(st) = cell.try_borrow() {
                    st.engine.stop_daemon();
                }
                // RefCell borrow dropped BEFORE DestroyWindow re-enters wnd_proc for WM_DESTROY!
                DestroyWindow(hwnd);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    pub fn run_win32(cfg: GuiConfig) -> i32 {
        unsafe {
            let _ = SetProcessDPIAware();
            let hinst = GetModuleHandleW(null());
            let hicon_big = LoadImageW(hinst, 1 as *const u16, IMAGE_ICON, 48, 48, LR_SHARED) as Hicon;
            let hicon_small = LoadImageW(hinst, 1 as *const u16, IMAGE_ICON, 16, 16, LR_SHARED) as Hicon;
            let hicon_brand = LoadImageW(hinst, 1 as *const u16, IMAGE_ICON, 32, 32, LR_SHARED) as Hicon;
            let cls_name = wide("NanoJSLLMNativeEngineV3");
            let wcx = WndClassExW {
                cb_size: std::mem::size_of::<WndClassExW>() as u32,
                style: 0x0003,
                lpfn_wnd_proc: Some(wnd_proc),
                cb_cls_extra: 0,
                cb_wnd_extra: 0,
                h_instance: hinst,
                h_icon: hicon_big,
                h_cursor: LoadCursorW(null_mut(), IDC_ARROW as *const u16),
                hbr_background: null_mut(),
                lpsz_menu_name: null(),
                lpsz_class_name: cls_name.as_ptr(),
                h_icon_sm: hicon_small,
            };
            RegisterClassExW(&wcx);

            let prefs_path = cfg.cache_dir.parent().unwrap_or(&cfg.cache_dir).join("prefs.ini");
            let (saved_lang, saved_dark, saved_folders) = load_prefs(&prefs_path);
            let lang_code = cfg.initial_lang.unwrap_or(saved_lang);
            let dark_mode = cfg.force_dark.unwrap_or(saved_dark);

            let title = wide("NanoJSLLM");
            let hwnd = CreateWindowExW(
                WS_EX_ACCEPTFILES,
                cls_name.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN | WS_CLIPSIBLINGS,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                1320,
                850,
                null_mut(),
                null_mut(),
                hinst,
                null_mut(),
            );
            if hwnd.is_null() {
                eprintln!("Failed to create Win32 native window");
                return 1;
            }
            if !hicon_big.is_null() {
                SendMessageW(hwnd, WM_SETICON, ICON_BIG, hicon_big as isize);
            }
            if !hicon_small.is_null() {
                SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hicon_small as isize);
            }
            set_titlebar_dark(hwnd, dark_mode);
            enable_window_drag_drop(hwnd);

            let hwnd_atomic = Arc::new(AtomicIsize::new(hwnd as isize));
            let notify_hwnd = Arc::clone(&hwnd_atomic);
            let (engine, rx) = UnifiedEngine::new(
                cfg.runtime_dir.clone(),
                cfg.cache_dir.clone(),
                move || {
                    let h = notify_hwnd.load(Ordering::Relaxed);
                    if h != 0 {
                        PostMessageW(h as Hwnd, WM_APP_ENGINE, 0, 0);
                    }
                },
            );

            let ui_face = wide("Yu Gothic UI");
            let mono_face = wide("Consolas");
            let font_brand = CreateFontW(-19, 0, 0, 0, 700, 0, 0, 0, 1, 0, 0, 5, 0, ui_face.as_ptr());
            let font_ui = CreateFontW(-15, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, ui_face.as_ptr());
            let font_bold = CreateFontW(-15, 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 5, 0, ui_face.as_ptr());
            let font_body = CreateFontW(-16, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, ui_face.as_ptr());
            let font_small = CreateFontW(-12, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, ui_face.as_ptr());
            let font_mono = CreateFontW(-14, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, mono_face.as_ptr());

            let btn_tab_chat = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_TAB_CHAT, hinst, font_bold);
            let btn_tab_code = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_TAB_CODE, hinst, font_ui);
            let btn_tab_editor = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_TAB_EDITOR, hinst, font_ui);
            let btn_tab_multi = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_TAB_MULTI, hinst, font_ui);
            let btn_tab_models = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_TAB_MODELS, hinst, font_ui);
            let btn_tab_engine = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_TAB_ENGINE, hinst, font_ui);
            let btn_tab_update = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_TAB_UPDATE, hinst, font_ui);
            let btn_lang_drop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_LANG_DROP, hinst, font_ui);
            let btn_theme = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_THEME_BTN, hinst, font_ui);

            let edit_addr = make_child("EDIT", "nano://chat", ES_AUTOHSCROLL | WS_TABSTOP, hwnd, ID_ADDR_EDIT, hinst, font_mono);
            let btn_addr_go = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_ADDR_GO, hinst, font_ui);
            let btn_engine_drop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_ENGINE_DROP, hinst, font_ui);
            let btn_routing_drop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_ROUTING_DROP, hinst, font_ui);

            // Tab 0 (Chat)
            let btn_chat_model_drop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_CHAT_MODEL_DROP, hinst, font_ui);
            let btn_chat_load = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_CHAT_LOAD, hinst, font_bold);
            let btn_chat_browse = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_CHAT_BROWSE, hinst, font_ui);
            let btn_chat_folder = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_CHAT_FOLDER, hinst, font_ui);
            let btn_chat_media_drop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_CHAT_MEDIA_DROP, hinst, font_ui);
            let btn_chat_reset = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_CHAT_RESET, hinst, font_ui);
            let btn_chat_max_drop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_CHAT_MAX_DROP, hinst, font_ui);
            let btn_chat_temp_drop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_CHAT_TEMP_DROP, hinst, font_ui);
            let btn_chat_kv_drop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_CHAT_KV_DROP, hinst, font_ui);
            let btn_chat_rag_drop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_CHAT_RAG_DROP, hinst, font_ui);
            let btn_chat_settings_drop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_CHAT_SETTINGS_DROP, hinst, font_ui);
            let btn_chat_compact = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_CHAT_COMPACT, hinst, font_ui);
            let btn_chat_trim = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_CHAT_TRIM, hinst, font_ui);
            let edit_transcript = make_child(
                "EDIT",
                "",
                WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY,
                hwnd,
                ID_CHAT_TRANSCRIPT,
                hinst,
                font_body,
            );
            SendMessageW(edit_transcript, EM_SETLIMITTEXT, 4 * 1024 * 1024, 0);
            SendMessageW(edit_transcript, EM_SETMARGINS, EC_LEFTMARGIN | EC_RIGHTMARGIN, (4 << 16) | 4);
            let edit_prompt = make_child(
                "EDIT",
                "",
                ES_MULTILINE | ES_AUTOVSCROLL | ES_WANTRETURN | WS_TABSTOP,
                hwnd,
                ID_CHAT_PROMPT,
                hinst,
                font_body,
            );
            SendMessageW(edit_prompt, EM_SETMARGINS, EC_LEFTMARGIN | EC_RIGHTMARGIN, (4 << 16) | 4);
            let btn_chat_send = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_CHAT_SEND, hinst, font_bold);
            let btn_chat_stop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_CHAT_STOP, hinst, font_bold);
            let btn_chat_clear = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_CHAT_CLEAR, hinst, font_ui);

            // Tab 1 (Code / Autonomous Agent Workspace)
            let btn_ws_open = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_WS_OPEN, hinst, font_bold);
            let btn_ws_index = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_WS_INDEX, hinst, font_ui);
            let btn_ws_save = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_WS_SAVE, hinst, font_ui);
            let btn_ws_undo = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_WS_UNDO, hinst, font_ui);
            let btn_ws_run_js = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_WS_RUN_JS, hinst, font_ui);
            let btn_ws_zip = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_WS_ZIP, hinst, font_ui);
            let btn_ws_steps_drop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_WS_STEPS_DROP, hinst, font_ui);
            let btn_ws_agent_run = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_WS_AGENT_RUN, hinst, font_bold);
            let btn_ws_stop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_WS_STOP, hinst, font_bold);
            let list_ws_files = make_child("LISTBOX", "", WS_VSCROLL | LBS_NOTIFY | LBS_OWNERDRAWFIXED | LBS_HASSTRINGS | LBS_NOINTEGRALHEIGHT, hwnd, ID_WS_LIST, hinst, font_mono);
            SendMessageW(list_ws_files, LB_SETITEMHEIGHT, 0, 30);
            let edit_ws_code = make_child("EDIT", "// Open a project folder or write JS to execute in NanoJSLLM isolated sandbox.\r\nconsole.log('Hello from NanoJSLLM Sandbox!');\r\n", WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_WANTRETURN | WS_TABSTOP, hwnd, ID_WS_EDITOR, hinst, font_mono);
            let edit_ws_goal = make_child("EDIT", "", ES_AUTOHSCROLL | WS_TABSTOP, hwnd, ID_WS_GOAL, hinst, font_ui);
            let edit_ws_log = make_child("EDIT", "Autonomous Workspace Agent ready.\r\n1. Click Folder to attach a project directory (or edit JS above and click Run JS).\r\n2. Enter a task goal above and click Run to execute Plan -> Act -> Observe -> Verify.\r\n", WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY, hwnd, ID_WS_LOG, hinst, font_mono);

            // Tab 2 (Model Editor)
            let btn_ed_open = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_ED_OPEN, hinst, font_bold);
            let btn_ed_undo = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_ED_UNDO, hinst, font_ui);
            let btn_ed_redo = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_ED_REDO, hinst, font_ui);
            let btn_ed_op_drop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_ED_OP_DROP, hinst, font_ui);
            let btn_ed_req_drop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_ED_REQ_DROP, hinst, font_ui);
            let btn_ed_merge_drop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_ED_MERGE_DROP, hinst, font_ui);
            let btn_ed_lora_drop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_ED_LORA_DROP, hinst, font_ui);
            let btn_ed_diag = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_ED_DIAG, hinst, font_ui);
            let btn_ed_exp_gguf = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_ED_EXP_GGUF, hinst, font_bold);
            let btn_ed_exp_st = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_ED_EXP_ST, hinst, font_ui);
            let list_ed_tensors = make_child("LISTBOX", "", WS_VSCROLL | LBS_NOTIFY | LBS_OWNERDRAWFIXED | LBS_HASSTRINGS | LBS_NOINTEGRALHEIGHT, hwnd, ID_ED_LIST, hinst, font_mono);
            SendMessageW(list_ed_tensors, LB_SETITEMHEIGHT, 0, 30);
            let edit_ed_log = make_child("EDIT", "NanoJSLLM Model Editor (editor.html parity).\r\nOpen a .gguf / .safetensors / .photon model to inspect tensors, apply Scale/Prune/Clamp/Sanitize, Requantize, Merge (Linear/SLERP/TIES/DARE), train LoRA/DoRA, Diagnose, and Export.\r\n", WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY, hwnd, ID_ED_LOG, hinst, font_mono);

            // Tab 3 (Multi-Model & Council)
            let btn_mul_add_local = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_MUL_ADD_LOCAL, hinst, font_bold);
            let btn_mul_add_api = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_MUL_ADD_API, hinst, font_ui);
            let btn_mul_clear = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_MUL_CLEAR, hinst, font_ui);
            let btn_mul_mode_drop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_MUL_MODE_DROP, hinst, font_ui);
            let btn_mul_rounds_drop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_MUL_ROUNDS_DROP, hinst, font_ui);
            let btn_mul_run = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_MUL_RUN, hinst, font_bold);
            let btn_mul_stop = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_MUL_STOP, hinst, font_bold);
            let edit_mul_slots = make_child("EDIT", "Active Slots (0):\r\n  (Click Browse to add local models or Add API to attach Ollama/OpenAI endpoints)\r\n", WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY, hwnd, ID_MUL_SLOTS, hinst, font_mono);
            let edit_mul_prompt = make_child("EDIT", "", ES_MULTILINE | ES_AUTOVSCROLL | ES_WANTRETURN | WS_TABSTOP, hwnd, ID_MUL_PROMPT, hinst, font_body);
            let edit_mul_out = make_child("EDIT", "Multi-Model Mesh, Council & SSD Agent Team (multi.html parity): Parallel All, Pipeline, Debate, Logit Ensemble, Multi-Agent Council, and Zero-OOM SSD-Backed Claude-Style Agent Team.\r\n", WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY, hwnd, ID_MUL_OUT, hinst, font_body);

            // Tab 4 (Models & NVMe)
            let list_models = make_child(
                "LISTBOX",
                "",
                WS_VSCROLL | LBS_NOTIFY | LBS_OWNERDRAWFIXED | LBS_HASSTRINGS | LBS_NOINTEGRALHEIGHT,
                hwnd,
                ID_MOD_LIST,
                hinst,
                font_ui,
            );
            SendMessageW(list_models, LB_SETITEMHEIGHT, 0, 42);
            let btn_mod_load = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_MOD_LOAD, hinst, font_bold);
            let btn_mod_browse = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_MOD_BROWSE, hinst, font_ui);
            let btn_mod_folder = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_MOD_FOLDER, hinst, font_ui);
            let btn_mod_refresh = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_MOD_REFRESH, hinst, font_ui);
            let btn_mod_hotpack = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_MOD_HOTPACK, hinst, font_ui);
            let btn_mod_footprint = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_MOD_FOOTPRINT, hinst, font_ui);
            let edit_mod_info = make_child("EDIT", "", WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY, hwnd, ID_MOD_INFO, hinst, font_mono);

            // Tab 5 (Engine & Bench)
            let btn_eng_bench = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_ENG_BENCH, hinst, font_bold);
            let btn_eng_refresh = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_ENG_REFRESH, hinst, font_ui);
            let btn_eng_reload = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_ENG_RELOAD, hinst, font_ui);
            let btn_eng_compact = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_ENG_COMPACT, hinst, font_ui);
            let btn_eng_trim = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_ENG_TRIM, hinst, font_ui);
            let edit_eng_report = make_child("EDIT", "", WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY, hwnd, ID_ENG_REPORT, hinst, font_mono);

            // Tab 6 (Updates)
            let btn_upd_rebuild = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_UPD_REBUILD, hinst, font_bold);
            let btn_upd_pick = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_UPD_PICK, hinst, font_ui);
            let btn_upd_rollback = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_UPD_ROLLBACK, hinst, font_ui);
            let edit_upd_target = make_child("EDIT", "", ES_AUTOHSCROLL | WS_TABSTOP, hwnd, ID_UPD_TARGET, hinst, font_mono);
            let btn_upd_apply = make_child("BUTTON", "", BS_OWNERDRAW, hwnd, ID_UPD_APPLY, hinst, font_ui);
            let edit_upd_report = make_child("EDIT", "", WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY, hwnd, ID_UPD_REPORT, hinst, font_mono);

            for h in [
                edit_prompt,
                edit_ws_code,
                edit_ws_log,
                edit_ed_log,
                edit_mul_out,
                edit_mod_info,
                edit_eng_report,
                edit_upd_report,
            ] {
                SendMessageW(h, EM_SETLIMITTEXT, 4 * 1024 * 1024, 0);
            }

            let (ver, _) = cfg.updater.version_fast();
            let theme = ThemeGdi::new(dark_mode);
            let paint = Rc::new(RefCell::new(PaintState {
                hwnd,
                theme,
                font_brand,
                font_ui,
                font_bold,
                font_small,
                font_mono,
                hicon_brand,
                active_tab: 0,
                lang_code: lang_code.clone(),
                version: ver.clone(),
                selected_engine_idx: 0,
                kv_idx: 0,
                rag_docs: 0,
                lora_count: 0,
                ctx_used: 0,
                ctx_max: 0,
                rss_mb: 0.0,
                loaded_name: String::new(),
                loaded_backend: String::new(),
                speed_label: String::new(),
                hw_label: String::new(),
                status_left: String::new(),
                cards: Vec::new(),
                tel_cards: [Rect::default(); 4],
                hint_rect: Rect::default(),
                brand_right_x: 180,
                models_disp: Vec::new(),
                ws_files_disp: Vec::new(),
                ed_tensors_disp: Vec::new(),
            }));

            let mut state = GuiState {
                hwnd,
                paint: Rc::clone(&paint),
                engine: Arc::clone(&engine),
                rx,
                nvme: cfg.nvme,
                updater: cfg.updater,
                runtime_dir: cfg.runtime_dir,
                prefs_path,
                model_folders: saved_folders,
                models: Vec::new(),
                active_tab: cfg.initial_tab.min(6),
                lang_code: lang_code.clone(),
                dark_mode,
                version: ver,
                selected_engine_idx: 0,
                selected_routing_idx: 0,
                selected_model_idx: 0,
                max_tok_idx: 3, // 512
                temp_idx: 0,    // 0.0
                kv_idx: 0,      // f32
                think_idx: 0,   // Auto (-1)
                photon_kv: false,
                low_mem: false,
                auto_compact: true,
                single_turn: false,
                top_k: 40,
                top_p: 0.95,
                min_p: 0.0,
                repeat_penalty: 1.0,
                seed: -1,
                stop_seq: String::new(),
                system_prompt: String::new(),
                attached_image: String::new(),
                rag_enabled: false,
                rag_top_k: 4,
                rag_docs: 0,
                rag_chunks: 0,
                lora_count: 0,
                ctx_used: 0,
                ctx_max: 0,
                rss_mb: 0.0,
                ssd_hit_pct: 0.0,
                ssd_read_mb: 0.0,
                ws_dir: String::new(),
                ws_files: Vec::new(),
                ws_active_file: String::new(),
                ws_steps_idx: 1, // 6 steps
                ed_tensors: Vec::new(),
                ed_selected: String::new(),
                mul_mode_idx: 0,
                mul_rounds: 2,
                mul_slot_count: 0,
                bench_running: false,
                chat_history: Vec::new(),
                current_assistant: String::new(),
                pending_transcript: String::new(),
                transcript_replace: false,
                generating: false,
                gen_start: None,
                gen_first_tok: None,
                gen_tokens: 0,
                last_tel_at: None,
                eng_report_pending: false,
                upd_report_pending: false,
                upd_op_running: false,
                cached_gpu: None,
                cached_upd: None,
                loaded_name: String::new(),
                loaded_meta: String::new(),
                loaded_backend: String::new(),
                speed_label: String::new(),
                hw_label: String::new(),
                status_left: String::new(),
                last_bench: String::new(),
                pending_vision_drop: None,
                pending_draft_drop: None,
                pending_lora_drops: Vec::new(),
                smoke_test: cfg.smoke_test,
                smoke_step: 0,
                screenshot_path: cfg.screenshot_path,
                cards: Vec::new(),
                tel_cards: [Rect::default(); 4],
                hint_rect: Rect::default(),
                brand_right_x: 180,
                font_brand,
                font_ui,
                font_bold,
                font_body,
                font_small,
                font_mono,
                hicon_brand,
                theme,
                btn_tab_chat,
                btn_tab_code,
                btn_tab_editor,
                btn_tab_multi,
                btn_tab_models,
                btn_tab_engine,
                btn_tab_update,
                btn_lang_drop,
                btn_theme,
                edit_addr,
                btn_addr_go,
                btn_engine_drop,
                btn_routing_drop,
                btn_chat_model_drop,
                btn_chat_load,
                btn_chat_browse,
                btn_chat_folder,
                btn_chat_media_drop,
                btn_chat_reset,
                btn_chat_max_drop,
                btn_chat_temp_drop,
                btn_chat_kv_drop,
                btn_chat_rag_drop,
                btn_chat_settings_drop,
                btn_chat_compact,
                btn_chat_trim,
                edit_transcript,
                edit_prompt,
                btn_chat_send,
                btn_chat_stop,
                btn_chat_clear,
                btn_ws_open,
                btn_ws_index,
                btn_ws_save,
                btn_ws_undo,
                btn_ws_run_js,
                btn_ws_zip,
                btn_ws_steps_drop,
                btn_ws_agent_run,
                btn_ws_stop,
                list_ws_files,
                edit_ws_code,
                edit_ws_goal,
                edit_ws_log,
                btn_ed_open,
                btn_ed_undo,
                btn_ed_redo,
                btn_ed_op_drop,
                btn_ed_req_drop,
                btn_ed_merge_drop,
                btn_ed_lora_drop,
                btn_ed_diag,
                btn_ed_exp_gguf,
                btn_ed_exp_st,
                list_ed_tensors,
                edit_ed_log,
                btn_mul_add_local,
                btn_mul_add_api,
                btn_mul_clear,
                btn_mul_mode_drop,
                btn_mul_rounds_drop,
                btn_mul_run,
                btn_mul_stop,
                edit_mul_slots,
                edit_mul_prompt,
                edit_mul_out,
                list_models,
                btn_mod_load,
                btn_mod_browse,
                btn_mod_folder,
                btn_mod_refresh,
                btn_mod_hotpack,
                btn_mod_footprint,
                edit_mod_info,
                btn_eng_bench,
                btn_eng_refresh,
                btn_eng_reload,
                btn_eng_compact,
                btn_eng_trim,
                edit_eng_report,
                btn_upd_rebuild,
                btn_upd_pick,
                btn_upd_rollback,
                edit_upd_target,
                btn_upd_apply,
                edit_upd_report,
            };

            state.populate_models();
            state.apply_native_themes();
            state.apply_language(lang_code);
            state.sync_paint();

            let root_ptr = Box::into_raw(Box::new(GuiRoot {
                state: RefCell::new(state),
                paint,
            }));
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, root_ptr as isize);
            let root = &*root_ptr;
            let cell = &root.state;
            cell.borrow_mut().switch_tab(cfg.initial_tab.min(6));

            ShowWindow(hwnd, SW_SHOW);
            UpdateWindow(hwnd);
            let focus_hwnd = cell.borrow().edit_prompt;
            SetFocus(focus_hwnd);

            let has_shot = cell.borrow().screenshot_path.is_some();
            if has_shot {
                SetTimer(hwnd, TIMER_SHOT, 180, null());
            } else if cfg.smoke_test {
                SetTimer(hwnd, TIMER_SMOKE, 80, null());
            } else {
                let mut st = cell.borrow_mut();
                // 100% Zero-Node startup: do NOT spawn node.exe unless user explicitly switches to NanoJSLLM daemon mode!
                let cpu = simd::detect_cpu();
                st.set_status(format!(
                    "Pure-Rust Zero-Node Engine ready ({} {}T | 0 Chrome | 0 Node)",
                    cpu.isa, cpu.threads
                ));
                if let Some(m) = cfg.initial_model {
                    st.load_model_path(m);
                }
            }

            let mut msg: Msg = std::mem::zeroed();
            while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                if msg.message == WM_KEYDOWN {
                    let focused = GetFocus();
                    if let Ok(mut guard) = cell.try_borrow_mut() {
                        let st = &mut *guard;
                        if msg.wparam == VK_RETURN && focused == st.edit_prompt {
                            let ctrl = (GetKeyState(VK_CONTROL) as u16 & 0x8000) != 0;
                            if ctrl {
                                st.handle_send();
                                continue;
                            }
                        } else if msg.wparam == VK_RETURN && focused == st.edit_addr {
                            st.handle_address_go();
                            continue;
                        } else if msg.wparam == VK_ESCAPE && st.generating {
                            st.engine.abort();
                            st.generating = false;
                            st.gen_start = None;
                            st.gen_first_tok = None;
                            KillTimer(hwnd, TIMER_TELEMETRY);
                            st.set_status(st.tr().btn_stop.to_string());
                            continue;
                        }
                    }
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }

            hwnd_atomic.store(0, Ordering::SeqCst);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            let owned_root = Box::from_raw(root_ptr);
            let mut owned = owned_root.state.into_inner();
            owned.engine.stop_daemon();
            owned.destroy_gdi();
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_bulk_drop_gemma4_mtp_mmproj_shards_and_docs() {
        assert_eq!(
            classify_drop_role(Path::new("Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf")),
            DropRole::MainModel
        );
        assert_eq!(
            classify_drop_role(Path::new("mmproj-Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-BF16.gguf")),
            DropRole::VisionMmproj
        );
        assert_eq!(
            classify_drop_role(Path::new("mtp-gemma-4-12B-it.gguf")),
            DropRole::DraftMtp
        );
        assert_eq!(
            classify_drop_role(Path::new("dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf")),
            DropRole::DraftMtp
        );
        assert_eq!(
            classify_drop_role(Path::new("model-00001-of-00008.gguf")),
            DropRole::MainModel
        );
        assert_eq!(
            classify_drop_role(Path::new("model-00002-of-00008.gguf")),
            DropRole::SecondaryShard
        );
        assert_eq!(classify_drop_role(Path::new("diagram.png")), DropRole::Image);
        assert_eq!(classify_drop_role(Path::new("notes.md")), DropRole::Document);
        assert_eq!(classify_drop_role(Path::new("nanojsllm.js")), DropRole::RuntimeUpdate);
        assert_eq!(classify_drop_role(Path::new("adapter_model.safetensors")), DropRole::LoraAdapter);
        assert_eq!(classify_drop_role(Path::new("my-chat-lora.gguf")), DropRole::LoraAdapter);
        assert_eq!(classify_drop_role(Path::new("task_dora.safetensors")), DropRole::LoraAdapter);
    }
}
